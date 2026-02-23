import csv
import gc
import glob
import io
import json
import math
import os
import random
from contextlib import contextmanager
from random import shuffle
from threading import Thread

import albumentations
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from decord import VideoReader
from einops import rearrange
from func_timeout import FunctionTimedOut, func_timeout
from packaging import version as pver
from PIL import Image
from safetensors.torch import load_file
from torch.utils.data import BatchSampler, Sampler
from torch.utils.data.dataset import Dataset

from .utils import (VIDEO_READER_TIMEOUT, Camera, VideoReader_contextmanager,
                    custom_meshgrid, get_random_mask, get_relative_pose,
                    get_video_reader_batch, padding_image, process_pose_file,
                    process_pose_params, ray_condition, resize_frame,
                    resize_image_with_target_area)


class ImageVideoSampler(BatchSampler):
    """A sampler wrapper for grouping images with similar aspect ratio into a same batch.

    Args:
        sampler (Sampler): Base sampler.
        dataset (Dataset): Dataset providing data information.
        batch_size (int): Size of mini-batch.
        drop_last (bool): If ``True``, the sampler will drop the last batch if
            its size would be less than ``batch_size``.
        aspect_ratios (dict): The predefined aspect ratios.
    """

    def __init__(self,
                 sampler: Sampler,
                 dataset: Dataset,
                 batch_size: int,
                 drop_last: bool = False
                ) -> None:
        if not isinstance(sampler, Sampler):
            raise TypeError('sampler should be an instance of ``Sampler``, '
                            f'but got {sampler}')
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError('batch_size should be a positive integer value, '
                             f'but got batch_size={batch_size}')
        self.sampler = sampler
        self.dataset = dataset
        self.batch_size = batch_size
        self.drop_last = drop_last

        # buckets for each aspect ratio
        self.bucket = {'image':[], 'video':[]}

    def __iter__(self):
        for idx in self.sampler:
            content_type = self.dataset.dataset[idx].get('type', 'image')
            self.bucket[content_type].append(idx)

            # yield a batch of indices in the same aspect ratio group
            if len(self.bucket['video']) == self.batch_size:
                bucket = self.bucket['video']
                yield bucket[:]
                del bucket[:]
            elif len(self.bucket['image']) == self.batch_size:
                bucket = self.bucket['image']
                yield bucket[:]
                del bucket[:]


class ImageVideoDataset(Dataset):
    def __init__(
        self,
        ann_path, data_root=None,
        video_sample_size=512, video_sample_stride=4, video_sample_n_frames=16,
        image_sample_size=512,
        video_repeat=0,
        text_drop_ratio=0.1,
        enable_bucket=False,
        video_length_drop_start=0.0, 
        video_length_drop_end=1.0,
        enable_inpaint=False,
        return_file_name=False,
    ):
        # Loading annotations from files
        print(f"loading annotations from {ann_path} ...")
        if ann_path.endswith('.csv'):
            with open(ann_path, 'r') as csvfile:
                dataset = list(csv.DictReader(csvfile))
        elif ann_path.endswith('.json'):
            dataset = json.load(open(ann_path))
    
        self.data_root = data_root

        # It's used to balance num of images and videos.
        if video_repeat > 0:
            self.dataset = []
            for data in dataset:
                if data.get('type', 'image') != 'video':
                    self.dataset.append(data)
                    
            for _ in range(video_repeat):
                for data in dataset:
                    if data.get('type', 'image') == 'video':
                        self.dataset.append(data)
        else:
            self.dataset = dataset
        del dataset

        self.length = len(self.dataset)
        print(f"data scale: {self.length}")
        # TODO: enable bucket training
        self.enable_bucket = enable_bucket
        self.text_drop_ratio = text_drop_ratio
        self.enable_inpaint = enable_inpaint
        self.return_file_name = return_file_name

        self.video_length_drop_start = video_length_drop_start
        self.video_length_drop_end = video_length_drop_end

        # Video params
        self.video_sample_stride    = video_sample_stride
        self.video_sample_n_frames  = video_sample_n_frames
        self.video_sample_size = tuple(video_sample_size) if not isinstance(video_sample_size, int) else (video_sample_size, video_sample_size)
        self.video_transforms = transforms.Compose(
            [
                transforms.Resize(min(self.video_sample_size)),
                transforms.CenterCrop(self.video_sample_size),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )

        # Image params
        self.image_sample_size  = tuple(image_sample_size) if not isinstance(image_sample_size, int) else (image_sample_size, image_sample_size)
        self.image_transforms   = transforms.Compose([
            transforms.Resize(min(self.image_sample_size)),
            transforms.CenterCrop(self.image_sample_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5],[0.5, 0.5, 0.5])
        ])

        self.larger_side_of_image_and_video = max(min(self.image_sample_size), min(self.video_sample_size))

    def get_batch(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        
        if data_info.get('type', 'image')=='video':
            video_id, text = data_info['file_path'], data_info['text']

            if self.data_root is None:
                video_dir = video_id
            else:
                video_dir = os.path.join(self.data_root, video_id)

            with VideoReader_contextmanager(video_dir, num_threads=2) as video_reader:
                min_sample_n_frames = min(
                    self.video_sample_n_frames, 
                    int(len(video_reader) * (self.video_length_drop_end - self.video_length_drop_start) // self.video_sample_stride)
                )
                if min_sample_n_frames == 0:
                    raise ValueError(f"No Frames in video.")

                video_length = int(self.video_length_drop_end * len(video_reader))
                clip_length = min(video_length, (min_sample_n_frames - 1) * self.video_sample_stride + 1)
                start_idx   = random.randint(int(self.video_length_drop_start * video_length), video_length - clip_length) if video_length != clip_length else 0
                batch_index = np.linspace(start_idx, start_idx + clip_length - 1, min_sample_n_frames, dtype=int)

                try:
                    sample_args = (video_reader, batch_index)
                    pixel_values = func_timeout(
                        VIDEO_READER_TIMEOUT, get_video_reader_batch, args=sample_args
                    )
                    resized_frames = []
                    for i in range(len(pixel_values)):
                        frame = pixel_values[i]
                        resized_frame = resize_frame(frame, self.larger_side_of_image_and_video)
                        resized_frames.append(resized_frame)
                    pixel_values = np.array(resized_frames)
                except FunctionTimedOut:
                    raise ValueError(f"Read {idx} timeout.")
                except Exception as e:
                    raise ValueError(f"Failed to extract frames from video. Error is {e}.")

                if not self.enable_bucket:
                    pixel_values = torch.from_numpy(pixel_values).permute(0, 3, 1, 2).contiguous()
                    pixel_values = pixel_values / 255.
                    del video_reader
                else:
                    pixel_values = pixel_values

                if not self.enable_bucket:
                    pixel_values = self.video_transforms(pixel_values)
                
                # Random use no text generation
                if random.random() < self.text_drop_ratio:
                    text = ''
            return pixel_values, text, 'video', video_dir
        else:
            image_path, text = data_info['file_path'], data_info['text']
            if self.data_root is not None:
                image_path = os.path.join(self.data_root, image_path)
            image = Image.open(image_path).convert('RGB')
            if not self.enable_bucket:
                image = self.image_transforms(image).unsqueeze(0)
            else:
                image = np.expand_dims(np.array(image), 0)
            if random.random() < self.text_drop_ratio:
                text = ''
            return image, text, 'image', image_path

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        data_type = data_info.get('type', 'image')
        while True:
            sample = {}
            try:
                data_info_local = self.dataset[idx % len(self.dataset)]
                data_type_local = data_info_local.get('type', 'image')
                if data_type_local != data_type:
                    raise ValueError("data_type_local != data_type")

                pixel_values, name, data_type, file_path = self.get_batch(idx)
                sample["pixel_values"] = pixel_values
                sample["text"] = name
                sample["data_type"] = data_type
                sample["idx"] = idx
                if self.return_file_name:
                    sample["file_name"] = os.path.basename(file_path)
                
                if len(sample) > 0:
                    break
            except Exception as e:
                print(e, self.dataset[idx % len(self.dataset)])
                idx = random.randint(0, self.length-1)

        if self.enable_inpaint and not self.enable_bucket:
            mask = get_random_mask(pixel_values.size())
            mask_pixel_values = pixel_values * (1 - mask) + torch.ones_like(pixel_values) * -1 * mask
            sample["mask_pixel_values"] = mask_pixel_values
            sample["mask"] = mask

            clip_pixel_values = sample["pixel_values"][0].permute(1, 2, 0).contiguous()
            clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
            sample["clip_pixel_values"] = clip_pixel_values

        return sample



class RefConditionVideoDataset(Dataset):
    """Dataset for loading videos with reference image and condition video.
    
    JSON format:
    {
        "input_video": "path/to/condition_video.mp4",  # condition video
        "gt_video": "path/to/target_video.mp4",        # target video (ground truth)
        "ref_img": "path/to/reference_image.png",      # reference image
        "prompt": "text prompt",
        "description": "optional description"
    }
    
    Args:
        ann_path: Path to directory containing JSON annotation files, or a single JSON file with a list of annotations.
        data_root: Optional root directory to prepend to paths in JSON.
        video_sample_size: Target video size (height, width) or single int for square.
        video_sample_stride: Stride for sampling video frames.
        video_sample_n_frames: Number of frames to sample from video.
        text_drop_ratio: Probability of dropping text for classifier-free guidance.
        enable_bucket: Whether to enable bucket training (returns raw numpy arrays).
        video_length_drop_start: Start ratio for video length dropping.
        video_length_drop_end: End ratio for video length dropping.
    """
    
    def __init__(
        self,
        ann_path,
        data_root=None,
        video_sample_size_h=480,
        video_sample_size_w=832,
        video_sample_stride=4,
        video_sample_n_frames=81,
        text_drop_ratio=0.1,
        enable_bucket=False,
        video_length_drop_start=0.0,
        video_length_drop_end=1.0,
    ):
        # Loading annotations from files
        print(f"Loading annotations from {ann_path} ...")
        
        self.dataset = []
        if os.path.isdir(ann_path):
            # Load all JSON files from directory using glob
            json_files = sorted(glob.glob(os.path.join(ann_path, '*.json')))
            for json_path in json_files:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    data['type'] = 'video'
                    self.dataset.append(data)
        elif ann_path.endswith('.json'):
            # Load single JSON file (could be a list or single item)
            with open(ann_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for item in data:
                        item['type'] = 'video'
                    self.dataset = data
                else:
                    data['type'] = 'video'
                    self.dataset = [data]
        
        self.data_root = data_root
        self.length = len(self.dataset)
        print(f"Data scale: {self.length}")
        
        self.enable_bucket = enable_bucket
        self.text_drop_ratio = text_drop_ratio
        self.video_length_drop_start = video_length_drop_start
        self.video_length_drop_end = video_length_drop_end
        
        # Video params
        self.video_sample_stride = video_sample_stride
        self.video_sample_n_frames = video_sample_n_frames
        # self.video_sample_size = tuple(video_sample_size) if not isinstance(video_sample_size, int) else (video_sample_size, video_sample_size)
        self.video_sample_size = (video_sample_size_h,video_sample_size_w)
        
        self.video_transforms = transforms.Compose([
            transforms.Resize(min(self.video_sample_size)),
            transforms.CenterCrop(self.video_sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
        
        self.larger_side_of_image_and_video = max(min(self.video_sample_size), min(self.video_sample_size))
    
    def _get_video_path(self, path):
        """Get full video path, considering data_root."""
        if self.data_root is not None and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path
    
    def _load_video_frames(self, video_path, batch_index):
        """Load video frames at specified indices."""
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            try:
                sample_args = (video_reader, batch_index)
                pixel_values = func_timeout(
                    VIDEO_READER_TIMEOUT, get_video_reader_batch, args=sample_args
                )
                resized_frames = []
                for i in range(len(pixel_values)):
                    frame = pixel_values[i]
                    resized_frame = resize_frame(frame, self.larger_side_of_image_and_video)
                    resized_frames.append(resized_frame)
                return np.array(resized_frames)
            except FunctionTimedOut:
                raise ValueError(f"Read video timeout: {video_path}")
            except Exception as e:
                raise ValueError(f"Failed to extract frames from video {video_path}. Error: {e}")
    
    def _load_reference_image(self, image_path, batch_index):
        """Load reference image and repeat to match batch_index length."""
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        # Resize image to match video size
        image_resized = resize_frame(image_np, self.larger_side_of_image_and_video)
        # Repeat to create fake video with same frame count as batch_index
        num_frames = len(batch_index)
        ref_video = np.tile(image_resized[np.newaxis, ...], (num_frames, 1, 1, 1))
        return ref_video
    
    def _get_video_length(self, video_path):
        """Get the number of frames in a video without loading all frames."""
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            return len(video_reader)
    
    def get_batch(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        
        # Get paths from JSON
        # Note: input_video in JSON is actually condition_video
        # gt_video in JSON is the target video (pixel_values)
        gt_video_path = self._get_video_path(data_info['gt_video'])
        condition_video_path = self._get_video_path(data_info['input_video'])
        ref_image_path = self._get_video_path(data_info['ref_img'])
        text = data_info.get('prompt', data_info.get('text', ''))
        
        # 固定输出 video_sample_n_frames 帧（默认 81 帧）
        target_frames = self.video_sample_n_frames  # 目标帧数，默认 81
        
        # 获取两个视频的帧数，取最小值
        gt_video_length = self._get_video_length(gt_video_path)
        condition_video_length = self._get_video_length(condition_video_path)
        min_length = min(gt_video_length, condition_video_length, target_frames)
        
        if min_length == 0:
            raise ValueError(f"Video has 0 frames: gt={gt_video_path}, condition={condition_video_path}")
        
        # 两个视频都截取到 min_length 帧
        batch_index = np.arange(min_length, dtype=int)
        gt_pixel_values = self._load_video_frames(gt_video_path, batch_index)
        condition_pixel_values = self._load_video_frames(condition_video_path, batch_index)
        
        # 如果不够 target_frames，用最后一帧填充到 target_frames
        if min_length < target_frames:
            pad_count = target_frames - min_length
            # gt_video 填充
            gt_last_frame = gt_pixel_values[-1:, ...]
            gt_pixel_values = np.concatenate(
                [gt_pixel_values, np.tile(gt_last_frame, (pad_count, 1, 1, 1))], axis=0
            )
            # condition_video 填充
            cond_last_frame = condition_pixel_values[-1:, ...]
            condition_pixel_values = np.concatenate(
                [condition_pixel_values, np.tile(cond_last_frame, (pad_count, 1, 1, 1))], axis=0
            )
        
        # reference_image 固定重复到 target_frames 帧
        target_batch_index = np.arange(target_frames, dtype=int)
        ref_pixel_values = self._load_reference_image(ref_image_path, target_batch_index)
        
        if not self.enable_bucket:
            # Convert to tensor and normalize
            gt_pixel_values = torch.from_numpy(gt_pixel_values).permute(0, 3, 1, 2).contiguous()
            gt_pixel_values = gt_pixel_values / 255.
            gt_pixel_values = self.video_transforms(gt_pixel_values)
            
            condition_pixel_values = torch.from_numpy(condition_pixel_values).permute(0, 3, 1, 2).contiguous()
            condition_pixel_values = condition_pixel_values / 255.
            condition_pixel_values = self.video_transforms(condition_pixel_values)
            
            ref_pixel_values = torch.from_numpy(ref_pixel_values).permute(0, 3, 1, 2).contiguous()
            ref_pixel_values = ref_pixel_values / 255.
            ref_pixel_values = self.video_transforms(ref_pixel_values)
        
        # Random text drop for classifier-free guidance
        if random.random() < self.text_drop_ratio:
            text = ''
        
        return gt_pixel_values, condition_pixel_values, ref_pixel_values, text, 'video', gt_video_path
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        
        while True:
            sample = {}
            try:
                gt_pixel_values, condition_pixel_values, ref_pixel_values, text, data_type, file_path = self.get_batch(idx)
                
                sample["pixel_values"] = gt_pixel_values  # Target video (gt_video)
                sample["condition_video"] = condition_pixel_values  # Condition video (input_video in JSON)
                sample["reference_image"] = ref_pixel_values  # Reference2 image expanded to video
                sample["text"] = text
                sample["data_type"] = data_type
                sample["idx"] = idx
                
                if len(sample) > 0:
                    break
            except Exception as e:
                print(f"Error loading sample {idx}: {e}, {self.dataset[idx % len(self.dataset)]}")
                idx = random.randint(0, self.length - 1)
        
        return sample
    
class PretrainVideoDataset(Dataset):
    """简单的视频预训练数据集，只加载视频和文本。
    
    JSON format (列表格式):
    [
        {
            "file_path": "/path/to/video.mp4",
            "text": "The video features a woman...",
            "type": "video"
        },
        ...
    ]
    
    Returns:
        sample["pixel_values"]: 视频 tensor [F, C, H, W]
        sample["text"]: prompt 文本
        sample["data_type"]: "video"
        sample["idx"]: 样本索引
    """
    
    def __init__(
        self,
        ann_path,
        data_root=None,
        video_sample_size_h=480,
        video_sample_size_w=832,
        video_sample_stride=4,
        video_sample_n_frames=81,
        text_drop_ratio=0.1,
        enable_bucket=False,
        video_length_drop_start=0.0,
        video_length_drop_end=1.0,
    ):
        # Loading annotations from files
        print(f"Loading annotations from {ann_path} ...")
        
        self.dataset = []
        if os.path.isdir(ann_path):
            # Load all JSON files from directory using glob
            json_files = sorted(glob.glob(os.path.join(ann_path, '*.json')))
            for json_path in json_files:
                with open(json_path, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.dataset.extend(data)
                    else:
                        self.dataset.append(data)
        elif ann_path.endswith('.json'):
            # Load single JSON file (could be a list or single item)
            with open(ann_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    self.dataset = data
                else:
                    self.dataset = [data]
        
        # 确保每个 item 都有 type 字段
        for item in self.dataset:
            if 'type' not in item:
                item['type'] = 'video'
        
        self.data_root = data_root
        self.length = len(self.dataset)
        print(f"Data scale: {self.length}")
        
        self.enable_bucket = enable_bucket
        self.text_drop_ratio = text_drop_ratio
        self.video_length_drop_start = video_length_drop_start
        self.video_length_drop_end = video_length_drop_end
        
        # Video params
        self.video_sample_stride = video_sample_stride
        self.video_sample_n_frames = video_sample_n_frames
        self.video_sample_size = (video_sample_size_h, video_sample_size_w)
        
        self.video_transforms = transforms.Compose([
            transforms.Resize(min(self.video_sample_size)),
            transforms.CenterCrop(self.video_sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
        
        self.larger_side_of_image_and_video = max(min(self.video_sample_size), min(self.video_sample_size))
    
    def _get_video_path(self, path):
        """Get full video path, considering data_root."""
        if self.data_root is not None and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path
    
    def _load_video_frames(self, video_path, batch_index):
        """Load video frames at specified indices."""
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            try:
                sample_args = (video_reader, batch_index)
                pixel_values = func_timeout(
                    VIDEO_READER_TIMEOUT, get_video_reader_batch, args=sample_args
                )
                resized_frames = []
                for i in range(len(pixel_values)):
                    frame = pixel_values[i]
                    resized_frame = resize_frame(frame, self.larger_side_of_image_and_video)
                    resized_frames.append(resized_frame)
                return np.array(resized_frames)
            except FunctionTimedOut:
                raise ValueError(f"Read video timeout: {video_path}")
            except Exception as e:
                raise ValueError(f"Failed to extract frames from video {video_path}. Error: {e}")
    
    def _get_video_length(self, video_path):
        """Get the number of frames in a video without loading all frames."""
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            return len(video_reader)
    
    def get_batch(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        
        # 从 JSON 获取视频路径和文本
        video_path = self._get_video_path(data_info['file_path'])
        text = data_info.get('text', '')
        
        # 获取视频帧数
        video_length = self._get_video_length(video_path)
        
        if video_length == 0:
            raise ValueError(f"Video has 0 frames: {video_path}")
        
        # 计算采样的帧索引
        target_frames = self.video_sample_n_frames
        
        # 根据 video_length_drop_start/end 截取视频范围
        start_frame = int(video_length * self.video_length_drop_start)
        end_frame = int(video_length * self.video_length_drop_end)
        available_frames = end_frame - start_frame
        
        if available_frames <= 0:
            available_frames = video_length
            start_frame = 0
        
        # 使用 stride 采样，如果帧数不够就用所有帧
        if available_frames >= target_frames * self.video_sample_stride:
            # 有足够的帧，用 stride 采样
            batch_index = np.arange(start_frame, start_frame + target_frames * self.video_sample_stride, self.video_sample_stride)
        elif available_frames >= target_frames:
            # 帧数够但不够 stride，均匀采样
            batch_index = np.linspace(start_frame, end_frame - 1, target_frames, dtype=int)
        else:
            # 帧数不够，取所有帧然后填充
            batch_index = np.arange(start_frame, end_frame, dtype=int)
        
        # 加载视频帧
        pixel_values = self._load_video_frames(video_path, batch_index)
        
        # 如果不够 target_frames，用最后一帧填充
        if len(pixel_values) < target_frames:
            pad_count = target_frames - len(pixel_values)
            last_frame = pixel_values[-1:, ...]
            pixel_values = np.concatenate(
                [pixel_values, np.tile(last_frame, (pad_count, 1, 1, 1))], axis=0
            )
        
        if not self.enable_bucket:
            # Convert to tensor and normalize
            pixel_values = torch.from_numpy(pixel_values).permute(0, 3, 1, 2).contiguous()
            pixel_values = pixel_values / 255.
            pixel_values = self.video_transforms(pixel_values)
        
        # Random text drop for classifier-free guidance
        if random.random() < self.text_drop_ratio:
            text = ''
        
        return pixel_values, text, 'video', video_path
    
    def __len__(self):
        return self.length
    
    def __getitem__(self, idx):
        while True:
            sample = {}
            try:
                pixel_values, text, data_type, file_path = self.get_batch(idx)
                
                sample["pixel_values"] = pixel_values  # 视频
                sample["text"] = text  # prompt
                sample["data_type"] = data_type
                sample["idx"] = idx
                
                break
            except Exception as e:
                print(f"Error loading sample {idx}: {e}, {self.dataset[idx % len(self.dataset)]}")
                idx = random.randint(0, self.length - 1)
        
        return sample

    