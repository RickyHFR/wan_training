import csv
import gc
import io
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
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
import glob
from tqdm import tqdm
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
        # self.bucket = {'image':[], 'video':[]}
        self.bucket = {'video':[]}

    def __iter__(self):
        for idx in self.sampler:
            content_type = self.dataset.dataset[idx].get('type', 'video')
            self.bucket[content_type].append(idx)

            # yield a batch of indices in the same aspect ratio group
            if len(self.bucket['video']) == self.batch_size:
                bucket = self.bucket['video']
                yield bucket[:]
                del bucket[:]
            # elif len(self.bucket['image']) == self.batch_size:
            #     bucket = self.bucket['image']
            #     yield bucket[:]
            #     del bucket[:]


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
    def __init__(
        self,
        ann_path, data_root=None,
        video_sample_size=None, video_sample_stride=4, video_sample_n_frames=16,
        video_sample_size_h=480, video_sample_size_w=832,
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
        dataset = self._load_annotations(ann_path)

        self.data_root = data_root

        # It's used to balance num of images and videos.
        if video_repeat > 0:
            self.dataset = []
            for data in dataset:
                if data.get('type', 'video') != 'video':
                    self.dataset.append(data)

            for _ in range(video_repeat):
                for data in dataset:
                    if data.get('type', 'video') == 'video':
                        self.dataset.append(data)
        else:
            self.dataset = dataset
        del dataset

        self.length = len(self.dataset)
        print(f"data scale: {self.length}")
        self.enable_bucket = enable_bucket
        self.text_drop_ratio = text_drop_ratio
        self.enable_inpaint = enable_inpaint
        self.return_file_name = return_file_name

        self.video_length_drop_start = video_length_drop_start
        self.video_length_drop_end = video_length_drop_end

        # Handle both video_sample_size (legacy) and video_sample_size_h/w
        if video_sample_size is not None:
            if isinstance(video_sample_size, int):
                video_sample_size_h = video_sample_size
                video_sample_size_w = video_sample_size
            else:
                video_sample_size_h, video_sample_size_w = video_sample_size[0], video_sample_size[1]

        # Video params
        self.video_sample_stride = video_sample_stride
        self.video_sample_n_frames = video_sample_n_frames
        self.video_sample_size_h = video_sample_size_h
        self.video_sample_size_w = video_sample_size_w
        self.video_sample_size = (video_sample_size_h, video_sample_size_w)
        self.video_transforms = transforms.Compose(
            [
                transforms.Resize((video_sample_size_h, video_sample_size_w)),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
            ]
        )

        # Image params
        self.image_sample_size = tuple(image_sample_size) if not isinstance(image_sample_size, int) else (image_sample_size, image_sample_size)
        self.image_transforms = transforms.Compose([
            transforms.Resize((video_sample_size_h, video_sample_size_w)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

    def _load_annotations(self, ann_path):
        """Load annotations from a JSON file, a directory of JSON files, or a CSV file."""
        dataset = []

        if os.path.isdir(ann_path):
            json_files = sorted(glob.glob(os.path.join(ann_path, '*.json')))
            print(f"[RefConditionVideoDataset] Found {len(json_files)} JSON files in directory: {ann_path}")
            for json_file in json_files:
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            dataset.extend(data)
                        else:
                            dataset.append(data)
                except Exception as e:
                    print(f"[WARNING] Failed to load {json_file}: {e}")
        elif ann_path.endswith('.json'):
            with open(ann_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    dataset.extend(data)
                else:
                    dataset.append(data)
        elif ann_path.endswith('.csv'):
            with open(ann_path, 'r') as csvfile:
                dataset = list(csv.DictReader(csvfile))
        else:
            raise ValueError(f"Unsupported annotation path: {ann_path}. Must be a JSON file, CSV file, or directory.")

        return dataset

    def _get_full_path(self, path):
        """Get full file path considering data_root."""
        if path is None:
            return None
        if self.data_root is not None and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path

    def _load_video_frames(self, video_path):
        """Load video frames, resize to target size, and pad/truncate to target frame count."""
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            video_length = len(video_reader)
            if video_length == 0:
                raise ValueError(f"Video has 0 frames: {video_path}")

            start_frame = int(video_length * self.video_length_drop_start)
            end_frame = int(video_length * self.video_length_drop_end)
            available_frames = end_frame - start_frame

            if available_frames <= 0:
                available_frames = video_length
                start_frame = 0
                end_frame = video_length

            target_frames = self.video_sample_n_frames
            if available_frames >= target_frames * self.video_sample_stride:
                batch_index = np.arange(start_frame, start_frame + target_frames * self.video_sample_stride, self.video_sample_stride)
            elif available_frames >= target_frames:
                batch_index = np.linspace(start_frame, end_frame - 1, target_frames, dtype=int)
            else:
                batch_index = np.arange(start_frame, end_frame, dtype=int)

            try:
                pixel_values = func_timeout(
                    VIDEO_READER_TIMEOUT, get_video_reader_batch, args=(video_reader, batch_index)
                )
            except FunctionTimedOut:
                raise ValueError(f"Read video timeout: {video_path}")
            except Exception as e:
                raise ValueError(f"Failed to extract frames from video {video_path}: {e}")

        # Resize frames
        resized_frames = []
        for frame in pixel_values:
            resized_f = cv2.resize(frame, (self.video_sample_size_w, self.video_sample_size_h), interpolation=cv2.INTER_LINEAR)
            resized_frames.append(resized_f)
        pixel_values = np.array(resized_frames)

        # Pad to target_frames if needed
        if len(pixel_values) < target_frames:
            pad_count = target_frames - len(pixel_values)
            last_frame = pixel_values[-1:, ...]
            pixel_values = np.concatenate(
                [pixel_values, np.tile(last_frame, (pad_count, 1, 1, 1))], axis=0
            )

        return pixel_values

    def get_batch(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]

        # Support both old format (file_path/text) and new format (gt_video/input_video/ref_img/prompt)
        gt_video_path = self._get_full_path(
            data_info.get('gt_video') or data_info.get('file_path')
        )
        input_video_path = self._get_full_path(data_info.get('input_video'))
        ref_img_path = self._get_full_path(data_info.get('ref_img'))
        text = data_info.get('prompt') or data_info.get('text', '')

        if gt_video_path is None:
            raise ValueError(f"No video path found in annotation: {data_info}")

        # Load ground truth video frames
        pixel_values_np = self._load_video_frames(gt_video_path)
        pixel_values = torch.from_numpy(pixel_values_np).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.
        pixel_values = self.video_transforms(pixel_values)

        # Load condition video (input_video), falling back to zeros if unavailable
        if input_video_path is not None and os.path.exists(input_video_path):
            condition_np = self._load_video_frames(input_video_path)
            condition_video = torch.from_numpy(condition_np).permute(0, 3, 1, 2).contiguous()
            condition_video = condition_video / 255.
            condition_video = self.video_transforms(condition_video)
        else:
            condition_video = torch.zeros_like(pixel_values)

        # Load reference image, repeating to video length; falling back to zeros if unavailable
        if ref_img_path is not None and os.path.exists(ref_img_path):
            ref_img = Image.open(ref_img_path).convert('RGB')
            ref_img_tensor = self.image_transforms(ref_img)  # (C, H, W)
            reference_image = ref_img_tensor.unsqueeze(0).repeat(self.video_sample_n_frames, 1, 1, 1)  # (F, C, H, W)
        else:
            reference_image = torch.zeros_like(pixel_values)

        # Random text drop for classifier-free guidance
        if random.random() < self.text_drop_ratio:
            text = ''

        return pixel_values, condition_video, reference_image, text, gt_video_path

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        while True:
            sample = {}
            try:
                pixel_values, condition_video, reference_image, text, file_path = self.get_batch(idx)
                sample["pixel_values"] = pixel_values
                sample["condition_video"] = condition_video
                sample["reference_image"] = reference_image
                sample["text"] = text
                sample["data_type"] = 'video'
                sample["idx"] = idx
                if self.return_file_name:
                    sample["file_name"] = os.path.basename(file_path)

                if len(sample) > 0:
                    break
            except Exception as e:
                print(e, self.dataset[idx % len(self.dataset)])
                idx = random.randint(0, self.length - 1)

        return sample


class PretrainVideoDataset(Dataset):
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
        if isinstance(ann_path, str):
            ann_paths = [ann_path]
        elif isinstance(ann_path, list):
            ann_paths = ann_path
        else:
            raise ValueError(f"ann_path must be str or list of str, got {type(ann_path)}")
        # Loading annotations from files
        print(f"loading annotations from {ann_path} ...")

        # Load all JSON files from multiple sources
        self.dataset = []
        loaded_data_len=0
        for path in ann_paths:
            loaded_data = self._load_single_source(path)
            self.dataset.extend(loaded_data)
            loaded_data_len += len(loaded_data)
            print(f"  Loaded {len(loaded_data)} samples from {path}")
        print(f"  -------------------- Total loaded samples: {loaded_data_len} ----------------------")
        # 确保每个 item 都有 type 字段
        for item in self.dataset:
            if 'type' not in item:
                item['type'] = 'video'

        self.data_root = data_root
        
        # 检查视频文件是否存在，过滤掉不存在的（多线程并行加速）
        print(f"  [INFO] Checking video file existence with 50 threads...")
        
        def check_video_exists(item):
            """检查单个视频是否存在，返回 (item, exists)"""
            video_path = item.get('file_path', '')
            if data_root is not None and not os.path.isabs(video_path):
                video_path = os.path.join(data_root, video_path)
            return (item, os.path.exists(video_path))
        
        valid_dataset = []
        missing_count = 0
        
        # 使用 map 流式处理，避免一次性创建所有 future 导致内存爆炸
        # with ThreadPoolExecutor(max_workers=50) as executor:
        #     for item, exists in tqdm(executor.map(check_video_exists, self.dataset), 
        #                              total=len(self.dataset), desc="Checking videos"):
        #         if exists:
        #             valid_dataset.append(item)
        #         else:
        #             missing_count += 1
        
        # if missing_count > 0:
        #     print(f"  [INFO] Removed {missing_count} samples with missing videos, {len(valid_dataset)} samples remaining")
        # self.dataset = valid_dataset
        
        self.length = len(self.dataset)
        print(f"Data scale: {self.length}")
        

        # if ann_path.endswith('.csv'):
        #     with open(ann_path, 'r') as csvfile:
        #         dataset = list(csv.DictReader(csvfile))
        # elif ann_path.endswith('.json'):
        #     dataset = json.load(open(ann_path))
    





        # TODO: enable bucket training
        self.enable_bucket = enable_bucket
        self.text_drop_ratio = text_drop_ratio
        self.video_length_drop_start = video_length_drop_start
        self.video_length_drop_end = video_length_drop_end
        
        # Video params
        self.video_sample_stride = video_sample_stride
        self.video_sample_n_frames = video_sample_n_frames
        self.video_sample_size = (video_sample_size_h, video_sample_size_w)
        self.video_sample_size_w=video_sample_size_w
        self.video_sample_size_h=video_sample_size_h


        self.video_length_drop_start = video_length_drop_start
        self.video_length_drop_end = video_length_drop_end
        self.video_transforms = transforms.Compose(
            [
                transforms.Resize((video_sample_size_h, video_sample_size_w)),  # 强制 resize 到指定高宽
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                    inplace=True,
                ),
            ]
        )


        # self.larger_side_of_image_and_video = max(min(self.image_sample_size), min(self.video_sample_size))

        
    def rand_another(self, idx=None):
        """返回一个随机的索引来替换失败的样本。"""
        new_idx = random.randint(0, self.length - 1)
        if idx is not None and new_idx == idx and self.length > 1:
            new_idx = (new_idx + 1) % self.length
        return new_idx
    
    def _load_single_source(self, path):
        """Load JSON data from a single file or directory.
        
        统一处理两种 JSON 格式：
        1. 单个样本: {}
        2. 多个样本: [{}, {}, ...]
        
        Args:
            path: Can be:
                - A single JSON file: "/path/to/data.json"
                - A directory containing JSON files: "/path/to/json_dir/"
        
        Returns:
            List of data items loaded from the source
        """
        dataset = []
        
        if os.path.isdir(path):
            # Load all JSON files from directory
            json_files = sorted(glob.glob(os.path.join(path, '*.json')))
            print(f"[PretrainDataset] Found {len(json_files)} JSON files in directory: {path}")
            for json_file in json_files:
                try:
                    with open(json_file, 'r') as f:
                        data = json.load(f)
                        # 统一处理：如果是列表就展开，如果是单个对象就添加
                        if isinstance(data, list):
                            dataset.extend(data)
                            print(f"    Loaded {len(data)} samples from {os.path.basename(json_file)}")
                        else:
                            dataset.append(data)
                            print(f"    Loaded 1 sample from {os.path.basename(json_file)}")
                except json.JSONDecodeError as e:
                    print(f"    [WARNING] Invalid JSON in {json_file}: {e}")
                except Exception as e:
                    print(f"    [WARNING] Failed to load {json_file}: {e}")
        elif path.endswith('.json'):
            # Load single JSON file
            try:
                with open(path, 'r') as f:
                    data = json.load(f)
                    # 统一处理：如果是列表就展开，如果是单个对象就添加
                    if isinstance(data, list):
                        dataset.extend(data)
                        print(f"  [PretrainDataset] Loaded {len(data)} samples from {os.path.basename(path)}")
                    else:
                        dataset.append(data)
                        print(f"  [PretrainDataset] Loaded 1 sample from {os.path.basename(path)}")
            except json.JSONDecodeError as e:
                print(f"  [WARNING] Invalid JSON in {path}: {e}")
            except Exception as e:
                print(f"  [WARNING] Failed to load {path}: {e}")
        else:
            raise ValueError(f"Invalid path: {path}. Must be a JSON file or directory.")
        
        return dataset
    
    def _get_video_length(self, video_path):
        """Get the number of frames in a video without loading all frames."""
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            return len(video_reader)
        
    def _get_video_path(self, path):
        """Get full video path, considering data_root."""
        if self.data_root is not None and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path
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
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            pixel_values = get_video_reader_batch(video_reader,batch_index)
        # pixel_values = self._load_video_frames(video_path, batch_index)
        # video_sample_size_h
        # video_sample_size_w
        resized_pixel_values = []
        for frame in pixel_values:
            # 使用 cv2 快速缩放原始 numpy 帧，保持 (H, W, C)
            resized_f = cv2.resize(frame, (self.video_sample_size_w, self.video_sample_size_h), interpolation=cv2.INTER_LINEAR)
            resized_pixel_values.append(resized_f)
        pixel_values = np.array(resized_pixel_values)

        first_frame_raw = torch.from_numpy(pixel_values[0]).to(torch.uint8)
        raw_video_tensor = torch.from_numpy(pixel_values).to(torch.uint8)
        
        # 如果不够 target_frames，用最后一帧填充
        if len(pixel_values) < target_frames:
            pad_count = target_frames - len(pixel_values)
            last_frame = pixel_values[-1:, ...]
            pixel_values = np.concatenate(
                [pixel_values, np.tile(last_frame, (pad_count, 1, 1, 1))], axis=0
            )
        
        
        # Convert to tensor and normalize
        pixel_values = torch.from_numpy(pixel_values).permute(0, 3, 1, 2).contiguous()
        pixel_values = pixel_values / 255.
        pixel_values = self.video_transforms(pixel_values)
        
        # Random text drop for classifier-free guidance
        if random.random() < self.text_drop_ratio:
            text = ''
        
        return pixel_values, text, 'video', video_path, first_frame_raw, raw_video_tensor   


    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        data_info = self.dataset[idx % len(self.dataset)]
        data_type = data_info.get('type', 'video')
        try_count=0
        while try_count<20:
            sample = {}
            try:

                data_info_local = self.dataset[idx % len(self.dataset)]
                data_type_local = data_info_local.get('type', 'video')
                if data_type_local != data_type:
                    raise ValueError("data_type_local != data_type")

                pixel_values, text, data_type, file_path, first_frame_raw, raw_video_tensor = self.get_batch(idx)
                sample["pixel_values"] = pixel_values
                sample["text"] = text
                sample["data_type"] = data_type
                sample["idx"] = idx
                # if self.return_file_name:
                sample["file_name"] = os.path.basename(file_path)
                sample["first_frame"] = first_frame_raw
                sample["raw_video_tensor"] = raw_video_tensor
                
                if len(sample) > 0:
                    break
            except Exception as e:
                print(e, self.dataset[idx % len(self.dataset)])
                idx = random.randint(0, self.length-1)
                try_count+=1

        # if self.enable_inpaint and not self.enable_bucket:
        #     mask = get_random_mask(pixel_values.size())
        #     mask_pixel_values = pixel_values * (1 - mask) + torch.ones_like(pixel_values) * -1 * mask
        #     sample["mask_pixel_values"] = mask_pixel_values
        #     sample["mask"] = mask

        #     clip_pixel_values = sample["pixel_values"][0].permute(1, 2, 0).contiguous()
        #     clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
        #     sample["clip_pixel_values"] = clip_pixel_values

        return sample


class ImageVideoControlDataset(Dataset):
    def __init__(
        self,
        ann_path, data_root=None,
        video_sample_size=512, video_sample_stride=4, video_sample_n_frames=16,
        image_sample_size=512,
        video_repeat=0,
        text_drop_ratio=0.1,
        enable_bucket=False,
        video_length_drop_start=0.1, 
        video_length_drop_end=0.9,
        enable_inpaint=False,
        enable_camera_info=False,
        return_file_name=False,
        enable_subject_info=False,
        padding_subject_info=True,
        enable_distortion=False,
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
        self.enable_camera_info = enable_camera_info
        self.enable_subject_info = enable_subject_info
        self.padding_subject_info = padding_subject_info
        
        self.enable_distortion = enable_distortion
        if self.enable_distortion:
            from ..utils.distortion_utils import apply_distortion
            self.apply_distortion = apply_distortion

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
        if self.enable_camera_info:
            self.video_transforms_camera = transforms.Compose(
                [
                    transforms.Resize(min(self.video_sample_size)),
                    transforms.CenterCrop(self.video_sample_size)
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
        video_id, text = data_info['file_path'], data_info['text']

        if data_info.get('type', 'image')=='video':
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
                    
                    distorted_pixel_values = pixel_values.clone()
                    if self.enable_distortion:
                        # pixel_values is (C, F, H, W)
                        distorted_numpy = self.apply_distortion(distorted_pixel_values.permute(1, 0, 2, 3).numpy())
                        distorted_pixel_values = torch.from_numpy(distorted_numpy).permute(1, 0, 2, 3).contiguous()

                    del video_reader
                else:
                    if self.enable_distortion:
                        # pixel_values is numpy (F, H, W, C) uint8
                        distorted_numpy = self.apply_distortion(pixel_values.copy())
                        distorted_pixel_values = distorted_numpy
                    else:
                        distorted_pixel_values = pixel_values.copy()
                    pixel_values = pixel_values

                if not self.enable_bucket:
                    pixel_values = self.video_transforms(pixel_values)
                
                # Random use no text generation
                if random.random() < self.text_drop_ratio:
                    text = ''

            control_video_id = data_info['control_file_path']
            
            if control_video_id is not None:
                if self.data_root is None:
                    control_video_id = control_video_id
                else:
                    control_video_id = os.path.join(self.data_root, control_video_id)
                
            if self.enable_camera_info:
                if control_video_id.lower().endswith('.txt'):
                    if not self.enable_bucket:
                        control_pixel_values = torch.zeros_like(pixel_values)

                        control_camera_values = process_pose_file(control_video_id, width=self.video_sample_size[1], height=self.video_sample_size[0])
                        control_camera_values = torch.from_numpy(control_camera_values).permute(0, 3, 1, 2).contiguous()
                        control_camera_values = F.interpolate(control_camera_values, size=(len(video_reader), control_camera_values.size(3)), mode='bilinear', align_corners=True)
                        control_camera_values = self.video_transforms_camera(control_camera_values)
                    else:
                        control_pixel_values = np.zeros_like(pixel_values)

                        control_camera_values = process_pose_file(control_video_id, width=self.video_sample_size[1], height=self.video_sample_size[0], return_poses=True)
                        control_camera_values = torch.from_numpy(np.array(control_camera_values)).unsqueeze(0).unsqueeze(0)
                        control_camera_values = F.interpolate(control_camera_values, size=(len(video_reader), control_camera_values.size(3)), mode='bilinear', align_corners=True)[0][0]
                        control_camera_values = np.array([control_camera_values[index] for index in batch_index])
                else:
                    if not self.enable_bucket:
                        control_pixel_values = torch.zeros_like(pixel_values)
                        control_camera_values = None
                    else:
                        control_pixel_values = np.zeros_like(pixel_values)
                        control_camera_values = None
            else:
                if control_video_id is not None:
                    with VideoReader_contextmanager(control_video_id, num_threads=2) as control_video_reader:
                        try:
                            sample_args = (control_video_reader, batch_index)
                            control_pixel_values = func_timeout(
                                VIDEO_READER_TIMEOUT, get_video_reader_batch, args=sample_args
                            )
                            resized_frames = []
                            for i in range(len(control_pixel_values)):
                                frame = control_pixel_values[i]
                                resized_frame = resize_frame(frame, self.larger_side_of_image_and_video)
                                resized_frames.append(resized_frame)
                            control_pixel_values = np.array(resized_frames)
                        except FunctionTimedOut:
                            raise ValueError(f"Read {idx} timeout.")
                        except Exception as e:
                            raise ValueError(f"Failed to extract frames from video. Error is {e}.")

                        if not self.enable_bucket:
                            control_pixel_values = torch.from_numpy(control_pixel_values).permute(0, 3, 1, 2).contiguous()
                            control_pixel_values = control_pixel_values / 255.
                            del control_video_reader
                        else:
                            control_pixel_values = control_pixel_values

                        if not self.enable_bucket:
                            control_pixel_values = self.video_transforms(control_pixel_values)
                else:
                    if not self.enable_bucket:
                        control_pixel_values = torch.zeros_like(pixel_values)
                    else:
                        control_pixel_values = np.zeros_like(pixel_values)
                control_camera_values = None
            
            if self.enable_subject_info:
                if not self.enable_bucket:
                    visual_height, visual_width = pixel_values.shape[-2:]
                else:
                    visual_height, visual_width = pixel_values.shape[1:3]

                subject_id = data_info.get('object_file_path', [])
                shuffle(subject_id)
                subject_images = []
                for i in range(min(len(subject_id), 4)):
                    subject_image = Image.open(subject_id[i])
                    width, height = subject_image.size
                    total_pixels = width * height

                    if self.padding_subject_info:
                        img = padding_image(subject_image, visual_width, visual_height)
                    else:
                        img = resize_image_with_target_area(subject_image, 1024 * 1024)

                    if random.random() < 0.5:
                        img = img.transpose(Image.FLIP_LEFT_RIGHT)
                    subject_images.append(np.array(img))
                if self.padding_subject_info:
                    subject_image = np.array(subject_images)
                else:
                    subject_image = subject_images
            else:
                subject_image = None

            # Pad to video_sample_n_frames by repeating last frame (enables batching)
            def _pad_to_n_frames(arr, n_frames):
                """Pad a video array to n_frames by repeating the last frame."""
                if isinstance(arr, np.ndarray):
                    if arr.shape[0] < n_frames:
                        pad_count = n_frames - arr.shape[0]
                        last_frame = arr[-1:]
                        arr = np.concatenate([arr, np.tile(last_frame, (pad_count,) + (1,) * (arr.ndim - 1))], axis=0)
                elif isinstance(arr, torch.Tensor):
                    if arr.shape[0] < n_frames:
                        pad_count = n_frames - arr.shape[0]
                        last_frame = arr[-1:]
                        arr = torch.cat([arr] + [last_frame] * pad_count, dim=0)
                return arr

            pixel_values = _pad_to_n_frames(pixel_values, self.video_sample_n_frames)
            distorted_pixel_values = _pad_to_n_frames(distorted_pixel_values, self.video_sample_n_frames)
            control_pixel_values = _pad_to_n_frames(control_pixel_values, self.video_sample_n_frames)

            return pixel_values, distorted_pixel_values, control_pixel_values, subject_image, control_camera_values, text, "video"
        else:
            image_path, text = data_info['file_path'], data_info['text']
            if self.data_root is not None:
                image_path = os.path.join(self.data_root, image_path)
            image = Image.open(image_path).convert('RGB')
            if not self.enable_bucket:
                image = self.image_transforms(image).unsqueeze(0)
                
                distorted_pixel_values = image.clone()
                if self.enable_distortion:
                    distorted_numpy = self.apply_distortion(distorted_pixel_values.permute(0, 2, 3, 1).numpy()) # (1, C, H, W) -> (1, H, W, C)
                    distorted_pixel_values = torch.from_numpy(distorted_numpy).permute(0, 3, 1, 2).contiguous()
            else:
                image = np.expand_dims(np.array(image), 0)
                if self.enable_distortion:
                    distorted_numpy = self.apply_distortion(image.copy())
                    distorted_pixel_values = distorted_numpy
                else:
                    distorted_pixel_values = image.copy()

            if random.random() < self.text_drop_ratio:
                text = ''

            control_image_id = data_info['control_file_path']

            if control_image_id is not None:
                if self.data_root is not None:
                    control_image_id = os.path.join(self.data_root, control_image_id)

                control_image = Image.open(control_image_id).convert('RGB')
                if not self.enable_bucket:
                    control_image = self.image_transforms(control_image).unsqueeze(0)
                else:
                    control_image = np.expand_dims(np.array(control_image), 0)
            else:
                if not self.enable_bucket:
                    control_image = torch.zeros_like(image)
                else:
                    control_image = np.zeros_like(image)
            
            if self.enable_subject_info:
                if not self.enable_bucket:
                    visual_height, visual_width = image.shape[-2:]
                else:
                    visual_height, visual_width = image.shape[1:3]

                subject_id = data_info.get('object_file_path', [])
                shuffle(subject_id)
                subject_images = []
                for i in range(min(len(subject_id), 4)):
                    subject_image = Image.open(subject_id[i]).convert('RGB')
                    width, height = subject_image.size
                    total_pixels = width * height

                    if self.padding_subject_info:
                        img = padding_image(subject_image, visual_width, visual_height)
                    else:
                        img = resize_image_with_target_area(subject_image, 1024 * 1024)

                    if random.random() < 0.5:
                        img = img.transpose(Image.FLIP_LEFT_RIGHT)
                    subject_images.append(np.array(img))
                if self.padding_subject_info:
                    subject_image = np.array(subject_images)
                else:
                    subject_image = subject_images
            else:
                subject_image = None

            return image, distorted_pixel_values, control_image, subject_image, None, text, 'image'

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

                pixel_values, distorted_pixel_values, control_pixel_values, subject_image, control_camera_values, name, data_type = self.get_batch(idx)

                sample["pixel_values"] = pixel_values
                sample["distorted_pixel_values"] = distorted_pixel_values
                sample["control_pixel_values"] = control_pixel_values
                sample["subject_image"] = subject_image
                sample["text"] = name
                sample["data_type"] = data_type
                sample["idx"] = idx

                if self.enable_camera_info:
                    sample["control_camera_values"] = control_camera_values

                if len(sample) > 0:
                    break
            except Exception as e:
                print(e, self.dataset[idx % len(self.dataset)])
                idx = random.randint(0, self.length-1)

        if self.enable_inpaint and not self.enable_bucket:
            mask = get_random_mask(pixel_values.size())
            mask_pixel_values = pixel_values * (1 - mask) + torch.zeros_like(pixel_values) * mask
            sample["mask_pixel_values"] = mask_pixel_values
            sample["mask"] = mask

            clip_pixel_values = sample["pixel_values"][0].permute(1, 2, 0).contiguous()
            clip_pixel_values = (clip_pixel_values * 0.5 + 0.5) * 255
            sample["clip_pixel_values"] = clip_pixel_values

        return sample


class ImageVideoSafetensorsDataset(Dataset):
    def __init__(
        self,
        ann_path,
        data_root=None,
    ):
        # Loading annotations from files
        print(f"loading annotations from {ann_path} ...")
        if ann_path.endswith('.json'):
            dataset = json.load(open(ann_path))

        self.data_root = data_root
        self.dataset = dataset
        self.length = len(self.dataset)
        print(f"data scale: {self.length}")

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self.data_root is None:
            path = self.dataset[idx]["file_path"]
        else:
            path = os.path.join(self.data_root, self.dataset[idx]["file_path"])
        state_dict = load_file(path)
        return state_dict


class TextDataset(Dataset):
    def __init__(self, ann_path, text_drop_ratio=0.0):
        print(f"loading annotations from {ann_path} ...")
        with open(ann_path, 'r') as f:
            self.dataset = json.load(f)
        self.length = len(self.dataset)
        print(f"data scale: {self.length}")
        self.text_drop_ratio = text_drop_ratio

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        while True:
            try:
                item = self.dataset[idx]
                text = item['text']

                # Randomly drop text (for classifier-free guidance)
                if random.random() < self.text_drop_ratio:
                    text = ''

                sample = {
                    "text": text,
                    "idx": idx
                }
                return sample

            except Exception as e:
                print(f"Error at index {idx}: {e}, retrying with random index...")
                idx = np.random.randint(0, self.length - 1)