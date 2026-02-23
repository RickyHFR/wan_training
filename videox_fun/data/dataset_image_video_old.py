import csv
import gc
import glob
import io
import json
import math
import os
import pickle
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


class ResumableRandomSampler(Sampler):
    """可恢复的随机采样器，支持从指定位置继续训练。
    
    Features:
    - 支持设置随机种子以保证可复现性
    - 支持从指定位置继续采样
    - 提供当前位置信息用于保存 checkpoint
    
    Usage:
        # 创建采样器
        sampler = ResumableRandomSampler(dataset, seed=42)
        
        # 从 checkpoint 恢复
        sampler.set_start_position(saved_position)
        sampler.set_epoch(saved_epoch)
        
        # 获取当前位置用于保存
        position = sampler.get_position()
        epoch = sampler.current_epoch
    """
    
    def __init__(self, data_source, seed=None):
        """
        Args:
            data_source: Dataset to sample from
            seed: Random seed for reproducibility. If None, uses random sampling.
        """
        self.data_source = data_source
        self.seed = seed
        self.current_epoch = 0
        self._start_position = 0
        self._current_position = 0
        self._indices = None
        self._generate_indices()
    
    def _generate_indices(self):
        """根据当前 epoch 生成打乱的索引列表。"""
        n = len(self.data_source)
        if self.seed is not None:
            # 使用 seed + epoch 生成确定性的打乱顺序
            g = torch.Generator()
            g.manual_seed(self.seed + self.current_epoch)
            self._indices = torch.randperm(n, generator=g).tolist()
        else:
            self._indices = torch.randperm(n).tolist()
    
    def set_epoch(self, epoch):
        """设置当前 epoch，用于在每个 epoch 重新打乱数据。
        
        Args:
            epoch: Current epoch number
        """
        if epoch != self.current_epoch:
            self.current_epoch = epoch
            self._start_position = 0
            self._current_position = 0
            self._generate_indices()
    
    def set_start_position(self, position):
        """设置开始位置，用于从 checkpoint 恢复。
        
        Args:
            position: Position to start from (number of samples already processed)
        """
        self._start_position = min(position, len(self.data_source))
        self._current_position = self._start_position
    
    def get_position(self):
        """获取当前位置，用于保存到 checkpoint。"""
        return self._current_position
    
    def get_state(self):
        """获取完整状态，用于保存。
        
        包括索引列表以确保 resume 后数据顺序完全一致。
        """
        return {
            'epoch': self.current_epoch,
            'position': self._current_position,
            'seed': self.seed,
            'indices': self._indices  # 保存完整的索引列表，确保 resume 后数据顺序一致
        }
    
    def load_state(self, state):
        """从保存的状态恢复。
        
        优先使用保存的索引列表，确保数据顺序完全一致。
        """
        self.seed = state.get('seed', self.seed)
        self.current_epoch = state.get('epoch', 0)
        self._current_position = state.get('position', 0)
        self._start_position = self._current_position
        
        # 优先使用保存的索引列表（确保数据顺序一致）
        if 'indices' in state and state['indices'] is not None:
            self._indices = state['indices']
            print(f"[SAMPLER] ✓ Restored indices list ({len(self._indices)} items) from checkpoint")
            print(f"[SAMPLER]   Position: {self._current_position}/{len(self._indices)}")
            if self._current_position < len(self._indices):
                print(f"[SAMPLER]   Next index will be: {self._indices[self._current_position]}")
        else:
            # 兼容旧的 checkpoint（没有保存索引列表）
            self._generate_indices()
            print(f"[SAMPLER] ⚠️  WARNING: No saved indices in checkpoint, regenerated")
            print(f"[SAMPLER]   This may cause data order to be different from original training!")
            print(f"[SAMPLER]   Consider re-saving checkpoint to include indices")
    
    def __iter__(self):
        # 从 _start_position 开始迭代
        for i in range(self._start_position, len(self._indices)):
            self._current_position = i + 1  # 记录已处理的数量
            yield self._indices[i]
        
        # 重置 start_position，下次迭代从头开始
        self._start_position = 0
    
    def __len__(self):
        return len(self.data_source) - self._start_position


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
        ann_path: str, list of str, or None
            - Single file path: "/path/to/data.json"
            - Single directory: "/path/to/json_dir/"
            - Multiple paths: ["/path/to/data1.json", "/path/to/dir/", ...]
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
        # Convert single path to list for uniform processing
        if isinstance(ann_path, str):
            ann_paths = [ann_path]
        elif isinstance(ann_path, list):
            ann_paths = ann_path
        else:
            raise ValueError(f"ann_path must be str or list of str, got {type(ann_path)}")
        
        # Loading annotations from files
        print(f"[RefConditionVideoDataset] Loading annotations from {ann_paths} ...")
        
        # Load all JSON files from multiple sources
        self.dataset = []
        for path in ann_paths:
            loaded_data = self._load_single_source(path)
            self.dataset.extend(loaded_data)
            print(f"  Loaded {len(loaded_data)} samples from {path}")
        
        # Ensure each item has type field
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
        # self.video_sample_size = tuple(video_sample_size) if not isinstance(video_sample_size, int) else (video_sample_size, video_sample_size)
        self.video_sample_size = (video_sample_size_h,video_sample_size_w)
        
        self.video_transforms = transforms.Compose([
            transforms.Resize(min(self.video_sample_size)),
            transforms.CenterCrop(self.video_sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ])
        
        self.larger_side_of_image_and_video = max(min(self.video_sample_size), min(self.video_sample_size))
    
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
            print(f"  [RefConditionVideoDataset] Found {len(json_files)} JSON files in directory: {path}")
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
                        print(f"  [RefConditionVideoDataset] Loaded {len(data)} samples from {os.path.basename(path)}")
                    else:
                        dataset.append(data)
                        print(f"  [RefConditionVideoDataset] Loaded 1 sample from {os.path.basename(path)}")
            except json.JSONDecodeError as e:
                print(f"  [WARNING] Invalid JSON in {path}: {e}")
            except Exception as e:
                print(f"  [WARNING] Failed to load {path}: {e}")
        else:
            raise ValueError(f"Invalid path: {path}. Must be a JSON file or directory.")
        
        return dataset
    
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
        max_retries = 10
        retry_count = 0
        last_error = None
        
        while retry_count < max_retries:
            sample = {}
            try:
                gt_pixel_values, condition_pixel_values, ref_pixel_values, text, data_type, file_path = self.get_batch(idx)
                
                sample["pixel_values"] = gt_pixel_values  # Target video (gt_video)
                sample["condition_video"] = condition_pixel_values  # Condition video (input_video in JSON)
                sample["reference_image"] = ref_pixel_values  # Reference image expanded to video
                sample["text"] = text
                sample["data_type"] = data_type
                sample["idx"] = idx
                
                return sample
            except Exception as e:
                print(f"[SKIP] Error loading sample {idx}: {e}")
                last_error = e
                idx = self.rand_another(idx)
                retry_count += 1
        
        # 超过 max_retries，强制使用最后一个 idx（忽略验证）
        print(f"[WARNING] Max retries exceeded, forcing load of sample {idx}")
        gt_pixel_values, condition_pixel_values, ref_pixel_values, text, data_type, file_path = self.get_batch(idx)
        return {
            "pixel_values": gt_pixel_values,
            "condition_video": condition_pixel_values,
            "reference_image": ref_pixel_values,
            "text": text,
            "data_type": data_type,
            "idx": idx
        }
    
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
    
    Args:
        ann_path: str, list of str, or None
            - Single file path: "/path/to/data.json"
            - Single directory: "/path/to/json_dir/"
            - Multiple paths: ["/path/to/data1.json", "/path/to/dir/", ...]
    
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
        # Convert single path to list for uniform processing
        if isinstance(ann_path, str):
            ann_paths = [ann_path]
        elif isinstance(ann_path, list):
            ann_paths = ann_path
        else:
            raise ValueError(f"ann_path must be str or list of str, got {type(ann_path)}")
        
        # Loading annotations from files
        print(f"[PretrainVideoDataset] Loading annotations from {ann_paths} ...")
        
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
    
    def rand_another(self, idx=None):
        """返回一个随机的索引来替换失败的样本。
        
        Args:
            idx: 当前失败的索引，会被排除在外
        
        Returns:
            一个随机的有效索引
        """
        new_idx = random.randint(0, self.length - 1)
        # 尽量避免返回相同的索引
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
            print(f"  [PretrainVideoDataset] Found {len(json_files)} JSON files in directory: {path}")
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
                        print(f"  [PretrainVideoDataset] Loaded {len(data)} samples from {os.path.basename(path)}")
                    else:
                        dataset.append(data)
                        print(f"  [PretrainVideoDataset] Loaded 1 sample from {os.path.basename(path)}")
            except json.JSONDecodeError as e:
                print(f"  [WARNING] Invalid JSON in {path}: {e}")
            except Exception as e:
                print(f"  [WARNING] Failed to load {path}: {e}")
        else:
            raise ValueError(f"Invalid path: {path}. Must be a JSON file or directory.")
        
        return dataset
    
    def _get_video_path(self, path):
        """Get full video path, considering data_root."""
        if self.data_root is not None and not os.path.isabs(path):
            return os.path.join(self.data_root, path)
        return path
    
    def _load_video_frames(self, video_path, batch_index):
        """Load video frames at specified indices with basic validation.
        
        只检查严重的帧损坏：
        - 全黑帧（解码完全失败）
        - 绿色帧（H264关键帧丢失）
        - 连续重复帧超过8个
        """
        with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
            try:
                sample_args = (video_reader, batch_index)
                pixel_values = func_timeout(
                    VIDEO_READER_TIMEOUT, get_video_reader_batch, args=sample_args
                )
                
                resized_frames = []
                prev_frame = None
                consecutive_dup = 0
                max_consecutive_dup = 8
                
                for i in range(len(pixel_values)):
                    frame = pixel_values[i]
                    
                    # 只检查严重损坏：全黑帧
                    if frame.mean() < 3:  # 几乎全黑
                        raise ValueError(f"Corrupted frame (black) at index {batch_index[i]}")
                    
                    # 只检查严重损坏：纯绿色帧（H264解码错误）
                    if len(frame.shape) == 3 and frame.shape[2] >= 3:
                        green = frame[:, :, 1].mean()
                        red_blue = (frame[:, :, 0].mean() + frame[:, :, 2].mean()) / 2
                        if green > 220 and red_blue < 30:  # 纯绿屏
                            raise ValueError(f"Corrupted frame (green) at index {batch_index[i]}")
                    
                    # 检查连续重复帧
                    if prev_frame is not None:
                        diff = np.abs(frame.astype(float) - prev_frame.astype(float)).mean()
                        if diff < 0.5:  # 几乎完全相同
                            consecutive_dup += 1
                            if consecutive_dup > max_consecutive_dup:
                                raise ValueError(f"Too many consecutive duplicate frames (>{max_consecutive_dup})")
                        else:
                            consecutive_dup = 0  # 重置计数
                    
                    prev_frame = frame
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
        max_retries = 10
        retry_count = 0
        
        while retry_count < max_retries:
            sample = {}
            try:
                pixel_values, text, data_type, file_path = self.get_batch(idx)
                
                sample["pixel_values"] = pixel_values  # 视频
                sample["text"] = text  # prompt
                sample["data_type"] = data_type
                sample["idx"] = idx
                
                return sample
            except Exception as e:
                print(f"[SKIP] Error loading sample {idx}: {e}")
                idx = self.rand_another(idx)
                retry_count += 1
        
        # 超过 max_retries，强制使用最后一个 idx（忽略验证）
        print(f"[WARNING] Max retries exceeded, forcing load of sample {idx}")
        pixel_values, text, data_type, file_path = self.get_batch(idx)
        return {
            "pixel_values": pixel_values,
            "text": text,
            "data_type": data_type,
            "idx": idx
        }

    