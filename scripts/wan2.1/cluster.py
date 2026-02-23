import argparse
import contextlib
import gc
import json
import logging
import math
import os
import pickle
import shutil
import sys
from contextlib import contextmanager
import accelerate
import diffusers
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms.functional as TF
import transformers
current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None
from videox_fun.models import (AutoencoderKLWan, CLIPModel, WanT5EncoderModel,
                               WanTransformer3DModel)
from omegaconf import OmegaConf
from einops import rearrange
from rl_utils import latent_spherical_projection, visualize_clusters_and_save
import decord
from decord import VideoReader
import cv2
import numpy as np
# decord.bridge.set_bridge('torch')

video_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/gt_video/0.mp4"
num_frames = 49
target_h, target_w = 480, 832

config_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/config/wan2.1/wan_civitai.yaml"
pretrained_model_name_or_path="/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Wan2.1-T2V-14B"
config = OmegaConf.load(config_path)

vae = AutoencoderKLWan.from_pretrained(
            os.path.join(pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
            additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
        )
vae.requires_grad_(False)
vae=vae.to('cuda')

@contextmanager
def VideoReader_contextmanager(*args, **kwargs):
    vr = VideoReader(*args, **kwargs)
    try:
        yield vr
    finally:
        del vr
        gc.collect()

def get_video_reader_batch(video_reader, batch_index):
    frames = video_reader.get_batch(batch_index).asnumpy()
    return frames


# 1. 读取视频
vr = VideoReader(video_path)
total_frames = len(vr)

# 2. 取前 49 帧
frame_indices = list(range(min(num_frames, total_frames)))
frames = vr.get_batch(frame_indices)  
# frames: torch.Tensor, (T, H, W, 3), uint8, RGB
batch_index = np.linspace(0,48, 49, dtype=int)
with VideoReader_contextmanager(video_path, num_threads=2) as video_reader:
    pixel_values = get_video_reader_batch(video_reader,batch_index)

resized_pixel_values = []
for frame in pixel_values:
    # 使用 cv2 快速缩放原始 numpy 帧，保持 (H, W, C)
    resized_f = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    resized_pixel_values.append(resized_f)
pixel_values = np.array(resized_pixel_values)

pixel_values = torch.from_numpy(pixel_values).permute(0, 3, 1, 2).contiguous()
pixel_values = pixel_values / 255.

pixel_values=pixel_values.unsqueeze(0)[:,:1,...]
pixel_values=rearrange(pixel_values, "b f c h w -> b c f h w")
# 5. (T, 3, H, W) -> (1, 3, T, H, W)

video = pixel_values

# 7. VAE encode（Wan2.1）
with torch.no_grad():
    video = video.cuda(non_blocking=True)
    latent_video = vae.encode(video).latent_dist.sample()
    # latent_video = latent_video * vae.config.scaling_factor
B,C,f,H,W = latent_video.shape
latent_video=rearrange(latent_video, "b c f h w -> (b f h w) c")

breakpoint()
x=latent_spherical_projection(latent_video)
visualize_clusters_and_save(x, save_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/scripts/wan2.1/test.png")
