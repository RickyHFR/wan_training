"""
Train only the Qwen projection layer (qwen_project_in) in the transformer.

This script is a simplified version of train_fulldit.py that:
1. Forces using Qwen encoder (no T5 encoder)
2. Only trains the qwen_project_in layer by default
3. All other transformer parameters are frozen

Usage:
    accelerate launch train_qwen_proj.py \
        --config_path your_config.yaml \
        --qwen_encoder_path Qwen/Qwen3-VL-8B-Instruct \
        --qwen_encoder_mode t2v \
        --learning_rate 1e-4

Modified from https://github.com/huggingface/diffusers/blob/main/examples/text_to_image/train_text_to_image.py
"""
#!/usr/bin/env python
# coding=utf-8
# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and

import argparse
import gc
import logging
import math
import os
import pickle
import shutil
import sys

import accelerate
import diffusers
import numpy as np
import torch
import torch.nn.functional as F
import torch.utils.checkpoint
import torchvision.transforms.functional as TF
import transformers
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from accelerate.logging import get_logger
from accelerate.state import AcceleratorState
from accelerate.utils import ProjectConfiguration, set_seed
from diffusers import DDIMScheduler, FlowMatchEulerDiscreteScheduler
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (EMAModel,
                                      compute_density_for_timestep_sampling,
                                      compute_loss_weighting_for_sd3)
from diffusers.utils import check_min_version, deprecate, is_wandb_available
from diffusers.utils.torch_utils import is_compiled_module
from einops import rearrange
from omegaconf import OmegaConf
from packaging import version
from PIL import Image
from torch.distributed.fsdp.fully_sharded_data_parallel import (
    FullOptimStateDictConfig, FullStateDictConfig, ShardedStateDictConfig, ShardedOptimStateDictConfig)
from torch.utils.data import RandomSampler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from tqdm.auto import tqdm
from transformers import AutoTokenizer
from transformers.utils import ContextManagers

# Import Qwen encoder for qwen_encoder mode
from qwen_encoder import MLLMInContext, MLLMInContextConfig

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.data.bucket_sampler import (ASPECT_RATIO_512,
                                           ASPECT_RATIO_RANDOM_CROP_512,
                                           ASPECT_RATIO_RANDOM_CROP_PROB,
                                           AspectRatioBatchImageVideoSampler,
                                           RefConditionVideoBatchSampler,
                                           RandomSampler, get_closest_ratio)
from videox_fun.data.dataset_image_video import (
                                                RefConditionVideoDataset,PretrainVideoDataset,ResumableRandomSampler,get_random_mask
                                                )
# 导入可恢复的采样器

from videox_fun.models import (AutoencoderKLWan, CLIPModel, WanT5EncoderModel)
# from videox_fun.models.wan_transformer3d_insertion_qwen import WanTransformer3DModel      
from videox_fun.models.wan_transformer3d_qwen_proj import WanTransformer3DModel            

from videox_fun.utils.discrete_sampler import DiscreteSampling

if is_wandb_available():
    import wandb



def filter_kwargs(cls, kwargs):
    import inspect
    sig = inspect.signature(cls.__init__)
    valid_params = set(sig.parameters.keys()) - {'self', 'cls'}
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_params}
    return filtered_kwargs

def get_random_downsample_ratio(sample_size, image_ratio=[],
                                all_choices=False, rng=None):
    def _create_special_list(length):
        if length == 1:
            return [1.0]
        if length >= 2:
            first_element = 0.75
            remaining_sum = 1.0 - first_element
            other_elements_value = remaining_sum / (length - 1)
            special_list = [first_element] + [other_elements_value] * (length - 1)
            return special_list
            
    if sample_size >= 1536:
        number_list = [1, 1.25, 1.5, 2, 2.5, 3] + image_ratio 
    elif sample_size >= 1024:
        number_list = [1, 1.25, 1.5, 2] + image_ratio
    elif sample_size >= 768:
        number_list = [1, 1.25, 1.5] + image_ratio
    elif sample_size >= 512:
        number_list = [1] + image_ratio
    else:
        number_list = [1]

    if all_choices:
        return number_list

    number_list_prob = np.array(_create_special_list(len(number_list)))
    if rng is None:
        return np.random.choice(number_list, p = number_list_prob)
    else:
        return rng.choice(number_list, p = number_list_prob)

def resize_mask(mask, latent, process_first_frame_only=True):
    latent_size = latent.size()
    batch_size, channels, num_frames, height, width = mask.shape

    if process_first_frame_only:
        target_size = list(latent_size[2:])
        target_size[0] = 1
        first_frame_resized = F.interpolate(
            mask[:, :, 0:1, :, :],
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
        
        target_size = list(latent_size[2:])
        target_size[0] = target_size[0] - 1
        if target_size[0] != 0:
            remaining_frames_resized = F.interpolate(
                mask[:, :, 1:, :, :],
                size=target_size,
                mode='trilinear',
                align_corners=False
            )
            resized_mask = torch.cat([first_frame_resized, remaining_frames_resized], dim=2)
        else:
            resized_mask = first_frame_resized
    else:
        target_size = list(latent_size[2:])
        resized_mask = F.interpolate(
            mask,
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
    return resized_mask

# Will error if the minimal version of diffusers is not installed. Remove at your own risks.
check_min_version("0.18.0.dev0")

logger = get_logger(__name__, log_level="INFO")


def linear_decay(initial_value, final_value, total_steps, current_step):
    if current_step >= total_steps:
        return final_value
    current_step = max(0, current_step)
    step_size = (final_value - initial_value) / total_steps
    current_value = initial_value + step_size * current_step
    return current_value

def generate_timestep_with_lognorm(low, high, shape, device="cpu", generator=None):
    u = torch.normal(mean=0.0, std=1.0, size=shape, device=device, generator=generator)
    t = 1 / (1 + torch.exp(-u)) * (high - low) + low
    return torch.clip(t.to(torch.int32), low, high - 1)

def parse_args():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser.add_argument(
        "--input_perturbation", type=float, default=0, help="The scale of input perturbation. Recommended 0.1."
    )
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        default=None,
        required=True,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help="Revision of pretrained model identifier from huggingface.co/models.",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help=(
            "A folder containing the training data. "
        ),
    )
    parser.add_argument(
        "--train_data_meta",
        type=str,
        default=None,
        help=(
            "A csv containing the training data. "
        ),
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help=(
            "For debugging purposes or quicker training, truncate the number of training examples to this "
            "value if set."
        ),
    )
    parser.add_argument(
        "--validation_prompts",
        type=str,
        default=None,
        nargs="+",
        help=("A set of prompts evaluated every `--validation_epochs` and logged to `--report_to`."),
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sd-model-finetuned",
        help="The output directory where the model predictions and checkpoints will be written.",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="The directory where the downloaded models and datasets will be stored.",
    )
    parser.add_argument("--seed", type=int, default=None, help="A seed for reproducible training.")
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="whether to randomly flip images horizontally",
    )
    parser.add_argument(
        "--use_came",
        action="store_true",
        help="whether to use came",
    )
    parser.add_argument(
        "--multi_stream",
        action="store_true",
        help="whether to use cuda multi-stream",
    )
    parser.add_argument(
        "--train_batch_size", type=int, default=16, help="Batch size (per device) for the training dataloader."
    )
    parser.add_argument(
        "--vae_mini_batch", type=int, default=32, help="mini batch size for vae."
    )
    parser.add_argument("--num_train_epochs", type=int, default=100)
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform.  If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of updates steps to accumulate before performing a backward/update pass.",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Whether or not to use gradient checkpointing to save memory at the expense of slower backward pass.",
    )
    parser.add_argument(
        "--selective_ac",
        type=float,
        default=0,
        help="Rate for transformer block apply checkpointing.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale the learning rate by the number of GPUs, gradient accumulation steps, and batch size.",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help=(
            'The scheduler type to use. Choose between ["linear", "cosine", "cosine_with_restarts", "polynomial",'
            ' "constant", "constant_with_warmup"]'
        ),
    )
    parser.add_argument(
        "--lr_warmup_steps", type=int, default=500, help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument(
        "--use_8bit_adam", action="store_true", help="Whether or not to use 8-bit Adam from bitsandbytes."
    )
    parser.add_argument(
        "--allow_tf32",
        action="store_true",
        help=(
            "Whether or not to allow TF32 on Ampere GPUs. Can be used to speed up training. For more information, see"
            " https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices"
        ),
    )
    parser.add_argument("--use_ema", action="store_true", help="Whether to use EMA model.")
    parser.add_argument(
        "--non_ema_revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained non-ema model identifier. Must be a branch, tag or git identifier of the local or"
            " remote repository specified with --pretrained_model_name_or_path."
        ),
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help=(
            "Number of subprocesses to use for data loading. 0 means that the data will be loaded in the main process."
        ),
    )
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="The beta1 parameter for the Adam optimizer.")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="The beta2 parameter for the Adam optimizer.")
    parser.add_argument("--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use.")
    parser.add_argument("--adam_epsilon", type=float, default=1e-08, help="Epsilon value for the Adam optimizer")
    parser.add_argument("--max_grad_norm", default=1.0, type=float, help="Max gradient norm.")
    parser.add_argument("--push_to_hub", action="store_true", help="Whether or not to push the model to the Hub.")
    parser.add_argument("--hub_token", type=str, default=None, help="The token to use to push to the Model Hub.")
    parser.add_argument(
        "--prediction_type",
        type=str,
        default=None,
        help="The prediction_type that shall be used for training. Choose between 'epsilon' or 'v_prediction' or leave `None`. If left to `None` the default prediction type of the scheduler: `noise_scheduler.config.prediciton_type` is chosen.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default=None,
        help="The name of the repository to keep in sync with the local `output_dir`.",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--report_model_info", action="store_true", help="Whether or not to report more info about model (such as norm, grad)."
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU.  Default to the value of accelerate config of the current system or the"
            " flag passed with the `accelerate.launch` command. Use this argument to override the accelerate config."
        ),
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help=(
            'The integration to report the results and logs to. Supported platforms are `"tensorboard"`'
            ' (default), `"wandb"` and `"comet_ml"`. Use `"all"` to report to all integrations.'
        ),
    )
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training: local_rank")
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=100,
        help=(
            "Save a checkpoint of the training state every X updates. These checkpoints are only suitable for resuming"
            " training using `--resume_from_checkpoint`."
        ),
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=None,
        help=("Max number of checkpoints to store."),
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help=(
            "Whether training should be resumed from a previous checkpoint. Use a path saved by"
            ' `--checkpointing_steps`, or `"latest"` to automatically select the last available checkpoint.'
        ),
    )
    parser.add_argument("--noise_offset", type=float, default=0, help="The scale of noise offset.")
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=5,
        help="Run validation every X epochs.",
    )
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=2000,
        help="Run validation every X steps.",
    )
    parser.add_argument(
        "--tracker_project_name",
        type=str,
        default="text2image-fine-tune",
        help=(
            "The `project_name` argument passed to Accelerator.init_trackers for"
            " more information see https://huggingface.co/docs/accelerate/v0.17.0/en/package_reference/accelerator#accelerate.Accelerator"
        ),
    )
    
    parser.add_argument(
        "--snr_loss", action="store_true", help="Whether or not to use snr_loss."
    )
    parser.add_argument(
        "--uniform_sampling", action="store_true", help="Whether or not to use uniform_sampling."
    )
    parser.add_argument(
        "--enable_text_encoder_in_dataloader", action="store_true", help="Whether or not to use text encoder in dataloader."
    )
    parser.add_argument(
        "--enable_bucket", action="store_true", help="Whether enable bucket sample in datasets."
    )
    parser.add_argument(
        "--random_ratio_crop", action="store_true", help="Whether enable random ratio crop sample in datasets."
    )
    parser.add_argument(
        "--random_frame_crop", action="store_true", help="Whether enable random frame crop sample in datasets."
    )
    parser.add_argument(
        "--random_hw_adapt", action="store_true", help="Whether enable random adapt height and width in datasets."
    )
    parser.add_argument(
        "--training_with_video_token_length", action="store_true", help="The training stage of the model in training.",
    )
    parser.add_argument(
        "--auto_tile_batch_size", action="store_true", help="Whether to auto tile batch size.",
    )
    parser.add_argument(
        "--motion_sub_loss", action="store_true", help="Whether enable motion sub loss."
    )
    parser.add_argument(
        "--motion_sub_loss_ratio", type=float, default=0.25, help="The ratio of motion sub loss."
    )
    parser.add_argument(
        "--train_sampling_steps",
        type=int,
        default=1000,
        help="Run train_sampling_steps.",
    )
    parser.add_argument(
        "--keep_all_node_same_token_length",
        action="store_true", 
        help="Reference of the length token.",
    )
    parser.add_argument(
        "--token_sample_size",
        type=int,
        default=512,
        help="Sample size of the token.",
    )
    parser.add_argument(
        "--video_sample_size",
        type=int,
        default=512,
        help="Sample size of the video.",
    )
    parser.add_argument(
        "--video_sample_size_h",
        type=int,
        default=480,
        help="Sample size of the video.",
    )
    parser.add_argument(
        "--video_sample_size_w",
        type=int,
        default=832,
        help="Sample size of the video.",
    )
    parser.add_argument(
        "--image_sample_size",
        type=int,
        default=512,
        help="Sample size of the image.",
    )
    parser.add_argument(
        "--fix_sample_size", 
        nargs=2, type=int, default=None,
        help="Fix Sample size [height, width] when using bucket and collate_fn."
    )
    parser.add_argument(
        "--video_sample_stride",
        type=int,
        default=4,
        help="Sample stride of the video.",
    )
    parser.add_argument(
        "--video_sample_n_frames",
        type=int,
        default=17,
        help="Num frame of video.",
    )
    parser.add_argument(
        "--video_repeat",
        type=int,
        default=0,
        help="Num of repeat video.",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default=None,
        help=(
            "The config of the model in training."
        ),
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other transformers, input its path."),
    )
    parser.add_argument(
        "--vae_path",
        type=str,
        default=None,
        help=("If you want to load the weight from other vaes, input its path."),
    )

    parser.add_argument(
        '--trainable_modules', 
        nargs='+', 
        default=['project_in'],  # 默认只训练 qwen 投影层
        help='Trainable modules: "all" = train everything, '
             '"transformer" = train transformer (exclude project_in), '
             '"project_in" = only train qwen_project_in. (default: project_in)'
    )
    parser.add_argument(
        '--trainable_modules_low_learning_rate', 
        nargs='+', 
        default=[],
        help='Enter a list of trainable modules with lower learning rate'
    )
    parser.add_argument(
        '--tokenizer_max_length', 
        type=int,
        default=512,
        help='Max length of tokenizer'
    )
    parser.add_argument(
        "--use_deepspeed", action="store_true", help="Whether or not to use deepspeed."
    )
    parser.add_argument(
        "--use_fsdp", action="store_true", help="Whether or not to use fsdp."
    )
    parser.add_argument(
        "--low_vram", action="store_true", help="Whether enable low_vram mode."
    )
    parser.add_argument(
        "--train_mode",
        type=str,
        default="normal",
        help=(
            'The format of training data. Support `"normal"`'
            ' (default), `"i2v"`.'
        ),
    )
    parser.add_argument(
        "--abnormal_norm_clip_start",
        type=int,
        default=1000,
        help=(
            'When do we start doing additional processing on abnormal gradients. '
        ),
    )
    parser.add_argument(
        "--initial_grad_norm_ratio",
        type=int,
        default=5,
        help=(
            'The initial gradient is relative to the multiple of the max_grad_norm. '
        ),
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="none",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap", "none"],
        help=('We default to the "none" weighting scheme for uniform sampling and uniform loss'),
    )
    parser.add_argument(
        "--logit_mean", type=float, default=0.0, help="mean to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--logit_std", type=float, default=1.0, help="std to use when using the `'logit_normal'` weighting scheme."
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale of mode weighting scheme. Only effective when using the `'mode'` as the `weighting_scheme`.",
    )
    parser.add_argument(
        "--use_ref_condition_dataset",
        action="store_true",
        help="Whether to use RefConditionVideoDataset for training with reference image and condition video.",
    )
    parser.add_argument(
        "--ref_condition_json_dir",
        type=str,
        nargs='+',
        default=None,
        help="Path(s) to JSON file(s) or directory(ies) for RefConditionVideoDataset. "
             "Each JSON should have gt_video, input_video, ref_img, and prompt fields. "
             "Supports single or multiple paths separated by spaces.",
    )
    parser.add_argument(
        "--pretrain_dataset",
        type=str,
        nargs='+',
        default=None,
        help="Path(s) to JSON file(s) or directory(ies) for PretrainVideoDataset. "
             "Supports single or multiple paths separated by spaces. "
             "Examples: "
             "--pretrain_dataset /path/to/data.json (single file), "
             "--pretrain_dataset /path/to/data1.json /path/to/data2.json (multiple files), "
             "--pretrain_dataset /path/to/json_dir/ (directory), "
             "--pretrain_dataset /path/to/data1.json /path/to/dir/ /path/to/data2.json (mixed)",
    )
    
    # ====== Qwen Encoder Arguments (此脚本强制使用 Qwen encoder) ======
    parser.add_argument(
        "--qwen_encoder_mode",
        type=str,
        default="t2v",  # 默认使用 t2v 模式
        choices=["t2v", "edit"],  # 移除 None 选项，强制使用 Qwen
        help="Qwen encoder mode. 't2v': text-only. 'edit': text + images + videos. (Required for this script)",
    )
    parser.add_argument(
        "--qwen_encoder_path",
        type=str,
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Path to Qwen-VL model.",
    )

    args = parser.parse_args()
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    # default to using the same revision for the non-ema model if not specified
    if args.non_ema_revision is None:
        args.non_ema_revision = args.revision

    return args


def main():
    args = parse_args()

    if args.report_to == "wandb" and args.hub_token is not None:
        raise ValueError(
            "You cannot use both --report_to=wandb and --hub_token due to a security risk of exposing your token."
            " Please use `huggingface-cli login` to authenticate with the Hub."
        )

    if args.non_ema_revision is not None:
        deprecate(
            "non_ema_revision!=None",
            "0.15.0",
            message=(
                "Downloading 'non_ema' weights from revision branches of the Hub is deprecated. Please make sure to"
                " use `--variant=non_ema` instead."
            ),
        )
    logging_dir = os.path.join(args.output_dir, args.logging_dir)

    config = OmegaConf.load(args.config_path)
    from accelerate.utils import DistributedDataParallelKwargs

    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=logging_dir)

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs]
    )

    deepspeed_plugin = accelerator.state.deepspeed_plugin if hasattr(accelerator.state, "deepspeed_plugin") else None
    fsdp_plugin = accelerator.state.fsdp_plugin if hasattr(accelerator.state, "fsdp_plugin") else None
    if deepspeed_plugin is not None:
        zero_stage = int(deepspeed_plugin.zero_stage)
        fsdp_stage = 0
        print(f"Using DeepSpeed Zero stage: {zero_stage}")

        args.use_deepspeed = True
        if zero_stage == 3:
            print(f"Auto set save_state to True because zero_stage == 3")
            args.save_state = True
    elif fsdp_plugin is not None:
        from torch.distributed.fsdp import ShardingStrategy
        zero_stage = 0
        if fsdp_plugin.sharding_strategy is ShardingStrategy.FULL_SHARD:
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is None: # The fsdp_plugin.sharding_strategy is None in FSDP 2.
            fsdp_stage = 3
        elif fsdp_plugin.sharding_strategy is ShardingStrategy.SHARD_GRAD_OP:
            fsdp_stage = 2
        else:
            fsdp_stage = 0
        print(f"Using FSDP stage: {fsdp_stage}")

        args.use_fsdp = True
        if fsdp_stage == 3:
            print(f"Auto set save_state to True because fsdp_stage == 3")
            args.save_state = True
    else:
        zero_stage = 0
        fsdp_stage = 0
        print("DeepSpeed is not enabled.")

    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=logging_dir)

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)
    if accelerator.is_local_main_process:
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # If passed along, set the training seed now.
    if args.seed is not None:
        set_seed(args.seed)
        rng = np.random.default_rng(np.random.PCG64(args.seed + accelerator.process_index))
        torch_rng = torch.Generator(accelerator.device).manual_seed(args.seed + accelerator.process_index)
    else:
        rng = None
        torch_rng = None
    index_rng = np.random.default_rng(np.random.PCG64(43))
    print(f"Init rng with seed {args.seed + accelerator.process_index}. Process_index is {accelerator.process_index}")

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

    # For mixed precision training we cast all non-trainable weigths (vae, non-lora text_encoder and non-lora transformer3d) to half-precision
    # as these weights are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
        args.mixed_precision = accelerator.mixed_precision
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        args.mixed_precision = accelerator.mixed_precision

    # Load scheduler, tokenizer and models.
    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        **filter_kwargs(FlowMatchEulerDiscreteScheduler, OmegaConf.to_container(config['scheduler_kwargs']))
    )

    # Get Tokenizer (only used when NOT using qwen_encoder mode)
    if args.qwen_encoder_mode is None:
        tokenizer = AutoTokenizer.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')),
        )
    else:
        tokenizer = None  # Will use qwen_encoder's tokenizer

    def deepspeed_zero_init_disabled_context_manager():
        """
        returns either a context list that includes one that will disable zero.Init or an empty context list
        """
        deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
        if deepspeed_plugin is None:
            return []

        return [deepspeed_plugin.zero3_init_context_manager(enable=False)]

    # Currently Accelerate doesn't know how to handle multiple models under Deepspeed ZeRO stage 3.
    # For this to work properly all models must be run through `accelerate.prepare`. But accelerate
    # will try to assign the same optimizer with the same weights to all models during
    # `deepspeed.initialize`, which of course doesn't work.
    #
    # For now the following workaround will partially support Deepspeed ZeRO-3, by excluding the 2
    # frozen models from being partitioned during `zero.Init` which gets called during
    # `from_pretrained` So CLIPTextModel and AutoencoderKL will not enjoy the parameter sharding
    # across multiple gpus and only UNet2DConditionModel will get ZeRO sharded.
    
    # ====== Initialize Qwen Encoder (必须使用，此脚本专门用于训练 qwen_project_in) ======
    if args.qwen_encoder_mode is None:
        raise ValueError("This script requires --qwen_encoder_mode to be set (t2v or edit). Use train_fulldit.py for T5 encoder training.")
    
    qwen_encoder = None
    if args.qwen_encoder_mode is not None:
        print(f"[QWEN] Initializing: {args.qwen_encoder_path}, mode: {args.qwen_encoder_mode}")
        qwen_config = MLLMInContextConfig(mllm_id=args.qwen_encoder_path,mode=args.qwen_encoder_mode,crop_system_tokens=True,crop_vision_tokens=False)
        qwen_encoder = MLLMInContext(qwen_config).eval()
        print(f"[QWEN] Hidden size: {qwen_encoder.mllm_hidden_size}")
    
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        # Get Text encoder (only when NOT using qwen_encoder mode)
        if args.qwen_encoder_mode is None:
            text_encoder = WanT5EncoderModel.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
                additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
                low_cpu_mem_usage=True,
                torch_dtype=weight_dtype,
            )
            text_encoder = text_encoder.eval()
        else:
            text_encoder = None  # Not needed when using qwen_encoder
            print("[QWEN-ENCODER] Skipping T5 encoder loading (using Qwen encoder instead)")
        
        # Get Vae
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['vae_kwargs'].get('vae_subpath', 'vae')),
            additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
        )
        vae.eval()
        # Get Clip Image Encoder
        if args.train_mode != "normal":
            clip_image_encoder = CLIPModel.from_pretrained(
                os.path.join(args.pretrained_model_name_or_path, config['image_encoder_kwargs'].get('image_encoder_subpath', 'image_encoder')),
            )
            clip_image_encoder = clip_image_encoder.eval()
            
    # Get Transformer
    transformer_kwargs = OmegaConf.to_container(config['transformer_additional_kwargs'])
    
    # 如果使用 Qwen encoder，添加相关参数
    if args.qwen_encoder_mode is not None:
        transformer_kwargs['use_qwen_encoder'] = True
        transformer_kwargs['qwen_hidden_size'] = qwen_encoder.mllm_hidden_size
        print(f"[QWEN] Transformer will use qwen_project_in: {qwen_encoder.mllm_hidden_size} -> text_dim")

    if (args.resume_from_checkpoint is None) and (args.pretrained_model_name_or_path is not None):
        # 从预训练模型加载
        transformer3d = WanTransformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
            transformer_additional_kwargs=transformer_kwargs,
        ).to(weight_dtype)
    elif (args.resume_from_checkpoint is not None):
        # 从 checkpoint 恢复 - checkpoint 直接保存了 diffusion_pytorch_model.safetensors
        # 检查是否存在直接的 safetensors 文件或者 transformer 子目录
        ckpt_path = args.resume_from_checkpoint
        if os.path.exists(os.path.join(ckpt_path, "diffusion_pytorch_model.safetensors")):
            transformer_load_path = ckpt_path
        elif os.path.exists(os.path.join(ckpt_path, "transformer", "diffusion_pytorch_model.safetensors")):
            transformer_load_path = os.path.join(ckpt_path, "transformer")
        else:
            raise ValueError(f"[ERROR] Cannot find transformer weights in {ckpt_path}")
        print(f"[RESUME] Loading transformer from: {transformer_load_path}")
        transformer3d = WanTransformer3DModel.from_pretrained(
            transformer_load_path,
            transformer_additional_kwargs=transformer_kwargs,Debug=True,
        ).to(weight_dtype)
    else:
        raise ValueError("Either --pretrained_model_name_or_path or --resume_from_checkpoint must be provided")

    # Freeze vae and text_encoder and set transformer3d to trainable
    vae.requires_grad_(False)
    if text_encoder is not None:
        text_encoder.requires_grad_(False)
    if qwen_encoder is not None:
        # For qwen_encoder, we freeze most params but allow training of metaquery embeddings
        qwen_encoder.requires_grad_(False)
        # The metaquery embeddings are handled inside MLLMInContext via freeze_hook
    transformer3d.requires_grad_(False)
    if args.train_mode != "normal":
        clip_image_encoder.requires_grad_(False)

    if args.transformer_path is not None:
        print(f"[TRANSFORMER_PATH] Loading from checkpoint: {args.transformer_path}")
        if args.transformer_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.transformer_path)
        else:
            state_dict = torch.load(args.transformer_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        # 检查 qwen_project_in 是否在 checkpoint 中
        qwen_keys = [k for k in state_dict.keys() if 'qwen_project_in' in k]
        if qwen_keys:
            print(f"[TRANSFORMER_PATH] Found {len(qwen_keys)} qwen_project_in keys in checkpoint:")
            for k in qwen_keys:
                print(f"[TRANSFORMER_PATH]   {k}: shape={state_dict[k].shape}")
        else:
            print(f"[TRANSFORMER_PATH] WARNING: No qwen_project_in keys in checkpoint!")
            print(f"[TRANSFORMER_PATH] This checkpoint may be from before qwen_project_in was trained.")

        m, u = transformer3d.load_state_dict(state_dict, strict=False)
        print(f"[TRANSFORMER_PATH] missing keys: {len(m)}, unexpected keys: {len(u)}")
        if m:
            print(f"[TRANSFORMER_PATH] Missing: {m}")
        assert len(u) == 0, f"Unexpected keys: {u}"

    if args.vae_path is not None:
        print(f"From checkpoint: {args.vae_path}")
        if args.vae_path.endswith("safetensors"):
            from safetensors.torch import load_file, safe_open
            state_dict = load_file(args.vae_path)
        else:
            state_dict = torch.load(args.vae_path, map_location="cpu")
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict

        m, u = vae.load_state_dict(state_dict, strict=False)
        print(f"missing keys: {len(m)}, unexpected keys: {len(u)}")
        assert len(u) == 0
    
    # ====== 设置可训练模块 ======
    # 训练模式：
    # - "all" : 训练全部模块（包括 qwen_project_in）
    # - "transformer" : 训练 transformer 模块，但不训练 qwen_project_in
    # - "project_in" : 只训练 qwen_project_in，不训练其他 transformer 模块
    # - 其他 : 按名称匹配
    transformer3d.train()
    
    train_mode_all = "all" in args.trainable_modules
    train_mode_transformer = "transformer" in args.trainable_modules
    train_mode_project_in = "project_in" in args.trainable_modules
    
    if accelerator.is_main_process:
        print("=" * 60)
        if train_mode_all:
            print("[TRAIN MODE] all - Training ALL modules (including qwen_project_in)")
        elif train_mode_transformer:
            print("[TRAIN MODE] transformer - Training transformer modules (EXCLUDING qwen_project_in)")
        elif train_mode_project_in:
            print("[TRAIN MODE] project_in - Training ONLY qwen_project_in")
        else:
            print(f"[TRAIN MODE] custom - Training specified modules: {args.trainable_modules}")
        print("=" * 60)
    
    trainable_count = 0
    for name, param in transformer3d.named_parameters():
        should_train = False
        
        if train_mode_all:
            # all 模式：训练全部
            should_train = True
        elif train_mode_transformer:
            # transformer 模式：训练全部但排除 qwen_project_in
            if "qwen_project_in" not in name:
                should_train = True
        elif train_mode_project_in:
            # project_in 模式：只训练 qwen_project_in
            if "qwen_project_in" in name:
                should_train = True
        else:
            # 自定义模式：按名称匹配
            for trainable_module_name in args.trainable_modules + args.trainable_modules_low_learning_rate:
                if trainable_module_name in name:
                    should_train = True
                    break
        
        if should_train:
            param.requires_grad = True
            trainable_count += 1
            if accelerator.is_main_process:
                print(f"  [TRAINABLE] {name}: {param.shape}")
    
    if accelerator.is_main_process:
        total_params = sum(p.numel() for p in transformer3d.parameters())
        trainable_params = sum(p.numel() for p in transformer3d.parameters() if p.requires_grad)
        print(f"[TRAIN] Total params: {total_params:,}")
        print(f"[TRAIN] Trainable params: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")
        print("=" * 60)

    # Create EMA for the transformer3d.
    if args.use_ema:
        if zero_stage == 3:
            raise NotImplementedError("FSDP does not support EMA.")

        ema_transformer3d = WanTransformer3DModel.from_pretrained(
            os.path.join(args.pretrained_model_name_or_path, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
            transformer_additional_kwargs=transformer_kwargs,  # 使用相同的 kwargs (包含 qwen 参数)
        ).to(weight_dtype)

        ema_transformer3d = EMAModel(ema_transformer3d.parameters(), model_cls=WanTransformer3DModel, model_config=ema_transformer3d.config)

    # `accelerate` 0.16.0 will have better support for customized saving
    # 用于保存训练进度的变量（在 save_model_hook 中使用）
    # 这些变量会在训练循环中更新
    # Hook 注册在 train_sampler 创建之后（见 accelerator.prepare() 后面的代码）
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        training_state = {'global_step': 0, 'first_epoch': 0, 'dataloader_step': 0}

    if args.gradient_checkpointing:
        transformer3d.enable_gradient_checkpointing()
    elif args.selective_ac > 0:
        from videox_fun.utils.ac_handle import apply_checkpointing, partial
        from videox_fun.models.wan_transformer3d import WanAttentionBlock
        apply_selective_ac = partial(apply_checkpointing, block=WanAttentionBlock)
        apply_selective_ac(transformer3d, p=args.selective_ac)

    # Enable TF32 for faster training on Ampere GPUs,
    # cf https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices
    if args.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate * args.gradient_accumulation_steps * args.train_batch_size * accelerator.num_processes
        )

    # Initialize the optimizer
    if args.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError:
            raise ImportError(
                "Please install bitsandbytes to use 8-bit Adam. You can do so by running `pip install bitsandbytes`"
            )

        optimizer_cls = bnb.optim.AdamW8bit
    elif args.use_came:
        try:
            from came_pytorch import CAME
        except:
            raise ImportError(
                "Please install came_pytorch to use CAME. You can do so by running `pip install came_pytorch`"
            )

        optimizer_cls = CAME
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_params = list(filter(lambda p: p.requires_grad, transformer3d.parameters()))
    
    # If no low learning rate modules specified, use single param group with same LR for all
    if not args.trainable_modules_low_learning_rate:
        # Simple case: all trainable params get the same learning rate
        trainable_params_optim = [{'params': trainable_params, 'lr': args.learning_rate}]
        if accelerator.is_main_process:
            print(f"[OPTIMIZER] All {len(trainable_params)} trainable params set to lr: {args.learning_rate}")
    else:
        # Complex case: separate param groups for different learning rates
        trainable_params_optim = [
            {'params': [], 'lr': args.learning_rate},
            {'params': [], 'lr': args.learning_rate / 2},
        ]
        in_already = []
        
        # First pass: add parameters matching trainable_modules patterns (high LR)
        for name, param in transformer3d.named_parameters():
            if not param.requires_grad:
                continue
            if name in in_already:
                continue
            for trainable_module_name in args.trainable_modules:
                if trainable_module_name in name:
                    in_already.append(name)
                    trainable_params_optim[0]['params'].append(param)
                    if accelerator.is_main_process:
                        print(f"Set {name} to lr : {args.learning_rate}")
                    break
        
        # Second pass: add parameters matching trainable_modules_low_learning_rate patterns (low LR)
        for name, param in transformer3d.named_parameters():
            if not param.requires_grad:
                continue
            if name in in_already:
                continue
            for trainable_module_name in args.trainable_modules_low_learning_rate:
                if trainable_module_name in name:
                    in_already.append(name)
                    trainable_params_optim[1]['params'].append(param)
                    if accelerator.is_main_process:
                        print(f"Set {name} to lr : {args.learning_rate / 2}")
                    break
        
        # Third pass: add any remaining trainable parameters (default to high LR)
        for name, param in transformer3d.named_parameters():
            if not param.requires_grad:
                continue
            if name in in_already:
                continue
            in_already.append(name)
            trainable_params_optim[0]['params'].append(param)
            if accelerator.is_main_process:
                print(f"Set {name} to lr (default): {args.learning_rate}")
        
        # Filter out empty param groups
        trainable_params_optim = [pg for pg in trainable_params_optim if len(pg['params']) > 0]
        
        if accelerator.is_main_process:
            total_optim_params = sum(len(pg['params']) for pg in trainable_params_optim)
            print(f"[OPTIMIZER] Total params in optimizer: {total_optim_params} across {len(trainable_params_optim)} param groups")

    if args.use_came:
        optimizer = optimizer_cls(
            trainable_params_optim,
            lr=args.learning_rate,
            # weight_decay=args.adam_weight_decay,
            betas=(0.9, 0.999, 0.9999), 
            eps=(1e-30, 1e-16)
        )
    else:
        optimizer = optimizer_cls(
            trainable_params_optim,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )

    # Get the training dataset
    sample_n_frames_bucket_interval = vae.config.temporal_compression_ratio


    # Get the dataset
    if args.use_ref_condition_dataset:
        # Use RefConditionVideoDataset for training with reference image and condition video
        json_dir = args.ref_condition_json_dir if args.ref_condition_json_dir else args.train_data_meta
        print(f"[DATASET] Using RefConditionVideoDataset from: {json_dir}")
        train_dataset = RefConditionVideoDataset(
            ann_path=json_dir,
            data_root=args.train_data_dir,
            video_sample_size_h=args.video_sample_size_h,
            video_sample_size_w=args.video_sample_size_w,
            video_sample_stride=args.video_sample_stride,
            video_sample_n_frames=args.video_sample_n_frames,
            enable_bucket=args.enable_bucket,
        )
    elif args.pretrain_dataset is not None:
        # 使用 PretrainVideoDataset，直接使用 --pretrain_dataset 指定的 JSON 路径
        print(f"[DATASET] Using PretrainVideoDataset from: {args.pretrain_dataset}")
        train_dataset = PretrainVideoDataset(
            ann_path=args.pretrain_dataset,
            data_root=args.train_data_dir,
            video_sample_size_h=args.video_sample_size_h,
            video_sample_size_w=args.video_sample_size_w,
            video_sample_stride=args.video_sample_stride,
            video_sample_n_frames=args.video_sample_n_frames,
            enable_bucket=args.enable_bucket,
        )
    else:
        print("[DATASET] ERROR: No dataset specified! Use --pretrain_dataset or --use_ref_condition_dataset")
        return
   
        # DataLoaders creation:
        # 使用 ResumableRandomSampler 支持从 checkpoint 恢复数据加载位置
    train_sampler = ResumableRandomSampler(train_dataset, seed=args.seed)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        sampler=train_sampler,  # 使用可恢复的采样器
        persistent_workers=True if args.dataloader_num_workers != 0 else False,
        num_workers=args.dataloader_num_workers,
        # shuffle=True,  # 使用 sampler 时不能设置 shuffle
    )

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
    )

    # Prepare everything with our `accelerator`.
    transformer3d, optimizer, train_dataloader, lr_scheduler = accelerator.prepare(
        transformer3d, optimizer, train_dataloader, lr_scheduler
    )

    # ====== 注册 save/load state hooks (必须在 train_sampler 创建之后) ======
    if version.parse(accelerate.__version__) >= version.parse("0.16.0"):
        if fsdp_stage != 0:
            def save_model_hook_fsdp(models, weights, output_dir):
                """FSDP 完整状态保存：保存模型权重、optimizer state 和 sampler 状态
                
                参考 BAGEL 的实现，使用 FULL_STATE_DICT 模式确保保存完整的模型和 optimizer 状态。
                """
                from safetensors.torch import save_file
                import json
                import torch.distributed as dist
                from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
                from torch.distributed.fsdp import StateDictType, FullStateDictConfig, FullOptimStateDictConfig
                
                model = models[-1]
                
                # 使用 FULL_STATE_DICT 模式获取完整的 model 和 optimizer state
                # rank0_only=True 表示只在 rank0 上聚合完整的 state dict
                full_state_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
                full_optim_config = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
                
                print(f"[SAVE] Rank {accelerator.process_index}: Gathering full model and optimizer state from FSDP shards...")
                
                # 获取原始 optimizer (accelerator 可能会包装 optimizer)
                if hasattr(optimizer, 'optimizer'):
                    raw_optimizer = optimizer.optimizer
                else:
                    raw_optimizer = optimizer
                
                # 在 FULL_STATE_DICT 模式下获取完整的 state dict
                with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_state_config, full_optim_config):
                    # 获取模型 state dict (所有 rank 参与，但只有 rank0 有完整数据)
                    model_state_dict = model.state_dict()
                    
                    # 获取 optimizer state dict (所有 rank 参与，但只有 rank0 有完整数据)
                    optim_state_dict = FSDP.optim_state_dict(model, raw_optimizer)
                
                # 只在 rank0 保存文件
                if accelerator.is_main_process:
                    # ====== 保存模型权重 ======
                    model_state_dict_dtype = {k: v.to(dtype=weight_dtype) for k, v in model_state_dict.items()}
                    safetensor_save_path = os.path.join(output_dir, "diffusion_pytorch_model.safetensors")
                    save_file(model_state_dict_dtype, safetensor_save_path, metadata={"format": "pt"})
                    print(f"[SAVE] Saved full model ({len(model_state_dict_dtype)} keys) to: {safetensor_save_path}")
                    
                    # ====== 保存完整 optimizer state ======
                    optimizer_save_path = os.path.join(output_dir, "optimizer_full_state.pt")
                    torch.save(optim_state_dict, optimizer_save_path)
                    
                    # 验证 optimizer state
                    if 'state' in optim_state_dict:
                        num_params = len(optim_state_dict['state'])
                        print(f"[SAVE] Saved full optimizer state ({num_params} params) to: {optimizer_save_path}")
                    else:
                        print(f"[SAVE] Saved optimizer state (keys: {list(optim_state_dict.keys())}) to: {optimizer_save_path}")
                    
                    # ====== 保存 transformer config ======
                    unwrapped_model = accelerator.unwrap_model(models[-1])
                    config_path = os.path.join(output_dir, "config.json")
                    with open(config_path, "w") as f:
                        json.dump(dict(unwrapped_model.config), f, indent=2)
                    
                    # ====== 保存 sampler 状态 ======
                    training_state['sampler_state'] = train_sampler.get_state()
                    
                    # ====== 保存 Python random 状态（确保数据加载的随机性一致）======
                    import random
                    training_state['python_random_state'] = random.getstate()
                    
                    training_state_path = os.path.join(output_dir, "training_state.pkl")
                    with open(training_state_path, 'wb') as f:
                        pickle.dump(training_state, f)
                    print(f"[SAVE] Saved training state: step={training_state['global_step']}, epoch={training_state.get('first_epoch', 'N/A')}, sampler pos={train_sampler.get_position()}")
                    print(f"[SAVE] Saved Python random state for data loading consistency")
                    
                    # ====== 保存 lr_scheduler 状态 ======
                    scheduler_save_path = os.path.join(output_dir, "scheduler.pt")
                    torch.save(lr_scheduler.state_dict(), scheduler_save_path)
                    print(f"[SAVE] Saved lr_scheduler state to: {scheduler_save_path}")
                    
                    # 打印 qwen_project_in 信息和完整文件清单
                    qwen_keys = [k for k in model_state_dict_dtype.keys() if 'qwen_project_in' in k]
                    if qwen_keys:
                        print(f"[SAVE] Model contains {len(qwen_keys)} qwen_project_in parameters")
                    
                    # 打印完整的保存摘要
                    print(f"[SAVE] Checkpoint saved to: {output_dir}")
                    print(f"[SAVE] Files:")
                    print(f"  ✓ diffusion_pytorch_model.safetensors")
                    print(f"  ✓ optimizer_full_state.pt")
                    print(f"  ✓ scheduler.pt")
                    print(f"  ✓ training_state.pkl")
                    print(f"  ✓ config.json")
                    print(f"  ✓ random_states_0.pkl (saved by accelerator)")
                
                # 同步所有 rank，确保保存完成
                if dist.is_initialized():
                    dist.barrier()
                    print(f"[SAVE] Rank {accelerator.process_index}: Save completed and synchronized")
            
            def load_model_hook_fsdp(models, input_dir):
                """FSDP checkpoint 加载：加载 training_state 和 sampler
                
                注意：model, optimizer, scheduler, RNG 由 accelerator.load_state() 自动加载
                这个 hook 只需要加载 training_state.pkl 中的元数据
                """
                if accelerator.is_main_process:
                    print(f"[LOAD HOOK] Loading training state from: {input_dir}")
                
                training_state_path = os.path.join(input_dir, "training_state.pkl")
                if os.path.exists(training_state_path):
                    with open(training_state_path, 'rb') as f:
                        loaded_state = pickle.load(f)
                        training_state.update(loaded_state)
                    
                    if accelerator.is_main_process:
                        print(f"[LOAD HOOK] ✓ Training state: step={training_state.get('global_step', 'N/A')}, epoch={training_state.get('first_epoch', 'N/A')}")
                    
                    # 恢复 Python random 状态（确保数据加载的随机性一致）
                    if 'python_random_state' in training_state:
                        import random
                        random.setstate(training_state['python_random_state'])
                        if accelerator.is_main_process:
                            print(f"[LOAD HOOK] ✓ Python random state restored (for data loading consistency)")
                    else:
                        if accelerator.is_main_process:
                            print(f"[LOAD HOOK] ⚠️  No python_random_state in training_state.pkl (may cause data order change)")
                    
                    # 恢复 sampler 状态
                    if 'sampler_state' in training_state:
                        train_sampler.load_state(training_state['sampler_state'])
                        if accelerator.is_main_process:
                            print(f"[LOAD HOOK] ✓ Sampler state: epoch={train_sampler.current_epoch}, pos={train_sampler.get_position()}")
                    else:
                        if accelerator.is_main_process:
                            print(f"[LOAD HOOK] ⚠️  No sampler_state in training_state.pkl")
                else:
                    if accelerator.is_main_process:
                        print(f"[LOAD HOOK] ⚠️  training_state.pkl not found in {input_dir}")
            
            accelerator.register_save_state_pre_hook(save_model_hook_fsdp)
            accelerator.register_load_state_pre_hook(load_model_hook_fsdp)
            print("[HOOKS] Registered FSDP save/load hooks")
        
        elif zero_stage == 3:
            def save_model_hook_zero3(models, weights, output_dir):
                """DeepSpeed Zero3 保存"""
                accelerate_state_dict = accelerator.get_state_dict(models[-1], unwrap=True)
                if accelerator.is_main_process:
                    from safetensors.torch import save_file
                    import json
                    safetensor_save_path = os.path.join(output_dir, "diffusion_pytorch_model.safetensors")
                    save_file(accelerate_state_dict, safetensor_save_path, metadata={"format": "pt"})
                    
                    # 保存 sampler 状态
                    training_state['sampler_state'] = train_sampler.get_state()
                    with open(os.path.join(output_dir, "training_state.pkl"), 'wb') as f:
                        pickle.dump(training_state, f)
            
            def load_model_hook_zero3(models, input_dir):
                """DeepSpeed Zero3 加载"""
                training_state_path = os.path.join(input_dir, "training_state.pkl")
                if os.path.exists(training_state_path):
                    with open(training_state_path, 'rb') as f:
                        loaded_state = pickle.load(f)
                        training_state.update(loaded_state)
                    if 'sampler_state' in training_state:
                        train_sampler.load_state(training_state['sampler_state'])
                        print(f"[LOAD HOOK] Restored sampler: pos={train_sampler.get_position()}")
            
            accelerator.register_save_state_pre_hook(save_model_hook_zero3)
            accelerator.register_load_state_pre_hook(load_model_hook_zero3)
            print("[HOOKS] Registered DeepSpeed Zero3 save/load hooks")
        
        else:
            def save_model_hook_default(models, weights, output_dir):
                """默认保存"""
                if accelerator.is_main_process:
                    if args.use_ema:
                        ema_transformer3d.save_pretrained(os.path.join(output_dir, "transformer_ema"))
                    models[0].save_pretrained(os.path.join(output_dir, "transformer"))
                    if not args.use_deepspeed:
                        weights.pop()
                    
                    # 保存 sampler 状态
                    training_state['sampler_state'] = train_sampler.get_state()
                    with open(os.path.join(output_dir, "training_state.pkl"), 'wb') as f:
                        pickle.dump(training_state, f)
            
            def load_model_hook_default(models, input_dir):
                """默认加载"""
                if args.use_ema:
                    load_model = WanTransformer3DModel.from_pretrained(
                        input_dir, subfolder="transformer_ema",
                        transformer_additional_kwargs=transformer_kwargs
                    )
                    load_model = EMAModel(load_model.parameters(), model_cls=WanTransformer3DModel, model_config=load_model.config)
                    ema_transformer3d.load_state_dict(load_model.state_dict())
                    ema_transformer3d.to(accelerator.device)
                    del load_model
                
                for i in range(len(models)):
                    model = models.pop()
                    load_model = WanTransformer3DModel.from_pretrained(
                        input_dir, subfolder="transformer",
                        transformer_additional_kwargs=transformer_kwargs
                    )
                    model.register_to_config(**load_model.config)
                    model.load_state_dict(load_model.state_dict())
                    del load_model
                
                # 恢复 sampler 状态
                training_state_path = os.path.join(input_dir, "training_state.pkl")
                if os.path.exists(training_state_path):
                    with open(training_state_path, 'rb') as f:
                        loaded_state = pickle.load(f)
                        training_state.update(loaded_state)
                    if 'sampler_state' in training_state:
                        train_sampler.load_state(training_state['sampler_state'])
                        print(f"[LOAD HOOK] Restored sampler: pos={train_sampler.get_position()}")
            
            accelerator.register_save_state_pre_hook(save_model_hook_default)
            accelerator.register_load_state_pre_hook(load_model_hook_default)
            print("[HOOKS] Registered default save/load hooks")

    if fsdp_stage != 0:
        from functools import partial
        from videox_fun.dist import set_multi_gpus_devices, shard_model
        shard_fn = partial(shard_model, device_id=accelerator.device, param_dtype=weight_dtype)
        if text_encoder is not None:
            text_encoder = shard_fn(text_encoder)

    if args.use_ema:
        ema_transformer3d.to(accelerator.device)

    # Move text_encode and vae to gpu and cast to weight_dtype
    vae.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if text_encoder is not None and not args.enable_text_encoder_in_dataloader:
        text_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)
    if qwen_encoder is not None:
        qwen_encoder.to(accelerator.device if not args.low_vram else "cpu")
        print(f"[QWEN-ENCODER] Moved qwen_encoder to {accelerator.device if not args.low_vram else 'cpu'}")
    if args.train_mode != "normal":
        clip_image_encoder.to(accelerator.device if not args.low_vram else "cpu", dtype=weight_dtype)

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.gradient_accumulation_steps)
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # We need to initialize the trackers we use, and also store our configuration.
    # The trackers initializes automatically on the main process.
    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        keys_to_pop = [k for k, v in tracker_config.items() if isinstance(v, list)]
        for k in keys_to_pop:
            tracker_config.pop(k)
            print(f"Removed tracker_config['{k}']")
        accelerator.init_trackers(args.tracker_project_name, tracker_config)

    # Function for unwrapping if model was compiled with `torch.compile`.
    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # Train!
    total_batch_size = args.train_batch_size * accelerator.num_processes * args.gradient_accumulation_steps

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")
    global_step = 0
    first_epoch = 0

    # Potentially load in the weights and states from a previous save
    # NOTE: For FSDP, we use accelerator.load_state() which handles everything properly
    # This section only handles metadata and validation
    
    if args.resume_from_checkpoint:
        
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Get the most recent checkpoint
            dirs = os.listdir(args.output_dir)
            dirs = [d for d in dirs if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if len(dirs) > 0 else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' does not exist. Starting a new training run."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
            checkpoint_path = os.path.join(args.output_dir, path)

            # ====== 加载训练进度信息 ======
            training_state_path = os.path.join(checkpoint_path, "training_state.pkl")
            pkl_path = os.path.join(checkpoint_path, "sampler_pos_start.pkl")
            
            if os.path.exists(training_state_path):
                with open(training_state_path, 'rb') as file:
                    loaded_training_state = pickle.load(file)
                first_epoch = loaded_training_state.get('first_epoch', global_step // num_update_steps_per_epoch)
                print(f"[RESUME] Loaded training_state.pkl: global_step={loaded_training_state.get('global_step')}, epoch={first_epoch}")
            elif os.path.exists(pkl_path):
                with open(pkl_path, 'rb') as file:
                    _, first_epoch = pickle.load(file)
                print(f"[RESUME] Loaded sampler_pos_start.pkl: epoch={first_epoch}")
            else:
                first_epoch = global_step // num_update_steps_per_epoch
                print(f"[RESUME] ⚠️  WARNING: No training state file found")
                print(f"[RESUME] Calculated first_epoch={first_epoch} from global_step")
                print(f"[RESUME] Sampler position will NOT be restored - data order will differ")
                print(f"[RESUME] This usually doesn't cause loss spikes, but training trajectory may vary")
                
                # 可选：自动创建 training_state.pkl
                if accelerator.is_main_process:
                    print(f"[RESUME] Creating basic training_state.pkl...")
                    training_state_to_save = {
                        'global_step': global_step,
                        'first_epoch': first_epoch,
                        'dataloader_step': 0,
                    }
                    try:
                        with open(training_state_path, 'wb') as f:
                            pickle.dump(training_state_to_save, f)
                        print(f"[RESUME] ✓ Created training_state.pkl for future use")
                    except Exception as e:
                        print(f"[RESUME] ⚠️  Failed to create training_state.pkl: {e}")

            accelerator.print(f"Resuming from checkpoint {path}")
            
            # ====== 使用 accelerator.load_state() 加载所有状态 ======
            # 这会正确加载 model, optimizer, scheduler, RNG states
            print(f"[RESUME] Loading full training state via accelerator.load_state()...")
            accelerator.load_state(checkpoint_path)
            print(f"[RESUME] Successfully loaded all states (model, optimizer, scheduler, RNG)")
            
            # 验证 optimizer 状态是否正确加载
            try:
                if hasattr(optimizer, 'optimizer'):
                    raw_optimizer = optimizer.optimizer
                else:
                    raw_optimizer = optimizer
                opt_state = raw_optimizer.state_dict()
                if len(opt_state.get('state', {})) == 0:
                    print("[RESUME] ⚠️  WARNING: Optimizer state is EMPTY after loading!")
                    print("[RESUME] This will cause loss spikes! Check if optimizer_full_state.pt exists.")
                else:
                    print(f"[RESUME] ✓ Optimizer state has {len(opt_state['state'])} parameter entries")
                    # 检查 momentum buffers
                    first_param_state = list(opt_state['state'].values())[0] if opt_state['state'] else {}
                    if 'exp_avg' in first_param_state:
                        print(f"[RESUME] ✓ Momentum buffers (exp_avg) present")
                    else:
                        print(f"[RESUME] ⚠️  WARNING: No momentum buffers found!")
            except Exception as e:
                print(f"[RESUME] Error verifying optimizer state: {e}")
            
            # 验证 scheduler 状态和 learning rate
            try:
                current_lr = lr_scheduler.get_last_lr()
                print(f"[RESUME] ✓ LR Scheduler loaded")
                print(f"[RESUME]   Current LR(s): {current_lr}")
                
                # 检查每个 param group 的 LR
                for i, lr in enumerate(current_lr):
                    if lr <= 0:
                        print(f"[RESUME] ❌ ERROR: Param group {i} has LR <= 0: {lr}")
                        print(f"[RESUME] This WILL cause training failure!")
                    elif lr > 1.0:
                        print(f"[RESUME] ⚠️  WARNING: Param group {i} has very high LR: {lr}")
                    else:
                        print(f"[RESUME]   ✓ Param group {i} LR is valid: {lr}")
                
                # 检查 step count
                if hasattr(lr_scheduler, '_step_count'):
                    print(f"[RESUME]   Scheduler step count: {lr_scheduler._step_count}")
                    if lr_scheduler._step_count != global_step:
                        print(f"[RESUME]   ⚠️  WARNING: Scheduler step ({lr_scheduler._step_count}) != global_step ({global_step})")
                
                # 比较初始 LR 和当前 LR
                if hasattr(lr_scheduler, 'base_lrs'):
                    base_lrs = lr_scheduler.base_lrs
                    print(f"[RESUME]   Base LR(s): {base_lrs}")
                    for i, (base_lr, curr_lr) in enumerate(zip(base_lrs, current_lr)):
                        ratio = curr_lr / base_lr if base_lr > 0 else 0
                        print(f"[RESUME]   Param group {i}: {curr_lr:.2e} ({ratio*100:.1f}% of base {base_lr:.2e})")
                
            except Exception as e:
                print(f"[RESUME] Error verifying scheduler state: {e}")
                import traceback
                traceback.print_exc()
                
    else:
        initial_global_step = 0
    

    progress_bar = tqdm(
        range(0, args.max_train_steps),
        initial=initial_global_step,
        desc="Steps",
        # Only show the progress bar once on each machine.
        disable=not accelerator.is_local_main_process,
    )

    if args.multi_stream and args.train_mode != "normal":
        # create extra cuda streams to speedup inpaint vae computation
        vae_stream_1 = torch.cuda.Stream()
        vae_stream_2 = torch.cuda.Stream()
    else:
        vae_stream_1 = None
        vae_stream_2 = None

    idx_sampling = DiscreteSampling(args.train_sampling_steps, uniform_sampling=args.uniform_sampling)

    for epoch in range(first_epoch, args.num_train_epochs):
        train_loss = 0.0
        # 设置 sampler 的 epoch，用于数据打乱和恢复
        train_sampler.set_epoch(epoch)
        if accelerator.is_main_process:
            print(f"[EPOCH {epoch}] Starting epoch, sampler position={train_sampler.get_position()}, total={len(train_sampler.data_source)}")
        
        for step, batch in enumerate(train_dataloader):
            # Data batch sanity check
            # if epoch == first_epoch and step == 0:
            #     pixel_values, texts = batch['pixel_values'].cpu(), batch['text']
            #     pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
            #     os.makedirs(os.path.join(args.output_dir, "sanity_check"), exist_ok=True)
            #     for idx, (pixel_value, text) in enumerate(zip(pixel_values, texts)):
            #         pixel_value = pixel_value[None, ...]
            #         gif_name = '-'.join(text.replace('/', '').split()[:10]) if not text == '' else f'{global_step}-{idx}'
            #         save_videos_grid(pixel_value, f"{args.output_dir}/sanity_check/{gif_name[:10]}.gif", rescale=True)
            #     if args.train_mode != "normal":
            #         clip_pixel_values, mask_pixel_values, texts = batch['clip_pixel_values'].cpu(), batch['mask_pixel_values'].cpu(), batch['text']
            #         mask_pixel_values = rearrange(mask_pixel_values, "b f c h w -> b c f h w")
            #         for idx, (clip_pixel_value, pixel_value, text) in enumerate(zip(clip_pixel_values, mask_pixel_values, texts)):
            #             pixel_value = pixel_value[None, ...]
            #             Image.fromarray(np.uint8(clip_pixel_value)).save(f"{args.output_dir}/sanity_check/clip_{gif_name[:10] if not text == '' else f'{global_step}-{idx}'}.png")
            #             save_videos_grid(pixel_value, f"{args.output_dir}/sanity_check/mask_{gif_name[:10] if not text == '' else f'{global_step}-{idx}'}.gif", rescale=True)

            with accelerator.accumulate(transformer3d):
                # Convert images to latent space
                pixel_values = batch["pixel_values"].to(weight_dtype)

                # Increase the batch size when the length of the latent sequence of the current sample is small
                if args.auto_tile_batch_size and args.training_with_video_token_length and zero_stage != 3:
                    if args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 16 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                        pixel_values = torch.tile(pixel_values, (4, 1, 1, 1, 1))
                        if args.enable_text_encoder_in_dataloader:
                            batch['encoder_hidden_states'] = torch.tile(batch['encoder_hidden_states'], (4, 1, 1))
                            batch['encoder_attention_mask'] = torch.tile(batch['encoder_attention_mask'], (4, 1))
                        else:
                            batch['text'] = batch['text'] * 4
                    elif args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 4 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                        pixel_values = torch.tile(pixel_values, (2, 1, 1, 1, 1))
                        if args.enable_text_encoder_in_dataloader:
                            batch['encoder_hidden_states'] = torch.tile(batch['encoder_hidden_states'], (2, 1, 1))
                            batch['encoder_attention_mask'] = torch.tile(batch['encoder_attention_mask'], (2, 1))
                        else:
                            batch['text'] = batch['text'] * 2
                
                if args.train_mode != "normal":
                    clip_pixel_values = batch["clip_pixel_values"].to(weight_dtype)
                    mask_pixel_values = batch["mask_pixel_values"].to(weight_dtype)
                    mask = batch["mask"].to(weight_dtype)
                    # Increase the batch size when the length of the latent sequence of the current sample is small
                    if args.auto_tile_batch_size and args.training_with_video_token_length and zero_stage != 3:
                        if args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 16 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                            clip_pixel_values = torch.tile(clip_pixel_values, (4, 1, 1, 1))
                            mask_pixel_values = torch.tile(mask_pixel_values, (4, 1, 1, 1, 1))
                            mask = torch.tile(mask, (4, 1, 1, 1, 1))
                        elif args.video_sample_n_frames * args.token_sample_size * args.token_sample_size // 4 >= pixel_values.size()[1] * pixel_values.size()[3] * pixel_values.size()[4]:
                            clip_pixel_values = torch.tile(clip_pixel_values, (2, 1, 1, 1))
                            mask_pixel_values = torch.tile(mask_pixel_values, (2, 1, 1, 1, 1))
                            mask = torch.tile(mask, (2, 1, 1, 1, 1))

                if args.random_frame_crop:
                    def _create_special_list(length):
                        if length == 1:
                            return [1.0]
                        if length >= 2:
                            last_element = 0.90
                            remaining_sum = 1.0 - last_element
                            other_elements_value = remaining_sum / (length - 1)
                            special_list = [other_elements_value] * (length - 1) + [last_element]
                            return special_list
                    select_frames = [_tmp for _tmp in list(range(sample_n_frames_bucket_interval + 1, args.video_sample_n_frames + sample_n_frames_bucket_interval, sample_n_frames_bucket_interval))]
                    select_frames_prob = np.array(_create_special_list(len(select_frames)))
                    
                    if len(select_frames) != 0:
                        if rng is None:
                            temp_n_frames = np.random.choice(select_frames, p = select_frames_prob)
                        else:
                            temp_n_frames = rng.choice(select_frames, p = select_frames_prob)
                    else:
                        temp_n_frames = 1

                    # Magvae needs the number of frames to be 4n + 1.
                    temp_n_frames = (temp_n_frames - 1) // sample_n_frames_bucket_interval + 1

                    pixel_values = pixel_values[:, :temp_n_frames, :, :]

                    if args.train_mode != "normal":
                        mask_pixel_values = mask_pixel_values[:, :temp_n_frames, :, :]
                        mask = mask[:, :temp_n_frames, :, :]
                    
                # Keep all node same token length to accelerate the traning when resolution grows.
                if args.keep_all_node_same_token_length:
                    if args.token_sample_size > 256:
                        numbers_list = list(range(256, args.token_sample_size + 1, 128))

                        if numbers_list[-1] != args.token_sample_size:
                            numbers_list.append(args.token_sample_size)
                    else:
                        numbers_list = [256]
                    numbers_list = [_number * _number * args.video_sample_n_frames for _number in  numbers_list]
            
                    actual_token_length = index_rng.choice(numbers_list)
                    actual_video_length = (min(
                            actual_token_length / pixel_values.size()[-1] / pixel_values.size()[-2], args.video_sample_n_frames
                    ) - 1) // sample_n_frames_bucket_interval * sample_n_frames_bucket_interval + 1
                    actual_video_length = int(max(actual_video_length, 1))

                    # Magvae needs the number of frames to be 4n + 1.
                    actual_video_length = (actual_video_length - 1) // sample_n_frames_bucket_interval + 1

                    pixel_values = pixel_values[:, :actual_video_length, :, :]
                    if args.train_mode != "normal":
                        mask_pixel_values = mask_pixel_values[:, :actual_video_length, :, :]
                        mask = mask[:, :actual_video_length, :, :]

                # Make the inpaint latents to be zeros.
                if args.train_mode != "normal":
                    t2v_flag = [(_mask == 1).all() for _mask in mask]
                    new_t2v_flag = []
                    for _mask in t2v_flag:
                        if _mask and np.random.rand() < 0.90:
                            new_t2v_flag.append(0)
                        else:
                            new_t2v_flag.append(1)
                    t2v_flag = torch.from_numpy(np.array(new_t2v_flag)).to(accelerator.device, dtype=weight_dtype)

                if args.low_vram:
                    torch.cuda.empty_cache()
                    vae.to(accelerator.device)
                    if args.train_mode != "normal":
                        clip_image_encoder.to(accelerator.device)
                    if text_encoder is not None and not args.enable_text_encoder_in_dataloader:
                        text_encoder.to("cpu")

                with torch.no_grad():
                    # This way is quicker when batch grows up
                    def _batch_encode_vae(pixel_values):
                        pixel_values = rearrange(pixel_values, "b f c h w -> b c f h w")
                        bs = args.vae_mini_batch
                        new_pixel_values = []
                        for i in range(0, pixel_values.shape[0], bs):
                            pixel_values_bs = pixel_values[i : i + bs]
                            pixel_values_bs = vae.encode(pixel_values_bs)[0]
                            pixel_values_bs = pixel_values_bs.sample()
                            new_pixel_values.append(pixel_values_bs)
                        return torch.cat(new_pixel_values, dim = 0)
                    if vae_stream_1 is not None:
                        vae_stream_1.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(vae_stream_1):
                            latents = _batch_encode_vae(pixel_values)
                    else:
                        latents = _batch_encode_vae(pixel_values)

                    # ====== 编码 condition_video 和 reference_image (不加噪声) ======
                    if args.use_ref_condition_dataset:
                        condition_video = batch["condition_video"].to(weight_dtype)
                        reference_image = batch["reference_image"].to(weight_dtype)
                        # 编码 condition_video latents
                        condition_video_latents = _batch_encode_vae(condition_video)
                        # 编码 reference_image latents (已经 repeat 到视频长度)
                        condition_image_latents = _batch_encode_vae(reference_image)
                    else:
                        condition_video_latents = None
                        condition_image_latents = None

                    if args.train_mode != "normal":
                        return
                                                
                # wait for latents = vae.encode(pixel_values) to complete
                if vae_stream_1 is not None:
                    torch.cuda.current_stream().wait_stream(vae_stream_1)

                if args.low_vram:
                    vae.to('cpu')
                    if args.train_mode != "normal":
                        clip_image_encoder.to('cpu')
                    torch.cuda.empty_cache()
                    if text_encoder is not None and not args.enable_text_encoder_in_dataloader:
                        text_encoder.to(accelerator.device)
                    if qwen_encoder is not None:
                        qwen_encoder.to(accelerator.device)

                # ====== Get prompt embeddings based on encoder mode ======
                if args.qwen_encoder_mode is not None:
                    # Use Qwen encoder - 直接获取 encoder_hidden_states
                    prompt_embeds, prompt_embeds_mask = qwen_encoder.get_prompt_embeddings(
                        prompts=batch['text'],
                        # prompts=[''],# To get the system token index and drop them
                        images=batch.get('reference_image') if args.use_ref_condition_dataset else None,
                        videos=batch.get('condition_video') if args.use_ref_condition_dataset else None,
                        device=latents.device,
                        dtype=weight_dtype,
                        mode=args.qwen_encoder_mode  # "t2v" or "edit"
                    )
                    # drop_idx = 72
                    # prompt_embeds = [p[drop_idx:,...] for p in prompt_embeds]
                    # prompt_embeds = torch.cat(prompt_embeds, dim=0)
                    # print(batch['text'])
                    # print(prompt_embeds.shape)
                    # import pdb;pdb.set_trace()
                    # prompt_embeds is already a list of [L, D] tensors, which is what transformer expects
                
                elif args.enable_text_encoder_in_dataloader:
                    prompt_embeds = batch['encoder_hidden_states'].to(device=latents.device)
                else:
                    with torch.no_grad():
                        prompt_ids = tokenizer(
                            batch['text'], 
                            padding="max_length", 
                            max_length=args.tokenizer_max_length, 
                            truncation=True, 
                            add_special_tokens=True, 
                            return_tensors="pt"
                        )
                        text_input_ids = prompt_ids.input_ids
                        prompt_attention_mask = prompt_ids.attention_mask

                        seq_lens = prompt_attention_mask.gt(0).sum(dim=1).long()
                        prompt_embeds = text_encoder(text_input_ids.to(latents.device), attention_mask=prompt_attention_mask.to(latents.device))[0]
                        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]

                if args.low_vram and text_encoder is not None and not args.enable_text_encoder_in_dataloader:
                    text_encoder.to('cpu')
                    torch.cuda.empty_cache()
                if args.low_vram and qwen_encoder is not None:
                    qwen_encoder.to('cpu')
                    torch.cuda.empty_cache()

                bsz, channel, num_frames, height, width = latents.size()
                noise = torch.randn(latents.size(), device=latents.device, generator=torch_rng, dtype=weight_dtype)

                if not args.uniform_sampling:
                    u = compute_density_for_timestep_sampling(
                        weighting_scheme=args.weighting_scheme,
                        batch_size=bsz,
                        logit_mean=args.logit_mean,
                        logit_std=args.logit_std,
                        mode_scale=args.mode_scale,
                    )
                    indices = (u * noise_scheduler.config.num_train_timesteps).long()
                else:
                    # Sample a random timestep for each image
                    # timesteps = generate_timestep_with_lognorm(0, args.train_sampling_steps, (bsz,), device=latents.device, generator=torch_rng)
                    # timesteps = torch.randint(0, args.train_sampling_steps, (bsz,), device=latents.device, generator=torch_rng)
                    indices = idx_sampling(bsz, generator=torch_rng, device=latents.device)
                    indices = indices.long().cpu()
                timesteps = noise_scheduler.timesteps[indices].to(device=latents.device)

                def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
                    sigmas = noise_scheduler.sigmas.to(device=accelerator.device, dtype=dtype)
                    schedule_timesteps = noise_scheduler.timesteps.to(accelerator.device)
                    timesteps = timesteps.to(accelerator.device)
                    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

                    sigma = sigmas[step_indices].flatten()
                    while len(sigma.shape) < n_dim:
                        sigma = sigma.unsqueeze(-1)
                    return sigma

                # Add noise according to flow matching.
                # zt = (1 - texp) * x + texp * z1
                sigmas = get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

                # Add noise
                target = noise - latents
                
                target_shape = (vae.latent_channels, num_frames, width, height)
                seq_len = math.ceil(
                    (target_shape[2] * target_shape[3]) /
                    (accelerator.unwrap_model(transformer3d).config.patch_size[1] * accelerator.unwrap_model(transformer3d).config.patch_size[2]) *
                    target_shape[1]
                )

                # ====== 训练时直接传入 Tensor，让 accelerator 处理多 GPU 分布 ======
                # noisy_latents: [B, C, F, H, W] - 直接传入 tensor
                # condition_hidden_states: 不加噪声的原始 latents [B, C, F, H, W]
                # condition_timestep: 全 0 (表示 condition 分支不加噪声)
                # condition_timestep = torch.zeros_like(timesteps)
                
                # condition_video 和 condition_image 也直接用 tensor 格式
                if args.use_ref_condition_dataset and condition_video_latents is not None:
                    # 直接传入 latent tensor: [B, C, F, H, W]
                    # 注意：这些已经是 latent space，transformer 会检测并跳过 patch_embedding
                    condition_video_tensor = condition_video_latents
                    condition_image_tensor = condition_image_latents
                    condition_image_tensor = condition_image_tensor[:,:,:1,...]
                else:
                    # PretrainVideoDataset: 传入 None，让 transformer 创建 dummy
                    # 不要传入 zeros_like(latents)，因为那会导致维度混淆
                    condition_video_tensor = None
                    condition_image_tensor = None

                # Predict the noise residual
                with torch.cuda.amp.autocast(dtype=weight_dtype), torch.cuda.device(device=accelerator.device):
                    if not args.use_ref_condition_dataset:  
                        noise_pred = transformer3d(
                            x=noisy_latents,  # 直接传入 tensor [B, C, F, H, W]
                            t=timesteps,
                            context=prompt_embeds,
                            seq_len=seq_len,
                            y= None,
                            clip_fea= None,


                        )
                
                def custom_mse_loss(noise_pred, target, weighting=None, threshold=50):
                    noise_pred = noise_pred.float()
                    target = target.float()
                    diff = noise_pred - target
                    mse_loss = F.mse_loss(noise_pred, target, reduction='none')
                    mask = (diff.abs() <= threshold).float()
                    masked_loss = mse_loss * mask
                    if weighting is not None:
                        masked_loss = masked_loss * weighting
                    final_loss = masked_loss.mean()
                    return final_loss
                
                weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.weighting_scheme, sigmas=sigmas)
                loss = custom_mse_loss(noise_pred.float(), target.float(), weighting.float())
                loss = loss.mean()

                if args.motion_sub_loss and noise_pred.size()[2] > 2:
                    gt_sub_noise = noise_pred[:, :, 1:].float() - noise_pred[:, :, :-1].float()
                    pre_sub_noise = target[:, :, 1:].float() - target[:, :, :-1].float()
                    sub_loss = F.mse_loss(gt_sub_noise, pre_sub_noise, reduction="mean")
                    loss = loss * (1 - args.motion_sub_loss_ratio) + sub_loss * args.motion_sub_loss_ratio

                # Gather the losses across all processes for logging (if we use distributed training).
                avg_loss = accelerator.gather(loss.repeat(args.train_batch_size)).mean()
                train_loss += avg_loss.item() / args.gradient_accumulation_steps

                # Backpropagate
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    if not args.use_deepspeed and not args.use_fsdp:
                        trainable_params_grads = [p.grad for p in trainable_params if p.grad is not None]
                        trainable_params_total_norm = torch.norm(torch.stack([torch.norm(g.detach(), 2) for g in trainable_params_grads]), 2)
                        max_grad_norm = linear_decay(args.max_grad_norm * args.initial_grad_norm_ratio, args.max_grad_norm, args.abnormal_norm_clip_start, global_step)
                        if trainable_params_total_norm / max_grad_norm > 5 and global_step > args.abnormal_norm_clip_start:
                            actual_max_grad_norm = max_grad_norm / min((trainable_params_total_norm / max_grad_norm), 10)
                        else:
                            actual_max_grad_norm = max_grad_norm
                    else:
                        actual_max_grad_norm = args.max_grad_norm

                    if not args.use_deepspeed and not args.use_fsdp and args.report_model_info and accelerator.is_main_process:
                        if trainable_params_total_norm > 1 and global_step > args.abnormal_norm_clip_start:
                            for name, param in transformer3d.named_parameters():
                                if param.requires_grad:
                                    writer.add_scalar(f'gradients/before_clip_norm/{name}', param.grad.norm(), global_step=global_step)

                    norm_sum = accelerator.clip_grad_norm_(trainable_params, actual_max_grad_norm)
                    if not args.use_deepspeed and not args.use_fsdp and args.report_model_info and accelerator.is_main_process:
                        writer.add_scalar(f'gradients/norm_sum', norm_sum, global_step=global_step)
                        writer.add_scalar(f'gradients/actual_max_grad_norm', actual_max_grad_norm, global_step=global_step)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Checks if the accelerator has performed an optimization step behind the scenes
            if accelerator.sync_gradients:

                if args.use_ema:
                    ema_transformer3d.step(transformer3d.parameters())
                progress_bar.update(1)
                global_step += 1
                accelerator.log({"train_loss": train_loss}, step=global_step)
                train_loss = 0.0

                if global_step % args.checkpointing_steps == 0:
                    if args.use_deepspeed or args.use_fsdp or accelerator.is_main_process:
                        # _before_ saving state, check if this save would set us over the `checkpoints_total_limit`
                        if args.checkpoints_total_limit is not None:
                            checkpoints = os.listdir(args.output_dir)
                            checkpoints = [d for d in checkpoints if d.startswith("checkpoint")]
                            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))

                            # before we save the new checkpoint, we need to have at _most_ `checkpoints_total_limit - 1` checkpoints
                            if len(checkpoints) >= args.checkpoints_total_limit:
                                num_to_remove = len(checkpoints) - args.checkpoints_total_limit + 1
                                removing_checkpoints = checkpoints[0:num_to_remove]

                                logger.info(
                                    f"{len(checkpoints)} checkpoints already exist, removing {len(removing_checkpoints)} checkpoints"
                                )
                                logger.info(f"removing checkpoints: {', '.join(removing_checkpoints)}")

                                for removing_checkpoint in removing_checkpoints:
                                    removing_checkpoint = os.path.join(args.output_dir, removing_checkpoint)
                                    shutil.rmtree(removing_checkpoint)

                        gc.collect()
                        torch.cuda.empty_cache()
                        torch.cuda.ipc_collect()
                        
                        # 更新训练状态，供 save_model_hook 使用
                        training_state['global_step'] = global_step
                        training_state['first_epoch'] = epoch
                        training_state['dataloader_step'] = step
                        
                        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
                        accelerator.save_state(save_path)
                        logger.info(f"Saved state to {save_path}")

            logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            progress_bar.set_postfix(**logs)

            if global_step >= args.max_train_steps:
                break

    # Create the pipeline using the trained modules and save it.
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        transformer3d = unwrap_model(transformer3d)
        if args.use_ema:
            ema_transformer3d.copy_to(transformer3d.parameters())

    if args.use_deepspeed or args.use_fsdp or accelerator.is_main_process:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        
        # 更新训练状态，供 save_model_hook 使用
        training_state['global_step'] = global_step
        training_state['first_epoch'] = args.num_train_epochs - 1  # 最后一个 epoch
        training_state['dataloader_step'] = 0
        
        save_path = os.path.join(args.output_dir, f"checkpoint-{global_step}")
        accelerator.save_state(save_path)
        logger.info(f"Saved state to {save_path}")

    accelerator.end_training()


if __name__ == "__main__":
    main()