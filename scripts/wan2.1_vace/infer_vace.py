"""
General-purpose inference script for the Wan2.1 VACE model.

VACE supports multiple modes:
  1. Text-to-Video:     Only provide a prompt (no input video)
  2. Video Inpainting:  Provide video + mask  (mask=1 where to regenerate)
  3. Video-to-Video:    Provide video + auto-generated mask (full or partial)

Usage:
    # Text-to-video (no input video needed)
    python scripts/wan2.1_vace/infer_vace.py --mode t2v --prompt "a cat walking on the beach"

    # Video-to-video (input video as reference, regenerate everything)
    python scripts/wan2.1_vace/infer_vace.py --mode v2v --video data/yf5xBkrfQKg_27_0to134.mp4 --prompt "a cinematic scene"

    # Video inpainting (provide video, mask center region)
    python scripts/wan2.1_vace/infer_vace.py --mode inpaint --video data/yf5xBkrfQKg_27_0to134.mp4 --prompt "a dog"

    # With a fine-tuned checkpoint
    python scripts/wan2.1_vace/infer_vace.py --mode v2v --video data/yf5xBkrfQKg_27_0to134.mp4 \
        --checkpoint output_dir_test/checkpoint-100/transformer/diffusion_pytorch_model.safetensors
"""

import argparse
import math
import os
import sys

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from einops import rearrange
from omegaconf import OmegaConf
from torchvision import transforms

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path))),
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from videox_fun.models import (
    AutoencoderKLWan,
    AutoTokenizer,
    VaceWanTransformer3DModel,
    WanT5EncoderModel,
)
from videox_fun.pipeline import WanVacePipeline
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from videox_fun.utils.utils import save_videos_grid


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with Wan2.1 VACE model")
    parser.add_argument(
        "--mode",
        type=str,
        default="t2v",
        choices=["t2v", "v2v", "inpaint"],
        help="Inference mode: t2v (text-to-video), v2v (video-to-video), inpaint (video inpainting)",
    )
    parser.add_argument("--prompt", type=str, default="a beautiful landscape with mountains and a river")
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--video", type=str, default=None, help="Path to input video (.mp4). Required for v2v and inpaint modes.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to fine-tuned transformer checkpoint (.safetensors)")
    parser.add_argument("--config", type=str, default="config/wan2.1/wan_civitai.yaml")
    parser.add_argument("--model_path", type=str, default="models/Diffusion_Transformer/Wan2.1-VACE-1.3B")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_frames", type=int, default=49, help="Number of video frames to generate")
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale", type=float, default=6.0)
    parser.add_argument("--shift", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_path", type=str, default="inference_results")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    return parser.parse_args()


def load_video_frames(video_path, num_frames, height, width):
    """Load and preprocess video frames from an mp4 file."""
    import decord
    decord.bridge.set_bridge("torch")

    vr = decord.VideoReader(video_path)
    total_frames = len(vr)
    print(f"  Video has {total_frames} frames")

    # Sample frames evenly
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = vr.get_batch(indices)  # (T, H, W, C) uint8

    # Convert to (T, C, H, W) float [0, 1]
    frames = frames.permute(0, 3, 1, 2).float() / 255.0

    # Resize
    resize_tf = transforms.Resize((height, width), antialias=True)
    frames = resize_tf(frames)  # (T, C, H, W)

    # To (B, C, T, H, W) in [0, 1] — pipeline's image_processor will normalize to [-1, 1]
    video_tensor = frames.unsqueeze(0).permute(0, 2, 1, 3, 4)  # (1, C, T, H, W)
    return video_tensor


def create_mask(mode, batch_size, channels, num_frames, height, width):
    """
    Create a mask tensor for the given mode.
    mask = 1.0 means "regenerate this region", mask = 0.0 means "keep original".
    Returns: (B, 1, T, H, W) float tensor
    """
    if mode == "v2v":
        # Full mask: regenerate everything, but the model still uses the input as context
        mask = torch.zeros(batch_size, 1, num_frames, height, width)
        mask[:, :, 2:, :, :] = 1.0
    elif mode == "inpaint":
        # Center mask: regenerate the center 50% region
        mask = torch.zeros(batch_size, 1, num_frames, height, width)
        h_start = height // 4
        h_end = height - height // 4
        w_start = width // 4
        w_end = width - width // 4
        mask[:, :, :, h_start:h_end, w_start:w_end] = 1.0
    else:
        mask = None
    return mask


def main():
    args = parse_args()

    # Set dtype
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    weight_dtype = dtype_map[args.dtype]

    # Validate args
    if args.mode in ("v2v", "inpaint") and args.video is None:
        raise ValueError(f"--video is required for mode '{args.mode}'")

    print(f"=" * 60)
    print(f"VACE Inference - Mode: {args.mode}")
    print(f"=" * 60)

    # ==================== LOAD CONFIG ====================
    config = OmegaConf.load(args.config)

    # ==================== LOAD MODELS ====================
    print("\n[1/4] Loading transformer...")
    # VACE model uses in_dim=16 (its own vace_patch_embedding handles the 96ch context).
    # Override in_dim from the shared config which may have in_dim=32 for non-VACE models.
    transformer_kwargs = OmegaConf.to_container(config["transformer_additional_kwargs"])
    transformer = VaceWanTransformer3DModel.from_pretrained(
        os.path.join(args.model_path, transformer_kwargs.get("transformer_subpath", "transformer")),
        transformer_additional_kwargs=transformer_kwargs,
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    # Optionally load fine-tuned checkpoint
    if args.checkpoint is not None:
        print(f"  Loading checkpoint: {args.checkpoint}")
        if args.checkpoint.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(args.checkpoint)
        else:
            state_dict = torch.load(args.checkpoint, map_location="cpu")
        state_dict = state_dict.get("state_dict", state_dict)
        m, u = transformer.load_state_dict(state_dict, strict=False)
        print(f"  Missing keys: {len(m)}, Unexpected keys: {len(u)}")

    print("[2/4] Loading VAE...")
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(args.model_path, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(weight_dtype)

    print("[3/4] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.model_path, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )

    print("[4/4] Loading text encoder...")
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.model_path, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True,
        torch_dtype=weight_dtype,
    )

    # ==================== BUILD SCHEDULER ====================
    scheduler = FlowUniPCMultistepScheduler(
        **{
            k: v
            for k, v in OmegaConf.to_container(config["scheduler_kwargs"]).items()
            if k in FlowUniPCMultistepScheduler.__init__.__code__.co_varnames
        }
    )

    # ==================== BUILD PIPELINE ====================
    print("\nBuilding pipeline...")
    pipeline = WanVacePipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        transformer=transformer,
        scheduler=scheduler,
    )
    pipeline = pipeline.to(args.device)
    pipeline.transformer.eval()
    pipeline.vae.eval()
    pipeline.text_encoder.eval()

    # ==================== PREPARE INPUTS ====================
    video_input = None
    mask_input = None

    if args.mode in ("v2v", "inpaint"):
        print(f"\nLoading input video: {args.video}")
        video_input = load_video_frames(args.video, args.num_frames, args.height, args.width)
        video_input = video_input.to(args.device, dtype=weight_dtype)

        # Create mask
        mask_input = create_mask(
            args.mode,
            batch_size=1,
            channels=1,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
        )
        mask_input = mask_input.to(args.device, dtype=weight_dtype)
        print(f"  Video shape: {video_input.shape}")
        print(f"  Mask shape:  {mask_input.shape}")

    # ==================== RUN INFERENCE ====================
    print(f"\nRunning inference...")
    print(f"  Prompt: '{args.prompt}'")
    print(f"  Steps: {args.num_inference_steps}, Guidance: {args.guidance_scale}")
    print(f"  Resolution: {args.height}x{args.width}, Frames: {args.num_frames}")

    generator = torch.Generator(device=args.device).manual_seed(args.seed)

    output = pipeline(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt if args.negative_prompt else None,
        video=video_input,
        mask_video=mask_input,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
        shift=args.shift,
    )

    # ==================== SAVE RESULTS ====================
    os.makedirs(args.save_path, exist_ok=True)

    video_out = output.videos  # (B, T, C, H, W) or numpy
    if isinstance(video_out, np.ndarray):
        video_out = torch.from_numpy(video_out)

    # Rearrange to (B, C, T, H, W) for save_videos_grid
    if video_out.dim() == 5 and video_out.shape[1] != 3:
        # Likely (B, T, C, H, W) -> (B, C, T, H, W)
        video_out = video_out.permute(0, 2, 1, 3, 4)

    suffix = f"{args.mode}_{args.seed}"
    output_path = os.path.join(args.save_path, f"vace_output_{suffix}.mp4")
    save_videos_grid(video_out.cpu().float(), output_path, fps=8)
    print(f"\n✓ Output saved to: {output_path}")

    # Also save input video (decoded through VAE) for comparison
    if video_input is not None:
        with torch.no_grad():
            # video_input is [0,1], VAE expects [-1,1]
            vae_input = video_input * 2.0 - 1.0
            decoded_input = pipeline.vae.decode(
                pipeline.vae.encode(vae_input)[0].mode().to(pipeline.vae.dtype)
            ).sample
            decoded_input = (decoded_input / 2 + 0.5).clamp(0, 1)
        input_path = os.path.join(args.save_path, f"vace_input_{suffix}.mp4")
        save_videos_grid(decoded_input.cpu().float(), input_path, fps=8)
        print(f"✓ Input (VAE reconstructed) saved to: {input_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()
