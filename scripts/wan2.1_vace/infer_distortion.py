"""
Inference script for VACE distortion restoration.
Given a video, applies distortion and then uses the trained VACE model to restore it.
This tests whether the model can learn to undo distortions.

Usage:
    python scripts/wan2.1_vace/infer_distortion.py
"""

import os
import sys
import math

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image
from einops import rearrange

current_file_path = os.path.abspath(__file__)
project_roots = [
    os.path.dirname(current_file_path),
    os.path.dirname(os.path.dirname(current_file_path)),
    os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))
]
for project_root in project_roots:
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

from videox_fun.models import (
    AutoencoderKLWan, WanT5EncoderModel, AutoTokenizer,
    VaceWanTransformer3DModel
)
from videox_fun.utils.utils import save_videos_grid
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from videox_fun.utils.distortion_utils import apply_distortion

# ==================== CONFIG ====================
config_path         = "config/wan2.1/wan_civitai.yaml"
model_name          = "models/Diffusion_Transformer/Wan2.1-VACE-1.3B"

# Path to your trained checkpoint (the transformer directory inside checkpoint folder)
# Set to None to test with the base (untrained) model
checkpoint_path     = None  # e.g. "output_dir_test/checkpoint-100/transformer/diffusion_pytorch_model.safetensors"

# Input video (any .mp4 from your data/ directory)
input_video_path    = "data/---_iRTHryQ_13_0to241.mp4"

# Prompt (use empty string for unconditional)
prompt              = ""

# Generation params
sample_size         = [320, 320]   # [H, W] - match training
video_length        = 5            # match training video_sample_n_frames
num_inference_steps = 30
guidance_scale      = 1.0          # 1.0 = no CFG, faster
seed                = 42
shift               = 3
save_path           = "inference_results"

weight_dtype        = torch.bfloat16
device              = "cuda:0"

# ==================== LOAD MODEL ====================
print("Loading config...")
config = OmegaConf.load(config_path)

print("Loading transformer...")
transformer = VaceWanTransformer3DModel.from_pretrained(
    os.path.join(model_name, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
    transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
)

if checkpoint_path is not None:
    print(f"Loading checkpoint: {checkpoint_path}")
    if checkpoint_path.endswith("safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu")
    state_dict = state_dict.get("state_dict", state_dict)
    m, u = transformer.load_state_dict(state_dict, strict=False)
    print(f"  Missing keys: {len(m)}, Unexpected keys: {len(u)}")
else:
    print("No checkpoint specified - using base model (untrained). Output will be random.")

print("Loading VAE...")
vae = AutoencoderKLWan.from_pretrained(
    os.path.join(model_name, config['vae_kwargs'].get('vae_subpath', 'vae')),
    additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
).to(weight_dtype)

print("Loading tokenizer + text encoder...")
tokenizer = AutoTokenizer.from_pretrained(
    os.path.join(model_name, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')),
)
text_encoder = WanT5EncoderModel.from_pretrained(
    os.path.join(model_name, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
    additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
)

# Move to device
transformer.to(device)
vae.to(device)
text_encoder.to(device)
transformer.eval()
vae.eval()
text_encoder.eval()

# ==================== PREPARE INPUT VIDEO ====================
print(f"\nLoading input video: {input_video_path}")
import decord
decord.bridge.set_bridge("torch")
vr = decord.VideoReader(input_video_path)
total_frames = len(vr)
print(f"  Total frames: {total_frames}")

# Sample frames evenly
n_frames = video_length
indices = np.linspace(0, total_frames - 1, n_frames, dtype=int)
frames_tensor = vr.get_batch(indices)  # (T, H, W, C) uint8

# Resize to sample_size
from torchvision import transforms
resize_transform = transforms.Compose([
    transforms.Resize(sample_size, antialias=True),
])
# Convert to (T, C, H, W) float [0, 1]
frames_float = frames_tensor.permute(0, 3, 1, 2).float() / 255.0
frames_resized = resize_transform(frames_float)  # (T, C, H, W)

# ==================== APPLY DISTORTION ====================
print("Applying distortion...")
frames_np = (frames_resized.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)  # (T, H, W, C)
distorted_np = apply_distortion(frames_np)  # (T, H, W, C) uint8
distorted_tensor = torch.from_numpy(distorted_np).permute(0, 3, 1, 2).float() / 255.0  # (T, C, H, W)

# Normalize to [-1, 1] for VAE
clean_pixels = frames_resized * 2.0 - 1.0      # (T, C, H, W) [-1, 1]
distorted_pixels = distorted_tensor * 2.0 - 1.0  # (T, C, H, W) [-1, 1]

# Add batch dim and rearrange to (B, C, T, H, W)
clean_pixels = clean_pixels.unsqueeze(0).permute(0, 2, 1, 3, 4).to(device, dtype=weight_dtype)        # (1, C, T, H, W)
distorted_pixels = distorted_pixels.unsqueeze(0).permute(0, 2, 1, 3, 4).to(device, dtype=weight_dtype)  # (1, C, T, H, W)

# ==================== ENCODE WITH VAE ====================
print("Encoding with VAE...")
with torch.no_grad():
    # Encode clean video (ground truth, for comparison)
    clean_latents = vae.encode(clean_pixels)[0].mode()   # (1, C_latent, T_latent, H_latent, W_latent)
    # Encode distorted video (this becomes y in the model)
    distorted_latents = vae.encode(distorted_pixels)[0].mode()

print(f"  Clean latent shape: {clean_latents.shape}")
print(f"  Distorted latent shape: {distorted_latents.shape}")

# ==================== ENCODE TEXT ====================
print("Encoding text prompt...")
with torch.no_grad():
    text_inputs = tokenizer(
        [prompt],
        padding="max_length",
        max_length=512,
        truncation=True,
        add_special_tokens=True,
        return_tensors="pt",
    )
    text_input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device)
    seq_lens = attention_mask.gt(0).sum(dim=1).long()
    
    prompt_embeds = text_encoder(text_input_ids, attention_mask=attention_mask)[0]
    prompt_embeds = prompt_embeds.to(dtype=weight_dtype, device=device)
    # Trim to actual length
    context = [prompt_embeds[0, :seq_lens[0]]]

# ==================== SETUP SCHEDULER ====================
scheduler = FlowUniPCMultistepScheduler(
    **{k: v for k, v in OmegaConf.to_container(config['scheduler_kwargs']).items() 
       if k in FlowUniPCMultistepScheduler.__init__.__code__.co_varnames}
)
scheduler.set_timesteps(num_inference_steps, device=device, shift=shift)
timesteps = scheduler.timesteps

# ==================== PREPARE NOISE ====================
generator = torch.Generator(device=device).manual_seed(seed)
latent_shape = clean_latents.shape
noisy_latents = torch.randn(latent_shape, generator=generator, device=device, dtype=weight_dtype)

print(f"\nStarting denoising ({num_inference_steps} steps)...")

# Compute seq_len for transformer
target_shape = (
    vae.config.latent_channels, 
    distorted_latents.size(2),
    distorted_latents.size(3), 
    distorted_latents.size(4)
)
patch_size = transformer.config.patch_size
seq_len = math.ceil(
    (target_shape[2] * target_shape[3]) / (patch_size[1] * patch_size[2]) * target_shape[1]
)

# ==================== DENOISING LOOP ====================
with torch.no_grad():
    latents = noisy_latents
    for i, t in enumerate(timesteps):
        timestep = t.expand(1)
        
        # The model forward: x = noisy_latents, y = distorted_latents
        noise_pred = transformer(
            x=latents,
            y=distorted_latents,
            context=context,
            t=timestep,
            seq_len=seq_len,
        )
        
        latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  Step {i+1}/{num_inference_steps}")

print("Denoising complete!")

# ==================== DECODE ====================
print("Decoding latents...")
with torch.no_grad():
    decoded_video = vae.decode(latents.to(vae.dtype)).sample
    decoded_video = (decoded_video / 2 + 0.5).clamp(0, 1)
    
    # Also decode the distorted input for comparison
    decoded_distorted = vae.decode(distorted_latents.to(vae.dtype)).sample
    decoded_distorted = (decoded_distorted / 2 + 0.5).clamp(0, 1)
    
    # And the clean original
    decoded_clean = vae.decode(clean_latents.to(vae.dtype)).sample
    decoded_clean = (decoded_clean / 2 + 0.5).clamp(0, 1)

# ==================== SAVE ====================
os.makedirs(save_path, exist_ok=True)

# Save as videos
save_videos_grid(decoded_clean.cpu().float(), os.path.join(save_path, "1_clean_original.mp4"), fps=8)
save_videos_grid(decoded_distorted.cpu().float(), os.path.join(save_path, "2_distorted_input.mp4"), fps=8)
save_videos_grid(decoded_video.cpu().float(), os.path.join(save_path, "3_restored_output.mp4"), fps=8)

print(f"\nResults saved to {save_path}/")
print("  1_clean_original.mp4  - Original clean video (VAE encode→decode)")
print("  2_distorted_input.mp4 - Distorted video (what the model sees as y)")
print("  3_restored_output.mp4 - Model output (should approach clean if trained)")
print("\nDone!")
