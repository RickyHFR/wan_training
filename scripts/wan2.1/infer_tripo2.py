import os
os.environ["CUDA_VISIBLE_DEVICES"]="6"
import sys

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image

current_file_path = os.path.abspath(__file__)
project_roots = [os.path.dirname(current_file_path), os.path.dirname(os.path.dirname(current_file_path)), os.path.dirname(os.path.dirname(os.path.dirname(current_file_path)))]
for project_root in project_roots:
    sys.path.insert(0, project_root) if project_root not in sys.path else None

from videox_fun.dist import set_multi_gpus_devices, shard_model
from videox_fun.models import (AutoencoderKLWan, WanT5EncoderModel, AutoTokenizer,
                              )
from videox_fun.models.wan_transformer3d_insertion_tripo import WanTransformer3DModel
from videox_fun.models.cache_utils import get_teacache_coefficients
from videox_fun.pipeline.pipeline_wan_insertion_tripo import WanPipeline_insertion
from videox_fun.utils.fp8_optimization import (convert_model_weight_to_float8, replace_parameters_by_name,
                                              convert_weight_dtype_wrapper)
from videox_fun.utils.lora_utils import merge_lora, unmerge_lora
from videox_fun.utils.utils import filter_kwargs, save_videos_grid
from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

# ==================== GPU Memory Mode ====================
# model_full_load: entire model on GPU
# model_full_load_and_qfloat8: entire model on GPU with float8 quantization
# model_cpu_offload: model moved to CPU after use
# model_cpu_offload_and_qfloat8: CPU offload with float8 quantization
# sequential_cpu_offload: each layer moved to CPU after use (slowest but saves most memory)

# GPU_memory_mode     = "bf16"
GPU_memory_mode     = "GPU_memory_mode"

# ==================== Multi GPUs Config ====================
ulysses_degree      = 1
ring_degree         = 1
fsdp_dit            = False
fsdp_text_encoder   = True
compile_dit         = False

# ==================== TeaCache Config ====================
enable_teacache     = True
teacache_threshold  = 0.10
num_skip_start_steps = 5
teacache_offload    = False

# ==================== Other Optimizations ====================
cfg_skip_ratio      = 0
enable_riflex       = False
riflex_k            = 6

# ==================== Model Paths ====================
config_path         = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/config/wan2.1/wan_civitai.yaml"
model_name          = "/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Wan2.1-T2V-1.3B"

# Choose sampler: "Flow", "Flow_Unipc", "Flow_DPM++"
sampler_name        = "Flow"
# Noise schedule shift: 3.0 for 480p, 5.0 for 720p
shift               = 3 

# Pretrained weights (optional)
transformer_path    = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/hard/checkpoint-1550/transformer"
vae_path            = None
lora_path           = None

# ==================== Video Insertion Inputs ====================
# Condition video path (the video to insert into)
condition_video_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/input_video/0.mp4"
# Reference image path (the image to insert)
reference_image_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/ref/0.png"
# Text prompt
prompt              = "insert bust into video on the right side, placed atop an ornate green and gold console table, facing left toward the center of the room"

# ==================== Generation Parameters ====================
sample_size         = [480, 832]  # [height, width]
video_length        = 81
fps                 = 16
# weight_dtype        = torch.bfloat16
weight_dtype        = torch.float32
negative_prompt     = ""
guidance_scale      = 1.0
seed                = 43
num_inference_steps = 50
lora_weight         = 0.55
save_path           = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/scripts/wan2.1/results/insertion/hard"

# ==================== Setup ====================
device = set_multi_gpus_devices(ulysses_degree, ring_degree)
config = OmegaConf.load(config_path)

# #region agent log
import json
log_path = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/scripts/wan2.1/debug.log"
def log_debug(location, message, data, hypothesis_id=None):
    entry = {"location": location, "message": message, "data": data, "timestamp": int(__import__("time").time() * 1000), "sessionId": "debug-session", "runId": "run1"}
    if hypothesis_id: entry["hypothesisId"] = hypothesis_id
    with open(log_path, "a") as f: f.write(json.dumps(entry) + "\n")
# #endregion

# #region agent log
log_debug("infer_tripo.py:93", "检查transformer_path", {"transformer_path": transformer_path, "is_dir": os.path.isdir(transformer_path), "exists": os.path.exists(transformer_path)}, "A")
if os.path.isdir(transformer_path):
    files = os.listdir(transformer_path)
    log_debug("infer_tripo.py:93", "检查点目录内容", {"files": files}, "A")
# #endregion

# Load Transformer
# #region agent log
log_debug("infer_tripo.py:94", "开始加载transformer", {"using_path": transformer_path, "pretrained_path": os.path.join(model_name, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer'))}, "A")
# #endregion
transformer = WanTransformer3DModel.from_pretrained(
    transformer_path,
    # os.path.join(model_name, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
    transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs']),
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
)

# #region agent log
sample_weight_key = list(transformer.state_dict().keys())[0] if len(transformer.state_dict()) > 0 else None
sample_weight = transformer.state_dict()[sample_weight_key] if sample_weight_key else None
log_debug("infer_tripo.py:100", "transformer加载后", {"num_params": len(transformer.state_dict()), "sample_key": sample_weight_key, "sample_weight_mean": float(sample_weight.mean().item()) if sample_weight is not None else None, "sample_weight_std": float(sample_weight.std().item()) if sample_weight is not None else None, "dtype": str(sample_weight.dtype) if sample_weight is not None else None}, "A")
# #endregion

# #region agent log
# 检查是否需要手动加载检查点权重
checkpoint_model_file = None
if os.path.isdir(transformer_path):
    possible_files = ["diffusion_pytorch_model.safetensors", "pytorch_model.bin", "model.safetensors"]
    for f in possible_files:
        full_path = os.path.join(transformer_path, f)
        if os.path.exists(full_path):
            checkpoint_model_file = full_path
            break
    log_debug("infer_tripo.py:102", "检查点文件查找", {"checkpoint_model_file": checkpoint_model_file, "transformer_path": transformer_path}, "B")
# #endregion

if transformer_path is not None:
    # #region agent log
    log_debug("infer_tripo.py:102", "开始手动加载检查点权重", {"transformer_path": transformer_path, "checkpoint_model_file": checkpoint_model_file}, "B")
    # #endregion
    print(f"Loading transformer from checkpoint: {transformer_path}")
    
    # 如果transformer_path是目录，尝试查找模型文件
    if os.path.isdir(transformer_path) and checkpoint_model_file:
        load_path = checkpoint_model_file
    elif transformer_path.endswith("safetensors") or transformer_path.endswith(".bin"):
        load_path = transformer_path
    else:
        # 尝试在目录中查找
        possible_files = [os.path.join(transformer_path, f) for f in ["diffusion_pytorch_model.safetensors", "pytorch_model.bin", "model.safetensors"]]
        load_path = None
        for f in possible_files:
            if os.path.exists(f):
                load_path = f
                break
    
    # #region agent log
    log_debug("infer_tripo.py:102", "确定加载路径", {"load_path": load_path, "exists": os.path.exists(load_path) if load_path else False}, "B")
    # #endregion
    
    if load_path and os.path.exists(load_path):
        if load_path.endswith("safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(load_path)
        else:
            state_dict = torch.load(load_path, map_location="cpu")
        
        # #region agent log
        log_debug("infer_tripo.py:102", "加载state_dict", {"state_dict_keys": len(state_dict.keys()), "has_state_dict_key": "state_dict" in state_dict if isinstance(state_dict, dict) else False}, "B")
        # #endregion
        
        state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
        
        # #region agent log
        sample_ckpt_key = list(state_dict.keys())[0] if len(state_dict) > 0 else None
        sample_ckpt_weight = state_dict[sample_ckpt_key] if sample_ckpt_key else None
        log_debug("infer_tripo.py:102", "检查点权重信息", {"num_keys": len(state_dict), "sample_key": sample_ckpt_key, "sample_weight_mean": float(sample_ckpt_weight.mean().item()) if sample_ckpt_weight is not None else None, "sample_weight_std": float(sample_ckpt_weight.std().item()) if sample_ckpt_weight is not None else None}, "B")
        # #endregion
        
        m, u = transformer.load_state_dict(state_dict, strict=False)
        print(f"Missing keys: {len(m)}, Unexpected keys: {len(u)}")
        
        # #region agent log
        log_debug("infer_tripo.py:102", "权重加载结果", {"missing_keys": len(m), "unexpected_keys": len(u)}, "B")
        # 验证权重是否真的被加载了
        sample_weight_after = transformer.state_dict()[sample_weight_key] if sample_weight_key else None
        if sample_weight is not None and sample_weight_after is not None:
            weights_changed = not torch.allclose(sample_weight, sample_weight_after, atol=1e-6)
            log_debug("infer_tripo.py:102", "权重是否改变", {"weights_changed": weights_changed, "before_mean": float(sample_weight.mean().item()), "after_mean": float(sample_weight_after.mean().item())}, "B")
        # #endregion
    else:
        # #region agent log
        log_debug("infer_tripo.py:102", "警告：未找到检查点文件", {"transformer_path": transformer_path, "load_path": load_path}, "B")
        # #endregion
        print(f"Warning: Checkpoint file not found at {transformer_path}")

# Load VAE
vae = AutoencoderKLWan.from_pretrained(
    os.path.join(model_name, config['vae_kwargs'].get('vae_subpath', 'vae')),
    additional_kwargs=OmegaConf.to_container(config['vae_kwargs']),
).to(weight_dtype)

if vae_path is not None:
    print(f"Loading VAE from checkpoint: {vae_path}")
    if vae_path.endswith("safetensors"):
        from safetensors.torch import load_file
        state_dict = load_file(vae_path)
    else:
        state_dict = torch.load(vae_path, map_location="cpu")
    state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
    m, u = vae.load_state_dict(state_dict, strict=False)
    print(f"Missing keys: {len(m)}, Unexpected keys: {len(u)}")

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    os.path.join(model_name, config['text_encoder_kwargs'].get('tokenizer_subpath', 'tokenizer')),
)

# Load Text Encoder
text_encoder = WanT5EncoderModel.from_pretrained(
    os.path.join(model_name, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
    additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
    low_cpu_mem_usage=True,
    torch_dtype=weight_dtype,
)

# Setup Scheduler
Chosen_Scheduler = {
    "Flow": FlowMatchEulerDiscreteScheduler,
    "Flow_Unipc": FlowUniPCMultistepScheduler,
    "Flow_DPM++": FlowDPMSolverMultistepScheduler,
}[sampler_name]
if sampler_name in ["Flow_Unipc", "Flow_DPM++"]:
    config['scheduler_kwargs']['shift'] = 1
scheduler = Chosen_Scheduler(
    **filter_kwargs(Chosen_Scheduler, OmegaConf.to_container(config['scheduler_kwargs']))
)

# #region agent log
transformer.eval()
log_debug("infer_tripo.py:156", "设置模型为eval模式", {"training": transformer.training}, "E")
# #endregion

# Create Pipeline for Video Insertion
pipeline = WanPipeline_insertion(
    transformer=transformer,
    vae=vae,
    tokenizer=tokenizer,
    text_encoder=text_encoder,
    scheduler=scheduler,
)

# Multi-GPU setup
if ulysses_degree > 1 or ring_degree > 1:
    from functools import partial
    transformer.enable_multi_gpus_inference()
    if fsdp_dit:
        shard_fn = partial(shard_model, device_id=device, param_dtype=weight_dtype)
        pipeline.transformer = shard_fn(pipeline.transformer)
        print("FSDP DIT enabled")
    if fsdp_text_encoder:
        shard_fn = partial(shard_model, device_id=device, param_dtype=weight_dtype)
        pipeline.text_encoder = shard_fn(pipeline.text_encoder)
        print("FSDP Text Encoder enabled")

if compile_dit:
    for i in range(len(pipeline.transformer.blocks)):
        pipeline.transformer.blocks[i] = torch.compile(pipeline.transformer.blocks[i])
    print("Compile enabled")

# GPU memory mode handling
if GPU_memory_mode == "sequential_cpu_offload":
    replace_parameters_by_name(transformer, ["modulation",], device=device)
    transformer.freqs = transformer.freqs.to(device=device)
    pipeline.enable_sequential_cpu_offload(device=device)
elif GPU_memory_mode == "model_cpu_offload_and_qfloat8":
    convert_model_weight_to_float8(transformer, exclude_module_name=["modulation",], device=device)
    convert_weight_dtype_wrapper(transformer, weight_dtype)
    pipeline.enable_model_cpu_offload(device=device)
elif GPU_memory_mode == "model_cpu_offload":
    pipeline.enable_model_cpu_offload(device=device)
elif GPU_memory_mode == "model_full_load_and_qfloat8":
    convert_model_weight_to_float8(transformer, exclude_module_name=["modulation",], device=device)
    convert_weight_dtype_wrapper(transformer, weight_dtype)
    pipeline.to(device=device)
else:
    pipeline.to(device=device)

# TeaCache setup
coefficients = get_teacache_coefficients(model_name) if enable_teacache else None
if coefficients is not None:
    print(f"TeaCache enabled: threshold={teacache_threshold}, skip_start_steps={num_skip_start_steps}")
    pipeline.transformer.enable_teacache(
        coefficients, num_inference_steps, teacache_threshold, 
        num_skip_start_steps=num_skip_start_steps, offload=teacache_offload
    )

if cfg_skip_ratio > 0:
    print(f"CFG skip ratio: {cfg_skip_ratio}")
    pipeline.transformer.enable_cfg_skip(cfg_skip_ratio, num_inference_steps)

generator = torch.Generator(device=device).manual_seed(seed)

if lora_path is not None:
    pipeline = merge_lora(pipeline, lora_path, lora_weight, device=device, dtype=weight_dtype)

# ==================== Inference ====================
with torch.no_grad():
    # Adjust video_length to be compatible with VAE temporal compression
    video_length = int((video_length - 1) // vae.config.temporal_compression_ratio * vae.config.temporal_compression_ratio) + 1 if video_length != 1 else 1
    latent_frames = (video_length - 1) // vae.config.temporal_compression_ratio + 1

    if enable_riflex:
        pipeline.transformer.enable_riflex(k=riflex_k, L_test=latent_frames)

    print(f"Running video insertion inference...")
    print(f"  Condition video: {condition_video_path}")
    print(f"  Reference image: {reference_image_path}")
    print(f"  Prompt: {prompt}")
    print(f"  Output size: {sample_size[0]}x{sample_size[1]}, {video_length} frames")

    # #region agent log
    log_debug("infer_tripo.py:233", "推理前检查", {"transformer_training": transformer.training, "transformer_device": str(next(transformer.parameters()).device) if len(list(transformer.parameters())) > 0 else None, "weight_dtype": str(weight_dtype)}, "C")
    # #endregion

    sample = pipeline(
        prompt=prompt,
        condition_video=condition_video_path,
        reference_image=reference_image_path,
        negative_prompt=negative_prompt,
        height=sample_size[0],
        width=sample_size[1],
        num_frames=video_length,
        generator=generator,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        shift=shift,
    ).videos

    # #region agent log
    log_debug("infer_tripo.py:245", "推理完成", {"sample_shape": list(sample.shape) if sample is not None else None, "sample_mean": float(sample.mean().item()) if sample is not None else None, "sample_std": float(sample.std().item()) if sample is not None else None, "sample_min": float(sample.min().item()) if sample is not None else None, "sample_max": float(sample.max().item()) if sample is not None else None}, "C")
    # #endregion

if lora_path is not None:
    pipeline = unmerge_lora(pipeline, lora_path, lora_weight, device=device, dtype=weight_dtype)

# ==================== Save Results ====================
def save_results():
    if not os.path.exists(save_path):
        os.makedirs(save_path, exist_ok=True)

    index = len([path for path in os.listdir(save_path)]) + 1
    prefix = str(index).zfill(8)
    
    if video_length == 1:
        video_path = os.path.join(save_path, prefix + ".png")
        image = sample[0, :, 0]
        image = image.transpose(0, 1).transpose(1, 2)
        image = (image * 255).numpy().astype(np.uint8)
        image = Image.fromarray(image)
        image.save(video_path)
        print(f"Saved image to: {video_path}")
    else:
        video_path = os.path.join(save_path, prefix + ".mp4")
        save_videos_grid(sample, video_path, fps=fps)
        print(f"Saved video to: {video_path}")

if ulysses_degree * ring_degree > 1:
    import torch.distributed as dist
    if dist.get_rank() == 0:
        save_results()
else:
    save_results()
