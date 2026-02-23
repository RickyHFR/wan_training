import os
os.environ["CUDA_VISIBLE_DEVICES"]="7"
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
# from videox_fun.models.wan_transformer3d_insertion_qwen import WanTransformer3DModel_insertion_qwen
from videox_fun.models.wan_transformer3d_qwen_proj import WanTransformer3DModel   
# from videox_fun.models.wan_transformer3d_insertion_fulldit import WanTransformer3DModel
from videox_fun.models.cache_utils import get_teacache_coefficients
# from videox_fun.pipeline.pipeline_wan_insertion_fulldit import WanPipeline_insertion
from videox_fun.pipeline.pipeline_wan_qwen_proj import WanPipeline_qwen_proj
from videox_fun.utils.fp8_optimization import (convert_model_weight_to_float8, replace_parameters_by_name,
                                              convert_weight_dtype_wrapper)
from videox_fun.utils.lora_utils import merge_lora, unmerge_lora
from videox_fun.utils.utils import filter_kwargs, save_videos_grid
from videox_fun.utils.fm_solvers import FlowDPMSolverMultistepScheduler
from videox_fun.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler
from qwen_encoder import MLLMInContext, MLLMInContextConfig

# ==================== GPU Memory Mode ====================
# model_full_load: entire model on GPU
# model_full_load_and_qfloat8: entire model on GPU with float8 quantization
# model_cpu_offload: model moved to CPU after use
# model_cpu_offload_and_qfloat8: CPU offload with float8 quantization
# sequential_cpu_offload: each layer moved to CPU after use (slowest but saves most memory)
GPU_memory_mode     = "bf16"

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
config_path         = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/config/wan2.1/wan_civitai.yaml"
model_name          = "/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Wan2.1-T2V-1.3B"
qwen_encoder_path   = "/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Qwen3-VL-8B-Thinking"

# Choose sampler: "Flow", "Flow_Unipc", "Flow_DPM++"
sampler_name        = "Flow"
# Noise schedule shift: 3.0 for 480p, 5.0 for 720p
shift               = 3 

# Pretrained weights (optional)
transformer_path    = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/qwen_proj_pretrain/merged-550"
vae_path            = None
lora_path           = None

# ==================== Video Insertion Inputs ====================
# Condition video path (the video to insert into)
# condition_video_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/input_video/0.mp4"
# condition_video_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/input_video/1.mp4"
# Reference image path (the image to insert)
# reference_image_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/ref/0.png"
# reference_image_path = "/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/ref/1.png"

# Text prompt
# prompt              = "insert bust into video on the right side, placed atop an ornate green and gold console table, facing left toward the center of the room"
# prompt = "insert hat into video on the person's head, centered and slightly tilted, with the brim extending outward and a blue trim along the edge"

gt="/gemini/platform/public/aigc/data_fromhangzhou/data/Text2Video/aigc_videodata/guangdian_20250304/disk07/未交付纪录片/v2.0/clip/Cooking.With.Paris.S01E02.Taco.Night.with.Saweetie.1080p.NF.WEB-DL.DDP5.1.x264-AGLET_no_head_tail.mp4/60.mp4"
prompt="The video features a woman with blonde hair adorned with colorful earrings, engaged in a conversation with another woman in a kitchen environment. The blonde woman appears animated, possibly explaining or discussing something with enthusiasm. The background includes typical kitchen elements like cabinets and appliances, suggesting a casual, domestic setting. The lighting is bright and even, enhancing the clarity and warmth of the scene. There are no subtitles present in the video."
# ==================== Generation Parameters ====================
sample_size         = [480, 832]  # [height, width]
video_length        = 49
fps                 = 16
weight_dtype        = torch.bfloat16
negative_prompt     = ""
guidance_scale      = 1.0
seed                = 43
num_inference_steps = 50
lora_weight         = 0.55
save_path           = "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/results/qwen_proj/550"

# ==================== Setup ====================
device = set_multi_gpus_devices(ulysses_degree, ring_degree)
config = OmegaConf.load(config_path)
qwen_config = MLLMInContextConfig(mllm_id=qwen_encoder_path,mode="t2v",crop_system_tokens=True,crop_vision_tokens=False)
qwen_encoder = MLLMInContext(qwen_config).eval()

transformer_kwargs = OmegaConf.to_container(config['transformer_additional_kwargs'])
transformer_kwargs['use_qwen_encoder'] = True
transformer_kwargs['qwen_hidden_size'] = qwen_encoder.mllm_hidden_size

# Load Transformer
transformer = WanTransformer3DModel.from_pretrained(
    transformer_path,
    # os.path.join(model_name, config['transformer_additional_kwargs'].get('transformer_subpath', 'transformer')),
    transformer_additional_kwargs=transformer_kwargs,
    low_cpu_mem_usage=False,
    torch_dtype=weight_dtype,
    Debug=True,
)

# if transformer_path is not None:
#     print(f"Loading transformer from checkpoint: {transformer_path}")
#     if transformer_path.endswith("safetensors"):
#         from safetensors.torch import load_file
#         state_dict = load_file(transformer_path)
#     else:
#         state_dict = torch.load(transformer_path, map_location="cpu")
#     state_dict = state_dict["state_dict"] if "state_dict" in state_dict else state_dict
#     m, u = transformer.load_state_dict(state_dict, strict=False)
#     print(f"Missing keys: {len(m)}, Unexpected keys: {len(u)}")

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
# text_encoder = WanT5EncoderModel.from_pretrained(
#     os.path.join(model_name, config['text_encoder_kwargs'].get('text_encoder_subpath', 'text_encoder')),
#     additional_kwargs=OmegaConf.to_container(config['text_encoder_kwargs']),
#     low_cpu_mem_usage=True,
#     torch_dtype=weight_dtype,
# )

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

# Create Pipeline for Video Insertion
pipeline = WanPipeline_qwen_proj(
    transformer=transformer,
    vae=vae,
    tokenizer=tokenizer,
    text_encoder=None,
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
    qwen_encoder.to(torch.device(device))

    if enable_riflex:
        pipeline.transformer.enable_riflex(k=riflex_k, L_test=latent_frames)

    # print(f"Running video insertion inference...")
    # print(f"  Condition video: {condition_video_path}")
    # print(f"  Reference image: {reference_image_path}")
    print(f"  Prompt: {prompt}")
    print(f"  Output size: {sample_size[0]}x{sample_size[1]}, {video_length} frames")

    prompt_embeds, prompt_embeds_mask = qwen_encoder.get_prompt_embeddings(
    prompts=[prompt],
    # prompts=[''],# To get the system token index and drop them
    images= None,
    videos= None,
    device=device,
    dtype=weight_dtype,
    mode="t2v" # "t2v" or "edit"
    )

    sample = pipeline(
        # prompt=prompt,
        prompt_embeds=prompt_embeds,
        condition_video=None,
        reference_image=None,
        negative_prompt=None,
        height=sample_size[0],
        width=sample_size[1],
        num_frames=video_length,
        generator=generator,
        guidance_scale=guidance_scale,
        num_inference_steps=num_inference_steps,
        shift=shift,
    ).videos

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
