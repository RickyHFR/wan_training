export PATH=/gemini/platform/public/aigc/jialun/caoxiao/conda/qwen_xiao/bin:$PATH
export MODEL_NAME="/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Wan2.2-T2V-A14B"
export QWEN_MODEL_NAME="/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Qwen3-VL-8B-Instruct"
export PRETRAIN_DATASET_JSON_FOLDER="/gemini/platform/public/aigc/jialun/caoxiao/dataset/jsons"
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

export ACCELERATE_CONFIG="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/scripts/wan2.1/8gpu_config.yaml"
export PYTHONWARNINGS="ignore"
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/gemini/platform/public/aigc/jialun/caoxiao/tmp
export MALLOC_ARENA_MAX=2
ulimit -n 65535
export NCCL_DEBUG=INFO
export video_w=832
export video_h=480


accelerate launch --mixed_precision="bf16" \
  --use_fsdp \
  --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
  --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock \
  --fsdp_sharding_strategy "FULL_SHARD" \
  --fsdp_state_dict_type=SHARDED_STATE_DICT \
  --fsdp_backward_prefetch "BACKWARD_PRE" \
  --fsdp_cpu_ram_efficient_loading False \
  train.py \
  --config_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/config/wan2.2/wan_civitai_t2v.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --qwen_encoder_path=$QWEN_MODEL_NAME \
  --qwen_encoder_mode="t2v" \
  --pretrain_dataset=$PRETRAIN_DATASET_JSON_FOLDER \
  --video_sample_size_h=$video_h \
  --video_sample_size_w=$video_w \
  --token_sample_size=640 \
  --video_sample_stride=2 \
  --video_sample_n_frames=49 \
  --train_batch_size=1 \
  --video_repeat=1 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=0 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=2e-05 \
  --high_lr=2e-05 \
  --low_lr=1e-05 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/wan2_2_qwen" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --uniform_sampling \
  --low_vram \
  --boundary_type="high" \
  --train_mode="normal" \
  --trainable_modules "project_in"  \
  --trainable_modules_low_learning_rate "cross_attn" "norm3"

# The Training Shell Code for Image to Video
# You need to use "config/wan2.2/wan_civitai_i2v.yaml"
# 
# export MODEL_NAME="models/Diffusion_Transformer/Wan2.2-I2V-A14B"
# export DATASET_NAME="datasets/internal_datasets/"
# export DATASET_META_NAME="datasets/internal_datasets/metadata.json"
# # NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# # export NCCL_IB_DISABLE=1
# # export NCCL_P2P_DISABLE=1
# NCCL_DEBUG=INFO

# accelerate launch --mixed_precision="bf16" scripts/wan2.2/train.py \
#   --config_path="config/wan2.2/wan_civitai_i2v.yaml" \
#   --pretrained_model_name_or_path=$MODEL_NAME \
#   --train_data_dir=$DATASET_NAME \
#   --train_data_meta=$DATASET_META_NAME \
#   --image_sample_size=640 \
#   --video_sample_size=640 \
#   --token_sample_size=640 \
#   --video_sample_stride=2 \
#   --video_sample_n_frames=81 \
#   --train_batch_size=1 \
#   --video_repeat=1 \
#   --gradient_accumulation_steps=1 \
#   --dataloader_num_workers=8 \
#   --num_train_epochs=100 \
#   --checkpointing_steps=50 \
#   --learning_rate=2e-05 \
#   --lr_scheduler="constant_with_warmup" \
#   --lr_warmup_steps=100 \
#   --seed=42 \
#   --output_dir="output_dir" \
#   --gradient_checkpointing \
#   --mixed_precision="bf16" \
#   --adam_weight_decay=3e-2 \
#   --adam_epsilon=1e-10 \
#   --vae_mini_batch=1 \
#   --max_grad_norm=0.05 \
#   --random_hw_adapt \
#   --training_with_video_token_length \
#   --enable_bucket \
#   --uniform_sampling \
#   --low_vram \
#   --boundary_type="low" \
#   --train_mode="i2v" \
#   --trainable_modules "."