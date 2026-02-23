# export CUDA_VISIBLE_DEVICES=7
export MODEL_NAME="/gemini/platform/public/aigc/jialun/VideoX-Fun/Wan2.1-T2V-1.3B"
export DATASET_NAME=None
export DATASET_META_NAME="/gemini/platform/public/aigc/jialun/caoxiao/dataset/info_all_score_6"  # JSON 元信息目录
export PYTHONWARNINGS="ignore"
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/gemini/platform/public/aigc/jialun/caoxiao/tmp
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
export MALLOC_ARENA_MAX=2
ulimit -n 65535
NCCL_DEBUG=INFO

# ====== 使用 RefConditionVideoDataset 训练（推荐：支持 reference image 和 condition video）======
# --mixed_precision="bf16"
accelerate launch  --config_file /gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/scripts/wan2.1/8gpu_config.yaml train_fulldit_v2.py \
  --config_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --use_ref_condition_dataset \
  --ref_condition_json_dir=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size_h=480 \
  --video_sample_size_w=832 \
  --token_sample_size=640 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=12 \
  --dataloader_num_workers=0 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=2e-05 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/fulldit_v2" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --uniform_sampling \
  --low_vram \
  --train_mode="normal" \
  --trainable_modules "." \
  # --adafactor \
  # --resume_from_checkpoint "/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/hard/checkpoint-350"
  

# --train_data_dir=$DATASET_NAME \
