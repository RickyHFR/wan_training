export CUDA_VISIBLE_DEVICES=7
export MODEL_NAME="/gemini/platform/public/aigc/jialun/VideoX-Fun/Wan2.1-T2V-1.3B"
export DATASET_NAME=None
export DATASET_META_NAME="/gemini/platform/public/aigc/jialun/caoxiao/dataset/info"  # JSON 元信息目录

# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
NCCL_DEBUG=INFO

# ====== 使用 RefConditionVideoDataset 训练（推荐：支持 reference image 和 condition video）======
python train.py \
  --config_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/config/wan2.1/wan_civitai.yaml" \
  --mixed_precision="bf16" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --use_ref_condition_dataset \
  --ref_condition_json_dir=$DATASET_META_NAME \
  --image_sample_size=640 \
  --video_sample_size=640 \
  --token_sample_size=640 \
  --video_sample_stride=2 \
  --video_sample_n_frames=81 \
  --train_batch_size=2 \
  --gradient_accumulation_steps=1 \
  --dataloader_num_workers=8 \
  --num_train_epochs=100 \
  --checkpointing_steps=50 \
  --learning_rate=2e-05 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun/output_dir" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=3e-2 \
  --adam_epsilon=1e-10 \
  --vae_mini_batch=1 \
  --max_grad_norm=0.05 \
  --enable_bucket \
  --uniform_sampling \
  --low_vram \
  --train_mode="normal" \
  --trainable_modules "."

# --train_data_dir=$DATASET_NAME \
