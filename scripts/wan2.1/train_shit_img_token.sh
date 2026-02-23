#!/bin/bash
# Train qwen_project_in layer with FSDP
export PATH=/gemini/platform/public/aigc/jialun/caoxiao/conda/qwen_xiao/bin:$PATH
export MODEL_NAME="/gemini/platform/public/aigc/jialun/VideoX-Fun/Wan2.1-T2V-1.3B"
export QWEN_MODEL_NAME="/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Qwen3-VL-8B-Instruct"
# export QWEN_MODEL_NAME="/gemini/platform/public/aigc/jialun/caoxiao/ckpt/Qwen3-VL-32B-Instruct"
export DATASET_NAME=None
export EDIT_DATASET_JSON_FOLDER="/gemini/platform/public/aigc/jialun/caoxiao/dataset/score_6/info"  # JSON 元信息目录

export PRETRAIN_DATASET_JSON_FOLDER="/gemini/platform/public/aigc/jialun/caoxiao/dataset/jsons"


export ACCELERATE_CONFIG="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/scripts/wan2.1/8gpu_config.yaml"
export PYTHONWARNINGS="ignore"
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TMPDIR=/gemini/platform/public/aigc/jialun/caoxiao/tmp
# NCCL_IB_DISABLE=1 and NCCL_P2P_DISABLE=1 are used in multi nodes without RDMA. 
# export NCCL_IB_DISABLE=1
# export NCCL_P2P_DISABLE=1
export MALLOC_ARENA_MAX=2
ulimit -n 65535
export NCCL_DEBUG=INFO
export video_w=832
export video_h=480
# export video_w=640
# export video_h=352
# ====== 使用 PretrainVideoDataset + FSDP 训练 qwen_project_in ======
# 官方推荐的 FSDP 启动方式
accelerate launch --mixed_precision="bf16" \
  --use_fsdp \
  --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
  --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock \
  --fsdp_sharding_strategy "FULL_SHARD" \
  --fsdp_state_dict_type=SHARDED_STATE_DICT \
  --fsdp_backward_prefetch "BACKWARD_PRE" \
  --fsdp_cpu_ram_efficient_loading False \
  train_shit_img_token.py \
  --config_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --qwen_encoder_path=$QWEN_MODEL_NAME \
  --qwen_encoder_mode="i2v" \
  --pretrain_dataset=$PRETRAIN_DATASET_JSON_FOLDER \
  --video_sample_size_h=$video_h \
  --video_sample_size_w=$video_w \
  --token_sample_size=640 \
  --video_sample_stride=2 \
  --video_sample_n_frames=49 \
  --train_batch_size=10 \
  --gradient_accumulation_steps=4 \
  --dataloader_num_workers=0 \
  --num_train_epochs=4 \
  --checkpointing_steps=25 \
  --checkpoints_total_limit=100 \
  --learning_rate=1e-04 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/qwen_fuck_instruct" \
  --gradient_checkpointing \
  --mixed_precision="bf16" \
  --adam_weight_decay=1e-2 \
  --adam_epsilon=1e-8 \
  --vae_mini_batch=1 \
  --max_grad_norm=1.0 \
  --uniform_sampling \
  --low_vram \
  --train_mode="normal" \
  --trainable_modules "project_in"  \
  --trainable_modules_low_learning_rate "cross_attn" "norm3"
  # --resume_from_checkpoint "latest"


# ====== 示例 2: 训练 transformer (使用 RefConditionVideoDataset) ======
# accelerate launch --mixed_precision="bf16" \
#   --use_fsdp \
#   --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
#   --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock \
#   --fsdp_sharding_strategy "FULL_SHARD" \
#   --fsdp_state_dict_type=SHARDED_STATE_DICT \
#   --fsdp_backward_prefetch "BACKWARD_PRE" \
#   --fsdp_cpu_ram_efficient_loading False \
#   train_qwen_proj.py \
#   --config_path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/config/wan2.1/wan_civitai.yaml" \
#   --pretrained_model_name_or_path=$MODEL_NAME \
#   --qwen_encoder_path=$QWEN_MODEL_NAME \
#   --qwen_encoder_mode="edit" \
#   --use_ref_condition_dataset \
#   --ref_condition_json_dir $REF_CONDITION_JSON_DIR \
#   --image_sample_size=640 \
#   --video_sample_size_h=480 \
#   --video_sample_size_w=832 \
#   --token_sample_size=640 \
#   --video_sample_stride=2 \
#   --video_sample_n_frames=81 \
#   --train_batch_size=1 \
#   --gradient_accumulation_steps=8 \
#   --dataloader_num_workers=4 \
#   --num_train_epochs=100 \
#   --checkpointing_steps=100 \
#   --learning_rate=1e-04 \
#   --lr_scheduler="constant_with_warmup" \
#   --lr_warmup_steps=100 \
#   --seed=42 \
#   --output_dir="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/transformer_train" \
#   --gradient_checkpointing \
#   --mixed_precision="bf16" \
#   --adam_weight_decay=1e-2 \
#   --adam_epsilon=1e-8 \
#   --vae_mini_batch=1 \
#   --max_grad_norm=1.0 \
#   --uniform_sampling \
#   --low_vram \
#   --train_mode="normal" \
#   --trainable_modules "transformer"

# ====== 统一的 JSON 格式说明 ======
#
# 现在两个数据集都使用统一的 JSON 加载方式：
#
# 1. JSON 文件格式（两种都支持）:
#    a) 单个样本: {}
#    b) 多个样本: [{}, {}, ...]
#
# 2. 输入方式:
#    a) 单个 JSON 文件: --pretrain_dataset /path/to/data.json
#    b) JSON 目录: --pretrain_dataset /path/to/json_dir/
#    c) 多个输入: --pretrain_dataset /path/to/dir1/ /path/to/file.json /path/to/dir2/
#
# 3. 目录结构示例:
#    /data/pretrain_json/
#    ├── batch1.json    # 可以是 {} 或 [{}, {}]
#    ├── batch2.json    # 可以是 {} 或 [{}, {}]
#    └── batch3.json    # 可以是 {} 或 [{}, {}]
#
# 4. PretrainVideoDataset JSON 格式:
#    单个样本:
#    {
#        "file_path": "/path/to/video.mp4",
#        "text": "A beautiful sunset"
#    }
#    
#    多个样本:
#    [
#        {"file_path": "/path/to/video1.mp4", "text": "A sunset"},
#        {"file_path": "/path/to/video2.mp4", "text": "A cat"}
#    ]
#
# 5. RefConditionVideoDataset JSON 格式:
#    单个样本:
#    {
#        "gt_video": "/path/to/target.mp4",
#        "input_video": "/path/to/condition.mp4",
#        "ref_img": "/path/to/reference.png",
#        "prompt": "text prompt"
#    }
#    
#    多个样本:
#    [
#        {
#            "gt_video": "/path/to/target1.mp4",
#            "input_video": "/path/to/condition1.mp4",
#            "ref_img": "/path/to/ref1.png",
#            "prompt": "prompt 1"
#        },
#        {
#            "gt_video": "/path/to/target2.mp4",
#            "input_video": "/path/to/condition2.mp4",
#            "ref_img": "/path/to/ref2.png",
#            "prompt": "prompt 2"
#        }
#    ]

# ====== 训练模块说明 ======
# --trainable_modules 参数:
#   "project_in"   : 只训练 qwen_project_in 层
#                    → 使用 PretrainVideoDataset + qwen_encoder_mode="t2v"
#   "transformer"  : 训练 transformer，不训练 qwen_project_in
#                    → 使用 RefConditionVideoDataset + qwen_encoder_mode="edit"
#   "all"          : 训练全部模块
#                    → 使用 RefConditionVideoDataset + qwen_encoder_mode="edit"
#
# --qwen_encoder_mode 参数:
#   "t2v"  : 只使用文本 (用于 PretrainVideoDataset)
#   "edit" : 使用文本 + 参考图 + 条件视频 (用于 RefConditionVideoDataset)
