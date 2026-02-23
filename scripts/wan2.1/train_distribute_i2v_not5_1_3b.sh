#!/bin/bash

# 激活环境
# export PYTHONPATH=$(pwd)

# 设置错误处理
set -e
trap 'echo "脚本执行失败，正在清理..."; cleanup; exit 1' ERR

cleanup() {
    if [ -n "$TEMP_CONFIG" ] && [ -f "$TEMP_CONFIG" ]; then
        rm -f "$TEMP_CONFIG"
        echo "临时配置文件已清理"
    fi
}

# NCCL 配置（分布式通信优化）
export NCCL_IB_TIMEOUT=${NCCL_IB_TIMEOUT:-20}
export NCCL_IB_RETRY_CNT=${NCCL_IB_RETRY_CNT:-7}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
export NCCL_NVLS_ENABLE=0
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}
export NCCL_SOCKET_IFNAME=eth0
export NCCL_ALGO=RING
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
export PYTHONPATH=$(pwd)

# GPU 内存管理
# export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# 分布式训练参数 - 动态IP处理
export WORLD_SIZE=4  # 5机器 × 8GPU = 40

# 动态获取主机IP
if [ -n "$GEMINI_HOST_IP_taskrole1_0" ]; then
    export MASTER_ADDR=$GEMINI_HOST_IP_taskrole1_0
    echo "使用平台提供的主机IP: $MASTER_ADDR"
else
    echo "未找到主机IP环境变量，请设置 GEMINI_HOST_IP_taskrole1_0"
    exit 1
fi

export MASTER_PORT=21569

echo "布式配置信息："
echo "主机IP (MASTER_ADDR): $MASTER_ADDR"
echo "本机IP: $(hostname -I | awk '{print $1}')"
echo "任务角色索引: ${GEMINI_CURRENT_TASK_ROLE_CURRENT_TASK_INDEX}"

# 智能检测当前角色
TASK_INDEX=${GEMINI_CURRENT_TASK_ROLE_CURRENT_TASK_INDEX:-0}
LOCAL_IP=$(hostname -I | awk '{print $1}')

# 强制使用手动RANK设置（如果提供了FORCE_RANK环境变量）
if [ -n "$FORCE_RANK" ]; then
    export RANK=$FORCE_RANK
    echo "使用手动指定的 RANK=$RANK"
elif [ "$LOCAL_IP" = "$MASTER_ADDR" ]; then
    export RANK=0
    echo "检测到本机是主节点 (RANK=0)"
else
    # 平台任务索引从0开始，主节点是0，从节点是1,2,3...
    # 这里直接使用平台提供的索引作为RANK
    export RANK=$TASK_INDEX
    echo "检测到本机是从节点 (RANK=$RANK)"
fi

# 验证RANK值
if [ "$RANK" -lt 0 ] || [ "$RANK" -ge 5 ]; then
    echo "RANK值错误: $RANK (有效范围是 0-4)"
    exit 1
fi

# 显示最终配置
echo "   最终分布式配置："
echo "   WORLD_SIZE: $WORLD_SIZE"
echo "   RANK: $RANK"
echo "   MASTER_ADDR: $MASTER_ADDR"
echo "   MASTER_PORT: $MASTER_PORT"

# # 动态创建临时的 accelerate config 文件
# TEMP_CONFIG="/tmp/accelerate_config_${RANK}_$$.yaml"

# cat > ${TEMP_CONFIG} << EOF
# compute_environment: LOCAL_MACHINE
# debug: false
# deepspeed_config:
#   deepspeed_multinode_launcher: standard
#   gradient_accumulation_steps: 8
#   gradient_clipping: 1.0
#   offload_optimizer_device: cpu
#   offload_param_device: cpu
#   zero3_init_flag: false
#   zero_stage: 2
#   zero3_save_16bit_model: true
# distributed_type: DEEPSPEED
# downcast_bf16: 'no'
# enable_cpu_affinity: false
# machine_rank: ${RANK}
# main_process_ip: ${MASTER_ADDR}
# main_process_port: ${MASTER_PORT}
# main_training_function: main
# mixed_precision: bf16
# num_machines: 3
# num_processes: 24
# rdzv_backend: static
# same_network: true
# tpu_env: []
# tpu_use_cluster: false
# tpu_use_sudo: false
# use_cpu: false
# EOF

# echo "临时配置文件已创建: ${TEMP_CONFIG}"



# 分角色等待策略
if [ "$RANK" = "0" ]; then
    echo "主节点等待2秒，让其他节点准备..."
    sleep 2
else
    echo "从节点等待4秒，让主节点先启动..."
    sleep 4
fi

echo "开始启动分布式训练..."
# echo 'export PATH=/gemini/platform/public/aigc/jialun/yangliying/tools/pdsh-install/bin:$PATH' >> ~/.bashrc
# echo 'export LD_LIBRARY_PATH=/gemini/platform/public/aigc/jialun/yangliying/tools/pdsh-install/lib/pdsh:$LD_LIBRARY_PATH' >> ~/.bashrc
# source ~/.bashrc
# export https_proxy=http://10.99.134.16:3128
# export http_proxy=http://10.99.134.16:3128
# export HF_ENDPOINT=https://hf-mirror.com
# source /root/miniconda3/etc/profile.d/conda.sh
# conda create -n videoxfun python=3.12
# conda activate videoxfun
# cd /gemini/platform/public/aigc/jialun/VideoX-Fun
# pip install -r requirements.txt
# pip install modelscope
# pip install qwen-vl-utils[decord]==0.0.8
# sleep infinity
# 关键：使用 standard launcher 进行分布式训练
export video_w=832
export video_h=480

# export MODEL_NAME="/gemini/platform/public/aigc/jialun/VideoX-Fun/Wan2.1-T2V-1.3B"
export MODEL_NAME="/nvfile-heatstorage/nvfile-coldstorage/AIGC_H100/models/Wan2.1-T2V-1.3B"
export DATASET_NAME=""
# export DATASET_META_NAME="/gemini/platform/public/aigc/jialun/VideoX-Fun/datasets/new_val.json"
export PRETRAIN_DATASET_JSON_FOLDER="/nvfile-heatstorage/AIGC_H100/jialun/caoxiao/data1113/converted_jsons"
export QWEN_MODEL_NAME="/nvfile-heatstorage/model_zoo/Qwen3-VL-8B-Instruct"
# export MODEL_NAME="/nvfile-heatstorage/model_zoo/huggingface/Wan2.1-T2V-1.3B-Diffusers"
export OUTPUT="/nvfile-heatstorage/AIGC_H100/jialun/caoxiao/results/ckpt/wan1_3b_real"
NCCL_DEBUG=INFO
export PYTHONUNBUFFERED=1
LOG_FILE="${OUTPUT}/train_rank${RANK}_$(date +%F_%H-%M-%S).log"
# if command -v stdbuf >/dev/null 2>&1; then
#   exec > >(stdbuf -oL -eL tee -a "$LOG_FILE") 2>&1
# else
#   exec > >(tee -a "$LOG_FILE") 2>&1
# fi
# exec > >(stdbuf -oL -eL tee -a "$LOG_FILE") 2>&1
accelerate launch \
  --main_process_ip ${MASTER_ADDR} \
  --main_process_port ${MASTER_PORT} \
  --machine_rank ${RANK} \
  --num_machines 5 \
  --num_processes 40 \
  --use_fsdp \
  --fsdp_auto_wrap_policy TRANSFORMER_BASED_WRAP \
  --fsdp_transformer_layer_cls_to_wrap=WanAttentionBlock \
  --fsdp_sharding_strategy "FULL_SHARD" \
  --fsdp_state_dict_type=SHARDED_STATE_DICT \
  --fsdp_backward_prefetch "BACKWARD_PRE" \
  --fsdp_cpu_ram_efficient_loading False \
  --mixed_precision="bf16" \
   train_shit.py \
  --config_path="/nvfile-heatstorage/AIGC_H100/jialun/caoxiao/VideoX-Fun2/config/wan2.1/wan_civitai.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --qwen_encoder_path=$QWEN_MODEL_NAME \
  --qwen_encoder_mode="i2v" \
  --pretrain_dataset=$PRETRAIN_DATASET_JSON_FOLDER \
  --video_sample_size_h=$video_h \
  --video_sample_size_w=$video_w \
  --token_sample_size=640 \
  --video_sample_stride=2 \
  --video_sample_n_frames=49 \
  --train_batch_size=8 \
  --gradient_accumulation_steps=2 \
  --dataloader_num_workers=0 \
  --num_train_epochs=4 \
  --checkpointing_steps=25 \
  --checkpoints_total_limit=100 \
  --learning_rate=1e-04 \
  --lr_scheduler="constant_with_warmup" \
  --lr_warmup_steps=100 \
  --seed=42 \
  --output_dir=$OUTPUT \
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
  --trainable_modules_low_learning_rate "cross_attn" "norm3" \
  --resume_from_checkpoint "latest" \
   2>&1 | tee "$LOG_FILE"
# --resume_from_checkpoint "latest" \
#   --trainable_modules "text_embedding_vlm.0.weight" "text_embedding_vlm.0.bias" "text_embedding_vlm.2.weight" "text_embedding_vlm.2.bias"
echo "训练脚本执行完成"
cleanup\