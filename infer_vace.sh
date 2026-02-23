#!/bin/bash

# Usage: ./infer_vace.sh <path_to_checkpoint>

if [ -z "$1" ]; then
    echo "Error: No checkpoint provided."
    echo "Usage: $0 <path_to_checkpoint>"
    exit 1
fi

CHECKPOINT_PATH="$1"
VIDEO_PATH="out.mp4" # Hardcoded as requested
CONFIG_PATH="config/wan2.1/wan_civitai.yaml" # Assuming default config
MODEL_PATH="models/Diffusion_Transformer/Wan2.1-VACE-1.3B" # Assuming default model path

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "Warning: $VIDEO_PATH not found in current directory."
    # Attempt to find it? No, user said hardcode it.
fi

echo "Running inference with checkpoint: $CHECKPOINT_PATH"
echo "Input video: $VIDEO_PATH"

python scripts/wan2.1_vace/infer_vace.py \
    --mode v2v \
    --checkpoint "$CHECKPOINT_PATH" \
    --video "$VIDEO_PATH" \
    --config "$CONFIG_PATH" \
    --model_path "$MODEL_PATH" \
    --prompt "raw footage, ultra-photorealistic street view, New York style brick buildings, highly detailed textures, realistic asphalt road, natural daylight, cinematic lighting, 8k resolution, masterpiece, sharp focus, static camera" \
    --save_path "inference_results_vace" \
    --negative_prompt "motion blur, ghosting, streak, speedy, blurred motion, messy, shaky camera, out of focus, 3d render, cartoon, illustration, smooth, plastic, anime, vector art, painting, low res, unrealistic" \
    --num_frames 129 \
    --num_inference_steps 50

echo "Inference finished. Results saved to inference_results_vace"
