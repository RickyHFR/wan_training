#!/bin/bash

# Usage: ./infer_vace_base.sh
# Runs inference with the ORIGINAL (untrained) Wan2.1 VACE model — no checkpoint.

VIDEO_PATH="out.mp4"
CONFIG_PATH="config/wan2.1/wan_civitai.yaml"
MODEL_PATH="models/Diffusion_Transformer/Wan2.1-VACE-1.3B"

# Check if video exists
if [ ! -f "$VIDEO_PATH" ]; then
    echo "Error: $VIDEO_PATH not found in current directory."
    exit 1
fi

echo "Running inference with BASE (untrained) model"
echo "Input video: $VIDEO_PATH"

python scripts/wan2.1_vace/infer_vace.py \
    --mode v2v \
    --video "$VIDEO_PATH" \
    --config "$CONFIG_PATH" \
    --model_path "$MODEL_PATH" \
    --prompt "raw footage, ultra-photorealistic street view, New York style brick buildings, highly detailed textures, realistic asphalt road, natural daylight, cinematic lighting, 8k resolution, masterpiece, sharp focus, static camera" \
    --save_path "inference_results_vace_base" \
    --negative_prompt "motion blur, ghosting, streak, speedy, blurred motion, messy, shaky camera, out of focus, 3d render, cartoon, illustration, smooth, plastic, anime, vector art, painting, low res, unrealistic" \
    --num_frames 129

echo "Inference finished. Results saved to inference_results_vace_base"
