#!/usr/bin/env python
"""
Merge sharded FSDP optimizer checkpoints (.distcp files) into a single optimizer_full_state.pt

Usage:
    python merge_fsdp_optimizer.py /path/to/checkpoint-XXX

This script will:
1. Load the model and optimizer architecture
2. Load the sharded optimizer state from the distributed checkpoint files
3. Save the merged optimizer state as optimizer_full_state.pt
"""

import os
import sys
import argparse
import torch
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


def merge_optimizer_simple(checkpoint_dir):
    """
    Merge sharded optimizer files using PyTorch's distributed checkpoint utilities.
    This method converts the distributed checkpoint format to a standard torch.save format.
    """
    optimizer_dir = os.path.join(checkpoint_dir, "optimizer_0")
    
    if not os.path.exists(optimizer_dir):
        print(f"Error: optimizer_0 directory not found in {checkpoint_dir}")
        return False
    
    output_path = os.path.join(checkpoint_dir, "optimizer_full_state.pt")
    
    print(f"[MERGE] Found optimizer directory: {optimizer_dir}")
    print(f"[MERGE] Output path: {output_path}")
    
    # 列出分片文件
    distcp_files = [f for f in os.listdir(optimizer_dir) if f.endswith('.distcp')]
    print(f"[MERGE] Found {len(distcp_files)} .distcp files")
    
    try:
        # 使用 PyTorch 的 dcp_to_torch_save 工具直接转换
        print(f"[MERGE] Converting distributed checkpoint to torch format...")
        dcp_to_torch_save(optimizer_dir, output_path)
        print(f"[MERGE] Successfully saved merged optimizer to: {output_path}")
        
        # 验证保存的文件
        state_dict = torch.load(output_path, map_location="cpu", weights_only=False)
        if 'state' in state_dict:
            print(f"[MERGE] Optimizer state has {len(state_dict['state'])} parameter entries")
        else:
            print(f"[MERGE] Loaded state dict keys: {list(state_dict.keys())}")
        
        return True
        
    except Exception as e:
        print(f"[MERGE] dcp_to_torch_save failed: {e}")
        print(f"[MERGE] Trying alternative method...")
        return merge_optimizer_manual(checkpoint_dir)


def merge_optimizer_manual(checkpoint_dir):
    """
    Manual method to merge optimizer shards by loading each shard and combining.
    """
    optimizer_dir = os.path.join(checkpoint_dir, "optimizer_0")
    output_path = os.path.join(checkpoint_dir, "optimizer_full_state.pt")
    
    try:
        # 读取 metadata
        metadata_path = os.path.join(optimizer_dir, ".metadata")
        if os.path.exists(metadata_path):
            metadata = torch.load(metadata_path, weights_only=False)
            print(f"[MERGE] Loaded metadata: {type(metadata)}")
        
        # 使用 FileSystemReader 加载分布式 checkpoint
        reader = FileSystemReader(optimizer_dir)
        
        # 创建空的 state dict 来接收数据
        state_dict = {}
        
        # 使用 dcp_load 加载
        dcp_load(state_dict, reader)
        
        print(f"[MERGE] Loaded state dict with keys: {list(state_dict.keys())[:10]}...")
        
        # 保存合并后的 optimizer state
        torch.save(state_dict, output_path)
        print(f"[MERGE] Saved merged optimizer to: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"[MERGE] Manual merge failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Merge FSDP sharded optimizer checkpoints")
    parser.add_argument("--checkpoint_dir",default="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/qwen_proj_pretrain/checkpoint-550",
     type=str, help="Path to checkpoint directory containing optimizer_0/")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint_dir):
        print(f"Error: Checkpoint directory not found: {args.checkpoint_dir}")
        sys.exit(1)
    
    success = merge_optimizer_simple(args.checkpoint_dir)
    
    if success:
        print("\n[SUCCESS] Optimizer merge completed!")
        print(f"You can now resume training with --resume_from_checkpoint {args.checkpoint_dir}")
    else:
        print("\n[FAILED] Could not merge optimizer files.")
        print("You may need to run this script in a distributed environment matching the original training setup.")
        sys.exit(1)


if __name__ == "__main__":
    main()
