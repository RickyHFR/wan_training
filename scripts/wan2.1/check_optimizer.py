#!/usr/bin/env python
"""
检查 optimizer checkpoint 文件的内容和格式
Usage: python check_optimizer.py /path/to/checkpoint-XXX/optimizer_full_state.pt
"""
import sys
import torch

def check_optimizer_file(filepath):
    print(f"Loading: {filepath}")
    state = torch.load(filepath, map_location="cpu", weights_only=False)
    
    print(f"\nType: {type(state)}")
    
    if isinstance(state, dict):
        print(f"Top-level Keys: {list(state.keys())}")
        
        # 如果有 'optimizer' 包装，进入里面
        if 'optimizer' in state:
            print(f"\n>>> Found 'optimizer' wrapper, looking inside...")
            state = state['optimizer']
            print(f"Inner type: {type(state)}")
            if isinstance(state, dict):
                print(f"Inner keys: {list(state.keys())}")
        
        if 'state' in state:
            print(f"\n'state' has {len(state['state'])} parameter entries")
            for i, (key, val) in enumerate(state['state'].items()):
                if i >= 3:
                    print(f"  ... and {len(state['state']) - 3} more")
                    break
                print(f"  param {key}: {list(val.keys()) if isinstance(val, dict) else type(val)}")
        
        if 'param_groups' in state:
            print(f"\n'param_groups' has {len(state['param_groups'])} groups")
            for i, pg in enumerate(state['param_groups']):
                print(f"  group {i}: lr={pg.get('lr', 'N/A')}, params count={len(pg.get('params', []))}")
    else:
        print(f"Not a dict. Content sample: {str(state)[:500]}")
    
    print("\n" + "=" * 60)
    print("Diagnosis:")
    
    if isinstance(state, dict) and 'state' in state and 'param_groups' in state:
        print("✓ This looks like a standard PyTorch optimizer state dict")
        print("  Format: {'optimizer': {'state': {...}, 'param_groups': [...]}}")
        print("  Can be extracted and loaded!")
    elif isinstance(state, dict) and len(state) > 0:
        first_key = list(state.keys())[0]
        first_val = state[first_key]
        if isinstance(first_val, dict) and any(k in first_val for k in ['exp_avg', 'exp_avg_sq', 'step']):
            print("✓ This looks like FSDP optim_state_dict format (flat)")
        else:
            print("? Unknown format. First key:", first_key, "type:", type(first_val))
    else:
        print("? Could not determine format")


if __name__ == "__main__":
    path="/gemini/platform/public/aigc/jialun/caoxiao/VideoX-Fun2/qwen_proj_pretrain/checkpoint-550/optimizer_full_state.pt"
    check_optimizer_file(path)