import os
import json
import glob
import argparse
import pandas as pd

def create_json(data_root, csv_path, output_file):
    # Load the CSV
    print(f"Loading captions from {csv_path}...")
    try:
        df = pd.read_csv(csv_path)
        # Create a mapping from filename to caption
        # Ensure we strip any potential whitespace
        video_to_caption = dict(zip(df['video'].str.strip(), df['caption'].str.strip()))
        print(f"Loaded {len(video_to_caption)} captions from CSV.")
    except Exception as e:
        print(f"Error loading CSV: {e}")
        return

    # Find all mp4 files using os.scandir (much faster than glob for huge dirs)
    print(f"Scanning {data_root} for .mp4 files...")
    video_files = []
    for entry in os.scandir(data_root):
        if entry.name.endswith('.mp4') and entry.is_file():
            video_files.append(entry.path)
        if len(video_files) % 10000 == 0 and len(video_files) > 0:
            print(f"  Found {len(video_files)} so far...", flush=True)
    print(f"Found {len(video_files)} video files in {data_root}")

    data_list = []
    found_count = 0
    missing_count = 0
    
    for video_path in video_files:
        filename = os.path.basename(video_path)
        
        # Look up caption
        if filename in video_to_caption:
            caption = video_to_caption[filename]
            found_count += 1
        else:
            # Fallback if not found (though user implies they should match)
            print(f"Warning: No caption found for {filename}, using filename as fallback.")
            caption = f"Video of {filename}"
            missing_count += 1
        
        entry = {
            "file_path": video_path,
            "text": caption,
            "type": "video",
            "control_file_path": None, 
            "object_file_path": []  
        }
        data_list.append(entry)

    print(f"Matched {found_count} videos with captions. {missing_count} missing.")

    # Save to JSON
    with open(output_file, 'w') as f:
        json.dump(data_list, f, indent=4)
    
    print(f"Saved annotation file to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="/home/fengrui/wan_2.1_train/data", help="Path to video files")
    parser.add_argument("--csv_path", type=str, default="/home/fengrui/wan_2.1_train/OpenVidHD.csv", help="Path to caption CSV")
    parser.add_argument("--output_file", type=str, default="data/train_ann.json", help="Output JSON path")
    args = parser.parse_args()

    create_json(args.data_root, args.csv_path, args.output_file)
