import json
import os
import argparse
from tqdm import tqdm
from pathlib import Path

import random

# Import app.py where the inference code (and model init) already resides
import app
from data.dataset import _find_video

def generate_predictions(caption_file="data/valid_captions.json", limit=None):
    print("\n📦 Loading validation data...")
    with open(caption_file, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    if limit is not None and limit < len(data):
        print(f"🎲 Randomly sampling {limit} items out of {len(data)}...")
        random.seed(42) # Set seed for reproducibility
        data = random.sample(data, limit)
        
    # We will format the GT annotations to match COCO expectations
    refs = {
        "info": {"description": "Finetuned Model Evaluation References"},
        "images": [],
        "annotations": []
    }
    preds_list = []
    
    print("\n🧠 Initializing Model (this may take a bit)...")
    # Initialize the globals in `app`
    app.model, app.processor = app.build_model(use_checkpoint=True)
    
    print(f"\n🚀 Generating predictions for {len(data)} videos...")
    ann_id = 1
    
    for item in tqdm(data, desc="Inferencing"):
        video_id = item["video_id"]
        clip_id = item["clip_id"]
        
        # We will use ann_id as the unique numeric image_id 
        # (Needed because pycocotools expects integer image IDs)
        image_id = ann_id
        
        video_folder = item["video_folder"]
        
        # 1. Update References Object
        refs["images"].append({
            "id": image_id, 
            "file_name": f"{video_id}_{clip_id}"
        })
        refs["annotations"].append({
            "image_id": image_id,
            "id": ann_id,
            "caption": item["caption_text"]
        })
        ann_id += 1
        
        # 2. Run Inference
        video_path = _find_video(video_folder)
        if not video_path:
            print(f"\n⚠️  Warning: No video found in {video_folder}")
            continue
            
        try:
            # app.generate_feedback handles formatting the prompt and running generate()
            # Note: We temporarily suppress the print statements in generate_feedback here if needed
            # by overriding stdout, but let's just let it print for now or redirect it.
            generated_text = app.generate_feedback(video_path)
            
            preds_list.append({
                "image_id": image_id,
                "caption": generated_text
            })
        except Exception as e:
            print(f"\n❌ Error predicting for {image_id}: {e}")
            
    # Save the output files
    metrics_dir = Path("metrics")
    metrics_dir.mkdir(exist_ok=True)
    
    refs_path = metrics_dir / "refs.json"
    preds_path = metrics_dir / "preds.json"
    
    with open(refs_path, "w", encoding="utf-8") as f:
        json.dump(refs, f, indent=2)
        
    with open(preds_path, "w", encoding="utf-8") as f:
        json.dump(preds_list, f, indent=2)
        
    print("\n✅ Generation Complete!")
    print(f"Ground Truth references saved to: {refs_path}")
    print(f"Model predictions saved to:       {preds_path}")
    print("\nNow you can run the score calculation:")
    print(f"python score.py --refs {refs_path} --preds {preds_path}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--captions", type=str, default="data/valid_captions.json", 
                        help="Path to JSON captions file.")
    parser.add_argument("--limit", type=int, default=None, 
                        help="Limit the number of videos to evaluate (randomly sampled).")
    args = parser.parse_args()
    
    if not os.path.exists(args.captions):
        print(f"Error: Captions file '{args.captions}' not found.")
        sys.exit(1)
        
    generate_predictions(args.captions, limit=args.limit)
