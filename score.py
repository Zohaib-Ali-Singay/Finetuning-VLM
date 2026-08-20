import argparse
import json
import os
import sys

def calculate_metrics(predictions_path, references_path):
    """
    Calculate BLEU, METEOR, CIDEr, and SPICE scores.
    This uses the evaluate library or pycocoevalcap to compute metrics.
    Note: For SPICE and METEOR, you may need Java installed.
    """
    try:
        from pycocotools.coco import COCO
        from pycocoevalcap.eval import COCOEvalCap
    except ImportError:
        print("Please install pycocoevalcap and its dependencies:")
        print("pip install pycocotools pycocoevalcap")
        sys.exit(1)

    print("Loading annotations and results...")
    
    # Needs to be in COCO format. 
    # This script assumes predictions and references are appropriately formatted.
    coco = COCO(references_path)
    coco_res = coco.loadRes(predictions_path)

    # create cocoEval object by taking coco and coco_res
    coco_eval = COCOEvalCap(coco, coco_res)

    # evaluate on a subset of images by setting
    coco_eval.params['image_id'] = coco_res.getImgIds()

    # evaluate results
    print("Evaluating metrics (this may take a moment for SPICE/METEOR)...")
    coco_eval.evaluate()

    final_scores = {}
    for metric, score in coco_eval.eval.items():
        if metric == 'Bleu_4':
            final_scores['BLEU'] = float(score * 100.0)
        elif metric in ['METEOR', 'CIDEr', 'SPICE']:
            final_scores[metric] = float(score)

    # print output evaluation scores
    print("\n" + "="*30)
    print("      Evaluation Metrics      ")
    print("="*30)
    for m, s in final_scores.items():
        print(f"{m+':':<10} {s:.4f}")
    print("="*30)

    # Save to metrics/scores.json
    out_dir = "metrics"
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "scores.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(final_scores, f, indent=4)
    print(f"\nScores successfully saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate CIDEr, SPICE, METEOR, and BLEU Scores.")
    parser.add_argument("--refs", type=str, required=True, help="Path to ground truth annotations JSON (COCO format)")
    parser.add_argument("--preds", type=str, required=True, help="Path to prediction results JSON (COCO format)")
    
    args = parser.parse_args()
    
    if not os.path.exists(args.refs):
        print(f"Error: Reference file '{args.refs}' not found.")
        sys.exit(1)
        
    if not os.path.exists(args.preds):
        print(f"Error: Predictions file '{args.preds}' not found.")
        sys.exit(1)
        
    calculate_metrics(args.preds, args.refs)
