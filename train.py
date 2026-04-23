"""
train.py  ← entry point
────────────────────────
Run from Fine_Tune/ :
    python train.py

Steps:
  1. Builds valid_captions.json index (if not already present)
  2. Launches the training loop
"""

import sys
from pathlib import Path

# ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.build_index import build as build_index
from config.training_config import VALID_CAPTIONS_INDEX
from training.trainer import train

if __name__ == "__main__":
    # ── Step 1: build or re-use the caption index ─────────────
    if not Path(VALID_CAPTIONS_INDEX).exists():
        print("\n  📂  Building caption index …")
        build_index()
    else:
        print(f"\n  📂  Using existing index: {VALID_CAPTIONS_INDEX}")

    # ── Step 2: train ─────────────────────────────────────────
    train()
