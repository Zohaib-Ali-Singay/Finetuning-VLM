"""
data/dataset.py
───────────────
PyTorch Dataset that:
  1. Reads the valid_captions.json index
  2. Finds the video file inside the video folder
  3. Samples frames uniformly (FPS-based, capped at MAX_FRAMES)
  4. Returns a Qwen2.5-VL conversation dict ready for the collator
"""

import json, random, glob
from pathlib import Path
from typing import List, Dict, Optional

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from config.training_config import (
    FPS, MAX_FRAMES, MAX_PIXELS, CAPTIONS_DIR, VALID_CAPTIONS_INDEX
)

from decord import VideoReader, cpu

INSTRUCTION = (
    "Watch this exercise video carefully. Analyze the athlete's form and "
    "provide detailed biomechanical feedback: what is being done correctly, "
    "what errors are present, and how to improve technique."
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _find_video(folder: str) -> Optional[str]:
    """Return first video file found inside folder, or None."""
    for ext in ("*.mp4", "*.avi", "*.mov", "*.mkv", "*.webm"):
        hits = glob.glob(str(Path(folder) / "**" / ext), recursive=True)
        if hits:
            return hits[0]
    return None


def _sample_frames(video_path: str, fps: float, max_frames: int) -> torch.Tensor:
    """
    Load video with decord and return float32 tensor (N, H, W, 3)
    with N ≤ max_frames uniformly sampled frames.
    """
    vr = VideoReader(video_path, ctx=cpu(0))
    total = len(vr)
    if total == 0:
        raise ValueError(f"Empty video: {video_path}")

    # Decide how many frames we want (<= max_frames) based on desired fps.
    # We approximate: sample up to max_frames, spread evenly across the clip.
    num = min(max_frames, total)
    indices = [int(i * total / num) for i in range(num)]

    frames = vr.get_batch(indices)  # (N, H, W, 3), uint8
    frames = frames.asnumpy()
    frames = torch.from_numpy(frames).float() / 255.0  # (N, H, W, 3)
    return frames


# ── augmentation (training only) ─────────────────────────────────────────────

def _augment(frames: torch.Tensor, augment: bool) -> torch.Tensor:
    if not augment:
        return frames
    # Horizontal flip (exercise form is mirror-symmetric)
    if random.random() < 0.5:
        frames = torch.flip(frames, dims=[2])          # flip W axis
    # Brightness / contrast jitter
    for i in range(frames.shape[0]):
        img = frames[i].permute(2, 0, 1)               # C H W
        img = TF.adjust_brightness(img, 1 + random.uniform(-0.2, 0.2))
        img = TF.adjust_contrast(img,  1 + random.uniform(-0.1, 0.1))
        frames[i] = img.permute(1, 2, 0)
    return frames


# ── Dataset ──────────────────────────────────────────────────────────────────

class ExerciseFeedbackDataset(Dataset):
    def __init__(self, records: List[Dict], augment: bool = False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Optional[Dict]:
        rec        = self.records[idx]
        video_path = _find_video(rec["video_folder"])
        if video_path is None:
            return None                                 # collator will skip

        try:
            frames = _sample_frames(video_path, FPS, MAX_FRAMES)
        except Exception:
            return None

        frames = _augment(frames, self.augment)        # (N, H, W, 3)

        return {
            "video_path":   video_path,
            "frames":       frames,
            "caption_text": rec["caption_text"],
            "label":        rec["label"],
            "video_id":     rec["video_id"],
            "clip_id":      rec["clip_id"],
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type":       "video",
                            "video":      video_path,
                            "fps":        FPS,
                            "max_pixels": MAX_PIXELS,
                        },
                        {"type": "text", "text": INSTRUCTION},
                    ],
                },
                {
                    "role":    "assistant",
                    "content": rec["caption_text"],
                },
            ],
        }


# ── split utility ─────────────────────────────────────────────────────────────

def load_splits(train_r=0.80, val_r=0.10, seed=42):
    """Return (train_ds, val_ds, test_ds) as ExerciseFeedbackDataset objects."""
    with open(VALID_CAPTIONS_INDEX, encoding="utf-8") as f:
        records = json.load(f)

    random.seed(seed)
    random.shuffle(records)

    n       = len(records)
    n_train = int(n * train_r)
    n_val   = int(n * val_r)

    train_rec = records[:n_train]
    val_rec   = records[n_train : n_train + n_val]
    test_rec  = records[n_train + n_val :]

    print(f"  Split → train={len(train_rec)}  val={len(val_rec)}  test={len(test_rec)}")
    return (
        ExerciseFeedbackDataset(train_rec, augment=True),
        ExerciseFeedbackDataset(val_rec,   augment=False),
        ExerciseFeedbackDataset(test_rec,  augment=False),
    )
