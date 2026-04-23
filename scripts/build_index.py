"""
scripts/build_index.py
──────────────────────
Scans the captions directory, filters only .txt files that contain
actual caption text (non-empty), then writes data/valid_captions.json.

Run once before training:
    python scripts/build_index.py

Output JSON structure:
    [
      {
        "caption_file": "captions/00_00_with_label.txt",
        "video_folder": "workout_ori/00",
        "video_id":     "00",
        "clip_id":      "00",
        "label":        "good" | "bad"
      },
      ...
    ]
"""

import os, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.training_config import CAPTIONS_DIR, VIDEOS_DIR, VALID_CAPTIONS_INDEX

CAPTION_ROOT = Path(CAPTIONS_DIR)
VIDEO_ROOT   = Path(VIDEOS_DIR)
INDEX_FILE   = Path(VALID_CAPTIONS_INDEX)

# Caption filename pattern: {video_id}_{clip_id}_with_label.txt
FNAME_RE = re.compile(r'^(\d+)_(\d+)_with_label\.txt$')


def detect_label(text: str) -> str:
    """Return 'good' or 'bad' from caption text (case-insensitive search)."""
    t = text.lower()
    if " bad" in t or "is bad" in t or "action in this video is bad" in t:
        return "bad"
    return "good"


def build():
    if not CAPTION_ROOT.exists():
        raise FileNotFoundError(f"Captions directory not found: {CAPTION_ROOT}")
    if not VIDEO_ROOT.exists():
        raise FileNotFoundError(f"Videos directory not found: {VIDEO_ROOT}")

    INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)

    records = []
    skipped_empty   = 0
    skipped_no_vid  = 0

    txt_files = sorted(CAPTION_ROOT.glob("*.txt"))
    print(f"  Found {len(txt_files)} .txt files in {CAPTION_ROOT}")

    for txt_path in txt_files:
        m = FNAME_RE.match(txt_path.name)
        if not m:
            continue                           # unexpected filename format

        video_id = m.group(1)                  # e.g. "00"
        clip_id  = m.group(2)                  # e.g. "05"

        # ── Skip if caption file is empty ────────────────────
        text = txt_path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            skipped_empty += 1
            continue

        # ── Skip if corresponding video folder doesn't exist ─
        vid_folder = VIDEO_ROOT / video_id
        if not vid_folder.exists():
            skipped_no_vid += 1
            continue

        label = detect_label(text)

        records.append({
            "caption_file": str(txt_path),
            "video_folder": str(vid_folder),
            "video_id":     video_id,
            "clip_id":      clip_id,
            "label":        label,
            "caption_text": text,
        })

    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    print(f"\n  ✅  Index built → {INDEX_FILE}")
    print(f"      Valid samples  : {len(records)}")
    print(f"      Skipped (empty): {skipped_empty}")
    print(f"      Skipped (no vid): {skipped_no_vid}")
    good = sum(1 for r in records if r["label"] == "good")
    bad  = len(records) - good
    print(f"      Label split    : good={good}  bad={bad}")


if __name__ == "__main__":
    build()
