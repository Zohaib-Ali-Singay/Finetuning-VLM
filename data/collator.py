"""
data/collator.py  — safe label masking for Qwen2.5-VL
"""
from typing import List, Optional, Dict, Any
from qwen_vl_utils import process_vision_info


# Vision placeholder token IDs (never valid prediction targets)
_VISION_IDS = frozenset({151652, 151653, 151654, 151655, 151656})


class VideoCollator:
    def __init__(self, processor, lm_head_size: int):
        """
        Args:
            processor:     Qwen2.5-VL processor
            lm_head_size:  model.lm_head.out_features  (pass this from trainer)
        """
        self.processor    = processor
        self.lm_head_size = lm_head_size

    def __call__(self, batch: List[Optional[Dict]]) -> Dict[str, Any]:
        batch = [b for b in batch if b is not None]
        if not batch:
            return {}

        messages_list = [item["conversation"] for item in batch]

        texts = [
            self.processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in messages_list
        ]

        image_inputs, video_inputs = process_vision_info(messages_list)

        inputs = self.processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        # ── Labels ─────────────────────────────────────────────
        labels = inputs["input_ids"].clone()
        pad_id = self.processor.tokenizer.pad_token_id or 0

        # 1. Padding tokens
        labels[labels == pad_id] = -100

        # 2. Vision placeholder tokens
        for vid in _VISION_IDS:
            labels = labels.masked_fill(labels == vid, -100)

        # 3. Any ID >= actual LM head output size (hard upper bound)
        labels[labels >= self.lm_head_size] = -100

        inputs["labels"] = labels
        return inputs