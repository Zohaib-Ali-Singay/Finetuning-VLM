"""
data/collator.py  — proper label masking for Qwen2.5-VL

Only computes loss on the assistant's response tokens.
User-turn tokens (system prompt, instruction, video placeholders)
are masked to -100 so the model learns video→feedback mapping
instead of memorising the prompt text.
"""
from typing import List, Optional, Dict, Any

import torch
from qwen_vl_utils import process_vision_info


# Vision placeholder token IDs (never valid prediction targets)
_VISION_IDS = frozenset({151652, 151653, 151654, 151655, 151656})


def _find_last_subsequence(seq: torch.Tensor, pattern: List[int]) -> Optional[int]:
    """Return the starting index of the *last* occurrence of `pattern` in `seq`."""
    plen = len(pattern)
    for i in range(len(seq) - plen, -1, -1):
        if seq[i : i + plen].tolist() == pattern:
            return i
    return None


class VideoCollator:
    def __init__(self, processor, lm_head_size: int):
        """
        Args:
            processor:     Qwen2.5-VL processor
            lm_head_size:  model.lm_head.out_features  (pass this from trainer)
        """
        self.processor    = processor
        self.lm_head_size = lm_head_size

        # Pre-tokenise the assistant header so we can locate it fast
        self._assistant_header_ids = processor.tokenizer.encode(
            "<|im_start|>assistant\n", add_special_tokens=False
        )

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
        input_ids = inputs["input_ids"]
        labels    = input_ids.clone()
        pad_id    = self.processor.tokenizer.pad_token_id or 0

        for i in range(labels.size(0)):
            # 1. Mask everything BEFORE the assistant's response.
            #    Find "<|im_start|>assistant\n" and mask up to (including) it.
            header_start = _find_last_subsequence(
                input_ids[i], self._assistant_header_ids
            )
            if header_start is not None:
                response_start = header_start + len(self._assistant_header_ids)
                labels[i, :response_start] = -100

            # 2. Padding tokens
            labels[i, input_ids[i] == pad_id] = -100

        # 3. Vision placeholder tokens
        for vid in _VISION_IDS:
            labels = labels.masked_fill(input_ids == vid, -100)

        # 4. Any token ID >= LM head vocab size
        labels = labels.masked_fill(input_ids >= self.lm_head_size, -100)

        inputs["labels"] = labels
        return inputs