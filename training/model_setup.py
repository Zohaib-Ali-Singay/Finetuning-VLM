"""
training/model_setup.py
────────────────────────
Loads Qwen2.5-VL-7B in 4-bit (QLoRA) and attaches LoRA adapters.
Also unfreezes the top 4 vision encoder layers for domain adaptation.
"""

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from config.training_config import (
    MODEL_NAME, LORA_R, LORA_ALPHA, LORA_DROPOUT
)


def load_model_and_processor():
    """Return (model, processor) ready for QLoRA fine-tuning."""

    # ── 4-bit quantisation ────────────────────────────────────
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,         # ← handles multi-GPU spreading automatically
    torch_dtype=torch.bfloat16,
        )

    processor = AutoProcessor.from_pretrained(MODEL_NAME, use_fast=True)

    # ── Prepare for k-bit training (handles grad-ckpt + cast) ─
    model = prepare_model_for_kbit_training(
    model,
    use_gradient_checkpointing=True,
    gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    # ── LoRA adapters ─────────────────────────────────────────
    lora_cfg = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    # ── Unfreeze top-4 vision encoder layers ──────────────────
    _unfreeze_vision_top4(model)

    model.print_trainable_parameters()
    return model, processor


def _unfreeze_vision_top4(model):
    """Unfreeze the last 4 transformer blocks of the vision encoder."""
    try:
        vis_layers = model.base_model.model.visual.blocks
        total      = len(vis_layers)
        for layer in vis_layers[total - 4 :]:
            for param in layer.parameters():
                param.requires_grad = True
        print(f"  ✅ Unfroze top-4 vision encoder layers (of {total})")
    except AttributeError:
        print("  ⚠️  Could not locate vision encoder blocks; skipping unfreeze.")
