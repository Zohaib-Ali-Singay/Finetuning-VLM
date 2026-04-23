"""
utils/checkpoint.py
────────────────────
Save / load training state so that interrupted runs can resume
from the last completed epoch without re-doing work.

Saved artefacts (all inside CHECKPOINT_DIR):
  adapter_model/    – LoRA weights (via PEFT save_pretrained)
  optimizer.pt      – optimiser state
  scheduler.pt      – lr-scheduler state
  training_state.json – epoch, global step, rng states
"""

import json, torch
from pathlib import Path
from config.training_config import CHECKPOINT_DIR


CKPT_PATH    = Path(CHECKPOINT_DIR)
STATE_FILE   = CKPT_PATH / "training_state.json"
OPT_FILE     = CKPT_PATH / "optimizer.pt"
SCHED_FILE   = CKPT_PATH / "scheduler.pt"
ADAPTER_DIR  = CKPT_PATH / "adapter_model"


def save_checkpoint(model, optimizer, scheduler, epoch: int, global_step: int):
    """Overwrite the single rolling checkpoint after every epoch."""
    CKPT_PATH.mkdir(parents=True, exist_ok=True)

    # ── LoRA adapters ──────────────────────────────────────────
    model.save_pretrained(str(ADAPTER_DIR))

    # ── Optimiser + scheduler ─────────────────────────────────
    torch.save(optimizer.state_dict(),  str(OPT_FILE))
    torch.save(scheduler.state_dict(),  str(SCHED_FILE))

    # ── Scalar state ──────────────────────────────────────────
    state = {
        "epoch":       epoch,
        "global_step": global_step,
        "rng_cpu":     torch.get_rng_state().tolist(),
        "rng_cuda":    torch.cuda.get_rng_state_all()[0].tolist()
                       if torch.cuda.is_available() else [],
    }
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

    print(f"\n  💾  Checkpoint saved → {CKPT_PATH}  (epoch {epoch})")


def load_checkpoint(model, optimizer, scheduler):
    """
    Return (start_epoch, global_step).
    If no checkpoint exists, return (0, 0).
    """
    if not STATE_FILE.exists():
        return 0, 0

    # ── LoRA adapters ──────────────────────────────────────────
    from peft import PeftModel
    model.load_adapter(str(ADAPTER_DIR), adapter_name="default")

    # ── Optimiser + scheduler ─────────────────────────────────
    if OPT_FILE.exists():
        optimizer.load_state_dict(torch.load(str(OPT_FILE), map_location="cpu"))
    if SCHED_FILE.exists():
        scheduler.load_state_dict(torch.load(str(SCHED_FILE), map_location="cpu"))

    with open(STATE_FILE) as f:
        state = json.load(f)

    # ── RNG restore ───────────────────────────────────────────
    if state.get("rng_cpu"):
        torch.set_rng_state(torch.tensor(state["rng_cpu"], dtype=torch.uint8))

    epoch = state["epoch"] + 1     # resume from NEXT epoch
    step  = state["global_step"]
    print(f"\n  ♻️   Resuming from epoch {epoch}  (global step {step})")
    return epoch, step
