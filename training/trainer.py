"""
training/trainer.py
───────────────────
Main training loop for Qwen2.5-VL exercise feedback fine-tuning.

Supports:
  • Single GPU  (CUDA_VISIBLE_DEVICES=0 python train.py)
  • QLoRA with bitsandbytes
  • Persistent epoch progress bars (old bars never erased)
  • GPU cooldown with live countdown on its own line
"""

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
import time
from pathlib import Path
from typing import Tuple, Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from transformers import get_scheduler

from config.training_config import (
    PER_DEVICE_TRAIN_BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    NUM_EPOCHS,
    LEARNING_RATE,
    WARMUP_RATIO,
    LR_SCHEDULER,
    CHECKPOINT_DIR,
    METRICS_DIR,
    LOG_STEPS,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    RANDOM_SEED,
    BATCHES_BEFORE_COOLDOWN,
    COOLDOWN_SECONDS,
    PATIENCE,
)

from data.dataset import load_splits, ExerciseFeedbackDataset
from data.collator import VideoCollator
from training.model_setup import load_model_and_processor


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def _compute_class_weights(dataset: ExerciseFeedbackDataset) -> Dict[str, float]:
    labels = [r["label"] for r in dataset.records]
    if not labels:
        return {}
    classes = list(set(labels))
    class_count = {c: labels.count(c) for c in classes}
    total = float(len(labels))
    return {c: total / (len(classes) * class_count[c]) for c in classes}


def _cooldown_bar(seconds: int, position: int) -> None:
    """
    Live countdown bar at a fixed terminal row.
    Old epoch bars above are never touched.
    """
    cool_bar = tqdm(
        total=seconds,
        desc="  🌡  Cooling",
        bar_format="{desc}: {n_fmt}/{total_fmt}s [{bar}] {remaining}",
        position=position,
        leave=True,
        dynamic_ncols=True,
        colour="yellow",
    )
    for _ in range(seconds):
        time.sleep(1)
        cool_bar.update(1)

    cool_bar.set_description("  ✅  Cooldown done")
    cool_bar.close()


def _validate(model, val_loader, device, position: int) -> Tuple[float, float]:
    model.eval()
    total_loss, total_samples = 0.0, 0

    val_bar = tqdm(
        val_loader,
        desc="  Validating",
        position=position,
        leave=False,
        dynamic_ncols=True,
    )

    with torch.no_grad():
        for batch in val_bar:
            if not batch:
                continue
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            bs = batch["labels"].size(0)
            total_loss += out.loss.item() * bs
            total_samples += bs

    if total_samples == 0:
        return 0.0, 0.0

    avg_loss = total_loss / total_samples
    proxy_acc = 1.0 - min(avg_loss / 10.0, 1.0)
    return avg_loss, proxy_acc


# ─────────────────────────────────────────────────────────────
# Main training entry point (single GPU)
# ─────────────────────────────────────────────────────────────

def train():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_main = True  # single‑GPU only

    # ── Model ────────────────────────────────────────────────
    if is_main:
        print("\n════════════════════════════════════════════════════════════")
        print("  Loading model & processor …")

    model, processor = load_model_and_processor()
    model = model.to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # ── Dataset ──────────────────────────────────────────────
    if is_main:
        print("\n  Building dataset splits …")

    train_ds, val_ds, test_ds = load_splits(
        train_r=TRAIN_RATIO,
        val_r=VAL_RATIO,
        seed=RANDOM_SEED,
    )

    if len(train_ds) == 0:
        raise RuntimeError("Training dataset is empty — check the index and paths.")

    if is_main:
        print(f"  Split → train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)}")

    class_weights = _compute_class_weights(train_ds)
    if is_main and class_weights:
        print("  Class weights:", class_weights)

    collator = VideoCollator(processor, lm_head_size=model.lm_head.out_features)

    train_loader = DataLoader(
        train_ds,
        batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collator,
    )

    # ── Optimiser & scheduler ────────────────────────────────
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=LEARNING_RATE)

    steps_per_epoch = max(len(train_loader) // GRADIENT_ACCUMULATION_STEPS, 1)
    t_total = NUM_EPOCHS * steps_per_epoch

    scheduler = get_scheduler(
        name=LR_SCHEDULER,
        optimizer=optimizer,
        num_warmup_steps=int(t_total * WARMUP_RATIO),
        num_training_steps=t_total,
    )

    Path(METRICS_DIR).mkdir(parents=True, exist_ok=True)
    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    global_step = 0
    scaler = torch.amp.GradScaler("cuda")

    # tqdm row index; every bar (epoch or cooldown) keeps its row
    tqdm_pos = 0

    # ── Early-stopping state ─────────────────────────────────
    best_val_loss    = float("inf")
    patience_counter = 0

    # ── Training loop ────────────────────────────────────────
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0.0
        accum_loss = 0.0
        n_updates = 0

        bar_pos = tqdm_pos
        tqdm_pos += 1

        epoch_bar = tqdm(
            total=len(train_loader),
            desc=f"  Epoch {epoch+1}/{NUM_EPOCHS}",
            position=bar_pos,
            leave=True,
            dynamic_ncols=True,
            colour="cyan",
        )

        for step, batch in enumerate(train_loader):
            if not batch:
                epoch_bar.update(1)
                continue

            batch = {k: v.to(device) for k, v in batch.items()}

            with torch.amp.autocast("cuda"):
                out = model(**batch)
                loss = out.loss / GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            accum_loss += loss.item()
            epoch_bar.update(1)

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                torch.cuda.empty_cache()

                update_loss = accum_loss
                epoch_loss += update_loss
                accum_loss = 0.0
                n_updates += 1
                global_step += 1

                epoch_bar.set_postfix(
                    loss=f"{update_loss:.4f}",
                    step=global_step,
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

                if is_main and (global_step % LOG_STEPS == 0):
                    tqdm.write(
                        f"  step {global_step:05d}  "
                        f"loss: {update_loss:.4f}  "
                        f"lr: {scheduler.get_last_lr()[0]:.2e}"
                    )

                # Cooldown every BATCHES_BEFORE_COOLDOWN updates
                if n_updates % BATCHES_BEFORE_COOLDOWN == 0:
                    epoch_bar.set_description(
                        f"  Epoch {epoch+1}/{NUM_EPOCHS} ⏸ paused"
                    )
                    _cooldown_bar(COOLDOWN_SECONDS, position=tqdm_pos)
                    tqdm_pos += 1
                    epoch_bar.set_description(
                        f"  Epoch {epoch+1}/{NUM_EPOCHS}"
                    )

        epoch_bar.close()

        # ── Validation ────────────────────────────────────────
        val_loss, val_acc = _validate(
            model, val_loader, device,
            position=tqdm_pos,
        )
        tqdm_pos += 1

        avg_train_loss = epoch_loss / max(n_updates, 1)

        if is_main:
            tqdm.write(
                f"\n  ── Epoch {epoch+1} summary ──────────────────────────\n"
                f"     train_loss : {avg_train_loss:.4f}\n"
                f"     val_loss   : {val_loss:.4f}\n"
                f"     val_acc    : {val_acc:.3f}\n"
                f"     global_step: {global_step}\n"
                f"  ─────────────────────────────────────────────────────"
            )

            metrics = {
                "epoch":        epoch + 1,
                "train_loss":   avg_train_loss,
                "val_loss":     val_loss,
                "val_accuracy": val_acc,
                "global_step":  global_step,
            }
            with open(
                Path(METRICS_DIR) / f"epoch_{epoch+1:02d}.json",
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(metrics, f, indent=2)

            # ── Early stopping / best-model checkpoint ─────────
            if val_loss < best_val_loss:
                best_val_loss    = val_loss
                patience_counter = 0
                model.save_pretrained(CHECKPOINT_DIR)
                processor.save_pretrained(CHECKPOINT_DIR)
                tqdm.write(f"  💾  Best checkpoint saved → {CHECKPOINT_DIR}  (val_loss={val_loss:.4f})\n")
            else:
                patience_counter += 1
                tqdm.write(
                    f"  ⏳  val_loss did not improve "
                    f"({patience_counter}/{PATIENCE} patience)\n"
                )
                if patience_counter >= PATIENCE:
                    tqdm.write(
                        f"  🛑  Early stopping triggered after {epoch+1} epochs "
                        f"(best val_loss={best_val_loss:.4f})\n"
                    )
                    break