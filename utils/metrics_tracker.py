"""
utils/metrics_tracker.py
─────────────────────────
Accumulates per-epoch train/val metrics and saves them to
metrics/training_metrics.json  (human-readable + presentation-ready).
"""

import json, time
from pathlib import Path
from config.training_config import METRICS_DIR


class MetricsTracker:
    def __init__(self):
        self.path    = Path(METRICS_DIR) / "training_metrics.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.history = self._load_existing()

    # ── public API ────────────────────────────────────────────

    def record_epoch(
        self,
        epoch:      int,
        train_loss: float,
        val_loss:   float,
        val_acc:    float,          # good/bad binary accuracy
        lr:         float,
        elapsed_s:  float,
    ):
        entry = {
            "epoch":      epoch,
            "train_loss": round(train_loss, 6),
            "val_loss":   round(val_loss,   6),
            "val_acc":    round(val_acc,    4),
            "lr":         lr,
            "elapsed_s":  round(elapsed_s,  1),
            "timestamp":  time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # overwrite epoch if it already exists (resume-safe)
        self.history = [e for e in self.history if e["epoch"] != epoch]
        self.history.append(entry)
        self.history.sort(key=lambda e: e["epoch"])
        self._save()
        return entry

    def record_step(self, epoch: int, step: int, loss: float, lr: float):
        """Append a single training-step record to step_metrics.json."""
        step_path = Path(METRICS_DIR) / "step_metrics.jsonl"
        with open(step_path, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "epoch": epoch, "step": step,
                "loss": round(loss, 6), "lr": lr,
                "ts": time.strftime("%H:%M:%S"),
            }) + "\n")

    def best_epoch(self) -> dict:
        if not self.history:
            return {}
        return min(self.history, key=lambda e: e["val_loss"])

    def summary(self) -> str:
        lines = ["Epoch | Train Loss | Val Loss | Val Acc | LR"]
        lines.append("-" * 55)
        for e in self.history:
            lines.append(
                f"  {e['epoch']:2d}  |  {e['train_loss']:.4f}    |  {e['val_loss']:.4f}  |  "
                f"{e['val_acc']:.2%}  | {e['lr']:.2e}"
            )
        best = self.best_epoch()
        if best:
            lines.append(f"\n  Best epoch: {best['epoch']}  (val_loss={best['val_loss']:.4f})")
        return "\n".join(lines)

    # ── private ───────────────────────────────────────────────

    def _load_existing(self):
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                return json.load(f)
        return []

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
