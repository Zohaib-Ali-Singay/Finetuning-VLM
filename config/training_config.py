# ============================================================
# training_config.py
# Central control panel — edit ONLY this file to tune training
# ────────────────────────────────────────────────────────────
# Hardware target: NVIDIA RTX A6000 · 48 GB VRAM (single GPU)
#
# VRAM budget breakdown (approximate):
#   Base model   (QLoRA 4-bit NF4) ............  ~5.0 GB
#   LoRA adapters (r=64, 7 target modules) ....  ~1.5 GB
#   AdamW optimizer states (2× trainable) .....  ~3.0 GB
#   Activations  (grad-ckpt, seq ~6k tokens) ..  ~12–15 GB
#   Video frame tensors (16 frames 360×420) ....  ~2 GB
#   Headroom / PyTorch cache ..................  ~20 GB
#                                       Total ≈  ~40 GB
# ============================================================

# ── Thermal / Cool-down ─────────────────────────────────────
BATCHES_BEFORE_COOLDOWN   = 50     # A6000 handles sustained loads; no need to pause often
COOLDOWN_SECONDS          = 0      # disable cooldown (A6000 thermal ceiling is high)

# ── Batch / Memory ──────────────────────────────────────────
PER_DEVICE_TRAIN_BATCH_SIZE    = 1   # 1 video per step (safe with high-res frames)
GRADIENT_ACCUMULATION_STEPS    = 8   # effective batch = 1 × 8 = 8

# ── Model ────────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

# ── Data paths ──────────────────────────────────────────────
CAPTIONS_DIR         = "captions"
VIDEOS_DIR           = "C:\\Users\\Zohaib\\Downloads\\archive-6\\AQA_data\\workout_ori"
VALID_CAPTIONS_INDEX = "data/valid_captions_balanced.json"

# ── Sampling ─────────────────────────────────────────────────
# Resolution is the single most important knob for exercise
# form analysis — the model must resolve joint angles, spine
# curvature, and limb positions.  160×160 was far too low.
FPS          = 2                      # 2 fps captures key poses without redundancy
MAX_FRAMES   = 16                     # 16 frames ≈ 8 s of motion at 2 fps
MAX_PIXELS   = 360 * 420             # 151,200 px — enough to see elbow/knee angles

# ── LoRA / QLoRA ─────────────────────────────────────────────
LORA_R          = 64
LORA_ALPHA      = 128                 # scaling factor = alpha/r = 2.0
LORA_DROPOUT    = 0.05

# ── Optimiser ────────────────────────────────────────────────
LEARNING_RATE   = 1e-4                # halved from 2e-4 to reduce overfitting
NUM_EPOCHS      = 5                   # more headroom; rely on early stopping
WARMUP_RATIO    = 0.05                # slightly longer warmup for stability
LR_SCHEDULER    = "cosine"

# ── Early stopping ──────────────────────────────────────────
PATIENCE        = 2                   # stop if val_loss doesn't improve for 2 epochs

# ── I/O ──────────────────────────────────────────────────────
CHECKPOINT_DIR  = "checkpoints/latest"
METRICS_DIR     = "metrics"
LOG_STEPS       = 5

# ── Splits ───────────────────────────────────────────────────
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
RANDOM_SEED = 42
