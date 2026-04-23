# ============================================================
# training_config.py
# Central control panel — edit ONLY this file to tune training
# ============================================================

# ── Thermal / Cool-down ─────────────────────────────────────
BATCHES_BEFORE_COOLDOWN   = 2      # pause after this many gradient-accumulation steps
COOLDOWN_SECONDS          = 30      # seconds to cool GPUs between bursts

# ── Batch / Memory ──────────────────────────────────────────
PER_DEVICE_TRAIN_BATCH_SIZE    = 4  # videos per GPU per mini-step
GRADIENT_ACCUMULATION_STEPS    = 4  # effective batch = 2 * 2 GPUs * 4 = 32

# ── Model ────────────────────────────────────────────────────
MODEL_NAME = "Qwen/Qwen2.5-VL-7B-Instruct"

# ── Data paths (relative to Fine_Tune/) ─────────────────────
CAPTIONS_DIR =  "captions"
VIDEOS_DIR   = "/home/cvl/Downloads/Zohaib/archive/AQA_data/workout_ori"
VALID_CAPTIONS_INDEX = "data/valid_captions.json"   # built by scripts/build_index.py

# ── Sampling ─────────────────────────────────────────────────
FPS          = 1                      # ← was 2
MAX_FRAMES   = 8                      # ← was 4 but was unused; now enforce it
MAX_PIXELS   = 224 * 224              # ← was 360*420 = 151200, now 50176 (3x 

# ── LoRA / QLoRA ─────────────────────────────────────────────
LORA_R          = 64
LORA_ALPHA      = 128
LORA_DROPOUT    = 0.05

# ── Optimiser ────────────────────────────────────────────────
LEARNING_RATE   = 2e-4
NUM_EPOCHS      = 3
WARMUP_RATIO    = 0.03
LR_SCHEDULER    = "cosine"

# ── I/O ──────────────────────────────────────────────────────
CHECKPOINT_DIR  = "checkpoints/latest"   # overwritten every epoch
METRICS_DIR     = "metrics"
LOG_STEPS       = 5

# ── Splits ───────────────────────────────────────────────────
TRAIN_RATIO = 0.80
VAL_RATIO   = 0.10
TEST_RATIO  = 0.10
RANDOM_SEED = 42
