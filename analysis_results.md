# 🔬 Root-Cause Analysis: Why Your Model Always Says "Good Form"

After a deep audit of every component in your pipeline — data, labels, dataset, collator, training loop, model setup, and inference app — I've identified **5 critical issues**, ranked by severity. Together, they explain exactly why your fine-tuned Qwen 2.5 VL 7B always infers "good" regardless of input.

---

## 🚨 Bug #1 (CRITICAL): Training ↔ Inference Prompt Mismatch

> [!CAUTION]
> The prompt used during training is **completely different** from the prompt used during inference. This alone can explain most of the bad behavior.

### Training prompt ([dataset.py:L25-29](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/data/dataset.py#L25-L29)):
```
Watch this exercise video carefully. Analyze the athlete's form and 
provide detailed biomechanical feedback: what is being done correctly, 
what errors are present, and how to improve technique.
```

### Inference prompt ([app.py:L186-191](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/app.py#L186-L191)):
```
You are an expert exercise coach. Watch this exercise video carefully 
and provide detailed professional feedback. First analyze all the frames 
and Start by stating whether the form is GOOD or BAD, overall. You must 
be very critical. If there's something bad then you should specify 
exactly what's bad. Then explain your reasoning with specific 
biomechanical observations. Finish with concrete, actionable improvement 
tips the athlete can apply immediately.
```

### Why this is devastating:

LoRA fine-tuning teaches the model a **very narrow input→output mapping**. The model learned:

> *"When I see [training prompt] + video → output the caption"*

But at inference time, you're giving it a **completely different instruction** it was never fine-tuned on. The model falls back to the **base Qwen 2.5 VL behavior** — which is a general-purpose VLM that tends to be polite, non-critical, and defaults to positive assessments. Your LoRA adapter is essentially **not activating** for this out-of-distribution prompt.

### Fix:
Use the **exact same instruction** at inference as you used during training:
```python
# In app.py, replace the inference prompt with:
INSTRUCTION = (
    "Watch this exercise video carefully. Analyze the athlete's form and "
    "provide detailed biomechanical feedback: what is being done correctly, "
    "what errors are present, and how to improve technique."
)
```

---

## 🚨 Bug #2 (CRITICAL): Collator Does NOT Mask User-Turn Labels — Model Is NOT Learning From Video

> [!CAUTION]
> Your collator naively clones `input_ids` as `labels` without masking the **user turn** (instruction + video tokens). The model is being trained to predict the user's prompt text, not just the assistant's response.

In [collator.py:L47-58](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/data/collator.py#L47-L58):
```python
labels = inputs["input_ids"].clone()
# Only masks padding and vision placeholder tokens
labels[labels == pad_id] = -100
for vid in _VISION_IDS:
    labels = labels.masked_fill(labels == vid, -100)
labels[labels >= self.lm_head_size] = -100
```

### What's wrong:

The standard approach for instruction-tuning is to **mask the entire user turn** (set labels to -100) and only compute loss on the **assistant turn**. Your collator:

1. ✅ Masks padding tokens
2. ✅ Masks vision placeholder token IDs  
3. ❌ **Does NOT mask the user instruction text tokens** (the prompt words like "Watch", "this", "exercise", etc.)
4. ❌ **Does NOT mask the system/chat template tokens**

This means the loss is computed over the **entire sequence** — the model is wasting gradient capacity learning to predict the user's prompt (which is identical for every sample) rather than focusing on learning the discriminative mapping from video→feedback. The effective gradient signal for the **exercise assessment** is diluted by a factor of ~2-3x.

### Why this makes it biased toward "good":

Because the user prompt tokens are **identical** across every training sample, the model gets a strong, easy-to-learn signal from predicting those tokens. The actual discriminative signal — the difference between a "good" and "bad" assistant response — gets drowned out. The model converges to produce **fluent, generic-sounding** outputs, and because the base Qwen model has a positive-politeness prior, the output skews "good".

### Fix:
```python
# In collator.py, properly mask the user turn:
labels = inputs["input_ids"].clone()

# Find where assistant turn starts (after the last <|im_start|>assistant\n)
# and only keep labels for the assistant response
assistant_token_id = self.processor.tokenizer.encode("<|im_start|>assistant", add_special_tokens=False)
# ... mask everything before the assistant turn with -100
```

---

## 🚨 Bug #3 (SEVERE): 160×160 MAX_PIXELS Destroys Visual Information

> [!WARNING]
> Your `MAX_PIXELS = 160 * 160 = 25,600` is so aggressively low that the model literally **cannot see** biomechanical details in the video frames.

In [training_config.py:L25](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/config/training_config.py#L25):
```python
MAX_PIXELS = 160 * 160   # = 25,600 pixels per frame
```

### The math:
- 160×160 = 25,600 total pixels  
- A human body in a gym video at 160×160 resolution is maybe **80×40 pixels** — essentially a blurry blob
- Joint angles, elbow positions, spine curvature, foot placement — all the biomechanical details the model needs to distinguish "good" from "bad" — are **irrecoverably lost**
- Qwen 2.5 VL's vision encoder was pre-trained on much higher resolutions; at 160×160, you're outside its effective operating range

### Visual intuition:
At 160×160, distinguishing between "elbows flared at 90° (bad)" vs "elbows at 45° (good)" during a bench press is **physically impossible** — the difference is ~5-10 pixels in a downscaled frame.

### Why this causes "always good":
When the model can't extract meaningful visual features, it has no discriminative signal to learn from. It falls back to **language-model priors** and **statistical patterns in the caption text**. Since the base model is trained to be helpful and positive, and since there's no contradicting visual evidence, it defaults to "good".

### Fix:
```python
# Increase to at least 336×336 (the minimum for meaningful visual analysis)
MAX_PIXELS = 336 * 336   # = 112,896
# Ideally:
MAX_PIXELS = 480 * 480   # = 230,400
```

> [!NOTE]
> You may need to reduce `MAX_FRAMES` or batch size to compensate for increased VRAM usage.

---

## ⚠️ Bug #4 (MODERATE): Training vs Inference Video Processing Path Mismatch

There's also a mismatch in how videos are fed to the model during training vs inference:

| Aspect | Training ([dataset.py](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/data/dataset.py)) | Inference ([app.py](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/app.py)) |
|--------|----------|-----------|
| Video loading | decord → manual frame sampling → `_sample_frames()` | `process_vision_info()` via qwen_vl_utils (uses its own reader) |
| Frame sampling | Uniform indices, `MAX_FRAMES=24` | FPS-based via qwen_vl_utils, potentially different frame count |
| `max_pixels` | `360 * 420 = 151,200` (hardcoded in dataset.py L119) | `160 * 160 = 25,600` (from config) |
| Frame preprocessing | Manual `/255.0` normalization + augmentation | Processor's built-in normalization |

Notice a subtle additional issue: the **training dataset** uses `max_pixels: 360 * 420 = 151,200` hardcoded in [dataset.py:L119](file:///c:/Users/Zohaib/Dummy/Finetuning-VLM/data/dataset.py#L119), while the inference uses `MAX_PIXELS = 160 * 160 = 25,600` from the config. The model was trained on one resolution distribution but tested on a drastically different one.

---

## ⚠️ Bug #5 (MODERATE): Overfitting Evidence — Train Loss Dropping, Val Loss Rising

Your training metrics show **textbook overfitting**:

| Epoch | Train Loss | Val Loss | Val "Accuracy" |
|-------|-----------|----------|----------------|
| 1 | 0.8967 | 0.5972 | 0.940 |
| 2 | 0.4064 | 0.5326 | 0.947 |
| 3 | **0.1738** | **0.6030** | 0.940 |

- Train loss dropped **5.2×** (0.90 → 0.17)
- Val loss **increased from epoch 2→3** (0.53 → 0.60)
- The "val_accuracy" metric is a **fake proxy** (`1 - min(loss/10, 1)`) — it's not measuring actual classification accuracy

> [!NOTE]
> The val loss U-curve (down then up) is a classic overfitting signal. Combined with Bug #3 (destroyed visual features), the model is memorizing **text patterns** in the captions rather than learning to actually analyze video content.

---

## Summary: The Cascade of Failure

```mermaid
graph TD
    A["160×160 pixels<br/>Visual features destroyed"] --> D["Model cannot distinguish<br/>good vs bad from video"]
    B["Collator doesn't mask user turn<br/>Loss diluted on prompt tokens"] --> D
    D --> E["Model memorizes text patterns<br/>instead of visual analysis"]
    E --> F["Overfitting to text patterns<br/>val_loss rises at epoch 3"]
    F --> G["At inference: different prompt<br/>LoRA doesn't activate properly"]
    G --> H["Falls back to base model<br/>positive/polite prior"]
    H --> I["Always outputs 'GOOD FORM'"]
```

The model **never actually learned to see** good vs bad form. It memorized text patterns during training (with diluted gradients), then at inference, even that memorized pattern doesn't activate because the prompt is different.

---

## 🛠️ Recommended Fixes (Priority Order)

### 1. Fix the prompt — use the SAME instruction for training and inference
```python
# In app.py, import and use the training instruction:
from data.dataset import INSTRUCTION
# Use INSTRUCTION in generate_feedback() instead of the current inference prompt
```

### 2. Fix the collator — properly mask user turns
Only compute loss on the **assistant response tokens**. Mask everything before `<|im_start|>assistant\n` with `-100`.

### 3. Increase resolution to at least 336×336
```python
MAX_PIXELS = 336 * 336  # or higher
```
Reduce `MAX_FRAMES` to 12-16 if needed for VRAM.

### 4. Add early stopping based on val_loss
Stop training at epoch 2 (where val_loss was minimum). Or implement proper early stopping.

### 5. Match video processing pipelines
Either use `process_vision_info()` in training too, or use the manual decord pipeline in inference — don't mix them.
