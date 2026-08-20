#!/usr/bin/env python3
"""
app.py — Gradio frontend for exercise feedback generation

Run:
    python app.py
    python app.py --share
    python app.py --base-only
    python app.py --port 8080
"""

import argparse
import os
from pathlib import Path

# Fix for proxy issues with Gradio
os.environ["NO_PROXY"] = "localhost,127.0.0.1,0.0.0.0,::1"
os.environ["no_proxy"] = "localhost,127.0.0.1,0.0.0.0,::1"

# Force decord again since we monkey-patched qwen-vl-utils to strip the problematic 'file:///' prefix on Windows
os.environ["FORCE_QWENVL_VIDEO_READER"] = "decord"

import gradio as gr
import torch
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from config.training_config import MODEL_NAME, MAX_FRAMES, MAX_PIXELS, FPS, CHECKPOINT_DIR
from data.dataset import INSTRUCTION

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if torch.cuda.is_available() else torch.float32

model = None
processor = None

CSS = """
@import url('https://api.fontshare.com/v2/css?f[]=satoshi@400,500,700&display=swap');

body, .gradio-container {
  font-family: 'Satoshi', 'Inter', system-ui, sans-serif !important;
  background: #111010 !important;
  color: #e5e3de !important;
}

.gradio-container {
  max-width: 980px !important;
  margin: 0 auto !important;
  padding: 2rem 1.5rem !important;
}

.app-hdr { margin-bottom: 2rem; }
.app-hdr h1 {
  font-size: clamp(1.4rem, 2.5vw, 2rem);
  font-weight: 700;
  letter-spacing: -0.025em;
  line-height: 1.1;
  color: #e5e3de;
}
.app-hdr p {
  margin-top: .45rem;
  font-size: .9rem;
  color: #7a7876;
  max-width: 56ch;
}

.panel {
  background: #181715 !important;
  border: 1px solid rgba(255,255,255,.07) !important;
  border-radius: 14px !important;
  padding: 1.4rem !important;
  box-shadow: 0 6px 24px rgba(0,0,0,.45) !important;
}

.sec-label {
  font-size: .72rem;
  font-weight: 600;
  letter-spacing: .07em;
  text-transform: uppercase;
  color: #6a6866;
  margin-bottom: .6rem;
}

.upload-wrap { border-radius: 10px !important; overflow: hidden !important; }

.btn-go {
  background: #4f98a3 !important;
  color: #fff !important;
  border: none !important;
  border-radius: 8px !important;
  font-size: .9375rem !important;
  font-weight: 600 !important;
  padding: .7rem 1.4rem !important;
  width: 100% !important;
  margin-top: .9rem !important;
  cursor: pointer !important;
  transition: background 160ms ease !important;
  letter-spacing: .01em !important;
}
.btn-go:hover { background: #61adb8 !important; }
.btn-go:active { background: #3d828c !important; }

.verdict { margin-bottom: .85rem; min-height: 28px; }
.badge {
  display: inline-flex; align-items: center; gap: .3rem;
  font-size: .75rem; font-weight: 700;
  padding: .22rem .7rem;
  border-radius: 9999px;
  letter-spacing: .06em;
  text-transform: uppercase;
}
.badge-good { background: rgba(109,170,69,.14); color: #6daa45; }
.badge-bad  { background: rgba(209,99,144,.14); color: #d16390; }

.feedback textarea {
  background: #1c1b18 !important;
  border: 1px solid rgba(255,255,255,.07) !important;
  border-radius: 10px !important;
  color: #e5e3de !important;
  font-size: .9375rem !important;
  line-height: 1.75 !important;
  padding: 1rem 1.1rem !important;
  min-height: 160px !important;
  resize: vertical !important;
  font-family: inherit !important;
}

.app-footer {
  text-align: center;
  color: #4a4947;
  font-size: .78rem;
  margin-top: 2rem;
}

.upload-wrap label { font-size: .78rem !important; color: #6a6866 !important; }
"""


def build_model(use_checkpoint: bool = True):
    print(f"\n  Loading base model on {DEVICE} …")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=DTYPE,
        device_map=DEVICE,
    )
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model.eval()

    if use_checkpoint:
        ckpt = Path(CHECKPOINT_DIR)
        has_adapter = (ckpt / "adapter_model.safetensors").exists() or (ckpt / "adapter_config.json").exists()
        if has_adapter:
            print(f"  Merging LoRA adapter from {ckpt} …")
            model = PeftModel.from_pretrained(model, str(ckpt))
            model = model.merge_and_unload()
            print("  LoRA merged.")
        else:
            print(f"  No adapter found at {ckpt}, using base model.")

    print("  Ready.\n")
    return model, processor


from pathlib import Path

def generate_feedback(video_path: str) -> str:
    global model, processor

    print("  [DEBUG] Starting generate_feedback")
    video_uri = Path(video_path).resolve().as_uri()
    print(f"  [DEBUG] Video URI: {video_uri}")

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_uri,
                    "fps": FPS,
                    "max_pixels": MAX_PIXELS,
                    "min_pixels": min(MAX_PIXELS, 3136),
                },
                {
                    "type": "text",
                    "text": INSTRUCTION,
                },
            ],
        }
    ]

    print("  [DEBUG] Applying chat template...")
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print("  [DEBUG] Processing vision info...")
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)

    if video_kwargs and "fps" in video_kwargs and isinstance(video_kwargs["fps"], list):
        # Qwen2.5-VL processor expects a single float/int for fps, not a list.
        video_kwargs["fps"] = video_kwargs["fps"][0] if video_kwargs["fps"] else 1.0

    print("  [DEBUG] Running processor...")
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    ).to(DEVICE)

    print("  [DEBUG] Entering generation phase...")
    with torch.no_grad():
        if DEVICE.startswith("cuda"):
            with torch.amp.autocast("cuda"):
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    repetition_penalty=1.1,
                )
        else:
            output_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                repetition_penalty=1.1,
            )

    print("  [DEBUG] Decoding generated text...")
    generated = output_ids[:, inputs["input_ids"].shape[1]:]
    result = processor.batch_decode(generated, skip_special_tokens=True)[0].strip()
    print("  [DEBUG] Inference complete.")
    return result


def run_inference(video_file):
    print(f"  [DEBUG] run_inference called with: {video_file}")
    if video_file is None:
        return "Please upload a video first.", gr.update(value="", visible=False)

    try:
        feedback = generate_feedback(video_file)
    except Exception as exc:
        print(f"  [ERROR] Exception in generate_feedback: {exc}")
        return f"Error during inference:\n{exc}", gr.update(value="", visible=False)

    print(f"  [DEBUG] Returning feedback: {len(feedback)} chars")
    lower = feedback.lower()
    first_80 = lower[:80]
    if "bad" in first_80:
        badge = '<span class="badge badge-bad">⚠ Bad Form</span>'
    elif "good" in first_80:
        badge = '<span class="badge badge-good">✓ Good Form</span>'
    else:
        badge = ""

    return feedback, gr.update(value=badge, visible=True)


def build_ui():
    with gr.Blocks() as demo:
        gr.HTML("""
        <div class="app-hdr">
          <h1>Exercise Feedback</h1>
          <p>Upload a workout video and receive professional biomechanics feedback from your fine-tuned Qwen2.5-VL model.</p>
        </div>
        """)

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, elem_classes="panel"):
                gr.HTML('<div class="sec-label">Video Input</div>')
                vid = gr.Video(
                    label="Drop video here or click to upload",
                    sources=["upload"],
                    elem_classes="upload-wrap",
                    height=260,
                )
                btn = gr.Button(
                    "Analyse Exercise →",
                    elem_classes="btn-go",
                    variant="primary",
                )

            with gr.Column(scale=1, elem_classes="panel"):
                gr.HTML('<div class="sec-label">Feedback</div>')
                verdict = gr.HTML(value="", elem_classes="verdict", visible=True)
                fbk = gr.Textbox(
                    show_label=False,
                    placeholder="Feedback will appear here after analysis…",
                    lines=11,
                    max_lines=26,
                    interactive=False,
                    elem_classes="feedback",
                )

        gr.HTML("""
        <div class="app-footer">
          Qwen2.5-VL-7B · Fine-tuned on AQA exercise dataset
        </div>
        """)

        btn.click(
            fn=run_inference,
            inputs=[vid],
            outputs=[fbk, verdict],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-only", action="store_true", help="Use base model without LoRA adapter")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860, help="Port to run the app on")
    args = parser.parse_args()

    model, processor = build_model(use_checkpoint=not args.base_only)
    demo = build_ui()
    demo.queue()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        css=CSS,
        theme=gr.themes.Base(),
        show_error=True,
    )