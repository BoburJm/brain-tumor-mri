"""Gradio application: brain tumor classification of one MRI slice, with Grad-CAM (research demo).

    python app/app.py                      # http://127.0.0.1:7860
    python app/app.py --cpu                # force CPU
    python app/app.py --ckpt-dir D:/ckpt   # checkpoints elsewhere
    python app/app.py --share              # temporary public Gradio link

All logic is in app/predictor.py (preprocessing, models and Grad-CAM are imported from src/).
"""
import argparse
import sys
import time
from pathlib import Path

import gradio as gr
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.predictor import (DEFAULT_CKPT_DIR, DEFAULT_MODEL, RUNS, CheckpointError, InputError,  # noqa: E402
                           Predictor, model_card)
from src.models import DISPLAY  # noqa: E402

DISCLAIMER = ("**Research demo - not a medical device, not for diagnosis.** The models know only four "
              "classes (glioma, meningioma, pituitary tumor, no tumor) and return one of them for "
              "*any* image, including images that are not brain MRI.")
CHOICES = [(DISPLAY[m] + (" (default: best accuracy/speed trade-off)" if m == DEFAULT_MODEL else ""), m)
           for m in RUNS]
EMPTY = (None, None, None, None)


def card_markdown():
    rows = model_card()
    lines = ["| Model | Checkpoint | Test macro-F1 (3 seeds, mean ± sd) | Parameters | CPU latency, batch 1 |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | `{r['run']}` | {r['test_macro_f1_mean']:.3f} ± {r['test_macro_f1_sd']:.3f} "
                     f"| {r['params_m']:.1f} M | {r['cpu_ms']:.0f} ms |")
    lines.append("\nTrained on 1,973 de-duplicated images of the *Brain Tumor Classification (MRI)* dataset "
                 "(Bhuvaji et al., 2020) with a leakage-free split; numbers from `results/summary.json` and "
                 "`results/cost.json` (CPU latency: model forward pass only, measured in Stage 2).")
    return "\n".join(lines)


def example_files():
    """Example images from the user's local copy of the dataset (the dataset is not redistributed):
    the defense cases and the cross-model comparison images of the Grad-CAM analysis (test subset)."""
    f = ROOT / "results" / "gradcam" / "cases.csv"
    if not f.exists():
        return []
    cases = pd.read_csv(f)
    cases = cases[cases.figure.isin(["defense_cases.png", "gradcam_compare.png"])]
    paths = [ROOT / "data" / "raw" / p for p in dict.fromkeys(cases.path)]
    return [str(p) for p in paths if p.is_file()]


def build(predictor):
    def run(file, name):
        path = file if isinstance(file, (str, type(None))) else getattr(file, "name", None)
        try:
            r = predictor.predict(path, name or DEFAULT_MODEL)
        except (InputError, CheckpointError) as e:
            return (*EMPTY, f"### ⚠ {e}")
        except Exception as e:                                       # never crash the interface
            return (*EMPTY, f"### ⚠ Unexpected error: {type(e).__name__}: {e}")
        md = [f"## {r['predicted']} - {r['confidence']:.1%}",
              f"Model **{DISPLAY[r['model']]}** (`{r['run']}`) on **{r['device']}** - "
              f"{r['latency_ms']:.0f} ms (preprocessing + prediction + Grad-CAM).",
              f"Grad-CAM mass inside the head: {r['head_share']:.0%}, in the 10 % border frame: "
              f"{r['border_share']:.0%}."]
        md += [f"> ⚠ {w}" for w in r["warnings"]]
        return r["input"], r["preprocessed"], r["overlay"], r["probabilities"], "\n\n".join(md)

    with gr.Blocks(title="Brain tumor MRI classification") as demo:
        gr.Markdown("# Brain tumor classification from one MRI slice\n"
                    "Upload a 2-D brain MRI slice, choose a model and press **Predict**. "
                    "The app shows the class probabilities and a Grad-CAM heat map (red = regions that "
                    "increased the score of the predicted class most).\n\n" + DISCLAIMER)
        with gr.Row():
            with gr.Column(scale=1):
                inp = gr.File(label="MRI slice (JPEG, PNG, BMP or TIFF)", type="filepath")
                model = gr.Dropdown(choices=CHOICES, value=DEFAULT_MODEL, label="Model")
                btn = gr.Button("Predict", variant="primary")
                original = gr.Image(label="Uploaded image (greyscale)", type="numpy", interactive=False,
                                    height=240)
            with gr.Column(scale=2):
                status = gr.Markdown("Upload an image or pick an example below.")
                probs = gr.Label(num_top_classes=4, label="Class probabilities")
                with gr.Row():
                    pre = gr.Image(label="Preprocessed input (224 x 224, as in training)",
                                   type="numpy", interactive=False)
                    cam = gr.Image(label="Grad-CAM for the predicted class", type="numpy", interactive=False)
        outputs = [original, pre, cam, probs, status]
        ex = example_files()
        if ex:
            gr.Examples(examples=[[p, DEFAULT_MODEL] for p in ex], inputs=[inp, model], outputs=outputs,
                        fn=run, run_on_click=True, cache_examples=False,
                        label="Examples: test images from your local copy of the dataset (data/raw)")
        else:
            gr.Markdown("*No local dataset found in `data/raw/` - examples are disabled; upload your own image.*")
        with gr.Accordion("About the models", open=False):
            gr.Markdown(card_markdown())
        gr.Markdown(DISCLAIMER)
        btn.click(run, [inp, model], outputs)
        model.change(lambda f, m: run(f, m) if f else (*EMPTY, "Upload an image first."), [inp, model], outputs)
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR), help="folder with <run>.pt checkpoints")
    ap.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is available")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    args = ap.parse_args()

    t0 = time.perf_counter()
    predictor = Predictor(args.ckpt_dir, device="cpu" if args.cpu else None)
    try:
        predictor.load(DEFAULT_MODEL)                    # fail early with a clear message
        print(f"[app] {DISPLAY[DEFAULT_MODEL]} loaded on {predictor.device} "
              f"in {predictor.load_seconds[DEFAULT_MODEL]:.1f} s")
    except CheckpointError as e:
        print(f"[app] WARNING: {e}")
    demo = build(predictor)
    print(f"[app] ready after {time.perf_counter() - t0:.1f} s")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
