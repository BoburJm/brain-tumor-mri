"""Gradio application: brain tumor classification of one MRI slice, with Grad-CAM (research demo).

    python app/app.py                      # http://127.0.0.1:7860
    python app/app.py --open               # ... and open it in the browser
    python app/app.py --cpu                # force CPU
    python app/app.py --ckpt-dir D:/ckpt   # checkpoints elsewhere
    python app/app.py --share              # temporary public Gradio link

On Windows, double-click run_app.bat in the repository root.
All logic is in app/predictor.py (preprocessing, models and Grad-CAM are imported from src/);
this file only builds the interface. Its look (notebook paper, sticky notes, polaroids) uses local fonts only,
so it also works offline.
"""
import argparse
import html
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

REPO = "https://github.com/BoburJm/brain-tumor-mri"
CLASS_COLOURS = {"Glioma": "#2a78d6", "Meningioma": "#eb6834", "Pituitary": "#1baf7a", "No tumor": "#eda100"}
CHOICES = [(DISPLAY[m] + (" (default)" if m == DEFAULT_MODEL else ""), m)
           for m in RUNS]

# ---- look ---------------------------------------------------------------------------------------------
CSS = """
:root {
  --paper: #fffbf0; --grid: #e4edf7; --margin: #f7c4c4; --ink: #1f2937; --ink2: #4b5563;
  --pen: #1d4ed8; --red: #e11d48; --tape: rgba(241, 227, 196, .88);
  --hand: "Segoe Print", "Ink Free", "Bradley Hand", "Comic Sans MS", cursive;
  --title: "Segoe UI Black", "Arial Black", "Segoe UI", system-ui, sans-serif;
}
body, gradio-app, .gradio-container {
  background-color: var(--paper) !important;
}
.gradio-container {
  background-image: linear-gradient(var(--grid) 1px, transparent 1px),
                    linear-gradient(90deg, var(--grid) 1px, transparent 1px) !important;
  background-size: 28px 28px !important;
  max-width: 1240px !important; margin: 0 auto !important; position: relative;
}
.gradio-container::before {               /* red margin line of a notebook page */
  content: ""; position: absolute; top: 0; bottom: 0; left: 26px; width: 2px; background: var(--margin);
  pointer-events: none;
}
.hand { font-family: var(--hand) !important; }

/* header */
.hero { position: relative; padding: 18px 8px 4px 46px; }
.hero .kicker { display: inline-block; background: #ec4899; color: #fff; font-weight: 600; font-size: 13px;
  padding: 4px 14px; border-radius: 999px; transform: rotate(-1.5deg); }
.hero h1 { font-family: var(--title); font-size: 40px; line-height: 1.05; color: var(--ink); margin: 14px 0 6px; }
.hero .hl { background: linear-gradient(transparent 52%, rgba(255, 228, 92, .85) 52%, rgba(255, 228, 92, .85) 92%,
  transparent 92%); padding: 0 6px; }
.hero .sub { font-family: var(--hand); color: var(--pen); font-size: 18px; margin: 6px 0 12px; transform: rotate(-.6deg); }
.chips span { display: inline-block; color: #fff; font-weight: 600; font-size: 13px; padding: 4px 13px;
  border-radius: 999px; margin: 0 6px 6px 0; box-shadow: 0 2px 4px rgba(0,0,0,.15); }
.chips span:nth-child(odd) { transform: rotate(-2deg); } .chips span:nth-child(even) { transform: rotate(2deg); }
.star { position: absolute; font-size: 22px; pointer-events: none; }

/* sticky notes */
.sticky { font-family: var(--hand); color: var(--ink); padding: 14px 18px; box-shadow: 2px 5px 10px rgba(0,0,0,.18);
  position: relative; line-height: 1.45; font-size: 15px; }
.sticky b { font-family: "Segoe UI Semibold", "Segoe UI", sans-serif; }
.sticky.yellow { background: #ffe066; transform: rotate(1.2deg); }
.sticky.pink { background: #ffc2d1; transform: rotate(-1deg); }
.sticky.blue { background: #bde0fe; transform: rotate(.8deg); }
.sticky.green { background: #c7f9cc; transform: rotate(-.8deg); }
.sticky::before { content: ""; position: absolute; top: -11px; left: 50%; width: 92px; height: 24px;
  background: var(--tape); transform: translateX(-50%) rotate(-3deg); }

/* cards (white sheets taped to the page) */
.paper-card { background: #fff !important; border: 1px solid #e5e7eb !important; border-radius: 3px !important;
  box-shadow: 0 6px 16px rgba(0,0,0,.12) !important; padding: 18px 16px 14px !important; position: relative;
  overflow: visible !important; }
.paper-card::before { content: ""; position: absolute; top: -12px; left: 50%; width: 120px; height: 26px; z-index: 5;
  background: var(--tape); transform: translateX(-50%) rotate(-4deg); }
.paper-card.tilt-r { transform: rotate(.35deg); } .paper-card.tilt-l { transform: rotate(-.35deg); }
.step { font-family: var(--hand); color: var(--pen); font-size: 17px; margin: 2px 0 -2px; }
.step .n { display: inline-block; width: 26px; height: 26px; line-height: 26px; text-align: center; border-radius: 50%;
  color: #fff; font-family: var(--title); font-size: 14px; margin-right: 6px; }

/* the big button */
.gradio-container button.big-btn {
  font-family: var(--title) !important; font-size: 21px !important; letter-spacing: .5px;
  background: #ec4899 !important; color: #fff !important; border: 2.5px solid var(--ink) !important;
  border-radius: 255px 15px 225px 15px / 15px 225px 15px 255px !important;
  box-shadow: 3px 4px 0 var(--ink) !important; transition: transform .12s, box-shadow .12s; min-height: 54px;
}
.gradio-container button.big-btn:hover { transform: translate(-1px, -2px) rotate(-1deg);
  box-shadow: 5px 7px 0 var(--ink) !important; background: #db2777 !important; }
.gradio-container button.big-btn:active { transform: translate(2px, 3px); box-shadow: 1px 1px 0 var(--ink) !important; }

/* polaroids around the images */
.polaroid { background: #fff !important; padding: 10px 10px 4px !important; border: 1px solid #e5e7eb !important;
  box-shadow: 0 6px 14px rgba(0,0,0,.16) !important; border-radius: 2px !important; }
.polaroid.rot-l { transform: rotate(-1.2deg); } .polaroid.rot-r { transform: rotate(1.2deg); }
.polaroid [data-testid="block-label"], .paper-card [data-testid="block-label"] {
  font-family: var(--hand) !important; font-size: 13px !important; color: var(--ink) !important;
  background: rgba(255, 228, 92, .9) !important; border: none !important; }

/* result */
.result { border: 3px solid var(--c, var(--ink)); border-radius: 18px 6px 20px 8px / 8px 20px 6px 18px;
  padding: 14px 20px; background: #fff; box-shadow: 4px 5px 0 var(--c, var(--ink)); transform: rotate(-.6deg); }
.result .kick { font-family: var(--hand); color: var(--ink2); font-size: 16px; }
.result .cls { font-family: var(--title); font-size: 40px; line-height: 1.1; color: var(--c, var(--ink)); }
.result .conf { font-family: var(--hand); font-size: 20px; color: var(--ink); }
.result .meta { font-size: 13px; color: var(--ink2); margin-top: 6px; }
.result.empty { --c: #9ca3af; border-style: dashed; box-shadow: none; transform: rotate(.4deg); }
.result.empty .cls { font-size: 22px; color: var(--ink2); font-family: var(--hand); }
.result.error { --c: var(--red); }
.result.error .cls { font-size: 20px; font-family: "Segoe UI Semibold", "Segoe UI", sans-serif; color: var(--red); }
.warn { font-family: var(--hand); color: #b45309; font-size: 14px; margin-top: 8px; }

/* probability bars */
.probs { padding: 6px 2px 2px; }
.probs .title { font-family: var(--hand); color: var(--pen); font-size: 16px; margin-bottom: 6px; }
.prow { display: grid; grid-template-columns: 120px 1fr 62px; align-items: center; gap: 10px; margin: 7px 0; }
.prow .name { font-weight: 600; color: var(--ink); font-size: 14px; }
.prow .name i { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 7px;
  background: var(--c); vertical-align: middle; }
.prow .track { background: #eceef2; border-radius: 6px; height: 18px; overflow: hidden; }
.prow .bar { background: var(--c); height: 100%; border-radius: 6px; min-width: 2px; }
.prow .val { font-weight: 600; color: var(--ink); font-size: 14px; text-align: right; }
.prow.top .name { box-shadow: inset 0 -8px 0 rgba(255, 228, 92, .85); }
.prow.top .val::after { content: " ←"; font-family: var(--hand); color: var(--red); }

/* heat map legend */
.legend { height: 12px; border-radius: 6px; margin: 8px 0 2px;
  background: linear-gradient(90deg, #00007f, #0000ff, #00ffff, #ffff00, #ff0000, #7f0000); }
.legend-labels { display: flex; justify-content: space-between; font-size: 13px; }

.footer { text-align: center; font-family: var(--hand); color: var(--ink2); font-size: 14px; padding: 16px 0 6px; }
.footer a { color: var(--pen); }
.ex-title { font-family: var(--hand); color: var(--pen); font-size: 17px; padding-left: 6px; }
footer { display: none !important; }
#examples { background: transparent !important; }
#examples table, #examples td, #examples th, #examples tr { background: transparent !important; border-color: #e5d9b6 !important; }
#examples td, #examples button { font-family: var(--hand) !important; font-size: 15px !important; color: var(--ink) !important; }
#examples tr:hover td { background: rgba(255, 228, 92, .55) !important; cursor: pointer; }
.models-card { margin-top: 8px; }
.models-card table { font-size: 13px !important; }
.models-card td:first-child { white-space: nowrap; }
.emo { font-family: "Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji", sans-serif !important; font-style: normal; }
"""

# Gradio follows the system dark mode; this page is drawn as paper, so it always uses the light theme.
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

THEME = gr.themes.Base(primary_hue="pink", neutral_hue="gray",
                       font=[gr.themes.Font("Segoe UI"), "system-ui", "sans-serif"]).set(
    body_background_fill="#fffbf0", block_border_width="0px", block_shadow="none",
    block_background_fill="transparent", block_label_background_fill="#ffe45c",
    background_fill_secondary="#fffdf7", input_background_fill="#ffffff", input_border_color="#d6cfbd",
    input_border_width="1.5px")


# ---- small HTML pieces ------------------------------------------------------------------------------------
def header_html():
    chips = "".join(f'<span style="background:{c}">{n}</span>' for n, c in CLASS_COLOURS.items())
    return f"""
<div class="hero">
  <span class="kicker">TUIT · course project · Stage 3 🎓</span>
  <h1>Brain tumor <span style="white-space:nowrap"><span class="hl">MRI classifier</span> 🧠</span></h1>
  <div class="sub">upload one brain MRI slice → the network guesses the tumor type and shows where it looked 👀</div>
  <div class="chips">{chips}</div>
  <span class="star" style="right:40px;top:18px;color:#f59e0b;transform:rotate(12deg)">★</span>
  <span class="star" style="right:120px;top:70px;color:#ec4899;font-size:16px">★</span>
  <span class="star" style="right:70px;top:118px;color:#10b981;font-size:18px;transform:rotate(-10deg)">★</span>
</div>"""


def how_to_html():
    return """
<div class="sticky yellow">
  <b>How to use it ✏️</b><br>
  1. upload an MRI slice (or pick an example at the bottom)<br>
  2. choose a model<br>
  3. press the pink button 👇 … that's it!
</div>"""


def disclaimer_html():
    return """
<div class="sticky pink">
  <b>⚠️ Research demo — not a medical device, not for diagnosis.</b><br>
  The models know only four classes (glioma, meningioma, pituitary tumor, no tumor) and return one of them
  for <i>any</i> image, even if it is not a brain MRI.
</div>"""


def heatmap_note_html():
    return """
<div class="sticky blue">
  <b>How to read the heat map 🔥</b><br>
  red = the regions that pushed the predicted class up the most, blue = regions the model ignored.
  <div class="legend"></div>
  <div class="legend-labels"><span>ignored</span><span>important</span></div>
</div>"""


def step_html(n, text, colour):
    return f'<div class="step"><span class="n" style="background:{colour}">{n}</span>{text}</div>'


def result_html(r):
    c = CLASS_COLOURS.get(r["predicted"], "#1f2937")
    warns = "".join(f'<div class="warn">⚠️ {html.escape(str(w))}</div>' for w in r["warnings"])
    return f"""
<div class="result" style="--c:{c}">
  <div class="kick">the model thinks it's…</div>
  <div class="cls">{html.escape(r['predicted'])}</div>
  <div class="conf">{r['confidence']:.1%} sure</div>
  <div class="meta">{DISPLAY[r['model']]} (<code>{r['run']}</code>) on {r['device']} · {r['latency_ms']:.0f} ms
    (preprocessing + prediction + Grad-CAM) · heat map: {r['head_share']:.0%} inside the head,
    {r['border_share']:.0%} in the 10% border frame</div>
  {warns}
</div>"""


def message_html(text, kind="empty"):
    kick = "oops…" if kind == "error" else "waiting for an image…"
    return (f'<div class="result {kind}"><div class="kick">{kick}</div>'
            f'<div class="cls">{html.escape(text)}</div></div>')


def probs_html(probabilities=None):
    if not probabilities:
        return '<div class="probs"><div class="title">class probabilities will appear here 📊</div></div>'
    top = max(probabilities, key=probabilities.get)
    rows = []
    for name, p in sorted(probabilities.items(), key=lambda kv: -kv[1]):
        c = CLASS_COLOURS.get(name, "#6b7280")
        rows.append(f'<div class="prow{" top" if name == top else ""}" style="--c:{c}">'
                    f'<div class="name"><i></i>{html.escape(name)}</div>'
                    f'<div class="track"><div class="bar" style="width:{100 * p:.1f}%"></div></div>'
                    f'<div class="val">{p:.1%}</div></div>')
    return '<div class="probs"><div class="title">class probabilities 📊</div>' + "".join(rows) + "</div>"


def card_markdown():
    rows = model_card()
    lines = ["| Model | Test macro-F1 (mean ± sd, 3 seeds) | Params | CPU, batch 1 |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['test_macro_f1_mean']:.3f} ± {r['test_macro_f1_sd']:.3f} "
                     f"| {r['params_m']:.1f} M | {r['cpu_ms']:.0f} ms |")
    by = {r["model"]: r for r in rows}
    eff, vit = by.get("EfficientNet-B0"), by.get("ViT-B/16")
    if eff and vit:
        lines.append(f"\n**Why EfficientNet-B0 is the default:** its test macro-F1 ({eff['test_macro_f1_mean']:.3f}) "
                     f"is close to the best one (ViT-B/16, {vit['test_macro_f1_mean']:.3f}; the gap is inside the "
                     f"95% confidence intervals), but it is {vit['cpu_ms'] / eff['cpu_ms']:.0f}× faster on a CPU and "
                     f"has {vit['params_m'] / eff['params_m']:.0f}× fewer parameters. Its Grad-CAM maps also lie on "
                     f"the head, while the ViT maps are not interpretable (final report, Section 9).")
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


# ---- interface --------------------------------------------------------------------------------------------
def build(predictor):
    empty = (None, None, None, probs_html())

    def run(file, name):
        path = file if isinstance(file, (str, type(None))) else getattr(file, "name", None)
        try:
            r = predictor.predict(path, name or DEFAULT_MODEL)
        except (InputError, CheckpointError) as e:
            return (*empty, message_html(str(e), "error"))
        except Exception as e:                                       # never crash the interface
            return (*empty, message_html(f"Unexpected error: {type(e).__name__}: {e}", "error"))
        return r["input"], r["preprocessed"], r["overlay"], probs_html(r["probabilities"]), result_html(r)

    def on_model_change(f, m):
        return run(f, m) if f else (*empty, message_html("👈 upload an image or pick an example below"))

    with gr.Blocks(title="Brain tumor MRI classifier") as demo:
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, min_width=420):
                gr.HTML(header_html())
            with gr.Column(scale=2, min_width=300):
                gr.HTML(how_to_html())
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=330, elem_classes=["paper-card", "tilt-l"]):
                gr.HTML(step_html(1, "choose an MRI slice", "#2a78d6"))
                inp = gr.File(label="MRI slice (JPEG, PNG, BMP or TIFF)", type="filepath")
                gr.HTML(step_html(2, "pick a model", "#8b5cf6"))
                model = gr.Dropdown(choices=CHOICES, value=DEFAULT_MODEL, label="Model", show_label=False)
                gr.HTML(step_html(3, "and press it!", "#ec4899"))
                btn = gr.Button("🔍 Predict!", elem_classes=["big-btn"])
                original = gr.Image(label="your image (greyscale)", type="numpy", interactive=False, height=230,
                                    elem_classes=["polaroid", "rot-l"])
            with gr.Column(scale=2, min_width=420, elem_classes=["paper-card", "tilt-r"]):
                status = gr.HTML(message_html("👈 upload an image or pick an example below"))
                probs = gr.HTML(probs_html())
                with gr.Row():
                    pre = gr.Image(label="what the network sees (224²)", type="numpy",
                                   interactive=False, elem_classes=["polaroid", "rot-l"])
                    cam = gr.Image(label="where it looked (Grad-CAM)", type="numpy", interactive=False,
                                   elem_classes=["polaroid", "rot-r"])
                gr.HTML(heatmap_note_html())
        outputs = [original, pre, cam, probs, status]
        ex = example_files()
        if ex:
            gr.HTML('<div class="ex-title">no MRI at hand? click one of these test images 👇 '
                    '(from your local copy of the dataset, data/raw)</div>')
            gr.Examples(examples=[[p] for p in ex], inputs=[inp], cache_examples=False,
                        label="test images (click a file name)", elem_id="examples")
        else:
            gr.HTML('<div class="ex-title">no local dataset found in data/raw/ — examples are off, '
                    'upload your own image 🙂</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, elem_classes=["paper-card", "models-card"]):
                with gr.Accordion("📚 About the models (and why EfficientNet-B0 is the default)", open=False):
                    gr.Markdown(card_markdown())
            with gr.Column(scale=2):
                gr.HTML(disclaimer_html())
        gr.HTML(f'<div class="footer">made by Bobur Jamoliddinov · Group 210-25 SIR · TUIT 2026 · '
                f'with many late nights <span class="emo">🌙</span> and Grad-CAM · code: <a href="{REPO}" target="_blank">{REPO[8:]}</a></div>')
        btn.click(run, [inp, model], outputs)
        inp.change(on_model_change, [inp, model], outputs)       # new upload or example -> predict right away
        model.change(on_model_change, [inp, model], outputs)
    return demo


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR), help="folder with <run>.pt checkpoints")
    ap.add_argument("--cpu", action="store_true", help="use the CPU even if a GPU is available")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="open the app in the default browser")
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
    print(f"[app] ready after {time.perf_counter() - t0:.1f} s -> open http://{args.host}:{args.port} "
          f"(stop with Ctrl+C)")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=args.open,
                theme=THEME, css=CSS, js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
