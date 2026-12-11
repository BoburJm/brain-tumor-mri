"""Gradio application: brain tumor classification of one MRI slice, with Grad-CAM (research demo).

    python app/app.py                      # http://127.0.0.1:7860
    python app/app.py --open               # ... and open it in the browser
    python app/app.py --cpu                # force CPU
    python app/app.py --ckpt-dir D:/ckpt   # checkpoints elsewhere
    python app/app.py --share              # temporary public Gradio link

On Windows, double-click run_app.bat in the repository root.
All logic is in app/predictor.py (preprocessing, models and Grad-CAM are imported from src/);
this file only builds the interface. The page uses local fonts only, so it also works offline.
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
CHOICES = [(DISPLAY[m] + (" (default)" if m == DEFAULT_MODEL else ""), m) for m in RUNS]

# ---- look: a results report — cool grey page, white panels with hairline borders, one dark-blue accent ----
CSS = """
:root {
  --page: #f3f5f7; --panel: #ffffff; --ink: #1b2430; --ink2: #5b6573; --rule: #d9dee5; --accent: #1f4e79;
  --accent-dark: #173d60; --notice: #fff8eb; --notice-rule: #b7791f; --error: #b42318;
  --head: "Bahnschrift", "DIN Alternate", "Roboto Condensed", "Segoe UI", sans-serif;
  --body: "Segoe UI", system-ui, -apple-system, sans-serif;
}
body, gradio-app, .gradio-container { background: var(--page) !important; }
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; font-family: var(--body);
  color: var(--ink); border-top: 4px solid var(--accent); }
footer { display: none !important; }

/* header */
.masthead { display: flex; justify-content: space-between; align-items: flex-end; gap: 24px;
  padding: 22px 4px 18px; border-bottom: 1px solid var(--rule); margin-bottom: 6px; }
.masthead h1 { font-family: var(--head); font-weight: 600; font-size: 30px; letter-spacing: -.2px; margin: 0;
  color: var(--ink); }
.masthead p { margin: 6px 0 0; color: var(--ink2); font-size: 15px; max-width: 62ch; line-height: 1.5; }
.masthead .who { text-align: right; font-size: 13px; line-height: 1.55; color: var(--ink2); white-space: nowrap; }
.masthead .who b { color: var(--ink); font-weight: 600; }

/* panels */
.gradio-container .sheet { background: var(--panel) !important; border: 1px solid var(--rule) !important;
  border-radius: 6px !important; padding: 20px 20px 16px !important; }
.panel-title { font-family: var(--head); font-weight: 600; font-size: 17px; color: var(--ink); margin: 0 0 2px; }
.step { font-size: 14px; color: var(--ink); font-weight: 600; margin: 10px 0 -4px; }
.step span { display: inline-block; width: 20px; height: 20px; line-height: 20px; text-align: center;
  border-radius: 50%; background: var(--accent); color: #fff; font-size: 12px; margin-right: 8px;
  font-family: var(--head); }
.gradio-container [data-testid="block-label"] { font-size: 12.5px !important; color: var(--ink2) !important;
  background: #fff !important; border: 1px solid var(--rule) !important; border-radius: 3px !important; }

/* primary action */
.gradio-container button.analyze { background: var(--accent) !important; color: #fff !important; border: none !important;
  border-radius: 4px !important; font-family: var(--head) !important; font-weight: 600 !important;
  font-size: 17px !important; min-height: 46px; letter-spacing: .2px; }
.gradio-container button.analyze:hover { background: var(--accent-dark) !important; }
.gradio-container button.analyze:focus-visible { outline: 3px solid #9cc3e6 !important; outline-offset: 2px; }

/* finding */
.finding { border-left: 5px solid var(--c, var(--rule)); padding: 4px 0 4px 16px; margin: 2px 0 8px; }
.finding .label { font-size: 13px; color: var(--ink2); }
.finding .row { display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap; }
.finding .cls { font-family: var(--head); font-weight: 600; font-size: 36px; line-height: 1.15; color: var(--ink); }
.finding .prob { font-family: var(--head); font-size: 22px; color: var(--ink); font-variant-numeric: tabular-nums; }
.finding .prob small { font-family: var(--body); font-size: 13px; color: var(--ink2); margin-left: 4px; }
.finding.empty { --c: var(--rule); }
.finding.empty .cls { font-family: var(--body); font-weight: 400; font-size: 16px; color: var(--ink2); }
.finding.error { --c: var(--error); }
.finding.error .cls { font-family: var(--body); font-weight: 600; font-size: 15px; color: var(--error); }
.warn { background: var(--notice); border-left: 3px solid var(--notice-rule); padding: 6px 10px; font-size: 13px;
  margin-top: 8px; color: var(--ink); }

/* probabilities */
.probs { margin: 6px 0 4px; }
.probs .caption { font-size: 13px; color: var(--ink2); margin-bottom: 4px; }
.prow { display: grid; grid-template-columns: 112px 1fr 58px; align-items: center; gap: 12px; padding: 5px 0;
  border-bottom: 1px solid #eef1f4; }
.prow:last-child { border-bottom: none; }
.prow .name { font-size: 14px; color: var(--ink); }
.prow .name i { display: inline-block; width: 9px; height: 9px; border-radius: 2px; background: var(--c);
  margin-right: 8px; vertical-align: 1px; }
.prow .track { height: 10px; background: #eef1f4; border-radius: 2px; overflow: hidden; }
.prow .bar { height: 100%; background: var(--c); min-width: 2px; }
.prow .val { text-align: right; font-size: 14px; font-variant-numeric: tabular-nums; color: var(--ink); }
.prow.top .name, .prow.top .val { font-weight: 600; }

/* images */
.frame { border: 1px solid var(--rule) !important; border-radius: 4px !important; background: #fff !important; }
.legend { margin: 2px 2px 0; font-size: 12.5px; color: var(--ink2); }
.legend .ramp { height: 8px; border-radius: 2px; margin: 4px 0 3px;
  background: linear-gradient(90deg, #00007f, #0000ff, #00ffff, #ffff00, #ff0000, #7f0000); }
.legend .ends { display: flex; justify-content: space-between; }

/* details */
.gradio-container table.details { width: 100%; border-collapse: collapse !important; font-size: 13.5px;
  margin-top: 10px; border: none !important; }
.gradio-container table.details th, .gradio-container table.details td { border: none !important;
  border-top: 1px solid #e6eaef !important; background: transparent !important; padding: 7px 12px 7px 0 !important;
  text-align: left; vertical-align: top; }
.gradio-container table.details tr, .gradio-container table.details tbody, .gradio-container .models-panel tr,
.gradio-container .models-panel thead, .gradio-container .models-panel tbody { border: none !important;
  background: transparent !important; }
.gradio-container .sheet .form { background: transparent !important; border: none !important;
  box-shadow: none !important; }
.gradio-container table.details th { font-weight: 400 !important; color: var(--ink2) !important; width: 40%; }
.gradio-container table.details td { color: var(--ink) !important; font-variant-numeric: tabular-nums; }

/* lower part */
.section-title { font-family: var(--head); font-weight: 600; font-size: 16px; color: var(--ink); margin: 14px 0 0 2px; }
.section-note { font-size: 13px; color: var(--ink2); margin: 2px 0 0 2px; }
#examples button { font-size: 13px !important; border: 1px solid var(--rule) !important; background: #fff !important;
  border-radius: 3px !important; color: var(--ink) !important; }
#examples button:hover { border-color: var(--accent) !important; color: var(--accent) !important; }
.notice { background: var(--notice); border: 1px solid #f0dcb4; border-left: 4px solid var(--notice-rule);
  border-radius: 4px; padding: 12px 16px; font-size: 13.5px; line-height: 1.55; color: var(--ink); }
.notice b { font-weight: 600; }
.gradio-container .models-panel table { font-size: 13.5px !important; border-collapse: collapse !important;
  border: none !important; }
.gradio-container .models-panel th, .gradio-container .models-panel td { border: none !important;
  border-bottom: 1px solid #e6eaef !important; background: transparent !important; padding: 7px 14px 7px 0 !important; }
.gradio-container .models-panel th { color: var(--ink2) !important; font-weight: 600 !important;
  border-bottom: 1px solid var(--rule) !important; }
.gradio-container .models-panel td:first-child { white-space: nowrap; }
.colophon { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 12.5px;
  color: var(--ink2); border-top: 1px solid var(--rule); margin-top: 18px; padding: 12px 4px 4px; }
.colophon a { color: var(--accent); }
@media (max-width: 760px) {
  .masthead { flex-direction: column; align-items: flex-start; }
  .masthead .who { text-align: left; white-space: normal; }
}
"""

# Gradio follows the system dark mode; this page is designed for the light theme only.
FORCE_LIGHT = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.replace(url.href);
  }
}
"""

THEME = gr.themes.Base(primary_hue="blue", neutral_hue="slate",
                       font=[gr.themes.Font("Segoe UI"), "system-ui", "sans-serif"]).set(
    body_background_fill="#f3f5f7", block_border_width="0px", block_shadow="none",
    block_background_fill="transparent", block_label_background_fill="#ffffff",
    background_fill_secondary="#f7f9fb", input_background_fill="#ffffff", input_border_color="#cbd2da",
    input_border_width="1px")


# ---- HTML pieces ------------------------------------------------------------------------------------------
def masthead_html():
    return """
<div class="masthead">
  <div>
    <h1>Brain tumor MRI classifier</h1>
    <p>Classifies one 2-D brain MRI slice as glioma, meningioma, pituitary tumor or no tumor, and shows which
       image regions the decision is based on (Grad-CAM).</p>
  </div>
  <div class="who"><b>Bobur Jamoliddinov</b>, Group 210-25 SIR<br>
    Tashkent University of Information Technologies<br>Course project, Stage 3, 2026</div>
</div>"""


def step_html(n, text):
    return f'<div class="step"><span>{n}</span>{text}</div>'


def finding_html(r):
    c = CLASS_COLOURS.get(r["predicted"], "#5b6573")
    warns = "".join(f'<div class="warn">{html.escape(str(w))}</div>' for w in r["warnings"])
    return (f'<div class="finding" style="--c:{c}"><div class="label">Most likely class</div>'
            f'<div class="row"><span class="cls">{html.escape(r["predicted"])}</span>'
            f'<span class="prob">{r["confidence"]:.1%}<small>probability</small></span></div></div>{warns}')


def message_html(text, kind="empty"):
    label = "Could not analyze the image" if kind == "error" else "No result yet"
    return (f'<div class="finding {kind}"><div class="label">{label}</div>'
            f'<div class="row"><span class="cls">{html.escape(text)}</span></div></div>')


def probs_html(probabilities=None):
    if not probabilities:
        return ""
    top = max(probabilities, key=probabilities.get)
    rows = []
    for name, p in sorted(probabilities.items(), key=lambda kv: -kv[1]):
        rows.append(f'<div class="prow{" top" if name == top else ""}" style="--c:{CLASS_COLOURS.get(name, "#5b6573")}">'
                    f'<div class="name"><i></i>{html.escape(name)}</div>'
                    f'<div class="track"><div class="bar" style="width:{100 * p:.1f}%"></div></div>'
                    f'<div class="val">{p:.1%}</div></div>')
    return '<div class="probs"><div class="caption">Probability per class</div>' + "".join(rows) + "</div>"


def details_html(r=None):
    if r is None:
        return ""
    rows = [("Model", f"{DISPLAY[r['model']]}, checkpoint {r['run']}"),
            ("Device", r["device"].upper()),
            ("Processing time", f"{r['latency_ms']:.0f} ms (preprocessing, prediction and Grad-CAM)"),
            ("Heat map inside the head", f"{r['head_share']:.0%}"),
            ("Heat map in the 10% border frame", f"{r['border_share']:.0%}")]
    return '<table class="details">' + "".join(f"<tr><th>{k}</th><td>{html.escape(v)}</td></tr>" for k, v in rows) \
        + "</table>"


LEGEND = ('<div class="legend">Grad-CAM colour scale: regions that raised the score of the predicted class'
          '<div class="ramp"></div><div class="ends"><span>low relevance</span><span>high relevance</span></div></div>')

NOTICE = ('<div class="notice"><b>Research demo, not a medical device.</b> Do not use it for diagnosis. '
          'The models know only four classes (glioma, meningioma, pituitary tumor, no tumor) and return one of '
          'them for any image, including images that are not brain MRI.</div>')


def card_markdown():
    rows = model_card()
    lines = ["| Model | Test macro-F1 (mean ± sd, 3 seeds) | Parameters | CPU time per image |",
             "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['test_macro_f1_mean']:.3f} ± {r['test_macro_f1_sd']:.3f} "
                     f"| {r['params_m']:.1f} M | {r['cpu_ms']:.0f} ms |")
    by = {r["model"]: r for r in rows}
    eff, vit = by.get("EfficientNet-B0"), by.get("ViT-B/16")
    if eff and vit:
        lines.append(f"\n**Why EfficientNet-B0 is the default.** Its test macro-F1 ({eff['test_macro_f1_mean']:.3f}) "
                     f"is close to the best one (ViT-B/16, {vit['test_macro_f1_mean']:.3f}); the gap lies inside the "
                     f"95% confidence intervals. It is {vit['cpu_ms'] / eff['cpu_ms']:.0f} times faster on a CPU and "
                     f"has {vit['params_m'] / eff['params_m']:.0f} times fewer parameters, and its Grad-CAM maps lie "
                     f"on the head, while the ViT maps are not interpretable (final report, Section 9).")
    lines.append("\nTrained on 1,973 de-duplicated images of the *Brain Tumor Classification (MRI)* dataset "
                 "(Bhuvaji et al., 2020) with a leakage-free split. Numbers from `results/summary.json` and "
                 "`results/cost.json`; CPU time is the model forward pass only, measured in Stage 2.")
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
    empty = (None, None, None, "", "")
    waiting = "Upload an MRI slice or choose one of the example images below."

    def run(file, name):
        path = file if isinstance(file, (str, type(None))) else getattr(file, "name", None)
        try:
            r = predictor.predict(path, name or DEFAULT_MODEL)
        except (InputError, CheckpointError) as e:
            return (*empty, message_html(str(e), "error"))
        except Exception as e:                                       # never crash the interface
            return (*empty, message_html(f"Unexpected error: {type(e).__name__}: {e}", "error"))
        return (r["input"], r["preprocessed"], r["overlay"], probs_html(r["probabilities"]), details_html(r),
                finding_html(r))

    def on_new_input(f, m):
        return run(f, m) if f else (*empty, message_html(waiting))

    with gr.Blocks(title="Brain tumor MRI classifier") as demo:
        gr.HTML(masthead_html())
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=320, elem_classes=["sheet"]):
                gr.HTML('<div class="panel-title">Input</div>')
                gr.HTML(step_html(1, "Choose an MRI slice"))
                inp = gr.File(label="JPEG, PNG, BMP or TIFF", type="filepath")
                gr.HTML(step_html(2, "Choose a model"))
                model = gr.Dropdown(choices=CHOICES, value=DEFAULT_MODEL, label="Model", show_label=False)
                btn = gr.Button("Analyze image", elem_classes=["analyze"])
                original = gr.Image(label="Uploaded image (greyscale)", type="numpy", interactive=False, height=230,
                                    elem_classes=["frame"])
            with gr.Column(scale=2, min_width=440, elem_classes=["sheet"]):
                gr.HTML('<div class="panel-title">Result</div>')
                status = gr.HTML(message_html(waiting))
                probs = gr.HTML("")
                with gr.Row():
                    pre = gr.Image(label="Network input (224 × 224)", type="numpy", interactive=False,
                                   elem_classes=["frame"])
                    cam = gr.Image(label="Grad-CAM heat map", type="numpy", interactive=False, elem_classes=["frame"])
                gr.HTML(LEGEND)
                details = gr.HTML("")
        outputs = [original, pre, cam, probs, details, status]
        ex = example_files()
        if ex:
            gr.HTML('<div class="section-title">Example images</div>'
                    '<div class="section-note">Test images from your local copy of the dataset (data/raw). '
                    'Choosing one runs the analysis with the selected model.</div>')
            gr.Examples(examples=[[p] for p in ex], inputs=[inp], cache_examples=False, label=None,
                        elem_id="examples")
        else:
            gr.HTML('<div class="section-note">No local dataset in data/raw, so there are no example images. '
                    'Upload your own MRI slice.</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=3, elem_classes=["sheet", "models-panel"]):
                with gr.Accordion("About the models", open=False):
                    gr.Markdown(card_markdown())
            with gr.Column(scale=2):
                gr.HTML(NOTICE)
        gr.HTML(f'<div class="colophon"><span>Bobur Jamoliddinov, Group 210-25 SIR, Tashkent University of '
                f'Information Technologies, 2026</span><span>Source code and checkpoints: '
                f'<a href="{REPO}" target="_blank">{REPO[8:]}</a></span></div>')
        btn.click(run, [inp, model], outputs)
        inp.change(on_new_input, [inp, model], outputs)          # new upload or example -> analyze right away
        model.change(on_new_input, [inp, model], outputs)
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
    print(f"[app] ready after {time.perf_counter() - t0:.1f} s, open http://{args.host}:{args.port} "
          f"(stop with Ctrl+C)")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share, inbrowser=args.open,
                theme=THEME, css=CSS, js=FORCE_LIGHT)


if __name__ == "__main__":
    main()
