# Brain Tumor Classification Using MRI

Four-class classification of 2D brain MRI slices (glioma, meningioma, pituitary tumor, no tumor)
with a leakage-controlled comparison of ResNet50, EfficientNet-B0 and ViT-B/16, Grad-CAM
explanations and a Gradio application.

TUIT master's course project · Bobur Jamoliddinov · Group 210-25 SIR

> Research project - **not a medical device**, not for diagnosis.

| Stage | Content | Documents |
|---|---|---|
| 1 | Literature review, dataset audit, EDA, leakage-free split, preprocessing | `docs/01_stage1/` |
| 2 | Training and comparison of three models, naive-split experiment (RQ3) | `docs/02_stage2/` |
| 3 | Grad-CAM (RQ4), Gradio application, final report, scientific paper, presentation | `docs/03_stage3/` |

## Quick start: run the application (CPU is enough, no dataset needed)
```bash
git clone https://github.com/BoburJm/brain-tumor-mri.git
cd brain-tumor-mri
python -m venv .venv                      # Python 3.12
.venv\Scripts\activate                    # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt           # CPU wheels of torch/torchvision on Windows/macOS
python scripts/download_checkpoints.py    # 3 checkpoints (~433 MB) -> checkpoints/, SHA-256 checked
python app/app.py                         # open http://127.0.0.1:7860
```
Upload a brain MRI slice (JPEG/PNG/BMP/TIFF), choose a model and press **Predict**. If the
dataset is unpacked in `data/raw/` (see *Data*), example test images are offered below the input; a new
image (upload or example) is predicted right away with the selected model.
Options: `--open` (open the browser), `--cpu` (ignore the GPU), `--ckpt-dir DIR`, `--port 7860`, `--share`
(temporary public link). On Windows you can also double-click `run_app.bat` (uses `.venv`, opens the browser).

**What the app shows:** the predicted class with its probability, a bar list of all four class
probabilities, the preprocessed 224 x 224 input (head crop + square padding, exactly as in training),
the Grad-CAM heat map for the predicted class, the share of the heat map inside the head and in the
image border, and the processing time.

**Model selection:** the drop-down offers the three trained models. Default: EfficientNet-B0 - the best
validation macro-F1 and the fastest model (decision D19 in `docs/decisions.md`). ViT-B/16 has the
highest test macro-F1 but is about 7x slower on a CPU.

<!-- app:start -->
| Model | Checkpoint (best validation seed) | Load time | CPU time per image (incl. Grad-CAM) |
|---|---|---|---|
| EfficientNet-B0 | `efficientnet_b0_s43` | 0.15 s | 45 ms |
| ResNet50 | `resnet50_s42` | 0.42 s | 76 ms |
| ViT-B/16 | `vit_b_16_s44` | 1.14 s | 252 ms |

Median of 20 validation images after 3 warm-up runs, `scripts/app_latency.py` -> `results/app_latency.json` (CPU: AMD64 Family 23 Model 96 Stepping 1, AuthenticAMD, 8 threads).
<!-- app:end -->

**Error handling:** no file, non-image or corrupted file -> message; colour image -> converted to
greyscale with a note; very small image, extreme aspect ratio or uniform image -> warning;
missing or corrupted checkpoint -> message with download instructions; CUDA out of memory -> CPU.
Any image is assigned to one of the four classes - the model cannot recognise non-MRI input.

## Contents
```
CLAUDE.md                  project context and rules
app/                       Gradio application (app.py) and its prediction core (predictor.py)
configs/                   training configurations (base.yaml + one file per model)
src/                       preprocessing, data, models, training, evaluation, metrics, cost, Grad-CAM
scripts/                   cache, experiment queue, naive split (RQ3), tables, figures, Grad-CAM,
                           checkpoint download, app latency
tests/                     unit tests (pytest), incl. application tests
results/                   tables, figures (incl. figures/gradcam/), numbers.tex, test evaluation log
data/                      Stage 1 split and audit metadata (images not included, see data/README.md)
docs/01_stage1/            Report 1 (PDF + LaTeX), figures, analysis scripts
docs/02_stage2/            Report 2 and Presentation 2 (LaTeX + PDF)
docs/03_stage3/            final report (LaTeX + PDF), paper (Word + PDF), presentation (PowerPoint + PDF)
docs/decisions.md          methodological decisions (D1-D22)
docs/research_questions.md RQ1-RQ4 and hypotheses
docs/feedback.md           teacher feedback log
notebooks/                 Stage 1 notebook (reproduces the split and all Stage 1 numbers)
runs/, checkpoints/        training runs and downloaded weights (not committed)
```

## Installation for training
Python 3.12 and an NVIDIA GPU with CUDA for training (CPU is enough for the app and the tests).
```bash
uv venv .venv --python 3.12            # or: python -m venv .venv
uv pip install --python .venv torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv -r requirements.txt
```

## Data
*Brain Tumor Classification (MRI)* - S. Bhuvaji, A. Kadam, P. Bhumkar, S. Dedge, S. Kanchan, Kaggle,
2020, doi:10.34740/KAGGLE/DSV/1183165,
https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri. The images are not
redistributed here; download them from Kaggle (license as stated on the Kaggle page) and unpack
so that `data/raw/Training/` and `data/raw/Testing/` exist. Then
```bash
python scripts/build_cache.py     # checks the MD5 of all 3,264 files against Stage 1, builds cache/
pytest                            # incl.: preprocessing reproduces Stage 1; app reproduces logged predictions
```
The leakage-free split used by all experiments is `data/splits/split_seed42.csv` (details: Report 1).

## Training and evaluation
```bash
python -m src.train --config configs/resnet50.yaml --seed 42     # one run -> runs/resnet50_s42/
python -m src.evaluate --run runs/resnet50_s42                   # test subset, once per run
python scripts/run_queue.py       # everything: 3 models x 3 seeds, cost, RQ3 naive split
python scripts/aggregate.py       # results/summary.json, results/numbers.tex, results/tables/
python scripts/make_figures.py    # results/figures/
python scripts/gradcam.py         # Grad-CAM analysis (RQ4) -> results/gradcam/, results/figures/gradcam/
```
Models: `efficientnet_b0`, `resnet50`, `vit_b_16` (torchvision, ImageNet-1k weights, new
4-class head, full fine-tuning). The protocol is the same for all models (`configs/base.yaml`).

## Results
Full analysis: final report and paper in `docs/03_stage3/`. Every number there (and below) is
generated from the run files by `scripts/aggregate.py`.

Stage 3 documents: `final_report.pdf` (LaTeX, compiled from `final_report.tex`), `paper.docx` / `paper.pdf`
(IEEE conference format) and `slides3.pptx` / `slides3.pdf`. The paper and the slides are generated from the
same numbers: `python scripts/build_paper_docx.py --pdf` and `python scripts/build_slides_pptx.py --pdf`
(`--pdf` needs Microsoft Word / PowerPoint).

<!-- results:start -->
Mean ± sd over seeds 42/43/44 on the 425 held-out test images (generated by `scripts/aggregate.py`).

| Model | Test macro-F1 | Test accuracy | ROC-AUC (OvR) | Params (M) | GMACs | CPU ms/image |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.958 ± 0.006 | 0.958 ± 0.006 | 0.997 ± 0.000 | 4.0 | 0.38 | 24.2 |
| ResNet50 | 0.949 ± 0.012 | 0.951 ± 0.010 | 0.995 ± 0.001 | 23.5 | 4.09 | 56.9 |
| ViT-B/16 | 0.969 ± 0.002 | 0.972 ± 0.002 | 0.997 ± 0.002 | 85.8 | 17.56 | 168.7 |

RQ3 (EfficientNet-B0, naive image-level split of the raw files): test macro-F1 0.966 vs 0.958 on the clean split; all 194 naive-test images with a related image in training were classified correctly.
<!-- results:end -->

**Grad-CAM (RQ4)** - share of the heat map inside the head mask and in the 10 % border frame on the
425 test images (`scripts/gradcam.py`; table for the report: `results/tables/gradcam.tex`):

<!-- gradcam:start -->
| Model (seed) | Inside head: all / correct / incorrect | Border frame |
|---|---|---|
| EfficientNet-B0 (s43), Grad-CAM | 0.951 / 0.951 / 0.953 | 0.041 |
| ResNet50 (s42), Grad-CAM | 0.959 / 0.959 / 0.958 | 0.017 |
| ViT-B/16 (s44), Grad-CAM | 0.640 / 0.638 / 0.738 | 0.362 |
| ViT-B/16 (s44), attention rollout | 0.603 / 0.602 / 0.662 | 0.392 |
| Uniform map (chance level) | 0.642 | 0.354 |
<!-- gradcam:end -->

The CNN heat maps concentrate on the head (in the example figures, on the lesion); the ViT maps
are spread over the background as well, at the level of a uniform map - see the paper for the
discussion.

## Checkpoints
The weights are not stored in the repository. The three used by the app are attached to the
GitHub Release [`checkpoints-v1`](https://github.com/BoburJm/brain-tumor-mri/releases/tag/checkpoints-v1);
`python scripts/download_checkpoints.py` downloads them and verifies the SHA-256.

| File | Model, seed | Size |
|---|---|---|
| `efficientnet_b0_s43.pt` | EfficientNet-B0, seed 43 | 15.6 MB |
| `resnet50_s42.pt` | ResNet50, seed 42 | 90.0 MB |
| `vit_b_16_s44.pt` | ViT-B/16, seed 44 | 327.4 MB |

The other seven checkpoints (seeds not used by the app, RQ3 run; 1.3 GB in total for all ten) are
available from the author on request. SHA-256 of all ten: `results/checkpoints.csv` (the first 12
digits also appear in `results/test_evaluation_log.csv`, which links every checkpoint to its single
test evaluation). Load one directly:
```python
import torch
from src.models import build_model
model = build_model("efficientnet_b0", pretrained=False)
model.load_state_dict(torch.load("checkpoints/efficientnet_b0_s43.pt", map_location="cpu", weights_only=True))
```

## License
Code: MIT (see `LICENSE`). The dataset is not part of this repository and keeps its own license.
