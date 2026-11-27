# CLAUDE.md — project context

## Project
TUIT master's course project (Computer Vision / deep learning, three stages) by
**Bobur Jamoliddinov, group 210-25 SIR**. Task: classify a single 2D brain MRI slice into
**glioma, meningioma, pituitary tumor, no tumor** using the *Brain Tumor Classification (MRI)*
dataset (Bhuvaji et al., 2020; 3,264 JPEG files). Dataset info: `data/README.md`.

- **Stage 1 — done** (submitted 11 Nov 2026): literature review, dataset audit, EDA, cleaning,
  leakage-free split, preprocessing/augmentation definition. All material in `docs/01_stage1/`
  (report PDF + LaTeX source, figures, analysis scripts, outputs) and `notebooks/stage1_data_preparation.ipynb`.
- **Stage 2 — done** (report and slides submitted 25 Nov 2026, code shown 27 Nov). Three models
  trained and compared on the Stage 1 split; Report 2, Presentation 2, code, configs, results in the
  repository; checkpoints on Google Drive. Task: `docs/02_stage2/task.md`; rubric: `docs/02_stage2/checklist.md`.
- **Stage 3 — later:** Grad-CAM, Gradio app, GitHub repository, final report, scientific paper,
  defense. `docs/03_stage3/plan.md`.
- Official assignment: `docs/00_assignment/assignment_TUIT_CV_projects.pdf` (Stage 2 = pages 3–5;
  local only, not published on GitHub).

The user talks to you in **Russian**. Code, comments, docs, reports and slides are in **English**.
Work step by step with the user: propose, then implement; the user wants to understand and own the code.

## Facts from Stage 1 (do not contradict)
- 440 of 3,264 files (13.5 %) are redundant copies; 259 of 394 official *Testing* images (65.7 %)
  also exist in *Training*; 2 duplicate clusters carry conflicting labels.
- Clean set **2,824 images**; group-aware stratified 70/15/15 split, seed 42:
  **train 1,973 / val 426 / test 425** → `data/splits/split_seed42.csv` (column `subset`).
  Per class (train/val/test): glioma 617/133/133, meningioma 565/122/121, no tumor 212/46/46,
  pituitary 579/125/125.
- Class weights w_c = N/(K·n_c) on train: glioma 0.80, meningioma 0.87, no tumor 2.33, pituitary 0.85.
- Image size alone separates tumor / no tumor with 0.854 balanced accuracy → shortcut risk;
  hence the head crop and square padding.
- Preprocessing and augmentation are defined in Report 1 §5 and implemented in
  `docs/01_stage1/code/preprocess_demo.py` (`crop_to_head`, `pad_to_square`, `preprocess`, `augment`).
  Stage 2 must use exactly this; reproducing `data/metadata/preprocessing_stats.json`
  (background share 0.371, train mean/std 0.2005/0.1871) is a good correctness test.
- Research questions RQ1–RQ4: `docs/research_questions.md`. Decisions so far: `docs/decisions.md`.

## Rules (the teachers check details)
1. Never modify `data/splits/split_seed42.csv` or the Stage 1 preprocessing parameters.
2. Test subset = final hold-out: all choices (hyper-parameters, epochs, variants) on validation;
   evaluate on test once per final run and keep a log of test evaluations.
3. Augmentation on the training subset only.
4. **No invented numbers or citations.** Every number in reports/slides/README must come from
   files produced by the code. Missing → visible `TODO`, never a plausible guess.
5. Same conditions for all models (split, preprocessing, loss, epoch budget, early stopping, seeds).
   Every per-model difference and every change to the Report 1 plan goes into `docs/decisions.md`.
6. Do not commit the dataset, caches or checkpoints (see `.gitignore`); checkpoints go to external
   storage, linked from the README.
7. Title pages: "Tashkent University of Information Technologies", title, stage,
   "Bobur Jamoliddinov | Group 210-25 SIR | <date>". **No "Variant 4"** or other extra lines.
8. Reports in LaTeX with the same preamble/style as `docs/01_stage1/report1.tex`.
9. Figures: class colours glioma #2a78d6, meningioma #eb6834, pituitary #1baf7a, no tumor #eda100
   (same as Stage 1 figures).
10. Record teacher feedback in `docs/feedback.md` and address it in the next report.

## Hints (things that are easy to get wrong)
- torchvision ViT: the FLOP counter misses `nn.MultiheadAttention`'s inference fast path —
  disable it (`torch.backends.mha.set_fastpath_enabled(False)`) when counting GMACs.
- PyYAML reads `3e-4` as a string; write `3.0e-4` in YAML configs.
- Preprocessing all 2,824 images once into a uint8 cache (≈140 MB) makes epochs much faster;
  use threads, not `multiprocessing` with `spawn`, if the cache is built from a script.
- PyTorch `CrossEntropyLoss(weight=..., reduction="mean")` divides by the sum of the weights in
  the batch — this matches Equation (1) of Report 1.
- Free GPU: Kaggle (T4, 30 h/week) or Colab. The dataset is also on Kaggle as
  `sartajbhuvaji/brain-tumor-classification-mri`.

## Status
- [x] Stage 1 delivered
- [x] Stage 2 code, 9 training runs + RQ3 (local RTX 2060, 25 Nov 2026), test evaluated once per run,
      tables/figures/numbers generated (`scripts/aggregate.py`, `scripts/make_figures.py`)
- [x] Report 2 and Presentation 2 written in LaTeX (`docs/02_stage2/report2.tex`, `slides2.tex`)
- [x] PDFs compiled: `C:\Users\bobur\tools\tectonic\tectonic.exe -X compile report2.tex` (run in docs/02_stage2/)
- [ ] Upload checkpoints + README link · git init / GitHub (Friday)

## Stage 2 environment (how to run)
- venv: `.venv` (Python 3.12, torch 2.14.1+cu126). Run code as `.venv/Scripts/python.exe -m src.train ...`.
- Dataset: `data/raw/` (Kaggle copy, MD5-verified), cache: `cache/images_224.npy` (`scripts/build_cache.py`).
- Runs: `runs/<model>_s<seed>/`; RQ3 run `runs/efficientnet_b0_naive_s42/`. Test log: `results/test_evaluation_log.csv`
  — never re-evaluate a run on test (src/evaluate.py refuses).
- Report numbers: never type them — add them to `scripts/aggregate.py` and use `\R{key}` in LaTeX.
