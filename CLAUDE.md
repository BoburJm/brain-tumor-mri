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
  repository; checkpoints (3 used by the app) in the GitHub Release `checkpoints-v1` (D21). Task: `docs/02_stage2/task.md`; rubric: `docs/02_stage2/checklist.md`.
- **Stage 3 — current:** see the section "Stage 3 — current" below.
- Official assignment: `docs/00_assignment/assignment_TUIT_CV_projects.pdf` (Stage 2 = pages 3–5;
  local only, not published on GitHub).

The user talks to you in **Russian**. Code, comments, docs, reports and slides are in **English**.
Work step by step with the user: propose, then implement; the user wants to understand and own the code.

## Stage 3 — current
Task: `docs/03_stage3/task.md`; checklist: `docs/03_stage3/checklist.md`.
Specs: `gradcam_spec.md`, `app_spec.md`, `github_checklist.md`; documents: `report_outline.md`,
`paper_outline.md`, `presentation_outline.md`; defense: `defense_prep.md`.

Order of work:
1. Check what Stage 2 produced (checkpoints, results, tables). Missing → finish Stage 2 first.
2. Grad-CAM module + script + sanity checks + inside-head-share metric + figures.
3. Choose the deployment model (macro-F1 vs CPU latency) and record it in docs/decisions.md.
4. Gradio app reusing the project's preprocessing and model code; error handling; tests.
5. Checkpoints to external storage + download script; README; fresh-venv install test.
6. Final report, scientific paper, 15-slide presentation — numbers only from results files.
7. Defense material: 2 correct + 2 incorrect cases, demo rehearsal.

Additional Stage 3 rules:
- The app must import the training preprocessing, never re-implement it.
- No checkpoints, dataset images or secrets in git (also not in history).
- Report 2 already reports measured results and assesses H2a–H3 (no hypothetical ranges); the
  final report and paper reuse them (measured results only) and add RQ4 (Grad-CAM).
- Supervisor: dropped (user, 9 Dec 2026: not needed, the paper will not go to a journal). `\supervisor{}` in
  `docs/03_stage3/meta.tex` stays empty, so no document shows it. Paper shows the author email boburjmb@gmail.com.
- Paper format: IMRaD (user's choice), same LaTeX style as the reports.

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
- [x] GitHub repository (public): https://github.com/BoburJm/brain-tumor-mri
- [x] Stage 3 (9 Dec 2026): Grad-CAM (`scripts/gradcam.py`), app (`app/app.py`, tests), checkpoints in
      Release `checkpoints-v1` + `scripts/download_checkpoints.py`, README, LICENSE
- [x] Stage 3 documents (9 Dec 2026):
      - final report: `docs/03_stage3/final_report.tex` (27 p.), compile in docs/03_stage3/ with tectonic; edit the
        .tex directly (assembled once from report2.tex + new sections).
      - paper: Word, IEEE conference format like the user's example (`docs/example/`, not in git), IMRaD sections,
        built by `scripts/build_paper_docx.py --pdf` from `docs/03_stage3/paper_template.docx` -> paper.docx/.pdf.
      - presentation: PowerPoint (user wants PPTX, and a design different from Stage 2), built by
        `scripts/build_slides_pptx.py --pdf` -> slides3.pptx/.pdf (15 + 2 backup). Style: sober and businesslike,
        same look as the app (user, 11 Dec 2026: the bright notebook/sticky-note deck looked "childish"): white slides,
        thin dark-blue top rule, Bahnschrift titles, Segoe UI text, figures with a source line, charts drawn from the
        numbers, no emoji/handwriting; speaker notes on each slide.
        The Gradio app (`app/app.py`) must look sober and businesslike (user, 11 Dec 2026: the playful
        notebook look was "too childish"): report-style panels, one dark-blue accent, local fonts only;
        `run_app.bat` starts it on Windows and opens the browser.
      - both scripts read numbers via `scripts/docgen.py` (numbers.tex, data/metadata, results/tables) and the
        date from `docs/03_stage3/meta.tex`. Defense notes: `defense_prep.md`.
- [ ] Defense: rehearse the demo (`docs/03_stage3/defense_prep.md`)
- [ ] Submission on the course platform and defense: 11 Dec 2026 (upload final_report.pdf, paper.pdf or paper.docx,
      slides3.pptx or slides3.pdf + repository link)

## Stage 2 environment (how to run)
- venv: `.venv` (Python 3.12, torch 2.14.1+cu126). Run code as `.venv/Scripts/python.exe -m src.train ...`.
- Dataset: `data/raw/` (Kaggle copy, MD5-verified), cache: `cache/images_224.npy` (`scripts/build_cache.py`).
- Runs: `runs/<model>_s<seed>/`; RQ3 run `runs/efficientnet_b0_naive_s42/`. Test log: `results/test_evaluation_log.csv`
  — never re-evaluate a run on test (src/evaluate.py refuses).
- Report numbers: never type them — add them to `scripts/aggregate.py` and use `\R{key}` in LaTeX.
