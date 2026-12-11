# Stage 3 checklist (tick only what is verifiable in the repo)

## 0. Prerequisites from Stage 2
- [x] All 3 models × 3 seeds trained; best checkpoints exist locally (`runs/`, SHA-256 in `results/checkpoints.csv`)
- [x] Test metrics, comparison tables and figures exist (real runs, not the hypothetical ranges in Report 2)
- [x] RQ3 naive-split run done
- [x] Report 2 / Presentation 2 hypothetical section replaced or superseded by real results (Report 2 reports measured results)

## 1. Explainability (RQ4)
- [x] Grad-CAM for ResNet50, EfficientNet-B0, ViT-B/16 (`src/gradcam.py`, `scripts/gradcam.py`)
- [x] Sanity check passed (heatmap changes with target class; random-weights model gives different maps; deterministic) — `results/gradcam/summary.json`, `tests/test_app.py`
- [x] Shortcut metric: CAM share inside the head mask, per model, correct vs incorrect (`results/tables/gradcam.tex`)
- [x] Figure grids: correct and incorrect test predictions per model (`results/figures/gradcam/`)
- [x] 2 correct + 2 incorrect cases picked for the defense, with explanations written down (`defense_prep.md`, final report Section 9.4)

## 2. Application (5 pts together with GitHub)
- [x] Upload + sample gallery (examples = test images from the local dataset copy)
- [x] Same preprocessing as training (imported, not re-implemented; pixel-identical test)
- [x] Model selector (3 models), default = chosen deployment model (EfficientNet-B0)
- [x] Class + probabilities for all 4 classes
- [x] Grad-CAM overlay + preprocessed input shown
- [x] Error handling (see `app_spec.md`), tested (`tests/test_app.py`, 25 tests pass)
- [x] Runs on CPU; start-up time and per-image latency measured (`results/app_latency.json`)
- [x] Disclaimer: research demo, not a medical device

## 3. GitHub (`github_checklist.md`)
- [x] All required items present (notebooks/ optional, not used)
- [x] Fresh clone → install → download checkpoints → run app works in a clean venv (9 Dec 2026: clone of 83d6ebb, `uv pip install -r requirements.txt` → torch 2.14.1+cpu, 3 checkpoints checksum OK, all 3 models predict, app answers HTTP 200)
- [x] No dataset, no checkpoints, no secrets in history (`git log --stat` check)

## 4. Documents (5 pts)
- [x] Final report PDF (`final_report.pdf`)
- [x] Scientific paper (`paper.docx` + `paper.pdf`, IEEE conference format as in the example, IMRaD sections)
- [x] Every number cross-checked against results files (all via `\R{}` from `results/numbers.tex`; audit numbers re-checked against `data/metadata/`)
- [x] Title pages without "Variant 4"
- [x] Supervisor not shown (not needed); author email in the paper

## 5. Presentation and defense (5 pts)
- [x] 15 slides PPTX (`slides3.pptx` + `slides3.pdf`, + 2 backup slides, business style matching the app, speaker notes)
- [ ] Demo rehearsed offline (no internet needed at defense: checkpoints already downloaded)
- [x] Answers prepared (`defense_prep.md`)
