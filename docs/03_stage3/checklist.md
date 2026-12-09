# Stage 3 checklist (tick only what is verifiable in the repo)

## 0. Prerequisites from Stage 2
- [ ] All 3 models × 3 seeds trained; best checkpoints exist locally
- [ ] Test metrics, comparison tables and figures exist (real runs, not the hypothetical ranges in Report 2)
- [ ] RQ3 naive-split run done (or listed as a limitation)
- [ ] Report 2 / Presentation 2 hypothetical section replaced or superseded by real results

## 1. Explainability (RQ4)
- [ ] Grad-CAM for ResNet50, EfficientNet-B0, ViT-B/16 (`gradcam_spec.md`)
- [ ] Sanity check passed (heatmap changes with target class; random-weights model gives noise)
- [ ] Shortcut metric: CAM share inside the head mask, per model, correct vs incorrect
- [ ] Figure grids: correct and incorrect test predictions per model
- [ ] 2 correct + 2 incorrect cases picked for the defense, with explanations written down

## 2. Application (5 pts together with GitHub)
- [ ] Upload + sample gallery
- [ ] Same preprocessing as training (imported, not re-implemented)
- [ ] Model selector (3 models), default = chosen deployment model
- [ ] Class + probabilities for all 4 classes
- [ ] Grad-CAM overlay + preprocessed input shown
- [ ] Error handling (see `app_spec.md`), tested
- [ ] Runs on CPU; start-up time and per-image latency measured
- [ ] Disclaimer: research demo, not a medical device

## 3. GitHub (`github_checklist.md`)
- [ ] All 9 required items present
- [ ] Fresh clone → install → download checkpoints → run app works on a second machine / clean venv
- [ ] No dataset, no checkpoints, no secrets in history (`git log --stat` check)

## 4. Documents (5 pts)
- [ ] Final report PDF (`report_outline.md`)
- [ ] Scientific paper PDF (`paper_outline.md`)
- [ ] Every number cross-checked against results files
- [ ] Title pages without "Variant 4"

## 5. Presentation and defense (5 pts)
- [ ] 15 slides PDF/PPTX (`presentation_outline.md`)
- [ ] Demo rehearsed offline (no internet needed at defense: checkpoints already downloaded)
- [ ] Answers prepared (`defense_prep.md`)
