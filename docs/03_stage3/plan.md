# Stage 3 plan — Application, GitHub, Final Report, Scientific Paper, Defense

Requirements: `docs/00_assignment/assignment_TUIT_CV_projects.pdf`, pages 6–9 (15 points:
application + GitHub 5, final report + paper 5, presentation + defense 5).

## 1. Explainability (RQ4)
- Grad-CAM for the CNNs on the last convolutional block.
- ViT-B/16: Grad-CAM on the last encoder block's LayerNorm output (tokens reshaped to 14×14),
  or attention rollout; state which one is used.
- For each model: maps for correct and incorrect test predictions (at least 2 + 2 for the
  defense, more for the paper); overlay on the preprocessed image.
- Shortcut test: share of Grad-CAM mass inside the head mask vs on the background/border
  (head mask from the Stage 1 head-crop threshold) — a number, not only pictures.
- Save the maps and the shortcut statistic as files so the report can cite them.

## 2. Application (Gradio)
- Gradio app: upload image or pick a sample → the same preprocessing as in training
  → selected model → probabilities bar chart + Grad-CAM overlay.
- Model selector (the three trained models) and a default (best trade-off model).
- Error handling: non-image file, corrupted image, colour image (convert), tiny image,
  missing checkpoint (clear message + download instructions), CPU-only machine.
- Clear disclaimer: research demo, not a medical device.
- Checkpoints downloaded at start from external storage (Hugging Face Hub / Google Drive)
  — not committed to GitHub.
- Tests for the prediction function on a sample image and on invalid input.

## 3. GitHub repository (required files)
1. Source code and application files
2. `requirements.txt`
3. `README.md`: project, dataset, installation, execution, model selection, expected outputs
4. Training and evaluation scripts for all models
5. Final report (PDF)
6. Scientific paper (PDF) — based on actual results
7. Final presentation (PPTX or PDF)
8. Results, evaluation graphs, explainability visualisations
9. Dataset link and instructions (license!)
No dataset, no checkpoints, no credentials in the repo; large files → external storage / Git LFS.

## 4. Documents
- Final report: full process (Stage 1 + 2 + app architecture + XAI + limitations).
- Scientific paper (IMRaD, ~6–8 pages): research question = how much do leakage control
  and architecture choice change conclusions on this dataset; methods; results; XAI; discussion.
- Final presentation: 15 slides as in the assignment table (title/supervisor, problem,
  related work, dataset/EDA, preprocessing, architectures, training, results, metrics/errors,
  Grad-CAM, app architecture, live demo, GitHub structure, paper contributions, limitations).

## 5. Defense checklist
- Demo the app live on an example image; explain how it loads the model.
- 2 correct + 2 incorrect predictions with heatmaps.
- Open GitHub, explain structure; install from `requirements.txt`; run from README.
