# Application spec (Gradio)

## Layout
- Left: image upload + gallery of example images (a few test images per class — only if the dataset
  license allows redistribution; otherwise load examples from the user's local dataset folder),
  model dropdown (ResNet50 / EfficientNet-B0 / ViT-B/16), "Predict" button.
- Right: predicted class with confidence; probability bar chart for all 4 classes; preprocessed
  224×224 input; Grad-CAM overlay; latency of the prediction.
- Footer: model card (training data, test macro-F1 from results files), disclaimer
  "Research demo — not a medical device, not for diagnosis".

## Pipeline
upload → decode → greyscale → Stage 1 preprocessing (import the project's function, do not copy)
→ tensor → model.eval() + torch.no_grad() → softmax → Grad-CAM for the predicted class → render.
Models are loaded lazily once and cached; CPU by default, GPU if available.

## Checkpoints
- Download on first run from external storage (GitHub Release asset or Hugging Face Hub) to a
  local `checkpoints/` folder (git-ignored); verify a SHA-256 checksum; clear message if missing.
- `scripts/download_checkpoints.py` + README instructions; app also works with a local path
  (`--ckpt-dir`).

## Error handling (each needs a test)
| Case | Behaviour |
|---|---|
| No image | message "Upload an image first" |
| Not an image / corrupted file | message, no crash |
| Colour image | converted to greyscale |
| Very small image (< 64 px) or extreme aspect ratio | warning, still predicted, or rejected with message |
| Non-MRI photo | cannot be detected reliably → show warning text that the model only knows these 4 classes |
| Checkpoint missing / wrong checksum | message with download instructions |
| CUDA unavailable / out of memory | fall back to CPU |

## Tests
`tests/test_app.py`: predict function on one real image per class; invalid file; missing checkpoint;
output probabilities sum to 1; Grad-CAM map shape 224×224.

## Run
`python app/app.py` → local URL; optionally `--share`. Document in README.
