# Decision log

One entry per methodological decision: what, why, and what was rejected.
Newest at the bottom. Reports and slides must be consistent with this file.

## Stage 1 (Oct–Nov 2026)

**D1. Dataset: Bhuvaji et al. *Brain Tumor Classification (MRI)*, 3,264 files.**
Assigned by the course. GitHub mirror used for download (identical files to Kaggle).

**D2. De-duplicate before splitting.** pHash (64-bit) + 64×64 normalised correlation,
union-find clustering. Duplicate = pixel-identical, or corr ≥ 0.98 and Hamming ≤ 2.
One image per cluster kept → 2,824 images. Why: 440 files are copies; 259/394 official
Testing images also appear in Training (Report 1, Section "Duplicates").

**D3. Group-aware split.** Same-scan rule: corr ≥ 0.90 and Hamming ≤ 6 → scan groups
(2,269). Groups split 70/15/15 stratified by class, seed 42. Why: no patient IDs; adjacent
slices of one scan are near-identical and would leak. The official Training/Testing split
is not used because it leaks.

**D4. Preprocessing: head crop + square padding + 224 px.** Why: black borders and image
size are class-dependent (size alone separates tumor / no tumor with 0.854 balanced
accuracy) → shortcut. Skull stripping / bias-field correction rejected: need 3D data.

**D5. Augmentation limited to plausible changes** (flip, ±15°, zoom 0.9–1.1, ±5 % shift,
contrast/brightness). Vertical flip, strong crops, elastic, random erasing rejected:
anatomically implausible or can remove the tumor.

**D6. Imbalance handled by inverse-frequency class weights in the loss**, not oversampling.

## Stage 2 (fixed in Report 1, Section 6 — before any training)
**D7. Models:** ResNet50, EfficientNet-B0, ViT-B/16, ImageNet-pretrained, classification head
replaced by a 4-output linear layer, whole network fine-tuned.
**D8. Training:** class-weighted cross-entropy; AdamW, lr 1e-4 (CNNs) / 5e-5 (ViT), weight decay
1e-4 (CNNs) / 0.05 (ViT); cosine schedule with 2 warm-up epochs; batch 32; up to 30 epochs;
early stopping on validation macro-F1, patience 5; 3 seeds per model; T4 GPU, mixed precision.
If tuned: validation only, same budget for every model.
**D9. Evaluation:** test subset (425) used once; accuracy, macro-P/R/F1 (primary), confusion
matrix, one-vs-rest ROC-AUC, parameters, inference time; 95 % bootstrap CIs.
**D10. RQ3:** best model retrained on a naive image-level random split of the raw 3,264 files.

<!-- New Stage 2 decisions below: D11, D12, ... with date and reason. -->

## Stage 2 (implementation, 25 Nov 2026)

**D11. Hardware: local NVIDIA GeForce RTX 2060 Laptop GPU (6 GB) instead of a Kaggle/Colab T4.**
Why: available without session limits; all models and seeds run on the same GPU, so the
comparison stays fair. Training times in Report 2 are measured on this GPU, not on a T4.
Rejected: T4 (30 h/week quota, sessions end, timings would mix two kinds of hardware).

**D12. Memory: batch 32 fits for all three models; no gradient accumulation used.** Smoke
test: ViT-B/16 with batch 32 and mixed precision peaks at 3.4 GB of the 6 GB (PyTorch uses
memory-efficient attention), the CNNs at about 2.2 GB. The code supports micro-batches with
gradient accumulation (loss of each micro-batch divided by the class-weight sum of the whole
batch, unit test `test_gradient_accumulation_is_equivalent`) as a fallback, but every run
uses `micro_batch = batch_size = 32`.

**D13. Implementation of the models: torchvision, ImageNet-1k weights only.** ResNet50
`IMAGENET1K_V2`, EfficientNet-B0 `IMAGENET1K_V1`, ViT-B/16 `IMAGENET1K_V1` (the torchvision
default weights of each). ViT `IMAGENET1K_V1` is trained on ImageNet-1k only, which is the
setting of hypothesis H2a. The new head is `nn.Linear(features, 4)` with the PyTorch default
initialisation drawn with the run seed; EfficientNet keeps its dropout (p = 0.2) before the
head. Default (channels-first) memory layout: channels-last was measured to be 13-14x slower
for the CNNs on this GPU / cuDNN (`scripts/bench_memory_layout.py` ->
`results/memory_layout_benchmark.json`: ResNet50 training step 2,236 ms vs 156 ms, batch 32).
Rejected: timm ViT weights (ImageNet-21k pre-training would change the question of H2a).

**D14. Details that Report 1 did not fix.**
- No hyper-parameter tuning: the Report 1 starting values are used unchanged for every model
  (equal search budget = zero), so validation is used only for early stopping.
- AdamW weight decay on all parameters. LR: linear warm-up over the first 2 epochs, then cosine
  decay to 0 at epoch 30, updated every step; the schedule does not depend on early stopping.
- Early stopping: stop after 5 epochs without a strictly higher validation macro-F1; the weights
  of the best epoch are kept (`best.pt`).
- Mixed precision: float16 autocast with a gradient scaler; the loss is computed in float32.
- Augmentation runs on the CPU in the main process with a NumPy generator seeded by the run
  seed (cached images are already preprocessed, so this costs < 1 s per epoch).
- cuDNN autotuning is on (speed); GPU runs are therefore close to, but not bit-for-bit,
  reproducible. Seeds fix the head initialisation, data order, augmentation and dropout.

**D15. Test protocol.** Hyper-parameters, epochs and model variants were all fixed before any
training, so each final run is evaluated on the test subset right after training, once, by
`src/evaluate.py`, which refuses a second evaluation. Every evaluation is appended to
`results/test_evaluation_log.csv`. Nothing is changed after a test result has been seen.

**D16. Reporting.** Per model: mean ± sample sd over seeds 42/43/44. Per run: 95 % percentile
bootstrap CI (2,000 resamples of the 425 test images). Paired comparison: exact McNemar test for
every model pair on the same seed. PR-AUC (average precision) per class is added because no
tumor is the minority class. Cost: parameters, GMACs (PyTorch `FlopCounterMode`, MHA fast path
off and the plain "math" attention backend, because the fused attention kernel is not counted:
the first count gave 16.85 instead of 17.56 GMACs for ViT-B/16, the gap being exactly the QK^T
and AV products), batch-1 fp32 latency on GPU and CPU, GPU throughput, training time per epoch
(median of epochs >= 2; epoch 1 contains one-off cuDNN autotuning).
Cost was measured right after the nine runs with the GPU otherwise idle.

**D17. RQ3 protocol.** Naive split = all 3,264 distributed files with their distributed labels,
image-level 70/15/15, stratified by class, seed 42 (`scripts/make_naive_split.py` ->
`data/splits/naive_split_seed42.csv`; the official split file is untouched). The model is the
one with the best *mean validation* macro-F1 on the clean protocol (test not used for the
choice); same configuration, seed 42; class weights recomputed on the naive training subset
with the same formula. Reported: naive-test metrics vs the clean-test metrics of the same
model, and accuracy on naive-test images with / without a copy (same duplicate cluster) in
naive-train.

**D18. Data source for this machine: Kaggle copy of the dataset** (the GitHub mirror of D1 was
too slow to download on this connection). Identity with the Stage 1 files is checked by the MD5
of all 3,264 files against `data/metadata/image_metadata_groups.csv` in `scripts/build_cache.py`.

## Stage 3 (9 Dec 2026)

**D19. Checkpoint per model and deployment model.** Each model is represented in Stage 3 (Grad-CAM,
application) by the seed with the best *validation* macro-F1 (`results/summary.json`):
EfficientNet-B0 s43 (0.967), ResNet50 s42 (0.964), ViT-B/16 s44 (0.962). Test results are not used
for this choice. Default model of the application: **EfficientNet-B0** - highest mean validation
macro-F1 of the three models (0.962, `results/rq3_selection.json`), test macro-F1 inside the bootstrap
CI of the best model (H2c), 4.0 M parameters (16 MB checkpoint) and the lowest CPU latency
(24 ms per image in Stage 2, `results/cost.json`; 45 ms with preprocessing and Grad-CAM in the app,
`results/app_latency.json`). Rejected as default: ViT-B/16 (best test macro-F1 by about one point,
but 7x slower on the CPU and a 327 MB checkpoint).

**D20. Explainability.** Own Grad-CAM implementation (`src/gradcam.py`, forward hook +
`torch.autograd.grad`, about 40 lines) instead of the `grad-cam` package, to keep the dependency list
short and the method explainable line by line. Target layers: ResNet50 `layer4[-1]`, EfficientNet-B0
`features[-1]` (both 7x7), ViT-B/16 `encoder.layers[-1].ln_1` (14x14 patch tokens, class token dropped).
The explained class is the class predicted at the logged test evaluation (fp32 re-computation agrees
for 424/425, 425/425, 425/425 images). Shortcut metric as in `docs/03_stage3/gradcam_spec.md`:
share of the CAM inside the head mask (pixel > 15) and in the 10 % border frame, compared with the
share a uniform map would give. Because Grad-CAM on ViT is less established and the ViT maps put much
mass on the background, attention rollout (Abnar & Zuidema, 2020) was added as a gradient-free
cross-check for ViT. Test images are only explained, never used to choose anything.

**D21. Checkpoint storage: GitHub Release instead of Google Drive.** Stage 2 planned Google Drive.
A Release of the public repository (`checkpoints-v1`) gives direct, stable download URLs without a
confirmation page for large files and without extra packages; it is free and keeps code and weights
in one place. Only the three checkpoints used by the application are published (about 433 MB);
all ten remain available from the author.

**D22. Application input.** The app takes a *file* (`gr.File`) rather than an image widget and
decodes it itself with `cv2.IMREAD_GRAYSCALE` - the same call as the training pipeline - so that an
uploaded dataset file gives pixel-identical input (test `test_same_preprocessing_as_training`) and
invalid files produce a clear message instead of a widget error. Example images are taken from the
user's local copy of the dataset, because the dataset is not redistributed with the code.
