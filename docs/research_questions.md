# Research questions

| RQ | Question | Stage | Evidence / output |
|---|---|---|---|
| RQ1 | How much redundancy and train–test leakage does the dataset contain, and what does a leakage-free version look like? | 1 (answered) | Report 1; `data/metadata/audit.json`; 440 redundant files, 259/394 test images duplicated in train, 2 label conflicts; clean set 2,824 |
| RQ2 | How do ResNet50, EfficientNet-B0 and ViT-B/16 compare (macro-F1, per-class errors, cost) on the de-duplicated, group-split data? | 2 (answered) | Report 2 §7–8; `results/summary.json`, `results/tables/`, `results/figures/` |
| RQ3 | How much does a naive image-level split inflate the reported score? | 2 (answered) | Report 2 §7.7; run `efficientnet_b0_naive_s42`, `data/splits/naive_split_seed42.csv` |
| RQ4 | Do the models attend to the lesion/brain or to shortcuts (borders, background, image size artefacts)? | 3 | Grad-CAM on correct and incorrect predictions |

## Hypotheses (write them before seeing test results; keep them even if wrong)
- H2a: With ImageNet-1k pretraining only and ~2,000 training images, ViT-B/16 does **not**
  outperform the CNNs by more than the seed variation.
- H2b: Glioma ↔ meningioma is the most frequent confusion for all models.
- H2c: EfficientNet-B0 reaches macro-F1 within the bootstrap CI of the best model at a
  fraction of the cost → best candidate for the CPU application in Stage 3.
- H3: The naive split reports a clearly higher score, and the gain is concentrated in
  naive-test images that have a duplicate in naive-train.

## Outcome (Stage 2, 25 Nov 2026 — numbers in `results/numbers.tex`, discussion in Report 2 §8)
- H2a: not supported — ViT-B/16 led in every seed by more than the seed sd, but by a small
  margin inside the bootstrap CIs (McNemar significant in 1 of 9 tests); validation ranked
  EfficientNet-B0 first.
- H2b: supported for all models; about 40–50 % of these confusions come from 14 glioma images
  of the official Testing folder.
- H2c: supported — EfficientNet-B0's mean macro-F1 lies inside the CI of all three ViT runs.
- H3: partly supported — headline gain small, but every leaked naive-test image was correct.
