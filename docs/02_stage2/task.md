# Stage 2 — task description

## From the assignment (pages 3–5)
**Objective:** train, validate and compare at least three deep learning models using a controlled
experimental setup.

Tasks:
1. Implement at least three models (recommended: ResNet50, EfficientNet-B0, ViT-B/16). Pretrained
   weights allowed if initialisation and fine-tuning procedure are documented.
2. Train all models on the same split under comparable evaluation conditions.
3. Document training configuration: image resolution, batch size, learning rate, optimiser, loss,
   epochs, hardware.
4. Address class imbalance; choose a suitable loss.
5. Record training and validation loss and performance across epochs.
6. Evaluate the final models on the held-out test set.
7. Compare models with appropriate metrics; explain strengths, weaknesses, computational costs.

Required metrics (multiclass): accuracy, macro-precision, macro-recall, macro-F1, confusion matrix,
one-vs-rest ROC-AUC; plus number of parameters and inference time. "Accuracy alone is not sufficient."

Submission:
- **Report 2:** model architectures, mathematical justification of the loss, training methodology,
  hyper-parameters, evaluation metrics, comparative analysis.
- **Presentation 2:** 10–12 slides — training process, learning curves, comparison table,
  confusion matrices, ROC/PR curves.
- **Code** for training and evaluation, **saved checkpoints**, **reproducible configs**.

Rubric (10): implementation & training 3 · evaluation & comparison 4 · report & presentation 3.
Details per item: `checklist.md`.

## Design already fixed in Report 1 (§6 "Proposed Methodology")
| Item | Plan |
|---|---|
| Data | `data/splits/split_seed42.csv` (1,973 / 426 / 425) |
| Preprocessing | greyscale → head crop → zero-pad to square → 224×224 (area / bicubic) → 3 channels → ImageNet normalisation |
| Augmentation (train only) | h-flip p=0.5; rotation ±15°; zoom 0.90–1.10; translation ±5 %; contrast 0.85–1.15; brightness ±8 % |
| Models | ResNet50 (~25.6 M), EfficientNet-B0 (~5.3 M), ViT-B/16 (~86 M); ImageNet-pretrained; new 4-output head; full fine-tuning |
| Loss | class-weighted cross-entropy (weights 0.80 / 0.87 / 2.33 / 0.85) |
| Optimiser | AdamW; lr 1e-4 CNNs, 5e-5 ViT; weight decay 1e-4 CNNs, 0.05 ViT |
| Schedule | cosine decay, 2 warm-up epochs |
| Batch / epochs | 32; ≤30 epochs; early stopping on val macro-F1, patience 5; keep best checkpoint |
| Repetitions | 3 seeds per model, mean ± sd |
| Hardware | 1× T4 (Kaggle / Colab), mixed precision |
| Evaluation | test used once; metrics above + 95 % bootstrap CI; error analysis by class and acquisition plane |
| RQ3 | best model retrained on a naive image-level random split of the raw 3,264 files (`data/metadata/image_metadata_groups.csv`), test score compared with the clean result |

Report 1 also says: if learning rates / weight decay are tuned, tuning uses validation only and
the same search budget for each model.

## Suggested order of work
1. Project structure, dependencies, dataset download.
2. Data pipeline reusing the Stage 1 preprocessing; check it reproduces `preprocessing_stats.json`.
3. Models, training loop with per-epoch logging and checkpointing; small CPU smoke run.
4. Evaluation script (metrics, confusion matrix, ROC/PR, params, inference time, CIs).
5. Train 3 models × 3 seeds on GPU; look at validation curves; then evaluate on test once.
6. Comparison tables and figures; RQ3 experiment; error analysis.
7. Report 2 (LaTeX, Stage 1 style) and Presentation 2 from the produced result files.
