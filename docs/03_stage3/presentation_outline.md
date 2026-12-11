# Final presentation — 15 slides (structure recommended by the assignment)
Built as PPTX by `scripts/build_slides_pptx.py` in a sober business style that matches the application
(white slides, thin dark-blue top rule, Bahnschrift titles, figures with their source; different from Presentations 1
and 2). The deployed model (EfficientNet-B0) is drawn in the accent colour, the other models in grey; class colours
are kept for the four class labels.

| # | Slide | Content / source |
|---|---|---|
| 1 | Title | Title, Bobur Jamoliddinov, Group 210-25 SIR, date (no supervisor). No "Variant 4" |
| 2 | Research problem and objectives | Task, why leakage matters, RQ1–RQ4 |
| 3 | Related work and gap | From Report 1: high accuracies, leaky protocols |
| 4 | Dataset and EDA | 3,264 → 2,824, class counts, 65.7 % test overlap |
| 5 | Preprocessing and augmentation | head crop, padding, 224 px; train-only augmentation |
| 6 | Three architectures | ResNet50 / EfficientNet-B0 / ViT-B/16, params, GMACs |
| 7 | Training configuration | weighted CE, AdamW, schedule, seeds, hardware |
| 8 | Comparative results | main table mean ± sd, CIs |
| 9 | Metrics, graphs, error analysis | confusion matrices, ROC/PR, learning curves, confused pairs |
| 10 | Grad-CAM results | correct vs incorrect, inside-head share |
| 11 | Application architecture and UI | diagram + screenshot |
| 12 | Live demonstration | switch to the app |
| 13 | GitHub structure and run instructions | tree + 3 commands |
| 14 | Paper contributions and conclusions | RQ answers with numbers |
| 15 | Limitations, future work, questions | |
