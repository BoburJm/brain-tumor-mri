# Teacher feedback log

The assignment requires that feedback from each stage is incorporated into the next one.
Write the feedback down verbatim (or as close as possible), then how and where it was addressed.

## Stage 1 (submitted 11 Nov 2026)

| # | Feedback | Action taken | Where (file / report section) |
|---|---|---|---|
| 1 | Oral feedback only: the work was clear; no specific remarks or requested changes. | No correction needed; Stage 2 follows the Stage 1 design unchanged (deviations only where the implementation required them: `docs/decisions.md` D11–D18). | Report 2, Section 1 |

## Stage 2

| # | Feedback | Action taken | Where |
|---|---|---|---|
| 1 | At the code demonstration (27 Nov 2026) the teacher asked which activation function the models use; the question was not answered. | Activation functions checked in the model objects (`src/models.py`, torchvision): ResNet50 ReLU; EfficientNet-B0 SiLU (Swish) with sigmoid gates in the squeeze-and-excitation blocks; ViT-B/16 GELU in the encoder MLPs (softmax inside attention); all heads are linear (logits) followed by softmax, which is part of the cross-entropy loss in training and applied explicitly at inference. | Final report, Section 5 (table of activation functions); `docs/03_stage3/defense_prep.md` |
