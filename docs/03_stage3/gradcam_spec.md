# Explainability spec (RQ4: do the models look at the brain/lesion or at shortcuts?)

## Method
Grad-CAM (Selvaraju et al., ICCV 2017): weights = global-average-pooled gradients of the class
score w.r.t. a feature map; map = ReLU(weighted sum of channels); upsample to 224×224; overlay on
the preprocessed input. The `grad-cam` package (jacobgil/pytorch-grad-cam) can be used, or a
~40-line own implementation with forward/backward hooks; say which in the report.

## Target layers (torchvision models)
| Model | Target layer | Note |
|---|---|---|
| ResNet50 | `model.layer4[-1]` | 7×7 map |
| EfficientNet-B0 | `model.features[-1]` | 7×7 map, 1280 channels |
| ViT-B/16 | `model.encoder.layers[-1].ln_1` | tokens → drop class token → reshape 196 tokens to 14×14 (reshape_transform). Grad-CAM on ViT is less established; optionally add attention rollout and say so |

Verify the layer names against the actual model objects before use.

## Sanity checks (report them)
- Map for the predicted class differs from the map for another class.
- A model with randomly initialised weights gives unstructured maps (Adebayo et al. style check, one example).
- Same image, same model → identical map (determinism).

## Quantitative shortcut test
No tumour masks exist in this dataset, so measure *where* attention goes:
- head mask = preprocessed image > 15 (same threshold as the Stage 1 head crop);
- **inside-head share** = sum of CAM inside the mask / total CAM;
- **border share** = CAM in the outer 10 % frame of the image.
Report mean ± sd per model on the whole test set, split into correct vs incorrect predictions.
A low inside-head share or high border share = evidence of shortcut learning.

## Figures (results/figures/gradcam/)
- Per model: grid of 8 correct and 8 incorrect test images (input | overlay, true / predicted / p).
- Same 6 images across the 3 models side by side.
- The 2 correct + 2 incorrect defense cases, large.
Use the best-seed checkpoint of each model (state which seed).
