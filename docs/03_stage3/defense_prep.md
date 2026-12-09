# Defense preparation

## Demo script (≈3 min, rehearse twice, works offline)
1. `python app/app.py` (checkpoints already downloaded) → open the local URL.
2. Pick a sample image → choose the deployment model → Predict → read out class, probability, latency.
3. Show the Grad-CAM overlay; switch model; show how the map changes.
4. Upload an invalid file → show the error message.
5. Open `app/app.py` / the predict function: where the checkpoint is loaded, where preprocessing
   is called, where softmax and Grad-CAM are computed.

## 2 correct + 2 incorrect predictions (prepare in advance, from the test set)
For each: image, true / predicted class, probability, Grad-CAM; one sentence of explanation
(e.g. attention on lesion region; attention on skull/border; ambiguous glioma vs meningioma).
Store them in `results/figures/gradcam/defense_cases.png` and in backup slides.

## GitHub walkthrough
Tree → README sections → `pip install -r requirements.txt` in a fresh venv → download checkpoints → run.

## Likely questions
- Why is your accuracy lower than published 95–99 %? → leakage in the official split (RQ3 numbers).
- How does Grad-CAM work, which layer, why that layer? What does it NOT show?
- Why this model in the app? → macro-F1 vs CPU latency trade-off (numbers).
- How do you know there's no leakage? Why macro-F1? How were weights derived?
- What happens with a non-MRI image? (model can't know; warning shown)
- What would you need for clinical use? (patient-level data, external validation, regulatory)
