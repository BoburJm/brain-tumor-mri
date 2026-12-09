"""Application tests (app/predictor.py): same preprocessing as training, predictions equal to the
logged test predictions, error handling, Grad-CAM output. Tests that need the dataset (data/raw) or
the checkpoints (checkpoints/ or runs/) are skipped when these are missing."""
import cv2
import numpy as np
import pandas as pd
import pytest

import app.predictor as P
from src.data import CLASS_NAMES, CLASSES
from src.gradcam import GradCAM, target_layer
from src.models import build_model
from src.preprocess import preprocess
from src.utils import ROOT

RAW = ROOT / "data" / "raw"
need_data = pytest.mark.skipif(not (RAW / "Training").exists(), reason="dataset missing (data/README.md)")


def have_checkpoints():
    try:
        p = P.Predictor(device="cpu")
        return all(p.checkpoint_path(m) for m in P.RUNS)
    except P.CheckpointError:
        return False


need_ckpt = pytest.mark.skipif(not have_checkpoints(), reason="checkpoints missing (scripts/download_checkpoints.py)")


@pytest.fixture(scope="module")
def predictor():
    return P.Predictor(device="cpu")


@pytest.fixture(scope="module")
def test_images():
    """One test image per class, logged prediction of the deployment run."""
    split = pd.read_csv(ROOT / "data/splits/split_seed42.csv")
    test = split[split.subset == "test"]
    return [test[test.label == c].path.iloc[0] for c in CLASSES]


# ---- input handling (no model needed) -------------------------------------------------------------
def test_no_image():
    with pytest.raises(P.InputError, match="Upload an image first"):
        P.read_gray(None)


def test_not_an_image(tmp_path):
    f = tmp_path / "notes.jpg"
    f.write_text("this is not an image")
    with pytest.raises(P.InputError, match="not a readable image"):
        P.read_gray(f)
    with pytest.raises(P.InputError, match="empty"):
        P.read_gray(b"")


def test_corrupted_jpeg(tmp_path):
    ok, buf = cv2.imencode(".jpg", np.full((100, 100), 128, np.uint8))
    f = tmp_path / "broken.jpg"
    f.write_bytes(buf.tobytes()[:20])                 # truncated header
    with pytest.raises(P.InputError):
        P.read_gray(f)


def test_colour_and_small_image_warnings():
    rgb = np.zeros((40, 50, 3), np.uint8)
    rgb[..., 0] = 200                                   # clearly coloured (red)
    gray, colour = P.read_gray(rgb)
    assert gray.shape == (40, 50) and colour
    w = " ".join(P.input_warnings(gray, colour))
    assert "Colour image converted" in w and "Very small image" in w


def test_extreme_aspect_ratio_warning():
    w = " ".join(P.input_warnings(np.random.default_rng(0).integers(0, 255, (50, 400), dtype=np.uint8), False))
    assert "aspect ratio" in w


@need_data
def test_same_preprocessing_as_training(test_images):
    """An uploaded dataset file gives exactly the training pixels (src.preprocess.preprocess)."""
    for p in test_images:
        gray, colour = P.read_gray(RAW / p)
        assert np.array_equal(P.preprocess_gray(gray), preprocess(RAW / p))


# ---- checkpoints ----------------------------------------------------------------------------------
def test_missing_checkpoint(tmp_path, monkeypatch):
    p = P.Predictor(ckpt_dir=tmp_path, device="cpu")
    monkeypatch.setattr(P, "ROOT", tmp_path)            # no runs/ fallback either
    with pytest.raises(P.CheckpointError, match="download_checkpoints"):
        p.load("efficientnet_b0")


def test_corrupted_checkpoint(tmp_path):
    (tmp_path / f"{P.RUNS['efficientnet_b0']}.pt").write_bytes(b"not a checkpoint")
    p = P.Predictor(ckpt_dir=tmp_path, device="cpu")
    with pytest.raises(P.CheckpointError, match="SHA-256"):
        p.load("efficientnet_b0")


def test_unknown_model(predictor):
    with pytest.raises(P.InputError):
        predictor.load("alexnet")


# ---- predictions ----------------------------------------------------------------------------------
@need_data
@need_ckpt
@pytest.mark.parametrize("name", list(P.RUNS))
def test_prediction_matches_logged_test_prediction(predictor, test_images, name):
    """The app pipeline (CPU, fp32) reproduces the predictions logged at the single test evaluation
    (GPU, mixed precision) - same preprocessing, same weights, same class order."""
    logged = pd.read_csv(ROOT / "runs" / P.RUNS[name] / "test_predictions.csv").set_index("path") \
        if (ROOT / "runs" / P.RUNS[name]).exists() else None
    for p in test_images:
        r = predictor.predict(RAW / p, name)
        prob = np.array([r["probabilities"][c] for c in CLASS_NAMES])
        assert abs(prob.sum() - 1) < 1e-5
        assert r["cam"].shape == (224, 224) and 0 <= r["cam"].min() and r["cam"].max() <= 1
        assert r["overlay"].shape == (224, 224, 3) and r["preprocessed"].shape == (224, 224)
        if logged is not None:
            ref = logged.loc[p, [f"p_{c}" for c in CLASSES]].to_numpy(float)
            assert np.abs(prob - ref).max() < 0.02
            assert CLASS_NAMES.index(r["predicted"]) == int(logged.loc[p, "pred"])


@need_ckpt
def test_gradcam_depends_on_class(predictor):
    """Sanity: the map for another class differs from the map for the predicted class."""
    import torch
    from src.data import Normalizer
    model = predictor.load("resnet50")
    rng = np.random.default_rng(0)
    img = (rng.random((224, 224)) * 255).astype(np.uint8)
    x = Normalizer(predictor.device)(torch.from_numpy(img)[None])
    cam = predictor.cams["resnet50"]
    a, logits = cam(x)
    b, _ = cam(x, target=[(int(logits.argmax()) + 1) % 4])
    assert not torch.allclose(a, b)


def test_gradcam_random_model_runs():
    """Grad-CAM works on every architecture (randomly initialised, no checkpoint needed)."""
    import torch
    for name in P.RUNS:
        m = build_model(name, pretrained=False).eval()
        cam, logits = GradCAM(m, *target_layer(m, name))(torch.zeros(2, 3, 224, 224))
        assert cam.shape == (2, 224, 224) and logits.shape == (2, 4)
