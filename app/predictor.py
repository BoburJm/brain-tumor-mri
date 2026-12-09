"""Prediction core of the application - independent of the user interface (tested in tests/test_app.py).

    image file -> greyscale -> Stage 1 preprocessing (src.preprocess.preprocess_gray, the function
    used to build the training cache) -> ImageNet normalisation (src.data.Normalizer, as in training)
    -> model.eval() -> softmax -> Grad-CAM for the predicted class (src.gradcam)

Checkpoints: <ckpt_dir>/<run>.pt (downloaded by scripts/download_checkpoints.py), verified against
the SHA-256 in results/checkpoints.csv. On the author's machine runs/<run>/best.pt is used as well.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import CLASS_NAMES, Normalizer  # noqa: E402
from src.gradcam import GradCAM, cam_shares, overlay, target_layer  # noqa: E402
from src.models import DISPLAY, build_model  # noqa: E402
from src.preprocess import preprocess_gray  # noqa: E402

# one checkpoint per model: the seed with the best validation macro-F1 (docs/decisions.md D19)
RUNS = {"efficientnet_b0": "efficientnet_b0_s43", "resnet50": "resnet50_s42", "vit_b_16": "vit_b_16_s44"}
DEFAULT_MODEL = "efficientnet_b0"
DEFAULT_CKPT_DIR = ROOT / "checkpoints"
MIN_SIDE = 64          # smaller images are still predicted, with a warning
MAX_ASPECT = 3.0       # width/height ratio beyond which a warning is shown
DOWNLOAD_HINT = "Run `python scripts/download_checkpoints.py` (see README, section Checkpoints)."


class InputError(ValueError):
    """Problem with the user's input; the message is shown to the user."""


class CheckpointError(RuntimeError):
    """Checkpoint missing or corrupted; the message is shown to the user."""


def expected_sha256():
    df = pd.read_csv(ROOT / "results" / "checkpoints.csv")
    return dict(zip(df.run, df.sha256))


def sha256_of(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _is_colour(bgr, tol=8):
    b, g, r = (bgr[:, :, i].astype(np.int16) for i in range(3))
    return bool(np.abs(b - g).max() > tol or np.abs(g - r).max() > tol)


def read_gray(source):
    """File path / bytes / numpy array -> (2-D uint8 greyscale image, was it a colour image).

    Files are decoded with cv2.IMREAD_GRAYSCALE - exactly as src.preprocess.preprocess() reads
    the training images - so an uploaded dataset file gives the same pixels as in training.
    Raises InputError."""
    if source is None:
        raise InputError("Upload an image first.")
    if isinstance(source, np.ndarray):
        img = source
        if img.dtype != np.uint8:                 # e.g. 16-bit or float arrays -> scale to 8 bit
            img = img.astype(np.float64)
            rng = img.max() - img.min()
            img = np.uint8(255 * (img - img.min()) / rng) if rng > 0 else np.zeros(img.shape[:2], np.uint8)
        colour = img.ndim == 3 and img.shape[2] >= 3 and _is_colour(img)
        if img.ndim == 3:
            if img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            elif img.shape[2] == 1:
                img = img[:, :, 0]
            else:
                raise InputError(f"Unsupported number of channels: {img.shape[2]}.")
    else:
        if isinstance(source, (str, Path)):
            path = Path(source)
            if not path.is_file():
                raise InputError(f"File not found: {path.name}")
            data = path.read_bytes()
        else:
            data = bytes(source)
        if len(data) == 0:
            raise InputError("The file is empty.")
        buf = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise InputError("This file is not a readable image (supported: JPEG, PNG, BMP, TIFF).")
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        colour = bgr is not None and _is_colour(bgr)
    if img.ndim != 2 or min(img.shape) < 2:
        raise InputError("The image is empty or has an unsupported shape.")
    return np.ascontiguousarray(img), bool(colour)


def input_warnings(gray, was_colour):
    w = []
    h, wd = gray.shape
    if min(h, wd) < MIN_SIDE:
        w.append(f"Very small image ({wd}x{h} px); the models were trained on 150-1,400 px MRI slices.")
    if max(h, wd) / min(h, wd) > MAX_ASPECT:
        w.append(f"Extreme aspect ratio ({wd}x{h}); the result is unreliable.")
    if gray.std() < 2:
        w.append("The image is almost uniform; there is nothing to classify.")
    if was_colour:
        w.append("Colour image converted to greyscale (MRI slices are greyscale).")
    return w


class Predictor:
    """Loads each model lazily once and keeps it; CPU by default, GPU if available."""

    def __init__(self, ckpt_dir=DEFAULT_CKPT_DIR, device=None, verify=True):
        self.ckpt_dir = Path(ckpt_dir)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.verify = verify
        self.models, self.cams, self.load_seconds = {}, {}, {}
        self.sha = expected_sha256()

    def checkpoint_path(self, name):
        run = RUNS[name]
        for p in (self.ckpt_dir / f"{run}.pt", ROOT / "runs" / run / "best.pt"):
            if p.is_file():
                return p
        raise CheckpointError(f"Checkpoint for {DISPLAY[name]} not found ({self.ckpt_dir / (run + '.pt')}). "
                              + DOWNLOAD_HINT)

    def load(self, name):
        if name not in RUNS:
            raise InputError(f"Unknown model: {name}")
        if name in self.models:
            return self.models[name]
        t0 = time.perf_counter()
        path = self.checkpoint_path(name)
        if self.verify and sha256_of(path) != self.sha[RUNS[name]]:
            raise CheckpointError(f"Checkpoint {path.name} is corrupted (SHA-256 mismatch). Delete it and "
                                  + DOWNLOAD_HINT[0].lower() + DOWNLOAD_HINT[1:])
        model = build_model(name, pretrained=False)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        try:
            model.to(self.device)
        except RuntimeError:                       # e.g. CUDA out of memory -> CPU
            self.device = torch.device("cpu")
            model.to(self.device)
        self.models[name] = model
        self.cams[name] = GradCAM(model, *target_layer(model, name))
        self.load_seconds[name] = time.perf_counter() - t0
        return model

    def predict(self, source, name=DEFAULT_MODEL):
        """Returns a dict: probabilities, predicted class, confidence, preprocessed image, Grad-CAM
        map and overlay, CAM shares, latency (ms), warnings. Raises InputError / CheckpointError."""
        gray, was_colour = read_gray(source)
        warnings = input_warnings(gray, was_colour)
        model = self.load(name)
        t0 = time.perf_counter()
        img = preprocess_gray(gray)                                    # Stage 1 preprocessing
        try:
            cam, logits = self._run(name, img)
        except torch.cuda.OutOfMemoryError:
            self.device = torch.device("cpu")
            model.to(self.device)
            cam, logits = self._run(name, img)
        latency = (time.perf_counter() - t0) * 1000
        prob = torch.softmax(logits.float(), 1)[0].cpu().numpy()
        k = int(prob.argmax())
        head, border = cam_shares(cam, img)
        return {"model": name, "run": RUNS[name], "probabilities": {c: float(p) for c, p in zip(CLASS_NAMES, prob)},
                "predicted": CLASS_NAMES[k], "confidence": float(prob[k]), "input": gray, "preprocessed": img, "cam": cam,
                "overlay": overlay(img, cam), "head_share": head, "border_share": border,
                "latency_ms": latency, "device": str(self.device), "warnings": warnings}

    def _run(self, name, img):
        x = Normalizer(self.device)(torch.from_numpy(img)[None])
        cam, logits = self.cams[name](x)                               # target = predicted class
        return cam[0].cpu().numpy(), logits


def model_card():
    """Short facts per model from the results files (no number typed by hand)."""
    s = json.loads((ROOT / "results" / "summary.json").read_text())["models"]
    cost = json.loads((ROOT / "results" / "cost.json").read_text())["models"]
    rows = []
    for m, run in RUNS.items():
        f1 = np.asarray(s[m]["macro_f1"], float)
        rows.append({"model": DISPLAY[m], "run": run, "test_macro_f1_mean": float(f1.mean()),
                     "test_macro_f1_sd": float(f1.std(ddof=1)), "params_m": cost[m]["parameters"] / 1e6,
                     "cpu_ms": cost[m]["cpu_latency_ms_b1_fp32"]})
    return rows
