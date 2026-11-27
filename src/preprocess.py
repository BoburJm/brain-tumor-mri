"""Stage 1 preprocessing and augmentation (Report 1, Sections 5.4 and 5.5).

The four functions below are copied from docs/01_stage1/code/preprocess_demo.py without
changes to their logic or parameters. Stage 2 must use exactly this pipeline; the test
tests/test_preprocess.py checks that it reproduces data/metadata/preprocessing_stats.json.
The only additions are an explicit error for unreadable files and `preprocess_gray`,
which lets the Stage 3 application preprocess an image that is already in memory.
"""
import cv2
import numpy as np

IMG_SIZE, MARGIN, BG_THR = 224, 0.03, 15


def crop_to_head(gray, thr=BG_THR, margin=MARGIN):
    """Crop to the bounding box of the largest bright connected component (the head)."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    mask = (blur > thr).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return gray
    x, y, w, h = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if w * h < 0.10 * gray.size:            # implausibly small -> keep the full frame
        return gray
    m = int(margin * max(w, h))
    y0, y1 = max(0, y - m), min(gray.shape[0], y + h + m)
    x0, x1 = max(0, x - m), min(gray.shape[1], x + w + m)
    return gray[y0:y1, x0:x1]


def pad_to_square(gray):
    h, w = gray.shape
    s = max(h, w)
    canvas = np.zeros((s, s), gray.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = gray
    return canvas


def preprocess_gray(gray, size=IMG_SIZE):
    """Head crop -> square padding -> resize, for a greyscale uint8 image already in memory."""
    sq = pad_to_square(crop_to_head(gray))
    interp = cv2.INTER_AREA if sq.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(sq, (size, size), interpolation=interp)


def preprocess(path, size=IMG_SIZE):
    """Deterministic preprocessing used for train, validation and test."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"cannot read image: {path}")
    return preprocess_gray(gray, size)


def augment(img, rng):
    """Training-only augmentation (label preserving)."""
    if rng.random() < 0.5:
        img = img[:, ::-1]                                     # horizontal flip
    ang = rng.uniform(-15, 15); sc = rng.uniform(0.90, 1.10)   # rotation, zoom
    tx, ty = rng.uniform(-0.05, 0.05, 2) * img.shape[0]        # translation
    M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), ang, sc); M[:, 2] += (tx, ty)
    img = cv2.warpAffine(np.ascontiguousarray(img), M, img.shape[::-1], flags=cv2.INTER_LINEAR, borderValue=0)
    a, b = rng.uniform(0.85, 1.15), rng.uniform(-0.08, 0.08) * 255   # contrast, brightness
    return np.clip(a * img.astype(np.float32) + b, 0, 255).astype(np.uint8)
