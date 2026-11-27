"""The Stage 2 pipeline must reproduce the Stage 1 preprocessing numbers exactly
(data/metadata/preprocessing_stats.json, Report 1 Section 5.4). Needs data/raw and cache/."""
import json

import numpy as np
import pandas as pd
import pytest

from src.data import ImageCache
from src.preprocess import BG_THR, crop_to_head, preprocess
from src.utils import ROOT

RAW, CACHE = ROOT / "data/raw", ROOT / "cache"
STATS = json.loads((ROOT / "data/metadata/preprocessing_stats.json").read_text())
pytestmark = pytest.mark.skipif(not (RAW / "Training").exists() or not (CACHE / "images_224.npy").exists(),
                                reason="dataset or cache missing (scripts/build_cache.py)")


@pytest.fixture(scope="module")
def split():
    return pd.read_csv(ROOT / "data/splits/split_seed42.csv")


@pytest.fixture(scope="module")
def cache():
    return ImageCache(CACHE)


def test_cache_equals_preprocess(split, cache):
    for p in split.path.sample(20, random_state=0):
        assert np.array_equal(cache.get([p])[0], preprocess(RAW / p))


def test_background_share_and_crop(split, cache):
    import cv2
    x = cache.get(split.path.tolist())
    after = (x <= BG_THR).mean(axis=(1, 2))
    assert round(float(np.median(after)), 3) == STATS["background_share_after"]
    split = split.assign(after=after)
    for c, t in split.groupby("label"):
        assert round(float(t.after.median()), 3) == STATS["by_class"][c]["after"]
    before, share = [], []
    for p in split.path:
        g = cv2.imread(str(RAW / p), 0)
        before.append((g <= BG_THR).mean()); share.append(crop_to_head(g).size / g.size)
    share = np.array(share)
    assert round(float(np.median(before)), 3) == STATS["background_share_before"]
    assert int((share < 0.999).sum()) == STATS["images_cropped"]
    assert round(float(np.median(share)), 3) == STATS["median_crop_share"]


def test_train_mean_std(split, cache):
    x = cache.get(split[split.subset == "train"].path.tolist()).astype(np.float32) / 255
    assert [round(float(x.mean()), 4), round(float(x.std()), 4)] == STATS["train_mean_std_0_1"]
