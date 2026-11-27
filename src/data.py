"""Data pipeline: split file -> cached preprocessed images -> PyTorch datasets.

All 3,264 distributed files are preprocessed once (src/preprocess.py) and stored as one
uint8 array (cache/images_224.npy, about 164 MB) by scripts/build_cache.py. Training then
only applies the Stage 1 augmentation to cached 224 x 224 images, which keeps an epoch fast.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .preprocess import augment

# class index order = alphabetical folder names (same order as the class weights in Report 1)
CLASSES = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
CLASS_NAMES = ["Glioma", "Meningioma", "No tumor", "Pituitary"]
CLASS_COLORS = ["#2a78d6", "#eb6834", "#eda100", "#1baf7a"]   # same colours as Stage 1 figures

# ImageNet statistics expected by the pretrained weights (Report 1, Section 5.4, step 5)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

CACHE_IMAGES = "images_224.npy"
CACHE_INDEX = "images_224_index.csv"


class ImageCache:
    """Preprocessed 224 x 224 uint8 images of all distributed files, looked up by relative path."""

    def __init__(self, cache_dir):
        cache_dir = Path(cache_dir)
        self.images = np.load(cache_dir / CACHE_IMAGES)
        paths = pd.read_csv(cache_dir / CACHE_INDEX)["path"].tolist()
        self.row = {p: i for i, p in enumerate(paths)}

    def get(self, paths):
        return self.images[[self.row[p] for p in paths]]


def read_split(split_csv):
    """Split table with a `y` column (class index). Columns used: path, label, subset."""
    df = pd.read_csv(split_csv)
    df["y"] = df["label"].map({c: i for i, c in enumerate(CLASSES)})
    if df["y"].isna().any():
        raise ValueError(f"unknown labels in {split_csv}: {set(df.label) - set(CLASSES)}")
    df["y"] = df["y"].astype(int)
    return df


def class_weights(y_train, k=len(CLASSES)):
    """Inverse-frequency weights w_c = N / (K * n_c) on the training subset (Report 1, Eq. 1)."""
    counts = np.bincount(y_train, minlength=k)
    return len(y_train) / (k * counts)


class MRIDataset(torch.utils.data.Dataset):
    """Returns (uint8 image tensor 224 x 224, class index). Augmentation only if train=True.

    The random generator is owned by the dataset and the loader runs in the main process
    (num_workers=0), so a run is reproducible from its seed.
    """

    def __init__(self, images, labels, train=False, seed=0):
        self.images, self.labels = images, np.asarray(labels, dtype=np.int64)
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = self.images[i]
        if self.train:
            img = augment(img, self.rng)
        return torch.from_numpy(np.ascontiguousarray(img)), int(self.labels[i])


class Normalizer:
    """uint8 batch (B, H, W) on the GPU -> float (B, 3, H, W): scale to [0, 1], copy the grey
    channel three times, ImageNet normalisation."""

    def __init__(self, device, channels_last=False):
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
        self.device, self.channels_last = device, channels_last

    def __call__(self, x_uint8):
        x = x_uint8.to(self.device, non_blocking=True).float().div_(255.0)
        x = x.unsqueeze(1).expand(-1, 3, -1, -1)
        x = (x - self.mean) / self.std
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        return x


def make_loaders(split_csv, cache, batch_size, seed, eval_batch_size=64,
                 subsets=("train", "val"), limit=None):
    """Loaders for the requested subsets of one split file. Returns (loaders, frames).

    The test subset is only requested by src/evaluate.py (test = final hold-out, used once).
    `limit` keeps the first N images of each subset (smoke tests only).
    """
    df = read_split(split_csv)
    frames = {s: df[df.subset == s].reset_index(drop=True) for s in subsets}
    if limit:
        frames = {s: f.sample(n=min(limit, len(f)), random_state=0).reset_index(drop=True)
                  for s, f in frames.items()}
    g = torch.Generator().manual_seed(seed)
    loaders = {}
    for s, f in frames.items():
        ds = MRIDataset(cache.get(f.path.tolist()), f.y.values, train=(s == "train"), seed=seed)
        loaders[s] = torch.utils.data.DataLoader(
            ds, batch_size=batch_size if s == "train" else eval_batch_size,
            shuffle=(s == "train"), generator=g if s == "train" else None,
            num_workers=0, pin_memory=True, drop_last=False)
    return loaders, frames
