"""Check the downloaded dataset against the Stage 1 audit and preprocess every file once.

    python scripts/build_cache.py --raw data/raw --out cache

1. every one of the 3,264 files listed in data/metadata/image_metadata_groups.csv must exist
   and have the same MD5 as in Stage 1 (otherwise the split would not mean the same images);
2. every file is preprocessed with src/preprocess.py (threads; OpenCV releases the GIL)
   into cache/images_224.npy (uint8, 3264 x 224 x 224) + cache/images_224_index.csv.
"""
import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CACHE_IMAGES, CACHE_INDEX          # noqa: E402
from src.preprocess import preprocess                    # noqa: E402
from src.utils import ROOT                               # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="cache")
    args = ap.parse_args()
    raw, out = ROOT / args.raw, ROOT / args.out
    meta = pd.read_csv(ROOT / "data/metadata/image_metadata_groups.csv")
    paths = meta.path.tolist()

    missing = [p for p in paths if not (raw / p).exists()]
    if missing:
        sys.exit(f"{len(missing)} files missing, e.g. {missing[:3]}")
    md5 = [hashlib.md5((raw / p).read_bytes()).hexdigest() for p in paths]
    bad = int((meta.md5 != pd.Series(md5)).sum())
    print(f"files: {len(paths)}, MD5 mismatches with Stage 1: {bad}")
    if bad:
        sys.exit("dataset differs from the one audited in Stage 1 - stop")

    with ThreadPoolExecutor(max_workers=8) as ex:
        imgs = list(ex.map(lambda p: preprocess(raw / p), paths))
    arr = np.stack(imgs).astype(np.uint8)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / CACHE_IMAGES, arr)
    pd.DataFrame({"path": paths}).to_csv(out / CACHE_INDEX, index=False)
    print(f"cache: {arr.shape} {arr.dtype}, {arr.nbytes / 2**20:.0f} MB -> {out / CACHE_IMAGES}")


if __name__ == "__main__":
    main()
