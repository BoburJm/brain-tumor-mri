"""Stage 1 - step 1: scan every image and record per-image metadata.

Usage: python eda_scan.py <dataset_root> <out_csv>
"""
import sys, os, hashlib
import numpy as np
import pandas as pd
import cv2
import imagehash
from PIL import Image

root, out_csv = sys.argv[1], sys.argv[2]
rows = []
for split in ["Training", "Testing"]:
    for cls in sorted(os.listdir(os.path.join(root, split))):
        d = os.path.join(root, split, cls)
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            with open(p, "rb") as f:
                raw = f.read()
            im = Image.open(p)
            mode = im.mode
            w, h = im.size
            rgb = np.asarray(im.convert("RGB"))
            is_gray = bool((rgb[..., 0] == rgb[..., 1]).all() and (rgb[..., 1] == rgb[..., 2]).all())
            g = np.asarray(im.convert("L"))
            # foreground (head) bounding box, threshold on intensity
            mask = g > 15
            ys, xs = np.where(mask)
            if len(xs):
                bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            else:
                bw, bh = 0, 0
            g256 = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
            rows.append(dict(
                split=split, cls=cls, file=fn, path=os.path.relpath(p, root),
                bytes=len(raw), width=w, height=h, mode=mode, is_gray=is_gray,
                md5=hashlib.md5(raw).hexdigest(),
                pix_md5=hashlib.md5(g.tobytes() + str(g.shape).encode()).hexdigest(),
                phash=str(imagehash.phash(im, hash_size=8)),
                dhash=str(imagehash.dhash(im, hash_size=8)),
                mean=float(g.mean()), std=float(g.std()),
                dark_frac=float((g <= 15).mean()),
                bbox_frac=float(bw * bh) / float(w * h),
                lap_var=float(cv2.Laplacian(g256, cv2.CV_64F).var()),
            ))
df = pd.DataFrame(rows)
df.to_csv(out_csv, index=False)
print(len(df), "images scanned ->", out_csv)
