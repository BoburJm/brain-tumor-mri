"""Stage 1 - step 5: preprocessing / augmentation definition and illustration.

Usage: python preprocess_demo.py <dataset_root> <out_dir> <fig_dir>
"""
import sys, json
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out, figd = sys.argv[1], sys.argv[2], sys.argv[3]
IMG_SIZE, MARGIN, BG_THR = 224, 0.03, 15
INK, MUTED = "#0b0b0b", "#52514e"
NAME = {"glioma_tumor": "Glioma", "meningioma_tumor": "Meningioma", "pituitary_tumor": "Pituitary", "no_tumor": "No tumor"}
COL = {"glioma_tumor": "#2a78d6", "meningioma_tumor": "#eb6834", "pituitary_tumor": "#1baf7a", "no_tumor": "#eda100"}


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


def preprocess(path, size=IMG_SIZE):
    """Deterministic preprocessing used for train, validation and test."""
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    sq = pad_to_square(crop_to_head(gray))
    interp = cv2.INTER_AREA if sq.shape[0] > size else cv2.INTER_CUBIC
    return cv2.resize(sq, (size, size), interpolation=interp)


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


sp = pd.read_csv(f"{out}/split_seed42.csv")
# ---- effect of preprocessing on the whole clean set ------------------------
before, after, crop_share = [], [], []
for p in sp.path:
    g = cv2.imread(f"{root}/{p}", 0)
    c = crop_to_head(g)
    x = preprocess(f"{root}/{p}")
    before.append((g <= BG_THR).mean()); after.append((x <= BG_THR).mean()); crop_share.append(c.size / g.size)
sp["bg_before"], sp["bg_after"], sp["crop_share"] = before, after, crop_share
res = dict(image_size=IMG_SIZE, background_share_before=round(float(np.median(before)), 3),
           background_share_after=round(float(np.median(after)), 3),
           images_cropped=int((sp.crop_share < 0.999).sum()), fallback_full_frame=int((sp.crop_share >= 0.999).sum()),
           median_crop_share=round(float(np.median(crop_share)), 3),
           by_class={c: dict(before=round(float(t.bg_before.median()), 3), after=round(float(t.bg_after.median()), 3))
                     for c, t in sp.groupby("label")})
# dataset mean / std of the preprocessed TRAIN subset (single channel, 0-1 scale)
tr = sp[sp.subset == "train"].path
acc = np.stack([preprocess(f"{root}/{p}").astype(np.float32) / 255 for p in tr])
res["train_mean_std_0_1"] = [round(float(acc.mean()), 4), round(float(acc.std()), 4)]
json.dump(res, open(f"{out}/preprocessing_stats.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# ---- Fig 8: pipeline illustration ------------------------------------------
rng = np.random.default_rng(11)
ex = [sp[(sp.label == c)].sample(1, random_state=5).path.iloc[0] for c in ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]]
fig, axes = plt.subplots(4, 6, figsize=(7.4, 4.9))
heads = ["original", "head crop", "square pad + 224 x 224", "augmented", "augmented", "augmented"]
for r, p in enumerate(ex):
    g = cv2.imread(f"{root}/{p}", 0); c = crop_to_head(g); x = preprocess(f"{root}/{p}")
    for k, im in enumerate([g, c, x] + [augment(x, rng) for _ in range(3)]):
        ax = axes[r, k]; ax.imshow(im, cmap="gray", vmin=0, vmax=255); ax.axis("off")
        ax.set_title((heads[k] + "\n" if r == 0 else "") + f"{im.shape[1]}x{im.shape[0]}", fontsize=6.5, color=MUTED, pad=2)
    axes[r, 0].text(-0.1, 0.5, NAME[p.split("/")[1]], transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right",
                    fontsize=8, color=INK, fontweight="bold")
plt.subplots_adjust(wspace=0.05, hspace=0.22, left=0.05, right=1, top=0.93, bottom=0)
plt.savefig(f"{figd}/fig8_preprocessing.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close()

# ---- Fig 9: acquisition plane (manual labels on a random sample) -----------
try:
    o = pd.read_csv(f"{out}/orientation_sample_labels.csv")
    t = o.groupby(["label", "plane"]).size().unstack(fill_value=0)
    CL = ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]
    shade = {"axial": 1.0, "coronal": 0.62, "sagittal": 0.32}
    fig, ax = plt.subplots(figsize=(7.4, 2.1))
    for i, c in enumerate(CL):
        left = 0
        for pl in ["axial", "coronal", "sagittal"]:
            v = 100 * t.loc[c, pl] / t.loc[c].sum()
            ax.barh(3 - i, v, left=left, height=0.6, color=COL[c], alpha=shade[pl], edgecolor="white", linewidth=1.5)
            ax.text(left + v / 2, 3 - i, f"{pl} {int(v + 0.5)}%", ha="center", va="center", fontsize=7, color=INK)
            left += v
    ax.set_yticks(range(4)[::-1], [NAME[c] for c in CL]); ax.set_xlim(0, 100); ax.set_xlabel("% of sampled images (n = 48 per class)")
    for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9, labelcolor=MUTED); ax.tick_params(axis="x", labelsize=8, labelcolor=MUTED)
    ax.xaxis.label.set_color(MUTED); ax.xaxis.label.set_size(9)
    plt.tight_layout(); plt.savefig(f"{figd}/fig9_orientation.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close()
except FileNotFoundError:
    print("orientation labels not found - skipping Fig 9")
