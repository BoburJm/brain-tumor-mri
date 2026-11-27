"""Stage 1 - step 4: statistics tables and figures for the report.

Usage: python make_figures.py <dataset_root> <out_dir> <fig_dir>
"""
import sys, json
import numpy as np, pandas as pd, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score, accuracy_score

root, out, figd = sys.argv[1], sys.argv[2], sys.argv[3]
df = pd.read_csv(f"{out}/image_metadata_groups.csv")
sp = pd.read_csv(f"{out}/split_seed42.csv")
audit = json.load(open(f"{out}/audit.json"))
CL = ["glioma_tumor", "meningioma_tumor", "pituitary_tumor", "no_tumor"]
NAME = {"glioma_tumor": "Glioma", "meningioma_tumor": "Meningioma", "pituitary_tumor": "Pituitary", "no_tumor": "No tumor"}
COL = {"glioma_tumor": "#2a78d6", "meningioma_tumor": "#eb6834", "pituitary_tumor": "#1baf7a", "no_tumor": "#eda100"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 200,
                     "savefig.bbox": "tight", "savefig.facecolor": "white"})
stats = {}

# ---------- Fig 1: class distribution raw vs clean -------------------------
raw_tr = df[df.split == "Training"].cls.value_counts()
raw_te = df[df.split == "Testing"].cls.value_counts()
clean = sp.label.value_counts()
fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
x = np.arange(4)
ax = axes[0]
b1 = ax.bar(x, [raw_tr[c] for c in CL], width=0.62, color=[COL[c] for c in CL], edgecolor="white", linewidth=1.5)
b2 = ax.bar(x, [raw_te[c] for c in CL], width=0.62, bottom=[raw_tr[c] for c in CL], color=[COL[c] for c in CL],
            alpha=0.45, edgecolor="white", linewidth=1.5)
for i, c in enumerate(CL):
    ax.text(i, raw_tr[c] / 2, f"{raw_tr[c]}", ha="center", va="center", color=INK if c == "no_tumor" else "white", fontsize=8, fontweight="bold")
    ax.text(i, raw_tr[c] + raw_te[c] + 12, f"{raw_tr[c] + raw_te[c]}", ha="center", color=INK, fontsize=9)
ax.set_title("As distributed (3,264 files)"); ax.set_xticks(x, [NAME[c] for c in CL]); ax.set_ylabel("images")
ax.text(0.99, 0.97, "dark = Training folder\nlight = Testing folder", transform=ax.transAxes, ha="right", va="top", fontsize=7, color=MUTED)
ax = axes[1]
ax.bar(x, [clean[c] for c in CL], width=0.62, color=[COL[c] for c in CL], edgecolor="white", linewidth=1.5)
for i, c in enumerate(CL):
    ax.text(i, clean[c] + 12, f"{clean[c]}", ha="center", color=INK, fontsize=9)
    ax.text(i, clean[c] / 2, f"{100 * clean[c] / len(sp):.1f}%", ha="center", va="center", color=INK if c == "no_tumor" else "white", fontsize=8, fontweight="bold")
ax.set_title(f"After de-duplication ({len(sp):,} unique images)"); ax.set_xticks(x, [NAME[c] for c in CL])
for a in axes: a.yaxis.grid(True, color=GRID, linewidth=0.6); a.set_axisbelow(True); a.set_ylim(0, 1060)
plt.tight_layout(); plt.savefig(f"{figd}/fig1_class_distribution.png"); plt.close()
stats["raw_counts"] = {c: dict(training=int(raw_tr[c]), testing=int(raw_te[c]), total=int(raw_tr[c] + raw_te[c])) for c in CL}
stats["imbalance_ratio_raw"] = round(max(raw_tr[c] + raw_te[c] for c in CL) / min(raw_tr[c] + raw_te[c] for c in CL), 2)
stats["imbalance_ratio_clean"] = round(clean.max() / clean.min(), 2)

# ---------- Fig 2: image dimensions ----------------------------------------
df["size"] = df.width.astype(str) + "x" + df.height.astype(str)
df["aspect"] = df.width / df.height
stats["dimensions"] = dict(
    unique_sizes=int(df["size"].nunique()), share_512=round(float((df["size"] == "512x512").mean()), 4),
    width=[int(df.width.min()), int(df.width.median()), int(df.width.max())],
    height=[int(df.height.min()), int(df.height.median()), int(df.height.max())],
    square_share=round(float((df.width == df.height).mean()), 4),
    aspect=[round(float(df.aspect.min()), 3), round(float(df.aspect.max()), 3)],
    smaller_than_224=int(((df.width < 224) | (df.height < 224)).sum()),
    top_sizes=df["size"].value_counts().head(6).to_dict(),
    share_512_by_class={c: round(float((df[df.cls == c]["size"] == "512x512").mean()), 4) for c in CL},
    share_512_by_folder_class={f"{s}/{c}": round(float((t["size"] == "512x512").mean()), 4) for (s, c), t in df.groupby(["split", "cls"])},
    median_side_by_class={c: [int(df[df.cls == c].width.median()), int(df[df.cls == c].height.median())] for c in CL})
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for c in CL:
    t = df[df.cls == c]
    ax.scatter(t.width, t.height, s=9, color=COL[c], alpha=0.55, linewidths=0, label=NAME[c])
ax.plot([150, 1450], [150, 1450], color=MUTED, linewidth=0.6, linestyle=":")
ax.set_xlabel("width (px)"); ax.set_ylabel("height (px)"); ax.set_title("Image dimensions (every file)")
ax.legend(frameon=False, fontsize=7.5, loc="upper left", markerscale=1.8)
ax.annotate("512 x 512\n(71.7% of files)", (512, 512), (760, 330), fontsize=7.5, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
ax = axes[1]
sh = [100 * stats["dimensions"]["share_512_by_class"][c] for c in CL]
ax.barh(np.arange(4)[::-1], sh, height=0.6, color=[COL[c] for c in CL], edgecolor="white")
for i, (c, v) in enumerate(zip(CL, sh)):
    ax.text(v + 1.5, 3 - i, f"{v:.1f}%", va="center", color=INK, fontsize=8.5)
ax.set_yticks(np.arange(4)[::-1], [NAME[c] for c in CL]); ax.set_xlim(0, 115); ax.set_xlabel("% of class stored at 512 x 512")
ax.set_title("Resolution depends on the class"); ax.xaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(f"{figd}/fig2_dimensions.png"); plt.close()

# ---------- metadata-only baseline (shortcut check) -------------------------
cl = df.loc[df.path.isin(sp.path)].copy()
X = cl[["width", "height"]].values
y = cl.cls.values
skf = StratifiedKFold(5, shuffle=True, random_state=42)
pred = cross_val_predict(RandomForestClassifier(200, random_state=42, n_jobs=2), X, y, cv=skf)
yb = (y == "no_tumor")
predb = cross_val_predict(RandomForestClassifier(200, random_state=42, n_jobs=2), X, yb, cv=skf)
stats["metadata_only_baseline"] = dict(
    features="image width and height only (no pixel content)", n=int(len(cl)),
    four_class_accuracy=round(float(accuracy_score(y, pred)), 4),
    four_class_balanced_accuracy=round(float(balanced_accuracy_score(y, pred)), 4),
    tumor_vs_no_tumor_balanced_accuracy=round(float(balanced_accuracy_score(yb, predb)), 4),
    majority_class_accuracy=round(float(pd.Series(y).value_counts(normalize=True).max()), 4))

# ---------- Fig 3: intensity / quality --------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
for ax, col, lab in zip(axes, ["mean", "dark_frac", "lap_var"],
                        ["mean grey level (0-255)", "share of background pixels", "sharpness (Laplacian variance)"]):
    data = [cl[cl.cls == c][col].values for c in CL]
    if col == "lap_var": data = [np.clip(d, 0, 1500) for d in data]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, markerfacecolor=MUTED, markeredgecolor="none", alpha=0.5),
                    medianprops=dict(color=INK, linewidth=1.2), whiskerprops=dict(color=MUTED, linewidth=0.8),
                    capprops=dict(color=MUTED, linewidth=0.8))
    for p, c in zip(bp["boxes"], CL): p.set(facecolor=COL[c], edgecolor="white", alpha=0.9)
    ax.set_xticks(range(1, 5), ["Glioma", "Mening.", "Pituit.", "No tum."], fontsize=7.5)
    ax.set_title(lab, fontsize=8.5); ax.yaxis.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
plt.tight_layout(); plt.savefig(f"{figd}/fig3_intensity_quality.png"); plt.close()
q = cl.groupby("cls")[["mean", "std", "dark_frac", "bbox_frac", "lap_var"]].median().round(2)
stats["quality_median_by_class"] = q.loc[CL].to_dict("index")
lo = cl.lap_var.quantile(0.05)
stats["quality"] = dict(lap_var_p5=round(float(lo), 1), low_sharpness_by_class=cl[cl.lap_var < lo].cls.value_counts().to_dict(),
                        very_dark_images=int((cl["mean"] < 20).sum()), very_bright_images=int((cl["mean"] > 110).sum()),
                        low_contrast_images=int((cl["std"] < 25).sum()),
                        all_three_channel=bool((df["mode"] == "RGB").all()), all_grey_content=bool(df.is_gray.all()),
                        file_size_kb=[round(df.bytes.min() / 1024, 1), round(df.bytes.median() / 1024, 1), round(df.bytes.max() / 1024, 1)])
# folder shift (Training vs Testing) on files that are NOT duplicated across folders
nd = df[~df.dup_cross_split]
stats["folder_shift_median"] = {f"{s}/{c}": dict(n=int(len(t)), width=int(t.width.median()), mean=round(float(t["mean"].median()), 1),
                                                 share_512=round(float((t["size"] == "512x512").mean()), 3))
                                for (s, c), t in nd.groupby(["split", "cls"])}

# ---------- Fig 4: representative samples ----------------------------------
rng = np.random.default_rng(7)
fig, axes = plt.subplots(4, 7, figsize=(7.4, 4.5))
for r, c in enumerate(CL):
    t = sp[sp.label == c]
    for k, p in enumerate(rng.choice(t.path.values, 7, replace=False)):
        im = cv2.imread(f"{root}/{p}", 0)
        axes[r, k].imshow(im, cmap="gray"); axes[r, k].axis("off")
        axes[r, k].set_title(f"{im.shape[1]}x{im.shape[0]}", fontsize=6, color=MUTED, pad=1.5)
    axes[r, 0].text(-0.12, 0.5, NAME[c], transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right",
                    fontsize=8.5, color=INK, fontweight="bold")
plt.subplots_adjust(wspace=0.04, hspace=0.16, left=0.05, right=1, top=0.97, bottom=0)
plt.savefig(f"{figd}/fig4_samples.png"); plt.close()

# ---------- Fig 5: duplicate examples --------------------------------------
ex = []
d1 = df[df.dup_cross_split & ~df.dup_label_conflict]
for cname in ["no_tumor", "meningioma_tumor"]:
    for did, t in d1[d1.cls == cname].groupby("dup_id"):
        if set(t.split) == {"Training", "Testing"}:
            ex.append((t[t.split == "Training"].iloc[0], t[t.split == "Testing"].iloc[0], "identical image in both folders")); break
cf = df[df.dup_label_conflict]
t = cf[cf.dup_id == cf.dup_id.iloc[0]]
ex.append((t[t.cls == "meningioma_tumor"].iloc[0], t[t.cls == "glioma_tumor"].iloc[0], "same image, two different labels"))
fig, axes = plt.subplots(1, 6, figsize=(7.4, 1.75))
for k, (a, b, note) in enumerate(ex):
    for s, rrow in enumerate([a, b]):
        ax = axes[2 * k + s]; ax.imshow(cv2.imread(f"{root}/{rrow.path}", 0), cmap="gray"); ax.axis("off")
        ax.set_title(f"{rrow['split']} / {NAME[rrow.cls].lower()}\n{rrow.file}", fontsize=5.6, color=INK, pad=2)
    fig.text((2 * k + 1) / 6, 0.015, note, ha="center", fontsize=7, color="#b3261e" if "labels" in note else MUTED)
plt.subplots_adjust(wspace=0.05, left=0, right=1, top=0.84, bottom=0.1)
plt.savefig(f"{figd}/fig5_duplicates.png"); plt.close()

# ---------- Fig 6: leakage in the distributed Testing folder ---------------
tw = audit["testing_images_with_duplicate_in_training"]["by_class"]
fig, ax = plt.subplots(figsize=(7.4, 2.2))
for i, c in enumerate(CL):
    k, tot = tw[c]
    ax.barh(3 - i, 100, height=0.58, color="#ecebe7", edgecolor="white")
    ax.barh(3 - i, 100 * k / tot, height=0.58, color=COL[c], edgecolor="white")
    ax.text(101.5, 3 - i, f"{k} of {tot}  ({100 * k / tot:.0f}%)", va="center", fontsize=8.5, color=INK)
ax.set_yticks(range(4)[::-1], [NAME[c] for c in CL]); ax.set_xlim(0, 128); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xlabel("% of Testing-folder images that also exist in the Training folder")
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
plt.tight_layout(); plt.savefig(f"{figd}/fig6_test_leakage.png"); plt.close()

# ---------- Fig 7: final split ---------------------------------------------
tab = sp.groupby(["label", "subset"]).size().unstack()[["train", "val", "test"]].loc[CL]
fig, ax = plt.subplots(figsize=(7.4, 2.3))
left = np.zeros(3)
for c in CL:
    v = tab.loc[c].values
    ax.barh([2, 1, 0], v, left=left, height=0.58, color=COL[c], edgecolor="white", linewidth=1.5, label=NAME[c])
    for yy, (l, w) in zip([2, 1, 0], zip(left, v)):
        ax.text(l + w / 2, yy, str(int(w)), ha="center", va="center", color=INK if c == "no_tumor" else "white",
                fontsize=7.5 if w > 80 else 5.5, fontweight="bold")
    left += v
for yy, tot in zip([2, 1, 0], left): ax.text(tot + 15, yy, f"{int(tot):,}", va="center", color=INK, fontsize=9)
ax.set_yticks([2, 1, 0], ["Train (70%)", "Validation (15%)", "Test (15%)"]); ax.set_xlim(0, 2200); ax.set_xlabel("images")
ax.legend(frameon=False, ncol=4, fontsize=7.5, loc="lower right", bbox_to_anchor=(1, 1.0))
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
plt.tight_layout(); plt.savefig(f"{figd}/fig7_split.png"); plt.close()

json.dump(stats, open(f"{out}/eda_stats.json", "w"), indent=2)
print(json.dumps(stats, indent=1))
