"""Figures for Report 2 and Presentation 2, drawn only from files in runs/ and results/.

    python scripts/make_figures.py      -> results/figures/*.png

Class colours as in Stage 1: glioma #2a78d6, meningioma #eb6834, pituitary #1baf7a,
no tumor #eda100. Models use a separate neutral palette so that the two never mix.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve, average_precision_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CLASS_COLORS, CLASS_NAMES, CLASSES  # noqa: E402
from src.utils import ROOT  # noqa: E402

MODELS = ["efficientnet_b0", "resnet50", "vit_b_16"]
SEEDS = [42, 43, 44]
DISPLAY = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "vit_b_16": "ViT-B/16"}
MODEL_COLORS = {"efficientnet_b0": "#6f4fb3", "resnet50": "#444444", "vit_b_16": "#b8336a"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e4df"
RUNS, FIG = ROOT / "runs", ROOT / "results" / "figures"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 9, "axes.titleweight": "bold", "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def runs_of(m):
    out = {}
    for s in SEEDS:
        d = RUNS / f"{m}_s{s}"
        if (d / "history.csv").exists():
            out[s] = {"h": pd.read_csv(d / "history.csv"),
                      "p": pd.read_csv(d / "test_predictions.csv") if (d / "test_predictions.csv").exists() else None}
    return out


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / name); plt.close(fig)
    print("saved", name)


def learning_curves(R):
    fig, ax = plt.subplots(2, 3, figsize=(7.4, 4.0), sharex=True, sharey="row")
    for j, m in enumerate(MODELS):
        for s, r in R[m].items():
            h, c = r["h"], MODEL_COLORS[m]
            a = 0.45 + 0.25 * SEEDS.index(s)
            ax[0, j].plot(h.epoch, h.train_loss, "--", color=c, alpha=a, lw=1)
            ax[0, j].plot(h.epoch, h.val_loss, "-", color=c, alpha=a, lw=1.3)
            ax[1, j].plot(h.epoch, h.train_macro_f1, "--", color=c, alpha=a, lw=1)
            ax[1, j].plot(h.epoch, h.val_macro_f1, "-", color=c, alpha=a, lw=1.3, label=f"seed {s}")
            b = h.loc[h.val_macro_f1.idxmax()]
            ax[1, j].plot(b.epoch, b.val_macro_f1, "o", ms=3.5, color=c, alpha=a)
        ax[0, j].set_title(DISPLAY[m], color=INK)
        for i in range(2):
            ax[i, j].grid(color=GRID, lw=0.6); ax[i, j].set_axisbelow(True)
        ax[1, j].set_xlabel("epoch")
        ax[1, j].legend(fontsize=6.5, loc="lower right")
    ax[0, 0].set_ylabel("weighted CE loss"); ax[1, 0].set_ylabel("macro-F1")
    lo = min(r["h"][["train_macro_f1", "val_macro_f1"]].min().min() for m in MODELS for r in R[m].values())
    for j in range(3):
        ax[1, j].set_ylim(max(0.0, lo - 0.02), 1.0)
    fig.text(0.5, -0.02, "dashed = training subset (augmented), solid = validation subset; "
             "dot = best validation epoch (checkpoint kept)", ha="center", color=MUTED, fontsize=7)
    fig.tight_layout()
    save(fig, "fig_learning_curves.png")


def pooled(R, m):
    P = [r["p"] for r in R[m].values() if r["p"] is not None]
    return (pd.concat(P, ignore_index=True), len(P)) if P else (None, 0)


def confusion(R):
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for j, m in enumerate(MODELS):
        p, n = pooled(R, m)
        if p is None:
            ax[j].axis("off"); continue
        cm = np.zeros((4, 4), int)
        np.add.at(cm, (p.y.values, p.pred.values), 1)
        rown = cm / cm.sum(1, keepdims=True)
        ax[j].imshow(rown, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for k in range(4):
                ax[j].text(k, i, f"{100 * rown[i, k]:.1f}%\n({cm[i, k]})", ha="center", va="center", fontsize=6,
                           color="white" if rown[i, k] > 0.6 else INK)
        ax[j].set_xticks(range(4), CLASS_NAMES, rotation=30, ha="right", fontsize=7)
        ax[j].set_yticks(range(4), CLASS_NAMES if j == 0 else [""] * 4, fontsize=7)
        ax[j].set_title(f"{DISPLAY[m]} ({n} seed{'s' if n > 1 else ''})", color=INK)
        ax[j].set_xlabel("predicted")
        for sp in ax[j].spines.values():
            sp.set_visible(False)
        ax[j].tick_params(length=0)
    ax[0].set_ylabel("true class")
    fig.tight_layout()
    save(fig, "fig_confusion.png")


def curves(R, kind):
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    for j, m in enumerate(MODELS):
        p, n = pooled(R, m)
        if p is None:
            ax[j].axis("off"); continue
        prob = p[[f"p_{c}" for c in CLASSES]].values
        for c in range(4):
            yb = (p.y.values == c).astype(int)
            if kind == "roc":
                fpr, tpr, _ = roc_curve(yb, prob[:, c])
                ax[j].plot(fpr, tpr, color=CLASS_COLORS[c], lw=1.2,
                           label=f"{CLASS_NAMES[c]} {roc_auc_score(yb, prob[:, c]):.3f}")
            else:
                pr, rc, _ = precision_recall_curve(yb, prob[:, c])
                ax[j].plot(rc, pr, color=CLASS_COLORS[c], lw=1.2,
                           label=f"{CLASS_NAMES[c]} {average_precision_score(yb, prob[:, c]):.3f}")
        if kind == "roc":
            # all AUCs are close to 1 -> zoom into the informative corner
            ax[j].set_xlabel("false positive rate"); ax[j].set_xlim(-0.005, 0.3); ax[j].set_ylim(0.6, 1.005)
        else:
            ax[j].set_xlabel("recall"); ax[j].set_xlim(0.6, 1.005); ax[j].set_ylim(0.6, 1.005)
        ax[j].set_title(f"{DISPLAY[m]}", color=INK)
        ax[j].legend(fontsize=6, loc="lower right" if kind == "roc" else "lower left",
                     title="AUC" if kind == "roc" else "AP", title_fontsize=6)
        ax[j].grid(color=GRID, lw=0.6); ax[j].set_axisbelow(True)
    ax[0].set_ylabel("true positive rate" if kind == "roc" else "precision")
    fig.tight_layout()
    save(fig, f"fig_{kind}.png")


def cost_vs_f1():
    f = ROOT / "results" / "summary.json"
    if not f.exists():
        return
    S = json.loads(f.read_text())
    if "cost" not in S:
        return
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
    for m in MODELS:
        if "macro_f1" not in S["models"].get(m, {}):
            continue
        v = np.array(S["models"][m]["macro_f1"])
        c = S["cost"]["models"][m]
        sd = v.std(ddof=1) if len(v) > 1 else 0
        for a, x, lab in ((ax[0], c["gmacs"], "GMACs per image (log)"),
                          (ax[1], c["cpu_latency_ms_b1_fp32"], "CPU latency, ms per image (log)")):
            a.errorbar(x, v.mean(), yerr=sd, fmt="o", color=MODEL_COLORS[m], ms=6, capsize=3)
            a.annotate(f"{DISPLAY[m]}\n{c['parameters'] / 1e6:.1f} M params", (x, v.mean()), textcoords="offset points",
                       xytext=(8, -4), fontsize=6.5, color=INK)
            a.set_xscale("log"); a.set_xlabel(lab); a.grid(color=GRID, lw=0.6); a.set_axisbelow(True)
    ax[0].set_ylabel("test macro-F1 (mean $\\pm$ sd, 3 seeds)")
    ticks = ([0.3, 1, 3, 10, 30], [20, 50, 100, 200, 500])
    for a, t in zip(ax, ticks):
        lo, hi = a.get_xlim(); a.set_xlim(lo, hi * 3)
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks(t, [f"{v:g}" for v in t])
    fig.tight_layout()
    save(fig, "fig_cost_vs_f1.png")


def per_class_f1():
    f = ROOT / "results" / "summary.json"
    S = json.loads(f.read_text()) if f.exists() else {}
    ms = [m for m in MODELS if "per_class_f1" in S.get("models", {}).get(m, {})]
    if not ms:
        return
    fig, ax = plt.subplots(figsize=(7.4, 2.3))
    w = 0.8 / len(ms)
    for i, m in enumerate(ms):
        for c in range(4):
            v = np.array(S["models"][m]["per_class_f1"][CLASSES[c]])
            ax.bar(c + (i - (len(ms) - 1) / 2) * w, v.mean(), w * 0.92, yerr=v.std(ddof=1) if len(v) > 1 else 0,
                   color=MODEL_COLORS[m], capsize=2, error_kw={"lw": 0.8}, label=DISPLAY[m] if c == 0 else None)
    ax.set_xticks(range(4), CLASS_NAMES)
    for c, t in enumerate(ax.get_xticklabels()):
        t.set_color(CLASS_COLORS[c]); t.set_fontweight("bold")
    lo = min(np.mean(S["models"][m]["per_class_f1"][k]) for m in ms for k in CLASSES)
    ax.set_ylim(max(0, lo - 0.1), 1.0); ax.set_ylabel("test F1 (mean $\\pm$ sd)")
    ax.legend(ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_per_class_f1.png")


def rq3():
    f = ROOT / "results" / "summary.json"
    S = json.loads(f.read_text()) if f.exists() else {}
    if "rq3" not in S:
        return
    m = S["rq3"]["model"]
    clean = np.array(S["models"][m]["macro_f1"]); clean_acc = np.array(S["models"][m]["accuracy"])
    nv = S["rq3"]["naive_test"]; sub = S["rq3"]["naive_subsets"]
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.4))
    labels = ["clean split\n(group-aware, de-duplicated)", "naive split\n(image-level, raw files)"]
    for i, (name, vals) in enumerate((("accuracy", (clean_acc.mean(), nv["accuracy"])),
                                      ("macro-F1", (clean.mean(), nv["macro_f1"])))):
        ax[0].bar(np.arange(2) + (i - 0.5) * 0.38, vals, 0.36, color=["#9a9893", "#0b0b0b"][i], label=name)
        for x, v in zip(np.arange(2) + (i - 0.5) * 0.38, vals):
            ax[0].text(x, v + 0.005, f"{v:.3f}", ha="center", fontsize=6.5)
    ax[0].set_xticks(range(2), labels, fontsize=7); ax[0].legend(fontsize=7, loc="upper left", ncol=2)
    lo = min(clean_acc.mean(), clean.mean()) - 0.08
    ax[0].set_ylim(max(0, lo), 1.0); ax[0].set_title(f"{DISPLAY[m]}: test score", color=INK)
    keys = ["dup", "group", "nogroup"]
    acc = [sub[k]["accuracy"] for k in keys]
    ax[1].bar(range(3), acc, 0.55, color=["#0b0b0b", "#52514e", "#9a9893"])
    for x, k in enumerate(keys):
        ax[1].text(x, acc[x] + 0.005, f"{acc[x]:.3f}\n(n={sub[k]['n']})", ha="center", fontsize=6.5)
    ax[1].set_xticks(range(3), ["exact copy\nin naive train", "same-scan image\nin naive train",
                                "no related image\nin naive train"], fontsize=6.5)
    ax[1].set_ylim(max(0, min(acc) - 0.1), 1.05); ax[1].set_ylabel("accuracy")
    ax[1].set_title("naive test images", color=INK)
    for a in ax:
        a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_rq3.png")


def confident_errors(R, n_show=8):
    """Most confident test errors of the best model (by validation), seed 42."""
    f = ROOT / "results" / "summary.json"
    S = json.loads(f.read_text()) if f.exists() else {}
    m = S.get("best_by_val")
    if not m or 42 not in R[m] or R[m][42]["p"] is None:
        return
    p = R[m][42]["p"]
    prob = p[[f"p_{c}" for c in CLASSES]].values
    p = p.assign(conf=prob.max(1))
    e = p[p.y != p.pred].sort_values("conf", ascending=False).head(n_show)
    sys.path.insert(0, str(ROOT))
    from src.data import ImageCache
    cache = ImageCache(ROOT / "cache")
    fig, ax = plt.subplots(2, 4, figsize=(7.4, 4.9))
    for a in ax.ravel():
        a.axis("off")
    for a, (_, r) in zip(ax.ravel(), e.iterrows()):
        a.imshow(cache.get([r.path])[0], cmap="gray", vmin=0, vmax=255)
        a.set_title(f"true: {CLASS_NAMES[r.y]}\npredicted: {CLASS_NAMES[r.pred]} ({r.conf:.2f})", fontsize=7,
                    color=INK)
        a.text(0.02, 0.02, r.path.split("/")[0], transform=a.transAxes, fontsize=5.5, color="white")
    fig.suptitle(f"Most confident test errors, {DISPLAY[m]} seed 42 (probability of the predicted class; "
                 "bottom left: original folder)", fontsize=7, color=MUTED)
    fig.tight_layout(h_pad=2.2)
    save(fig, "fig_confident_errors.png")
    e[["path", "label", "y", "pred", "conf"]].to_csv(ROOT / "results" / "confident_errors.csv", index=False)


def main():
    R = {m: runs_of(m) for m in MODELS}
    if any(R.values()):
        learning_curves(R); confusion(R); curves(R, "roc"); curves(R, "pr")
    per_class_f1(); cost_vs_f1(); rq3(); confident_errors(R)


if __name__ == "__main__":
    main()
