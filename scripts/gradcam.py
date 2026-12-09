"""Grad-CAM analysis of the three models on the test subset (RQ4: lesion or shortcut?).

    python scripts/gradcam.py

For each model the seed with the best validation macro-F1 is used (results/summary.json).
The test images are only *explained* here: no model, seed or setting is chosen from them, and the
predictions explained are the ones logged at the single test evaluation (re-computed in fp32 and
checked for agreement). Writes
  results/gradcam/<model>_cam_stats.csv   one row per test image (shares, correctness)
  results/gradcam/summary.json            per-model statistics and sanity checks
  results/gradcam/cases.csv               images used in the figures (incl. the defense cases)
  results/figures/gradcam/*.png           figures
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import CLASS_NAMES, CLASSES, ImageCache, Normalizer, read_split  # noqa: E402
from src.gradcam import (GradCAM, border_mask, cam_shares, head_mask, overlay, target_layer,  # noqa: E402
                         vit_attention_rollout)
from src.models import DISPLAY, build_model  # noqa: E402
from src.utils import ROOT, set_seed  # noqa: E402

MODELS = ["efficientnet_b0", "resnet50", "vit_b_16"]
SEEDS = [42, 43, 44]
DEPLOY = "efficientnet_b0"          # deployment model (docs/decisions.md D19) -> defense cases
LAYER_NAME = {"resnet50": "layer4[-1] (last bottleneck, 7x7)",
              "efficientnet_b0": "features[-1] (last conv block, 7x7)",
              "vit_b_16": "encoder.layers[-1].ln_1 (14x14 patch tokens)"}
BATCH = {"resnet50": 32, "efficientnet_b0": 32, "vit_b_16": 16}
N_RANDOM = 64                       # images for the randomised-weights check
OUT, FIG = ROOT / "results" / "gradcam", ROOT / "results" / "figures" / "gradcam"
INK, MUTED = "#0b0b0b", "#52514e"

plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def best_seed(summary, m):
    v = summary["models"][m]["val_macro_f1"]
    i = int(np.argmax(v))
    return SEEDS[i], float(v[i])


def load(m, seed, device, pretrained_state=True):
    net = build_model(m, pretrained=False)
    if pretrained_state:
        net.load_state_dict(torch.load(ROOT / f"runs/{m}_s{seed}/best.pt", map_location="cpu", weights_only=True))
    return net.to(device).eval()


def run_cam(cam_fn, imgs, targets, norm, bs):
    cams, logits = [], []
    for i in range(0, len(imgs), bs):
        x = norm(torch.from_numpy(imgs[i:i + bs]))
        c, lg = cam_fn(x, torch.as_tensor(targets[i:i + bs]))
        cams.append(c.cpu().numpy().astype(np.float32)); logits.append(lg.float().cpu())
    return np.concatenate(cams), torch.cat(logits)


def corr(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def msd(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return {"mean": float(v.mean()) if len(v) else None, "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "n": int(len(v))}


def tile(ax, img, title=None, color=INK):
    ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=6.5, color=color, pad=2)


def label(df, i):
    r = df.iloc[i]
    return f"T: {CLASS_NAMES[r.y]}\nP: {CLASS_NAMES[r.pred]} ({r.p_pred:.2f})"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    summary = json.loads((ROOT / "results/summary.json").read_text())

    split = read_split(ROOT / "data/splits/split_seed42.csv")
    test = split[split.subset == "test"].reset_index(drop=True)
    imgs = ImageCache(ROOT / "cache").get(test.path.tolist())               # (425, 224, 224) uint8
    norm = Normalizer(device)
    rnd_idx = np.sort(np.random.default_rng(1).choice(len(imgs), N_RANDOM, replace=False))
    heads = np.stack([head_mask(im) for im in imgs])
    head_area = heads.reshape(len(imgs), -1).mean(1)
    border_area = float(border_mask().mean())

    res, frames, cams = {"device": str(device), "border_area_fraction": border_area,
                         "head_threshold": "preprocessed pixel > 15 (Stage 1 head-crop threshold)",
                         "border_definition": "outer 10 % of the image side on every edge",
                         "models": {}}, {}, {}
    for m in MODELS:
        seed, val_f1 = best_seed(summary, m)
        run = f"{m}_s{seed}"
        pred = pd.read_csv(ROOT / f"runs/{run}/test_predictions.csv").set_index("path").loc[test.path]
        prob = pred[[f"p_{c}" for c in CLASSES]].to_numpy()
        df = test[["path", "label", "y", "origin_folder"]].copy()
        df["pred"] = pred["pred"].to_numpy()
        df["p_pred"] = prob[np.arange(len(df)), df.pred]
        df["correct"] = df.pred == df.y
        second = np.argsort(-prob, 1)[:, 1]

        set_seed(0)
        net = load(m, seed, device)
        layer, reshape = target_layer(net, m)
        gc = GradCAM(net, layer, reshape)
        cam, logits = run_cam(gc, imgs, df.pred.to_numpy(), norm, BATCH[m])
        cam2, _ = run_cam(gc, imgs, second, norm, BATCH[m])                  # 2nd most likely class
        again, _ = run_cam(gc, imgs[:BATCH[m]], df.pred.to_numpy()[:BATCH[m]], norm, BATCH[m])
        gc.remove()
        agree = int((logits.argmax(1).numpy() == df.pred.to_numpy()).sum())
        roll = None
        if m == "vit_b_16":                       # gradient-free cross-check for the ViT maps
            roll = np.concatenate([vit_attention_rollout(net, norm(torch.from_numpy(imgs[i:i + 32])))[0].cpu().numpy()
                                   for i in range(0, len(imgs), 32)])

        set_seed(0)
        rnd = load(m, seed, device, pretrained_state=False)                  # random initialisation
        layer_r, reshape_r = target_layer(rnd, m)
        gr = GradCAM(rnd, layer_r, reshape_r)
        cam_r, _ = run_cam(gr, imgs[rnd_idx], df.pred.to_numpy()[rnd_idx], norm, BATCH[m])
        gr.remove()
        del net, rnd
        if device.type == "cuda":
            torch.cuda.empty_cache()

        sh = np.array([cam_shares(c, im) for c, im in zip(cam, imgs)])
        df["head_share"], df["border_share"], df["head_area"] = sh[:, 0], sh[:, 1], head_area
        df["corr_second_class"] = [corr(a, b) for a, b in zip(cam, cam2)]
        df.drop(columns=["y"]).to_csv(OUT / f"{m}_cam_stats.csv", index=False, float_format="%.5f")
        rnd_corr = [corr(a, b) for a, b in zip(cam[rnd_idx], cam_r)]
        rnd_sh = np.array([cam_shares(c, im) for c, im in zip(cam_r, imgs[rnd_idx])])

        ok, bad = df[df.correct], df[~df.correct]
        mw = mannwhitneyu(ok.head_share.dropna(), bad.head_share.dropna()) if len(bad) > 1 else None
        if roll is not None:
            rs = np.array([cam_shares(c, im) for c, im in zip(roll, imgs)])
            df["rollout_head_share"], df["rollout_border_share"] = rs[:, 0], rs[:, 1]
            df.drop(columns=["y"]).to_csv(OUT / f"{m}_cam_stats.csv", index=False, float_format="%.5f")
            res["vit_attention_rollout"] = {
                "method": "attention rollout (Abnar & Zuidema 2020), head mean, 0.5 identity, class-token row",
                "head_share": {"all": msd(rs[:, 0]), "correct": msd(rs[df.correct.to_numpy(), 0]),
                               "incorrect": msd(rs[~df.correct.to_numpy(), 0])},
                "border_share": {"all": msd(rs[:, 1]), "correct": msd(rs[df.correct.to_numpy(), 1]),
                                 "incorrect": msd(rs[~df.correct.to_numpy(), 1])},
                "corr_with_gradcam": msd([corr(a, b) for a, b in zip(cam, roll)])}
        res["models"][m] = {
            "run": run, "seed": seed, "val_macro_f1": val_f1, "target_layer": LAYER_NAME[m],
            "n": len(df), "n_correct": int(len(ok)), "n_incorrect": int(len(bad)),
            "fp32_agreement_with_logged_predictions": agree,
            "empty_maps": int(np.isnan(sh[:, 0]).sum()),
            "head_share": {"all": msd(df.head_share), "correct": msd(ok.head_share), "incorrect": msd(bad.head_share)},
            "border_share": {"all": msd(df.border_share), "correct": msd(ok.border_share),
                             "incorrect": msd(bad.border_share)},
            "head_area_fraction": msd(head_area),
            "head_share_correct_vs_incorrect_mannwhitney_p": float(mw.pvalue) if mw else None,
            "sanity": {
                "corr_pred_vs_second_class_map": msd(df.corr_second_class),
                "corr_trained_vs_random_weights_map": msd(rnd_corr),
                "random_weights_head_share": msd(rnd_sh[:, 0]),
                "random_weights_border_share": msd(rnd_sh[:, 1]),
                "n_random_images": N_RANDOM, "random_images": "64 test images drawn with seed 1",
                "determinism_max_abs_diff": float(np.abs(again - cam[:BATCH[m]]).max()),
            },
        }
        frames[m], cams[m] = df, {"roll": roll, "cam": cam, "cam2": cam2, "second": second, "rnd": cam_r, "rnd_idx": list(rnd_idx)}
        r = res["models"][m]
        print(f"{DISPLAY[m]:16s} {run}: agree {agree}/{len(df)}  head share {r['head_share']['all']['mean']:.3f} "
              f"(correct {r['head_share']['correct']['mean']:.3f}, incorrect {r['head_share']['incorrect']['mean']:.3f}; "
              f"head area {r['head_area_fraction']['mean']:.3f})  border {r['border_share']['all']['mean']:.3f}  "
              f"corr 2nd class {r['sanity']['corr_pred_vs_second_class_map']['mean']:.2f}  "
              f"corr random {r['sanity']['corr_trained_vs_random_weights_map']['mean']:.2f}  "
              f"det {r['sanity']['determinism_max_abs_diff']:.1e}")

    (OUT / "summary.json").write_text(json.dumps(res, indent=1))
    figures(test, imgs, frames, cams, res)


def figures(test, imgs, frames, cams, res):
    rng = np.random.default_rng(0)
    cases = []

    # 1) per model: 8 correct (2 random per class) + the 8 most confident errors
    for m in MODELS:
        df, cam = frames[m], cams[m]["cam"]
        ok = [i for c in range(4) for i in rng.choice(df.index[df.correct & (df.y == c)], 2, replace=False)]
        bad = df[~df.correct].sort_values("p_pred", ascending=False).index[:8].tolist()
        fig, ax = plt.subplots(4, 8, figsize=(9.8, 5.6))
        for j in range(8):
            for row, idx in ((0, ok), (2, bad)):
                if j < len(idx):
                    i = idx[j]
                    tile(ax[row, j], imgs[i], label(df, i), INK if row == 0 else "#b3261e")
                    tile(ax[row + 1, j], overlay(imgs[i], cam[i]))
                    cases.append({"figure": f"gradcam_{m}.png", "model": m, "path": df.path[i],
                                  "kind": "correct" if row == 0 else "incorrect"})
                else:
                    ax[row, j].axis("off"); ax[row + 1, j].axis("off")
        fig.text(0.005, 0.74, "correct", rotation=90, va="center", fontsize=8, fontweight="bold")
        fig.text(0.005, 0.26, "incorrect", rotation=90, va="center", fontsize=8, fontweight="bold", color="#b3261e")
        fig.suptitle(f"{DISPLAY[m]} ({res['models'][m]['run']}): Grad-CAM for the predicted class, test subset",
                     fontsize=9, fontweight="bold", y=1.0)
        fig.savefig(FIG / f"gradcam_{m}.png"); plt.close(fig)

    # 2) the same 6 images across the three models: one per class correct for all models,
    #    plus the 2 images with the most confident errors shared by the largest number of models
    allok = np.logical_and.reduce([frames[m].correct.to_numpy() for m in MODELS])
    six = [int(rng.choice(np.where(allok & (test.y.to_numpy() == c))[0])) for c in range(4)]
    nwrong = np.sum([~frames[m].correct.to_numpy() for m in MODELS], 0)
    wconf = np.sum([np.where(frames[m].correct, 0, frames[m].p_pred) for m in MODELS], 0)
    six += [int(i) for i in np.lexsort((-wconf, -nwrong))[:2]]
    fig, ax = plt.subplots(len(six), 4, figsize=(6.0, 1.75 * len(six)))
    for r_, i in enumerate(six):
        tile(ax[r_, 0], imgs[i], f"true: {CLASS_NAMES[test.y[i]]}")
        for j, m in enumerate(MODELS):
            df = frames[m]
            tile(ax[r_, j + 1], overlay(imgs[i], cams[m]["cam"][i]),
                 f"{DISPLAY[m]}\n{CLASS_NAMES[df.pred[i]]} ({df.p_pred[i]:.2f})",
                 INK if df.correct[i] else "#b3261e")
        cases.append({"figure": "gradcam_compare.png", "model": "all", "path": test.path[i],
                      "kind": "correct (all models)" if allok[i] else f"wrong for {nwrong[i]} model(s)"})
    fig.savefig(FIG / "gradcam_compare.png"); plt.close(fig)

    # 2b) ViT: Grad-CAM vs attention rollout on the same six images
    fig, ax = plt.subplots(len(six), 3, figsize=(4.6, 1.75 * len(six)))
    df = frames["vit_b_16"]
    for r_, i in enumerate(six):
        tile(ax[r_, 0], imgs[i], f"true: {CLASS_NAMES[test.y[i]]}")
        tile(ax[r_, 1], overlay(imgs[i], cams["vit_b_16"]["cam"][i]),
             f"Grad-CAM\n{CLASS_NAMES[df.pred[i]]} ({df.p_pred[i]:.2f})", INK if df.correct[i] else "#b3261e")
        tile(ax[r_, 2], overlay(imgs[i], cams["vit_b_16"]["roll"][i]), "attention rollout")
    fig.savefig(FIG / "gradcam_vit_rollout.png"); plt.close(fig)

    # 3) sanity checks on one image: predicted class vs 2nd class vs random weights
    i = next(int(k) for k in cams[MODELS[0]]["rnd_idx"] if allok[k])
    fig, ax = plt.subplots(3, 4, figsize=(5.2, 4.3))
    for r_, m in enumerate(MODELS):
        df, c = frames[m], cams[m]
        tile(ax[r_, 0], imgs[i], DISPLAY[m])
        tile(ax[r_, 1], overlay(imgs[i], c["cam"][i]), f"predicted: {CLASS_NAMES[df.pred[i]]}")
        tile(ax[r_, 2], overlay(imgs[i], c["cam2"][i]), f"2nd class: {CLASS_NAMES[c['second'][i]]}")
        tile(ax[r_, 3], overlay(imgs[i], c["rnd"][c["rnd_idx"].index(i)]), "random weights")
    fig.savefig(FIG / "gradcam_sanity.png"); plt.close(fig)

    # 4) shares: inside-head and border, correct vs incorrect, chance level = area fraction
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for k, (col, title) in enumerate((("head_share", "CAM share inside the head mask"),
                                      ("border_share", "CAM share in the 10 % border frame"))):
        pos = 0
        ticks, names = [], []
        for m in MODELS:
            df = frames[m]
            for g, (sub, c) in enumerate(((df[df.correct], "#52514e"), (df[~df.correct], "#b3261e"))):
                v = sub[col].dropna().to_numpy()
                ax[k].boxplot(v, positions=[pos], widths=0.6, showfliers=False,
                              medianprops={"color": c}, boxprops={"color": c}, whiskerprops={"color": c},
                              capprops={"color": c})
                ax[k].scatter(pos + rng.uniform(-0.18, 0.18, len(v)), v, s=3, color=c, alpha=0.35, lw=0)
                pos += 1
            ticks.append(pos - 1.5); names.append(DISPLAY[m]); pos += 0.6
        chance = (np.mean([frames[m].head_area.mean() for m in MODELS]) if col == "head_share"
                  else res["border_area_fraction"])
        ax[k].axhline(chance, ls="--", color=MUTED, lw=0.8)
        ax[k].text(-0.45, chance + 0.01, "uniform map", fontsize=6, color=MUTED, ha="left", va="bottom")
        ax[k].set_xticks(ticks, names); ax[k].set_ylim(0, 1.02); ax[k].set_title(title, fontweight="bold")
    ax[0].plot([], [], color="#52514e", label="correct"); ax[0].plot([], [], color="#b3261e", label="incorrect")
    ax[0].legend(loc="lower left", fontsize=7)
    fig.savefig(FIG / "gradcam_shares.png"); plt.close(fig)

    # 5) defense cases (deployment model): 2 correct (two tumour classes, p > 0.9, random)
    #    + its 2 most confident errors
    df, cam = frames[DEPLOY], cams[DEPLOY]["cam"]
    cls = rng.choice([0, 1, 3], 2, replace=False)
    ok = [int(rng.choice(df.index[df.correct & (df.y == c) & (df.p_pred > 0.9)])) for c in cls]
    bad = df[~df.correct].sort_values("p_pred", ascending=False).index[:2].tolist()
    fig, ax = plt.subplots(2, 4, figsize=(8.4, 4.9))
    for j, i in enumerate(ok + bad):
        r_, c_ = divmod(j, 2)
        col = INK if j < 2 else "#b3261e"
        tile(ax[r_, 2 * c_], imgs[i], f"case {j + 1} ({'correct' if j < 2 else 'incorrect'})\n" + label(df, i), col)
        tile(ax[r_, 2 * c_ + 1], overlay(imgs[i], cam[i]),
             f"Grad-CAM\nhead share {df.head_share[i]:.2f}, border {df.border_share[i]:.2f}", col)
        cases.append({"figure": "defense_cases.png", "model": DEPLOY, "path": df.path[i],
                      "kind": f"case {j + 1} " + ("correct" if j < 2 else "incorrect")})
    fig.suptitle(f"Defense cases - {DISPLAY[DEPLOY]} ({res['models'][DEPLOY]['run']})", fontsize=9,
                 fontweight="bold")
    fig.savefig(FIG / "defense_cases.png"); plt.close(fig)

    pd.DataFrame(cases).to_csv(OUT / "cases.csv", index=False)
    print("figures:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
