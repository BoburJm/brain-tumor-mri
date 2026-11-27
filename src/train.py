"""Train one model with one seed on one split. Never touches the test subset.

    python -m src.train --config configs/resnet50.yaml --seed 42

Writes runs/<model>[_<tag>]_s<seed>/: config.yaml (resolved config + environment),
history.csv (one row per epoch), best.pt (weights of the epoch with the best validation
macro-F1), val_predictions.csv and summary.json.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import yaml

from .data import CLASSES, ImageCache, Normalizer, class_weights, make_loaders
from .engine import Timer, evaluate_logits, predict, train_one_epoch, warmup_cosine
from .models import build_model, count_parameters
from .utils import ROOT, environment, load_config, set_seed


def run_name(cfg, seed):
    tag = cfg.get("tag")
    return f"{cfg['model']}{'_' + tag if tag else ''}_s{seed}"


def save_predictions(path, frame, logits):
    prob = torch.softmax(logits, 1).numpy()
    out = frame[["path", "label", "y"]].copy()
    for c, name in enumerate(CLASSES):
        out[f"p_{name}"] = prob[:, c]
    out["pred"] = prob.argmax(1)
    out.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--max-epochs", type=int, help="override (smoke tests only)")
    ap.add_argument("--limit", type=int, help="images per subset (smoke tests only)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tr = cfg["train"]
    if args.max_epochs:
        tr["max_epochs"] = args.max_epochs
    run_dir = ROOT / args.out / run_name(cfg, args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(tr["amp"]) and device.type == "cuda"
    set_seed(args.seed)

    cache = ImageCache(ROOT / cfg["data"]["cache_dir"])
    loaders, frames = make_loaders(ROOT / cfg["data"]["split_csv"], cache, tr["batch_size"], args.seed,
                                   tr["eval_batch_size"], subsets=("train", "val"), limit=args.limit)
    w = torch.tensor(class_weights(frames["train"].y.values), dtype=torch.float32)
    w_dev = w.to(device)

    model = build_model(cfg["model"]).to(device)
    channels_last = bool(cfg.get("channels_last", False))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    norm = Normalizer(device, channels_last)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["lr"],
                            weight_decay=cfg["optimizer"]["weight_decay"])
    steps = len(loaders["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(tr["max_epochs"] * steps, tr["warmup_epochs"] * steps))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    info = {"run": run_dir.name, "seed": args.seed, "class_weights": w.tolist(),
            "n_train": len(frames["train"]), "n_val": len(frames["val"]),
            "parameters": count_parameters(model), "environment": environment(),
            "smoke": bool(args.limit or args.max_epochs)}
    (run_dir / "config.yaml").write_text(yaml.safe_dump({"config": cfg, "info": info}, sort_keys=False))
    print(f"[{run_dir.name}] params={info['parameters']:,} weights={np.round(w.numpy(), 2)} "
          f"steps/epoch={steps} device={device}", flush=True)

    history, best_f1, best_epoch, wait = [], -1.0, 0, 0
    t_start = time.time()
    for epoch in range(1, tr["max_epochs"] + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with Timer() as t_tr:
            trm = train_one_epoch(model, loaders["train"], norm, opt, sched, scaler, w_dev,
                                  tr["micro_batch"], amp)
        with Timer() as t_va:
            logits, y = predict(model, loaders["val"], norm, amp)
            vam = evaluate_logits(logits, y, w)
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
               **{f"train_{k}": v for k, v in trm.items()}, **{f"val_{k}": v for k, v in vam.items()},
               "train_time_s": t_tr.s, "val_time_s": t_va.s,
               "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0}
        improved = vam["macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch, wait = vam["macro_f1"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
            save_predictions(run_dir / "val_predictions.csv", frames["val"], logits)
        else:
            wait += 1
        row["best"] = improved
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"[{run_dir.name}] ep {epoch:2d} | train loss {trm['loss']:.4f} f1 {trm['macro_f1']:.4f} | "
              f"val loss {vam['loss']:.4f} acc {vam['acc']:.4f} f1 {vam['macro_f1']:.4f}"
              f"{' *' if improved else ''} | {t_tr.s:.1f}s+{t_va.s:.1f}s | {row['peak_mem_mb']:.0f} MB",
              flush=True)
        if wait >= tr["patience"]:
            break

    summary = {"run": run_dir.name, "model": cfg["model"], "seed": args.seed,
               "split_csv": cfg["data"]["split_csv"], "best_epoch": best_epoch,
               "best_val_macro_f1": best_f1, "epochs_run": len(history),
               "stopped_early": len(history) < tr["max_epochs"],
               "train_time_total_s": time.time() - t_start,
               "mean_epoch_train_s": float(np.mean([h["train_time_s"] for h in history])),
               "peak_mem_mb": float(max(h["peak_mem_mb"] for h in history)), **info}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[{run_dir.name}] done: best val macro-F1 {best_f1:.4f} at epoch {best_epoch}", flush=True)


if __name__ == "__main__":
    main()
