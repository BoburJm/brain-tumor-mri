"""Final evaluation of one trained run on its held-out test subset - done ONCE per run.

    python -m src.evaluate --run runs/resnet50_s42

Refuses to run again if the run already has test results (rule: test = final hold-out).
Every evaluation is appended to results/test_evaluation_log.csv.
Writes test_predictions.csv and test_metrics.json (metrics + 95 % bootstrap CIs) to the run.
"""
import argparse
import datetime as dt
import hashlib
import json

import pandas as pd
import torch
import yaml

from .data import ImageCache, Normalizer, make_loaders
from .engine import predict
from .metrics import bootstrap_ci, classification_metrics
from .models import build_model
from .train import save_predictions
from .utils import ROOT

LOG = ROOT / "results" / "test_evaluation_log.csv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = (ROOT / args.run).resolve()          # absolute paths are kept as they are
    if (run / "test_metrics.json").exists():
        print(f"[{run.name}] already evaluated on test - not repeated"); return

    saved = yaml.safe_load((run / "config.yaml").read_text())
    cfg, info = saved["config"], saved["info"]
    if info.get("smoke"):
        raise SystemExit("smoke-test runs are never evaluated on the test subset")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg["train"]["amp"]) and device.type == "cuda"

    model = build_model(cfg["model"], pretrained=False)
    ckpt = run / "best.pt"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    channels_last = bool(cfg.get("channels_last", False))
    model = model.to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    cache = ImageCache(ROOT / cfg["data"]["cache_dir"])
    loaders, frames = make_loaders(ROOT / cfg["data"]["split_csv"], cache, cfg["train"]["batch_size"],
                                   info["seed"], cfg["train"]["eval_batch_size"], subsets=("test",))
    logits, y = predict(model, loaders["test"], Normalizer(device, channels_last), amp)
    save_predictions(run / "test_predictions.csv", frames["test"], logits)
    prob = torch.softmax(logits, 1).numpy()
    m = classification_metrics(y.numpy(), prob)
    m["bootstrap_95ci"] = bootstrap_ci(y.numpy(), prob, n_boot=2000, seed=0)
    m["run"], m["split_csv"] = run.name, cfg["data"]["split_csv"]
    (run / "test_metrics.json").write_text(json.dumps(m, indent=1))

    sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:12]
    row = pd.DataFrame([{"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "run": run.name,
                         "split_csv": cfg["data"]["split_csv"], "checkpoint_sha256_12": sha, "n_test": m["n"],
                         "accuracy": round(m["accuracy"], 4), "macro_f1": round(m["macro_f1"], 4)}])
    LOG.parent.mkdir(exist_ok=True)
    row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    print(f"[{run.name}] TEST n={m['n']} acc {m['accuracy']:.4f} macro-F1 {m['macro_f1']:.4f} "
          f"(95% CI {m['bootstrap_95ci']['macro_f1'][0]:.4f}-{m['bootstrap_95ci']['macro_f1'][1]:.4f}) "
          f"ROC-AUC {m['macro_roc_auc_ovr']:.4f}")


if __name__ == "__main__":
    main()
