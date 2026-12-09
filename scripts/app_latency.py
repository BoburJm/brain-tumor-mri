"""Start-up time and per-image latency of the application pipeline on the CPU.

    python scripts/app_latency.py     -> results/app_latency.json

Per model: checkpoint load (incl. SHA-256 check), then 3 warm-up and 20 timed predictions on
validation images (file decoding + preprocessing + forward + softmax + Grad-CAM). Latency does not
depend on the image content, so validation images are used (the test subset stays untouched).
"""
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.predictor import RUNS, Predictor  # noqa: E402

N_WARM, N = 3, 20


def main():
    t_import = time.perf_counter()
    val = pd.read_csv(ROOT / "data/splits/split_seed42.csv").query("subset == 'val'")
    files = [ROOT / "data/raw" / p for p in val.path.sample(N_WARM + N, random_state=0)]
    out = {"device": "cpu", "torch_threads": torch.get_num_threads(), "cpu": platform.processor(),
           "n_timed": N, "n_warmup": N_WARM, "models": {}}
    for name in RUNS:
        pr = Predictor(device="cpu")
        t0 = time.perf_counter()
        pr.load(name)
        load_s = time.perf_counter() - t0
        times = []
        for i, f in enumerate(files):
            t0 = time.perf_counter()
            pr.predict(f, name)
            if i >= N_WARM:
                times.append((time.perf_counter() - t0) * 1000)
        out["models"][name] = {"run": RUNS[name], "load_s": load_s, "latency_ms_median": float(np.median(times)),
                               "latency_ms_p90": float(np.percentile(times, 90))}
        print(f"{name:16s} load {load_s:5.2f} s   predict+Grad-CAM median {np.median(times):6.1f} ms  "
              f"p90 {np.percentile(times, 90):6.1f} ms")
    out["total_s"] = time.perf_counter() - t_import
    (ROOT / "results" / "app_latency.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
