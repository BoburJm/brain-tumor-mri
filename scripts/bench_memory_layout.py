"""Why the CNNs use the default (channels-first) memory layout (decision D13).

    python scripts/bench_memory_layout.py     -> results/memory_layout_benchmark.json

Times one training step (batch 32, 224 x 224, mixed precision, AdamW) of ResNet50 and
EfficientNet-B0 with the channels-first and the channels-last layout. Run with the GPU idle.
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.models import build_model   # noqa: E402
from src.utils import ROOT, environment  # noqa: E402


def step_ms(name, channels_last, steps=12, warm=4):
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda")
    m = build_model(name, pretrained=False).to(dev)
    x = torch.randn(32, 3, 224, 224, device=dev)
    y = torch.randint(0, 4, (32,), device=dev)
    if channels_last:
        m = m.to(memory_format=torch.channels_last)
        x = x.contiguous(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), 1e-4)
    sc = torch.amp.GradScaler("cuda")
    for i in range(warm + steps):
        if i == warm:
            torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(m(x).float(), y)
        opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps * 1000


def main():
    res = {"environment": environment(), "ms_per_training_step_batch32_amp": {}}
    for name in ("resnet50", "efficientnet_b0"):
        r = {"channels_first": step_ms(name, False), "channels_last": step_ms(name, True)}
        r["slowdown"] = r["channels_last"] / r["channels_first"]
        res["ms_per_training_step_batch32_amp"][name] = r
        print(name, {k: round(v, 1) for k, v in r.items()}, flush=True)
    (ROOT / "results" / "memory_layout_benchmark.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
