"""Computational cost of the three architectures: parameters, GMACs, inference latency.

    python -m src.cost            -> results/cost.json

Run while the GPU is otherwise idle. Latency is measured for one 224 x 224 image (batch 1),
fp32, eval mode: median over repeated forward passes after warm-up, on the GPU and on the CPU.
GPU throughput is measured for batch 64 with mixed precision (as in validation).
Weights do not affect the cost, so randomly initialised models with a 4-class head are used.
"""
import json
import statistics
import time

import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from .models import DISPLAY, WEIGHTS, build_model, count_parameters
from .utils import ROOT, environment


def gmacs(model):
    # ViT: nn.MultiheadAttention's inference fast path and the fused CPU attention kernel are
    # invisible to the FLOP counter -> disable the fast path and use the plain (math) attention,
    # whose two matrix products (QK^T, AV) are then counted.
    torch.backends.mha.set_fastpath_enabled(False)
    model.eval()
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, 224, 224))
    torch.backends.mha.set_fastpath_enabled(True)
    return fc.get_total_flops() / 2 / 1e9


@torch.no_grad()
def latency_ms(model, device, n_warm, n_rep, batch=1, amp=False):
    model.eval().to(device)
    x = torch.randn(batch, 3, 224, 224, device=device)
    times = []
    for i in range(n_warm + n_rep):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if i >= n_warm:
            times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times)


def update_gmacs_only():
    """Recount GMACs in an existing results/cost.json (no timing; safe while the GPU is busy)."""
    f = ROOT / "results" / "cost.json"
    res = json.loads(f.read_text())
    for name, r in res["models"].items():
        r["gmacs"] = gmacs(build_model(name, pretrained=False))
        print(name, round(r["gmacs"], 3))
    f.write_text(json.dumps(res, indent=1))


def main():
    if "--gmacs-only" in sys.argv:
        return update_gmacs_only()
    torch.backends.cudnn.benchmark = True
    res = {"environment": environment(), "torch_threads_cpu": torch.get_num_threads(), "models": {}}
    for name in ("efficientnet_b0", "resnet50", "vit_b_16"):
        m = build_model(name, pretrained=False)
        w = WEIGHTS[name]
        r = {"display": DISPLAY[name], "weights": w.name,
             "imagenet_top1_published": w.meta["_metrics"]["ImageNet-1K"]["acc@1"],
             "parameters": count_parameters(m), "gmacs": gmacs(m)}
        r["cpu_latency_ms_b1_fp32"] = latency_ms(m, torch.device("cpu"), 5, 30)
        if torch.cuda.is_available():
            gpu = torch.device("cuda")
            r["gpu_latency_ms_b1_fp32"] = latency_ms(m, gpu, 20, 100)
            ms = latency_ms(m, gpu, 5, 30, batch=64, amp=True)
            r["gpu_throughput_img_s_b64_amp"] = 64 / (ms / 1000)
            m.cpu(); torch.cuda.empty_cache()
        res["models"][name] = r
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    out = ROOT / "results" / "cost.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
