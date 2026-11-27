"""Training and prediction loops shared by all models."""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import macro_f1


def weighted_ce_sum(logits, y, w):
    """sum_i w_{y_i} * (-log p_{i, y_i}). Divided by sum_i w_{y_i} this is Report 1, Eq. (1)
    and equals torch.nn.CrossEntropyLoss(weight=w, reduction='mean')."""
    return F.cross_entropy(logits.float(), y, weight=w, reduction="sum")


def warmup_cosine(total_steps, warmup_steps):
    """Per-step LR factor: linear warm-up to the base LR, then cosine decay to 0 at the end of
    the full epoch budget (the schedule does not depend on when early stopping happens)."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))
    return f


def train_one_epoch(model, loader, norm, optimizer, scheduler, scaler, w, micro_batch, amp):
    """One pass over the training subset. A batch larger than `micro_batch` is processed in
    chunks with gradient accumulation; every chunk's loss is divided by the weight sum of the
    WHOLE batch, so the update is the same as for one full batch (no BatchNorm in ViT)."""
    model.train()
    device = w.device
    tot_loss, tot_w, ys, preds = 0.0, 0.0, [], []
    for x, y in loader:
        x, y = norm(x), y.to(device, non_blocking=True)
        wsum = w[y].sum()
        optimizer.zero_grad(set_to_none=True)
        for xs, ys_ in zip(x.split(micro_batch), y.split(micro_batch)):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(xs)
            loss = weighted_ce_sum(logits, ys_, w) / wsum
            scaler.scale(loss).backward()
            tot_loss += loss.item() * wsum.item()
            preds.append(logits.argmax(1).cpu()); ys.append(ys_.cpu())
        tot_w += wsum.item()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
    y_all, p_all = torch.cat(ys).numpy(), torch.cat(preds).numpy()
    return {"loss": tot_loss / tot_w, "acc": float(np.mean(y_all == p_all)),
            "macro_f1": macro_f1(y_all, p_all)}


@torch.no_grad()
def predict(model, loader, norm, amp):
    """Returns (logits float32 (N, K), labels (N,)) in loader order."""
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(model(norm(x)).float().cpu())
        ys.append(y)
    return torch.cat(out), torch.cat(ys)


def evaluate_logits(logits, y, w_cpu):
    """Weighted loss (Eq. 1 over the whole subset), accuracy and macro-F1."""
    loss = (weighted_ce_sum(logits, y, w_cpu) / w_cpu[y].sum()).item()
    pred = logits.argmax(1).numpy()
    return {"loss": loss, "acc": float(np.mean(pred == y.numpy())), "macro_f1": macro_f1(y.numpy(), pred)}


class Timer:
    def __init__(self, cuda=True):
        self.cuda = cuda and torch.cuda.is_available()

    def __enter__(self):
        if self.cuda:
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if self.cuda:
            torch.cuda.synchronize()
        self.s = time.perf_counter() - self.t0
