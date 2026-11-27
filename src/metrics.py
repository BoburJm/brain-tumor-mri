"""Evaluation metrics (assignment, Stage 2 "Required evaluation metrics"; Report 1, Section 6.3).

Macro-F1 is the primary metric. Accuracy is always reported together with the macro metrics.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)


def macro_f1(y, pred, k=4):
    return float(f1_score(y, pred, labels=list(range(k)), average="macro", zero_division=0))


def classification_metrics(y, prob):
    """y: (N,) class indices; prob: (N, K) softmax probabilities."""
    y, prob = np.asarray(y), np.asarray(prob)
    k = prob.shape[1]
    pred = prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=list(range(k)), zero_division=0)
    onehot = np.eye(k)[y]
    auc = [float(roc_auc_score(onehot[:, c], prob[:, c])) for c in range(k)]       # one-vs-rest
    ap = [float(average_precision_score(onehot[:, c], prob[:, c])) for c in range(k)]  # PR-AUC
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "macro_roc_auc_ovr": float(np.mean(auc)),
        "macro_pr_auc": float(np.mean(ap)),
        "per_class": {"precision": p.tolist(), "recall": r.tolist(), "f1": f.tolist(),
                      "support": s.tolist(), "roc_auc_ovr": auc, "pr_auc": ap},
        "confusion_matrix": confusion_matrix(y, pred, labels=list(range(k))).tolist(),
    }


def bootstrap_ci(y, prob, n_boot=2000, seed=0, alpha=0.05):
    """Percentile bootstrap CI over test images for accuracy, macro-F1 and macro OvR ROC-AUC."""
    y, prob = np.asarray(y), np.asarray(prob)
    k, n = prob.shape[1], len(y)
    pred = prob.argmax(1)
    onehot = np.eye(k)[y]
    rng = np.random.default_rng(seed)
    acc, f1, auc = [], [], []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(np.unique(y[i])) < k:          # every class must be present for macro scores
            continue
        acc.append(np.mean(pred[i] == y[i]))
        f1.append(macro_f1(y[i], pred[i], k))
        auc.append(np.mean([roc_auc_score(onehot[i, c], prob[i, c]) for c in range(k)]))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {m: [float(np.percentile(v, lo)), float(np.percentile(v, hi))]
            for m, v in (("accuracy", acc), ("macro_f1", f1), ("macro_roc_auc_ovr", auc))} | {
        "n_boot": len(acc)}


def mcnemar_exact(correct_a, correct_b):
    """Exact McNemar test on paired predictions (same test images). Returns b, c and p-value."""
    a, b_ = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    b = int(np.sum(a & ~b_))      # A right, B wrong
    c = int(np.sum(~a & b_))      # A wrong, B right
    p = 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)
    return {"a_only_correct": b, "b_only_correct": c, "p_value": p}
