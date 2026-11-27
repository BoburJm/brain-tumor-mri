"""Split, class weights, loss (Report 1, Eq. 1), gradient accumulation, schedule, metrics."""
import numpy as np
import torch
import torch.nn as nn

from src.data import MRIDataset, class_weights, read_split
from src.engine import warmup_cosine, weighted_ce_sum
from src.metrics import classification_metrics, mcnemar_exact
from src.utils import ROOT, load_config

SPLIT = ROOT / "data/splits/split_seed42.csv"


def test_split_counts():
    df = read_split(SPLIT)
    assert df.subset.value_counts().to_dict() == {"train": 1973, "val": 426, "test": 425}
    per = df.groupby(["label", "subset"]).size().unstack()
    assert per.loc["glioma_tumor"].tolist() == [133, 617, 133]      # test, train, val
    assert per.loc["no_tumor"].tolist() == [46, 212, 46]


def test_class_weights_report1():
    df = read_split(SPLIT)
    w = class_weights(df[df.subset == "train"].y.values)
    assert np.round(w, 2).tolist() == [0.80, 0.87, 2.33, 0.85]    # glioma, meningioma, no tumor, pituitary


def test_loss_equals_weighted_mean_cross_entropy():
    torch.manual_seed(0)
    logits, y = torch.randn(32, 4), torch.randint(0, 4, (32,))
    w = torch.tensor([0.80, 0.87, 2.33, 0.85])
    ours = weighted_ce_sum(logits, y, w) / w[y].sum()
    eq1 = -(w[y] * torch.log_softmax(logits, 1)[torch.arange(32), y]).sum() / w[y].sum()
    ref = nn.CrossEntropyLoss(weight=w)(logits, y)
    assert torch.allclose(ours, eq1) and torch.allclose(ours, ref)


def test_gradient_accumulation_is_equivalent():
    """2 x 16 micro-batches with the loss divided by the weight sum of the full batch give the
    same gradient as one batch of 32 (valid for models without BatchNorm, e.g. ViT)."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(10, 8), nn.LayerNorm(8), nn.GELU(), nn.Linear(8, 4))
    x, y = torch.randn(32, 10), torch.randint(0, 4, (32,))
    w = torch.tensor([0.80, 0.87, 2.33, 0.85])
    model.zero_grad(); (weighted_ce_sum(model(x), y, w) / w[y].sum()).backward()
    g_full = [p.grad.clone() for p in model.parameters()]
    model.zero_grad()
    for xs, ys in zip(x.split(16), y.split(16)):
        (weighted_ce_sum(model(xs), ys, w) / w[y].sum()).backward()
    for a, p in zip(g_full, model.parameters()):
        assert torch.allclose(a, p.grad, atol=1e-6)


def test_warmup_cosine():
    f = warmup_cosine(total_steps=100, warmup_steps=10)
    assert f(0) == 0.1 and f(9) == 1.0 and abs(f(10) - 1.0) < 1e-9
    assert abs(f(55) - 0.5) < 1e-9 and f(100) == 0.0


def test_validation_images_not_augmented():
    imgs = np.random.default_rng(0).integers(0, 255, (3, 224, 224), dtype=np.uint8)
    ds = MRIDataset(imgs, [0, 1, 2], train=False, seed=1)
    assert all(np.array_equal(ds[i][0].numpy(), imgs[i]) for i in range(3))
    ds_tr = MRIDataset(imgs, [0, 1, 2], train=True, seed=1)
    assert not np.array_equal(ds_tr[0][0].numpy(), imgs[0])


def test_configs_share_protocol():
    cfgs = {m: load_config(ROOT / f"configs/{m}.yaml") for m in ("efficientnet_b0", "resnet50", "vit_b_16")}
    for c in cfgs.values():
        assert c["data"]["split_csv"] == "data/splits/split_seed42.csv"
        assert {k: c["train"][k] for k in ("batch_size", "max_epochs", "warmup_epochs", "patience")} == \
            {"batch_size": 32, "max_epochs": 30, "warmup_epochs": 2, "patience": 5}
        assert isinstance(c["optimizer"]["lr"], float)
    assert cfgs["vit_b_16"]["optimizer"] == {"lr": 5e-5, "weight_decay": 0.05}
    assert cfgs["resnet50"]["optimizer"] == {"lr": 1e-4, "weight_decay": 1e-4}


def test_metrics_perfect_and_mcnemar():
    y = np.array([0, 1, 2, 3] * 5)
    m = classification_metrics(y, np.eye(4)[y] * 0.9 + 0.025)
    assert m["accuracy"] == m["macro_f1"] == m["macro_roc_auc_ovr"] == 1.0
    r = mcnemar_exact([1, 1, 1, 0], [1, 0, 0, 0])
    assert r["a_only_correct"] == 2 and r["b_only_correct"] == 0 and r["p_value"] == 0.5
