"""The three compared architectures (Report 1, Section 6.1; decisions D7, D11).

All start from torchvision ImageNet-1k weights; the classification head is replaced by a
new 4-output linear layer (PyTorch default initialisation, seeded) and the whole network is
fine-tuned.
"""
import torch.nn as nn
from torchvision import models as tvm

WEIGHTS = {
    "resnet50": tvm.ResNet50_Weights.IMAGENET1K_V2,
    "efficientnet_b0": tvm.EfficientNet_B0_Weights.IMAGENET1K_V1,
    "vit_b_16": tvm.ViT_B_16_Weights.IMAGENET1K_V1,
}
DISPLAY = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet50", "vit_b_16": "ViT-B/16"}


def build_model(name, num_classes=4, pretrained=True):
    weights = WEIGHTS[name] if pretrained else None
    if name == "resnet50":
        m = tvm.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=weights)            # classifier = Dropout(0.2) + Linear
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    elif name == "vit_b_16":
        m = tvm.vit_b_16(weights=weights)
        m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    else:
        raise ValueError(f"unknown model {name}")
    return m


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
