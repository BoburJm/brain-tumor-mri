"""Grad-CAM (Selvaraju et al., ICCV 2017) for the three compared models - own implementation.

    cam = ReLU( sum_k  alpha_k * A_k ),   alpha_k = mean over (i, j) of d y_c / d A_k[i, j]

A = activations of a target layer, y_c = logit of the explained class c (before softmax).
The map is upsampled to 224 x 224 and scaled to [0, 1] per image. Used by
scripts/gradcam.py (analysis, RQ4) and by the application (app/predictor.py).
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .preprocess import BG_THR


def vit_reshape(t):
    """ViT tokens (B, 197, 768) -> feature map (B, 768, 14, 14): drop the class token."""
    t = t[:, 1:, :]
    s = int(round(t.shape[1] ** 0.5))
    return t.reshape(t.shape[0], s, s, t.shape[2]).permute(0, 3, 1, 2)


def target_layer(model, name):
    """(layer, reshape) used for Grad-CAM. ResNet50 / EfficientNet-B0: last convolutional block
    (7 x 7 map). ViT-B/16: LayerNorm before the last self-attention (14 x 14 patch tokens)."""
    if name == "resnet50":
        return model.layer4[-1], None
    if name == "efficientnet_b0":
        return model.features[-1], None
    if name == "vit_b_16":
        return model.encoder.layers[-1].ln_1, vit_reshape
    raise ValueError(f"unknown model {name}")


class GradCAM:
    """A forward hook keeps the target layer's activations; their gradient is then taken with
    torch.autograd.grad (no parameter gradients are accumulated)."""

    def __init__(self, model, layer, reshape=None):
        self.model, self.reshape = model.eval(), reshape
        self.acts = None
        self.handle = layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        self.acts = output

    def remove(self):
        self.handle.remove()

    def __call__(self, x, target=None):
        """x: normalised batch (B, 3, H, W). target: class index per image (None = predicted).
        Returns (cam (B, H, W) in [0, 1], logits (B, K)), both detached."""
        with torch.enable_grad():
            logits = self.model(x.detach())
            if target is None:
                target = logits.argmax(1)
            target = torch.as_tensor(target, device=logits.device).view(-1, 1)
            # the images of a batch are independent (eval mode), so the gradient of the summed
            # target logits w.r.t. one image's activations is the gradient of its own logit
            (grads,) = torch.autograd.grad(logits.gather(1, target).sum(), self.acts)
        a, g = self.acts.detach(), grads.detach()
        if self.reshape is not None:
            a, g = self.reshape(a), self.reshape(g)
        alpha = g.mean(dim=(2, 3), keepdim=True)                    # one weight per channel
        cam = F.relu((alpha * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        peak = cam.flatten(1).max(1).values.view(-1, 1, 1)
        cam = torch.where(peak > 0, cam / peak.clamp_min(1e-12), torch.zeros_like(cam))
        self.acts = None
        return cam, logits.detach()


@torch.no_grad()
def vit_attention_rollout(model, x):
    """Attention rollout (Abnar & Zuidema, ACL 2020) for torchvision ViT - a second, gradient-free
    explanation used to cross-check Grad-CAM on ViT. Per layer: attention softmax(QK^T/sqrt(d))
    recomputed from the LayerNorm input and the layer's own Q/K weights, averaged over heads,
    mixed 50/50 with the identity (residual path) and row-normalised; layers are multiplied.
    The class-token row over the 196 patches is the map. Class-agnostic.
    Returns (map (B, H, W) in [0, 1], logits)."""
    inputs = []
    hooks = [blk.ln_1.register_forward_hook(lambda mod, i, o: inputs.append(o)) for blk in model.encoder.layers]
    try:
        logits = model(x)
    finally:
        for h in hooks:
            h.remove()
    b, n, d = inputs[0].shape
    eye = torch.eye(n, device=x.device)
    rollout = eye.expand(b, n, n)
    for blk, t in zip(model.encoder.layers, inputs):
        att = blk.self_attention
        h = att.num_heads
        q, k, _ = F.linear(t, att.in_proj_weight, att.in_proj_bias).chunk(3, dim=-1)
        q = q.view(b, n, h, d // h).transpose(1, 2)
        k = k.view(b, n, h, d // h).transpose(1, 2)
        a = torch.softmax(q @ k.transpose(-1, -2) / (d // h) ** 0.5, dim=-1).mean(1)
        a = 0.5 * a + 0.5 * eye
        rollout = (a / a.sum(-1, keepdim=True)) @ rollout
    s = int(round((n - 1) ** 0.5))
    m = rollout[:, 0, 1:].reshape(b, 1, s, s)
    m = F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    return m / m.flatten(1).max(1).values.view(-1, 1, 1).clamp_min(1e-12), logits


def head_mask(img_uint8, thr=BG_THR):
    """Head pixels of a preprocessed image (same threshold as the Stage 1 head crop)."""
    return img_uint8 > thr


def border_mask(size=224, frac=0.10):
    """Outer frame of the image, `frac` of the side on every edge."""
    m = np.ones((size, size), bool)
    b = int(round(frac * size))
    m[b:size - b, b:size - b] = False
    return m


def cam_shares(cam, img_uint8):
    """Share of the CAM mass inside the head mask and in the 10 % border frame.
    NaN if the map is empty (all channels cancelled by the ReLU)."""
    total = float(cam.sum())
    if total <= 0:
        return float("nan"), float("nan")
    return (float(cam[head_mask(img_uint8)].sum() / total),
            float(cam[border_mask(cam.shape[0])].sum() / total))


def overlay(img_uint8, cam, alpha=0.45):
    """Grey 224 x 224 image + CAM in [0, 1] -> RGB uint8 overlay (jet colour map)."""
    heat = cv2.applyColorMap(np.uint8(255 * np.clip(cam, 0, 1)), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
    grey = np.repeat(img_uint8[..., None], 3, axis=2).astype(np.float32)
    return np.uint8(np.clip((1 - alpha) * grey + alpha * heat, 0, 255))
