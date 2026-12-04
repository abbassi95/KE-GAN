"""KE-GAN generator and discriminator (PyTorch), numerically equivalent to the original Keras models.

Architecture (thesis Figs. 6.3 and 6.4; ``KEGAN.py``):

* Generator: input 432 = 396 noise + 36 condition values -> Dense(6144) -> reshape 12x2x256 ->
  ConvT(128, 16x4, /2x2) -> ConvT(64, 16x4, /3x3) -> ConvT(64, 16x4, /3x3) -> ConvT(1, 16x4, /2x1), tanh
  -> 432 time samples x 36 paths. BatchNorm + LeakyReLU after every layer but the last.
* Discriminator: Conv(64, 5x5, /2) -> Conv(128, 5x5, /2) -> Conv(128, 5x5, /3), each LeakyReLU +
  Dropout(0.2) -> Dense(1) -> sigmoid.

Keras specifics reproduced here: LeakyReLU slope 0.3, BatchNorm epsilon 1e-3 (momentum 0.99), TF
"same" padding (asymmetric, extra padding at the end), and NHWC flatten order.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

NOISE_DIM = 432
COND_DIM = 36
LEAKY_SLOPE = 0.3
BN_EPS = 1e-3
BN_MOMENTUM = 0.01  # = 1 - Keras momentum 0.99


class _ConvTransposeSame(nn.ConvTranspose2d):
    """ConvTranspose2d with TF/Keras ``padding='same'`` semantics (output = input * stride)."""

    def forward(self, x):
        y = super().forward(x)
        crops = []
        for k, s, n_in in zip(self.kernel_size, self.stride, x.shape[-2:], strict=True):
            total = max(k - s, 0)
            crops.append((total // 2, total // 2 + n_in * s))
        (h0, h1), (w0, w1) = crops
        return y[..., h0:h1, w0:w1].contiguous()   # a non-contiguous crop makes the following BatchNorm about 20x slower


class _Conv2dSame(nn.Conv2d):
    """Conv2d with TF/Keras ``padding='same'`` semantics (asymmetric padding, extra at the end)."""

    def forward(self, x):
        pads = []
        for k, s, n in zip(self.kernel_size[::-1], self.stride[::-1], x.shape[-1:-3:-1], strict=True):
            total = max((math.ceil(n / s) - 1) * s + k - n, 0)
            pads += [total // 2, total - total // 2]
        return super().forward(F.pad(x, pads))


class Generator(nn.Module):
    def __init__(self, noise_dim: int = NOISE_DIM):
        super().__init__()
        self.noise_dim = noise_dim
        self.fc = nn.Linear(noise_dim, 12 * 2 * 256, bias=False)
        self.bn0 = nn.BatchNorm1d(12 * 2 * 256, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.up1 = _ConvTransposeSame(256, 128, (16, 4), stride=(2, 2), bias=False)
        self.bn1 = nn.BatchNorm2d(128, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.up2 = _ConvTransposeSame(128, 64, (16, 4), stride=(3, 3), bias=False)
        self.bn2 = nn.BatchNorm2d(64, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.up3 = _ConvTransposeSame(64, 64, (16, 4), stride=(3, 3), bias=False)
        self.bn3 = nn.BatchNorm2d(64, eps=BN_EPS, momentum=BN_MOMENTUM)
        self.up4 = _ConvTransposeSame(64, 1, (16, 4), stride=(2, 1), bias=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z: (B, 432) -> signals (B, 432, 36)."""
        act = lambda t: F.leaky_relu(t, LEAKY_SLOPE)
        x = act(self.bn0(self.fc(z)))
        x = x.view(-1, 12, 2, 256).permute(0, 3, 1, 2)          # NHWC reshape -> NCHW
        x = act(self.bn1(self.up1(x)))
        x = act(self.bn2(self.up2(x)))
        x = act(self.bn3(self.up3(x)))
        return torch.tanh(self.up4(x))[:, 0]


class Discriminator(nn.Module):
    def __init__(self, dropout: float = 0.2):
        super().__init__()
        self.c1 = _Conv2dSame(1, 64, 5, stride=2)
        self.c2 = _Conv2dSame(64, 128, 5, stride=2)
        self.c3 = _Conv2dSame(128, 128, 5, stride=3)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(36 * 3 * 128, 1)

    def forward(self, x: torch.Tensor, logits: bool = False) -> torch.Tensor:
        """x: (B, 432, 36) -> probability of being real (B, 1); ``logits=True`` skips the sigmoid."""
        h = x[:, None]
        for c in (self.c1, self.c2, self.c3):
            h = self.drop(F.leaky_relu(c(h), LEAKY_SLOPE))
        h = h.permute(0, 2, 3, 1).flatten(1)                       # NHWC flatten order
        out = self.fc(h)
        return out if logits else torch.sigmoid(out)


def make_input(noise: torch.Tensor | np.ndarray, condition: torch.Tensor | np.ndarray | None) -> torch.Tensor:
    """Original input layout: the last 36 of the 432 noise values are replaced by the condition."""
    z = torch.as_tensor(np.asarray(noise), dtype=torch.float32).clone()
    if condition is not None:
        z[:, -COND_DIM:] = torch.as_tensor(np.asarray(condition), dtype=torch.float32)
    return z


# ---------------------------------------------------------------------------- Keras weight import
def _bn(prefix, w, i):
    return {f"{prefix}.weight": w[f"{i}/gamma"], f"{prefix}.bias": w[f"{i}/beta"],
            f"{prefix}.running_mean": w[f"{i}/moving_mean"], f"{prefix}.running_var": w[f"{i}/moving_variance"]}


def generator_state_from_keras(w: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Map exported Keras generator weights (keys ``'<layer_with_weights index>/<name>'``) to PyTorch."""
    sd = {"fc.weight": w["0/kernel"].T}
    sd.update(_bn("bn0", w, 1))
    for j, (conv, bn) in enumerate([(2, 3), (4, 5), (6, 7)], start=1):
        sd[f"up{j}.weight"] = w[f"{conv}/kernel"].transpose(3, 2, 0, 1)   # (kh,kw,out,in) -> (in,out,kh,kw)
        sd.update(_bn(f"bn{j}", w, bn))
    sd["up4.weight"] = w["8/kernel"].transpose(3, 2, 0, 1)
    return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32) for k, v in sd.items()}


def discriminator_state_from_keras(w: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    sd = {}
    for j in range(3):
        sd[f"c{j + 1}.weight"] = w[f"{j}/kernel"].transpose(3, 2, 0, 1)     # (kh,kw,in,out) -> (out,in,kh,kw)
        sd[f"c{j + 1}.bias"] = w[f"{j}/bias"]
    sd["fc.weight"] = w["3/kernel"].T
    sd["fc.bias"] = w["3/bias"]
    return {k: torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32) for k, v in sd.items()}
