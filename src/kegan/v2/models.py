"""Generators of the variants: the paper generator on the full signal, and the residual generator x = b + D."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..models import COND_DIM, NOISE_DIM, Generator

B_EMBED = 64
RESIDUAL_SCALE = 0.1  # V; the tanh output of the generator is scaled to this range


class FullGenerator(nn.Module):
    """Paper generator: input [noise (396), condition (36)], output the whole signal (B, 432, 36)."""

    residual = False

    def __init__(self):
        super().__init__()
        self.gen = Generator()

    def forward(self, z: torch.Tensor, cond: torch.Tensor, b: torch.Tensor | None = None) -> torch.Tensor:
        return self.gen(torch.cat([z[:, :NOISE_DIM - COND_DIM], cond], 1))


class BaselineEncoder(nn.Module):
    """Compress an intact signal (B, 432, 36) into B_EMBED values."""

    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(36, 32, 15, stride=4, padding=7)
        self.c2 = nn.Conv1d(32, 32, 15, stride=4, padding=7)
        self.fc = nn.Linear(32 * 4, B_EMBED)

    def forward(self, b):
        h = F.leaky_relu(self.c1(b.permute(0, 2, 1)), 0.2)
        h = F.leaky_relu(self.c2(h), 0.2)
        return self.fc(F.adaptive_avg_pool1d(h, 4).flatten(1))


class ResidualGenerator(nn.Module):
    """x = b + D(z, c, b). Same generator body as the paper; input [noise (332), embedding of b (64), condition (36)]."""

    residual = True

    def __init__(self, scale: float = RESIDUAL_SCALE):
        super().__init__()
        self.gen = Generator()
        self.enc = BaselineEncoder()
        self.scale = scale

    def delta(self, z, cond, b):
        n = NOISE_DIM - COND_DIM - B_EMBED
        return self.scale * self.gen(torch.cat([z[:, :n], self.enc(b), cond], 1))

    def forward(self, z: torch.Tensor, cond: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return b + self.delta(z, cond, b)
