"""Generator of KE-GAN v2 and the encoding of its condition.

The generator treats every path with the same weights (convolutions along time only): y_p = x_p + delta(x_p, c_p).
The condition of a path is either "intact" or a damage position, given to the network as geometry of that
path (time of flight, distances, path length) and as two time channels centred at the time of flight.
No wave shape is given to the generator.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..geometry import PATHS, TRANSDUCERS

N_COND = 6          # per-path condition features, see Condition.features
N_TIME = 2          # time channels, see Condition.time_channels
BUMP_WIDTH = 10.0   # samples, width of the Gaussian time channel

_A = np.array([TRANSDUCERS[i - 1] for i, _ in PATHS])
_S = np.array([TRANSDUCERS[j - 1] for _, j in PATHS])
PATH_LENGTH = np.linalg.norm(_S - _A, axis=1)


def distance_to_segments(points: np.ndarray) -> np.ndarray:
    """Distance (mm) from points (n, 2) to the 36 straight paths: (n, 36)."""
    p = np.atleast_2d(points)[:, None, :]
    ab = (_S - _A)[None]
    t = np.clip(((p - _A[None]) * ab).sum(-1) / (ab ** 2).sum(-1), 0, 1)
    return np.linalg.norm(p - (_A[None] + t[..., None] * ab), axis=-1)


def condition_features(points: np.ndarray, tof: np.ndarray, damaged: np.ndarray) -> np.ndarray:
    """Per-path features (n, 36, N_COND): damaged flag, then tof, d1, d2, distance to the path (zero for
    intact requests) and the path length. Lengths in units of 500 mm, times in units of 432 samples."""
    p = np.atleast_2d(points)
    f = damaged.astype(float)[:, None]
    d1 = np.linalg.norm(p[:, None, :] - _A[None], axis=-1)
    d2 = np.linalg.norm(p[:, None, :] - _S[None], axis=-1)
    feats = [np.broadcast_to(f, tof.shape), f * tof / 432, f * d1 / 500, f * d2 / 500,
             f * distance_to_segments(p) / 500, np.broadcast_to(PATH_LENGTH / 500, tof.shape)]
    return np.stack(feats, -1).astype(np.float32)


def time_channels(tof: torch.Tensor, flag: torch.Tensor, t: int) -> torch.Tensor:
    """(B, C) times of flight and (B,) damaged flags -> (B, C, N_TIME, T): a Gaussian bump at the time of
    flight and the time relative to it. Both are zero for intact requests."""
    time = torch.arange(t, device=tof.device, dtype=tof.dtype).view(1, 1, -1)
    rel = time - tof.unsqueeze(-1)
    f = flag.view(-1, 1, 1).to(tof.dtype)
    return torch.stack([f * torch.exp(-0.5 * (rel / BUMP_WIDTH) ** 2), f * rel / t], 2)


def _gn(c):
    return nn.GroupNorm(min(8, c // 4), c)


class Block(nn.Module):
    """Two convolutions; the second is modulated by the condition (FiLM, zero-initialised)."""

    def __init__(self, cin, cout, cond_dim, k=5):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, (k, 1), padding=(k // 2, 0))
        self.c2 = nn.Conv2d(cout, cout, (k, 1), padding=(k // 2, 0))
        self.n1, self.n2 = _gn(cout), nn.GroupNorm(min(8, cout // 4), cout, affine=False)
        self.film = nn.Linear(cond_dim, 2 * cout)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)

    def forward(self, x, e):
        """x (B, ch, T, C); e (B, C, cond_dim)."""
        x = F.leaky_relu(self.n1(self.c1(x)), 0.2)
        g, b = self.film(e).permute(0, 2, 1)[:, :, None].chunk(2, 1)
        return F.leaky_relu(self.n2(self.c2(x)) * (1 + g) + b, 0.2)


class LoopGenerator(nn.Module):
    """y = x + delta(x, c) for x (B, T, C) in normalised units. With out_init_std = 0 the last layer is
    zero-initialised and an untrained generator returns its input exactly. At exactly zero change the
    condition loss and the change penalty have zero gradient, so a generator trained without the second
    pass and the discriminator needs out_init_std > 0 to start moving."""

    def __init__(self, ch=(16, 32, 48, 64, 64), cond_dim: int = 64, out_init_std: float = 0.0):
        super().__init__()
        self.cond = nn.Sequential(nn.Linear(N_COND, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.enc = nn.ModuleList()
        cin = 1 + N_TIME
        for c in ch[:-1]:
            self.enc.append(Block(cin, c, cond_dim))
            cin = c
        self.mid = Block(ch[-2], ch[-1], cond_dim)
        self.dec = nn.ModuleList()
        cin = ch[-1]
        for skip in reversed(ch[:-1]):
            self.dec.append(Block(cin + skip, skip, cond_dim))
            cin = skip
        self.out = nn.Conv2d(ch[0], 1, (7, 1), padding=(3, 0))
        nn.init.normal_(self.out.weight, std=out_init_std)
        nn.init.zeros_(self.out.bias)

    def delta(self, x: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        """x (B, T, C), feats (B, C, N_COND) -> (B, T, C)."""
        b, t, c = x.shape
        flag, tof = feats[..., 0], feats[..., 1] * 432
        h = torch.cat([x.permute(0, 2, 1).unsqueeze(2), time_channels(tof, flag[:, 0], t)], 2)  # (B, C, 3, T)
        h = h.permute(0, 2, 3, 1)                                                                # (B, 3, T, C)
        e = self.cond(feats)
        skips = []
        for blk in self.enc:
            h = blk(h, e)
            skips.append(h)
            h = F.avg_pool2d(h, (2, 1))
        h = self.mid(h, e)
        for blk, s in zip(self.dec, reversed(skips)):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, s], 1), e)
        return self.out(h)[:, 0]

    def forward(self, x: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x, feats)
