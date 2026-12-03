"""Differentiable condition losses on generated signals (PyTorch). Signals are (B, T, C) with C = 36 paths."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ..physics import TOF_WINDOW, excitation_wavelet

_W = excitation_wavelet()
WAVELET = _W / np.sqrt((_W ** 2).sum())   # unit energy


def matched_filter(x: torch.Tensor) -> torch.Tensor:
    """Cross-correlation of every path of x (B, T, C) with the excitation wavelet, 'same' length."""
    b, t, c = x.shape
    w = torch.as_tensor(WAVELET, dtype=x.dtype, device=x.device).view(1, 1, -1)
    y = F.conv1d(x.permute(0, 2, 1).reshape(b * c, 1, t), w, padding=len(WAVELET) // 2)
    return y.view(b, c, t).permute(0, 2, 1)


def envelope(x: torch.Tensor) -> torch.Tensor:
    """Magnitude of the analytic signal along time for x (B, T, C)."""
    t = x.shape[1]
    h = torch.zeros(t, device=x.device, dtype=x.dtype)
    h[0] = 1
    if t % 2 == 0:
        h[t // 2] = 1
        h[1:t // 2] = 2
    else:
        h[1:(t + 1) // 2] = 2
    xa = torch.fft.ifft(torch.fft.fft(x, dim=1) * h.view(1, -1, 1), dim=1)
    return xa.abs()


def window_masks(tof: torch.Tensor, t: int, half_width: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Masks (B, T, C) of the arrival window |time - tof| <= half_width and of the time before it."""
    time = torch.arange(t, device=tof.device, dtype=tof.dtype).view(1, -1, 1)
    tof = tof.unsqueeze(1)
    return (torch.abs(time - tof) <= half_width).to(tof.dtype), (time < tof - half_width).to(tof.dtype)


def window_energy(d: torch.Tensor, tof: torch.Tensor, half_width: float):
    """Energy of the matched-filtered residual d in the arrival window, before it, and in total: (B, C) each."""
    e = matched_filter(d) ** 2
    win, pre = window_masks(tof, d.shape[1], half_width)
    return (e * win).sum(1), (e * pre).sum(1), e.sum(1)


def matched_filter_loss(d: torch.Tensor, tof: torch.Tensor, target_energy: torch.Tensor | None, half_width: float = 20.0,
                        causal_weight: float = 1.0, amp_weight: float = 1.0, eps: float = 1e-12) -> dict[str, torch.Tensor]:
    """Losses on a residual d (B, T, C) for target times tof (B, C) in samples.

    time:   1 - fraction of matched-filter energy inside the window
    causal: fraction before the window
    amp:    squared log ratio of window energy to `target_energy` (B, C); skipped if None
    """
    e_win, e_pre, e_tot = window_energy(d, tof, half_width)
    out = {"time": (1 - e_win / (e_tot + eps)).mean(), "causal": (e_pre / (e_tot + eps)).mean()}
    total = out["time"] + causal_weight * out["causal"]
    if target_energy is not None:
        out["amp"] = ((torch.log(e_win + eps) - torch.log(target_energy + eps)) ** 2).mean()
        total = total + amp_weight * out["amp"]
    out["total"] = total
    return out


def difargmax_tof(r: torch.Tensor, power: float = 20.0) -> torch.Tensor:
    """TOF estimate of the original code: residual (B, T, C) correlated with the wavelet, double power-20
    normalisation, index-weighted mean over the first 360 samples. Returns (B, C) samples."""
    w = torch.as_tensor(excitation_wavelet(), dtype=torch.float64, device=r.device).view(1, 1, -1)
    b, _, c = r.shape
    x = r[:, :TOF_WINDOW].double().permute(0, 2, 1).reshape(b * c, 1, TOF_WINDOW)
    conv = F.conv1d(x, w, padding=len(excitation_wavelet()) // 2).view(b, c, TOF_WINDOW)
    p = conv ** power
    p = p / (p.sum(-1, keepdim=True) + 1e-300)
    p = p ** power
    p = p / (p.sum(-1, keepdim=True) + 1e-300)
    idx = torch.arange(TOF_WINDOW, device=r.device, dtype=torch.float64)
    return (p * idx).sum(-1).to(r.dtype)


def direct_wave_energy(intact_mean: np.ndarray, direct_times: np.ndarray, half_width: float = 20.0) -> float:
    """Mean over paths of the matched-filter energy of the intact signal around its direct-wave time."""
    x = torch.as_tensor(intact_mean[None], dtype=torch.float64)
    e_win, _, _ = window_energy(x, torch.as_tensor(direct_times[None], dtype=torch.float64), half_width)
    return float(e_win.mean())
