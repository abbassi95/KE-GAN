"""In-band packet condition: the change must be a copy of the direct-wave packet of the path, with free
amplitude and phase, placed at the time of flight of the scattered wave.

The template of each path is the direct-wave packet cut from the band-passed mean of the training intact
signals. For a change d of one path the condition projects d on the template at the time of flight and on
its Hilbert transform (which together allow any phase). Two terms:

- shape: 1 - projected energy / energy of d. Energy outside the excitation band, at other times or with
  another waveform is not in the projection and counts against it;
- amp: squared log ratio of the projected energy to kappa x mean template energy x geometric spreading.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from ..data import FS

BAND = (15e3, 80e3)   # Hz
PACKET_HALF = 30      # samples


def bandpass(x: np.ndarray, axis: int = -2, band=BAND) -> np.ndarray:
    """Zero-phase 4th-order Butterworth band-pass along time."""
    sos = butter(4, band, btype="band", fs=FS, output="sos")
    return sosfiltfilt(sos, x, axis=axis)


def band_share(d: torch.Tensor, band=BAND) -> torch.Tensor:
    """Share of the energy of d (B, T, C) between band[0] and band[1], per sample (B,)."""
    p = torch.fft.rfft(d, dim=1).abs() ** 2
    f = torch.fft.rfftfreq(d.shape[1], 1 / FS).to(d.device)
    m = ((f >= band[0]) & (f <= band[1])).to(d.dtype).view(1, -1, 1)
    return (p * m).sum((1, 2)) / (p.sum((1, 2)) + 1e-20)


def make_templates(intact_mean: np.ndarray, direct: np.ndarray, half: int = PACKET_HALF) -> dict:
    """Direct-wave packets (C, 2 half + 1) of the band-passed intact mean (T, C), Hann-windowed around the
    direct-wave time of each path, and the offset of each packet's first sample from that time."""
    xm = bandpass(intact_mean, axis=0)
    t = xm.shape[0]
    centre = np.round(direct).astype(int)
    idx = centre[:, None] + np.arange(-half, half + 1)[None]
    packets = xm[np.clip(idx, 0, t - 1), np.arange(xm.shape[1])[:, None]] * np.hanning(2 * half + 1)[None]
    return {"packets": packets.astype(np.float32), "offset": (centre - half - direct).astype(np.float32)}


def _analytic_imag(x: torch.Tensor, dim: int) -> torch.Tensor:
    t = x.shape[dim]
    h = torch.zeros(t, device=x.device, dtype=x.dtype)
    h[0] = 1
    if t % 2 == 0:
        h[t // 2] = 1
        h[1:t // 2] = 2
    else:
        h[1:(t + 1) // 2] = 2
    shape = [1] * x.dim()
    shape[dim] = t
    return torch.fft.ifft(torch.fft.fft(x, dim=dim) * h.view(shape), dim=dim).imag


def place(packets: torch.Tensor, offset: torch.Tensor, tof: torch.Tensor, t: int) -> torch.Tensor:
    """Templates placed at tof (B, C): (B, C, T, 2), the packet and its Hilbert transform. Linear interpolation
    for fractional times."""
    k = packets.shape[1]
    time = torch.arange(t, device=tof.device, dtype=tof.dtype).view(1, 1, -1)
    j = time - tof.unsqueeze(-1) - offset.view(1, -1, 1)          # packet sample index (float)
    j0 = torch.floor(j)
    w = j - j0
    j0 = j0.long()
    pk = packets.unsqueeze(0).expand(tof.shape[0], -1, -1)
    def at(i):
        valid = (i >= 0) & (i < k)
        return torch.gather(pk, 2, i.clamp(0, k - 1)) * valid
    col = at(j0) * (1 - w) + at(j0 + 1) * w
    return torch.stack([col, _analytic_imag(col, 2)], -1)


def packet_terms(d: torch.Tensor, cols: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> dict:
    """Per-sample terms (B,) for a change d (B, T, C) and placed templates cols (B, C, T, 2): shape (share of
    the energy of d outside the projection), amp (squared log ratio of projected energy to target (B, C)),
    and the projected-energy share itself."""
    dd = d.permute(0, 2, 1)                                         # (B, C, T)
    g = cols.transpose(-1, -2) @ cols                               # (B, C, 2, 2)
    b = (cols * dd.unsqueeze(-1)).sum(2)                            # (B, C, 2)
    g = g + eps * torch.eye(2, device=d.device, dtype=d.dtype)
    coef = torch.linalg.solve(g, b.unsqueeze(-1)).squeeze(-1)
    e_proj = (b * coef).sum(-1)                                     # (B, C)
    e_tot = (dd ** 2).sum(-1)
    share = e_proj / (e_tot + eps)
    amp = (torch.log(e_proj + eps) - torch.log(target + eps)) ** 2
    return {"shape": (1 - share).mean(1), "amp": amp.mean(1), "share": share.mean(1)}
