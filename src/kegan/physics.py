"""Physical knowledge used as KE-GAN conditions (NumPy).

* **PCC condition** (case study 1): ``1 - |PCC|`` between a signal and an intact-state reference,
  per path. Computed from measured damaged-state signals, i.e. *known* target-domain knowledge.
* **TOF condition** (case study 2): time of flight of the wave scattered at the damage,
  ``(|A - D| + |D - S|) / c``, from the damage position only (constant group velocity,
  straight paths, isotropic plate). No damaged-state data needed.
* **TOF estimator** used in the generator loss of the original code: cross-correlation of the
  residual with the excitation wavelet followed by a differentiable "soft argmax"
  (``difargmax`` in the thesis, Eq. 6.13).
"""
from __future__ import annotations

import numpy as np

from .data import DOWNSAMPLE, FS, RAW_FS, RAW_SAMPLES
from .geometry import scatter_path_lengths

#: Group velocity (mm/s) used for the published TOF model (``KEGAN.py``).
C_AVG_LEGACY = 1220565.5827445746
#: Number of leading samples searched by the original TOF estimator.
TOF_WINDOW = 360


def tof_condition(points, c: float = C_AVG_LEGACY, fs: float = FS) -> np.ndarray:
    """Analytic TOF (in samples at ``fs``) of the wave scattered at ``points`` (n, 2) mm -> (n, 36)."""
    return scatter_path_lengths(points) / c * fs


def one_minus_pcc(x: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """``1 - |PCC|`` over time per path. ``x``: (..., T, 36); ``reference``: broadcastable."""
    xc = x - x.mean(axis=-2, keepdims=True)
    rc = reference - reference.mean(axis=-2, keepdims=True)
    num = (xc * rc).sum(-2)
    den = np.sqrt((xc ** 2).sum(-2) * (rc ** 2).sum(-2))
    return 1.0 - np.abs(num / den)


def pcc_condition(x: np.ndarray, healthy: np.ndarray, rng: np.random.Generator | None = None,
                  n_refs: int = 20, average: bool = False) -> np.ndarray:
    """PCC condition of signals ``x`` (n, T, 36) as in the original ``Rapid.correlationMetric``.

    The original draws one random reference among the first ``n_refs`` intact measurements per
    sample (``average=False``). ``average=True`` averages over all ``n_refs`` references instead
    (deterministic, used for plots).
    """
    refs = healthy[:n_refs]
    if average:
        return np.mean([one_minus_pcc(x, r) for r in refs], axis=0)
    rng = rng or np.random.default_rng()
    return one_minus_pcc(x, refs[rng.integers(n_refs, size=len(x))])


def excitation_wavelet() -> np.ndarray:
    """35-sample excitation template used by the original TOF estimator.

    The original used ``resample(Pitch[0], 29)[5:-412]`` from the raw HDF5 file, which is not part of
    the local data. It is approximated by a 5-cycle Hann-windowed 40 kHz tone burst starting at t = 0.
    """
    f0, n_cycles = 40e3, 5
    n = int(round(n_cycles / f0 * RAW_FS))
    burst = np.zeros(RAW_SAMPLES)
    burst[:n] = np.sin(2 * np.pi * f0 * np.arange(n) / RAW_FS) * np.hanning(n)
    blocks = burst.reshape(-1, DOWNSAMPLE).mean(1)
    return blocks[5:-412]


def soft_argmax_legacy(v: np.ndarray, power: float = 20.0, axis: int = 0) -> np.ndarray:
    """Double power normalisation of the original code (``difargmax``): index-weighted mean."""
    p = np.power(v.astype(np.float64), power)
    p = p / p.sum(axis=axis, keepdims=True)
    p = np.power(p, power)
    p = p / p.sum(axis=axis, keepdims=True)
    idx = np.arange(v.shape[axis], dtype=np.float64).reshape([-1 if i == axis else 1 for i in range(v.ndim)])
    return (p * idx).sum(axis=axis)


def estimate_tof_legacy(x: np.ndarray, baseline: np.ndarray, wavelet: np.ndarray | None = None) -> np.ndarray:
    """TOF (samples) of the residual ``x - baseline`` as in ``KEGAN.compute_tof``. x: (n, T, 36) -> (n, 36).

    Residual of the first 360 samples, cross-correlated with the wavelet ('same' padding, as TF conv2d),
    then :func:`soft_argmax_legacy` over time.
    """
    w = excitation_wavelet() if wavelet is None else wavelet
    r = (np.asarray(x, float) - baseline)[:, :TOF_WINDOW, :]
    k = len(w)
    pad_before = (k - 1) // 2
    rp = np.pad(r, ((0, 0), (pad_before, k - 1 - pad_before), (0, 0)))
    conv = np.stack([np.einsum("ntc,t->nc", rp[:, i:i + k, :], w) for i in range(TOF_WINDOW)], axis=1)
    return soft_argmax_legacy(conv, axis=1)
