"""Loading and pre-processing the OGW dataset #1 measurements used in the KE-GAN paper.

The measurement data are **not** distributed with this project (see ``docs/DATA.md``).
KE-GAN works on 40 kHz pitch-catch signals of the 36 paths T1-T6 -> T7-T12, pre-processed as
in the paper: block mean over 29 raw samples (10 MHz -> 344.8 kHz) and 10 blocks cropped on
each side, giving 432 time samples per path.

Input files (one folder, see :func:`resolve_data_dir`):

``all_X_healthy.npy``   raw intact-state signals, (12, 865128, 60): frequency x (66 pairs * 13108) x
                        measurement. Used to compute the 432-sample intact data **exactly**.
``all_train_images.npy`` intact-state signals pre-processed with a block mean of 20, (12, 60, 636, 36, 1).
``all_X_damaged.npy``   damaged-state signals pre-processed with a block mean of 20, (12, 28, 636, 36, 1, 1).

The raw damaged-state signals are not part of these files, so the damaged data are re-binned from
the 636-sample version (:func:`rebin_636_to_432`). The re-binning error, measured on the intact data
where the exact answer is known, is about 1.4 % of the measurement-to-measurement variability
(MSE 2.4e-7 V^2 vs 1.7e-5 V^2). To keep comparisons fair, :attr:`OGWData.healthy_rebinned` holds the
intact data passed through the same re-binning.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .geometry import RAW_INDEX_OF_PATH

RAW_FS = 10e6                      # Hz
RAW_SAMPLES = 13108                # samples per raw path
N_RAW_PAIRS = 66
DOWNSAMPLE = 29
CROP = 10
N_SAMPLES = 432                    # (13108 / 29) - 2 * 10
FS = RAW_FS / DOWNSAMPLE           # 344.8 kHz
FREQUENCIES_KHZ = tuple(range(40, 261, 20))
ENV_DATA = "KEGAN_DATA_DIR"
ENV_CACHE = "KEGAN_CACHE_DIR"
FILES = {"raw_healthy": "all_X_healthy.npy", "healthy_636": "all_train_images.npy",
         "damaged_636": "all_X_damaged.npy"}


def resolve_data_dir(data_dir: str | os.PathLike | None = None) -> Path:
    """Explicit argument > ``$KEGAN_DATA_DIR`` > ``<repo>/data``."""
    if data_dir is not None:
        return Path(data_dir)
    if os.environ.get(ENV_DATA):
        return Path(os.environ[ENV_DATA])
    return Path(__file__).resolve().parents[2] / "data"


def resolve_cache_dir(cache_dir: str | os.PathLike | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    if os.environ.get(ENV_CACHE):
        return Path(os.environ[ENV_CACHE])
    return Path(__file__).resolve().parents[2] / "data" / "cache"


def block_mean(x: np.ndarray, step: int) -> np.ndarray:
    """Mean over consecutive blocks of ``step`` samples along axis 0, keeping a partial last block.

    Identical to ``my_functions.resample`` of the original code for arrays with more than two axes.
    """
    n = int(np.ceil(x.shape[0] / step))
    return np.stack([x[i * step:(i + 1) * step].mean(0) for i in range(n)])


def preprocess_raw(raw_long: np.ndarray, step: int = DOWNSAMPLE, crop: int = CROP) -> np.ndarray:
    """Raw OGW records (66 * 13108, n) -> (n, T, 36): extract the 36 paths, block mean, crop."""
    if raw_long.shape[0] != N_RAW_PAIRS * RAW_SAMPLES:
        raise ValueError(f"expected {N_RAW_PAIRS * RAW_SAMPLES} raw rows, got {raw_long.shape[0]}")
    pairs = np.asarray(raw_long, float).reshape(N_RAW_PAIRS, RAW_SAMPLES, -1)
    paths = [block_mean(pairs[p], step)[crop:-crop] for p in RAW_INDEX_OF_PATH]  # each (T, n)
    return np.stack(paths, axis=2).transpose(1, 0, 2)


def rebin_636_to_432(x636: np.ndarray) -> np.ndarray:
    """(636, C) block-mean-20 signal -> (432, C) block-mean-29 signal.

    The 20-sample block means are interpolated back to the raw 10 MHz time axis with a cubic spline
    through the block centres and then averaged over 29-sample blocks. On the intact data, where the
    exact result is known, the error is 1.1 % RMS (linear interpolation: 3.0 %).
    """
    centres = (np.arange(x636.shape[0]) + CROP) * 20 + 9.5
    up = CubicSpline(centres, x636, axis=0)(np.arange(RAW_SAMPLES))
    return block_mean(up, DOWNSAMPLE)[CROP:-CROP]


@dataclass
class OGWData:
    """40 kHz OGW1 data in KE-GAN layout. Arrays are (n, 432, 36) float32, in volts."""

    healthy: np.ndarray            # (60, 432, 36) intact state, exact pre-processing
    damaged: np.ndarray            # (28, 432, 36) damaged state D1..D28, re-binned
    healthy_rebinned: np.ndarray   # (60, 432, 36) intact state through the same re-binning as `damaged`
    fs: float = FS

    @property
    def time_us(self) -> np.ndarray:
        return np.arange(self.healthy.shape[1]) / self.fs * 1e6


def build_ogw40(data_dir: str | os.PathLike | None = None) -> OGWData:
    """Build the 432-sample tensors from the OGW ``.npy`` files (slow: reads the 5 GB raw file)."""
    d = resolve_data_dir(data_dir)
    fi = FREQUENCIES_KHZ.index(40)
    h636 = np.load(d / FILES["healthy_636"], mmap_mode="r")[fi, :, :, :, 0].astype(float)
    d636 = np.load(d / FILES["damaged_636"], mmap_mode="r")[fi, :, :, :, 0, 0].astype(float)
    raw = np.asarray(np.load(d / FILES["raw_healthy"], mmap_mode="r")[fi], dtype=float)
    # sanity check: the raw pipeline must reproduce the 636-sample file exactly
    check = preprocess_raw(raw[:, :2], step=20)
    if not np.allclose(check, h636[:2], atol=1e-12):
        raise RuntimeError("raw intact data do not reproduce all_train_images.npy - unexpected file layout")
    healthy = preprocess_raw(raw)
    damaged = np.stack([rebin_636_to_432(x) for x in d636])
    healthy_rb = np.stack([rebin_636_to_432(x) for x in h636])
    return OGWData(healthy.astype(np.float32), damaged.astype(np.float32), healthy_rb.astype(np.float32))


def load_ogw40(data_dir: str | os.PathLike | None = None, cache_dir: str | os.PathLike | None = None,
               rebuild: bool = False) -> OGWData:
    """Load the 40 kHz tensors, building and caching them on first use."""
    cache = resolve_cache_dir(cache_dir) / "ogw1_f40_432.npz"
    if cache.exists() and not rebuild:
        z = np.load(cache)
        return OGWData(z["healthy"], z["damaged"], z["healthy_rebinned"])
    data = build_ogw40(data_dir)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, healthy=data.healthy, damaged=data.damaged, healthy_rebinned=data.healthy_rebinned)
    return data


def load_intact40(cache_dir: str | os.PathLike | None = None) -> np.ndarray:
    """Intact-state signals (60, 432, 36) only. Reads nothing but the 'healthy' array of the cache, so that
    training code cannot see damaged-state data. Run ``kegan prepare-data`` first."""
    cache = resolve_cache_dir(cache_dir) / "ogw1_f40_432.npz"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found; run `kegan prepare-data` first")
    with np.load(cache) as z:
        return z["healthy"]
