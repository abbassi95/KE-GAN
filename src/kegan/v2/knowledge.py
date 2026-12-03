"""Damage-position sampling and time-of-flight knowledge calibrated from intact data."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import hilbert

from ..data import FS
from ..geometry import ACTUATORS, DAMAGE_POSITIONS, PATHS, SENSORS, TRANSDUCERS
from ..physics import C_AVG_LEGACY

GROUP_CENTRES = DAMAGE_POSITIONS.reshape(7, 4, 2).mean(1)
EXCLUSION_RADIUS = 40.0   # mm around each measured damage group
PACKET_FRACTION = 0.3     # chosen on intact data only (lowest direct-wave fit residual)


def sample_positions(n: int, rng: np.random.Generator, low=50.0, high=450.0, radius=EXCLUSION_RADIUS) -> np.ndarray:
    """Uniform random damage positions (n, 2) in mm, outside the exclusion zones of the measured damages."""
    out = np.empty((0, 2))
    while len(out) < n:
        p = rng.uniform(low, high, (2 * n, 2))
        d = np.linalg.norm(p[:, None, :] - GROUP_CENTRES[None], axis=-1).min(1)
        out = np.vstack([out, p[d > radius]])
    return out[:n]


def envelope(x: np.ndarray, axis: int = -2) -> np.ndarray:
    return np.abs(hilbert(x, axis=axis))


def first_packet(x: np.ndarray, start, fraction: float = PACKET_FRACTION) -> np.ndarray:
    """Time of the first envelope maximum of x (T, C) after `start` that reaches `fraction` of the largest
    envelope value after `start`. `start` is a scalar or (C,); returns (C,) samples."""
    env = envelope(x, axis=0)
    starts = np.broadcast_to(np.asarray(start, int), (x.shape[1],))
    out = np.empty(x.shape[1])
    for c, s0 in enumerate(starts):
        e = env[:, c]
        thr = fraction * e[s0:].max()
        idx = [t for t in range(s0 + 1, len(e) - 1) if e[t] >= thr and e[t] >= e[t - 1] and e[t] >= e[t + 1]]
        out[c] = idx[0] if idx else s0 + e[s0:].argmax()
    return out


def _angle(a, b):
    d = np.asarray(b, float) - np.asarray(a, float)
    return np.arctan2(d[..., 1], d[..., 0])


def _slowness_basis(theta):
    return np.stack([np.ones_like(theta), np.cos(2 * theta), np.cos(4 * theta)], axis=-1)


CROSSTALK_WINDOW = 40     # samples; the electrical crosstalk at excitation lies in this window


@dataclass
class VelocityModel:
    """Time of the wave packet = t0 + path length x slowness(theta), slowness = s0 + s2 cos 2theta + s4 cos 4theta.

    Times are in samples at the 432-sample rate and refer to the centre of the wave packet (envelope
    maximum of the first packet). t0 is the excitation instant, taken from the electrical crosstalk at the start of each record.
    """

    t0: float
    coef: np.ndarray          # (s0, s2, s4) in samples per mm
    residual_rms: float

    def slowness(self, theta):
        return _slowness_basis(np.asarray(theta, float)) @ self.coef

    def velocity_mm_per_us(self, theta):
        return FS / self.slowness(theta) / 1e6

    def tof(self, points) -> np.ndarray:
        """Time (samples) of the wave scattered at points (n, 2) mm, for the 36 paths: (n, 36)."""
        p = np.atleast_2d(np.asarray(points, float))
        a = np.array([TRANSDUCERS[i - 1] for i, _ in PATHS])
        s = np.array([TRANSDUCERS[j - 1] for _, j in PATHS])
        d1 = np.linalg.norm(p[:, None, :] - a[None], axis=-1)
        d2 = np.linalg.norm(s[None] - p[:, None, :], axis=-1)
        return self.t0 + d1 * self.slowness(_angle(a[None], p[:, None])) + d2 * self.slowness(_angle(p[:, None], s[None]))


def direct_wave_times(intact: np.ndarray) -> tuple[float, np.ndarray]:
    """Excitation instant (crosstalk peak) and time of the first wave packet per path, from intact data (n, T, 36)."""
    mean = intact.mean(0)
    t0 = float(np.median(envelope(mean, axis=0)[:CROSSTALK_WINDOW].argmax(0)))
    return t0, first_packet(mean, CROSSTALK_WINDOW)


def calibrate_velocity(intact: np.ndarray, isotropic: bool = False) -> VelocityModel:
    """Fit the slowness model to the direct-wave packet times of intact measurements (n, T, 36)."""
    t0, peaks = direct_wave_times(intact)
    a = np.array([TRANSDUCERS[i - 1] for i, _ in PATHS])
    s = np.array([TRANSDUCERS[j - 1] for _, j in PATHS])
    length = np.linalg.norm(s - a, axis=1)
    basis = _slowness_basis(_angle(a, s))[:, :1 if isotropic else 3]
    A = length[:, None] * basis
    sol, *_ = np.linalg.lstsq(A, peaks - t0, rcond=None)
    coef = np.zeros(3)
    coef[:len(sol)] = sol
    resid = peaks - t0 - A @ sol
    return VelocityModel(t0=t0, coef=coef, residual_rms=float(np.sqrt(np.mean(resid ** 2))))


@dataclass
class ConstantVelocity:
    """Knowledge of the published model: constant velocity, no time offset (``kegan.physics.tof_condition``)."""

    c: float = C_AVG_LEGACY

    def tof(self, points) -> np.ndarray:
        p = np.atleast_2d(np.asarray(points, float))
        d1 = np.linalg.norm(ACTUATORS[None, :, None, :] - p[:, None, None, :], axis=-1)
        d2 = np.linalg.norm(p[:, None, None, :] - SENSORS[None, None, :, :], axis=-1)
        return ((d1 + d2) / self.c * FS).reshape(len(p), 36)

    arrival = tof


def spreading_weights(points) -> np.ndarray:
    """Relative scattered-wave energy per path, 1 / (d1 d2), normalised to mean 1 over the 36 paths: (n, 36)."""
    p = np.atleast_2d(np.asarray(points, float))
    a = np.array([TRANSDUCERS[i - 1] for i, _ in PATHS])
    s = np.array([TRANSDUCERS[j - 1] for _, j in PATHS])
    d1 = np.maximum(np.linalg.norm(p[:, None, :] - a[None], axis=-1), 10.0)
    d2 = np.maximum(np.linalg.norm(s[None] - p[:, None, :], axis=-1), 10.0)
    w = 1.0 / (d1 * d2)
    return w / w.mean(1, keepdims=True)
