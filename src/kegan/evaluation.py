"""Evaluation of generated guided-wave data against measurements, with reference baselines.

The damage information lives in the **damage signature** (signal in the damaged state minus the mean
signal in the intact state), not in the raw signal, which is dominated by the intact response both
share. Metrics therefore include:

* raw MSE (as reported in the paper),
* signature NMSE (1.0 = no better than predicting "no damage"), signature correlation, energy ratio,
* spatial plausibility: Spearman correlation between the per-path signature energy and the proximity of
  the damage to each path (real data: about 0.40 for every damage),
* condition fulfilment, diversity and memorisation for the intact state.

Reference "generators" every KE-GAN result should be compared with:

* ``copy``: an intact-state measurement used as damaged-state data,
* ``noise_at_pcc``: intact measurement + white noise scaled to reach the PCC condition,
* ``physics_echo``: intact measurement + excitation wavelet at the analytic TOF, amplitude per path
  fitted to the real signature (an oracle upper bound for an "echo at the right time" model).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import spearmanr

from .data import OGWData
from .geometry import DAMAGE_POSITIONS, DAMAGE_POSITIONS_LEGACY, distance_to_paths
from .models import NOISE_DIM, make_input
from .physics import estimate_tof_legacy, excitation_wavelet, pcc_condition, tof_condition


def mse(a, b) -> float:
    return float(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2))


@torch.no_grad()
def generate(generator, condition, rng: np.random.Generator, n: int | None = None) -> np.ndarray:
    """Sample (n, 432, 36) signals. ``condition``: (n, 36) or None (pure noise in all 432 inputs)."""
    n = len(condition) if condition is not None else (n or 1)
    z = rng.standard_normal((n, NOISE_DIM)).astype(np.float32)
    return generator(make_input(z, condition)).numpy()


def signature_scores(x: np.ndarray, measured: np.ndarray, intact_mean: np.ndarray) -> tuple[float, float, float]:
    """Compare damage signatures of candidates ``x`` (n,T,36) with one measurement (T,36).

    Returns (NMSE averaged over paths, correlation averaged over paths and samples, median energy ratio).
    """
    rr, rg = measured - intact_mean, x - intact_mean
    nmse = float(np.mean(((rg - rr) ** 2).sum((0, 1)) / len(x) / (rr ** 2).sum(0)))
    rc, gc = rr - rr.mean(0), rg - rg.mean(1, keepdims=True)
    corr = (gc * rc).sum(1) / np.sqrt((gc ** 2).sum(1) * (rc ** 2).sum(0))
    energy = float(np.median((rg ** 2).sum(1) / (rr ** 2).sum(0)))
    return nmse, float(np.mean(corr)), energy


def proximity_spearman(path_energy: np.ndarray, position) -> float:
    """Spearman correlation between per-path signature energy and closeness of the damage to each path."""
    return float(spearmanr(-distance_to_paths(position), path_energy)[0])


def physics_echo(base: np.ndarray, measured: np.ndarray, tof: np.ndarray, wavelet: np.ndarray) -> np.ndarray:
    """Oracle physics model: ``base + A * w(t - TOF)`` with A per path fitted to the measured signature."""
    out = base.copy()
    k, half = len(wavelet), len(wavelet) // 2
    for p in range(base.shape[1]):
        s = np.zeros(base.shape[0])
        c = int(round(tof[p]))
        lo, hi = max(c - half, 0), min(c - half + k, base.shape[0])
        if hi > lo:
            s[lo:hi] = wavelet[lo - (c - half):hi - (c - half)]
        a = s @ (measured[:, p] - base[:, p]) / max(s @ s, 1e-12)
        out[:, p] += a * s
    return out


def noise_at_pcc(base: np.ndarray, target: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Intact signals ``base`` (n,T,36) + white noise so that 1-|PCC| reaches ``target`` (n,36) on average."""
    rho = 1.0 - target
    sigma = base.std(1, keepdims=True) * np.sqrt(np.clip(1.0 / rho[:, None, :] ** 2 - 1.0, 0.0, None))
    return base + rng.standard_normal(base.shape) * sigma


@dataclass
class Evaluation:
    healthy: dict = field(default_factory=dict)
    damaged: dict = field(default_factory=dict)       # method -> dict of mean metrics
    conditions: dict = field(default_factory=dict)
    conditioning: dict = field(default_factory=dict)

    def to_markdown(self) -> str:
        lines = ["### Intact state", "", "| metric | value |", "|---|---|"]
        lines += [f"| {k} | {v:.2e} |" for k, v in self.healthy.items()]
        lines += ["", "### Damaged state (28 damages)", "",
                  "| method | raw MSE (V²) | signature NMSE | signature corr. | energy ratio |", "|---|---|---|---|---|"]
        for k, v in self.damaged.items():
            lines.append(f"| {k} | {v['raw_mse']:.2e} | {v['nmse']:.2f} | {v['corr']:+.2f} | {v['energy']:.2f} |")
        lines += ["", "### Conditions", "", "| quantity | value |", "|---|---|"]
        lines += [f"| {k} | {v:.3g} |" for k, v in self.conditions.items()]
        lines += ["", "### Does the condition steer the output?", "", "| quantity | value |", "|---|---|"]
        lines += [f"| {k} | {v:.3g} |" for k, v in self.conditioning.items()]
        return "\n".join(lines)


def evaluate_published(data: OGWData, g_pcc, g_tof, n_per: int = 10, seed: int = 0) -> Evaluation:
    """Full evaluation of the published PCC and TOF models against the reference baselines."""
    rng = np.random.default_rng(seed)
    H, D, Hrb = (a.astype(float) for a in (data.healthy, data.damaged, data.healthy_rebinned))
    intact_mean = Hrb.mean(0)
    w = excitation_wavelet()
    ev = Evaluation()

    # ---- intact state with the PCC model (intact-state condition), thesis protocol
    Xh = generate(g_pcc, pcc_condition(H[rng.integers(20, 60, 60)], H, rng), rng)
    ev.healthy = {
        "MSE intact vs intact (reference)": float(np.mean([np.mean([mse(H[r], H[k]) for k in range(60) if k != r]) for r in range(60)])),
        "MSE intact vs generated": float(np.mean([np.mean([mse(H[r], x) for x in Xh]) for r in range(60)])),
        "diversity intact (mean pairwise MSE)": float(np.mean([mse(H[i], H[j]) for i in range(30) for j in range(i + 1, 30)])),
        "diversity generated (mean pairwise MSE)": float(np.mean([mse(Xh[i], Xh[j]) for i in range(30) for j in range(i + 1, 30)])),
    }

    # ---- damaged state
    rows: dict[str, list] = {k: [] for k in ("copy intact measurement", "intact + noise at PCC",
                                             "physics echo (oracle amplitude)", "KE-GAN PCC (case 1)", "KE-GAN TOF (case 2)")}
    pcc_err, noise_pcc_err, tof_rows = [], [], []
    tof_all = tof_condition(DAMAGE_POSITIONS_LEGACY)  # what the published TOF model was trained on
    for d in range(28):
        bases = Hrb[rng.integers(60, size=n_per)]
        cond_pcc = pcc_condition(np.repeat(D[d][None], n_per, 0), H, rng)
        cands = {
            "copy intact measurement": bases,
            "intact + noise at PCC": noise_at_pcc(bases, cond_pcc, rng),
            "physics echo (oracle amplitude)": np.stack([physics_echo(b, D[d], tof_condition(DAMAGE_POSITIONS[d:d + 1])[0], w) for b in bases]),
            "KE-GAN PCC (case 1)": generate(g_pcc, cond_pcc, rng),
            "KE-GAN TOF (case 2)": generate(g_tof, np.repeat(tof_all[d:d + 1], n_per, 0), rng),
        }
        for name, X in cands.items():
            rows[name].append((np.mean([mse(x, D[d]) for x in X]), *signature_scores(X, D[d], intact_mean)))
        pcc_err.append(np.mean((pcc_condition(cands["KE-GAN PCC (case 1)"], H, rng) - cond_pcc) ** 2))
        noise_pcc_err.append(np.mean((pcc_condition(cands["intact + noise at PCC"], H, rng) - cond_pcc) ** 2))
        b20 = H[:n_per]
        t_gen = estimate_tof_legacy(cands["KE-GAN TOF (case 2)"], b20, w)
        t_real = estimate_tof_legacy(np.repeat(D[d][None], n_per, 0), b20, w)
        tof_rows.append((np.abs(t_gen - tof_all[d]).mean(), np.abs(t_gen - t_real).mean(), np.abs(t_real - tof_all[d]).mean()))
    for name, v in rows.items():
        a = np.array(v)
        ev.damaged[name] = {"raw_mse": a[:, 0].mean(), "nmse": a[:, 1].mean(), "corr": a[:, 2].mean(), "energy": float(np.median(a[:, 3]))}
    t = np.array(tof_rows)
    ev.conditions = {"PCC condition error, KE-GAN (MSE of 1 - abs PCC)": float(np.mean(pcc_err)),
                     "PCC condition error, intact + noise (MSE of 1 - abs PCC)": float(np.mean(noise_pcc_err)),
                     "TOF error, generated vs condition (mean abs, samples)": t[:, 0].mean(),
                     "TOF error, generated vs measured (mean abs, samples)": t[:, 1].mean(),
                     "TOF error, measured vs condition (mean abs, samples)": t[:, 2].mean()}

    # ---- conditioning: same noise, different condition
    eff_p, sp_p, sp_t, sp_real = [], [], [], []
    real_E = ((D - intact_mean) ** 2).sum(1)
    z = rng.standard_normal((20, NOISE_DIM)).astype(np.float32)
    with torch.no_grad():
        ref_t = np.mean([g_tof(make_input(z, tof_condition(rng.uniform(50, 450, (20, 2))))).numpy().mean(0) for _ in range(5)], 0)
        ref_p = g_pcc(make_input(z, pcc_condition(H[rng.integers(20, 60, 20)], H, rng))).numpy()
        for d in range(28):
            Xp = g_pcc(make_input(z, pcc_condition(np.repeat(D[d][None], 20, 0), H, rng))).numpy()
            Xt = g_tof(make_input(z, np.repeat(tof_all[d:d + 1], 20, 0))).numpy()
            eff_p.append(((Xp - ref_p) ** 2).sum() / 20 / real_E[d].sum())
            sp_p.append(proximity_spearman(((Xp - ref_p.mean(0)) ** 2).sum(1).mean(0), DAMAGE_POSITIONS[d]))
            sp_t.append(proximity_spearman(((Xt - ref_t) ** 2).sum(1).mean(0), DAMAGE_POSITIONS[d]))
            sp_real.append(proximity_spearman(real_E[d], DAMAGE_POSITIONS[d]))
    ev.conditioning = {"PCC model: output change intact -> damaged condition, relative to real damage energy": float(np.median(eff_p)),
                       "spatial plausibility (Spearman), measured data": float(np.mean(sp_real)),
                       "spatial plausibility (Spearman), KE-GAN PCC": float(np.mean(sp_p)),
                       "spatial plausibility (Spearman), KE-GAN TOF": float(np.mean(sp_t))}
    return ev
