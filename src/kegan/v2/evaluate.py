"""Evaluation of the experiment of docs/experiment_plan.md (section 8): metrics, references and bootstrap."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import hilbert
from scipy.stats import spearmanr

from ..data import OGWData
from ..geometry import DAMAGE_POSITIONS, DAMAGE_POSITIONS_LEGACY
from ..models import NOISE_DIM, make_input
from ..physics import tof_condition
from .ops import WAVELET, window_energy
from .train import N_SAMPLES, Knowledge, load_generator

N_TRAIN = 50
GROUPS = np.repeat(np.arange(7), 4)


# ---------------------------------------------------------------------------- metrics
def _env(x):
    return np.abs(hilbert(x, axis=-2))


def _wcorr(a, b, w):
    """Correlation over time per path, weighted over paths by w. a, b: (T, C)."""
    ac, bc = a - a.mean(0), b - b.mean(0)
    r = (ac * bc).sum(0) / np.sqrt((ac ** 2).sum(0) * (bc ** 2).sum(0) + 1e-30)
    return float((w * r).sum() / w.sum())


def sample_metrics(g: np.ndarray, s: np.ndarray) -> dict:
    """Metrics of one generated signature g (T, C) against the measured signature s (T, C)."""
    es, eg = (s ** 2).sum(0), (g ** 2).sum(0)
    return {"env_corr": _wcorr(_env(g), _env(s), es),
            "signed_corr": _wcorr(g, s, es),
            "spatial": float(spearmanr(eg, es)[0]),
            "nmse": float(((g - s) ** 2).sum() / (s ** 2).sum())}


# ---------------------------------------------------------------------------- generation
def echo(tof: np.ndarray, energy: np.ndarray, t: int = N_SAMPLES, half_width: float = 20.0) -> np.ndarray:
    """Excitation wavelet centred at tof (36,) per path, scaled to the given matched-filter window energy."""
    k, half = len(WAVELET), len(WAVELET) // 2
    out = np.zeros((t, len(tof)))
    for p, c in enumerate(np.round(tof).astype(int)):
        lo, hi = max(c - half, 0), min(c - half + k, t)
        if hi > lo:
            out[lo:hi, p] = WAVELET[lo - (c - half):hi - (c - half)]
    e1, _, _ = window_energy(torch.as_tensor(out[None]), torch.as_tensor(tof[None]), half_width)
    return out * np.sqrt(energy / np.maximum(e1.numpy()[0], 1e-30))


@torch.no_grad()
def generate_run(run_dir, n_samples: int, held: np.ndarray, intact_train: np.ndarray, seed: int = 0):
    """(28, n_samples, T, C) generated signals of a trained run at the 28 measured positions."""
    g, cfg, _ = load_generator(run_dir)
    know = Knowledge(cfg, intact_train)
    out = []
    for d in range(28):
        rng = np.random.default_rng(seed * 1000 + d)
        z = torch.as_tensor(rng.standard_normal((n_samples, NOISE_DIM)), dtype=torch.float32)
        tof = np.repeat(know.tof(DAMAGE_POSITIONS[d:d + 1]), n_samples, 0)
        b = torch.as_tensor(held[np.arange(n_samples) % len(held)], dtype=torch.float32)
        out.append(g(z, torch.as_tensor(tof / N_SAMPLES, dtype=torch.float32), b).numpy())
    return np.stack(out)


@torch.no_grad()
def generate_published(g_tof, n_samples: int, seed: int = 0) -> np.ndarray:
    """V0: published TOF model, conditioned with the coordinates and velocity it was trained with."""
    out = []
    for d in range(28):
        rng = np.random.default_rng(seed * 1000 + d)
        cond = np.repeat(tof_condition(DAMAGE_POSITIONS_LEGACY[d:d + 1]), n_samples, 0)
        out.append(g_tof(make_input(rng.standard_normal((n_samples, NOISE_DIM)), cond)).numpy())
    return np.stack(out)


def references(data: OGWData, n_samples: int, kappa: float = 0.01, half_width: float = 20.0) -> dict[str, np.ndarray]:
    """R0 (no change), R1 (physics model) and R2 (oracle amplitudes), (28, n, T, C) each."""
    from .train import Config
    H = data.healthy.astype(float)
    held, intact_train = H[N_TRAIN:], H[:N_TRAIN]
    know = Knowledge(Config(name="ref", kappa=kappa, half_width=half_width), intact_train)
    ref_meas = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    b = held[np.arange(n_samples) % len(held)]
    r0, r1, r2 = [], [], []
    for d in range(28):
        tof = know.tof(DAMAGE_POSITIONS[d:d + 1])[0]
        e1 = echo(tof, know.target_energy(DAMAGE_POSITIONS[d:d + 1])[0], half_width=half_width)
        unit = echo(tof, np.ones(36), half_width=half_width)
        s = data.damaged[d].astype(float) - ref_meas
        amp = (unit * s).sum(0) / np.maximum((unit ** 2).sum(0), 1e-30)
        r0.append(b); r1.append(b + e1[None]); r2.append(b + (unit * amp)[None])
    return {"R0 no change": np.stack(r0), "R1 physics model": np.stack(r1), "R2 oracle amplitude": np.stack(r2)}


# ---------------------------------------------------------------------------- evaluation
def _others(d: int) -> list[int]:
    """Damage positions from other groups used as controls (every third one, to limit cost)."""
    return [j for j in range(28) if GROUPS[j] != GROUPS[d]][::3]


def score(x: np.ndarray, data: OGWData, window_tof: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Per-damage metrics (28,) for generated signals x (28, n, T, C).

    env_contrast and spatial_contrast are the primary metrics: the metric against the own damage minus its
    mean against damages of other groups, so that a model that ignores the position scores about 0.
    window_frac: share of the matched-filter energy of the generated signature within +-20 samples of
    window_tof (28, 36), i.e. how well the generated change sits at the expected arrival time.
    """
    H = data.healthy.astype(float)
    ref_gen = H[N_TRAIN:].mean(0)
    ref_meas = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    S = data.damaged.astype(float) - ref_meas
    keys = ("env_corr", "env_contrast", "spatial", "spatial_contrast", "signed_corr", "nmse", "raw_mse", "window_frac")
    out = {k: np.zeros(28) for k in keys}
    gs, ss = [], []
    for d in range(28):
        ms = []
        for xi in x[d].astype(float):
            g = xi - ref_gen
            m = sample_metrics(g, S[d])
            mo = [sample_metrics(g, S[j]) for j in _others(d)]
            m["env_contrast"] = m["env_corr"] - np.mean([q["env_corr"] for q in mo])
            m["spatial_contrast"] = m["spatial"] - np.mean([q["spatial"] for q in mo])
            m["raw_mse"] = float(np.mean((xi - data.damaged[d]) ** 2))
            if window_tof is not None:
                ew, _, et = window_energy(torch.as_tensor(g[None]), torch.as_tensor(window_tof[d][None]), 20.0)
                m["window_frac"] = float((ew / et).mean())
            else:
                m["window_frac"] = np.nan
            ms.append(m)
            gs.append(g); ss.append(S[d])
        for k in out:
            out[k][d] = np.mean([m[k] for m in ms])
    g, s = np.stack(gs), np.stack(ss)
    a = (g * s).sum() / max((g * g).sum(), 1e-30)
    nm = ((a * g - s) ** 2).sum((1, 2)) / (s ** 2).sum((1, 2))
    out["nmse_scaled"] = nm.reshape(28, -1).mean(1)
    return out


def repeatability(data: OGWData, n_pairs: int = 20, seed: int = 0) -> dict[str, np.ndarray]:
    """Metrics between two pseudo-measurements s + n_a and s + n_b (n from held-out intact data): a lower
    bound for what a perfect model could reach given the measurement noise."""
    rng = np.random.default_rng(seed)
    hrb = data.healthy_rebinned[N_TRAIN:].astype(float)
    ref = hrb.mean(0)
    S = data.damaged.astype(float) - ref
    keys = ("env_corr", "env_contrast", "spatial", "spatial_contrast", "signed_corr", "nmse")
    out = {k: np.zeros(28) for k in keys}
    for d in range(28):
        ms = []
        for _ in range(n_pairs):
            i, j = rng.choice(len(hrb), 2, replace=False)
            g = S[d] + (hrb[i] - ref)
            m = sample_metrics(g, S[d] + (hrb[j] - ref))
            mo = [sample_metrics(g, S[k] + (hrb[j] - ref)) for k in _others(d)]
            m["env_contrast"] = m["env_corr"] - np.mean([q["env_corr"] for q in mo])
            m["spatial_contrast"] = m["spatial"] - np.mean([q["spatial"] for q in mo])
            ms.append(m)
        for k in out:
            out[k][d] = np.mean([m[k] for m in ms])
    return out


def cluster_bootstrap(values: np.ndarray, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95 % interval of values (runs, 28) resampling damage groups and runs."""
    v = np.atleast_2d(values)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for i in range(n_boot):
        gsel = rng.integers(7, size=7)
        cols = np.concatenate([np.where(GROUPS == g)[0] for g in gsel])
        rows = rng.integers(len(v), size=len(v))
        means[i] = v[np.ix_(rows, cols)].mean()
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_all(runs_root, data: OGWData, g_published=None, n_samples: int = 20, n_boot: int = 10_000) -> dict:
    """Score every run under runs_root/<variant>/seed<k>, the published model and the references."""
    from .knowledge import calibrate_velocity
    H = data.healthy.astype(float)
    held, train = H[N_TRAIN:], H[:N_TRAIN]
    wt = calibrate_velocity(train).tof(DAMAGE_POSITIONS)
    per_method: dict[str, list[dict]] = {}
    for run in sorted(Path(runs_root).glob("*/seed*")):
        if (run / "G_selected.pt").exists():
            per_method.setdefault(run.parent.name, []).append(score(generate_run(run, n_samples, held, train), data, wt))
    if g_published is not None:
        per_method["V0 published"] = [score(generate_published(g_published, n_samples), data, wt)]
    for name, x in references(data, n_samples).items():
        per_method[name] = [score(x, data, wt)]
    per_method["repeatability (noise limit)"] = [repeatability(data)]

    summary = {}
    for name, runs in per_method.items():
        summary[name] = {k: cluster_bootstrap(np.stack([r[k] for r in runs]), n_boot) for k in runs[0]}
        summary[name]["n_runs"] = len(runs)
    tests = {}
    if "v5_full" in per_method:
        v5 = per_method["v5_full"]
        r1 = per_method["R1 physics model"][0]
        tests["H1 env_contrast of v5_full"] = summary["v5_full"]["env_contrast"]
        tests["H2 env_contrast v5_full - R1"] = cluster_bootstrap(
            np.stack([r["env_contrast"] - r1["env_contrast"] for r in v5]), n_boot)
        tests["H3 spatial_contrast of v5_full"] = summary["v5_full"]["spatial_contrast"]
    return {"summary": summary, "tests": tests,
            "per_damage": {k: {m: np.stack([r[m] for r in v]).tolist() for m in v[0]} for k, v in per_method.items()}}


def to_markdown(res: dict) -> str:
    cols = ["env_contrast", "spatial_contrast", "env_corr", "spatial", "signed_corr", "nmse_scaled", "nmse", "raw_mse", "window_frac"]
    lines = ["| method | runs | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name, m in res["summary"].items():
        cells = []
        for c in cols:
            if c in m:
                mean, lo, hi = m[c]
                fmt = "{:.2e}" if c == "raw_mse" else "{:.2f}"
                cells.append(f"{fmt.format(mean)} [{fmt.format(lo)}, {fmt.format(hi)}]")
            else:
                cells.append("")
        lines.append(f"| {name} | {m['n_runs']} | " + " | ".join(cells) + " |")
    lines += ["", "| test | mean | 95 % interval |", "|---|---|---|"]
    lines += [f"| {k} | {v[0]:.3f} | [{v[1]:.3f}, {v[2]:.3f}] |" for k, v in res["tests"].items()]
    return "\n".join(lines)


def save(res: dict, out_dir) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "v2_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (out / "v2_results.md").write_text(to_markdown(res) + "\n", encoding="utf-8")
