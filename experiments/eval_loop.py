"""Evaluate KE-GAN v2 runs at the 28 measured damage positions, next to the published models and the
references without learning, with the damage-signature metrics of kegan.v2.evaluate.

    python experiments/eval_loop.py runs/loop/loop_s0 runs/loop/loop_s1 ... [--out results/loop]

Runs are grouped by name without the seed suffix (_s<k>). Damaged-state data are used here only.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch

from kegan.data import OGWData, load_ogw40
from kegan.loop.packet import bandpass
from kegan.geometry import DAMAGE_POSITIONS
from kegan.legacy import load_pretrained
from kegan.loop.model import condition_features
from kegan.loop.train import load
from kegan.models import NOISE_DIM, make_input
from kegan.physics import pcc_condition
from kegan.v2.evaluate import N_TRAIN, cluster_bootstrap, generate_published, references, repeatability, score
from kegan.v2.knowledge import calibrate_velocity


@torch.no_grad()
def generate_loop(run_dir, held: np.ndarray, which: str = "best.pt") -> np.ndarray:
    """(28, n_held, T, C) outputs in volts: every held-out intact measurement at every damage position."""
    G, ck = load(run_dir, which)
    s = ck["setup"]
    from kegan.v2.knowledge import VelocityModel
    vm = VelocityModel(t0=s["velocity"]["t0"], coef=np.array(s["velocity"]["coef"]), residual_rms=0.0)
    x = torch.as_tensor(held / s["scale"], dtype=torch.float32)
    out = []
    for d in range(28):
        pos = np.repeat(DAMAGE_POSITIONS[d:d + 1], len(held), 0)
        f = torch.as_tensor(condition_features(pos, vm.tof(pos), np.ones(len(held), bool)))
        out.append(G(x, f).numpy() * s["scale"])
    return np.stack(out), ck["iter"]


@torch.no_grad()
def generate_pcc(g_pcc, data, n: int, seed: int = 0) -> np.ndarray:
    """Published PCC model (case 1), conditioned on the PCC of the measured damaged signal."""
    rng = np.random.default_rng(seed)
    H = data.healthy.astype(float)
    out = []
    for d in range(28):
        cond = pcc_condition(np.repeat(data.damaged[d][None].astype(float), n, 0), H, rng)
        out.append(g_pcc(make_input(rng.standard_normal((n, NOISE_DIM)), cond)).numpy())
    return np.stack(out)


def band_share(x: np.ndarray, base: np.ndarray, lo: float = 20e3, hi: float = 60e3) -> float:
    """Share of the energy of the change x - base (..., T, C) between lo and hi (the excitation band)."""
    from kegan.data import FS
    p = np.abs(np.fft.rfft(x - base, axis=-2)) ** 2
    f = np.fft.rfftfreq(x.shape[-2], 1 / FS)
    return float(p[..., (f > lo) & (f < hi), :].sum() / p.sum())


def table(summary, tests, cols=("env_contrast", "spatial_contrast", "env_corr", "spatial", "nmse", "window_frac")):
    lines = ["| method | runs | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for name, m in summary.items():
        cells = []
        for c in cols:
            if c not in m or not np.isfinite(m[c][0]):
                cells.append("")
                continue
            cells.append(f"{m[c][0]:.2f} [{m[c][1]:.2f}, {m[c][2]:.2f}]")
        lines.append(f"| {name} | {m['n_runs']} | " + " | ".join(cells) + " |")
    lines += ["", "| difference | mean | 95 % interval |", "|---|---|---|"]
    lines += [f"| {k} | {v[0]:.3f} | [{v[1]:.3f}, {v[2]:.3f}] |" for k, v in tests.items()]
    return lines


def evaluate(gens: dict, groups: dict, data, wt, n_boot: int) -> tuple[dict, dict, dict]:
    """Scores of every generated set; runs with the same group name are pooled. Returns (summary, tests, per)."""
    per: dict[str, list] = {}
    for k, x in gens.items():
        per.setdefault(groups.get(k, k), []).append(score(x, data, wt))
    per["repeatability (noise limit)"] = [repeatability(data)]
    summary = {}
    for name, runs in per.items():
        summary[name] = {k: cluster_bootstrap(np.stack([r[k] for r in runs]), n_boot) for k in runs[0]}
        summary[name]["n_runs"] = len(runs)
    r1 = per["R1 physics model"][0]
    tests = {}
    for name in sorted(set(groups.values())):
        for k in ("env_contrast", "spatial_contrast"):
            tests[f"{name} - R1, {k}"] = cluster_bootstrap(np.stack([r[k] - r1[k] for r in per[name]]), n_boot)
    return summary, tests, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--which", default="best.pt")
    ap.add_argument("--out", default="results/loop")
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()

    data = load_ogw40()
    H = data.healthy.astype(float)
    held, train = H[N_TRAIN:], H[:N_TRAIN]
    wt = calibrate_velocity(train).tof(DAMAGE_POSITIONS)
    n = len(held)
    gens, groups, sel = {}, {}, {}
    for r in a.runs:
        x, it = generate_loop(r, held, a.which)
        gens[Path(r).name] = x
        groups[Path(r).name] = re.sub(r"_s\d+$", "", Path(r).name)
        sel[Path(r).name] = it
    g_tof, _ = load_pretrained("tof")
    g_pcc, _ = load_pretrained("pcc")
    g_tof.eval(); g_pcc.eval()
    gens["V0 published TOF"] = generate_published(g_tof, n)
    gens["V0 published PCC (case 1, uses damaged data)"] = generate_pcc(g_pcc, data, n)
    gens.update(references(data, n))
    gens["R1 with 4x echo energy"] = references(data, n, kappa=0.04)["R1 physics model"]

    bp = lambda v: bandpass(v).astype(np.float32)
    data_band = OGWData(bp(data.healthy), bp(data.damaged), bp(data.healthy_rebinned))
    full = evaluate(gens, groups, data, wt, a.n_boot)
    band = evaluate({k: bp(v) for k, v in gens.items()}, groups, data_band, wt, a.n_boot)
    shares = {k: band_share(v, held[None, np.arange(v.shape[1]) % n]) for k, v in gens.items()
              if not k.startswith("V0")}

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"full_band": {"summary": full[0], "tests": full[1]}, "in_band": {"summary": band[0], "tests": band[1]},
           "selected_iter": sel, "band_share_20_60kHz": shares,
           "per_damage": {"full_band": {k: {m: np.stack([r[m] for r in v]).tolist() for m in v[0]} for k, v in full[2].items()},
                          "in_band": {k: {m: np.stack([r[m] for r in v]).tolist() for m in v[0]} for k, v in band[2].items()}}}
    (out / "loop_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(out / "generated.npz", **{k.replace(" ", "_"): v.astype(np.float32) for k, v in gens.items()})
    lines = ["Full band", ""] + table(*full[:2]) + ["", "In band (15-80 kHz)", ""] + table(*band[:2])
    lines += ["", "share of the change energy in 20-60 kHz: " + ", ".join(f"{k} {v:.2f}" for k, v in shares.items())]
    lines += ["", "selected iterations: " + ", ".join(f"{k} {v}" for k, v in sel.items())]
    (out / "loop_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
