"""Figures of KE-GAN v2: training curves, primary metrics and example damage signatures.

    python experiments/make_loop_figures.py --runs runs/loop/loop_s0 ... --results results/loop --out docs/assets/loop
"""
import argparse
import json
from pathlib import Path

import numpy as np

from kegan.viz.style import ACC, GEN, INK, MEAS, MUTED, REF, plt  # noqa: F401  (style applied on import)
from kegan.data import load_ogw40
from kegan.geometry import path_name
from kegan.v2.evaluate import N_TRAIN


def training_curves(runs, out):
    keys = [("val_cond_loss", "condition loss (validation)", True),
            ("val_window_frac", "energy share in the arrival window", False),
            ("val_window_contrast", "window contrast (own minus other position)", False),
            ("val_rt_rms_s1", "round trip error with channel noise (noise units)", False)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    colors = [GEN, "#9c3d22", ACC, MEAS, REF, "#c9a227"]
    for ax, (k, title, logy) in zip(axes.flat, keys):
        for r, color in zip(runs, colors):
            recs = [json.loads(line) for line in open(Path(r) / "log.jsonl")]
            if not recs or k not in recs[0]:
                continue
            name = Path(r).name
            ax.plot([q["iter"] for q in recs], [q[k] for q in recs], color=color, lw=1.6, alpha=0.9,
                    label=name)
            sel = recs[-1].get("selected_iter")
            if sel:
                ax.axvline(sel, color=color, lw=0.8, ls=":")
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("iteration")
        if logy:
            ax.set_yscale("log")
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("KE-GAN v2 training on intact data (dotted: selected checkpoint)", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(out / "training_curves.png", dpi=110)
    plt.close(fig)


def primary_metrics(res, out):
    """Envelope and spatial contrast, full band (top) and in band (bottom)."""
    bands = [("full_band", "full band"), ("in_band", "in band, 15-80 kHz")]
    names = [n for n in res["full_band"]["summary"] if "repeatability" not in n]
    fig, axes = plt.subplots(2, 2, figsize=(12, 0.8 * len(names) + 2.5), constrained_layout=True, sharey=True)
    for row, (key, label) in enumerate(bands):
        summ = res[key]["summary"]
        noise = summ.get("repeatability (noise limit)")
        for ax, k, title in zip(axes[row], ("env_contrast", "spatial_contrast"), ("envelope contrast", "spatial contrast")):
            for i, n in enumerate(names):
                m, lo, hi = summ[n][k]
                c = GEN if n.startswith(("loop", "nod", "p")) else (MEAS if n.startswith("R") else REF)
                ax.plot([lo, hi], [i, i], color=c, lw=2)
                ax.plot(m, i, "o", color=c, ms=7)
            ax.axvline(0, color=MUTED, lw=0.8)
            if noise:
                ax.axvline(noise[k][0], color=ACC, lw=1, ls="--")
                ax.text(noise[k][0], len(names) - 0.4, " noise limit", color=ACC, fontsize=9, va="bottom")
            ax.set_title(f"{title}, {label}", fontsize=12)
        axes[row, 0].set_yticks(range(len(names)), names)
    axes[0, 0].invert_yaxis()
    for ax in axes[1]:
        ax.set_xlabel("mean over the 28 damages, 95 % interval")
    fig.savefig(out / "primary_metrics.png", dpi=110)
    plt.close(fig)


def signatures(gen_file, run, out, damages=(2, 12, 20, 26), extra=None):
    data = load_ogw40()
    g = np.load(gen_file)
    ref_meas = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    ref_gen = data.healthy[N_TRAIN:].astype(float).mean(0)
    t = np.arange(data.healthy.shape[1])
    fig, axes = plt.subplots(len(damages), 1, figsize=(11, 2.3 * len(damages) + 0.8), constrained_layout=True)
    for ax, d in zip(axes, damages):
        s = data.damaged[d].astype(float) - ref_meas
        p = int((s ** 2).sum(0).argmax())
        ax.plot(t, s[:, p], color=MEAS, lw=1.8, label="measured")
        ax.plot(t, (g["R1_physics_model"][d] - ref_gen).mean(0)[:, p], color=REF, lw=1.4, label="R1 physics model")
        ax.plot(t, (g[run][d] - ref_gen).mean(0)[:, p], color=GEN, lw=1.6, label=f"KE-GAN v2 ({run})")
        if extra is not None:
            name, arr = extra
            ax.plot(t, (arr[d] - ref_gen).mean(0)[:, p], color=ACC, lw=1.4, label=name)
        ax.set_title(f"D{d + 1}, path {path_name(p).replace(' → ', '-')}", fontsize=11.5)
        ax.set_ylabel("V")
    axes[-1].set_xlabel("sample (344.8 kHz)")
    axes[0].legend(frameon=False, ncol=4, loc="upper right", fontsize=9.5)
    fig.suptitle("Damage signature (damaged minus mean intact) on the most affected path", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(out / "signatures.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--results", default="results/loop")
    ap.add_argument("--run", default="loop_s0", help="run shown in the signature figure")
    ap.add_argument("--extra", nargs=2, metavar=("LABEL", "NPZ:KEY"), help="one more generated set for the signature figure")
    ap.add_argument("--out", default="docs/assets/loop")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.runs:
        training_curves(a.runs, out)
    res_file = Path(a.results) / "loop_results.json"
    if res_file.exists():
        primary_metrics(json.loads(res_file.read_text()), out)
        extra = None
        if a.extra:
            f, k = a.extra[1].rsplit(":", 1)
            extra = (a.extra[0], np.load(f)[k])
        signatures(Path(a.results) / "generated.npz", a.run, out, extra=extra)
