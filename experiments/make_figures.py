"""Figures of the physics-anchored experiment (docs/results_v2.md).

Usage: python experiments/make_figures.py   (after `kegan evaluate-v2`; needs the OGW data and runs/)
"""
import glob
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kegan.data import load_ogw40  # noqa: E402
from kegan.geometry import DAMAGE_POSITIONS, distance_to_paths  # noqa: E402
from kegan.legacy import load_pretrained  # noqa: E402
from kegan.v2.evaluate import N_TRAIN, generate_published, generate_run, references  # noqa: E402

OUT = Path("docs/assets/v2")
GAN, REF, NOISE, INK, MUTED = "#e76f51", "#2a9d8f", "#9aa5b1", "#1b1f24", "#5c6670"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.grid": True, "grid.color": "#e9ecef", "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})
ORDER = [("V0 published", "V0 published model"), ("v1_paper_fixed", "V1 paper method, fixed"),
         ("v2_residual", "V2 + residual generator"), ("v3_matched", "V3 + matched-filter loss"),
         ("v4_amplitude", "V4 + amplitude prior"), ("v5_full", "V5 + calibrated velocity (full)"),
         ("v5_nores", "V5 without residual"), ("R0 no change", "R0 intact measurement"),
         ("R1 physics model", "R1 physics model"), ("R2 oracle amplitude", "R2 oracle amplitude")]


def metric_figure(res):
    s = res["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, key, title in [(axes[0], "env_contrast", "Envelope contrast"), (axes[1], "spatial_contrast", "Spatial contrast")]:
        for yi, (k, _) in zip(y, ORDER, strict=True):
            mean, lo, hi = s[k][key]
            is_ref = k.startswith("R")
            ax.plot([lo, hi], [yi, yi], color=REF if is_ref else GAN, lw=2, solid_capstyle="round")
            ax.plot(mean, yi, "s" if is_ref else "o", color=REF if is_ref else GAN, ms=8, mec="white", mew=1.5, zorder=3)
        lim = s["repeatability (noise limit)"][key][0]
        ax.axvline(lim, color=NOISE, ls="--", lw=1.5)
        ax.text(lim, y[0] + 0.6, "noise limit", ha="center", va="bottom", fontsize=9, color=MUTED)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("own damage minus other damages (95 % interval)")
        ax.set_ylim(-0.7, len(ORDER) - 0.1)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in ORDER])
    fig.legend(handles=[plt.Line2D([], [], marker="o", color=GAN, lw=2, ms=7, label="generator (GAN)"),
                        plt.Line2D([], [], marker="s", color=REF, lw=2, ms=7, label="reference without learning")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.6, -0.01))
    fig.suptitle("Is the generated damage signature specific to the damage position?", x=0.02, ha="left",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(OUT / "primary_metrics.png", dpi=150)
    plt.close(fig)


def pick_positions():
    """Two damages close to a path, two far from all paths, two close to the plate edge."""
    dmin = np.array([distance_to_paths(p).min() for p in DAMAGE_POSITIONS])
    edge = np.minimum.reduce([DAMAGE_POSITIONS[:, 0], 500 - DAMAGE_POSITIONS[:, 0], DAMAGE_POSITIONS[:, 1] - 30, 470 - DAMAGE_POSITIONS[:, 1]])
    chosen = []
    for order in (np.argsort(dmin), np.argsort(-dmin), np.argsort(edge)):
        picked = [int(i) for i in order if i not in chosen and all(i // 4 != c // 4 for c in chosen)][:2]
        chosen += picked
    return chosen


def energy_maps(data, sigs, positions):
    names = list(sigs)
    fig, axes = plt.subplots(len(names), len(positions), figsize=(1.9 * len(positions) + 1.4, 1.9 * len(names) + 0.8))
    for c, d in enumerate(positions):
        for r, name in enumerate(names):
            e = (sigs[name][d] ** 2).sum(0).reshape(6, 6)
            ax = axes[r, c]
            ax.imshow(e / e.max(), cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if r == 0:
                ax.set_title(f"D{d + 1}", fontsize=11)
            if c == 0:
                ax.set_ylabel(name, fontsize=10, rotation=0, ha="right", va="center")
    fig.suptitle("Energy of the damage signature per path, each panel scaled to its maximum (rows: actuator T1-T6, columns: sensor T7-T12)",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "energy_maps.png", dpi=150)
    plt.close(fig)


def training_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for v, label, color in [("v1_paper_fixed", "V1 paper method, fixed", MUTED), ("v5_full", "V5 full model", GAN)]:
        runs = [json.load(open(p)) for p in sorted(glob.glob(f"runs/{v}/seed*/run.json"))]
        ev = [[e for e in r["evals"] if e["phase"] == 2] for r in runs]
        ep = np.array([e["epoch"] for e in ev[0]]) - runs[0]["config"]["phase1_epochs"]
        for ax, key in [(axes[0], "val_condition"), (axes[1], "realism")]:
            vals = np.array([[e[key] for e in run] for run in ev])
            if key == "val_condition":
                vals = vals / vals[:, :1]
            ax.plot(ep, np.median(vals, 0), color=color, lw=2, label=label)
            ax.fill_between(ep, vals.min(0), vals.max(0), color=color, alpha=0.15, lw=0)
    axes[0].set_title("Condition loss on validation positions", fontsize=12)
    axes[0].set_ylabel("relative to start of phase 2")
    axes[1].set_title("Realism of the intact part", fontsize=12)
    axes[1].set_ylabel("MSE to intact data / measurement noise")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_xlabel("epoch of phase 2")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.load(open("results/v2_results.json"))
    metric_figure(res)
    training_curves()
    data = load_ogw40()
    H = data.healthy.astype(float)
    ref_g = H[N_TRAIN:].mean(0)
    ref_m = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    refs = references(data, 20)
    sigs = {"measured": data.damaged.astype(float) - ref_m,
            "R1 physics": refs["R1 physics model"].mean(1) - ref_g,
            "V5 full": generate_run("runs/v5_full/seed0", 20, H[N_TRAIN:], H[:N_TRAIN]).mean(1) - ref_g,
            "V0 published": generate_published(load_pretrained("tof")[0], 20).mean(1) - ref_g}
    energy_maps(data, sigs, pick_positions())
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
