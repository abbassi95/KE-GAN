"""Waveform plots from the training snapshots of KE-GAN v2 runs, and the reference signals for the snapshot set.

    python experiments/plot_snapshots.py --runs runs/overnight/A0_base_nod_s0 runs/overnight/A1_dir2_nod_s0 \
        --out results/overnight/fig

Writes snapshot_references.npz (measured signature and R1 for the snapshot requests; damaged data are read here only,
for plotting), progression_<run>.png (change y - x over training at one damage) and final_waveforms.png
(selected checkpoints of all runs against the measurement, test-group damages).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from kegan.data import FS, load_ogw40
from kegan.geometry import PATHS
from kegan.loop.packet import bandpass
from kegan.loop.train import SNAP_DAMAGES
from kegan.v2.evaluate import GROUPS, N_TRAIN, references
from kegan.viz.style import GEN, INK, MEAS, MUTED, REF, plt

T_US = np.arange(432) / FS * 1e6
COLORS = ["#e76f51", "#2a9d8f", "#8d6cab", "#e9c46a", "#264653"]


def pname(p):
    a, s = PATHS[p]
    return f"T{a}-T{s}"


def refs(out: Path):
    data = load_ogw40()
    ref = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    meas = data.damaged.astype(float) - ref
    r1 = references(data, 10)["R1 physics model"].astype(float).mean(1) - data.healthy[N_TRAIN:].astype(float).mean(0)
    np.savez_compressed(out / "snapshot_references.npz", damage_index=np.array(SNAP_DAMAGES),
                        measured_signature=meas[list(SNAP_DAMAGES)], r1_signature=r1[list(SNAP_DAMAGES)],
                        intact_heldout=data.healthy[N_TRAIN:].astype(np.float32))
    return meas, r1


def progression(run: Path, meas, r1, out: Path, damage=12, inp=0):
    s = np.load(run / "snapshots" / "inputs.npz")
    files = sorted((run / "snapshots").glob("iter_*.npz"))
    iters = [int(f.stem.split("_")[1]) for f in files]
    k = np.where((s["damage_index"] == damage) & (s["input_index"] == N_TRAIN + [0, 3, 7][inp]))[0][0]
    x = s["x"][k].astype(float)
    sel = [i for i in (0, 250, 1000, 2500, 5000) if i in iters] + [iters[-1]]
    m = bandpass(meas[damage], axis=0)
    paths = list(np.argsort(-(m ** 2).sum(0))[:3])
    fig, axes = plt.subplots(len(paths), 1, figsize=(12, 2.6 * len(paths) + 0.8), sharex=True)
    for ax, p in zip(axes, paths):
        ax.plot(T_US, m[:, p], color=MEAS, lw=1.8, label="measured signature (15-80 kHz)")
        for j, it in enumerate(sel):
            y = np.load(run / "snapshots" / f"iter_{it:05d}.npz")["y"][k].astype(float)
            ax.plot(T_US, bandpass(y - x, axis=0)[:, p], lw=1.2, color=plt.cm.YlOrRd(0.25 + 0.75 * j / max(len(sel) - 1, 1)),
                    label=f"generated, iteration {it}")
        ax.axvline(s["tof"][k][p] / FS * 1e6, color=MUTED, ls=":", lw=1)
        ax.set_title(f"path {pname(p)}", fontsize=12)
        ax.set_yticks([])
    axes[0].legend(frameon=False, ncol=3, fontsize=9.5, loc="upper right")
    axes[-1].set_xlabel("time (us), dotted: time of flight")
    fig.suptitle(f"{run.name}: change y - x during training, damage D{damage + 1}, held-out input {N_TRAIN + [0, 3, 7][inp]}",
                 x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"progression_{run.name}.png", dpi=130)
    plt.close(fig)


def final(gen_path: Path, names: list[str], meas, out: Path, damages=(0, 9, 12, 18, 26)):
    g = np.load(gen_path)
    held = load_ogw40().healthy[N_TRAIN:].astype(float)
    fig, axes = plt.subplots(len(damages), 1, figsize=(12, 2.4 * len(damages) + 0.8), sharex=True)
    for ax, d in zip(axes, damages):
        m = bandpass(meas[d], axis=0)
        p = int(np.argmax((m ** 2).sum(0)))
        ax.plot(T_US, m[:, p], color=MEAS, lw=2.0, label="measured")
        for c, n in zip(COLORS, names):
            sig = (g[n][d].astype(float) - held).mean(0)
            ax.plot(T_US, bandpass(sig, axis=0)[:, p], color=c, lw=1.2, label=n)
        ax.set_title(f"D{d + 1} (test group {GROUPS[d]}), path {pname(p)}", fontsize=12)
        ax.set_yticks([])
    axes[0].legend(frameon=False, ncol=3, fontsize=9.5, loc="upper right")
    axes[-1].set_xlabel("time (us)")
    fig.suptitle("Damage signature on the most changed path, 15-80 kHz, mean over 10 held-out inputs",
                 x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "final_waveforms.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--final", nargs="*", default=[], help="keys of generated.npz for the final comparison")
    ap.add_argument("--gen", default="results/overnight/eval/generated.npz")
    ap.add_argument("--out", default="results/overnight/fig")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meas, r1 = refs(out)
    for r in a.runs:
        progression(Path(r), meas, r1, out)
    if a.final:
        final(Path(a.gen), a.final, meas, out)


if __name__ == "__main__":
    main()
