"""GIFs of the training progression from the snapshots saved by train_loop.py (snap_every > 0).

    python experiments/make_progression_gifs.py --a runs/overnight/A0_base_loop_s0 --b runs/overnight/A1_dir2_loop_s0 \
        --out results/overnight/fig

Both runs must share the snapshot set (same inputs and damages). Measured signatures are read for display only.
Writes progression_maps.gif (per-path energy on the plate) and progression_waveform.gif (one damage and path).
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from kegan.data import FS, load_ogw40
from kegan.geometry import DAMAGE_POSITIONS, PATHS, path_endpoints
from kegan.loop.packet import bandpass
from kegan.v2.evaluate import GROUPS, N_TRAIN
from kegan.viz.style import INK, MEAS, MUTED, plt, save_gif, to_frame

from make_loop_explainer import path_lines, plate

T_US = np.arange(432) / FS * 1e6
COL_A, COL_B = "#e76f51", "#2a9d8f"


def pname(p):
    a, s = PATHS[p]
    return f"T{a}-T{s}"


def load_run(run: Path):
    s = np.load(run / "snapshots" / "inputs.npz")
    files = sorted((run / "snapshots").glob("iter_*.npz"))
    iters = [int(f.stem.split("_")[1]) for f in files]
    x = s["x"].astype(float)
    dmg = s["damage_index"]
    keep = dmg >= 0
    damages = sorted(set(dmg[keep].tolist()))
    sig = []                                                       # (n_iter, n_damage, T, 36), mean over inputs
    for f in files:
        y = np.load(f)["y"].astype(float)
        c = bandpass(y - x, axis=1)
        sig.append(np.stack([c[dmg == d].mean(0) for d in damages]))
    return iters, damages, np.stack(sig), s["tof"][[np.where(dmg == d)[0][0] for d in damages]]


def rank_corr(sig, meas_e):
    e = (sig ** 2).sum(-2)                                         # (n_iter, n_damage, 36)
    return np.array([[spearmanr(e[i, k], meas_e[k])[0] for k in range(e.shape[1])] for i in range(e.shape[0])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline run")
    ap.add_argument("--b", required=True, help="run with the new condition")
    ap.add_argument("--label-a", default="baseline (packet condition)")
    ap.add_argument("--label-b", default="with directivity")
    ap.add_argument("--out", default="results/overnight/fig")
    ap.add_argument("--show", type=int, default=12, help="damage index for the waveform GIF")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    it_a, dm_a, sa, tof = load_run(Path(a.a))
    it_b, dm_b, sb, _ = load_run(Path(a.b))
    assert dm_a == dm_b
    iters = sorted(set(it_a) & set(it_b))
    sa = sa[[it_a.index(i) for i in iters]]
    sb = sb[[it_b.index(i) for i in iters]]
    data = load_ogw40()
    ref = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    meas = bandpass(data.damaged[dm_a].astype(float) - ref, axis=1)     # (n_damage, T, 36)
    me = (meas ** 2).sum(1)
    ra, rb = rank_corr(sa, me), rank_corr(sb, me)
    split = ["dev" if GROUPS[d] in (1, 5) else "test" for d in dm_a]

    # ---- GIF 1: plate maps, rows measured / a / b, columns damages
    cols = [k for k, d in enumerate(dm_a) if split[k] == "test"][:4]
    ea, eb = (sa ** 2).sum(2), (sb ** 2).sum(2)
    frames, durs = [], []
    sel = [i for i, it in enumerate(iters) if it <= 1000 or it % 1000 == 0 or i == len(iters) - 1]
    for i in sel:
        it = iters[i]
        fig, axes = plt.subplots(3, len(cols), figsize=(3.0 * len(cols) + 1.8, 10.2))
        for c, k in enumerate(cols):
            d = dm_a[k]
            for r, (name, e) in enumerate((("measured", me[k]), (a.label_a, ea[i, k]), (a.label_b, eb[i, k]))):
                ax = axes[r, c]
                plate(ax, DAMAGE_POSITIONS[d], label_transducers=False)
                path_lines(ax, e, max(e.max(), 1e-12))
                if r == 0:
                    ax.set_title(f"D{d + 1}", fontsize=13)
                else:
                    rr = ra[i, k] if r == 1 else rb[i, k]
                    ax.text(250, -30, f"rank corr. {rr:+.2f}", ha="center", va="top", fontsize=10.5, color=MUTED)
                if c == 0:
                    ax.text(-40, 250, name, rotation=90, ha="right", va="center", fontsize=12, fontweight="bold",
                            color=[INK, COL_A, COL_B][r])
        fig.suptitle(f"Which paths does the generator change? Training iteration {it}", x=0.02, ha="left",
                     fontsize=15, fontweight="bold")
        fig.text(0.02, 0.94, "In-band energy of the change per path, mean over 3 held-out intact inputs, each map scaled to its maximum.\n"
                 "Test-group damages, one seed per model. Rank corr.: with the measured map.", va="top",
                 fontsize=11, color=MUTED)
        fig.subplots_adjust(left=0.08, right=0.99, top=0.87, bottom=0.03, wspace=0.04, hspace=0.12)
        frames.append(to_frame(fig)); durs.append(450)
        plt.close(fig)
    durs[0] = 1200; durs[-1] = 3000
    save_gif(frames, durs, out / "progression_maps.gif")

    # ---- GIF 2: one damage, waveform on its most changed path, and the rank correlation curve
    k = dm_a.index(a.show)
    p = int(np.argmax(me[k]))
    lim = 1.15 * max(np.abs(meas[k, :, p]).max(), np.abs(sa[:, k, :, p]).max(), np.abs(sb[:, k, :, p]).max())
    test = [j for j in range(len(dm_a)) if split[j] == "test"]
    frames, durs = [], []
    for i, it in enumerate(iters):
        fig = plt.figure(figsize=(13, 6.2))
        fig.text(0.03, 0.96, f"Training progression, damage D{a.show + 1}, path {pname(p)}", fontsize=16,
                 fontweight="bold", va="top")
        fig.text(0.03, 0.915, f"iteration {it}. Change y - x, 15-80 kHz, mean over 3 held-out intact inputs, one seed per model. "
                 "Dotted: time of flight via the damage.", fontsize=11.5, color=MUTED, va="top")
        for r, (name, s, c) in enumerate(((a.label_a, sa, COL_A), (a.label_b, sb, COL_B))):
            ax = fig.add_axes([0.04, 0.5 - r * 0.38, 0.6, 0.32])
            ax.plot(T_US, meas[k, :, p], color=MEAS, lw=1.8, label="measured signature")
            ax.plot(T_US, s[i, k, :, p], color=c, lw=1.4, label=name)
            ax.axvline(tof[k, p] / FS * 1e6, color=MUTED, ls=":", lw=1)
            ax.set_ylim(-lim, lim); ax.set_xlim(0, T_US[-1]); ax.set_yticks([])
            ax.legend(frameon=False, loc="upper right", fontsize=10.5, ncol=2)
            if r == 1:
                ax.set_xlabel("time (µs)")
            else:
                ax.set_xticklabels([])
        ax = fig.add_axes([0.72, 0.12, 0.26, 0.62])
        ax.plot(iters, ra[:, test].mean(1), color=COL_A, lw=1.6, label=a.label_a)
        ax.plot(iters, rb[:, test].mean(1), color=COL_B, lw=1.6, label=a.label_b)
        ax.plot(it, ra[i, test].mean(), "o", color=COL_A)
        ax.plot(it, rb[i, test].mean(), "o", color=COL_B)
        ax.set_ylim(-0.2, 1.0)
        ax.set_xlabel("iteration")
        ax.set_title(f"per-path energy vs measurement,\nrank corr., mean of {len(test)} test damages", fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=10, loc="lower right")
        frames.append(to_frame(fig)); durs.append(220)
        plt.close(fig)
    durs[0] = 1200; durs[-1] = 3000
    save_gif(frames, durs, out / "progression_waveform.gif")
    print("final rank corr (test damages):", a.label_a, ra[-1, test].mean().round(3), a.label_b, rb[-1, test].mean().round(3))


if __name__ == "__main__":
    main()
