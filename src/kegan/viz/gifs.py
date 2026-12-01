"""The three README GIFs.

* :func:`phase1_gif` - phase 1, learning the intact state (training history, untrained -> final).
* :func:`tof_training_gif` - case study 2, TOF condition (training history of phase 2).
* :func:`pcc_sweep_gif` - case study 1, PCC condition (final model, all 28 damage positions).

Training histories need the original checkpoint series (``pip install -e ".[legacy]"``); they are
passed in as iterables of ``(save_index, condition_loss, generator)``. The same noise vectors are used
in every frame, so all changes between frames come from training.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from matplotlib.patches import Circle

from ..data import OGWData
from ..geometry import ACTUATORS, DAMAGE_POSITIONS, DAMAGE_POSITIONS_LEGACY, SENSORS, path_endpoints, path_index, path_name
from ..models import NOISE_DIM, Generator, make_input
from ..physics import pcc_condition, tof_condition
from .style import ACC, GEN, INK, MEAS, MUTED, PATHS, REF, header, legend_line, plt, save_gif, to_frame


def _mse(a, b):
    return float(np.mean((a - b) ** 2))


def _sig_legend(ax):
    ax.legend(handles=[plt.Line2D([], [], color=MEAS, lw=2.4, label="measured"),
                       plt.Line2D([], [], color=GEN, lw=2.0, label="KE-GAN generated")],
              loc="upper right", ncol=2, frameon=False, fontsize=10.5)


@torch.no_grad()
def phase1_gif(series, data: OGWData, out: str | Path, seed: int = 0) -> Path:
    """series: iterable of (index, loss, generator) of a phase-1 run (intact state, condition ~ 0)."""
    H, t_us = data.healthy.astype(float), data.time_us
    rng = np.random.default_rng(seed)
    z = make_input(rng.standard_normal((32, NOISE_DIM)), np.zeros((32, 36)))
    torch.manual_seed(seed)
    untrained = Generator().eval()
    gens, hist = [], []
    for g in [untrained] + [g for _, _, g in series]:
        X = g(z).numpy()
        gens.append(X[0])
        hist.append(np.median([np.mean([_mse(H[r], x) for r in range(0, 60, 3)]) for x in X]))
    ref_bb = np.mean([_mse(H[r], H[k]) for r in range(0, 60, 3) for k in range(60) if k != r])
    n = len(gens) - 1
    frames, durs = [], []
    for i in range(n + 1):
        fig = plt.figure(figsize=(12, 6.2))
        gs = fig.add_gridspec(2, 3, left=0.06, right=0.975, top=0.78, bottom=0.1, wspace=0.32, hspace=0.42, width_ratios=[1, 1, 0.95])
        stage = "untrained generator (random weights)" if i == 0 else f"checkpoint {i} of {n}"
        header(fig, "KE-GAN · Phase 1 — learning the healthy (undamaged) state",
               f"Training only on intact-plate measurements  ·  {stage}")
        legend_line(fig)
        for k, (name, p) in enumerate(PATHS.items()):
            ax = fig.add_subplot(gs[k // 2, k % 2])
            ax.plot(t_us, H[0, :, p], color=MEAS, lw=2.0, alpha=0.9)
            ax.plot(t_us, gens[i][:, p], color=GEN, lw=1.4)
            ax.set_ylim(-0.3, 0.3); ax.set_xlim(0, t_us[-1]); ax.set_title(f"Path {name}", fontsize=12)
            if k // 2 == 1:
                ax.set_xlabel("time (µs)")
            if k % 2 == 0:
                ax.set_ylabel("amplitude (V)")
        bx = fig.add_subplot(gs[:, 2])
        xs = np.arange(n + 1)
        bx.semilogy(xs, hist, color=REF, lw=1.2)
        bx.semilogy(xs[:i + 1], hist[:i + 1], color=ACC, lw=2.2)
        bx.plot(i, hist[i], "o", color=GEN, ms=8, zorder=5)
        bx.axhline(ref_bb, color=MEAS, ls="--", lw=1.2)
        bx.text(n, ref_bb * 1.06, "measurement-to-measurement\nvariability", ha="right", va="bottom", fontsize=10, color=MEAS)
        bx.set_xlabel("checkpoint (0 = untrained)"); bx.set_ylabel("MSE (V²)")
        bx.set_title("Error vs. measured intact data", fontsize=12)
        frames.append(to_frame(fig))
        durs.append(1800 if i == 0 else 450 if i <= 5 else 200 if i <= 15 else 90)
    durs[-1] = 2500
    save_gif(frames, durs, out)
    return Path(out)


@torch.no_grad()
def tof_training_gif(series, data: OGWData, out: str | Path, n_frames: int = 90, seed: int = 1) -> Path:
    """series: iterable of (index, condition_loss, generator) of the phase-2 TOF run."""
    D, Hrb, t_us = data.damaged.astype(float), data.healthy_rebinned.astype(float), data.time_us
    dmg, col = 0, path_index(6, 12)                       # damage D1 lies next to path T6 -> T12
    rng = np.random.default_rng(seed)
    tof_in = tof_condition(DAMAGE_POSITIONS_LEGACY)        # conditions the published model was trained with
    z = make_input(rng.standard_normal((28, NOISE_DIM)), tof_in)
    series = list(series)
    closs, hist, gens = [], [], []
    for _, loss, g in series:
        X = g(z).numpy()
        closs.append(loss); hist.append(np.mean([_mse(X[d], D[d]) for d in range(28)])); gens.append(X[dmg])
    copy_ref = np.mean([_mse(Hrb[k], D[d]) for d in range(28) for k in range(0, 60, 3)])
    base = Hrb.mean(0)[:, col]
    tof_us = tof_in[dmg, col] / data.fs * 1e6
    n = len(series)
    frames, durs = [], []
    for i in np.unique(np.linspace(0, n - 1, n_frames).astype(int)):
        fig = plt.figure(figsize=(12, 7.0))
        gs = fig.add_gridspec(2, 2, left=0.07, right=0.975, top=0.75, bottom=0.085, wspace=0.26, hspace=0.5, width_ratios=[2.1, 1])
        header(fig, "KE-GAN · Case study 2 — damaged state from time-of-flight (TOF)",
               f"Damage D1 · actuator T6 → sensor T12 · checkpoint {i + 1} of {n} (continues from the pretrained phase-1 generator)",
               note="TOF condition derived from the damage position with physical assumptions (constant wave speed) "
                    "· no damaged-state data used in training")
        ax = fig.add_subplot(gs[0, 0])
        ax.plot(t_us, D[dmg, :, col], color=MEAS, lw=2.0, alpha=0.9)
        ax.plot(t_us, gens[i][:, col], color=GEN, lw=1.4)
        ax.set_ylim(-0.25, 0.25); ax.set_xlim(0, t_us[-1]); ax.set_ylabel("amplitude (V)")
        ax.set_title("Sensor signal in the damaged state", fontsize=12)
        _sig_legend(ax)
        rx = fig.add_subplot(gs[1, 0])
        rx.axvspan(tof_us - 20, tof_us + 20, color=ACC, alpha=0.12, lw=0)
        rx.axvline(tof_us, color=ACC, lw=1.6, ls="--")
        rx.text(tof_us - 25, 0.052, "expected echo from the damage\n(TOF condition given to KE-GAN)", color=ACC, fontsize=10,
                va="top", ha="right", bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=2))
        rx.plot(t_us, D[dmg, :, col] - base, color=MEAS, lw=2.0, alpha=0.9)
        rx.plot(t_us, gens[i][:, col] - base, color=GEN, lw=1.4)
        rx.set_ylim(-0.06, 0.06); rx.set_xlim(0, t_us[-1]); rx.set_xlabel("time (µs)"); rx.set_ylabel("difference (V)")
        rx.set_title("Damage signature (damaged-state signal − mean intact signal)", fontsize=12)
        xs = np.arange(1, n + 1)
        bx = fig.add_subplot(gs[0, 1])
        bx.plot(xs, closs, color=REF, lw=1.2); bx.plot(xs[:i + 1], closs[:i + 1], color=ACC, lw=2.2)
        bx.plot(i + 1, closs[i], "o", color=GEN, ms=8, zorder=5)
        bx.set_title("Condition loss (TOF error)", fontsize=12); bx.set_ylabel("MSE (samples²)")
        cx = fig.add_subplot(gs[1, 1])
        cx.semilogy(xs, hist, color=REF, lw=1.2); cx.semilogy(xs[:i + 1], hist[:i + 1], color=ACC, lw=2.2)
        cx.plot(i + 1, hist[i], "o", color=GEN, ms=8, zorder=5)
        cx.axhline(copy_ref, color=MEAS, ls="--", lw=1.2)
        cx.text(n, copy_ref * 1.08, "reference: intact-state measurement", ha="right", va="bottom", fontsize=10, color=MEAS)
        cx.set_ylim(copy_ref * 0.8, max(hist) * 1.3)
        cx.set_xlabel("checkpoint"); cx.set_ylabel("MSE (V²)")
        cx.set_title("Match with damaged-state data", fontsize=12, pad=22)
        cx.text(0.0, 1.03, "MSE, mean of 28 damages · lower = better", transform=cx.transAxes, fontsize=9.5, color=MUTED, va="bottom")
        frames.append(to_frame(fig)); durs.append(110)
    durs[0], durs[-1] = 1500, 2500
    save_gif(frames, durs, out)
    return Path(out)


@torch.no_grad()
def pcc_sweep_gif(g_pcc, data: OGWData, out: str | Path, seed: int = 4) -> Path:
    """Final PCC model for all 28 damage positions, with an intact-condition control on the same noise."""
    H, D, Hrb, t_us = data.healthy.astype(float), data.damaged.astype(float), data.healthy_rebinned.astype(float), data.time_us
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((1, NOISE_DIM))
    base = Hrb.mean(0)
    cond_intact = pcc_condition(H[40:41], H, average=True)
    frames, durs = [], []
    for d in range(28):
        target = pcc_condition(D[d:d + 1], H, average=True)
        X = g_pcc(make_input(z, target)).numpy()[0]
        Xh = g_pcc(make_input(z, cond_intact)).numpy()[0]
        achieved = pcc_condition(X[None], H, average=True)[0]
        target = target[0]
        col = int(np.argmax(target))
        fig = plt.figure(figsize=(12.5, 7.0))
        gs = fig.add_gridspec(2, 3, left=0.04, right=0.98, top=0.75, bottom=0.085, wspace=0.3, hspace=0.5, width_ratios=[0.95, 2.0, 1.15])
        header(fig, "KE-GAN · Case study 1 — damaged state from Pearson correlation (PCC)",
               f"Damage D{d + 1} of 28 · shown: path {path_name(col)} (largest PCC change in the measurement) · final PCC model",
               note="PCC condition computed from real measurements of the damaged state (known condition, feasibility study)")
        px = fig.add_subplot(gs[:, 0]); px.set_aspect("equal"); px.grid(False)
        for s in ACTUATORS:
            for c in SENSORS:
                px.plot([s[0], c[0]], [s[1], c[1]], color="#d5dbe1", lw=0.7, zorder=1)
        a_, s_ = path_endpoints(col)
        px.plot([a_[0], s_[0]], [a_[1], s_[1]], color=ACC, lw=2.6, zorder=2)
        tr = np.vstack([ACTUATORS, SENSORS])
        px.scatter(*tr.T, s=46, color=MEAS, zorder=3)
        for k, (x_, y_) in enumerate(tr):
            px.text(x_, y_ + (28 if k < 6 else -30), f"T{k + 1}", ha="center", va="center", fontsize=8.5, color=MUTED)
        for k, (x_, y_) in enumerate(DAMAGE_POSITIONS):
            cur = k == d
            px.add_patch(Circle((x_, y_), 7 if cur else 5, facecolor=GEN if cur else "none", edgecolor=GEN if cur else "#c96a5a",
                                lw=1.4 if cur else 1.0, zorder=4 if cur else 3))
        gx, gy = DAMAGE_POSITIONS[(d // 4) * 4:(d // 4) * 4 + 4].mean(0)
        px.text(gx + (-20 if gx > 400 else 20), gy, f"D{d + 1}", ha="right" if gx > 400 else "left", va="center",
                fontsize=10, fontweight="bold", color=GEN, zorder=5)
        px.set_xlim(0, 500); px.set_ylim(-20, 520); px.set_xticks([]); px.set_yticks([])
        for sp in px.spines.values():
            sp.set_visible(True); sp.set_color(MUTED)
        px.set_title("Plate, 500 × 500 mm", fontsize=12)
        px.text(250, -55, "○ damage (10 mm disk)   ━ path", ha="center", fontsize=9.5, color=MUTED)
        ax = fig.add_subplot(gs[0, 1])
        ax.plot(t_us, D[d, :, col], color=MEAS, lw=2.0, alpha=0.9)
        ax.plot(t_us, X[:, col], color=GEN, lw=1.4)
        ax.set_ylim(-0.3, 0.3); ax.set_xlim(0, t_us[-1]); ax.set_ylabel("amplitude (V)")
        ax.set_title("Sensor signal in the damaged state", fontsize=12)
        _sig_legend(ax)
        rx = fig.add_subplot(gs[1, 1])
        rx.plot(t_us, D[d, :, col] - base[:, col], color=MEAS, lw=2.0, alpha=0.9)
        rx.plot(t_us, X[:, col] - base[:, col], color=GEN, lw=2.0)
        rx.plot(t_us, Xh[:, col] - base[:, col], color=INK, lw=1.0, ls=(0, (3, 2)))
        rx.set_ylim(-0.05, 0.05); rx.set_xlim(0, t_us[-1]); rx.set_xlabel("time (µs)"); rx.set_ylabel("difference (V)")
        rx.set_title("Damage signature (damaged − mean intact)", fontsize=12)
        rx.legend(handles=[plt.Line2D([], [], color=INK, lw=1.2, ls=(0, (3, 2)), label="KE-GAN, same noise, intact-state condition")],
                  loc="lower right", frameon=False, fontsize=9.5)
        cx = fig.add_subplot(gs[:, 2])
        yy = np.arange(36)
        cx.barh(yy, target, color=MEAS, alpha=0.35, height=0.8, label="target (from measurement)")
        cx.scatter(achieved, yy, color=GEN, s=16, zorder=3, label="generated")
        cx.barh(col, target[col], color=ACC, alpha=0.6, height=0.8)
        cx.set_yticks(yy[::5]); cx.set_yticklabels([path_name(i) for i in yy[::5]], fontsize=9)
        cx.invert_yaxis(); cx.set_xlim(0, max(0.03, target.max() * 1.15))
        cx.set_xlabel("1 − |PCC|  (0 = identical to intact)")
        cx.set_title("Condition per path", fontsize=12, pad=44)
        cx.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9.5, borderaxespad=0.2, handletextpad=0.4)
        frames.append(to_frame(fig)); durs.append(1100)
    durs[-1] = 2500
    save_gif(frames, durs, out)
    return Path(out)
