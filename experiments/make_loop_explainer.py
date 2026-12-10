"""Figures and GIFs that explain KE-GAN v2 (loop method, packet condition) and its results.

    python experiments/make_loop_explainer.py --results results/packet --run runs/loop/ploop_s1 \
        --spike-run runs/loop/loop_s0 --out results/packet/explain

Needs the generated.npz written by eval_loop.py. Damaged-state data are used only for the result panels.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

from kegan.data import FS, load_ogw40
from kegan.geometry import ACTUATORS, DAMAGE_POSITIONS, SENSORS, PATHS, path_endpoints, path_index
from kegan.loop.model import condition_features
from kegan.loop.packet import BAND, bandpass, make_templates
from kegan.loop.train import load
from kegan.v2.evaluate import N_TRAIN, references
from kegan.v2.knowledge import VelocityModel, calibrate_velocity, direct_wave_times
from kegan.viz.style import ACC, GEN, INK, MEAS, MUTED, REF, plt, save_gif, to_frame

SPIKE = "#8d6cab"
CMAP = plt.get_cmap("YlOrRd")
T_US = np.arange(432) / FS * 1e6


def pname(p):
    a, s = PATHS[p]
    return f"T{a}-T{s}"


# ---------------------------------------------------------------- helpers

def plate(ax, damage=None, ticks=False, label_transducers=True, fs=9):
    """Draw the 500 x 500 mm plate with transducers; damage is a point (mm) or None."""
    ax.add_patch(Rectangle((0, 0), 500, 500, fc="#f7f8fa", ec=MUTED, lw=1.0, zorder=0))
    for k, (x, y) in enumerate(ACTUATORS):
        ax.plot(x, y, "v", color=MEAS, ms=7, zorder=5)
        if label_transducers:
            ax.text(x, y + 14, f"T{k + 1}", ha="center", va="bottom", fontsize=fs, color=MUTED)
    for k, (x, y) in enumerate(SENSORS):
        ax.plot(x, y, "^", color=MEAS, ms=7, zorder=5)
        if label_transducers:
            ax.text(x, y - 14, f"T{k + 7}", ha="center", va="top", fontsize=fs, color=MUTED)
    if damage is not None:
        ax.add_patch(Circle(damage, 13, fc="#1f78b4", ec="white", lw=1.5, zorder=7))
    ax.set_xlim(-15, 515); ax.set_ylim(-35, 535); ax.set_aspect("equal")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if not ticks:
        ax.set_xticks([]); ax.set_yticks([])


def path_lines(ax, energy, vmax, lw_max=5.0):
    """Colour and width of each of the 36 straight paths by its energy."""
    segs = [np.stack(path_endpoints(p)) for p in range(36)]
    e = np.clip(energy / vmax, 0, 1) ** 2
    order = np.argsort(e)
    cols = CMAP(0.15 + 0.85 * e[order])
    cols[:, 3] = 0.25 + 0.75 * np.sqrt(e[order])
    lc = LineCollection([segs[i] for i in order], colors=cols,
                        linewidths=0.4 + lw_max * e[order], zorder=2, capstyle="round")
    ax.add_collection(lc)


def path_energy(sig):
    """In-band energy per path of a signature (T, 36)."""
    return (bandpass(sig, axis=0) ** 2).sum(0)


def projection(d, tmpl, offset, tof):
    """Least-squares fit of d (T,) by the template and its Hilbert pair placed at tof. Returns fit, share."""
    t = np.arange(len(d))
    j = t - tof - offset
    k = len(tmpl)
    col = np.interp(j, np.arange(k), tmpl, left=0, right=0)
    from scipy.signal import hilbert
    cols = np.stack([col, np.imag(hilbert(col))], 1)
    coef, *_ = np.linalg.lstsq(cols, d, rcond=None)
    fit = cols @ coef
    return fit, float((fit @ d) / (d @ d)), cols


def band_share(d, lo=20e3, hi=60e3):
    p = np.abs(np.fft.rfft(d, axis=0)) ** 2
    f = np.fft.rfftfreq(d.shape[0], 1 / FS)
    return float(p[(f > lo) & (f < hi)].sum() / p.sum())


@torch.no_grad()
def generate(G, ck, x, points):
    s = ck["setup"]
    vm = VelocityModel(t0=s["velocity"]["t0"], coef=np.array(s["velocity"]["coef"]), residual_rms=0.0)
    pts = np.atleast_2d(points)
    xin = torch.as_tensor(np.broadcast_to(x, (len(pts),) + x.shape[-2:]) / s["scale"], dtype=torch.float32)
    f = torch.as_tensor(condition_features(pts, vm.tof(pts), np.ones(len(pts), bool)))
    return G(xin, f).numpy() * s["scale"]


def box(ax, xy, w, h, text, fc, ec, fs=11, weight="normal", color=INK, ha="center"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec=ec, lw=1.4))
    tx = xy[0] + (w / 2 if ha == "center" else 0.15)
    ax.text(tx, xy[1] + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight=weight, color=color, linespacing=1.35)


def arrow(ax, a, b, color=MUTED, ls="-", lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def thumb(fig, ax, rect, curves, ylim=None, title=None):
    """Small waveform inset at rect (x0, y0, w, h) in data coordinates of ax."""
    inv = fig.transFigure.inverted()
    (x0, y0), (x1, y1) = inv.transform(ax.transData.transform([rect[:2], (rect[0] + rect[2], rect[1] + rect[3])]))
    a = fig.add_axes([x0, y0, x1 - x0, y1 - y0])
    for t, y, c, lw in curves:
        a.plot(t, y, color=c, lw=lw)
    if ylim:
        a.set_ylim(*ylim)
    a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for s in a.spines.values():
        s.set_visible(False)
    a.patch.set_alpha(0)
    if title:
        a.set_title(title, fontsize=9.5, color=MUTED, fontweight="normal", loc="left", pad=1)
    return a


# ---------------------------------------------------------------- figure 1: method

def method_figure(ctx, out):
    x, y, p, d = ctx["x0"], ctx["y0"], ctx["p"], ctx["d"]
    fig = plt.figure(figsize=(15, 8.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 15); ax.set_ylim(0, 8.4); ax.axis("off")
    fig.text(0.025, 0.955, "KE-GAN v2: one generator, trained on intact measurements only", fontsize=18, fontweight="bold", va="top")
    fig.text(0.025, 0.91, "The damage is a request (a position on the plate). The losses check the output with fixed rules; "
             "no simulator, no damaged data in training.", fontsize=12.5, color=MUTED, va="top")

    # top row: x, c -> G -> y
    box(ax, (0.4, 5.15), 3.0, 1.95, "", "white", MUTED)
    ax.text(0.55, 6.95, "intact measurement x", fontsize=11.5, fontweight="bold", va="top")
    thumb(fig, ax, (0.55, 5.3, 2.7, 1.3), [(T_US, x[:, p], MEAS, 1.2)])
    box(ax, (0.4, 2.85), 3.0, 2.0, "", "white", MUTED)
    ax.text(0.55, 4.7, "request c: damage at (x, y)", fontsize=11.5, fontweight="bold", va="top")
    inv = fig.transFigure.inverted()
    (a0, b0), (a1, b1) = inv.transform(ax.transData.transform([(1.15, 2.92), (2.65, 4.35)]))
    pa = fig.add_axes([a0, b0, a1 - a0, b1 - b0]); plate(pa, DAMAGE_POSITIONS[d], label_transducers=False)
    a, s = path_endpoints(p)
    pa.plot(*np.stack([a, DAMAGE_POSITIONS[d], s]).T, color=GEN, lw=1.2, ls="--", zorder=3)
    pa.plot(*np.stack([a, s]).T, color=MEAS, lw=1.0, zorder=3)
    pa.plot(*DAMAGE_POSITIONS[d], "o", color=GEN, ms=8, mec="white", zorder=8)

    box(ax, (4.3, 4.3), 1.6, 1.7, "G", "#fdebe4", GEN, fs=26, weight="bold", color=GEN)
    ax.text(5.1, 4.12, "U-Net, output\ny = x + change", ha="center", va="top", fontsize=10, color=MUTED)
    arrow(ax, (3.45, 6.1), (4.28, 5.5)); arrow(ax, (3.45, 3.9), (4.28, 4.8))

    box(ax, (6.8, 5.15), 3.4, 1.95, "", "white", MUTED)
    ax.text(6.95, 6.95, f"output y (path {pname(p)})", fontsize=11.5, fontweight="bold", va="top")
    thumb(fig, ax, (6.95, 5.3, 3.1, 1.3), [(T_US, x[:, p], REF, 1.0), (T_US, y[:, p], GEN, 1.2)])
    arrow(ax, (5.95, 5.4), (6.78, 6.0))
    box(ax, (6.8, 2.85), 3.4, 2.0, "", "white", MUTED)
    ax.text(6.95, 4.7, "change y - x (enlarged)", fontsize=11.5, fontweight="bold", va="top")
    ca = thumb(fig, ax, (6.95, 3.0, 3.1, 1.3), [(T_US, y[:, p] - x[:, p], GEN, 1.3)])
    ca.axvline(ctx["tof"][d, p] / FS * 1e6, color=MUTED, lw=0.8, ls=":")
    arrow(ax, (8.5, 5.12), (8.5, 4.88))

    # losses
    ax.text(10.75, 7.05, "losses on y", fontsize=13, fontweight="bold", va="top")
    rows = [
        ("condition (fixed rule)", "change at the time of flight must be a copy of\nthe direct-wave packet, energy from spreading", GEN),
        ("change and identity", "small change; y = x when no damage is requested", MEAS),
        ("cycle", "y + channel noise, request 'intact'  ->  back to x", ACC),
        ("path", "y + noise, other request b  ->  same as x with b", ACC),
        ("discriminator", "real intact signals vs. the cycle output;\nit never sees a damaged y", MUTED),
    ]
    for k, (head, body, c) in enumerate(rows):
        y0 = 6.35 - k * 1.2
        ax.add_patch(Rectangle((10.75, y0 - 0.33), 0.09, 0.78, color=c))
        ax.text(11.0, y0 + 0.3, head, fontsize=11.5, fontweight="bold", va="center", color=c if c != MUTED else INK)
        ax.text(11.0, y0 - 0.08, body, fontsize=10, va="center", color=INK, linespacing=1.3)
    arrow(ax, (10.25, 6.1), (10.68, 6.1))

    # bottom: what the condition measures
    ax.text(0.4, 2.35, "What the condition loss measures (fixed, computed from intact data before training)", fontsize=13, fontweight="bold")
    tm, tof, tmpl, off = ctx["tmpl_mean"], ctx["tof"], ctx["tmpl"], ctx["offset"]
    dchg = y[:, p] - x[:, p]
    fit, share, cols = projection(bandpass(dchg, axis=0), tmpl[p], off[p], tof[d, p])
    panels = [
        ("1. direct-wave packet of the path", [(T_US, tm[:, p], REF, 1.0)], ctx["direct"][p], "template"),
        ("2. moved to the time of flight\n    actuator-damage-sensor", [(T_US, cols[:, 0], GEN, 1.3), (T_US, cols[:, 1], GEN, 0.8)], tof[d, p], "time of flight"),
        ("3. change and its fit", [(T_US, dchg, INK, 1.2), (T_US, fit, GEN, 1.4)], tof[d, p], f"explained\nshare {share:.2f}"),
    ]
    for k, (title, curves, tmark, note) in enumerate(panels):
        x0 = 0.4 + k * 3.35
        box(ax, (x0, 0.25), 3.2, 1.85, "", "white", "#dfe3e8")
        a = thumb(fig, ax, (x0 + 0.12, 0.35, 2.95, 1.4), curves, title=title)
        a.axvline(tmark / FS * 1e6, color=MUTED, lw=0.8, ls=":")
        a.text(0.99, 0.97, note, transform=a.transAxes, ha="right", va="top", fontsize=9.5, color=MUTED)
        if k == 0:
            hw = 30 / FS * 1e6
            a.axvspan((ctx["direct"][p]) / FS * 1e6 - hw, ctx["direct"][p] / FS * 1e6 + hw, color=ACC, alpha=0.12, lw=0)
    fig.savefig(out / "method_overview.png", dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2: spike vs packet

def condition_figure(ctx, out):
    d, p = ctx["d"], ctx["p"]
    meas = ctx["meas_sig"][d][:, p]
    spike = ctx["spike_sig"][d][:, p]
    pack = ctx["pack_sig"][d][:, p]
    tof = ctx["tof"][d, p] / FS * 1e6
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2), gridspec_kw={"width_ratios": [1.6, 1], "hspace": 0.45, "wspace": 0.18})
    fig.suptitle(f"Matched-filter condition vs. packet condition, damage D{d + 1}, path {pname(p)}",
                 x=0.03, ha="left", fontsize=16, fontweight="bold", y=0.985)
    fig.text(0.03, 0.925, "Both generators meet their condition. Only the packet condition forces a wave that could have "
             "travelled through the plate.", fontsize=12, color=MUTED)
    for r, (sig, name, c) in enumerate([(spike, "first v2, matched-filter condition", SPIKE),
                                        (pack, "v2, packet condition", GEN)]):
        ax = axes[r, 0]
        ax.plot(T_US, meas, color=MEAS, lw=1.6, label="measured signature")
        ax.plot(T_US, sig, color=c, lw=1.6, label=f"generated, {name}")
        ax.axvline(tof, color=MUTED, ls=":", lw=1)
        ax.text(tof, ax.get_ylim()[1] if r else 0.02, " time of flight", fontsize=10, color=MUTED, va="top")
        ax.set_xlim(150, 750 if r == 0 else 750)
        ax.set_ylabel("V"); ax.set_title(name, fontsize=13)
        ax.legend(frameon=False, loc="lower right", fontsize=10.5)
        if r == 1:
            ax.set_xlabel("time (µs)")
        ax2 = axes[r, 1]
        f = np.fft.rfftfreq(432, 1 / FS) / 1e3
        for s_, cc, lab in [(meas, MEAS, "measured"), (sig, c, "generated")]:
            spec = np.abs(np.fft.rfft(s_))
            ax2.plot(f, spec / spec.max(), color=cc, lw=1.6, label=lab)
        ax2.axvspan(BAND[0] / 1e3, BAND[1] / 1e3, color=ACC, alpha=0.1, lw=0)
        ax2.text((BAND[0] + BAND[1]) / 2e3, 1.03, "excitation band", ha="center", fontsize=10, color=ACC)
        ax2.set_xlim(0, 170); ax2.set_ylim(0, 1.12)
        ax2.set_title(f"spectrum, {band_share(sig[:, None]) * 100:.0f} % of the generated energy in 20-60 kHz", fontsize=12)
        if r == 1:
            ax2.set_xlabel("frequency (kHz)")
        ax2.legend(frameon=False, fontsize=10.5, loc="upper right", bbox_to_anchor=(1, 0.93))
    fig.savefig(out / "condition_spike_vs_packet.png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3: plate maps

def map_figure(ctx, out, damages=(2, 12, 20, 26)):
    rows = [("measured", ctx["meas_sig"]), ("KE-GAN v2", ctx["pack_sig"]), ("R1 physics model", ctx["r1_sig"]),
            ("first v2 (spike)", ctx["spike_sig"])]
    fig, axes = plt.subplots(len(rows), len(damages), figsize=(3.0 * len(damages) + 1.6, 3.05 * len(rows) + 0.9))
    for c, d in enumerate(damages):
        for r, (name, sig) in enumerate(rows):
            ax = axes[r, c]
            e = path_energy(sig[d])
            plate(ax, DAMAGE_POSITIONS[d], label_transducers=False)
            path_lines(ax, e, e.max())
            if r == 0:
                ax.set_title(f"D{d + 1}", fontsize=13)
            if c == 0:
                ax.text(-40, 250, name, rotation=90, ha="right", va="center", fontsize=12.5, fontweight="bold")
    fig.suptitle("Which paths change? In-band energy of the damage signature per path, each map scaled to its maximum",
                 x=0.02, ha="left", fontsize=15, fontweight="bold")
    fig.text(0.02, 0.945, "Line colour and width: energy of the change on that actuator-sensor path (squared scale). Blue dot: damage. "
             "Actuators on top, sensors at the bottom.", fontsize=11.5, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.01, wspace=0.04, hspace=0.08)
    fig.savefig(out / "plate_energy_maps.png", dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- GIF 1: moving request

def sweep_curve(n):
    """Closed smooth curve through the seven damage groups (mm)."""
    centres = DAMAGE_POSITIONS.reshape(7, 4, 2).mean(1)
    order = [0, 2, 1, 3, 5, 6, 4]
    pts = centres[order]
    pts = np.vstack([pts, pts[:1]])
    from scipy.interpolate import CubicSpline
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    cs = CubicSpline(s, pts, bc_type="periodic")
    return cs(np.linspace(0, s[-1], n, endpoint=False))


def sweep_gif(ctx, out, n=96):
    G, ck, x = ctx["G"], ctx["ck"], ctx["x0"]
    pts = sweep_curve(n)
    ys = np.concatenate([generate(G, ck, x, pts[i:i + 32]) for i in range(0, n, 32)])
    chg = ys - x[None]
    vm = calibrate_velocity(ctx["train"])
    tofs = vm.tof(pts)
    energy = np.stack([path_energy(c) for c in chg])
    vmax = np.percentile(energy, 97)
    show = [path_index(1, 7), path_index(3, 10), path_index(6, 12), path_index(4, 8)]
    lim = np.abs(chg[:, :, show]).max() * 1.1
    frames, durs = [], []
    for i in range(n):
        fig = plt.figure(figsize=(13, 6.6))
        fig.text(0.03, 0.955, "KE-GAN v2: moving the requested damage over the plate", fontsize=17, fontweight="bold", va="top")
        fig.text(0.03, 0.905, f"one held-out intact measurement, request at ({pts[i, 0]:.0f}, {pts[i, 1]:.0f}) mm; "
                 "dotted lines: the four paths shown on the right", fontsize=12, color=MUTED, va="top")
        pa = fig.add_axes([0.02, 0.04, 0.4, 0.8])
        plate(pa, pts[i])
        path_lines(pa, energy[i], vmax)
        pa.plot(*pts[:i + 1].T, color=GEN, lw=0.8, alpha=0.35, zorder=1)
        for k, p in enumerate(show):
            a = fig.add_axes([0.5, 0.67 - k * 0.195, 0.47, 0.145])
            a.plot(T_US, chg[i, :, p], color=GEN, lw=1.3)
            a.axvline(tofs[i, p] / FS * 1e6, color=MUTED, ls=":", lw=1)
            a.set_ylim(-lim, lim); a.set_xlim(0, T_US[-1])
            a.set_title(f"change y - x on path {pname(p)}", fontsize=11)
            a.set_yticks([])
            if k < len(show) - 1:
                a.set_xticklabels([])
            else:
                a.set_xlabel("time (µs), dotted: time of flight via the damage")
            seg = np.stack(path_endpoints(p))
            pa.plot(*seg.T, color=MEAS, lw=0.6, ls=(0, (2, 2)), zorder=4)
            mid = seg.mean(0)
        frames.append(to_frame(fig)); durs.append(90)
    save_gif(frames, durs, out / "request_sweep.gif")


# ---------------------------------------------------------------- GIF 2: all measured positions

def positions_gif(ctx, out):
    rows = [("measured", ctx["meas_sig"], MEAS), ("KE-GAN v2", ctx["pack_sig"], GEN), ("R1 physics model", ctx["r1_sig"], REF)]
    frames, durs = [], []
    per = ctx["per_damage"]
    for d in range(28):
        fig = plt.figure(figsize=(14, 7.4))
        fig.text(0.03, 0.96, "KE-GAN v2 against the measurement at the 28 damage positions", fontsize=17, fontweight="bold", va="top")
        fig.text(0.03, 0.915, f"damage D{d + 1} at ({DAMAGE_POSITIONS[d, 0]:.0f}, {DAMAGE_POSITIONS[d, 1]:.0f}) mm, "
                 "15-80 kHz, generated: mean change over 10 held-out intact inputs", fontsize=12, color=MUTED, va="top")
        e_meas = path_energy(ctx["meas_sig"][d])
        p = int(np.argmax(e_meas))
        for k, (name, sig, c) in enumerate(rows):
            a = fig.add_axes([0.02 + k * 0.215, 0.38, 0.2, 0.47])
            e = path_energy(sig[d])
            plate(a, DAMAGE_POSITIONS[d], label_transducers=False)
            path_lines(a, e, e.max())
            seg = np.stack(path_endpoints(p))
            a.plot(*seg.T, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=6)
            a.set_title(name, fontsize=13, color=c if c != REF else INK)
        b = fig.add_axes([0.68, 0.45, 0.3, 0.38])
        b.bar([0, 1], [per["ploop"][d], per["R1 physics model"][d]], color=[GEN, REF], width=0.6)
        b.axhline(0, color=MUTED, lw=0.8)
        b.set_xticks([0, 1]); b.set_xticklabels(["KE-GAN v2", "R1"])
        b.set_ylim(-0.3, 1.05)
        b.set_title("spatial correlation with the measurement", fontsize=12)
        s = fig.add_axes([0.06, 0.08, 0.92, 0.22])
        for name, sig, c in rows:
            s.plot(T_US, bandpass(sig[d][:, p], axis=0), color=c, lw=1.5 if name != "R1 physics model" else 1.1, label=name)
        s.axvline(ctx["tof"][d, p] / FS * 1e6, color=MUTED, ls=":", lw=1)
        s.set_xlim(0, T_US[-1]); s.set_yticks([])
        s.set_title(f"signature on the most changed path {pname(p)} (dashed on the maps)", fontsize=12)
        s.set_xlabel("time (µs)")
        s.legend(frameon=False, ncol=3, loc="upper right", fontsize=10.5)
        frames.append(to_frame(fig)); durs.append(1300)
    durs[-1] = 2500
    save_gif(frames, durs, out / "damage_positions.gif")


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/packet")
    ap.add_argument("--run", default="runs/loop/ploop_s1")
    ap.add_argument("--spike-run", default="runs/loop/loop_s0")
    ap.add_argument("--out", default="results/packet/explain")
    ap.add_argument("--damage", type=int, default=12, help="damage index (0-based) of the method figures")
    ap.add_argument("--only", nargs="*", default=["method", "condition", "maps", "sweep", "positions"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    data = load_ogw40()
    H = data.healthy.astype(float)
    train, held = H[:N_TRAIN], H[N_TRAIN:]
    gen = np.load(Path(a.results) / "generated.npz")
    run = Path(a.run).name
    sig = lambda k: (gen[k].astype(float) - held[None, :gen[k].shape[1]]).mean(1)
    ref_m = data.healthy_rebinned[N_TRAIN:].astype(float).mean(0)
    import json
    res = json.loads((Path(a.results) / "loop_results.json").read_text())
    per = {k: np.mean(v["spatial"], 0) for k, v in res["per_damage"]["in_band"].items()}

    _, direct = direct_wave_times(train)
    tp = make_templates(train.mean(0), direct)
    G, ck = load(a.run)
    G.eval()
    ctx = {
        "G": G, "ck": ck, "train": train, "x0": held[0], "direct": direct,
        "tmpl": tp["packets"].astype(float), "offset": tp["offset"].astype(float),
        "tmpl_mean": bandpass(train.mean(0), axis=0),
        "tof": calibrate_velocity(train).tof(DAMAGE_POSITIONS),
        "meas_sig": data.damaged.astype(float) - ref_m,
        "pack_sig": sig(run), "spike_sig": sig(Path(a.spike_run).name),
        "r1_sig": sig("R1_physics_model"), "per_damage": per,
    }
    d = a.damage
    ctx["d"] = d
    ctx["p"] = int(np.argmax(path_energy(ctx["pack_sig"][d])))
    ctx["y0"] = generate(G, ck, held[0], DAMAGE_POSITIONS[d])[0]
    if "method" in a.only:
        method_figure(ctx, out)
    if "condition" in a.only:
        condition_figure(ctx, out)
    if "maps" in a.only:
        map_figure(ctx, out)
    if "sweep" in a.only:
        sweep_gif(ctx, out)
    if "positions" in a.only:
        positions_gif(ctx, out)
    print("written to", out)


if __name__ == "__main__":
    main()
