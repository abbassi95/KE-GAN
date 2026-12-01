"""Shared look of the README figures and GIFs: palette, fonts, frame encoding."""
import io
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

MEAS, GEN, ACC, REF, INK, MUTED = "#264653", "#e76f51", "#2a9d8f", "#9aa5b1", "#1b1f24", "#5c6670"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": "#e9ecef", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 8,
})
DPI = 96
# column index of a path = 6*(actuator-1) + (sensor-7)
PATHS = {"T1 → T7": 0, "T1 → T12": 5, "T3 → T10": 15, "T6 → T12": 35}  # shown in the phase-1 GIF


def to_frame(fig):
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=DPI, facecolor="white"); plt.close(fig); buf.seek(0)
    return Image.open(buf).convert("RGB").quantize(colors=96, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def save_gif(frames, durations, path):
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print("saved", path, f"{os.path.getsize(path)/1e6:.1f} MB, {len(frames)} frames, {sum(durations)/1000:.0f} s")


def header(fig, title, subtitle, note=None):
    fig.text(0.035, 0.955, title, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.035, 0.895, subtitle, fontsize=12.5, color=MUTED, va="top")
    if note:
        fig.text(0.035, 0.85, note, fontsize=11, color=ACC, va="top")


def legend_line(fig, y=0.895):
    fig.legend(handles=[plt.Line2D([], [], color=MEAS, lw=2.4, label="measured"),
                        plt.Line2D([], [], color=GEN, lw=2.0, label="KE-GAN generated")],
               loc="upper right", bbox_to_anchor=(0.975, y + 0.035), ncol=2, frameon=False)
