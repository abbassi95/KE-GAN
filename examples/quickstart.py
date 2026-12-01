"""Generate damaged-state guided-wave signals for any damage position with the published TOF model.

Needs only the exported weights (weights/kegan_tof.npz); the OGW data are optional (for comparison).
    python examples/quickstart.py
"""
import matplotlib.pyplot as plt
import numpy as np

from kegan.data import FS
from kegan.evaluation import generate
from kegan.geometry import path_index
from kegan.legacy import load_pretrained
from kegan.physics import tof_condition

generator, _ = load_pretrained("tof")

# 1. knowledge: time of flight of the wave scattered at a damage at (x, y) = (120, 300) mm
damage = np.array([[120.0, 300.0]])
condition = np.repeat(tof_condition(damage), 4, axis=0)          # 4 samples, 36 paths

# 2. generate: (4 samples, 432 time steps, 36 paths), volts
signals = generate(generator, condition, np.random.default_rng(0))
print(signals.shape)

# 3. plot path T5 -> T11 with the expected echo arrival
p = path_index(5, 11)
t_us = np.arange(432) / FS * 1e6
plt.plot(t_us, signals[:, :, p].T, lw=1)
plt.axvline(condition[0, p] / FS * 1e6, ls="--", color="k", label="TOF condition")
plt.xlabel("time (µs)"); plt.ylabel("amplitude (V)"); plt.title("KE-GAN, damage at (120, 300) mm, path T5 → T11")
plt.legend(); plt.tight_layout(); plt.show()
