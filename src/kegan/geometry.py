"""Geometry of the Open Guided Waves (OGW) dataset #1 plate.

Quasi-isotropic CFRP plate, 500 x 500 mm, 12 PZT transducers. Actuators T1-T6 sit on the
upper edge (y = 470 mm), sensors T7-T12 on the lower edge (y = 30 mm); T1/T7 are at
x = 450 mm and T6/T12 at x = 50 mm. Coordinates are in millimetres.

The 36 actuator-sensor paths are ordered actuator-major: path index ``6 * (a - 1) + (s - 7)``
for actuator ``a`` in 1..6 and sensor ``s`` in 7..12.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np

PLATE_SIZE_MM = 500.0
ACTUATORS = np.array([[450, 470], [370, 470], [290, 470], [210, 470], [130, 470], [50, 470]], float)
SENSORS = np.array([[450, 30], [370, 30], [290, 30], [210, 30], [130, 30], [50, 30]], float)
TRANSDUCERS = np.vstack([ACTUATORS, SENSORS])  # T1..T12

#: (actuator, sensor) transducer numbers of the 36 paths, actuator-major.
PATHS: tuple[tuple[int, int], ...] = tuple((a, s) for a in range(1, 7) for s in range(7, 13))
N_PATHS = len(PATHS)

#: Order of the 66 transducer pairs in the raw OGW pitch-catch records (itertools.combinations).
RAW_PAIRS: tuple[tuple[int, int], ...] = tuple(combinations(range(1, 13), 2))
#: Index into :data:`RAW_PAIRS` of each of the 36 paths.
RAW_INDEX_OF_PATH: tuple[int, ...] = tuple(RAW_PAIRS.index(p) for p in PATHS)

#: Damage positions D1..D28 from the thesis (Table 5.2). Each damage is a 10 mm aluminium disk;
#: positions form seven groups of four on a 15 mm grid.
DAMAGE_POSITIONS = np.array([
    [50, 415], [65, 415], [50, 400], [65, 400], [250, 427], [265, 427], [250, 412], [265, 412],
    [180, 345], [195, 345], [180, 330], [195, 330], [320, 275], [335, 275], [320, 260], [335, 260],
    [130, 195], [145, 195], [130, 180], [145, 180], [435, 205], [450, 205], [435, 190], [450, 190],
    [250, 90], [265, 90], [250, 75], [265, 75]], float)

#: Damage positions as hard-coded in the original ``KEGAN.py``. 21 of the 28 deviate from Table 5.2
#: by 2-8.6 mm. The published TOF model was conditioned on these values, so
#: they are needed to query the original checkpoints faithfully.
DAMAGE_POSITIONS_LEGACY = np.array([
    [50, 415], [60, 415], [50, 400], [60, 400], [250, 420], [260, 420], [250, 410], [260, 410],
    [180, 340], [195, 340], [180, 330], [190, 330], [320, 270], [330, 270], [320, 260], [330, 260],
    [130, 190], [140, 190], [130, 180], [140, 180], [430, 200], [450, 200], [430, 190], [450, 190],
    [250, 90], [260, 90], [250, 70], [260, 70]], float)


def path_index(actuator: int, sensor: int) -> int:
    """Index of path ``actuator -> sensor`` (actuator 1..6, sensor 7..12)."""
    if not (1 <= actuator <= 6 and 7 <= sensor <= 12):
        raise ValueError("actuator must be 1..6 and sensor 7..12")
    return 6 * (actuator - 1) + (sensor - 7)


def path_name(index: int) -> str:
    a, s = PATHS[index]
    return f"T{a} → T{s}"


def path_endpoints(index: int) -> tuple[np.ndarray, np.ndarray]:
    a, s = PATHS[index]
    return TRANSDUCERS[a - 1], TRANSDUCERS[s - 1]


def distance_to_paths(point) -> np.ndarray:
    """Shortest distance (mm) from ``point`` to each of the 36 straight actuator-sensor segments."""
    p = np.asarray(point, float)
    out = np.empty(N_PATHS)
    for i in range(N_PATHS):
        a, b = path_endpoints(i)
        t = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
        out[i] = np.linalg.norm(p - (a + t * (b - a)))
    return out


def scatter_path_lengths(points) -> np.ndarray:
    """Length (mm) of actuator -> point -> sensor for every path: shape (n_points, 36)."""
    p = np.atleast_2d(np.asarray(points, float))
    d1 = np.linalg.norm(ACTUATORS[None, :, None, :] - p[:, None, None, :], axis=-1)  # (n,6,1)
    d2 = np.linalg.norm(p[:, None, None, :] - SENSORS[None, None, :, :], axis=-1)    # (n,1,6)
    return (d1 + d2).reshape(len(p), N_PATHS)
