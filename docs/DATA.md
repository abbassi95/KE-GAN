# Data

KE-GAN is trained and evaluated on **Open Guided Waves (OGW) dataset #1**, "Guided wave basic
measurement data": a quasi-isotropic CFRP plate (500 × 500 mm) with 12 PZT transducers, measured in
the intact state and with a reversible damage model (a 10 mm aluminium disk bonded with tacky tape)
at 28 positions.

* Project page and downloads: <https://openguidedwaves.de/downloads/>
* Reference: J. Moll, J. Kathol, C.-P. Fritzen, M. Moix-Bonet, M. Rennoch, M. Koerdt, A. Herrmann,
  M. Sause, M. Bach, "Open Guided Waves: online platform for ultrasonic guided wave measurements",
  *Structural Health Monitoring* 18(5–6), 1903–1914, 2019. <https://doi.org/10.1177/1475921718817169>

**The measurement data are not redistributed here.** The download pages do not state a licence, so
please obtain the data from the OGW project and cite it as above.

## What KE-GAN uses

| | |
|---|---|
| Excitation | 40 kHz tone burst, pitch-catch |
| Paths | 36: actuators T1–T6 (upper edge) → sensors T7–T12 (lower edge) |
| Intact state | 60 measurements |
| Damaged state | 28 damage positions D1–D28, one measurement each |
| Pre-processing | 10 MHz → block mean over 29 samples (344.8 kHz), 10 blocks cropped per side → **432 samples** |
| Tensor layout | `(measurement, 432 time samples, 36 paths)`, volts |

## Expected files

`kegan` reads three NumPy files (exported from the OGW HDF5 containers) from one folder, given by
`--data-dir`, `$KEGAN_DATA_DIR`, or `./data`:

| file | shape | content |
|---|---|---|
| `all_X_healthy.npy` | (12, 865128, 60) | raw intact-state signals: frequency (40–260 kHz) × (66 pairs × 13 108 samples) × measurement |
| `all_train_images.npy` | (12, 60, 636, 36, 1) | intact state, block mean of 20 |
| `all_X_damaged.npy` | (12, 28, 636, 36, 1, 1) | damaged state D1–D28, block mean of 20 |

```bash
kegan prepare-data --data-dir /path/to/ogw_arrays   # builds data/cache/ogw1_f40_432.npz once
```

* The intact data are computed **exactly** from the raw signals; the loader first checks that the raw
  pipeline reproduces `all_train_images.npy` bit-for-bit.
* The raw damaged-state signals are not part of these files, so the damaged data are **re-binned** from
  the 636-sample version. Measured on the intact data, where the exact answer is known, the re-binning
  error is MSE 2.4e-7 V², about 1.4 % of the measurement-to-measurement variability (1.7e-5 V²),
  using cubic-spline interpolation (linear interpolation: 10 %).
  For fair comparisons, the evaluation passes the intact reference data through the same re-binning
  (`OGWData.healthy_rebinned`).

## Damage positions

Coordinates are taken from the thesis (Table 5.2) and stored in `kegan.geometry.DAMAGE_POSITIONS`.
The original `KEGAN.py` used slightly different values (21 of the 28 positions off by 2–8.6 mm);
they are kept as `DAMAGE_POSITIONS_LEGACY` because the published TOF model was trained with them.
