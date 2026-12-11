# KE-GAN v2: conditions beyond the time of flight

The packet condition of KE-GAN v2 (see [results_loop.md](results_loop.md)) places a scattered packet at the time
of flight on every path, scaled only by geometric spreading. This page tests what else could go into the
condition. The literature review of candidate variables, with the physical reasoning, computation and data needed
for each, is in [conditions_review.md](conditions_review.md).

## Setup

- The 7 damage groups are split into dev groups 1 and 5 (D5-D8, D21-D24, drawn with a fixed seed), used for every
  choice, and test groups 0, 2, 3, 4 and 6, used for the results. Intervals are 95 % bootstrap over the test
  groups and seeds; differences are paired by damage.
- Metrics are those of `kegan.v2.evaluate`: envelope contrast, spatial contrast (rank correlation of per-path
  energy, own damage minus other groups) and NMSE, in the full band and in 15-80 kHz.
- Data access: setting A uses intact measurements and physics only, as KE-GAN v2 does. Setting B also uses the
  damaged measurements of the dev groups. No result uses damaged data of the test groups.
- The packet condition and the directivity idea came from an analysis over all 28 damages; only their parameters
  were chosen on the dev groups, so the test groups are not fully blind.
- Every run has health checks and saves generated waveforms every 250 iterations for a fixed set of inputs,
  damage positions and latent seeds.

## Candidates

- A1, directivity (setting A): the target energy on each path is multiplied by a forward-scattering lobe
  ((1 + cos theta) / 2)^n, with theta the angle between the incident direction from the actuator and the scattered
  direction to the sensor. n = 2 was chosen on the dev groups.
- B1, calibrated energy (setting B): scale and lobe exponent fitted to the log energy of the 8 dev damages
  (kappa 0.008, n 0.5).
- Tested without training, using a physics model of the signature and the same metrics: dispersion stretch of the
  packet, plate-edge reflections of the scattered wave, ringing of the scatterer. None of them improved on A1 or
  B1, so none was trained.

## Results, test groups, 15-80 kHz (3 seeds each)

Without discriminator:

| method | setting | spatial contrast | difference to A0 | envelope contrast | NMSE |
|---|---|---|---|---|---|
| A1 directivity n = 2 | A | 0.789 | +0.038 [-0.021, +0.098] | 0.281 | 1.92 |
| B1 calibrated energy | B | 0.781 | +0.030 [+0.002, +0.061] | 0.282 | 1.92 |
| A0 packet condition | A | 0.751 | | 0.283 | 2.41 |
| physics model, no learning | A | 0.752 | +0.001 | 0.278 | 3.15 |
| noise limit | | 0.993 | | 0.538 | 0.03 |

Full model with discriminator, against the earlier ploop runs:

| | A1 | ploop | difference |
|---|---|---|---|
| spatial contrast, 15-80 kHz | 0.786 | 0.746 | +0.040 [-0.017, +0.095] |
| envelope contrast, 15-80 kHz | 0.273 | 0.275 | -0.002 [-0.005, -0.000] |
| NMSE, 15-80 kHz | 2.21 | 2.45 | |
| spatial contrast, full band | 0.250 | 0.198 | +0.052 [+0.009, +0.090] |

In the full band A1 also gains +0.051 [+0.009, +0.085] without discriminator; B1 gains nothing there (-0.002).
On the dev groups the in-band gain of A1 is +0.100.

The directivity factor moves the generated change towards the paths that pass near the damage. The gain is clear in
the full band and on the dev groups; on the test groups in band the interval includes zero. B1, with access to
damaged data, does not beat A1. With or without discriminator the numbers are the same, so the condition alone sets
the result.

## What is still missing

![Measured and generated signatures](assets/loop/conditions_final_waveforms.png)

Every model reproduces the first scattered packet only. About 40 % of the in-band signature energy arrives 25 or
more samples after the time of flight, and none of the tested conditions describes it. The envelope contrast stays
at 0.28 against a noise limit of 0.54.

Training progression of the full model, one seed each, with the measured result for comparison:

![Per-path energy during training](assets/loop/progression_maps.gif)

![Waveform and rank correlation during training](assets/loop/progression_waveform.gif)

The same progression as still images, damage D13:

![Training progression, A1](assets/loop/conditions_progression_A1.png)

![Training progression, A0](assets/loop/conditions_progression_A0.png)

## Reproducing

```bash
python experiments/train_loop.py name=A1_dir2_nod_s0 seed=0 variant=nod condition=packet out_init_std=1e-3 directivity=2 out_dir=runs/overnight snap_every=250
python experiments/train_loop.py name=A1_dir2_loop_s0 seed=0 variant=loop condition=packet out_init_std=1e-3 directivity=2 out_dir=runs/overnight snap_every=250
python experiments/train_loop.py name=B1_cal_nod_s0 seed=0 variant=nod condition=packet out_init_std=1e-3 directivity=0.5 kappa=0.008014 out_dir=runs/overnight snap_every=250
python experiments/eval_split.py runs/overnight/A1_dir2_nod_s0 runs/overnight/A1_dir2_nod_s1 runs/overnight/A1_dir2_nod_s2
python experiments/eval_split.py runs/overnight/A1_dir2_loop_s0 runs/overnight/A1_dir2_loop_s1 runs/overnight/A1_dir2_loop_s2 --baseline ploop
python experiments/plot_snapshots.py --runs runs/overnight/A1_dir2_loop_s0 --final A0_base_nod_s0 A1_dir2_nod_s0 A1_dir2_loop_s0
python experiments/make_progression_gifs.py --a runs/overnight/A0_base_loop_s0 --b runs/overnight/A1_dir2_loop_s0
```

The baselines use the same commands without `directivity` (A0) or the ploop runs of
[results_loop.md](results_loop.md). Seeds 1 and 2 use `seed=1` and `seed=2`. Scores go to
`results/overnight/eval/`, figures to `results/overnight/fig/`.
