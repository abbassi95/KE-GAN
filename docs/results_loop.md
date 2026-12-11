# Results: KE-GAN v2 (loop method)

KE-GAN v2 replaces the two-phase model of the paper with a single generator y = G(x_intact, condition)
trained on intact measurements only. The condition loss is a fixed measurement, not a trained model, and
the simulator is not used. The discriminator sees intact signals only. The code is in `src/kegan/loop`.

![Method](assets/loop/method_overview.png)

Numbers are means over the 28 damage positions, pooled over 3 seeds per method, with 95 % cluster-bootstrap
intervals over the seven damage groups. The metrics are the same as in [results_v2.md](results_v2.md).

A follow-up that adds a forward-scattering factor to the condition, with a dev/test split of the damage
groups, is in [results_conditions.md](results_conditions.md).

## Conditions

Two condition losses were trained.

The first ("matched") asks for a share of the matched-filter energy of the change around the calibrated
time of flight, for causality, and for a log energy against the spreading prior. It is met by a broadband
spike of about -0.12 V at the time of flight: only 49 to 77 % of the change energy lies in 20-60 kHz. The
discriminator never sees damaged outputs, so nothing penalises the spike, and the L1 change penalty
prefers it to a wave packet of the same matched-filter energy.

The second ("packet") projects the change on the direct-wave packet of the band-passed intact mean
(15-80 kHz, Hann window of +-30 samples) and its Hilbert pair, placed at the time of flight. The loss asks
that the projection explains the change (shape) and that its energy follows the spreading prior
(amplitude). With this condition 100 % of the change energy lies in 20-60 kHz in all six runs.

![Matched-filter and packet condition](assets/loop/condition_spike_vs_packet.png)

## Results

In band (15-80 kHz):

| method | envelope contrast | spatial contrast | envelope corr. | spatial corr. | NMSE |
|---|---|---|---|---|---|
| ploop, loop + packet condition | 0.29 (0.25 to 0.34) | 0.73 (0.61 to 0.83) | 0.62 | 0.68 | 2.43 |
| pnod, no discriminator + packet condition | 0.30 (0.26 to 0.35) | 0.73 (0.61 to 0.84) | 0.64 | 0.68 | 2.35 |
| loop + matched condition | 0.22 (0.19 to 0.25) | 0.72 (0.61 to 0.82) | 0.45 | 0.67 | 5.71 |
| V0 published TOF model | 0.07 (0.03 to 0.10) | 0.08 (-0.07 to 0.20) | 0.52 | 0.00 | 5.30 |
| R0 intact measurement | 0.00 | -0.02 | 0.08 | 0.05 | 1.01 |
| R1 physics model | 0.29 (0.26 to 0.34) | 0.73 (0.61 to 0.85) | 0.62 | 0.68 | 3.07 |
| noise limit (repeatability) | 0.57 | 1.03 | 0.99 | 0.99 | 0.03 |

Full band:

| method | envelope contrast | spatial contrast | NMSE |
|---|---|---|---|
| ploop | 0.19 (0.14 to 0.24) | 0.24 (0.16 to 0.30) | 2.05 |
| pnod | 0.19 (0.14 to 0.24) | 0.24 (0.16 to 0.30) | 2.01 |
| loop + matched condition | 0.12 (0.09 to 0.16) | 0.38 (0.32 to 0.44) | 4.34 |
| R1 physics model | 0.20 (0.15 to 0.24) | 0.29 (0.22 to 0.36) | 2.30 |
| noise limit | 0.51 | 0.36 | 0.70 |

In band, ploop minus R1 is -0.003 (-0.011 to 0.004) in envelope contrast and -0.005 (-0.017 to 0.007) in
spatial contrast. The packet condition carries the same knowledge as R1, and the generator reproduces R1
at that level. It does not go beyond it. The NMSE is lower than for R1 because the generated echo is
weaker than the prior (log energy ratio about -0.55), and it stays above 1 for every method. In the full
band the spatial contrast is 0.06 below R1; these numbers are dominated by the change below 10 kHz, which
holds 70 % of the measured signature energy and is not modelled by any condition. The higher full-band
spatial contrast of the matched condition comes from the spike.

The loop terms (discriminator, cycle and path losses) give the same scores as the run without them. They
lower the round-trip error with channel noise from 0.86 to about 0.27 noise units.

![Primary metrics](assets/loop/primary_metrics.png)

The maps below show which paths change for four damages. KE-GAN v2 and R1 pick nearly the same paths.
Both spread the change over more paths than the measurement, which is why the spatial contrast stays
below the noise limit.

![Plate energy maps](assets/loop/plate_energy_maps.png)

The first GIF moves the requested damage over the plate, with one held-out intact measurement as input.
The second steps through the 28 measured damages and compares the measurement, KE-GAN v2 and R1.

![Request sweep](assets/loop/request_sweep.gif)

![Damage positions](assets/loop/damage_positions.gif)

![Signatures](assets/loop/signatures.png)

![Training curves](assets/loop/training_curves.png)

## Training

All runs use 10000 iterations at most, batch 16, and the checkpoint with the lowest validation condition
loss after iteration 2000 (patience 8 evaluations). Health checks stop a run when the identity error, the
energy share in the arrival window, the window contrast, the round-trip error, the band share or the
packet share leave their limits (`HEALTH`, `LOOP_HEALTH` and `PACKET_HEALTH` in `kegan.loop.train`).
Selected iterations: ploop 6500, 8250 and 10000; pnod 10000 for all seeds. One run per seed takes about
45 min for ploop and 12 min for pnod on one GPU.

## Reproducing

```bash
python experiments/train_loop.py name=ploop_s0 seed=0 condition=packet out_init_std=1e-3
python experiments/train_loop.py name=pnod_s0 seed=0 condition=packet out_init_std=1e-3 variant=nod
python experiments/eval_loop.py runs/loop/ploop_s0 runs/loop/pnod_s0 --out results/packet
python experiments/make_loop_figures.py --runs runs/loop/ploop_s0 runs/loop/pnod_s0 --results results/packet --run ploop_s0 --out results/packet/fig
python experiments/make_loop_explainer.py --results results/packet --run runs/loop/ploop_s1 --spike-run runs/loop/loop_s0 --out results/packet/explain
```

Seeds 1 and 2 use `seed=1` and `seed=2`. The matched condition is the default (`condition=matched`).
