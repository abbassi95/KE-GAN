# Results: physics-anchored KE-GAN

Results of the experiment specified in [experiment_plan.md](experiment_plan.md). The plan was committed
before any experiment was run; all later changes, and what was known when they were made, are listed in
its change log. Numbers are means over the 28 damage positions (and over 5 seeds for the trained variants)
with 95 % cluster-bootstrap intervals over the seven damage groups.

## Main result

None of the three hypotheses is supported.

| hypothesis | result | 95 % interval | outcome |
|---|---|---|---|
| H1: the signature of the full model V5 is specific to the damage position (envelope contrast > 0) | 0.006 | -0.023 to 0.045 | not supported |
| H2: V5 is better than the physics model without learning R1 | -0.189 | -0.229 to -0.155 | contradicted, R1 is better |
| H3: V5 changes the right paths (spatial contrast > 0) | 0.033 | -0.056 to 0.143 | not supported |

The physics model R1, which uses the same knowledge (calibrated time of flight and spreading amplitude,
both from intact data) but no learning, produces damage signatures that are specific to the position:
envelope contrast 0.20 (0.15 to 0.25) and spatial contrast 0.29 (0.22 to 0.36), against a noise limit of
0.51 and 0.36. The knowledge therefore carries information about the damage position, but none of the
GAN variants turns it into a position-specific signature.

The outcome table of the plan anticipated "the available knowledge does not determine the damage
signature well enough" for this combination. That reading does not fit, because R1 shows that the
knowledge does locate the damage. The result is a failure of the generator to use the knowledge, not of
the knowledge.

![Primary metrics](assets/v2/primary_metrics.png)

## All methods

| method | envelope contrast | spatial contrast | envelope corr. | spatial corr. | NMSE | raw MSE (V²) | window share |
|---|---|---|---|---|---|---|---|
| V0 published model | 0.03 (0.00 to 0.06) | 0.03 (-0.05 to 0.10) | 0.32 | 0.03 | 3.00 | 5.1e-5 | 0.42 |
| V1 paper method, fixed | -0.01 (-0.03 to 0.03) | 0.00 (-0.09 to 0.09) | 0.25 | 0.03 | 6.16 | 9.4e-5 | 0.31 |
| V2 + residual generator | 0.00 (-0.02 to 0.02) | 0.01 (-0.10 to 0.12) | 0.15 | 0.05 | 6.20 | 9.6e-5 | 0.19 |
| V3 + matched-filter loss | 0.01 (-0.02 to 0.06) | -0.03 (-0.11 to 0.05) | 0.29 | 0.06 | 4.70 | 7.3e-5 | 0.47 |
| V4 + amplitude prior | 0.01 (-0.03 to 0.05) | 0.01 (-0.08 to 0.10) | 0.29 | 0.09 | 4.63 | 7.2e-5 | 0.46 |
| V5 + calibrated velocity (full) | 0.01 (-0.02 to 0.04) | 0.03 (-0.06 to 0.14) | 0.28 | 0.10 | 4.82 | 7.5e-5 | 0.46 |
| V5 without residual generator | 0.00 (-0.03 to 0.03) | 0.00 (-0.10 to 0.09) | 0.27 | 0.01 | 6.00 | 9.2e-5 | 0.34 |
| R0 intact measurement | 0.00 (-0.01 to 0.00) | -0.01 (-0.07 to 0.05) | 0.00 | 0.09 | 1.46 | 2.4e-5 | 0.11 |
| R1 physics model | 0.20 (0.15 to 0.25) | 0.29 (0.22 to 0.36) | 0.40 | 0.32 | 2.30 | 3.7e-5 | 0.99 |
| R2 oracle amplitude | 0.17 (0.15 to 0.20) | 0.17 (0.11 to 0.23) | 0.27 | 0.24 | 1.37 | 2.2e-5 | 0.76 |
| noise limit (repeatability) | 0.51 | 0.36 | 0.64 | 0.41 | 0.70 | | |

Contrast: metric against the own damage minus its mean against damages of other groups. Window share:
share of the matched-filter energy of the generated signature within +-20 samples of the calibrated time
of flight. The scale-fitted NMSE is 0.98 to 1.00 for every method and is not shown; the knowledge does
not determine the phase of the scattered wave, so a signed fit cannot work.

## Ablation

Adding components one at a time (V1 to V5) does not make the signature position-specific: all contrasts
stay within about 0.03 of zero. Two secondary effects are visible:

- The matched-filter loss (V3) concentrates the generated change around the arrival time (window share
  0.47 against 0.19 for V2 and 0.31 for V1) and lowers the NMSE from about 6.2 to 4.7.
- The residual generator alone (V2) does not help, and removing it from the full model (V5 without
  residual) gives the same contrasts as V1.

The selection rule chose the smallest alpha factor (0.1) for five of the six variants: larger weights of
the condition loss degraded the realism of the intact part beyond the limit. In phase 2 the residual
variants lost realism (from 1.9 at the end of phase 1 to 3.8 to 6.9), so that for most of their seeds the
fallback rule of the plan (most realistic checkpoint) was used.

![Training curves](assets/v2/training_curves.png)

## Knowledge from intact data

- The group velocity fitted to the direct waves of the intact measurements is 1.22 mm/µs (isotropic), the
  value used by the published model. With direction dependence it ranges from 1.16 to 1.26 mm/µs; the
  residual of the fit is 5 samples.
- The published time of flight assumes that the excitation happens at sample 0. The electrical crosstalk
  at the start of each record places it at sample 11 (32 µs).
- Share of the matched-filter energy of the measured damage signatures within +-20 samples of the
  predicted time: 0.33 for the published knowledge, 0.41 with the time offset, 0.40 with offset and
  direction-dependent velocity; for shuffled damage positions 0.25 to 0.28. The time offset accounts for
  the improvement; the direction dependence does not add to it.

## Exploratory analyses

These were not part of the plan and were done after the main results were known.

- Averaging the 20 generated samples per damage does not reveal hidden position information: the mean
  signature of V5 has an envelope contrast of 0.005 and a spatial contrast of 0.05 (R1: 0.20 and 0.46).
  The generated change has 3 to 5 times the energy of the measured signature.
- The window share of V5 (seed 0) is 0.48 at the own damage position and 0.45 at positions of other groups (R1: 0.99
  and 0.42). The generator places energy where arrivals occur in general, not where they occur for the
  given position.
- The maps of signature energy per path (V5 seed 0) show the same: V5 produces nearly the same pattern for every
  damage, while R1 follows the measured pattern for damages away from the paths (D21, D27, D28) and fails
  for damages directly on a path (D1, D3).

![Energy maps](assets/v2/energy_maps.png)

## Interpretation

In this setting, with 50 intact measurements and the conditions studied here, the adversarial generator
does not use the damage knowledge. The discriminator is trained on intact data only and penalises every
change of the signal, while the condition rewards a change at a specific time. The training settles on a
generic change in the time range of the arrivals, which lowers the condition loss on average over
positions (validation condition loss of V5 falls to about 0.7 of its starting value) without depending on
the position. A plausible cause is that the condition enters only as 36 of 432 inputs of the first dense
layer and that the selection rule, which protects the realism of the intact part, keeps alpha small. This
explanation has not been tested.

A physics model that places the excitation wavelet at the calibrated time of flight, with an amplitude
from geometric spreading, reaches position-specific signatures with a spatial contrast of about 80 % of
the noise limit, without any training. For generating damaged-state data from intact data and
time-of-flight knowledge, this simple model is the stronger baseline, and a generative model would have to
be compared with it.

## Limitations

- One data set (OGW dataset #1, 40 kHz), one plate, a reversible damage model and one measurement per
  damage position; seven independent damage groups.
- The residual generator, losses and alpha range were fixed in advance and not tuned on damaged data.
  Other designs (for example stronger conditioning or a conditional discriminator) were not tested.
- The physics model R1 reproduces the energy pattern but not the wave shape: its NMSE (2.3) is higher than
  that of an unchanged intact measurement (1.46), and the phase of the scattered wave remains unknown.
- The metrics are new for this study. They were checked for specificity (an untrained generator scores
  about 0) but are not established in the literature.

## Reproducing

```bash
kegan prepare-data
python experiments/run_all.py --phase1-epochs 8000 --phase2-epochs 1500
kegan evaluate-v2
python experiments/make_figures.py
```

The 30 training runs took about 9 hours on one Quadro RTX 5000 (16 GB).
