# Evaluation of the published KE-GAN models

`kegan evaluate` (seed 0, 10 generated samples per damage position) on OGW dataset #1, 40 kHz, using the
original checkpoints loaded into PyTorch. Damaged-state measurements are used **only for evaluation**
(and, in case study 1, to compute the PCC condition, as in the paper).

## How to read the metrics

* **raw MSE**: mean squared error between generated and measured signals of the damaged plate, as in the
  paper. Damage changes the signals only slightly (the damage effect is about 1.8× the
  measurement-to-measurement variability), so this metric is dominated by the intact response that
  both signals share.
* **damage signature**: signal in the damaged state minus the mean signal in the intact state. This is
  where the damage information is.
  * *signature NMSE*: error of the generated signature relative to the measured signature energy; 1.0 is
    what you get by predicting "no change at all".
  * *signature corr.*: correlation of generated and measured signature over time, per path.
  * *energy ratio*: generated / measured signature energy (1.0 = correct magnitude).
* **spatial plausibility**: Spearman correlation, over the 36 paths, between the signature energy and the
  proximity of the damage to each path. Paths that pass close to the damage should change most.

Reference "generators" that involve no learning:

* *copy intact measurement*: an intact-state measurement used as damaged-state data;
* *intact + noise at PCC*: an intact measurement plus white noise, scaled per path to reach the PCC
  condition of case study 1;
* *physics echo (oracle amplitude)*: an intact measurement plus the excitation wavelet placed at the
  analytic time of flight, with its amplitude per path fitted to the measured signature. Because it uses the
  measurement, it is an upper bound for any model that only places an echo at the right time.

## Intact state (phase 1)

| metric | thesis | this repository |
|---|---|---|
| MSE intact vs intact (reference) | 1.85e-5 | 1.72e-5 |
| MSE intact vs generated | 2.53e-5 | 2.21e-5 |
| diversity, intact measurements (mean pairwise MSE) | – | 1.82e-5 |
| diversity, generated (mean pairwise MSE) | – | 8.47e-6 |

The generator reproduces the intact response closely. Generated samples vary about 2× less than real
measurements, a sign of partial mode collapse.

## Damaged state

| method | raw MSE (V²) | signature NMSE | signature corr. | energy ratio |
|---|---|---|---|---|
| copy intact measurement | 2.32e-05 | 1.95 | −0.00 | 0.45 |
| intact + noise at PCC | 3.18e-05 | 2.73 | +0.00 | 1.29 |
| physics echo (oracle amplitude) | 2.24e-05 | 1.88 | +0.14 | 0.50 |
| **KE-GAN PCC (case 1)** | 2.98e-05 | 2.80 | −0.04 | 0.99 |
| **KE-GAN TOF (case 2)** | 5.07e-05 | 5.32 | −0.06 | 1.88 |

Thesis values for the raw MSE: 3.67e-5 (case 1) and 1.44e-3 (case 2). The case-2 value could not be
reproduced with any of the 257 saved checkpoints of that run (range 3.2e-5 – 1.05e-4).

## Conditions

| quantity | value |
|---|---|
| PCC condition error, KE-GAN (MSE of 1 − \|PCC\|) | 5.3e-06 |
| PCC condition error, intact + noise | 1.3e-06 |
| TOF error, generated vs condition (mean abs.) | 10.7 samples (31 µs) |
| TOF error, generated vs measured (mean abs.) | 33.1 samples |
| TOF error, measured vs condition (mean abs.) | 29.4 samples |

## Does the condition steer the output?

Same noise, different condition:

| quantity | value |
|---|---|
| PCC model: output change intact → damaged condition, relative to the real damage energy | 0.007 |
| spatial plausibility, measured data | 0.40 (positive for all 28 damages) |
| spatial plausibility, KE-GAN PCC | −0.08 |
| spatial plausibility, KE-GAN TOF | 0.02 |

## Interpretation

* **Phase 1 works.** The generator learns the intact-state wave field of the plate.
* **The conditions are satisfied, but they under-determine the damage.** The PCC model meets its
  condition (5e-6), and so does a baseline that just adds noise. The TOF model places energy near the
  requested arrival time (within 11 samples), but the condition says nothing about amplitude, wave shape or
  which paths should change.
* **The generated damage signatures do not match the measured ones.** Neither model beats copying an intact
  measurement on raw MSE or on the signature metrics, and neither reproduces the spatial pattern of the
  real damage. For the PCC model, the condition changes the output by less than 1 % of the real damage
  effect.
* **The knowledge itself is imperfect.** The analytic TOF differs from the TOF measured on the real
  signals by 29 samples on average; even an oracle echo at the analytic TOF explains little of the real
  signature (corr. 0.14).

These results describe the **published checkpoints**. The original training code contains issues that
affect what the models learned (see [reproduction_notes.md](reproduction_notes.md)); retraining with these
fixed is the next milestone.
