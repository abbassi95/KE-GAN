# Method: knowledge-embedded GAN (KE-GAN)

This page describes the method as published (Abbassi et al., Structural Health Monitoring 2026; thesis,
Chapters 2.3 and 6). Known differences between
the description and the original code are listed in [reproduction_notes.md](reproduction_notes.md).

## Idea

A conventional GAN can only generate data from the distribution it was trained on. In structural
health monitoring, measurements of the *damaged* structure are rarely available, while measurements of
the *intact* structure are plentiful. KE-GAN therefore:

1. **Phase 1** trains a GAN on intact-state measurements only (α = 0). The generator learns the wave
   propagation characteristics of the specific structure: modes, frequencies, path-dependent amplitudes.
2. **Phase 2** continues training with an additional term in the generator loss that rewards
   satisfying a **condition**: knowledge about how damage changes the signals. The discriminator is
   still trained on intact-state data only.

$$
\mathcal{L}_G(\hat y, c, \hat c) = \underbrace{-\frac1n \sum_{i=1}^{n} \log \hat y_i}_{\text{adversarial}}
\;+\; \alpha\, \underbrace{\frac{1}{n\,s} \sum_{i=1}^{n}\sum_{j=1}^{s} \left(c_{ij}-\hat c_{ij}\right)^2}_{\text{condition}}
$$

with discriminator outputs $\hat y_i$ for generated samples, target condition $c$ (36 values, one per
path) and the condition $\hat c$ measured on the generated sample. The target condition is also given to
the generator as input: it replaces 36 of the 432 noise values.

## Data layout

One sample is a 432 × 36 matrix: 432 time steps (40 kHz excitation, 344.8 kHz after block averaging)
of the 36 pitch-catch paths from actuators T1–T6 to sensors T7–T12 (see [DATA.md](DATA.md)).

## Architecture

| generator | output |
|---|---|
| input: 396 noise + 36 condition | 432 |
| Dense, BatchNorm, LeakyReLU | 6144 → 12 × 2 × 256 |
| ConvTranspose 128, 16×4, stride 2×2, BN, LeakyReLU | 24 × 4 × 128 |
| ConvTranspose 64, 16×4, stride 3×3, BN, LeakyReLU | 72 × 12 × 64 |
| ConvTranspose 64, 16×4, stride 3×3, BN, LeakyReLU | 216 × 36 × 64 |
| ConvTranspose 1, 16×4, stride 2×1, tanh | 432 × 36 |

| discriminator | output |
|---|---|
| Conv 64, 5×5, stride 2, LeakyReLU, Dropout 0.2 | 216 × 18 × 64 |
| Conv 128, 5×5, stride 2, LeakyReLU, Dropout 0.2 | 108 × 9 × 128 |
| Conv 128, 5×5, stride 3, LeakyReLU, Dropout 0.2 | 36 × 3 × 128 |
| Dense, sigmoid | 1 |

## Case study 1: Pearson correlation coefficient (PCC)

Condition per path: $c_j = 1 - |\mathrm{PCC}(x_j, b_j)|$ between a signal and an intact-state reference
$b$. The target values are computed **from the measured damaged-state signals**. This case study asks
whether the generator can reach a target domain at all when the knowledge is accurate; it is a
feasibility study, not damage-free generation.

## Case study 2: time of flight (TOF)

Condition per path: the time the wave needs from actuator $A$ to the damage $D$ and on to sensor $S$,

$$
\mathrm{TOF}_{A\to S} = \frac{\lVert A - D\rVert + \lVert D - S\rVert}{c_\mathrm{avg}},
$$

computed **from the damage position only**. No damaged-state measurements are needed. The underlying
assumptions (thesis Section 6.3.1): the residual signal only contains the damage effect; the scattered wave
keeps the shape of the excitation; constant wave speed (isotropic plate); damage does not change the
wave speed; the scattered wave reaches every sensor.

On generated signals, the TOF is estimated from the residual $x - b$ by cross-correlating it with the
excitation wavelet and taking a differentiable "soft" argmax (`difargmax`, a double power-20
normalisation), so that the condition loss can be back-propagated.

Training samples random damage positions: the 28 measured positions plus random positions on the plate.

## What the evaluation adds

The thesis evaluates generated data mainly with the MSE against the measured damaged-state signals.
Because damage changes the signals only slightly (the damage effect is about 1.8× the
measurement-to-measurement variability), this repository additionally compares **damage signatures**
(damaged minus mean intact signal) and includes reference "generators" that use no learning at all.
See [evaluation.md](evaluation.md).
