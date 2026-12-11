# KE-GAN

Code for the paper *Simulation of damage-induced wave propagation in composites using
knowledge-embedded generative adversarial networks for structural health monitoring*
(Structural Health Monitoring, 2026).

[![Paper](https://img.shields.io/badge/DOI-10.1177%2F14759217251377871-orange.svg)](https://doi.org/10.1177/14759217251377871)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

KE-GAN generates guided wave signals of a damaged CFRP plate although it is trained on measurements
of the intact plate only. The generator is first trained as a regular GAN on intact-state data. In a
second phase, a condition describing the damage is added to the generator loss, so that the generator
moves away from the intact state towards the damaged one.

<p align="center">
  <img src="docs/assets/case2_tof_training.gif" width="880" alt="Training of the TOF-conditioned generator">
</p>

## Method

The generator loss in the second training phase is

$$\mathcal{L}_G = \mathcal{L}_\text{GAN} + \alpha \, \mathrm{MSE}(c, \hat c),$$

where $c$ is the target condition (one value per actuator-sensor path) and $\hat c$ the same quantity
computed on the generated signal. The discriminator is trained on intact-state data throughout.
Two conditions are studied in the paper:

| | Case study 1: PCC | Case study 2: TOF |
|---|---|---|
| condition | 1 - \|PCC\| between signal and intact reference | time of flight of the wave scattered at the damage |
| computed from | measured signals of the damaged plate | damage position, assuming a constant wave speed |
| needs damaged-state data | yes | no |

Case study 1 checks whether the generator can reach the damaged state when the condition is known
exactly. Case study 2 uses only geometry and the wave speed, so no measurement of the damaged plate
is needed. More details are given in [docs/method.md](docs/method.md).

## Data

The experiments use the Open Guided Waves dataset #1 (Moll et al., 2019): a 500 x 500 mm quasi-isotropic
CFRP plate with 12 PZT transducers, 60 intact-state measurements and 28 positions of a reversible damage
model. Signals at 40 kHz on the 36 paths from T1-T6 to T7-T12 are used, downsampled to 432 samples.
The data are not included in this repository; see [docs/DATA.md](docs/DATA.md).

## Installation

```bash
git clone https://github.com/abbassi95/KE-GAN.git
cd KE-GAN
pip install -e ".[dev]"
```

Reading the original TensorFlow checkpoints additionally requires `pip install -e ".[legacy]"`.
The trained models are available as [release assets](https://github.com/abbassi95/KE-GAN/releases/latest)
and are expected in `./weights` (or in the folder given by `KEGAN_WEIGHTS_DIR`).

## Usage

Generate signals for a damage at an arbitrary position with the TOF model:

```python
import numpy as np
from kegan.legacy import load_pretrained
from kegan.physics import tof_condition
from kegan.evaluation import generate

generator, _ = load_pretrained("tof")
condition = tof_condition(np.array([[120.0, 300.0]]))   # damage at x = 120 mm, y = 300 mm
signals = generate(generator, condition, np.random.default_rng(0))
print(signals.shape)                                     # (1, 432, 36)
```

The same from the command line:

```bash
kegan generate --model tof --x 120 --y 300 --n 8 --out signals.npy
```

See also [examples/quickstart.py](examples/quickstart.py).

## Results

The results below are obtained with the trained models from the paper, converted to PyTorch.
The converted models agree with the original Keras models up to 5e-6 V.

### Intact state

<p align="center"><img src="docs/assets/phase1_healthy_training.gif" width="880" alt="Training on intact-state data"></p>

After the first phase the generator reproduces the intact-state signals well:

| | paper | this code |
|---|---|---|
| MSE between two measured intact signals | 1.85e-5 | 1.72e-5 |
| MSE between generated and measured intact signals | 2.53e-5 | 2.21e-5 |

The generated samples vary about half as much as the measurements.

### Case study 1 (PCC)

<p align="center"><img src="docs/assets/case1_pcc_damage_sweep.gif" width="880" alt="PCC model for the 28 damage positions"></p>

For every damage position the animation shows the measured and generated signal of the most affected
path, the corresponding damage signature (damaged signal minus the mean intact signal) and the
condition on all paths. The dashed line is the output of the same generator for the condition of an
intact measurement. The two are almost identical, i.e. the condition has little influence on the
output of this model.

### Case study 2 (TOF)

The animation at the top shows the second training phase of the TOF model. The condition loss drops
from about 100 to 16 samples², and the generated signals contain an arrival close to the prescribed
time of flight (within 11 samples on average). The shape and amplitude of the generated damage
signature do not match the measurement.

### Comparison with simple references

Since the damage changes the signals only slightly, the generated data are also compared with
references that do not use a generator, and on the damage signature instead of the full signal:

| | MSE | NMSE signature | corr. signature |
|---|---|---|---|
| intact measurement used as damaged signal | 2.32e-5 | 1.95 | 0.00 |
| intact measurement + noise matching the PCC | 3.18e-5 | 2.73 | 0.00 |
| intact measurement + wavelet at the analytic TOF | 2.24e-5 | 1.88 | 0.14 |
| KE-GAN, PCC | 2.98e-5 | 2.80 | -0.04 |
| KE-GAN, TOF | 5.07e-5 | 5.32 | -0.06 |

Both models satisfy their condition, but neither reproduces the measured damage signatures better than
the references. The PCC condition can also be met by adding noise, and the time of flight only fixes
when the scattered wave arrives, not its amplitude or which paths are affected. Further metrics are
reported in [docs/evaluation.md](docs/evaluation.md). Differences between the paper and the original
training code that were found while porting it are listed in
[docs/reproduction_notes.md](docs/reproduction_notes.md).

## KE-GAN v2

KE-GAN v2 is a new version on this branch. One generator y = G(x, c) takes an intact measurement x and
a requested damage position c and returns the signal with the damage. It is trained on the intact
measurements only. The condition loss is a fixed rule computed from intact data: the change must be a
copy of the direct-wave packet of the path, placed at the time of flight via the damage, with an energy
from geometric spreading. The discriminator sees intact signals only, and the simulator is not used.

<p align="center">
  <img src="docs/assets/loop/method_overview.png" width="880" alt="KE-GAN v2 method">
</p>

The animation moves the requested damage over the plate. The generated change follows the time of
flight on every path.

<p align="center">
  <img src="docs/assets/loop/request_sweep.gif" width="880" alt="Generated change for a damage request moving over the plate">
</p>

In the excitation band (15-80 kHz), KE-GAN v2 reaches an envelope contrast of 0.29 and a spatial
contrast of 0.73 over the 28 measured damages, against 0.07 and 0.08 for the published TOF model. This
is the level of a physics model without learning that uses the same knowledge (0.29 and 0.73), and
about half of the noise limit (0.57 and 1.03). The results, all figures and the commands to reproduce
them are in [docs/results_loop.md](docs/results_loop.md).

A follow-up adds forward scattering to the condition: the scattered energy on a path is larger when the
path continues in the direction of the incoming wave. The animation shows which paths the generator
changes during training, for the baseline condition and with this factor, at four damages of the test
groups (no parameter was chosen on them). On the test damages the spatial contrast rises by 0.04 in band (interval -0.02 to
+0.10) and by 0.05 in the full band (+0.01 to +0.09). Other candidates (dispersion, edge reflections,
ringing) did not help, and about 40 % of the measured signature, which arrives after the first scattered
packet, is still not generated. Details are in [docs/results_conditions.md](docs/results_conditions.md).

<p align="center">
  <img src="docs/assets/loop/progression_maps.gif" width="880" alt="Per-path energy of the generated change during training, baseline and with directivity">
</p>

## Reproducing the results

```bash
export KEGAN_DATA_DIR=/path/to/ogw_arrays
kegan prepare-data
kegan evaluate
kegan make-gifs --which pcc
pytest
```

The animations of the training history and the export of the weights need the original checkpoints:

```bash
export KEGAN_TF_CHECKPOINT_DIR=/path/to/training_checkpoints
kegan export-weights
kegan make-gifs --which phase1 tof
```

## Repository structure

```
src/kegan/
    geometry.py      plate, transducers, paths and damage positions
    data.py          preprocessing of the OGW signals
    physics.py       PCC and TOF conditions
    models.py        generator and discriminator
    legacy.py        loading of the original checkpoints
    evaluation.py    metrics and reference methods
    viz/             animations
    v2/              knowledge, metrics and reference methods used by KE-GAN v2
    loop/            KE-GAN v2: generator, packet condition, training
docs/                method, data, evaluation, notes on the original code
tests/
```

## Planned

- retraining of the paper method with the issues listed in the reproduction notes fixed
- an extended version with a residual generator and additional physical conditions

## Citation

```bibtex
@article{abbassi2026kegan,
  author  = {Abbassi, Abderrahim and R{\"o}mgens, Niklas and Grie{\ss}mann, Tanja and Rolfes, Raimund},
  title   = {Simulation of damage-induced wave propagation in composites using knowledge-embedded
             generative adversarial networks for structural health monitoring},
  journal = {Structural Health Monitoring},
  volume  = {25},
  number  = {6},
  pages   = {4397--4419},
  year    = {2026},
  doi     = {10.1177/14759217251377871}
}
```

The method is also described in the doctoral thesis:

```bibtex
@phdthesis{abbassi2025thesis,
  author = {Abbassi, Abderrahim},
  title  = {Unsupervised damage localization in composite materials using domain adaptation and
            knowledge-embedded generative adversarial network for data generation},
  school = {Gottfried Wilhelm Leibniz Universit{\"a}t Hannover},
  year   = {2025}
}
```

If you use the data, please also cite Moll et al., Open Guided Waves: online platform for ultrasonic
guided wave measurements, Structural Health Monitoring 18(5-6), 2019,
[doi:10.1177/1475921718817169](https://doi.org/10.1177/1475921718817169).

## License

The code is released under the [MIT License](LICENSE). The measurement data are not part of this
repository and are subject to the terms of the Open Guided Waves project.
