# KE-GAN — generating guided-wave data of a damaged structure without damaged specimens

**Knowledge-Embedded Generative Adversarial Network** for structural health monitoring: a GAN learns
guided-wave measurements of an *intact* CFRP plate, and knowledge about damage — embedded in the
generator loss — steers it towards the *damaged* state it has never seen.

[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/SHM%202026-10.1177%2F14759217251377871-orange.svg)](https://doi.org/10.1177/14759217251377871)
[![Data: OGW](https://img.shields.io/badge/data-Open%20Guided%20Waves-lightgrey.svg)](https://openguidedwaves.de)

<p align="center">
  <img src="docs/assets/case2_tof_training.gif" width="900" alt="KE-GAN learning to place the damage echo at the time of flight given as condition">
</p>

[Idea](#the-idea) · [Two kinds of knowledge](#two-kinds-of-knowledge) · [Results](#results) ·
[What we learned](#what-we-learned) · [Installation](#installation) · [Quick start](#quick-start) ·
[Reproduce](#reproduce-the-results) · [Repository](#repository-layout) · [Citation](#citation)

---

## Why

Data-driven damage assessment needs examples of damage. In practice, measurements of the damaged
structure are expensive, slow or impossible to obtain, and simulating high-frequency guided waves in
anisotropic, layered composites is costly and depends on uncertain material data. Measurements of the
**intact** structure, on the other hand, are cheap and plentiful.

## The idea

```mermaid
flowchart LR
    A["Intact-state<br/>measurements"] --> P1["<b>Phase 1</b><br/>GAN learns the structure<br/>(α = 0)"]
    P1 --> P2["<b>Phase 2</b><br/>generator loss + α · condition loss"]
    K["Knowledge about the damage<br/>(PCC or time of flight)"] --> P2
    P2 --> S["Synthetic signals of the<br/><b>damaged</b> state"]
```

The generator first learns how waves travel through *this* plate. In phase 2 the loss rewards
satisfying a condition that describes the damage, while the discriminator still only knows intact data:

$$\mathcal{L}_G = \mathcal{L}_\text{GAN} + \alpha\,\mathrm{MSE}(c, \hat c)$$

Details: [docs/method.md](docs/method.md).

## Two kinds of knowledge

| | Case study 1 — Pearson correlation (PCC) | Case study 2 — time of flight (TOF) |
|---|---|---|
| condition per path | 1 − \|PCC\| between signal and intact reference | arrival time of the wave scattered at the damage |
| obtained from | **measurements of the damaged state** | **damage position + physical assumptions** (constant wave speed, straight paths) |
| damaged-state data needed | yes — feasibility study with known knowledge | **no** |
| constrains | how much each path changes | *when* the damage echo arrives |

## Results

All results below use the **original published checkpoints**, loaded into PyTorch (outputs match the
original Keras models to within 5e-6 V, float32 precision), on OGW dataset #1 at 40 kHz.

### Phase 1 — the generator learns the intact plate

<p align="center"><img src="docs/assets/phase1_healthy_training.gif" width="900" alt="Phase 1 training: from an untrained generator to realistic intact-state signals"></p>

Trained only on the 60 intact-plate measurements, the generator goes from noise to the wave field of
this particular plate: direct arrivals, wave packets and boundary reflections on all 36 paths.

| | thesis | this repository |
|---|---|---|
| MSE between two real intact measurements | 1.85e-5 V² | 1.72e-5 V² |
| MSE between generated and real intact data | 2.53e-5 V² | 2.21e-5 V² |

Generated samples vary about half as much as real measurements (partial mode collapse).

### Case study 1 — PCC condition

<p align="center"><img src="docs/assets/case1_pcc_damage_sweep.gif" width="900" alt="PCC model for all 28 damage positions"></p>

The PCC condition is computed from the real damaged-state measurement. For each of the 28 damage
positions the GIF shows the plate, the path with the largest PCC change, the generated and measured
signals and damage signatures, and the condition on all 36 paths.

The dashed line is the *same* generator with an **intact-state** condition. It almost coincides with
the damaged-state output: in the published model the condition changes the output by less than 1 % of
the real damage effect. The condition itself is met well (MSE 5e-6), but adding white noise to an
intact measurement meets it just as well.

### Case study 2 — TOF condition

The hero GIF at the top shows phase 2 of the TOF run (257 saved checkpoints), which continues from the
trained phase-1 generator. The condition loss falls from 100 to 16 samples², and the generated signals
place energy close to the requested arrival time (within 11 samples ≈ 31 µs on average). The generated
damage signature (lower panel), however, does not follow the measured one, and the error against the real
damaged-state data stays above that of simply copying an intact measurement.

### Against simple references

Damage changes the signals only slightly, so a low error against damaged-state measurements can also be
reached without modelling the damage at all. Every result is therefore compared with references
that involve no learning, using the **damage signature** (signal in the damaged state minus the mean
intact signal):

| method | raw MSE (V²) | signature NMSE ↓ | signature corr. ↑ | spatial plausibility ↑ |
|---|---|---|---|---|
| measured damaged state | – | – | – | 0.40 |
| copy an intact measurement | 2.32e-5 | 1.95 | 0.00 | – |
| intact + noise at the PCC condition | 3.18e-5 | 2.73 | 0.00 | – |
| physics echo at analytic TOF (oracle amplitude) | 2.24e-5 | 1.88 | +0.14 | – |
| **KE-GAN, PCC condition** | 2.98e-5 | 2.80 | −0.04 | −0.08 |
| **KE-GAN, TOF condition** | 5.07e-5 | 5.32 | −0.06 | 0.02 |

*Signature NMSE 1.0 = no better than predicting "no change"; spatial plausibility = Spearman correlation
between per-path signature energy and the proximity of the damage to each path.*

Full evaluation: [docs/evaluation.md](docs/evaluation.md).

## What we learned

* **A GAN can learn the wave field of a specific structure from intact data alone** (phase 1), with an
  error close to the measurement-to-measurement variability.
* **A generator can be made to satisfy physical knowledge** — the TOF model places energy where the
  knowledge says the echo arrives.
* **Satisfying the knowledge is not the same as reproducing the damage.** Both conditions under-determine
  the damaged state: a PCC target can be met by adding noise, and a TOF fixes only *when* something arrives,
  not its amplitude, shape or which paths change. The published models do not reproduce the measured
  damage signatures.
* **Evaluate where the damage is.** Raw MSE against damaged-state data is dominated by the intact response;
  damage signatures, spatial plausibility and no-learning baselines make the evaluation decisive.
* **The knowledge limits the result.** Analytic TOFs (constant wave speed) differ from the TOFs measured on
  the real signals by about 29 samples.
* **The original training code has issues** that affect the published models (frozen random damage
  positions, a double sigmoid in the discriminator loss, unscaled conditions) — see
  [docs/reproduction_notes.md](docs/reproduction_notes.md).

### Roadmap

- [x] PyTorch re-implementation, numerically equivalent to the published Keras models
- [x] evaluation on damage signatures with no-learning baselines
- [ ] retraining of the paper method with the training issues fixed (several seeds)
- [ ] **KE-GAN v2** (extension, not part of the paper): residual generator *x = b + Δ*, smooth
      matched-filter TOF loss, amplitude and path-proximity knowledge

## Installation

```bash
git clone https://github.com/abbassi95/ke-gan.git
cd ke-gan
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # PyTorch, NumPy, SciPy, Matplotlib
pip install -e ".[legacy]"         # optional: TensorFlow, only to read the original checkpoints
```

Pretrained weights (`kegan_pcc.npz`, `kegan_tof.npz`, `kegan_phase1_tof.npz`) are distributed as
[release assets](https://github.com/abbassi95/ke-gan/releases/latest); put them in `./weights` or point `$KEGAN_WEIGHTS_DIR` to them.
The OGW measurements are not redistributed — see [docs/DATA.md](docs/DATA.md).

## Quick start

Generate signals for **any** damage position with the TOF model — no damaged data required:

```python
import numpy as np
from kegan.legacy import load_pretrained
from kegan.physics import tof_condition
from kegan.evaluation import generate

generator, _ = load_pretrained("tof")
condition = tof_condition(np.array([[120.0, 300.0]]))      # damage at (120, 300) mm -> 36 arrival times
signals = generate(generator, condition, np.random.default_rng(0))
print(signals.shape)                                        # (1, 432, 36): time steps x paths, volts
```

or from the command line: `kegan generate --model tof --x 120 --y 300 --n 8 --out signals.npy`.
A plotting example is in [examples/quickstart.py](examples/quickstart.py).

## Reproduce the results

```bash
export KEGAN_DATA_DIR=/path/to/ogw_arrays            # see docs/DATA.md
kegan prepare-data                                   # 432-sample tensors, cached once
kegan evaluate                                       # tables in results/evaluation.md
kegan make-gifs --which pcc                          # case-study-1 GIF

# training-history GIFs and weight export need the original TF checkpoints:
export KEGAN_TF_CHECKPOINT_DIR=/path/to/training_checkpoints
kegan export-weights
kegan make-gifs --which phase1 tof
pytest                                               # includes the PyTorch-vs-Keras equivalence test
```

## Repository layout

```
src/kegan/
  geometry.py     plate, transducers, 36 paths, damage positions (thesis Table 5.2)
  data.py         OGW pre-processing to 432 x 36 tensors
  physics.py      PCC and TOF conditions, TOF estimator of the original code
  models.py       generator / discriminator (PyTorch, equivalent to the original Keras models)
  legacy.py       read the original TF checkpoints, export / load published weights
  evaluation.py   metrics on damage signatures, reference baselines, full evaluation
  viz/            the GIFs of this README
docs/             method, data, evaluation, reproduction notes
tests/            unit tests + PyTorch-vs-Keras equivalence on the real checkpoints
```

How the original code differs from the thesis, and which issues were found while porting it, is
documented in [docs/reproduction_notes.md](docs/reproduction_notes.md).

## Citation

If you use this code, please cite the paper:

> A. Abbassi, N. Römgens, T. Grießmann, R. Rolfes. **Simulation of damage-induced wave propagation in
> composites using knowledge-embedded generative adversarial networks for structural health monitoring.**
> *Structural Health Monitoring* 25(6), 4397–4419, 2026. <https://doi.org/10.1177/14759217251377871>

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

The method is also described in detail in the doctoral thesis:

```bibtex
@phdthesis{abbassi2025thesis,
  author = {Abbassi, Abderrahim},
  title  = {Unsupervised damage localization in composite materials using domain adaptation and
            knowledge-embedded generative adversarial network for data generation},
  school = {Gottfried Wilhelm Leibniz Universit{\"a}t Hannover},
  year   = {2025}
}
```

Please also cite the OGW dataset: J. Moll et al., *Structural Health Monitoring* 18(5–6), 1903–1914, 2019,
[doi:10.1177/1475921718817169](https://doi.org/10.1177/1475921718817169).
Machine-readable metadata: [CITATION.cff](CITATION.cff).

## License

Code: [MIT](LICENSE). The OGW measurement data are not part of this repository and remain subject to the
terms of the Open Guided Waves project.

## Acknowledgements

Measurement data: Open Guided Waves project. The work was carried out at the Institute of Structural
Analysis (ISD), Leibniz Universität Hannover.
