# Reproduction notes: thesis, original code and this repository

This repository re-implements KE-GAN in PyTorch and loads the **original published checkpoints**
(TensorFlow/Keras, 2023–2024). While doing so, the original training script (`KEGAN.py`) was compared
with the method as described in the thesis (Chapter 6). This page lists every difference found, so
that results can be interpreted correctly. Items marked *code reading* were identified by reading the
original code; they were not re-run.

## 1. Model equivalence

The PyTorch generator and discriminator reproduce the Keras models on the published checkpoints to
within floating-point precision (`tests/test_legacy_equivalence.py`). Keras specifics that matter:
LeakyReLU slope 0.3, BatchNorm ε = 1e-3, TF "same" padding (asymmetric), NHWC flatten order.

## 2. Published checkpoints

| name | original folder | role |
|---|---|---|
| `pcc` | `20230823-damaged/ckpt20230823-1` | case study 1 (PCC condition), final |
| `tof` | `20240512/ckpt20240512_16.114784-257` | case study 2 (TOF condition), final; 257 saved steps of phase 2 |
| `phase1_tof` | `20231011/ckpt20231011-3` | phase 1 of the TOF line |
| — | `20230222/ckpt20230222-{1..100}` | phase-1 training history of the PCC line (used for the GIF) |

* `phase1_tof` only produces realistic signals when TOF-sized values (≈100–350) are fed into the 36
  condition inputs: phase 1 was trained with the condition present but α = 0.
* No training history of the PCC phase 2 was saved, so case study 1 is shown with the final model only.
* The folder name `20230823-damaged` and the thesis remark that adding measured damaged-state data to
  the training set improved the results (Section 6.2.2) suggest that this model may have seen damaged
  measurements. This could not be confirmed. Observation: on path T6 → T12 the model produces the
  damage signature of D1–D4 even when it is given an intact-state condition (correlation 0.4–0.6).

## 3. Differences between thesis and code

| aspect | thesis | original code (`KEGAN.py`) |
|---|---|---|
| learning rate | 1e-5 | 1e-4 (the class re-creates the optimisers) |
| batch size | 16 | 8 |
| intact training data | 50 of 60 measurements | all 60 |
| random damage positions in the TOF training | 72 + the 28 measured | 22 random (drawn once) + the 28 measured |
| discriminator update | every third epoch | every step |
| generator loss | L_GAN + α·L_condition | L_GAN + α·L_condition + 0.01·\|mean(G(z))\| |
| damage coordinates | Table 5.2 | 21 of 28 positions differ by 2–8.6 mm |

## 4. Implementation issues in the original training code

These affect what the published models learned. They are fixed in the re-implementation (milestone 3).

1. **Damage positions frozen at trace time** (*code reading*). The random damage indices are drawn with
   NumPy inside `@tf.function` training steps. NumPy runs once when TensorFlow traces the function, so
   the indices become constants: the generator only saw a few fixed positions instead of new random
   ones in every step.
2. **Sigmoid applied twice.** The discriminator ends with a sigmoid, but the loss is
   `BinaryCrossentropy(from_logits=True)`, which applies another sigmoid. The effective outputs are
   confined to about 0.5–0.73, weakening the adversarial gradients.
3. **Unscaled condition.** Raw TOF values (≈110–360 samples) replace 36 of the 432 standard-normal
   noise inputs.
4. **α = 10⁷.** In phase 2 the condition term dominates; the thesis reports that the discriminator
   then separates real and generated data almost perfectly.
5. **Monitoring.** The logged "FID" is the generator loss; the logged MSE compares unconditioned
   samples with random, unpaired measurements; checkpoints are selected on the training condition loss.
6. **TOF estimator.** The double power-20 normalisation (`difargmax`, Eq. 6.13) amounts to an exponent of
   about 400: gradients are close to zero except at the largest peak, and it selects the *largest*
   correlation peak, not the *first* arrival (thesis Fig. 6.21 shows this failure).

## 5. Quantities that could not be reproduced exactly

* **Excitation wavelet.** The original TOF estimator used the recorded excitation signal from the raw
  HDF5 file, which is not part of the local data. A 5-cycle Hann-windowed 40 kHz tone burst is used
  instead (`kegan.physics.excitation_wavelet`). This affects only TOF *estimates*, not the generated data.
* **Wave speed.** The published TOF model uses c = 1 220 565.58 mm/s. The original analysis code
  contains a cell that estimates c from damaged-state measurements at known positions; whether the
  published value came from there or from intact-state direct arrivals is not documented.
* **Damaged-state data** are re-binned from a 636-sample version (see [DATA.md](DATA.md)).

## 6. Reported vs reproduced numbers

See [evaluation.md](evaluation.md) for the full evaluation.

| quantity | thesis | this repository |
|---|---|---|
| MSE intact vs intact (reference) | 1.85e-5 | 1.72e-5 |
| MSE intact vs generated (intact state) | 2.53e-5 | 2.21e-5 |
| MSE generated vs measured, case 1 (PCC) | 3.67e-5 | 2.98e-5 |
| MSE generated vs measured, case 2 (TOF) | 1.44e-3 | 5.07e-5 (all 257 checkpoints: 3.2e-5 – 1.05e-4) |

The thesis value for case 2 could not be reproduced with any of the 257 saved checkpoints of the TOF run.
