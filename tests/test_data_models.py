import numpy as np
import pytest
import torch

from kegan import data as Dm
from kegan.models import Discriminator, Generator, discriminator_state_from_keras, generator_state_from_keras, make_input


def test_block_mean_keeps_partial_block():
    x = np.arange(10, dtype=float)[:, None]
    np.testing.assert_allclose(Dm.block_mean(x, 4)[:, 0], [1.5, 5.5, 8.5])


def test_preprocess_raw_layout():
    rng = np.random.default_rng(1)
    raw = rng.standard_normal((66 * Dm.RAW_SAMPLES, 2))
    out = Dm.preprocess_raw(raw)
    assert out.shape == (2, Dm.N_SAMPLES, 36)
    # path T1 -> T7 is raw pair 5
    ref = Dm.block_mean(raw[5 * Dm.RAW_SAMPLES:6 * Dm.RAW_SAMPLES], 29)[10:-10]
    np.testing.assert_allclose(out[:, :, 0].T, ref)


def test_rebinning_is_accurate_for_band_limited_signals():
    t = np.arange(Dm.RAW_SAMPLES) / Dm.RAW_FS
    raw = np.stack([np.sin(2 * np.pi * 40e3 * t + ph) * np.exp(-((t - 6e-4) / 2e-4) ** 2) for ph in (0, 1)], 1)
    x636 = Dm.block_mean(raw, 20)[10:-10]
    exact = Dm.block_mean(raw, 29)[10:-10]
    approx = Dm.rebin_636_to_432(x636)
    assert approx.shape == exact.shape == (432, 2)
    assert np.sqrt(np.mean((approx - exact) ** 2)) < 0.015 * np.sqrt(np.mean(exact ** 2))   # cubic: ~1 %


def test_model_shapes_and_input_layout():
    g, d = Generator().eval(), Discriminator().eval()
    z = make_input(np.zeros((3, 432)), np.ones((3, 36)))
    assert torch.all(z[:, -36:] == 1) and torch.all(z[:, :-36] == 0)
    x = g(z)
    assert x.shape == (3, 432, 36) and x.abs().max() <= 1
    p = d(x)
    assert p.shape == (3, 1) and ((p > 0) & (p < 1)).all()


def _random_keras_weights(rng):
    gen = {"0/kernel": rng.standard_normal((432, 6144))}
    for i, n in [(1, 6144), (3, 128), (5, 64), (7, 64)]:
        gen.update({f"{i}/gamma": rng.random(n) + 0.5, f"{i}/beta": rng.standard_normal(n),
                    f"{i}/moving_mean": rng.standard_normal(n), f"{i}/moving_variance": rng.random(n) + 0.5})
    gen.update({"2/kernel": rng.standard_normal((16, 4, 128, 256)), "4/kernel": rng.standard_normal((16, 4, 64, 128)),
                "6/kernel": rng.standard_normal((16, 4, 64, 64)), "8/kernel": rng.standard_normal((16, 4, 1, 64))})
    disc = {"0/kernel": rng.standard_normal((5, 5, 1, 64)), "0/bias": rng.standard_normal(64),
            "1/kernel": rng.standard_normal((5, 5, 64, 128)), "1/bias": rng.standard_normal(128),
            "2/kernel": rng.standard_normal((5, 5, 128, 128)), "2/bias": rng.standard_normal(128),
            "3/kernel": rng.standard_normal((13824, 1)), "3/bias": rng.standard_normal(1)}
    return gen, disc


def test_keras_weight_mapping_loads_strictly():
    gen, disc = _random_keras_weights(np.random.default_rng(0))
    g, d = Generator(), Discriminator()
    res = g.load_state_dict(generator_state_from_keras(gen), strict=False)
    assert all(k.endswith("num_batches_tracked") for k in res.missing_keys) and not res.unexpected_keys
    d.load_state_dict(discriminator_state_from_keras(disc))
    assert torch.allclose(g.fc.weight, torch.as_tensor(gen["0/kernel"].T, dtype=torch.float32))


@pytest.mark.data
def test_cached_data_shapes():
    d = Dm.load_ogw40()
    assert d.healthy.shape == (60, 432, 36) and d.damaged.shape == (28, 432, 36)
    rb_err = np.mean((d.healthy - d.healthy_rebinned) ** 2)
    bb = np.mean((d.healthy[0] - d.healthy[1:]) ** 2)
    assert rb_err < 0.03 * bb   # re-binning error (~1.4 %) well below measurement-to-measurement variability
