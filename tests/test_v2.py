import inspect

import numpy as np
import pytest
import torch

from kegan import data as Dm
from kegan.geometry import PATHS, TRANSDUCERS
from kegan.v2 import evaluate as E
from kegan.v2 import knowledge as K
from kegan.v2 import ops as O
from kegan.v2 import train as T
from kegan.v2.models import FullGenerator, ResidualGenerator


def _packet(t, centre, f=40e3):
    dt = (t - centre) / Dm.FS
    return np.sin(2 * np.pi * f * dt) * np.exp(-(dt / 40e-6) ** 2)


def test_sample_positions_respect_exclusion_zones():
    p = K.sample_positions(5000, np.random.default_rng(0))
    assert p.shape == (5000, 2) and p.min() >= 50 and p.max() <= 450
    d = np.linalg.norm(p[:, None] - K.GROUP_CENTRES[None], axis=-1).min(1)
    assert d.min() > K.EXCLUSION_RADIUS


def test_velocity_calibration_recovers_synthetic_model():
    true = K.VelocityModel(t0=11.0, coef=np.array([0.30, 0.03, 0.01]), residual_rms=0.0)
    a = np.array([TRANSDUCERS[i - 1] for i, _ in PATHS])
    s = np.array([TRANSDUCERS[j - 1] for _, j in PATHS])
    times = true.t0 + np.linalg.norm(s - a, axis=1) * true.slowness(K._angle(a, s))
    t = np.arange(432.0)[:, None]
    x = 0.3 * _packet(t, 11.0) + _packet(t, times[None])       # crosstalk + direct wave
    fit = K.calibrate_velocity(np.repeat(x[None], 3, 0))
    assert fit.t0 == pytest.approx(11.0)
    assert fit.residual_rms < 1.0
    np.testing.assert_allclose(fit.slowness(np.radians([45, 90, 135])), true.slowness(np.radians([45, 90, 135])), rtol=0.02)


def test_matched_filter_loss_prefers_echo_at_target_and_has_gradient():
    t = np.arange(432.0)[:, None]
    target = torch.full((1, 36), 200.0, dtype=torch.float64)
    good = torch.tensor(_packet(t, np.full(36, 200.0))[None], requires_grad=True)
    bad = torch.tensor(_packet(t, np.full(36, 120.0))[None])
    lg = O.matched_filter_loss(good, target, None)
    lb = O.matched_filter_loss(bad, target, None)
    assert lg["time"] < 0.2 < lb["time"] and lb["causal"] > 0.5
    lg["total"].backward()
    assert torch.isfinite(good.grad).all() and good.grad.abs().sum() > 0


def test_echo_reaches_requested_window_energy():
    tof = np.full(36, 180.0)
    e = E.echo(tof, np.full(36, 2.5))
    ew, _, _ = O.window_energy(torch.as_tensor(e[None]), torch.as_tensor(tof[None]), 20.0)
    np.testing.assert_allclose(ew.numpy()[0], 2.5, rtol=1e-6)


def test_generators_shapes_and_residual():
    z, c, b = torch.randn(2, 432), torch.rand(2, 36), torch.randn(2, 432, 36) * 0.05
    rg, fg = ResidualGenerator().eval(), FullGenerator().eval()
    with torch.no_grad():
        x = rg(z, c, b)
        assert x.shape == (2, 432, 36)
        assert (x - b).abs().max() <= 0.1 + 1e-6          # residual bounded by RESIDUAL_SCALE
        assert fg(z, c).shape == (2, 432, 36)


def test_metrics_and_contrast_definition():
    rng = np.random.default_rng(0)
    s = rng.standard_normal((432, 36))
    m = E.sample_metrics(s, s)
    assert m["env_corr"] == pytest.approx(1.0) and m["spatial"] == pytest.approx(1.0) and m["nmse"] == pytest.approx(0.0)
    assert all(E.GROUPS[j] != E.GROUPS[0] for j in E._others(0))


def test_training_code_cannot_read_damaged_data(tmp_path):
    src = inspect.getsource(T)
    assert "damaged" not in src and "load_ogw40" not in src
    rng = np.random.default_rng(0)
    np.savez(tmp_path / "ogw1_f40_432.npz", healthy=rng.standard_normal((60, 432, 36)).astype(np.float32))
    assert Dm.load_intact40(tmp_path).shape == (60, 432, 36)   # works without any damaged-state array


def test_config_rejects_unknown_keys(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("name: x\nresidual: true\nfoo: 1\n")
    with pytest.raises(ValueError):
        T.Config.load(p)
    p.write_text("name: x\ncondition: difargmax\namplitude: spreading\n")
    with pytest.raises(ValueError):
        T.Config.load(p).validate()


def test_short_training_run(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(432.0)[:, None]
    base = 0.3 * _packet(t, 11.0) + _packet(t, np.full(36, 150.0))
    intact = (base[None] + 0.01 * rng.standard_normal((60, 432, 36))).astype(np.float32)
    cfg = T.Config(name="t", phase1_epochs=1, phase2_epochs=2, eval_every=1, n_val_positions=100)
    s = T.Trainer(cfg, intact, seed=0, out_dir=tmp_path, device="cpu").fit()
    assert (tmp_path / "G_selected.pt").exists() and (tmp_path / "run.json").exists()
    assert s["alpha"] > 0 and len([e for e in s["evals"] if e["phase"] == 2]) == 2


def test_shared_phase1_gives_same_result_as_full_run(tmp_path):
    rng = np.random.default_rng(1)
    t = np.arange(432.0)[:, None]
    base = 0.3 * _packet(t, 11.0) + _packet(t, np.full(36, 150.0))
    intact = (base[None] + 0.01 * rng.standard_normal((60, 432, 36))).astype(np.float32)
    cfg = T.Config(name="t", phase1_epochs=2, phase2_epochs=2, eval_every=5, n_val_positions=100)
    a = T.Trainer(cfg, intact, seed=3, out_dir=tmp_path / "a", device="cpu").fit(phase1_to=tmp_path / "p1.pt")
    b = T.Trainer(cfg, intact, seed=3, out_dir=tmp_path / "b", device="cpu").fit(phase1_from=tmp_path / "p1.pt")
    assert a["history"][-1] == pytest.approx(b["history"][-1], rel=1e-3)   # identical up to float reduction order
    assert [e["epoch"] for e in b["evals"] if e["phase"] == 2] == [4]  # last epoch always evaluated
