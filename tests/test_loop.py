import numpy as np
import pytest
import torch
from torch import nn

from kegan.loop.model import LoopGenerator, condition_features
from kegan.loop.train import (
    Config, condition_terms, discriminator_losses, generator_losses, health, intact_feats, noisy_channel,
    update_selection,
)
from kegan.v2.ops import WAVELET, window_energy

T, C = 432, 36


class FakeSetup:
    noise_unit = 1.0
    clip = 10.0


class FakeRequests:
    def __init__(self, damaged, tof=200.0):
        n = len(damaged)
        pos = np.tile([[250.0, 250.0]], (n, 1))
        tofs = np.full((n, C), tof)
        self.feats = torch.as_tensor(condition_features(pos, tofs, np.asarray(damaged)))
        self.tof = torch.full((n, C), tof)
        self.target = torch.ones(n, C)
        self.damaged = torch.as_tensor(damaged)


class MarkerG(nn.Module):
    """y = x + w * flag: marks every output made for a damage request."""

    def __init__(self, w=5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(w))

    def forward(self, x, feats):
        flag = feats[..., 0][:, None, :]
        marked = (x.mean((1, 2), keepdim=True) > 2.5).float()
        return x + self.w * flag - 5.0 * (1 - flag) * marked   # an intact request removes the marker


class RecordingD(nn.Module):
    def __init__(self):
        super().__init__()
        self.seen = []
        self.p = nn.Parameter(torch.zeros(()))

    def forward(self, x, logits=True):
        self.seen.append(x.detach().clone())
        return x.mean((1, 2))[:, None] * 0 + self.p


def echo(t0, amp=1.0):
    x = torch.zeros(1, T, C)
    k = len(WAVELET)
    x[0, t0 - k // 2:t0 - k // 2 + k] = amp * torch.as_tensor(WAVELET, dtype=torch.float32)[:, None]
    return x


def test_untrained_generator_is_identity():
    g = LoopGenerator()
    x = torch.randn(2, T, C)
    f = torch.as_tensor(condition_features(np.array([[100.0, 200], [300, 400]]), np.full((2, C), 150.0),
                                           np.array([True, False])))
    assert torch.equal(g(x, f), x)


def test_intact_features_keep_only_path_length():
    f = condition_features(np.array([[100.0, 200]]), np.full((1, C), 150.0), np.array([False]))
    assert np.all(f[..., :-1] == 0) and np.all(f[..., -1] > 0)
    fd = torch.as_tensor(condition_features(np.array([[100.0, 200]]), np.full((1, C), 150.0), np.array([True])))
    assert torch.equal(intact_feats(fd), torch.as_tensor(f))


def test_noisy_channel_clips_and_adds_noise():
    y = torch.full((4000, 1, 1), 5.0)
    out = noisy_channel(y, 2.0, 0.1, torch.Generator().manual_seed(0))
    assert abs(out.mean().item() - 2.0) < 0.01
    assert abs(out.std().item() - 0.1) < 0.01
    assert torch.equal(noisy_channel(y, 2.0, 0.0), torch.full_like(y, 2.0))


def test_condition_terms_echo_in_window_and_before():
    tof = torch.full((1, C), 200.0)
    target = window_energy(echo(200), tof, 20.0)[0]
    good = condition_terms(echo(200), tof, target, 20.0)
    assert good["time"].item() < 0.05 and good["causal"].item() < 0.02 and good["amp"].item() < 1e-6
    double = condition_terms(echo(200, 2.0), tof, target, 20.0)
    assert double["amp"].item() == pytest.approx(np.log(4.0) ** 2, rel=1e-4)
    early = condition_terms(echo(120), tof, target, 20.0)
    assert early["time"].item() > 0.95 and early["causal"].item() > 0.95


def test_discriminator_never_sees_damaged_outputs():
    cfg = Config(variant="loop", loop_noise=0.0)
    G, D = MarkerG(), RecordingD()
    x = torch.randn(6, T, C) * 0.1
    req, req_b = FakeRequests([True, True, True, False, False, True]), FakeRequests([True] * 6, 250.0)
    generator_losses(G, x, req, req_b, cfg, FakeSetup(), 0.0, D)
    discriminator_losses(G, D, x, x, req, cfg, FakeSetup(), 0.0, do_r1=False)
    for seen in D.seen:
        assert seen.abs().max().item() < 1.0   # the marker (+5) would be visible


def test_path_loss_direct_pass_has_no_gradient():
    cfg = Config(variant="loop", alpha=0, beta=0, gamma=0, range_weight=0, cyc_weight=0, path_weight=1,
                 adv_weight=0)
    G = MarkerG(1.0)
    x = torch.zeros(2, T, C)
    loss, logs, _ = generator_losses(G, x, FakeRequests([True, True]), FakeRequests([True, True], 250.0), cfg,
                                     FakeSetup(), 0.0, None)
    loss.backward()
    # two = x + 2w (gradient 2), direct = x + w without gradient: d|two - direct| / dw = 2
    assert G.w.grad.item() == pytest.approx(2.0)


def test_selection_rule():
    cfg = Config(select_from=1000, patience=2)
    s = {"best": float("inf"), "best_iter": None, "wait": 0}
    assert update_selection(s, {"iter": 500, "val_cond_loss": 0.1}, cfg) == (False, False)
    assert update_selection(s, {"iter": 1000, "val_cond_loss": 1.0}, cfg) == (True, False)
    assert update_selection(s, {"iter": 1500, "val_cond_loss": 0.8}, cfg) == (True, False)
    assert update_selection(s, {"iter": 2000, "val_cond_loss": 0.9}, cfg) == (False, False)
    assert update_selection(s, {"iter": 2500, "val_cond_loss": 0.85}, cfg) == (False, True)
    assert s["best_iter"] == 1500


def test_health_checks():
    cfg = Config(variant="loop")
    ok = {"iter": 3000, "val_identity_rms": 0.1, "val_window_frac": 0.8, "val_window_contrast": 0.3,
          "val_rt_rms_s1": 0.5, "d_real": 1.0, "d_fake": -1.0}
    assert health(ok, cfg) == []
    assert len(health({**ok, "val_rt_rms_s1": 2.0, "d_fake": -30.0}, cfg)) == 2
    assert health({**ok, "iter": 500, "val_window_frac": 0.1}, cfg) == []   # not counted yet
    assert health({**ok, "val_rt_rms_s1": 2.0}, Config(variant="nod")) == []
    assert health({**ok, "val_window_frac": float("nan")}, cfg)


# ---------------------------------------------------------------------------- packet condition
from kegan.loop.packet import band_share, make_templates, packet_terms, place  # noqa: E402


def _templates():
    t = np.arange(T)
    burst = np.sin(2 * np.pi * 40e3 * t / 344.8e3) * np.exp(-0.5 * ((t - 100) / 8) ** 2)
    tp = make_templates(np.repeat(burst[:, None], C, 1), np.full(C, 100.0))
    return torch.as_tensor(tp["packets"]), torch.as_tensor(tp["offset"])


def test_template_at_tof_is_fully_explained_in_any_phase():
    packets, offset = _templates()
    tof = torch.full((2, C), 220.0)
    cols = place(packets, offset, tof, T)
    d = (0.7 * cols[..., 0] - 0.4 * cols[..., 1]).permute(0, 2, 1)     # phase-rotated packet
    target = (d ** 2).sum(1)
    out = packet_terms(d, cols, target)
    assert out["shape"].max().item() < 1e-4 and out["amp"].max().item() < 1e-4


def test_spike_and_wrong_time_are_penalised():
    packets, offset = _templates()
    tof = torch.full((1, C), 220.0)
    cols = place(packets, offset, tof, T)
    spike = torch.zeros(1, T, C)
    spike[0, 220] = 1.0
    assert packet_terms(spike, cols, torch.ones(1, C))["shape"].item() > 0.7
    late = place(packets, offset, torch.full((1, C), 300.0), T)[..., 0].permute(0, 2, 1)
    assert packet_terms(late, cols, torch.ones(1, C))["shape"].item() > 0.99


def test_band_share():
    t = torch.arange(T, dtype=torch.float32)
    tone = torch.sin(2 * np.pi * 40e3 * t / 344.8e3).view(1, -1, 1).repeat(1, 1, C)
    spike = torch.zeros(1, T, C)
    spike[0, 200] = 1
    assert band_share(tone).item() > 0.95
    assert band_share(spike).item() < 0.5
