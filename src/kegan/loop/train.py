"""Training of KE-GAN v2 on intact-state signals only.

One stage, no pretraining. For an intact signal x and a request c (a damage position, or "intact" for a
quarter of the batch) the generator gives y = G(x, c). Generator losses:

- condition on the change clip(y) - x, either "matched" (matched-filter energy share in a window around the
  calibrated time of flight, share before it, log energy against the spreading prior) or "packet" (the
  change must be the direct-wave packet of the path at the time of flight, see kegan.loop.packet);
- change penalty: L1 between y and x for damage requests; identity loss for intact requests;
- range penalty on values outside the range of the training data;
- cycle ("loop" variant): x_back = G(clip(y) + noise, intact) must equal x;
- path ("loop"): G(clip(y) + noise, b) must equal G(x, b) for a second random position b (direct pass
  without gradient);
- adversarial: the discriminator compares real intact signals with x_back, and with y for intact
  requests, so it never sees a damaged signal.

The noise between two generator passes has a standard deviation of loop_noise times the RMS of each
path, so the second pass cannot read detail stored in y below that level. L1 and RMS values are in units
of the measurement noise (RMS difference of two intact measurements). Damaged-state data are not used.
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..geometry import ACTUATORS, DAMAGE_POSITIONS, PATHS, SENSORS
from ..models import Discriminator
from ..v2.knowledge import calibrate_velocity, direct_wave_times, sample_positions, spreading_weights
from ..v2.ops import direct_wave_energy, window_energy
from .model import LoopGenerator, condition_features
from .packet import band_share, make_templates, packet_terms, place

N_TRAIN = 50
# Fixed set saved by Snapshots: held-out intact inputs (index into measurements 50..59) and requests (intact, then one
# measured damage position per group). Only the positions are used, never the damaged measurements.
SNAP_INPUTS = (0, 3, 7)
SNAP_DAMAGES = (0, 5, 9, 12, 18, 21, 26)


def forward_lobe(positions) -> np.ndarray:
    """(1 + cos theta) / 2 per path (n, 36), theta the angle between actuator -> damage and damage -> sensor."""
    p = np.atleast_2d(np.asarray(positions, float))[:, None]
    a = np.array([ACTUATORS[i - 1] for i, _ in PATHS])
    s = np.array([SENSORS[j - 7] for _, j in PATHS])
    u = (p - a) / np.linalg.norm(p - a, axis=-1, keepdims=True)
    v = (s - p) / np.linalg.norm(s - p, axis=-1, keepdims=True)
    return (1 + (u * v).sum(-1)) / 2


@dataclass
class Config:
    name: str = "loop_s0"
    variant: str = "loop"          # "loop" or "nod" (no discriminator, no second pass: the baseline)
    iters: int = 10_000
    batch: int = 16
    lr: float = 2e-4
    betas: tuple = (0.0, 0.99)
    ema: float = 0.999
    pi_id: float = 0.25            # share of intact (identity) requests
    condition: str = "matched"     # "matched" (first version) or "packet"
    kappa: float = 0.01            # scattered energy relative to the direct wave, as in the physics-anchored study
    half_width: float = 20.0       # samples, arrival window of the condition loss
    alpha: float = 1.0             # condition loss
    causal_weight: float = 1.0
    amp_weight: float = 1.0
    shape_weight: float = 1.0      # "packet": share of the change outside the template projection
    beta: float = 1.0              # identity loss
    gamma: float = 0.3             # change penalty (condinv-gan value)
    range_weight: float = 1.0
    loop_noise: float = 0.05       # channel noise / path RMS
    cyc_weight: float = 1.0
    path_weight: float = 1.0
    adv_weight: float = 0.1
    d_lr: float = 2e-4
    r1_gamma: float = 0.1
    r1_every: int = 16
    out_init_std: float = 0.0      # std of the initial weights of the generator's last layer (0: exact identity)
    seed: int = 0
    eval_every: int = 250
    n_val: int = 256
    monitor_from: int = 1500       # health checks (except identity and divergence) count from here
    stop_after_fails: int = 3
    select_from: int = 2000        # selection: lowest val_cond_loss from here, stop after `patience` evals without a new one
    patience: int = 8
    out_dir: str = "runs/loop"
    snap_every: int = 0            # save G_ema outputs for a fixed set of inputs and requests every n iterations (0: off)
    directivity: float = 0.0       # exponent n of the forward-scattering factor ((1 + cos theta) / 2)^n on the target energy
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_args(cls, args: list[str]) -> Config:
        kw = {}
        types = {f.name: f.type for f in fields(cls)}
        for a in args:
            k, v = a.split("=", 1)
            if k not in types:
                raise ValueError(f"unknown config key {k}")
            default = getattr(cls, k, None)
            kw[k] = type(default)(v) if isinstance(default, (int, float)) and not isinstance(default, bool) else v
        return cls(**kw)


class Setup:
    """Normalisation and knowledge, all computed from the 50 training intact measurements."""

    def __init__(self, intact: np.ndarray, cfg: Config):
        tr = intact[:N_TRAIN].astype(float)
        self.scale = float(tr.std())
        trn = tr / self.scale
        pair = [np.mean((trn[i] - trn[j]) ** 2) for i in range(N_TRAIN) for j in range(i + 1, N_TRAIN)]
        self.noise_unit = float(np.sqrt(np.mean(pair)))
        self.clip = float(np.abs(trn).max() * 1.05)
        self.path_rms = trn.std((0, 1))                             # (36,)
        self.velocity = calibrate_velocity(tr)
        _, direct = direct_wave_times(tr)
        self.e_direct = direct_wave_energy(trn.mean(0), direct, cfg.half_width)
        self.kappa = cfg.kappa
        self.directivity = cfg.directivity
        tp = make_templates(trn.mean(0), direct)
        self.e_packet = float((tp["packets"].astype(float) ** 2).sum(1).mean())
        self.packets, self.offset = torch.as_tensor(tp["packets"]), torch.as_tensor(tp["offset"])

    def to(self, device) -> Setup:
        self.packets, self.offset = self.packets.to(device), self.offset.to(device)
        return self

    def weights(self, positions):
        w = spreading_weights(positions)
        return w * forward_lobe(positions) ** self.directivity if self.directivity else w

    def packet_target(self, positions):
        return self.kappa * self.e_packet * self.weights(positions)

    def tof(self, positions):
        return self.velocity.tof(positions)

    def target_energy(self, positions):
        return self.kappa * self.e_direct * self.weights(positions)

    def state(self) -> dict:
        return {"scale": self.scale, "noise_unit": self.noise_unit, "clip": self.clip,
                "path_rms": self.path_rms.tolist(), "e_direct": self.e_direct,
                "e_packet": self.e_packet, "directivity": self.directivity, "velocity": {"t0": self.velocity.t0, "coef": self.velocity.coef.tolist()}}


class Requests:
    """A batch of conditions on the device: features (B, 36, 6), tof and target energy (B, 36), damaged flag (B,)."""

    def __init__(self, setup: Setup, positions: np.ndarray, damaged: np.ndarray, device):
        t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)
        tof = setup.tof(positions)
        self.positions = positions
        self.feats = t(condition_features(positions, tof, damaged))
        self.tof, self.target = t(tof), t(setup.target_energy(positions))
        self.packet_target = t(setup.packet_target(positions))
        self.damaged = torch.as_tensor(damaged, device=device)


def intact_feats(feats: torch.Tensor) -> torch.Tensor:
    """Features of the intact request for the same paths."""
    out = torch.zeros_like(feats)
    out[..., -1] = feats[..., -1]
    return out


def noisy_channel(y: torch.Tensor, clip: float, sigma: torch.Tensor | float, gen=None) -> torch.Tensor:
    """Clip to [-clip, clip] and add Gaussian noise with standard deviation sigma (scalar or (C,))."""
    y = y.clamp(-clip, clip)
    if torch.is_tensor(sigma) or sigma > 0:
        y = y + sigma * torch.randn(y.shape, generator=gen, device=y.device)
    return y


def condition_terms(d: torch.Tensor, tof: torch.Tensor, target: torch.Tensor, half_width: float,
                    eps: float = 1e-12) -> dict[str, torch.Tensor]:
    """Per-sample terms (B,) of the matched-filter condition on a change d (B, T, C): time (1 - energy share in
    the window), causal (share before it) and amp (squared log ratio of window energy to the target)."""
    e_win, e_pre, e_tot = window_energy(d, tof, half_width)
    return {"time": (1 - e_win / (e_tot + eps)).mean(1), "causal": (e_pre / (e_tot + eps)).mean(1),
            "amp": ((torch.log(e_win + eps) - torch.log(target + eps)) ** 2).mean(1)}


def condition_loss(d, req: Requests, cfg: Config, setup: Setup) -> torch.Tensor:
    """Per-sample condition loss (B,) on the whole signal."""
    if cfg.condition == "packet":
        t = packet_terms(d, place(setup.packets, setup.offset, req.tof, d.shape[1]), req.packet_target)
        return cfg.shape_weight * t["shape"] + cfg.amp_weight * t["amp"]
    if cfg.condition != "matched":
        raise ValueError(cfg.condition)
    t = condition_terms(d, req.tof, req.target, cfg.half_width)
    return t["time"] + cfg.causal_weight * t["causal"] + cfg.amp_weight * t["amp"]


def _masked_mean(v: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return v[m].mean() if m.any() else v.sum() * 0


def generator_losses(G, x, req: Requests, req_b: Requests, cfg: Config, setup: Setup, sigma, D=None, gen=None):
    """Returns (total loss, logged terms, y). req_b is the second condition of the path loss."""
    u = setup.noise_unit
    y = G(x, req.feats)
    dam, ident = req.damaged, ~req.damaged
    change = (y - x).abs().mean((1, 2)) / u
    seen = y.clamp(-setup.clip, setup.clip)
    l_cond = _masked_mean(condition_loss(seen - x, req, cfg, setup), dam)
    l_id = _masked_mean(change, ident)
    l_delta = _masked_mean(change, dam)
    l_range = torch.relu(y.abs() - setup.clip).mean()
    total = cfg.alpha * l_cond + cfg.beta * l_id + cfg.gamma * l_delta + cfg.range_weight * l_range
    logs = {"cond": l_cond.item(), "id": l_id.item(), "delta": l_delta.item(), "range": l_range.item()}
    adv_in = y
    if cfg.variant == "loop":
        back = G(noisy_channel(y, setup.clip, sigma, gen), intact_feats(req.feats))
        l_cyc = _masked_mean((back - x).abs().mean((1, 2)) / u, dam)
        with torch.no_grad():
            direct = G(x, req_b.feats)
        two = G(noisy_channel(y, setup.clip, sigma, gen), req_b.feats)
        l_path = _masked_mean((two - direct).abs().mean((1, 2)) / u, dam)
        total = total + cfg.cyc_weight * l_cyc + cfg.path_weight * l_path
        logs.update(cyc=l_cyc.item(), path=l_path.item())
        adv_in = torch.where(ident[:, None, None], y, back)
    if D is not None:
        l_adv = F.softplus(-D(adv_in.clamp(-setup.clip, setup.clip), logits=True)).mean()
        total = total + cfg.adv_weight * l_adv
        logs["g_adv"] = l_adv.item()
    return total, logs, y


def discriminator_losses(G, D, x_real, x_src, req: Requests, cfg: Config, setup: Setup, sigma,
                         do_r1: bool = True, gen=None):
    """D loss: real intact signals against x_back (damage requests) or y (intact requests)."""
    with torch.no_grad():
        y = G(x_src, req.feats)
        back = G(noisy_channel(y, setup.clip, sigma, gen), intact_feats(req.feats))
        fake = torch.where(req.damaged[:, None, None], back, y).clamp(-setup.clip, setup.clip)
    do_r1 = do_r1 and cfg.r1_gamma > 0
    real = x_real.detach().requires_grad_(do_r1)
    lr, lf = D(real, logits=True), D(fake, logits=True)
    total = F.softplus(-lr).mean() + F.softplus(lf).mean()
    logs = {"d_adv": total.item(), "d_real": lr.mean().item(), "d_fake": lf.mean().item()}
    if do_r1:
        (g,) = torch.autograd.grad(lr.sum(), real, create_graph=True)
        r1 = g.pow(2).sum((1, 2)).mean()
        total = total + cfg.r1_gamma / 2 * cfg.r1_every * r1
        logs["r1"] = r1.item()
    return total, logs


def update_selection(state: dict, rec: dict, cfg: Config) -> tuple[bool, bool]:
    """Update state {"best", "best_iter", "wait"} with one evaluation record. Returns (new best, stop now)."""
    if rec["iter"] < cfg.select_from:
        return False, False
    if rec["val_cond_loss"] < state["best"]:
        state.update(best=rec["val_cond_loss"], best_iter=rec["iter"], wait=0)
        return True, False
    state["wait"] += 1
    return False, bool(cfg.patience) and state["wait"] >= cfg.patience


# Health thresholds, fixed before the first run. The identity threshold is half the measurement noise.
# The round-trip and window thresholds are guesses: the physics-anchored GANs reached a window share of
# about 0.46 and the physics model R1 0.99; a contrast of 0.1 is the smallest change counted as specific.
HEALTH = {
    "val_identity_rms": ("<=", 0.5, False),     # False: checked from the start, True: from monitor_from
    "val_window_frac": (">=", 0.6, True),
    "val_window_contrast": (">=", 0.1, True),
}
# Added after the first runs, where the change turned into a broadband spike that the matched-filter
# condition does not see; fixed before the first "packet" run. 0.9 is a guess (the 2500-iteration
# checkpoint of the first version had 0.96, the spike checkpoints 0.5).
PACKET_HEALTH = {"val_band_share": (">=", 0.9, True), "val_packet_share": (">=", 0.8, True)}
LOOP_HEALTH = {"val_rt_rms_s1": ("<=", 1.0, True)}
DIVERGENCE_LIMIT = 20.0


def health(rec: dict, cfg: Config) -> list[str]:
    """Failed checks of one evaluation record (empty: all passed)."""
    fails = [f"{k} is {v}" for k, v in rec.items() if isinstance(v, float) and not np.isfinite(v)]
    for k in ("d_real", "d_fake"):
        if k in rec and abs(rec[k]) > DIVERGENCE_LIMIT:
            fails.append(f"{k}={rec[k]:.1f} (|D logit| > {DIVERGENCE_LIMIT:g}, diverging)")
    checks = dict(HEALTH)
    if cfg.variant == "loop":
        checks.update(LOOP_HEALTH)
    if cfg.condition == "packet":
        checks.update(PACKET_HEALTH)
    for k, (op, thr, late) in checks.items():
        start = cfg.monitor_from if late else 0
        if k in rec and rec.get("iter", 0) >= start and not (rec[k] >= thr if op == ">=" else rec[k] <= thr):
            fails.append(f"{k}={rec[k]:.3f} (want {op} {thr:g})")
    return fails


def slice_requests(req: Requests, sl) -> Requests:
    out = Requests.__new__(Requests)
    out.positions = req.positions[sl]
    for k in ("feats", "tof", "target", "packet_target", "damaged"):
        setattr(out, k, getattr(req, k)[sl])
    return out


class Validation:
    """Fixed validation requests: held-out intact measurements at random positions outside the measured
    damage groups. Uses no damaged-state data."""

    def __init__(self, held: torch.Tensor, setup: Setup, cfg: Config, device):
        rng = np.random.default_rng(10_000)
        n = cfg.n_val
        self.x = held[torch.arange(n, device=device) % len(held)]
        pos = sample_positions(n, rng)
        self.req = Requests(setup, pos, np.ones(n, bool), device)
        self.other = Requests(setup, np.roll(pos, n // 2, 0), np.ones(n, bool), device)  # for contrast and path
        self.setup, self.cfg = setup, cfg

    @torch.no_grad()
    def __call__(self, G, D, sigma, seed: int = 321) -> dict:
        G.eval()
        s, cfg = self.setup, self.cfg
        u = s.noise_unit
        gen = torch.Generator(device=self.x.device).manual_seed(seed)
        rms = lambda d: (d.pow(2).mean((1, 2)).sqrt() / u)
        acc: dict[str, list] = {}
        for i in range(0, len(self.x), 64):
            sl = slice(i, i + 64)
            x, f, fo = self.x[sl], self.req.feats[sl], self.other.feats[sl]
            tof, tgt, tof_o = self.req.tof[sl], self.req.target[sl], self.other.tof[sl]
            y = G(x, f).clamp(-s.clip, s.clip)
            d = y - x
            terms = condition_terms(d, tof, tgt, cfg.half_width)
            sub = slice_requests(self.req, sl)
            pt = packet_terms(d, place(s.packets, s.offset, tof, d.shape[1]), sub.packet_target)
            ew, _, et = window_energy(d, tof, cfg.half_width)
            ewo, _, _ = window_energy(d, tof_o, cfg.half_width)
            time = torch.arange(d.shape[1], device=d.device).view(1, -1, 1)
            outside = (torch.abs(time - tof[:, None]) > cfg.half_width).to(d.dtype)
            vals = {"cond": condition_loss(d, sub, cfg, s), "band": band_share(d),
                    "pshape": pt["shape"], "pamp": pt["amp"], "pshare": pt["share"],
                    "time": terms["time"], "causal": terms["causal"], "amp": terms["amp"],
                    "logratio": (torch.log(ew + 1e-12) - torch.log(tgt + 1e-12)).mean(1),
                    "frac": (ew / (et + 1e-12)).mean(1), "frac_other": (ewo / (et + 1e-12)).mean(1),
                    "change": rms(d), "outside": rms(d * outside),
                    "identity": rms(G(x, intact_feats(f)) - x)}
            for k, sg in (("rt0", 0.0), ("rt1", 1.0), ("rt2", 2.0)):
                vals[k] = rms(G(noisy_channel(y, s.clip, sigma * sg, gen), intact_feats(f)) - x)
            vals["path"] = rms(G(noisy_channel(y, s.clip, sigma, gen), fo) - G(x, fo))
            if D is not None:
                D.eval()
                back = G(noisy_channel(y, s.clip, sigma, gen), intact_feats(f)).clamp(-s.clip, s.clip)
                vals["d_val_real"], vals["d_val_back"] = D(x, logits=True)[:, 0], D(back, logits=True)[:, 0]
                D.train()
            for k, v in vals.items():
                acc.setdefault(k, []).append(v.float())
        G.train()
        m = {k: torch.cat(v).mean().item() for k, v in acc.items()}
        out = {"val_cond_loss": m["cond"], "val_time": m["time"], "val_causal": m["causal"], "val_amp": m["amp"],
               "val_logratio": m["logratio"], "val_window_frac": m["frac"], "val_band_share": m["band"],
               "val_packet_shape": m["pshape"], "val_packet_amp": m["pamp"], "val_packet_share": m["pshare"],
               "val_window_contrast": m["frac"] - m["frac_other"], "val_change_rms": m["change"],
               "val_outside_rms": m["outside"], "val_identity_rms": m["identity"], "val_rt_rms_s0": m["rt0"],
               "val_rt_rms_s1": m["rt1"], "val_rt_rms_s2": m["rt2"], "val_path_rms": m["path"]}
        if D is not None:
            out.update(d_val_real=m["d_val_real"], d_val_back=m["d_val_back"])
        return out


class Snapshots:
    """G_ema outputs (volts, float16) for SNAP_INPUTS x (intact request + SNAP_DAMAGES), saved to run_dir/snapshots."""

    def __init__(self, held: torch.Tensor, setup: Setup, run_dir: Path, device):
        self.dir = run_dir / "snapshots"
        self.dir.mkdir(exist_ok=True)
        pos = np.vstack([np.zeros((1, 2)), DAMAGE_POSITIONS[list(SNAP_DAMAGES)]])
        req_i, inp_i = np.meshgrid(np.arange(len(pos)), np.arange(len(SNAP_INPUTS)), indexing="ij")
        req_i, inp_i = req_i.ravel(), inp_i.ravel()
        self.x = held[torch.as_tensor(np.array(SNAP_INPUTS)[inp_i], device=device)]
        self.req = Requests(setup, pos[req_i], req_i > 0, device)
        self.scale = setup.scale
        np.savez_compressed(self.dir / "inputs.npz", x=(self.x.cpu().numpy() * self.scale).astype(np.float32),
                            positions=pos[req_i], damaged=req_i > 0, tof=setup.tof(pos[req_i]),
                            input_index=np.array(SNAP_INPUTS)[inp_i] + N_TRAIN,
                            damage_index=np.r_[-1, SNAP_DAMAGES][req_i])

    @torch.no_grad()
    def __call__(self, G, it: int):
        was = G.training
        G.eval()
        y = G(self.x, self.req.feats).cpu().numpy() * self.scale
        G.train(was)
        np.savez_compressed(self.dir / f"iter_{it:05d}.npz", y=y.astype(np.float16))


def train(cfg: Config, intact: np.ndarray, device: str | None = None) -> Path:
    """Train on the intact measurements (60, 432, 36) in volts; the first 50 for training, the rest for validation."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(cfg.seed)
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup = Setup(intact, cfg).to(dev)
    (run_dir / "config.json").write_text(json.dumps({"config": asdict(cfg), "setup": setup.state()}, indent=1))
    xs = torch.as_tensor(intact.astype(np.float32) / setup.scale, device=dev)
    train_x, held = xs[:N_TRAIN], xs[N_TRAIN:]
    sigma = torch.as_tensor(cfg.loop_noise * setup.path_rms, dtype=torch.float32, device=dev)
    val = Validation(held, setup, cfg, dev)

    G = LoopGenerator(out_init_std=cfg.out_init_std).to(dev)
    G_ema = copy.deepcopy(G).eval().requires_grad_(False)
    snaps = Snapshots(held, setup, run_dir, dev) if cfg.snap_every else None
    if snaps:
        snaps(G_ema, 0)
    opt = torch.optim.Adam(G.parameters(), lr=cfg.lr, betas=cfg.betas)
    D = opt_d = None
    if cfg.variant == "loop":
        D = Discriminator().to(dev)
        opt_d = torch.optim.Adam(D.parameters(), lr=cfg.d_lr, betas=cfg.betas)
    elif cfg.variant != "nod":
        raise ValueError(cfg.variant)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)

    sel = {"best": float("inf"), "best_iter": None, "wait": 0}
    log = open(run_dir / "log.jsonl", "w")
    t0, n_fail, acc = time.time(), 0, {}
    for it in range(1, cfg.iters + 1):
        x = train_x[torch.as_tensor(rng.integers(N_TRAIN, size=cfg.batch), device=dev)]
        req = Requests(setup, sample_positions(cfg.batch, rng), rng.random(cfg.batch) >= cfg.pi_id, dev)
        req_b = Requests(setup, sample_positions(cfg.batch, rng), np.ones(cfg.batch, bool), dev)
        logs = {}
        if D is not None:
            xr = train_x[torch.as_tensor(rng.integers(N_TRAIN, size=cfg.batch), device=dev)]
            d_loss, logs = discriminator_losses(G, D, xr, x, req, cfg, setup, sigma,
                                                do_r1=(it - 1) % cfg.r1_every == 0, gen=gen)
            opt_d.zero_grad(set_to_none=True)
            d_loss.backward()
            opt_d.step()
            D.requires_grad_(False)
        loss, g_logs, _ = generator_losses(G, x, req, req_b, cfg, setup, sigma, D, gen)
        if D is not None:
            D.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, p in zip(G_ema.parameters(), G.parameters()):
                pe.lerp_(p, 1 - cfg.ema)
        for k, v in {**logs, **g_logs}.items():
            acc.setdefault(k, []).append(v)
        if it % cfg.eval_every == 0 or it == cfg.iters:
            rec = {"iter": it, "sec": round(time.time() - t0, 1), **{k: float(np.mean(v)) for k, v in acc.items()},
                   **val(G_ema, D, sigma)}
            acc = {}
            if snaps and (it % cfg.snap_every == 0 or it == cfg.iters):
                snaps(G_ema, it)
            fails = health(rec, cfg)
            new_best, select_stop = update_selection(sel, rec, cfg)
            rec["selected_iter"] = sel["best_iter"]
            counted = it >= cfg.monitor_from or any("diverging" in f or " is " in f for f in fails)
            n_fail = n_fail + 1 if fails and counted else 0
            rec["health"] = fails
            log.write(json.dumps(rec) + "\n")
            log.flush()
            tag = "OK" if not fails else ("FAIL" if counted else "not yet passing")
            print(f"[{it}] {rec['sec']:.0f}s cond {rec['val_cond_loss']:.3f} frac {rec['val_window_frac']:.2f} "
                  f"contrast {rec['val_window_contrast']:.2f} logratio {rec['val_logratio']:.2f} "
                  f"id {rec['val_identity_rms']:.2f} rt1 {rec['val_rt_rms_s1']:.2f} out {rec['val_outside_rms']:.2f} "
                  f"band {rec['val_band_share']:.2f} pshare {rec['val_packet_share']:.2f} pamp {rec['val_packet_amp']:.2f} "
                  f"health {tag}" + (": " + "; ".join(fails) if fails else ""), flush=True)
            snap = {"G": G.state_dict(), "G_ema": G_ema.state_dict(), "iter": it, "config": asdict(cfg),
                    "setup": setup.state()}
            if D is not None:
                snap["D"] = D.state_dict()
            torch.save(snap, run_dir / "last.pt")
            if new_best:
                torch.save({**snap, "val_cond_loss": sel["best"]}, run_dir / "best.pt")
            if select_stop:
                msg = (f"selection stop at iteration {it}: no lower val_cond_loss for {cfg.patience} evaluations; "
                       f"best.pt is iteration {sel['best_iter']}")
                print(msg, flush=True)
                (run_dir / "selection.txt").write_text(msg + "\n")
                break
            if cfg.stop_after_fails and n_fail >= cfg.stop_after_fails:
                msg = f"stopped at iteration {it}: {n_fail} failing evaluations in a row"
                (run_dir / "stopped.txt").write_text("\n".join([msg, *fails]) + "\n")
                print(msg, flush=True)
                break
    log.close()
    return run_dir


def load(run_dir, which: str = "best.pt", device: str = "cpu"):
    """(G_ema, checkpoint dict) of a run."""
    ck = torch.load(Path(run_dir) / which, map_location=device, weights_only=False)
    G = LoopGenerator().to(device)
    G.load_state_dict(ck["G_ema"])
    return G.eval(), ck
