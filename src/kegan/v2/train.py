"""Two-phase training of the variants of docs/experiment_plan.md. Uses intact-state data only."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..models import NOISE_DIM, Discriminator
from .knowledge import ConstantVelocity, calibrate_velocity, direct_wave_times, sample_positions, spreading_weights
from .models import FullGenerator, ResidualGenerator
from .ops import difargmax_tof, direct_wave_energy, matched_filter_loss

N_SAMPLES = 432


@dataclass
class Config:
    name: str
    residual: bool = True
    condition: str = "matched"     # "difargmax" (paper) or "matched"
    amplitude: str = "spreading"   # "none", "uniform" or "spreading"
    velocity: str = "calibrated"   # "constant" (published) or "calibrated"
    kappa: float = 0.01
    half_width: float = 20.0
    causal_weight: float = 1.0
    amp_weight: float = 1.0
    alpha_factor: float = 1.0
    lr: float = 1e-5
    batch_size: int = 16
    phase1_epochs: int = 1000
    phase2_epochs: int = 1500
    eval_every: int = 50
    n_train: int = 50
    n_val_positions: int = 1000
    realism_limit: float = 1.5
    d_every: int = 1               # train the discriminator only every d_every-th epoch (thesis: 3)

    @classmethod
    def load(cls, path, **overrides) -> Config:
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        d.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def validate(self):
        assert self.condition in ("difargmax", "matched")
        assert self.amplitude in ("none", "uniform", "spreading")
        assert self.velocity in ("constant", "calibrated")
        if self.condition == "difargmax" and self.amplitude != "none":
            raise ValueError("the amplitude prior requires the matched-filter condition")


class Knowledge:
    """Everything the variant knows: time of flight model and amplitude targets, all from intact data."""

    def __init__(self, cfg: Config, intact_train: np.ndarray):
        self.cfg = cfg
        self.model = calibrate_velocity(intact_train) if cfg.velocity == "calibrated" else ConstantVelocity()
        t0, direct = direct_wave_times(intact_train)
        self.intact_mean = intact_train.mean(0)
        self.e_direct = direct_wave_energy(self.intact_mean, direct, cfg.half_width)

    def tof(self, positions) -> np.ndarray:
        return self.model.tof(positions)

    def target_energy(self, positions) -> np.ndarray | None:
        if self.cfg.amplitude == "none":
            return None
        w = spreading_weights(positions) if self.cfg.amplitude == "spreading" else np.ones((len(positions), 36))
        return self.cfg.kappa * self.e_direct * w


class Trainer:
    def __init__(self, cfg: Config, intact: np.ndarray, seed: int, out_dir: str | Path, device: str | None = None):
        cfg.validate()
        self.cfg, self.seed = cfg, seed
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = True
        self.rng = np.random.default_rng(seed)
        self.train_x = intact[:cfg.n_train].astype(np.float32)
        self.held = intact[cfg.n_train:].astype(np.float32)
        self.know = Knowledge(cfg, self.train_x.astype(float))
        self.G = (ResidualGenerator() if cfg.residual else FullGenerator()).to(self.dev)
        self.D = Discriminator().to(self.dev)
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=cfg.lr)
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=cfg.lr)
        self.mean_ref = torch.as_tensor(self.train_x.mean(0), device=self.dev)
        self.alpha = 0.0
        self.history: list[dict] = []
        self.evals: list[dict] = []
        vrng = np.random.default_rng(10_000 + seed)
        self.val_pos = sample_positions(cfg.n_val_positions, vrng)
        self.val_z = vrng.standard_normal((cfg.n_val_positions, NOISE_DIM)).astype(np.float32)
        h = self.held.astype(float)
        self.bb = float(np.mean([np.mean((h[i] - h[j]) ** 2) for i in range(len(h)) for j in range(len(h)) if i != j]))

    # ------------------------------------------------------------------ helpers
    def _t(self, a):
        return torch.as_tensor(np.asarray(a, np.float32), device=self.dev)

    def _batch(self, positions, z, b):
        tof = self.know.tof(positions)
        x = self.G(self._t(z), self._t(tof / N_SAMPLES), self._t(b))
        return x, tof

    def condition_loss(self, x, b, tof, positions) -> torch.Tensor:
        d = x - (self._t(b) if self.cfg.residual else self.mean_ref)
        if self.cfg.condition == "difargmax":
            return F.mse_loss(difargmax_tof(d), self._t(tof))
        target = self.know.target_energy(positions)
        return matched_filter_loss(d, self._t(tof), None if target is None else self._t(target), self.cfg.half_width,
                                   self.cfg.causal_weight, self.cfg.amp_weight)["total"]

    # ------------------------------------------------------------------ training
    def step(self, real: np.ndarray, phase: int, train_d: bool = True) -> dict:
        n = len(real)
        pos = sample_positions(n, self.rng)
        z = self.rng.standard_normal((n, NOISE_DIM)).astype(np.float32)
        b = self.train_x[self.rng.integers(len(self.train_x), size=n)]
        real_t = self._t(real)

        x, tof = self._batch(pos, z, b)
        d_real, d_fake = self.D(real_t, logits=True), self.D(x.detach(), logits=True)
        loss_d = F.binary_cross_entropy_with_logits(d_real, torch.ones_like(d_real)) + \
            F.binary_cross_entropy_with_logits(d_fake, torch.zeros_like(d_fake))
        if train_d:
            self.opt_d.zero_grad(); loss_d.backward(); self.opt_d.step()

        d_fake = self.D(x, logits=True)
        loss_adv = F.binary_cross_entropy_with_logits(d_fake, torch.ones_like(d_fake))
        loss_cond = self.condition_loss(x, b, tof, pos)
        if phase == 2 and self.alpha == 0.0:   # alpha that equalises both terms at the start of phase 2, times the factor
            self.alpha = self.cfg.alpha_factor * float(loss_adv.detach()) / max(float(loss_cond.detach()), 1e-12)
        loss_g = loss_adv + (self.alpha * loss_cond if phase == 2 else 0.0)
        self.opt_g.zero_grad(); loss_g.backward(); self.opt_g.step()
        return {"d": loss_d.item(), "g_adv": loss_adv.item(), "cond": loss_cond.item()}

    @torch.no_grad()
    def evaluate(self, epoch: int, phase: int = 2) -> dict:
        self.G.eval()
        cond, realism = [], []
        for s in range(0, len(self.val_pos), 100):
            pos, z = self.val_pos[s:s + 100], self.val_z[s:s + 100]
            b = self.held[np.arange(s, s + len(pos)) % len(self.held)]
            x, tof = self._batch(pos, z, b)
            cond.append(float(self.condition_loss(x, b, tof, pos)) * len(pos))
            if s < 200:
                xn = x.cpu().numpy().astype(float)
                realism += [np.mean([np.mean((xi - h) ** 2) for h in self.held]) for xi in xn]
        self.G.train()
        r = {"epoch": epoch, "phase": phase, "val_condition": sum(cond) / len(self.val_pos),
             "realism": float(np.mean(realism)) / self.bb}
        self.evals.append(r)
        return r

    def _log_evals(self):
        with open(self.out / "evals.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(self.evals[-1]) + "\n")

    def save_phase1(self, path):
        torch.save({"G": self.G.state_dict(), "D": self.D.state_dict(), "opt_g": self.opt_g.state_dict(),
                    "opt_d": self.opt_d.state_dict(), "rng": self.rng.bit_generator.state,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                    "history": self.history, "evals": self.evals}, path)

    def load_phase1(self, path):
        s = torch.load(path, map_location=self.dev, weights_only=False)
        self.G.load_state_dict(s["G"]); self.D.load_state_dict(s["D"])
        self.opt_g.load_state_dict(s["opt_g"]); self.opt_d.load_state_dict(s["opt_d"])
        self.rng.bit_generator.state = s["rng"]
        torch.set_rng_state(s["torch_rng"].cpu().to(torch.uint8))
        if s.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([t.cpu().to(torch.uint8) for t in s["cuda_rng"]])
        self.history, self.evals = list(s["history"]), list(s["evals"])

    def fit(self, phase1_from=None, phase1_to=None) -> dict:
        """Train both phases. phase1_from: start phase 2 from a saved phase-1 state (identical phase 1 is shared
        between variants that differ only in phase 2); phase1_to: save the state at the end of phase 1."""
        cfg, t_start = self.cfg, time.time()
        idx = np.arange(len(self.train_x))
        total = cfg.phase1_epochs + cfg.phase2_epochs
        first = 1
        if phase1_from is not None:
            self.load_phase1(phase1_from)
            first = cfg.phase1_epochs + 1
        for epoch in range(first, total + 1):
            phase = 1 if epoch <= cfg.phase1_epochs else 2
            self.rng.shuffle(idx)
            train_d = epoch % cfg.d_every == 0
            logs = [self.step(self.train_x[idx[i:i + cfg.batch_size]], phase, train_d) for i in range(0, len(idx), cfg.batch_size)]
            self.history.append({"epoch": epoch, "phase": phase, **{k: float(np.mean([log[k] for log in logs])) for k in logs[0]}})
            if phase == 1 and (epoch % cfg.eval_every == 0 or epoch == cfg.phase1_epochs):
                self.evaluate(epoch, phase=1)          # monitoring only, never selected
                self._log_evals()
            if phase == 1 and epoch == cfg.phase1_epochs and phase1_to is not None:
                self.save_phase1(phase1_to)
            if phase == 2 and ((epoch - cfg.phase1_epochs) % cfg.eval_every == 0 or epoch == total):
                self.evaluate(epoch)
                self._log_evals()
                torch.save(self.G.state_dict(), self.out / f"G_{epoch:05d}.pt")
        sel = self.select()
        for p in self.out.glob("G_*.pt"):
            if p.name != f"G_{sel['epoch']:05d}.pt":
                p.unlink()
        (self.out / f"G_{sel['epoch']:05d}.pt").replace(self.out / "G_selected.pt")
        summary = {"config": asdict(cfg), "seed": self.seed, "alpha": self.alpha, "selected": sel,
                   "minutes": (time.time() - t_start) / 60, "evals": self.evals, "history": self.history}
        (self.out / "run.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        return summary

    def realism_limit(self) -> float:
        """realism_limit times the realism reached at the end of phase 1 (at least realism_limit itself)."""
        ph1 = [e["realism"] for e in self.evals if e["phase"] == 1]
        return self.cfg.realism_limit * max(1.0, ph1[-1] if ph1 else 1.0)

    def select(self) -> dict:
        """Lowest validation condition loss among checkpoints with realism <= limit (else the most realistic one)."""
        evals = [e for e in self.evals if e["phase"] == 2]
        ok = [e for e in evals if e["realism"] <= self.realism_limit()]
        lim = self.realism_limit()
        if ok:
            return {**min(ok, key=lambda e: e["val_condition"]), "rule": "realism ok, lowest condition loss", "realism_limit": lim}
        return {**min(evals, key=lambda e: e["realism"]), "rule": "no checkpoint met the realism limit", "realism_limit": lim}


def load_generator(run_dir: str | Path, device: str = "cpu"):
    run = json.loads((Path(run_dir) / "run.json").read_text(encoding="utf-8"))
    cfg = Config(**run["config"])
    g = ResidualGenerator() if cfg.residual else FullGenerator()
    g.load_state_dict(torch.load(Path(run_dir) / "G_selected.pt", map_location=device))
    return g.eval(), cfg, run
