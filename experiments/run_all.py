"""Run the training budget of docs/experiment_plan.md (section 7). Resumable: finished runs are skipped.

Phase 1 is shared between variants that are identical during phase 1 (same generator type and the same
condition input; alpha = 0, so the condition loss does not enter the gradient):
  full generator, constant velocity:     V1
  residual, constant velocity:           V2, V3, V4
  residual, calibrated velocity:         V5
  full generator, calibrated velocity:   V5-noRes

Usage: python experiments/run_all.py --phase1-epochs N [--seeds 0 1 2 3 4] [--ablation-seeds ...]
"""
import argparse
import json
import shutil
from pathlib import Path

from kegan.data import load_intact40
from kegan.v2.train import Config, Trainer

VARIANTS = ["v1_paper_fixed", "v2_residual", "v3_matched", "v4_amplitude", "v5_full", "v5_nores"]
ABLATION = {"v1_paper_fixed", "v2_residual", "v3_matched", "v4_amplitude"}
FACTORS = [0.1, 1.0, 10.0, 100.0]


def phase1_key(cfg: Config) -> str:
    return f"{'res' if cfg.residual else 'full'}_{cfg.velocity}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--phase1-epochs", type=int, required=True)
    p.add_argument("--phase2-epochs", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--ablation-seeds", type=int, nargs="+", help="seeds for V1 to V4 (default: --seeds)")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--variants", nargs="+", default=VARIANTS)
    a = p.parse_args()
    root, X = Path(a.runs_dir), load_intact40()

    def cfg_for(name, factor=1.0):
        return Config.load(f"configs/{name}.yaml", phase1_epochs=a.phase1_epochs, phase2_epochs=a.phase2_epochs,
                           eval_every=a.eval_every, alpha_factor=factor)

    def phase1_state(cfg, seed):
        path = root / "_phase1" / f"{phase1_key(cfg)}_seed{seed}.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"phase 1: {phase1_key(cfg)} seed {seed}", flush=True)
            short = Config(**{**cfg.__dict__, "phase2_epochs": 1})
            Trainer(short, X, seed, root / "_phase1" / f"{phase1_key(cfg)}_seed{seed}_run").fit(phase1_to=path)
        return path

    def train(cfg, seed, out):
        if (out / "run.json").exists():
            return json.loads((out / "run.json").read_text())
        s = Trainer(cfg, X, seed, out).fit(phase1_from=phase1_state(cfg, seed))
        print(f"{cfg.name} x{cfg.alpha_factor:g} seed {seed}: alpha {s['alpha']:.3g}, selected {s['selected']}", flush=True)
        return s

    for name in a.variants:
        seeds = (a.ablation_seeds or a.seeds) if name in ABLATION else a.seeds
        choice = root / name / "alpha.json"
        if not choice.exists():   # alpha search on seed 0, unsupervised criterion
            res = [(f, train(cfg_for(name, f), 0, root / "_alpha" / f"{name}_x{f:g}")["selected"]) for f in FACTORS]
            ok = [r for r in res if r[1]["realism"] <= cfg_for(name).realism_limit]
            best = min(ok, key=lambda r: r[1]["val_condition"]) if ok else min(res, key=lambda r: r[1]["realism"])
            (root / name).mkdir(parents=True, exist_ok=True)
            choice.write_text(json.dumps({"alpha_factor": best[0], "candidates": res}, indent=1))
            shutil.copytree(root / "_alpha" / f"{name}_x{best[0]:g}", root / name / "seed0", dirs_exist_ok=True)
            print(f"{name}: alpha factor {best[0]:g}", flush=True)
        factor = json.loads(choice.read_text())["alpha_factor"]
        for seed in seeds:
            train(cfg_for(name, factor), seed, root / name / f"seed{seed}")


if __name__ == "__main__":
    main()
