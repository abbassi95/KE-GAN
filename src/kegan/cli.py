"""Command line interface: ``kegan <command> --help``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]


def _cmd_prepare_data(a):
    from .data import load_ogw40, resolve_cache_dir

    d = load_ogw40(a.data_dir, a.cache_dir, rebuild=a.rebuild)
    print(f"intact {d.healthy.shape}, damaged {d.damaged.shape} -> cached in {resolve_cache_dir(a.cache_dir)}")


def _cmd_export_weights(a):
    from .legacy import export_pretrained

    for p in export_pretrained(a.tf_checkpoints, a.weights_dir):
        print("wrote", p)


def _cmd_evaluate(a):
    from .data import load_ogw40
    from .evaluation import evaluate_published
    from .legacy import load_pretrained

    data = load_ogw40(a.data_dir, a.cache_dir)
    ev = evaluate_published(data, load_pretrained("pcc", a.weights_dir)[0], load_pretrained("tof", a.weights_dir)[0],
                            n_per=a.n_per, seed=a.seed)
    md = ev.to_markdown()
    if a.out:
        out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md + "\n", encoding="utf-8")
        out.with_suffix(".json").write_text(json.dumps(ev.__dict__, indent=1, default=float), encoding="utf-8")
    print(md)


def _cmd_generate(a):
    from .data import load_ogw40
    from .evaluation import generate
    from .legacy import load_pretrained
    from .physics import pcc_condition, tof_condition

    g = load_pretrained(a.model, a.weights_dir)[0]
    rng = np.random.default_rng(a.seed)
    if a.model == "tof":
        cond = np.repeat(tof_condition(np.array([[a.x, a.y]])), a.n, 0)
    else:
        if a.damage is None:
            raise SystemExit("--damage 1..28 is required for the PCC model (its condition comes from a measurement)")
        data = load_ogw40(a.data_dir, a.cache_dir)
        cond = pcc_condition(np.repeat(data.damaged[a.damage - 1][None], a.n, 0), data.healthy, rng)
    x = generate(g, cond, rng)
    np.save(a.out, x)
    print(f"saved {x.shape} (samples x 432 time steps x 36 paths, volts) to {a.out}")


def _cmd_make_gifs(a):
    from .data import load_ogw40
    from .viz import gifs

    data = load_ogw40(a.data_dir, a.cache_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if "pcc" in a.which:
        from .legacy import load_pretrained
        gifs.pcc_sweep_gif(load_pretrained("pcc", a.weights_dir)[0], data, out / "case1_pcc_damage_sweep.gif")
    if {"phase1", "tof"} & set(a.which):
        from .legacy import iter_series, load_from_tf_checkpoint

        def series(name):
            for idx, loss, prefix in iter_series(name, a.tf_checkpoints):
                yield idx, loss, load_from_tf_checkpoint(prefix)[0]
        if "phase1" in a.which:
            gifs.phase1_gif(series("phase1_series"), data, out / "phase1_healthy_training.gif")
        if "tof" in a.which:
            gifs.tof_training_gif(series("tof_series"), data, out / "case2_tof_training.gif")


def _train_one(cfg, seed, runs_dir):
    from .data import load_intact40
    from .v2.train import Trainer

    out = Path(runs_dir) / cfg.name / f"seed{seed}"
    s = Trainer(cfg, load_intact40(), seed, out).fit()
    print(f"{cfg.name} seed {seed}: {s['minutes']:.1f} min, alpha {s['alpha']:.3g}, selected epoch {s['selected']['epoch']} "
          f"(val condition {s['selected']['val_condition']:.4g}, realism {s['selected']['realism']:.2f})")
    return s


def _overrides(a):
    return {"phase1_epochs": a.phase1_epochs, "phase2_epochs": a.phase2_epochs, "eval_every": a.eval_every}


def _cmd_train(a):
    from .v2.train import Config

    alpha_file = Path(a.runs_dir) / Config.load(a.config).name / "alpha.json"
    factor = a.alpha_factor
    if factor is None and alpha_file.exists():
        factor = json.loads(alpha_file.read_text())["alpha_factor"]
    cfg = Config.load(a.config, alpha_factor=factor, **_overrides(a))
    for seed in a.seeds:
        _train_one(cfg, seed, a.runs_dir)


def _cmd_alpha_search(a):
    """Train seed 0 for each alpha factor and keep the factor chosen by the unsupervised selection rule."""
    import shutil

    from .v2.train import Config

    base = Config.load(a.config, **_overrides(a))
    root = Path(a.runs_dir) / base.name
    results = []
    for f in a.factors:
        cfg = Config.load(a.config, alpha_factor=f, **_overrides(a))
        s = _train_one(cfg, 0, Path(a.runs_dir) / "_alpha" / f"{base.name}_x{f:g}")
        results.append((f, s["selected"]))
    ok = [r for r in results if r[1]["realism"] <= r[1]["realism_limit"]]
    best = min(ok or results, key=lambda r: r[1]["val_condition"] if ok else r[1]["realism"])
    root.mkdir(parents=True, exist_ok=True)
    (root / "alpha.json").write_text(json.dumps({"alpha_factor": best[0], "candidates": results}, indent=1))
    src = Path(a.runs_dir) / "_alpha" / f"{base.name}_x{best[0]:g}" / base.name / "seed0"
    shutil.copytree(src, root / "seed0", dirs_exist_ok=True)
    print(f"{base.name}: alpha factor {best[0]:g} chosen; seed 0 copied to {root / 'seed0'}")


def _cmd_evaluate_v2(a):
    from .data import load_ogw40
    from .legacy import load_pretrained
    from .v2.evaluate import evaluate_all, save, to_markdown

    data = load_ogw40(a.data_dir, a.cache_dir)
    try:
        g0 = load_pretrained("tof", a.weights_dir)[0]
    except FileNotFoundError:
        g0 = None
    res = evaluate_all(a.runs_dir, data, g0, n_samples=a.n_samples, n_boot=a.n_boot)
    save(res, a.out)
    print(to_markdown(res))


def main(argv=None):
    p = argparse.ArgumentParser(prog="kegan", description="KE-GAN: knowledge-embedded GAN for guided-wave data generation")
    p.add_argument("--data-dir", help="folder with the OGW .npy files (default: $KEGAN_DATA_DIR or ./data)")
    p.add_argument("--cache-dir", help="cache folder (default: $KEGAN_CACHE_DIR or ./data/cache)")
    p.add_argument("--weights-dir", help="exported weights (default: $KEGAN_WEIGHTS_DIR or ./weights)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare-data", help="build the 432-sample 40 kHz tensors from the OGW .npy files")
    s.add_argument("--rebuild", action="store_true"); s.set_defaults(func=_cmd_prepare_data)

    s = sub.add_parser("export-weights", help="export the published TF checkpoints to weights/*.npz (needs [legacy])")
    s.add_argument("--tf-checkpoints", help="original training_checkpoints folder (or $KEGAN_TF_CHECKPOINT_DIR)")
    s.set_defaults(func=_cmd_export_weights)

    s = sub.add_parser("evaluate", help="evaluate the published models against the reference baselines")
    s.add_argument("--n-per", type=int, default=10); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=str(REPO / "results" / "evaluation.md")); s.set_defaults(func=_cmd_evaluate)

    s = sub.add_parser("generate", help="generate signals with a published model")
    s.add_argument("--model", choices=["tof", "pcc"], default="tof")
    s.add_argument("--x", type=float, default=50.0, help="damage x (mm), TOF model"); s.add_argument("--y", type=float, default=415.0)
    s.add_argument("--damage", type=int, help="measured damage D1..D28 providing the PCC condition")
    s.add_argument("--n", type=int, default=4); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="generated.npy"); s.set_defaults(func=_cmd_generate)

    s = sub.add_parser("make-gifs", help="render the README GIFs (phase1/tof need [legacy] and the original checkpoints)")
    s.add_argument("--which", nargs="+", choices=["phase1", "pcc", "tof"], default=["pcc"])
    s.add_argument("--tf-checkpoints"); s.add_argument("--out", default=str(REPO / "docs" / "assets"))
    s.set_defaults(func=_cmd_make_gifs)

    def train_args(s):
        s.add_argument("--config", required=True)
        s.add_argument("--runs-dir", default=str(REPO / "runs"))
        s.add_argument("--phase1-epochs", type=int); s.add_argument("--phase2-epochs", type=int)
        s.add_argument("--eval-every", type=int)

    s = sub.add_parser("train", help="train a variant of the experiment plan (intact data only)")
    train_args(s)
    s.add_argument("--seeds", type=int, nargs="+", default=[0])
    s.add_argument("--alpha-factor", type=float, help="default: the factor chosen by alpha-search, else 1")
    s.set_defaults(func=_cmd_train)

    s = sub.add_parser("alpha-search", help="choose the alpha factor of a variant without damaged data")
    train_args(s)
    s.add_argument("--factors", type=float, nargs="+", default=[0.1, 1.0, 10.0, 100.0])
    s.set_defaults(func=_cmd_alpha_search)

    s = sub.add_parser("evaluate-v2", help="evaluate trained runs, the published model and the references")
    s.add_argument("--runs-dir", default=str(REPO / "runs"))
    s.add_argument("--n-samples", type=int, default=20); s.add_argument("--n-boot", type=int, default=10_000)
    s.add_argument("--out", default=str(REPO / "results")); s.set_defaults(func=_cmd_evaluate_v2)

    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # non-ASCII units (V²) on legacy Windows consoles
    a.func(a)


if __name__ == "__main__":
    main()
