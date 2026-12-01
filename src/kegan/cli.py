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

    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")   # non-ASCII units (V²) on legacy Windows consoles
    a.func(a)


if __name__ == "__main__":
    main()
