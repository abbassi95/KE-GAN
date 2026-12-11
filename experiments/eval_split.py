"""Evaluate KE-GAN v2 runs on a fixed split of the damage groups: choices on dev groups (1, 5), results on test groups
(0, 2, 3, 4, 6). Full band and 15-80 kHz. Runs are grouped by name without _s<k>; differences to the baseline group are
paired by damage and bootstrapped over the groups of the split.

    python experiments/eval_split.py runs/overnight/A0_base_nod_s0 ... --baseline A0_base_nod --out results/overnight/eval

Writes scores.json (per damage, per run), summary.md, registry.jsonl (one line per run: config, seed, selected
checkpoint, health, metrics) and generated.npz (generated signals at the 28 positions, float16).
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from kegan.data import OGWData, load_ogw40
from kegan.geometry import DAMAGE_POSITIONS
from kegan.legacy import load_pretrained
from kegan.loop.packet import bandpass
from kegan.v2.evaluate import GROUPS, N_TRAIN, generate_published, references, repeatability, score
from kegan.v2.knowledge import calibrate_velocity

from eval_loop import band_share, generate_loop

SPLITS = {"dev": [1, 5], "test": [0, 2, 3, 4, 6]}
KEYS = ("env_contrast", "spatial_contrast", "env_corr", "spatial", "nmse")


def boot(v, groups, n_boot=5000, seed=0):
    v = np.atleast_2d(v)
    rng = np.random.default_rng(seed)
    cols = [np.where(GROUPS == g)[0] for g in groups]
    m = np.empty(n_boot)
    for i in range(n_boot):
        c = np.concatenate([cols[j] for j in rng.integers(len(groups), size=len(groups))])
        r = rng.integers(len(v), size=len(v))
        m[i] = v[np.ix_(r, c)].mean()
    return float(v[:, np.concatenate(cols)].mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def run_info(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "config.json").read_text())["config"]
    log = [json.loads(l) for l in (run_dir / "log.jsonl").read_text().splitlines() if l.strip()]
    status = "completed"
    for f, s in (("stopped.txt", "stopped by health checks"), ("selection.txt", "selection stop")):
        if (run_dir / f).exists():
            status = s + ": " + (run_dir / f).read_text().splitlines()[0]
    last = log[-1] if log else {}
    return {"name": run_dir.name, "seed": cfg["seed"], "config": cfg, "status": status,
            "last_iter": last.get("iter"), "selected_iter": last.get("selected_iter"),
            "health_last": last.get("health"), "best_ckpt": str(run_dir / "best.pt"),
            "snapshots": str(run_dir / "snapshots"),
            "val_last": {k: last.get(k) for k in ("val_cond_loss", "val_band_share", "val_packet_share", "val_packet_amp",
                                                  "val_identity_rms", "val_rt_rms_s1")}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--baseline", default="A0_base_nod")
    ap.add_argument("--out", default="results/overnight/eval")
    ap.add_argument("--refs", action="store_true", help="also score R1, published TOF and the no-change reference")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_ogw40()
    H = data.healthy.astype(float)
    held = H[N_TRAIN:]
    wt = calibrate_velocity(H[:N_TRAIN]).tof(DAMAGE_POSITIONS)
    bp = lambda v: bandpass(v).astype(np.float32)
    band = OGWData(bp(data.healthy), bp(data.damaged), bp(data.healthy_rebinned))

    prev = json.loads((out / "scores.json").read_text()) if (out / "scores.json").exists() else {}
    gens, infos = {}, []
    for r in a.runs:
        rd = Path(r)
        info = run_info(rd)
        if not (rd / "best.pt").exists():
            info["note"] = "no best.pt (stopped before selection started); scored last.pt"
        x, it = generate_loop(rd, held, "best.pt" if (rd / "best.pt").exists() else "last.pt")
        info["scored_iter"] = it
        info["band_share_20_60kHz"] = band_share(x, held[None])
        gens[rd.name] = x
        infos.append(info)
    if a.refs:
        refs = references(data, len(held))
        gens["R1 physics model"] = refs["R1 physics model"]
        gens["R0 no change"] = refs["R0 no change"]
        g_tof, _ = load_pretrained("tof")
        gens["V0 published TOF"] = generate_published(g_tof.eval(), len(held))
    for k, x in gens.items():
        prev[k] = {"full": {m: v.tolist() for m, v in score(x, data, wt).items()},
                   "band": {m: v.tolist() for m, v in score(bp(x), band, wt).items()}}
        print("scored", k, flush=True)
    if "noise limit" not in prev:
        prev["noise limit"] = {"full": {m: v.tolist() for m, v in repeatability(data).items()},
                               "band": {m: v.tolist() for m, v in repeatability(band).items()}}
    (out / "scores.json").write_text(json.dumps(prev))
    with open(out / "registry.jsonl", "a") as f:
        for info in infos:
            sc = prev[info["name"]]
            info["metrics_test"] = {b: {k: boot(np.array(sc[b][k]), SPLITS["test"])[0] for k in KEYS} for b in ("band", "full")}
            info["metrics_dev"] = {b: {k: boot(np.array(sc[b][k]), SPLITS["dev"])[0] for k in KEYS} for b in ("band", "full")}
            f.write(json.dumps(info) + "\n")
    gen_path = out / "generated.npz"
    old = dict(np.load(gen_path)) if gen_path.exists() else {}
    old.update({k.replace(" ", "_"): v.astype(np.float16) for k, v in gens.items()})
    np.savez_compressed(gen_path, **old)
    write_summary(prev, a.baseline, out)


def write_summary(sc: dict, baseline: str, out: Path):
    groups = {}
    for k in sc:
        groups.setdefault(re.sub(r"_s\d+$", "", k), []).append(k)
    lines = []
    for split, gsel in SPLITS.items():
        for b in ("band", "full"):
            lines += [f"\n## {split} groups {gsel}, {'15-80 kHz' if b == 'band' else 'full band'}", "",
                      "| method | runs | " + " | ".join(KEYS) + f" | env_contrast - {baseline} | spatial_contrast - {baseline} |",
                      "|---|---|" + "---|" * (len(KEYS) + 2)]
            for g, names in groups.items():
                cells = []
                for k in KEYS:
                    if k not in sc[names[0]][b]:
                        cells.append("")
                        continue
                    m, lo, hi = boot(np.array([sc[n][b][k] for n in names]), gsel)
                    cells.append(f"{m:.3f} [{lo:.2f}, {hi:.2f}]")
                diffs = []
                if baseline in groups and g != "noise limit":
                    for k in ("env_contrast", "spatial_contrast"):
                        base = np.mean([sc[n][b][k] for n in groups[baseline]], 0)
                        m, lo, hi = boot(np.array([np.array(sc[n][b][k]) - base for n in names]), gsel)
                        diffs.append(f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
                else:
                    diffs = ["", ""]
                lines.append(f"| {g} | {len(names)} | " + " | ".join(cells) + " | " + " | ".join(diffs) + " |")
    (out / "summary.md").write_text("Means with 95 % bootstrap intervals over the damage groups of the split (and runs).\n"
                                    + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
