"""Access to the original (TensorFlow/Keras) KE-GAN checkpoints of the paper.

Two ways to obtain the published models in PyTorch:

1. From the exported weight files (``weights/*.npz``, distributed as release assets): no TensorFlow
   needed, see :func:`load_pretrained`.
2. Directly from the original TF checkpoints (``pip install -e ".[legacy]"``), see
   :func:`load_from_tf_checkpoint`; :func:`export_pretrained` writes the ``.npz`` files.

Published checkpoints (folder names of the original ``training_checkpoints`` directory):

=================  =========================================  =================================================
name               checkpoint                                  content
=================  =========================================  =================================================
``pcc``            ``20230823-damaged/ckpt20230823-1``          case study 1, PCC condition (final)
``tof``            ``20240512/ckpt20240512_16.114784-257``      case study 2, TOF condition (final, phase 2)
``phase1_tof``     ``20231011/ckpt20231011-3``                  phase 1 of the TOF line (expects TOF-sized inputs)
``phase1_series``  ``20230222/ckpt20230222-<1..100>``           phase 1 training history (PCC line), for the GIF
``tof_series``     ``20240512/ckpt20240512_<loss>-<n>``         phase 2 TOF training history, for the GIF
=================  =========================================  =================================================
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

ENV_TF_CKPT = "KEGAN_TF_CHECKPOINT_DIR"
ENV_WEIGHTS = "KEGAN_WEIGHTS_DIR"
PUBLISHED = {
    "pcc": "20230823-damaged/ckpt20230823-1",
    "tof": "20240512/ckpt20240512_16.114784-257",
    "phase1_tof": "20231011/ckpt20231011-3",
}
SERIES = {"phase1_series": "20230222", "tof_series": "20240512"}


def resolve_tf_checkpoint_dir(path: str | os.PathLike | None = None) -> Path:
    if path is not None:
        return Path(path)
    if os.environ.get(ENV_TF_CKPT):
        return Path(os.environ[ENV_TF_CKPT])
    raise FileNotFoundError(f"set ${ENV_TF_CKPT} to the original 'training_checkpoints' folder")


def resolve_weights_dir(path: str | os.PathLike | None = None) -> Path:
    if path is not None:
        return Path(path)
    if os.environ.get(ENV_WEIGHTS):
        return Path(os.environ[ENV_WEIGHTS])
    return Path(__file__).resolve().parents[2] / "weights"


def read_tf_checkpoint(prefix: str | os.PathLike) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Read generator and discriminator variables of a Keras ``tf.train.Checkpoint``.

    Returns two dicts keyed ``'<layer_with_weights index>/<variable>'`` (e.g. ``'0/kernel'``).
    Requires TensorFlow; Keras itself is not needed.
    """
    import tensorflow as tf  # optional dependency

    reader = tf.train.load_checkpoint(str(prefix))
    pat = re.compile(r"^(generator|discriminator)/layer_with_weights-(\d+)/(\w+)/\.ATTRIBUTES/VARIABLE_VALUE$")
    gen, disc = {}, {}
    for name in reader.get_variable_to_shape_map():
        m = pat.match(name)
        if m:
            (gen if m[1] == "generator" else disc)[f"{m[2]}/{m[3]}"] = reader.get_tensor(name)
    if len(gen) != 21 or len(disc) != 8:
        raise ValueError(f"{prefix}: unexpected variables ({len(gen)} generator, {len(disc)} discriminator)")
    return gen, disc


def _build(gen_w, disc_w):
    from .models import Discriminator, Generator, discriminator_state_from_keras, generator_state_from_keras

    g, d = Generator(), Discriminator()
    res = g.load_state_dict(generator_state_from_keras(gen_w), strict=False)
    missing = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")]  # Keras has no such counter
    if missing or res.unexpected_keys:
        raise ValueError(f"generator weights do not match: missing {missing}, unexpected {res.unexpected_keys}")
    d.load_state_dict(discriminator_state_from_keras(disc_w))
    return g.eval(), d.eval()


def load_from_tf_checkpoint(prefix: str | os.PathLike):
    """(generator, discriminator) in eval mode, from an original TF checkpoint prefix."""
    return _build(*read_tf_checkpoint(prefix))


def export_pretrained(tf_checkpoint_dir=None, weights_dir=None, names=tuple(PUBLISHED)) -> list[Path]:
    """Write ``<weights_dir>/kegan_<name>.npz`` (generator ``g/...`` and discriminator ``d/...`` arrays)."""
    src, dst = resolve_tf_checkpoint_dir(tf_checkpoint_dir), resolve_weights_dir(weights_dir)
    dst.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        g, d = read_tf_checkpoint(src / PUBLISHED[name])
        path = dst / f"kegan_{name}.npz"
        np.savez_compressed(path, **{f"g/{k}": v for k, v in g.items()}, **{f"d/{k}": v for k, v in d.items()},
                            source=np.array(PUBLISHED[name]))
        out.append(path)
    return out


def load_pretrained(name: str, weights_dir=None):
    """(generator, discriminator) of a published model from ``kegan_<name>.npz`` (no TensorFlow needed)."""
    if name not in PUBLISHED:
        raise KeyError(f"unknown model {name!r}; choose from {sorted(PUBLISHED)}")
    z = np.load(resolve_weights_dir(weights_dir) / f"kegan_{name}.npz")
    gen = {k[2:]: z[k] for k in z.files if k.startswith("g/")}
    disc = {k[2:]: z[k] for k in z.files if k.startswith("d/")}
    return _build(gen, disc)


def iter_series(name: str, tf_checkpoint_dir=None):
    """Yield ``(save_index, condition_loss_or_None, prefix)`` of a checkpoint series in training order."""
    folder = resolve_tf_checkpoint_dir(tf_checkpoint_dir) / SERIES[name]
    items = []
    for idx in folder.glob("*.index"):
        stem = idx.name[:-len(".index")]
        n = int(re.findall(r"-(\d+)$", stem)[0])
        loss = re.findall(r"_([\d.]+)-\d+$", stem)
        items.append((n, float(loss[0]) if loss else None, folder / stem))
    yield from sorted(items)
