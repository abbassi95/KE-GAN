import importlib.util
import os
from pathlib import Path

import pytest

from kegan.data import resolve_cache_dir, resolve_data_dir

HAS_DATA = (resolve_cache_dir() / "ogw1_f40_432.npz").exists() or (resolve_data_dir() / "all_X_damaged.npy").exists()
HAS_TF = importlib.util.find_spec("tensorflow") is not None
TF_CKPT = os.environ.get("KEGAN_TF_CHECKPOINT_DIR")
HAS_LEGACY = HAS_TF and TF_CKPT is not None and Path(TF_CKPT).exists()


def pytest_collection_modifyitems(config, items):
    for item in items:
        if "data" in item.keywords and not HAS_DATA:
            item.add_marker(pytest.mark.skip(reason="OGW data not available (set KEGAN_DATA_DIR)"))
        if "legacy" in item.keywords and not HAS_LEGACY:
            item.add_marker(pytest.mark.skip(reason="needs TensorFlow and KEGAN_TF_CHECKPOINT_DIR"))
