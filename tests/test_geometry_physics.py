import numpy as np
import pytest

from kegan import geometry as G
from kegan import physics as P
from kegan.data import FS


def test_path_order_and_raw_index():
    assert G.N_PATHS == 36 and G.PATHS[0] == (1, 7) and G.PATHS[-1] == (6, 12)
    assert all(G.PATHS[G.path_index(a, s)] == (a, s) for a, s in G.PATHS)
    # indices of the 36 paths among the 66 raw pairs, as identified on the measured data
    expected = list(range(5, 11)) + list(range(15, 21)) + list(range(24, 30)) + list(range(32, 38)) \
        + list(range(39, 45)) + list(range(45, 51))
    assert list(G.RAW_INDEX_OF_PATH) == expected
    assert G.path_name(35) == "T6 → T12"
    with pytest.raises(ValueError):
        G.path_index(7, 1)


def test_damage_table_layout():
    pos = G.DAMAGE_POSITIONS.reshape(7, 4, 2)
    # every group: four 10 mm disks on a 15 mm grid
    for grp in pos:
        assert np.allclose(np.ptp(grp[:, 0]), 15) and np.allclose(np.ptp(grp[:, 1]), 15)
    dev = np.linalg.norm(G.DAMAGE_POSITIONS - G.DAMAGE_POSITIONS_LEGACY, axis=1)
    assert (dev > 0).sum() == 21 and dev.max() == pytest.approx(8.6, abs=0.05)


def test_distance_to_paths():
    d = G.distance_to_paths([50, 250])           # lies on the vertical path T6 -> T12
    assert d[G.path_index(6, 12)] == pytest.approx(0.0)
    assert d.min() == pytest.approx(0.0) and (d >= 0).all()


def test_tof_condition_matches_hand_calculation():
    p = np.array([[250.0, 250.0]])
    t = P.tof_condition(p, c=1e6)
    a, s = G.ACTUATORS[0], G.SENSORS[5]
    expected = (np.linalg.norm(a - p[0]) + np.linalg.norm(p[0] - s)) / 1e6 * FS
    assert t.shape == (1, 36) and t[0, G.path_index(1, 12)] == pytest.approx(expected)


def test_one_minus_pcc():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((432, 36))
    assert np.allclose(P.one_minus_pcc(x, x), 0, atol=1e-12)
    assert np.allclose(P.one_minus_pcc(-2 * x + 3, x), 0, atol=1e-12)   # |PCC| ignores sign and scale
    y = rng.standard_normal((432, 36))
    assert (P.one_minus_pcc(x, y) > 0.8).all()


def test_soft_argmax_and_tof_estimator_find_planted_echo():
    v = np.zeros(100); v[37] = 1.0; v[60] = 0.9
    assert P.soft_argmax_legacy(v) == pytest.approx(37, abs=0.5)
    w = P.excitation_wavelet()
    assert w.shape == (35,)
    base = np.zeros((1, 432, 36))
    x = base.copy()
    lag = 150
    x[0, lag - 17:lag + 18, :] = w[:, None]          # echo centred at `lag`
    tof = P.estimate_tof_legacy(x, base, w)
    assert np.allclose(tof, lag, atol=1.0)
