import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
try:
    import pytest
except ImportError:
    pytest = None

from model.column import DistillationColumn, vle


def make_column():
    return DistillationColumn(N_trays=15, feed_stage=8, alpha=2.5,
                                tray_holdup=10.0, reboiler_holdup=100.0,
                                drum_holdup=100.0)


def test_vle_bounds():
    x = np.array([0.0, 0.5, 1.0])
    y = vle(x, alpha=2.5)
    assert np.isclose(y[0], 0.0)
    assert np.isclose(y[2], 1.0)
    assert y[1] > x[1]  # light key enriches in the vapor


def test_steady_state_mass_balance_closes():
    col = make_column()
    F, zF, L, V = 100.0, 0.5, 150.0, 200.0
    x_ss = col.run_to_steady_state(F, zF, L, V, t_max=800)

    D = V - L
    B = (L + F) - V
    lhs = F * zF
    rhs = D * x_ss[-1] + B * x_ss[0]
    assert abs(lhs - rhs) < 1e-3


def test_steady_state_is_actually_steady():
    col = make_column()
    F, zF, L, V = 100.0, 0.5, 150.0, 200.0
    x_ss = col.run_to_steady_state(F, zF, L, V, t_max=800)
    dxdt = col.rhs(0, x_ss, F, zF, L, V)
    assert np.max(np.abs(dxdt)) < 1e-6


def test_composition_profile_is_monotonic():
    """Light-key fraction should increase monotonically bottom to top."""
    col = make_column()
    x_ss = col.run_to_steady_state(100.0, 0.5, 150.0, 200.0, t_max=800)
    diffs = np.diff(x_ss)
    assert np.all(diffs >= -1e-9)


def test_higher_reflux_improves_distillate_purity():
    col = make_column()
    F, zF, V = 100.0, 0.5, 200.0

    x_low_reflux = col.run_to_steady_state(F, zF, L=120.0, V=V, t_max=800)
    x_high_reflux = col.run_to_steady_state(F, zF, L=170.0, V=V, t_max=800)

    assert x_high_reflux[-1] > x_low_reflux[-1]


def test_feed_stage_out_of_range_raises():
    if pytest is not None:
        with pytest.raises(AssertionError):
            DistillationColumn(N_trays=10, feed_stage=15)
    else:
        try:
            DistillationColumn(N_trays=10, feed_stage=15)
            raise RuntimeError("expected AssertionError was not raised")
        except AssertionError:
            pass


if __name__ == "__main__":
    # allow running without pytest installed
    import traceback
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS: {t.__name__}")
            passed += 1
        except Exception:
            print(f"FAIL: {t.__name__}")
            traceback.print_exc()
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
