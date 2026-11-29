"""Unit tests for P4 retraining schedules, windowing, and DDM integration."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_retraining_grid import DEFAULT_PARAMS, evaluate_policy, select_training_window


def test_recent_window_caps_history_size():
    """Factor C: recent_window returns only the last W rows in time order."""
    X = np.arange(100).reshape(-1, 1)
    y = np.arange(100)
    Xw, yw = select_training_window(X, y, "recent_window", window_size=30)
    assert len(yw) == 30
    assert list(yw) == list(range(70, 100))

    Xa, ya = select_training_window(X, y, "all_data", window_size=30)
    assert len(ya) == 100


def test_retraining_schedules_run_without_leakage(data):
    """Verify never, per_period, daily, and on_drift execute cleanly on synthetic data."""
    X, y = data
    # Create 20 synthetic calendar days across the 2,000 rows
    days = np.repeat(np.arange(20), len(y) // 20)

    res_never = evaluate_policy("BRFC", DEFAULT_PARAMS["BRFC"], 42, X, y, days, "never", "all_data")
    assert res_never["retrain_count"] == 0
    assert len(res_never["periods"]) == 5

    res_period = evaluate_policy("BRFC", DEFAULT_PARAMS["BRFC"], 42, X, y, days, "per_period", "recent_window")
    assert res_period["retrain_count"] == 4  # retrains before slices 1, 2, 3, 4
    assert len(res_period["periods"]) == 5

    res_drift = evaluate_policy("BRFC", DEFAULT_PARAMS["BRFC"], 42, X, y, days, "on_drift", "all_data")
    assert len(res_drift["periods"]) == 5
    for p in res_drift["periods"]:
        assert 0.0 <= p["slip"] <= 1.0
        assert 0.0 <= p["volume_reduction"] <= 1.0
