"""P4 Retraining & Windowing Experiment Grid (Factors B, C, D of docs/test_plan.md).

Usage: python scripts/run_retraining_grid.py [data/dataset.csv]
Output: results/p4_retraining_grid.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ddm import detect_ddm_drift
from replicate_pfab2025 import CATEGORICAL, cv_threshold, fit, scores, split

DEFAULT_PARAMS = {
    "RFC": {
        "n_estimators": 100,
        "max_features": 0,   # "sqrt"
        "class_weight": 2,   # None (handled by RandomUnderSampler)
        "criterion": 0,      # "gini"
        "scaler_kind": 0,    # StandardScaler
        "sampling_ratio": 1.0,
    },
    "BRFC": {
        "n_estimators": 100,
        "max_features": 0,   # "sqrt"
        "class_weight": 2,   # None
        "criterion": 0,      # "gini"
        "scaler_kind": 0,    # StandardScaler
        "sampling_ratio": 1.0,
    },
}

SCHEDULES = ["never", "per_period", "weekly", "every_3_days", "daily", "on_drift"]
DATA_MODES = ["all_data", "recent_window"]
MODELS = ["RFC", "BRFC"]
RECENT_WINDOW_ROWS = 40000  # ~recent 2-3 weeks of flagged joints


def load_with_days(path: str):
    """Load X (206 one-hot inputs), y, and integer calendar day in time order."""
    df = pd.read_csv(path, index_col=0)
    ts = pd.to_datetime(df["timestamp"])
    days = (ts.dt.normalize() - ts.dt.normalize().min()).dt.days.to_numpy()
    enc = OneHotEncoder(sparse_output=False).fit(df[CATEGORICAL])
    X = np.hstack([df.drop(columns=CATEGORICAL + ["timestamp", "class"]).values, enc.transform(df[CATEGORICAL])])
    y = df["class"].values
    return X, y, days


def select_training_window(X_hist: np.ndarray, y_hist: np.ndarray, data_mode: str, window_size: int = RECENT_WINDOW_ROWS):
    """Factor C: use all historical labelled data or only the most recent window."""
    if data_mode == "recent_window" and len(y_hist) > window_size:
        return X_hist[-window_size:], y_hist[-window_size:]
    return X_hist, y_hist


def evaluate_policy(model_name: str, params: dict, seed: int, X, y, days, schedule: str, data_mode: str):
    """Evaluate one (model, schedule, data_mode) setting across the 5 chronological slices."""
    X_hp, y_hp, X_test, y_test, slices = split(X, y, seed)
    n_half = len(y) // 2
    days_second_half = days[n_half:]

    # Initial training pool (strictly prior to the 5 evaluation slices -> K3)
    X_hist = np.vstack([X_hp, X_test])
    y_hist = np.concatenate([y_hp, y_test])

    m = fit(model_name, params, seed, X_hp, y_hp)
    t = cv_threshold(model_name, params, seed, X_hp, y_hp)
    retrain_count = 0

    # Build slice boundaries in second half
    m_len = len(y) - n_half
    slice_bounds = [(int(i * 0.2 * m_len), int((i + 1) * 0.2 * m_len)) for i in range(5)]

    period_metrics = []
    for start_idx, end_idx in slice_bounds:
        X_slice = X[n_half + start_idx : n_half + end_idx]
        y_slice = y[n_half + start_idx : n_half + end_idx]
        d_slice = days_second_half[start_idx:end_idx]

        if schedule == "never":
            period_metrics.append(scores(m, t, X_slice, y_slice))

        elif schedule == "per_period":
            if start_idx > 0:
                X_tr, y_tr = select_training_window(X_hist, y_hist, data_mode)
                m = fit(model_name, params, seed, X_tr, y_tr)
                t = cv_threshold(model_name, params, seed, X_tr, y_tr)
                retrain_count += 1
            period_metrics.append(scores(m, t, X_slice, y_slice))
            X_hist = np.vstack([X_hist, X_slice])
            y_hist = np.concatenate([y_hist, y_slice])

        elif schedule in ("daily", "every_3_days", "weekly"):
            step_days = {"daily": 1, "every_3_days": 3, "weekly": 7}[schedule]
            released_all = []
            unique_days = np.unique(d_slice)
            last_retrain_day = int(unique_days[0])

            for day_val in unique_days:
                if int(day_val) - last_retrain_day >= step_days and len(y_hist) > 0:
                    X_tr, y_tr = select_training_window(X_hist, y_hist, data_mode)
                    m = fit(model_name, params, seed, X_tr, y_tr)
                    t = cv_threshold(model_name, params, seed, X_tr, y_tr)
                    retrain_count += 1
                    last_retrain_day = int(day_val)

                mask = d_slice == day_val
                X_day, y_day = X_slice[mask], y_slice[mask]
                rel_day = m.predict_proba(X_day)[:, 1] < t
                released_all.append(rel_day)
                X_hist = np.vstack([X_hist, X_day])
                y_hist = np.concatenate([y_hist, y_day])

            released_cat = np.concatenate(released_all)
            period_metrics.append({
                "slip": float(released_cat[y_slice == 1].mean()),
                "volume_reduction": float(released_cat[y_slice == 0].mean()),
            })

        elif schedule == "on_drift":
            # Evaluate in daily batches and run DDM on online prediction errors
            released_all = []
            error_buffer = []
            for day_val in np.unique(d_slice):
                mask = d_slice == day_val
                X_day, y_day = X_slice[mask], y_slice[mask]
                rel_day = m.predict_proba(X_day)[:, 1] < t
                released_all.append(rel_day)

                # Binary error stream: 1 if prediction disagrees with manual label, 0 otherwise
                preds_day = (~rel_day).astype(int)
                error_buffer.extend((preds_day != y_day).astype(int).tolist())

                X_hist = np.vstack([X_hist, X_day])
                y_hist = np.concatenate([y_hist, y_day])

                if detect_ddm_drift(error_buffer) != -1:
                    X_tr, y_tr = select_training_window(X_hist, y_hist, data_mode)
                    m = fit(model_name, params, seed, X_tr, y_tr)
                    t = cv_threshold(model_name, params, seed, X_tr, y_tr)
                    retrain_count += 1
                    error_buffer = []  # reset DDM stream after adaptation

            released_cat = np.concatenate(released_all)
            period_metrics.append({
                "slip": float(released_cat[y_slice == 1].mean()),
                "volume_reduction": float(released_cat[y_slice == 0].mean()),
            })

    return {"periods": period_metrics, "retrain_count": retrain_count}


def main(data_path: str = "data/dataset.csv"):
    X, y, days = load_with_days(data_path)

    rep_path = Path("results/replication_pfab2025.json")
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
        seeds = [int(entry["seed"]) for entry in rep["BRFC"]]
    else:
        seeds = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]

    summary = []
    # Run one-factor-at-a-time first (against BRFC + all_data baseline), plus key combinations
    configs = [
        ("BRFC", "never", "all_data"),
        ("RFC", "never", "all_data"),
        ("BRFC", "per_period", "all_data"),
        ("BRFC", "weekly", "all_data"),
        ("BRFC", "every_3_days", "all_data"),
        ("BRFC", "daily", "all_data"),
        ("BRFC", "on_drift", "all_data"),
        ("BRFC", "per_period", "recent_window"),
        ("BRFC", "on_drift", "recent_window"),
        ("RFC", "on_drift", "recent_window"),
    ]

    for model_name, schedule, data_mode in configs:
        seed_runs = []
        for s in seeds:
            res = evaluate_policy(model_name, DEFAULT_PARAMS[model_name], s, X, y, days, schedule, data_mode)
            seed_runs.append(res)

        slips = np.array([[p["slip"] * 100.0 for p in r["periods"]] for r in seed_runs])
        rels = np.array([[p["volume_reduction"] * 100.0 for p in r["periods"]] for r in seed_runs])
        retrains = [r["retrain_count"] for r in seed_runs]

        row = {
            "model": model_name,
            "retraining": schedule,
            "retraining_data": data_mode,
            "n_seeds": len(seeds),
            "missed_true_defects_pct_mean": round(float(slips.mean()), 3),
            "missed_true_defects_pct_sd": round(float(slips.std()), 3),
            "false_calls_released_pct_mean": round(float(rels.mean()), 3),
            "false_calls_released_pct_sd": round(float(rels.std()), 3),
            "per_period_missed_mean": [round(float(x), 3) for x in slips.mean(axis=0)],
            "per_period_released_mean": [round(float(x), 3) for x in rels.mean(axis=0)],
            "avg_retrain_count": round(float(np.mean(retrains)), 2),
        }
        summary.append(row)
        print(
            f"{model_name:4s} | {schedule:12s} | {data_mode:13s} | "
            f"Missed: {row['missed_true_defects_pct_mean']:5.2f}% ± {row['missed_true_defects_pct_sd']:4.2f}% | "
            f"Released: {row['false_calls_released_pct_mean']:5.2f}% ± {row['false_calls_released_pct_sd']:4.2f}% | "
            f"Retrains: {row['avg_retrain_count']}",
            flush=True,
        )

    Path("results").mkdir(exist_ok=True)
    out_file = Path("results/p4_retraining_grid.json")
    out_file.write_text(json.dumps({"seeds": seeds, "experiments": summary}, indent=2))
    print(f"Saved results to {out_file}")


if __name__ == "__main__":
    main(*sys.argv[1:])
