"""P4 experiment 10 (2 Dec, development half only): feature selection and run time.

1) Feature selection: keep only the top-k of the 75 original features (ranked by permutation importance,
   results/p4_feature_importance.json, computed on the development half), all one-hot columns of a kept
   categorical feature included; k = 10, 20, 40 (all 75 = the frozen model). Frozen system and BRF, 5 seeds.
   Second, cleaner ranking ("pre-T0"): permutation importance computed only on rows before T0 = day 40
   (fit on the first 80 %, measured on the last 20 % of those rows), so the ranking never sees the check windows.
2) Run time of the frozen model: one retraining on all development history, and scoring of one day of joints.
Output: results/p4_dev_features.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import CATEGORICAL, load, make_forest, periods, simulate  # noqa: E402

SYSTEM = {"interval": 14, "window": None, "m": 500, "rule": "np", "audit": 0.1}
BRF = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
OUT = Path("results/p4_dev_features.json")


def column_groups(path):
    """Original feature name -> list of column indices in X (same order as p4_sim.load)."""
    df = pd.read_csv(path, index_col=0, nrows=5)
    num = [c for c in df.columns if c not in CATEGORICAL + ["class", "timestamp"]]
    full = pd.read_csv(path, usecols=CATEGORICAL)
    groups, i = {c: [j] for j, c in enumerate(num)}, len(num)
    for c in CATEGORICAL:
        n = full[c].nunique()
        groups[c] = list(range(i, i + n)); i += n
    assert i == 206, i
    return groups


def pre_t0_ranking(X, y, cal_day, groups, start, seed=0, repeats=3):
    """Permutation importance (drop in average precision) of each original feature, rows before T0 only."""
    from sklearn.metrics import average_precision_score
    idx = np.flatnonzero(cal_day < start)
    cut = idx[int(0.8 * len(idx))]
    tr, te = idx[idx < cut], idx[idx >= cut]
    model = make_forest(seed, BRF).fit(X[tr], y[tr])
    base = average_precision_score(y[te], model.predict_proba(X[te])[:, 1])
    rng = np.random.default_rng(seed)
    imp = {}
    for f, cols in groups.items():
        drops = []
        for _ in range(repeats):
            Xp = X[te].copy(); perm = rng.permutation(len(te))
            Xp[:, cols] = Xp[perm][:, cols]
            drops.append(base - average_precision_score(y[te], model.predict_proba(Xp)[:, 1]))
        imp[f] = float(np.mean(drops))
    return sorted(imp, key=lambda f: -imp[f]), {"rows_fit": int(len(tr)), "rows_measure": int(len(te)),
                                                "true_defects_measure": int(y[te].sum()), "average_precision": float(base),
                                                "importance": dict(sorted(imp.items(), key=lambda kv: -kv[1]))}


def main(path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    groups = column_groups(path)
    rank = list(json.loads(Path("results/p4_feature_importance.json").read_text())["all"]["importance"])
    start = json.loads(Path("results/p4_dev_runs.json").read_text())["start_day"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {"start_day": start, "runs": []}
    done = {(r["k"], r["seed"]) for r in res["runs"]}
    for k in (10, 20, 40):
        keep = rank[:k]
        cols = sorted(c for f in keep for c in groups[f])
        for seed in range(5):
            if (k, seed) in done:
                continue
            rec = simulate(X[:, cols], y, cal_day, n_dev, start_day=start, seed=seed, forest=BRF, **SYSTEM)
            P = periods(rec)
            res["runs"].append({"k": k, "features": keep, "inputs": len(cols), "seed": seed, "windows": rec, "periods": P})
            OUT.write_text(json.dumps(res))
            rel = 100 * sum(w["released"] for w in rec) / sum(w["fc"] for w in rec)
            print("top", k, "features,", len(cols), "inputs, seed", seed, [round(p["missed_pct"], 2) for p in P],
                  "released %.2f" % rel, flush=True)
    if "pre_t0_ranking" not in res:
        rk, info = pre_t0_ranking(X, y, cal_day, groups, start)
        res["pre_t0_ranking"] = info; OUT.write_text(json.dumps(res))
    rk = list(res["pre_t0_ranking"]["importance"])
    for k in (10, 20, 40):
        keep = rk[:k]
        cols = sorted(c for f in keep for c in groups[f])
        for seed in range(5):
            if (f"pre-T0 {k}", seed) in done:
                continue
            rec = simulate(X[:, cols], y, cal_day, n_dev, start_day=start, seed=seed, forest=BRF, **SYSTEM)
            P = periods(rec)
            res["runs"].append({"k": f"pre-T0 {k}", "features": keep, "inputs": len(cols), "seed": seed, "windows": rec, "periods": P})
            OUT.write_text(json.dumps(res))
            rel = 100 * sum(w["released"] for w in rec) / sum(w["fc"] for w in rec)
            print("pre-T0 top", k, len(cols), "inputs, seed", seed, [round(p["missed_pct"], 2) for p in P],
                  "released %.2f" % rel, flush=True)
    # run time of the frozen model on this machine
    tr = np.arange(n_dev)
    t0 = time.perf_counter(); model = make_forest(0, BRF).fit(X[tr], y[tr]); fit_s = time.perf_counter() - t0
    day = np.flatnonzero(cal_day == cal_day[n_dev])
    t0 = time.perf_counter(); model.predict_proba(X[day]); score_s = time.perf_counter() - t0
    import os
    res["runtime"] = {"fit_rows": int(len(tr)), "fit_true_defects": int(y[tr].sum()), "fit_seconds": round(fit_s, 1),
                      "score_rows": int(len(day)), "score_seconds": round(score_s, 2),
                      "score_ms_per_joint": round(1000 * score_s / len(day), 3), "cpus": os.cpu_count()}
    OUT.write_text(json.dumps(res))
    print(res["runtime"])


if __name__ == "__main__":
    main(*sys.argv[1:])
