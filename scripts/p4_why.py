"""P4 "why" diagnostics (added 3 Dec, development half only; the test half is not read).

The selection experiments (P4-4, P4-9, P4-10) say WHICH settings pass. This script looks at the
failing runs and asks WHERE their missed true defects come from, so each "why" answer is measured.

Part A, first retraining (T = start day 40; before it every label is known, so no audit randomness):
  the frozen BRF, BRF with log2 features, RF leaf 5, XGBoost. For each: threshold t, missed true defects
  in the first check window (days 40-53), their day and component code (meta_feat1), how many training
  true defects that component code had, the share of tree splits on component-code columns, the score
  spread of the threshold set.
Part B, full rolling run with m = 750 (seed 0 and 3, the failing seeds) and m = 500 (frozen, same seeds):
  where the missed defects of the window at day 68 come from, and which component codes the training
  set lacks because the latest 750 true defects are held out for the threshold.
Part C, 7-day retraining: no new run; the stored windows (P4-10) are re-pooled with the 14-day period
  boundaries to separate "more missed defects" from "smaller period".

    python scripts/p4_why.py  ->  results/p4_why.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import capped_latest, load, make_forest, simulate, threshold  # noqa: E402

OUT = Path("results/p4_why.json")
BRF = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
PART_A = {
    "BRF frozen (sqrt, leaf 5)": [(BRF, s) for s in range(5)],
    "BRF log2 (leaf 5)": [(BRF | {"max_features": "log2"}, s) for s in range(5)],
    "RF 300 trees, leaf 5": [({"model": "rf", "n_estimators": 300, "min_samples_leaf": 5}, s) for s in range(5)],
    "XGBoost, balanced weights": [({"model": "xgb", "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1}, 0)],
}


def comp_share(model, comp_cols):
    """Share of all split importance that falls on the component-code (meta_feat1) one-hot columns."""
    est = getattr(model, "feature_importances_", None)
    if est is None and hasattr(model, "m"):
        est = model.m.feature_importances_
    return None if est is None else float(est[comp_cols].sum() / est.sum())


def part_a(X, y, cal_day, n_dev, comp, comp_cols, start):
    idx = np.arange(n_dev)
    hist = idx[cal_day[:n_dev] < start]
    td = hist[y[hist] == 1]
    thr_set = capped_latest(td, cal_day, 500, None)
    train = np.setdiff1d(hist, thr_set)
    chk = idx[(cal_day[:n_dev] >= start) & (cal_day[:n_dev] < start + 14)]
    train_td_by_comp = pd.Series(comp[train][y[train] == 1]).value_counts()
    out = {}
    for name, runs in PART_A.items():
        out[name] = []
        for forest, seed in runs:
            model = make_forest(seed, forest).fit(X[train], y[train])
            s_thr = model.predict_proba(X[thr_set])[:, 1]
            t = threshold(s_thr, "np")
            sc = model.predict_proba(X[chk])[:, 1]
            yc = y[chk]
            miss = chk[(sc < t) & (yc == 1)]
            mc = pd.Series(comp[miss]).value_counts()
            out[name].append({
                "seed": seed, "t": t, "missed": int(len(miss)), "td": int(yc.sum()),
                "released_pct": float(100 * ((sc < t) & (yc == 0)).sum() / (yc == 0).sum()),
                "auroc_window": float(roc_auc_score(yc, sc)),
                "missed_by_component": {str(k): int(v) for k, v in mc.items()},
                "missed_by_day": {str(k): int(v) for k, v in pd.Series(cal_day[miss]).value_counts().sort_index().items()},
                "train_td_of_missed_components": {str(k): int(train_td_by_comp.get(k, 0)) for k in mc.index},
                "component_split_share": comp_share(model, comp_cols),
                # how crowded the threshold zone is: threshold-set scores at ranks 1-10 and the window's
                # true defects that fall between rank 1 and rank 5 of the threshold set
                "thr_set_lowest10": [float(v) for v in np.sort(s_thr)[:10]],
                "window_td_below_rank5": int(((sc < np.sort(s_thr)[4]) & (yc == 1)).sum()),
                "window_fc_below_t": int(((sc < t) & (yc == 0)).sum()),
            })
            r = out[name][-1]
            print(name, seed, "t=%.5f" % t, "missed", r["missed"], r["missed_by_component"],
                  "comp share", r["component_split_share"], flush=True)
    out["train_true_defects"] = int(y[train].sum())
    return out


def part_b(X, y, cal_day, n_dev, comp, start):
    out = []
    for m in (750, 500):
        for seed in (0, 3):
            rel = np.zeros(n_dev, bool)
            rec = simulate(X, y, cal_day, n_dev, start_day=start, interval=14, window=None, m=m, rule="np",
                           audit=0.1, seed=seed, forest=BRF, out_rel=rel)
            idx = np.arange(n_dev)
            win = idx[(cal_day[:n_dev] >= 68) & (cal_day[:n_dev] < 82)]
            miss = win[rel[win] & (y[win] == 1)]
            # labelled true defects before day 68 (every not-released defect is labelled; released ones are
            # the misses, of which only the audit share is labelled -> they are left out here, a small error)
            td_known = idx[(cal_day[:n_dev] < 68) & (y[:n_dev] == 1) & ~rel[:n_dev]]
            thr_set = td_known[-m:]
            train_td = np.setdiff1d(td_known, thr_set)
            mc = pd.Series(comp[miss]).value_counts()
            r = {"m": m, "seed": seed, "missed_day68_window": int(len(miss)),
                 "missed_by_component": {str(k): int(v) for k, v in mc.items()},
                 "missed_by_day": {str(k): int(v) for k, v in pd.Series(cal_day[miss]).value_counts().sort_index().items()},
                 "train_td": int(len(train_td)),
                 "thr_set_first_day": int(cal_day[thr_set[0]]),
                 "missed_components_in_training": {str(k): int((comp[train_td] == k).sum()) for k in mc.index},
                 "missed_components_in_thr_set": {str(k): int((comp[thr_set] == k).sum()) for k in mc.index},
                 "window_td_by_component": {str(k): int(v) for k, v in
                                            pd.Series(comp[win][y[win] == 1]).value_counts().head(5).items()},
                 "periods_missed": [w["missed"] for w in rec]}
            out.append(r)
            print("m", m, "seed", seed, r, flush=True)
    return out


def part_c():
    s2 = json.loads(Path("results/p4_dev_system2.json").read_text())["runs"]
    out = []
    for r in s2:
        s = r["setting"]
        if s["m"] != 500 or s["audit"] != 0.1:
            continue
        w = r["windows"]
        tot_m, tot_td = sum(x["missed"] for x in w), sum(x["td"] for x in w)
        # re-pool with the 14-day boundaries: days 40-53, then 54-end
        p1 = [x for x in w if x["T"] < 54]
        p2 = [x for x in w if x["T"] >= 54]
        pool = [100 * sum(x["missed"] for x in p) / sum(x["td"] for x in p) for p in (p1, p2)]
        out.append({"interval": s["interval"], "seed": r["seed"], "missed_total": tot_m, "td_total": tot_td,
                    "periods_own": [round(p["missed_pct"], 2) for p in r["periods"]],
                    "period_td_own": [p["td"] for p in r["periods"]],
                    "periods_14d_boundaries": [round(v, 2) for v in pool],
                    "released_pct": round(100 * sum(x["released"] for x in w) / sum(x["fc"] for x in w), 2)})
    return out


def main(path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    df = pd.read_csv(path, usecols=["meta_feat1"])
    comp = df["meta_feat1"].to_numpy()
    n_comp = df["meta_feat1"].nunique()
    comp_cols = np.arange(70, 70 + n_comp)          # meta_feat1 is the first categorical column
    start = json.loads(Path("results/p4_dev_runs.json").read_text())["start_day"]
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["part_c_7day"] = part_c()
    OUT.write_text(json.dumps(res, indent=1))
    if "part_a_first_retraining" not in res:
        res["part_a_first_retraining"] = part_a(X, y, cal_day, n_dev, comp, comp_cols, start)
        OUT.write_text(json.dumps(res, indent=1))
    if "part_b_m750" not in res:
        res["part_b_m750"] = part_b(X, y, cal_day, n_dev, comp, start)
        OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
