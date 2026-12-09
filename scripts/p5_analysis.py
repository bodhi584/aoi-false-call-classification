"""P5 analysis: the frozen model run again with more records, and baselines on the test half.

Run after the final test (scripts/p5_final_test.py, results/p5_final_test.json). Nothing here changes the
frozen model or any P4 choice; the test half was already evaluated once.

Part A  Frozen model, development half (T0 = day 40) and test half (T0 = day 84), 5 seeds.
        Same calls as p4_run_forest.py / p5_final_test.py, plus records of
          - every threshold set: its true defects' scores, rank-k score t, component codes (meta_feat1)
          - every missed true defect on the test half: day and component code
        The window records must equal the stored ones (results/p4_dev_forest.json, results/p5_final_test.json);
        the script stops if they do not. This is the reproducibility check of the final test.
Part B  Baselines on the test half (declared comparison after the test, not used to select anything):
        the frozen forest and system, but
          - train once at T0 (no retraining), NP threshold
          - retrain every 14 d, plain 1 % quantile (rank floor(0.01 m) + 1 = 6 for m = 500)
          - retrain every 14 d, cross-validated threshold of [7] (recall >= 0.99, mean of 5 folds)
          - retrain every 14 d, classical 0.5 cut
Output: results/p5_analysis.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import load, load_groups, np_rank, periods, simulate  # noqa: E402

SYSTEM = {"interval": 14, "window": None, "m": 500, "rule": "np", "audit": 0.1}
FOREST = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
SEEDS = range(5)
OUT = Path("results/p5_analysis.json")
BASELINES = {
    "train once, NP": {"interval": None},
    "14 d, plain 1 % quantile": {"rule": "plain"},
    "14 d, [7] cross-validated": {"rule": "cv"},
    "14 d, 0.5 cut": {"rule": "half"},
}
QS = [0, 0.004, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1]


def same(a, b):
    keys = ("T", "td", "fc", "missed", "released", "train_td")
    return all(x[k] == y[k] for x, y in zip(a, b) for k in keys) and len(a) == len(b) and \
        all(abs(x["t"] - y["t"]) < 1e-9 for x, y in zip(a, b))


def thr_record(e, comp):
    s = np.sort(e["scores"])
    codes, counts = np.unique(comp[e["rows"]], return_counts=True)
    order = np.argsort(-counts)
    return {"T": e["T"], "t": e["t"], "k": np_rank(len(s)), "m": int(len(s)),
            "lowest10": [float(v) for v in s[:10]],
            "quantiles": {str(q): float(np.quantile(s, q)) for q in QS},
            "hist": np.histogram(s, bins=np.linspace(0, 1, 51))[0].tolist(),
            "top_components": [[str(codes[i]), int(counts[i])] for i in order[:5]],
            "days": np.unique(e["days"], return_counts=True)[1].max().item()}


def main(path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    comp = load_groups(path, "meta_feat1")
    n = len(y)
    stored_dev = {r["seed"]: r["windows"] for r in json.load(open("results/p4_dev_forest.json"))["runs"]
                  if r["setting"]["forest"] == FOREST}
    stored_test = {r["seed"]: r["windows"] for r in json.load(open("results/p5_final_test.json"))["runs"]}
    res = {"system": SYSTEM, "forest": FOREST, "frozen": {"dev": [], "test": []}, "baselines": {}}
    for seed in SEEDS:
        for half, kw, stored in (("dev", dict(start_day=40), stored_dev),
                                 ("test", dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev), stored_test)):
            thr, rel, sc = [], np.zeros(n, bool), np.full(n, np.nan)
            rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, out_score=sc,
                           out_thr=thr, **SYSTEM, **kw)
            if not same(rec, stored[seed]):
                sys.exit(f"{half} seed {seed}: records differ from the stored run")
            for e in thr:
                e["days"] = cal_day[e["rows"]]
            lo, hi = (0, n_dev) if half == "dev" else (n_dev, n)
            chk = np.arange(lo, hi)[~np.isnan(sc[lo:hi])]
            miss = chk[rel[chk] & (y[chk] == 1)]
            res["frozen"][half].append({
                "seed": seed, "windows": rec, "thresholds": [thr_record(e, comp) for e in thr],
                "missed": [{"day": int(cal_day[i]), "component": str(comp[i]), "score": float(sc[i])} for i in miss],
                "score_td_quantiles": {str(q): float(np.quantile(sc[chk][y[chk] == 1], q)) for q in QS},
                "score_fc_quantiles": {str(q): float(np.quantile(sc[chk][y[chk] == 0], q)) for q in QS}})
            print(half, seed, "reproduced; t", [round(e["t"], 4) for e in thr], "missed", len(miss), flush=True)
            OUT.write_text(json.dumps(res, indent=1))
    for name, change in BASELINES.items():
        res["baselines"][name] = []
        for seed in SEEDS:
            rel = np.zeros(n, bool)
            rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, start_day=int(cal_day[n_dev]),
                           n_end=n, first_row=n_dev, out_rel=rel, **(SYSTEM | change))
            yt, rt = y[n_dev:], rel[n_dev:]
            per = periods(rec)   # train once reports 7-day windows; pooled to >= 299 true defects like the rest
            run = {"seed": seed, "windows": rec, "periods": per,
                   "missed_pct": 100 * (rt & (yt == 1)).sum() / (yt == 1).sum(),
                   "released_pct": 100 * (rt & (yt == 0)).sum() / (yt == 0).sum()}
            res["baselines"][name].append(run)
            print(name, seed, "periods missed", [round(p["missed_pct"], 2) for p in per],
                  "total missed %.2f released %.2f" % (run["missed_pct"], run["released_pct"]), flush=True)
            OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
