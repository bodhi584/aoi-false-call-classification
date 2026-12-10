"""P5 application layer, board-level release (declared experiment after the final test).

A board skips the manual inspection station if the highest score on it is below k * t; boards that are not skipped
get the joint rule (s < t) and the per-board c chart. k is chosen on the development half (days 40-64) by the P4 rule
(largest share of skipped boards with every period <= 1 % missed on every seed), frozen, run once on the test half.
k = 1 is the current system (a board skips only if all its calls are released).

Usage: python scripts/p5_board_release.py dev | test   -> results/p5_board_release_{dev,test}.json
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from p4_sim import load, simulate, periods
from p5_spc import FOREST, SYSTEM, T0_DEV, windows
path = str(R / "data/dataset.csv")
X, y, cal_day, n_dev = load(path); n = len(y)
board = pd.read_csv(path, usecols=["timestamp"])["timestamp"].factorize()[0][:n]
KS = [1, 1.5, 2, 3, 5, 10, 20, 50]
half = sys.argv[1]
if half == "dev":
    kw = dict(start_day=T0_DEV); rows = np.flatnonzero(cal_day[:n_dev] >= T0_DEV); ks = KS
else:
    kw = dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev); rows = np.arange(n_dev, n)
    ks = [1, json.load(open(R / "results/p5_board_release_dev.json"))["chosen_k"]]
res = {"half": half, "settings": []}
runs = {k: [] for k in ks}
for seed in range(5):
    rel = np.zeros(n, bool); sc = np.full(n, np.nan)
    rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, out_score=sc, **SYSTEM, **kw)
    Ts = [r["T"]for r in rec]; tw = {r["T"]: r["t"] for r in rec}
    tt = np.array([tw[max(T for T in Ts if T <= cal_day[i])] for i in rows])
    b = board[rows]; yr = y[rows]; s = sc[rows]; rl = rel[rows]
    for k in ks:
        ratio = pd.Series(s / tt).groupby(b).transform("max").to_numpy()
        skip = ratio < k
        conf = pd.Series((yr == 1) & ~rl & ~skip).groupby(b).transform("sum").to_numpy()
        alarm = (conf > 0.917070322123445) & ~skip
        new = np.zeros(n, bool); new[rows] = skip | (rl & ~alarm)
        w = windows(new, y, cal_day, rows, Ts)
        dd = pd.DataFrame({"day": cal_day[rows], "td": yr == 1, "m": new[rows] & (yr == 1)}).groupby("day").sum()
        nb = len(np.unique(b)); nskip = len(np.unique(b[skip]))
        runs[k].append({"seed": seed, "missed": 100 * (new[rows] & (yr == 1)).sum() / (yr == 1).sum(),
            "released": 100 * (new[rows] & (yr == 0)).sum() / (yr == 0).sum(),
            "worst": max(p["missed_pct"] for p in periods(w)),
            "days_over": [int(d) for d in dd.index[(dd.m / dd.td.replace(0, np.nan)) > 0.01]],
            "boards_skipped_pct": 100 * nskip / nb, "boards": nb, "skipped": nskip,
            "calls_to_operator": int((~new[rows]).sum()), "calls": int(len(rows)), "ndays": int(len(dd))})
    print("seed", seed, flush=True)
for k in ks:
    r = runs[k]
    s = {"k": k, "missed": np.mean([x["missed"] for x in r]), "worst": max(x["worst"] for x in r),
         "released": np.mean([x["released"] for x in r]), "boards_skipped_pct": np.mean([x["boards_skipped_pct"] for x in r]),
         "days_over_any": sorted(set(sum([x["days_over"] for x in r], []))),
         "calls_to_operator_pct": 100*np.mean([x["calls_to_operator"]/x["calls"] for x in r]), "runs": r}
    res["settings"].append(s)
    print(f"k={k:>4} missed {s['missed']:.2f} worst {s['worst']:.2f} released {s['released']:.1f} boards skipped {s['boards_skipped_pct']:.1f}% calls to op {s['calls_to_operator_pct']:.1f}% days>1% {s['days_over_any']}")
if half == "dev":
    ok = [s for s in res["settings"] if s["worst"] <= 1]
    res["chosen_k"] = max(ok, key=lambda s: s["boards_skipped_pct"])["k"] if ok else 1
    res["criterion"] = "largest board skip share with worst-period missed <= 1 % on every seed (P4 rule)"
    print("chosen", res["chosen_k"])
json.dump(res, open(R / f"results/p5_board_release_{half}.json", "w"), indent=1, default=float)
