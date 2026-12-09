"""P5 SPC switch: hand the line back to the operator when a control chart alarms.

How a production line is run: quality is watched on control charts; when points exceed the upper control limit
(UCL), an alarm fires and the line switches to manual handling. Here the same idea is put on top of the frozen model.

Signal (known in real time, no hindsight): per 10-minute bucket, the number of true defects CONFIRMED BY THE
OPERATOR whose component code is rare, i.e. had fewer than RARE true defects among the labelled joints before that
production day. (Released joints are not labelled in production, so misses themselves cannot be charted.)
c-chart: centre line c and UCL = c + 3 sqrt(c), from Phase I = development days before T0 = 40 (all labelled).
Rules (Western Electric): "1 point above UCL" or "2 of 3 consecutive points above UCL".
Action: after an alarm bucket, release nothing for the next HOLD minutes (every joint goes to the operator).

Design on the development half (days 40-64): choose the rule and HOLD by the P4 selection rule (missed <= 1 % in
every period and seed, then the highest release). Then the chosen rule is frozen and applied once to the test half.
Approximation: the switch is applied to the decisions of the frozen run afterwards; joints that the switch sends to
the operator would also become labelled and enter later retraining, which is not simulated (this can only add labels).

Usage: python scripts/p5_spc.py dev   -> results/p5_spc_dev.json
       python scripts/p5_spc.py test  -> results/p5_spc_test.json  (only with the rule frozen in results/p5_spc_dev.json)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import load, periods, simulate  # noqa: E402

SYSTEM = {"interval": 14, "window": None, "m": 500, "rule": "np", "audit": 0.1}
FOREST = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
RARE = 50                 # fewer labelled true defects than this before the day: rare code (= MIN_TRAIN_TD of p4_sim)
BUCKET = 600              # seconds: one control-chart point every 10 minutes
T0_DEV = 40
RULES = ["1 above UCL", "2 of 3 above UCL"]
HOLDS = [30, 60, 120]     # minutes of manual handling after an alarm


def buckets(path, n):
    t = pd.to_datetime(pd.read_csv(path, usecols=["timestamp"])["timestamp"])
    return ((t - t.iloc[0]).dt.total_seconds() // BUCKET).astype(int).to_numpy()[:n]


def rare_flags(y, comp, cal_day, known):
    """rare[i]: comp[i] had < RARE labelled true defects before the production day of row i."""
    rare = np.zeros(len(y), bool); cnt = {}
    for d in np.unique(cal_day):
        s = np.flatnonzero(cal_day == d)
        rare[s] = [cnt.get(c, 0) < RARE for c in comp[s]]
        for c in comp[s[(y[s] == 1) & known[s]]]:
            cnt[c] = cnt.get(c, 0) + 1
    return rare


def limits(y, comp, cal_day, b):
    """Phase I c-chart from development days before T0 (every label known)."""
    s = cal_day < T0_DEV
    rare = rare_flags(y[s], comp[s], cal_day[s], np.ones(s.sum(), bool))
    v = pd.Series(((y[s] == 1) & rare).astype(int)).groupby(b[s]).sum()
    c = float(v.mean())
    return {"centre": c, "ucl": c + 3 * np.sqrt(c), "points": int(len(v))}


def switch(rel, y, comp, cal_day, b, rows, ucl, rule, hold):
    """Apply the SPC switch to the release decisions of rows (in time order). Returns new decisions, alarm buckets."""
    known = np.ones(len(y), bool); known[rows] = ~rel[rows]           # operator labels of the checked joints
    rare = rare_flags(y, comp, cal_day, known)
    conf = (y == 1) & ~rel & rare                                       # confirmed true defects of rare codes
    bs = b[rows]
    pts = pd.Series(conf[rows].astype(int)).groupby(bs).sum()
    above = (pts > ucl).to_numpy(); ids = pts.index.to_numpy()
    if rule == "1 above UCL":
        alarm = above
    else:
        alarm = np.array([above[i] and above[max(0, i - 2):i + 1].sum() >= 2 for i in range(len(above))])
    alarm_b = ids[alarm]
    off = np.zeros(len(y), bool)
    for a in alarm_b:                                                   # manual from the next bucket on
        off[rows[(bs > a) & (bs <= a + hold * 60 // BUCKET)]] = True
    new = rel.copy(); new[off] = False
    return new, alarm_b, off


def windows(new, y, cal_day, rows, Ts, step=14):
    out = []
    for T in Ts:
        s = rows[(cal_day[rows] >= T) & (cal_day[rows] < T + step)]
        out.append({"T": int(T), "td": int((y[s] == 1).sum()), "fc": int((y[s] == 0).sum()),
                    "missed": int((new[s] & (y[s] == 1)).sum()), "released": int((new[s] & (y[s] == 0)).sum())})
    return out


def main(half, path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    n = len(y)
    comp = pd.read_csv(path, usecols=["meta_feat1"])["meta_feat1"].to_numpy()
    b = buckets(path, n)
    lim = limits(y, comp, cal_day, b)
    if half == "dev":
        kw = dict(start_day=T0_DEV); rows = np.flatnonzero(cal_day[:n_dev] >= T0_DEV)
        grid = [(r, h) for r in RULES for h in HOLDS]
    else:
        dev = json.loads(Path("results/p5_spc_dev.json").read_text())
        grid = [(dev["chosen"]["rule"], dev["chosen"]["hold"])]
        kw = dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev); rows = np.arange(n_dev, n)
    res = {"limits": lim, "rare": RARE, "bucket_s": BUCKET, "half": half, "settings": []}
    base = {}
    for seed in range(5):
        rel = np.zeros(n, bool)
        rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, **SYSTEM, **kw)
        base[seed] = (rel, [r["T"] for r in rec])
    # chart points of seed 0 for the figure (record only): bucket -> confirmed rare-code true defects
    rel0 = base[0][0]
    known = np.ones(n, bool); known[rows] = ~rel0[rows]
    conf0 = ((y == 1) & ~rel0 & rare_flags(y, comp, cal_day, known))[rows]
    pts = pd.Series(conf0.astype(int)).groupby(b[rows]).sum()
    day0 = pd.Series(cal_day[rows]).groupby(b[rows]).first()
    res["chart_seed0"] = {"bucket": pts.index.tolist(), "count": pts.tolist(), "day": day0.tolist()}
    for rule, hold in [("none", 0)] + grid:
        runs = []
        for seed in range(5):
            rel, Ts = base[seed]
            if rule == "none":
                new, al, off = rel, np.array([], int), np.zeros(n, bool)
            else:
                new, al, off = switch(rel, y, comp, cal_day, b, rows, lim["ucl"], rule, hold)
            w = windows(new, y, cal_day, rows, Ts)
            per = periods(w)
            yt, rt = y[rows], new[rows]
            runs.append({"seed": seed, "windows": w, "periods": per, "alarms": int(len(al)),
                         "manual_share_pct": 100 * off[rows].mean(),
                         "missed_pct": 100 * (rt & (yt == 1)).sum() / (yt == 1).sum(),
                         "released_pct": 100 * (rt & (yt == 0)).sum() / (yt == 0).sum(),
                         "alarm_days_hours": sorted({(int(cal_day[rows][b[rows] == a][0]), int(a)) for a in al})[:200]})
        worst = max(p["missed_pct"] for r in runs for p in r["periods"])
        rel_ = float(np.mean([r["released_pct"] for r in runs]))
        res["settings"].append({"rule": rule, "hold": hold, "worst_missed": worst, "released": rel_,
                                "missed": float(np.mean([r["missed_pct"] for r in runs])), "runs": runs})
        print(half, rule, hold, "worst %.2f missed %.2f released %.2f alarms %.0f manual %.1f %%" %
              (worst, res["settings"][-1]["missed"], rel_, np.mean([r["alarms"] for r in runs]),
               np.mean([r["manual_share_pct"] for r in runs])), flush=True)
    if half == "dev":
        ok = [s for s in res["settings"][1:] if s["worst_missed"] <= 1]
        pick = max(ok, key=lambda s: s["released"]) if ok else min(res["settings"][1:], key=lambda s: s["worst_missed"])
        res["chosen"] = {"rule": pick["rule"], "hold": pick["hold"], "passes": bool(ok)}
        print("chosen", res["chosen"])
    Path(f"results/p5_spc_{half}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
