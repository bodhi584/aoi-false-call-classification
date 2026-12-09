"""P5 SPC per sample: every inspected board is one point on the control chart.

Correction of scripts/p5_spc.py (10-minute buckets): on a real line every collected sample enters the SPC chart as
its own point. Here the sample is one AOI inspection = one board (one timestamp). The point is the number of true
defects the operator confirmed on that board (only the joints the model did not release are checked, so this is
known in real time, without hindsight).

Control limit from Phase I = development days before T0 = 40 (all labelled), two kinds:
  "c-chart"   UCL = c + 3 sqrt(c) (Shewhart, assumes Poisson counts)
  "empirical" UCL = 99.73 % quantile of the Phase I points (the counts are far from Poisson: most boards 0, a few 30+)
Rules (Western Electric): "1 above UCL", "2 of 3 above UCL".
Action on an alarm: the alarming board goes back to the operator in full (containment), and the next HOLD boards
are handled manually (nothing released).

Design on the development half (days 40-64), safety first: the lowest worst-period missed %, then the highest
release; frozen; applied once to the test half. No training is involved.
Why not the P4 rule (missed <= 1 %, then highest release): on the development half the model alone already passes
(worst period 0.92 %), so that rule picks the chart that alarms least and changes almost nothing; the purpose of a
control chart is protection, so the criterion was set to safety first after the dev run and before any test run.
Relation to the board rule (scripts/p5_board.py): the board rule is this chart with "1 above UCL", hold 0 and a
fixed limit k - 1.

Usage: python scripts/p5_spc_sample.py dev   -> results/p5_spc_sample_dev.json
       python scripts/p5_spc_sample.py test  -> results/p5_spc_sample_test.json (only with the frozen dev choice)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p4_sim import load, periods, simulate  # noqa: E402
from p5_spc import FOREST, SYSTEM, T0_DEV, windows  # noqa: E402

LIMITS = ["c-chart", "empirical"]
RULES = ["1 above UCL", "2 of 3 above UCL"]
HOLDS = [0, 10, 50]       # boards handled manually after an alarm


def phase1(y, cal_day, board):
    s = cal_day < T0_DEV
    v = pd.Series((y[s] == 1).astype(int)).groupby(board[s]).sum()
    c = float(v.mean())
    return {"centre": c, "c-chart": c + 3 * np.sqrt(c), "empirical": float(np.quantile(v, 0.9973)),
            "boards": int(len(v)), "counts": {int(k): int(n) for k, n in v.value_counts().sort_index().items()}}


def switch(rel, y, board, rows, ucl, rule, hold):
    """Points per board in time order; on an alarm: the board in full plus the next hold boards to the operator."""
    pts = pd.Series(((y[rows] == 1) & ~rel[rows]).astype(int)).groupby(board[rows]).sum()
    above = (pts > ucl).to_numpy(); ids = pts.index.to_numpy()
    if rule == "1 above UCL":
        alarm = above
    else:
        alarm = np.array([above[i] and above[max(0, i - 2):i + 1].sum() >= 2 for i in range(len(above))])
    pos = np.flatnonzero(alarm)
    manual = np.zeros(len(ids), bool)
    for p in pos:
        manual[p:p + hold + 1] = True
    off = rows[np.isin(board[rows], ids[manual])]
    new = rel.copy(); new[off] = False
    return new, ids[alarm], off, pts


def main(half, path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    n = len(y)
    board = pd.read_csv(path, usecols=["timestamp"])["timestamp"].factorize()[0][:n]
    lim = phase1(y, cal_day, board)
    if half == "dev":
        kw = dict(start_day=T0_DEV); rows = np.flatnonzero(cal_day[:n_dev] >= T0_DEV)
        grid = [(l, r, h) for l in LIMITS for r in RULES for h in HOLDS]
    else:
        ch = json.loads(Path("results/p5_spc_sample_dev.json").read_text())["chosen"]
        grid = [(ch["limit"], ch["rule"], ch["hold"])]
        kw = dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev); rows = np.arange(n_dev, n)
    res = {"half": half, "phase1": lim, "settings": []}
    base = {}
    for seed in range(5):
        rel = np.zeros(n, bool)
        rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, **SYSTEM, **kw)
        base[seed] = (rel, [r["T"] for r in rec])
    for l, rule, hold in [("none", "none", 0)] + grid:
        runs = []
        for seed in range(5):
            rel, Ts = base[seed]
            if rule == "none":
                new, al, off = rel, np.array([], int), rows[:0]
                pts = pd.Series(((y[rows] == 1) & ~rel[rows]).astype(int)).groupby(board[rows]).sum()
            else:
                new, al, off, pts = switch(rel, y, board, rows, lim[l], rule, hold)
            w = windows(new, y, cal_day, rows, Ts)
            yt, rt = y[rows], new[rows]
            run = {"seed": seed, "windows": w, "periods": periods(w), "alarms": int(len(al)),
                   "manual_share_pct": 100 * len(off) / len(rows),
                   "missed_pct": 100 * (rt & (yt == 1)).sum() / (yt == 1).sum(),
                   "released_pct": 100 * (rt & (yt == 0)).sum() / (yt == 0).sum()}
            dd = pd.DataFrame({"day": cal_day[rows], "td": yt == 1, "missed": rt & (yt == 1), "released": rt & (yt == 0),
                               "fc": yt == 0}).groupby("day").sum()      # per production day (record only)
            run["days"] = {k: dd[k].astype(int).tolist() for k in ("td", "missed", "released", "fc")}
            run["days"]["day"] = dd.index.astype(int).tolist()
            if seed == 0:   # chart points for the figure (record only): non-zero boards, their day and time order
                nz = pts[pts > 0]
                first = pd.Series(rows).groupby(board[rows]).first()
                run["chart"] = {"board_pos": [int(pts.index.get_loc(i)) for i in nz.index], "count": nz.tolist(),
                                "day": [int(cal_day[first[i]]) for i in nz.index], "boards": int(len(pts)),
                                "alarm_pos": [int(pts.index.get_loc(i)) for i in al]}
            runs.append(run)
        s = {"limit": l, "rule": rule, "hold": hold,
             "worst_missed": max(p["missed_pct"] for r in runs for p in r["periods"]),
             "missed": float(np.mean([r["missed_pct"] for r in runs])),
             "released": float(np.mean([r["released_pct"] for r in runs])),
             "alarms": float(np.mean([r["alarms"] for r in runs])),
             "manual": float(np.mean([r["manual_share_pct"] for r in runs])), "runs": runs}
        res["settings"].append(s)
        print(half, l, rule, hold, "worst %.2f missed %.2f released %.2f alarms %.0f manual %.2f %%" %
              (s["worst_missed"], s["missed"], s["released"], s["alarms"], s["manual"]), flush=True)
    if half == "dev":
        pick = min(res["settings"][1:], key=lambda s: (round(s["worst_missed"], 6), -s["released"]))
        ok = [s for s in res["settings"][1:] if s["worst_missed"] <= 1]
        p4 = max(ok, key=lambda s: s["released"])
        res["chosen"] = {"limit": pick["limit"], "rule": pick["rule"], "hold": pick["hold"],
                         "criterion": "safety first: lowest worst-period missed, then highest release",
                         "p4_rule_would_pick": {"limit": p4["limit"], "rule": p4["rule"], "hold": p4["hold"]}}
        print("chosen", res["chosen"])
    Path(f"results/p5_spc_sample_{half}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
