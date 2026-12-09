"""P5 board rule: when the operator confirms k true defects on one board, check the whole board.

Why: the P5 diagnosis showed that the worst hour of the test half (day 119, 18:00) was one board: 35 true defects
inspected in the same second. A time-based control chart (scripts/p5_spc.py) cannot react within one board.
The board is the unit the operator actually handles: the AOI flags all joints of a board, the operator reviews the
joints the model did not release. Rule: if the operator confirms >= k true defects on a board, the released joints
of that board go to the operator as well. Known in real time (only the operator's own confirmations are used).
A board = one inspection timestamp. No training is involved.

Design on the development half (days 40-64): k in KS, chosen by the P4 selection rule (missed <= 1 % in every
period and seed, then the highest release). Then k is frozen and applied once to the test half.
Approximation as in p5_spc.py: the rule is applied to the decisions of the frozen run afterwards; the extra joints
the operator checks would also become labelled for later retraining, which is not simulated.

Usage: python scripts/p5_board.py dev   -> results/p5_board_dev.json
       python scripts/p5_board.py test  -> results/p5_board_test.json  (only with k frozen in results/p5_board_dev.json)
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

KS = [1, 2, 3]


def board_rule(rel, y, board, rows, k):
    """Send every joint of a board to the operator once >= k true defects are confirmed on it."""
    conf = pd.Series(((y[rows] == 1) & ~rel[rows]).astype(int)).groupby(board[rows]).transform("sum").to_numpy()
    new = rel.copy()
    hit = rows[(conf >= k) & rel[rows]]
    new[hit] = False
    return new, hit


def main(half, path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    n = len(y)
    board = pd.read_csv(path, usecols=["timestamp"])["timestamp"].factorize()[0][:n]
    if half == "dev":
        kw = dict(start_day=T0_DEV); rows = np.flatnonzero(cal_day[:n_dev] >= T0_DEV); ks = KS
    else:
        ks = [json.loads(Path("results/p5_board_dev.json").read_text())["chosen"]["k"]]
        kw = dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev); rows = np.arange(n_dev, n)
    res = {"half": half, "boards": int(len(np.unique(board[rows]))), "settings": []}
    base = {}
    for seed in range(5):
        rel = np.zeros(n, bool)
        rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, **SYSTEM, **kw)
        base[seed] = (rel, [r["T"] for r in rec])
    for k in [None] + ks:
        runs = []
        for seed in range(5):
            rel, Ts = base[seed]
            new, hit = (rel, rows[:0]) if k is None else board_rule(rel, y, board, rows, k)
            w = windows(new, y, cal_day, rows, Ts)
            yt, rt = y[rows], new[rows]
            runs.append({"seed": seed, "windows": w, "periods": periods(w),
                         "boards_hit": int(len(np.unique(board[hit]))), "joints_back": int(len(hit)),
                         "misses_caught": [{"day": int(cal_day[i]), "board": int(board[i])}
                                           for i in hit[y[hit] == 1]],
                         "missed_pct": 100 * (rt & (yt == 1)).sum() / (yt == 1).sum(),
                         "released_pct": 100 * (rt & (yt == 0)).sum() / (yt == 0).sum()})
        s = {"k": k, "worst_missed": max(p["missed_pct"] for r in runs for p in r["periods"]),
             "missed": float(np.mean([r["missed_pct"] for r in runs])),
             "released": float(np.mean([r["released_pct"] for r in runs])),
             "boards_hit": float(np.mean([r["boards_hit"] for r in runs])), "runs": runs}
        res["settings"].append(s)
        print(half, "k", k, "worst %.2f missed %.2f released %.2f boards hit %.0f" %
              (s["worst_missed"], s["missed"], s["released"], s["boards_hit"]), flush=True)
    if half == "dev":
        ok = [s for s in res["settings"][1:] if s["worst_missed"] <= 1]
        pick = max(ok, key=lambda s: s["released"]) if ok else min(res["settings"][1:], key=lambda s: s["worst_missed"])
        res["chosen"] = {"k": pick["k"], "passes": bool(ok)}
        print("chosen", res["chosen"])
    Path(f"results/p5_board_{half}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
