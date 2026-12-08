"""Live demo of the frozen system: input AOI alarms -> frozen system -> decision per alarm.

    python scripts/demo.py                      # last full day of the development half as input
    python scripts/demo.py --day 50             # another calendar day of the development half
    python scripts/demo.py --csv my_alarms.csv  # your own alarms (same columns as data/dataset.csv)

What it does (the frozen system of P4, slide 7, one retraining step):
  1. history  = all labelled alarms before the input day (development half only, data days 1-64)
  2. threshold set = the latest m = 500 true defects of the history, never used for training
  3. train the balanced random forest (300 trees, sqrt, min leaf 5, 1 : 1) on the rest of the history
  4. t = 2nd-lowest score of the threshold set (Neyman-Pearson, <= 1 % missed with 95 % confidence)
  5. every input alarm: score s(x); s(x) < t -> RELEASE (false call), otherwise -> OPERATOR (manual check)
If the input has labels (column "class"), the true label of every alarm and the missed / released share
are printed as well. Simplification against the rolling simulation: every history label is known here.
The test half (second half of the rows) is never used; it is kept for the final test in P5.
Run time: about 10-30 s (data load + one training), as in table P4-13.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import CATEGORICAL, make_forest, np_rank, threshold  # noqa: E402

FOREST = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
M = 500                 # threshold set size (S3)
RULE = "np"             # Neyman-Pearson, 95 % confidence (S4)


def encode(df, enc):
    num = df.drop(columns=[c for c in CATEGORICAL + ["class", "timestamp"] if c in df.columns])
    return np.hstack([num.to_numpy(np.float32), enc.transform(df[CATEGORICAL])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dataset.csv", help="Siemens data set (python scripts/download_data.py)")
    ap.add_argument("--day", type=int, help="calendar day of the development half to use as input (default: last full day)")
    ap.add_argument("--csv", help="your own alarms instead of a day of the data set (same columns)")
    ap.add_argument("--show", type=int, default=20, help="number of alarms printed one by one (default 20)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="optional: write every decision to this CSV file")
    a = ap.parse_args()
    t0 = time.time()

    df = pd.read_csv(a.data, index_col=0)
    date = pd.to_datetime(df["timestamp"]).dt.normalize()
    cal_day = (date - date.iloc[0]).dt.days.to_numpy()
    # category codes are product and component IDs: full code list from the whole file, as in p4_sim.load
    enc = OneHotEncoder(sparse_output=False, dtype=np.float32, handle_unknown="ignore").fit(df[CATEGORICAL])
    n_dev = len(df) // 2                                      # first half of the rows = development half
    df, cal_day = df.iloc[:n_dev], cal_day[:n_dev]            # the test half is not used
    X, y = encode(df, enc), df["class"].to_numpy()

    last_full = int(cal_day[cal_day < cal_day.max()].max())   # the last day may be cut by the 50 % split
    day = a.day if a.day is not None else last_full
    if day > cal_day.max():
        sys.exit(f"day {day} is after the development half (last calendar day {cal_day.max()}); "
                 "the test half is kept for the final test in P5")

    # 1-2: history before the input day, threshold set = latest m true defects
    hist = np.flatnonzero(cal_day < day)
    td = hist[y[hist] == 1]
    if len(td) < M + 50:
        sys.exit(f"only {len(td)} true defects before day {day}: need at least {M + 50}; choose a later day (>= 40)")
    thr_set = td[-M:]
    train = np.setdiff1d(hist, thr_set)

    # 3-4: train the frozen forest, Neyman-Pearson threshold
    model = make_forest(a.seed, FOREST).fit(X[train], y[train])
    t = threshold(model.predict_proba(X[thr_set])[:, 1], RULE)

    # input alarms
    if a.csv:
        inp = pd.read_csv(a.csv, index_col=0)
        Xi, yi, src = encode(inp, enc), (inp["class"].to_numpy() if "class" in inp.columns else None), a.csv
    else:
        rows = np.flatnonzero(cal_day == day)
        inp, Xi, yi, src = df.iloc[rows], X[rows], y[rows], f"calendar day {day} of the development half"
    s = model.predict_proba(Xi)[:, 1]
    rel = s < t

    print(f"\nFROZEN SYSTEM  BRF 300 trees, sqrt, min leaf 5, 1:1 | NP m = {M}, k = {np_rank(M)} | seed {a.seed}")
    print(f"trained on {len(train):,} alarms before day {day} ({int(y[train].sum()):,} true defects); "
          f"threshold t = {t:.4f}")
    print(f"input: {len(inp):,} AOI alarms from {src}\n")
    print(f"{'alarm':>8}  {'time':19}  {'component':>9}  {'score':>6}  decision   true label")
    for i in range(min(a.show, len(inp))):
        r = inp.iloc[i]
        lab = "" if yi is None else ("TRUE DEFECT" if yi[i] == 1 else "false call")
        warn = "   <-- missed" if yi is not None and rel[i] and yi[i] == 1 else ""
        print(f"{str(inp.index[i]):>8}  {str(r['timestamp'])[:19]:19}  {str(r['meta_feat1']):>9}  {s[i]:6.3f}  "
              f"{'RELEASE ' if rel[i] else 'OPERATOR'}   {lab}{warn}")
    if len(inp) > a.show:
        print(f"... {len(inp) - a.show:,} more (use --show or --out)")

    print(f"\nSUMMARY  released {int(rel.sum()):,} of {len(inp):,} alarms; {int((~rel).sum()):,} go to the operator")
    if yi is not None:
        n_td, n_fc = int(yi.sum()), int((yi == 0).sum())
        missed, rel_fc = int((rel & (yi == 1)).sum()), int((rel & (yi == 0)).sum())
        print(f"true defects {n_td:,}: missed {missed} ({100 * missed / max(n_td, 1):.2f} %, limit 1 % over a period)")
        print(f"false calls {n_fc:,}: released {rel_fc:,} ({100 * rel_fc / max(n_fc, 1):.2f} %)")
    if a.out:
        inp.assign(score=s, decision=np.where(rel, "RELEASE", "OPERATOR")).to_csv(a.out)
        print(f"all decisions written to {a.out}")
    print(f"run time {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
