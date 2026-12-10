"""P5 application simulation: SPC per component code, on top of the per-board chart.

Layer 2 (application simulation, not part of the model). The per-board c chart (scripts/p5_spc_sample.py) leaves
days above 1 % where the missed defects sit on boards on which the operator confirmed nothing. A chart per component
code carries the signal across boards: a confirmed defect of code X on one board warns about code X on the next boards.

Chart per component code X: one sample = one inspected board that carries joints of code X; the point = true defects
of code X the operator confirmed on that board (known in real time). Phase I = development days before 40:
c_X = mean per board of code X, UCL_X = c_X + 3 sqrt(c_X) (code unseen in Phase I: c_X = 0, every confirmed defect
alarms). Rule 1: one point above UCL_X.
Reaction plan on an alarm of code X: the released code-X joints of that board go to the operator (containment), and
the code-X joints of the next HOLD boards carrying code X are not released ("day" = until the end of the production
day). Always combined with the frozen per-board chart (every board with a confirmed defect goes to the operator).

Design on the development half (days 40-64), against the production requirement (no day above 1 % missed):
fewest days above 1 % (any seed), then the lowest worst day, then the lowest worst period, then the highest release.
Result: on the development half every hold gives 0 days above 1 % (the per-board chart alone already does), so the
data cannot choose. The hold was then fixed by the SPC reaction plan (an out-of-control code stays manual until the
end of the production day), decided by the team before any test run (9 Dec). Frozen, then run once on the test half.
No training is involved.

Usage: python scripts/p5_spc_component.py dev   -> results/p5_spc_component_dev.json
       python scripts/p5_spc_component.py test  -> results/p5_spc_component_test.json (only with the frozen dev choice)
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
from p5_spc_sample import switch as board_switch  # noqa: E402

HOLDS = [0, 5, 20, 100, "day"]


def phase1(y, cal_day, board, comp):
    s = cal_day < T0_DEV
    v = pd.DataFrame({"c": comp[s], "b": board[s], "td": (y[s] == 1).astype(int)}).groupby(["c", "b"])["td"].sum()
    cbar = v.groupby(level=0).mean()
    return {int(k): {"centre": float(c), "ucl": float(c + 3 * np.sqrt(c))} for k, c in cbar.items()}


def comp_switch(rel, y, cal_day, board, comp, rows, lim, hold):
    new = rel.copy(); sent = np.zeros(len(y), bool); alarms = 0
    r = rows
    df = pd.DataFrame({"i": r, "c": comp[r], "b": board[r], "d": cal_day[r], "conf": (y[r] == 1) & ~rel[r]})
    for c, g in df.groupby("c", sort=False):
        pts = g.groupby("b", sort=True).agg(conf=("conf", "sum"), d=("d", "first"))
        ucl = lim.get(int(c), {"ucl": 0.0})["ucl"]
        al = np.flatnonzero(pts["conf"].to_numpy() > ucl)
        if not len(al):
            continue
        alarms += len(al)
        bids = pts.index.to_numpy(); days = pts["d"].to_numpy(); man = np.zeros(len(bids), bool)
        for p in al:
            if hold == "day":
                man[p:][days[p:] == days[p]] = True
            else:
                man[p:p + hold + 1] = True
        idx = g["i"].to_numpy()[np.isin(g["b"].to_numpy(), bids[man])]
        sent[idx] = True
    new[sent] = False
    return new, alarms, sent


def main(half, path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    n = len(y)
    df = pd.read_csv(path, usecols=["timestamp", "meta_feat1"])
    board = df["timestamp"].factorize()[0][:n]; comp = df["meta_feat1"].to_numpy()[:n]
    lim = phase1(y, cal_day, board, comp)
    bl = json.loads(Path("results/p5_spc_sample_dev.json").read_text())
    ucl_board = bl["phase1"][bl["chosen"]["limit"]]
    if half == "dev":
        kw = dict(start_day=T0_DEV); rows = np.flatnonzero(cal_day[:n_dev] >= T0_DEV); grid = HOLDS
    else:
        grid = [json.loads(Path("results/p5_spc_component_dev.json").read_text())["chosen"]["hold"]]
        kw = dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev); rows = np.arange(n_dev, n)
    res = {"half": half, "phase1_codes": len(lim), "phase1": lim, "settings": []}
    base = {}
    for seed in range(5):
        rel = np.zeros(n, bool)
        rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, **SYSTEM, **kw)
        b_rel, _, b_off, _ = board_switch(rel, y, board, rows, ucl_board, "1 above UCL", 0)
        base[seed] = (rel, b_rel, [r["T"] for r in rec])
    for hold in ["model alone", "board chart only"] + grid:
        runs = []
        for seed in range(5):
            rel, b_rel, Ts = base[seed]
            if hold == "model alone":
                new, al = rel, 0
            elif hold == "board chart only":
                new, al = b_rel, 0
            else:
                new, al, _ = comp_switch(b_rel, y, cal_day, board, comp, rows, lim, hold)
            w = windows(new, y, cal_day, rows, Ts)
            yt, rt = y[rows], new[rows]
            dd = pd.DataFrame({"day": cal_day[rows], "td": yt == 1, "missed": rt & (yt == 1), "released": rt & (yt == 0),
                               "fc": yt == 0}).groupby("day").sum()
            runs.append({"seed": seed, "windows": w, "periods": periods(w), "alarms": int(al),
                         "manual_vs_model_pct": 100 * (rel[rows] & ~new[rows]).mean(),
                         "missed_pct": 100 * (rt & (yt == 1)).sum() / (yt == 1).sum(),
                         "released_pct": 100 * (rt & (yt == 0)).sum() / (yt == 0).sum(),
                         "days": {"day": dd.index.astype(int).tolist(),
                                  **{k: dd[k].astype(int).tolist() for k in ("td", "missed", "released", "fc")}}})
        td = np.array(runs[0]["days"]["td"]); M = np.array([r["days"]["missed"] for r in runs])
        pct = 100 * M / np.maximum(td, 1)
        s = {"hold": hold, "days_over_1": int((pct > 1).any(0).sum()), "worst_day": float(pct.max()),
             "worst_missed": max(p["missed_pct"] for r in runs for p in r["periods"]),
             "missed": float(np.mean([r["missed_pct"] for r in runs])),
             "released": float(np.mean([r["released_pct"] for r in runs])),
             "manual_vs_model": float(np.mean([r["manual_vs_model_pct"] for r in runs])),
             "alarms": float(np.mean([r["alarms"] for r in runs])), "runs": runs}
        res["settings"].append(s)
        print(half, hold, "days>1%% %d worst day %.1f worst period %.2f missed %.2f released %.2f extra manual %.2f %% alarms %.0f"
              % (s["days_over_1"], s["worst_day"], s["worst_missed"], s["missed"], s["released"], s["manual_vs_model"],
                 s["alarms"]), flush=True)
    if half == "dev":
        pick = min(res["settings"][2:], key=lambda s: (s["days_over_1"], round(s["worst_day"], 6),
                                                       round(s["worst_missed"], 6), -s["released"]))
        res["chosen"] = {"hold": "day", "data_pick": pick["hold"],
                         "criterion": "fewest days above 1 %, worst day, worst period, release: all tie at 0 days, so "
                                      "the hold is set by the SPC reaction plan (manual until the end of the day)"}
        print("chosen", res["chosen"])
    Path(f"results/p5_spc_component_{half}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
