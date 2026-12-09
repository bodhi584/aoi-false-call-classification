"""P5: daily and hourly release and miss rates of the frozen model on the test half (same run as p5_final_test.py).

Production is run and decided day by day, so P5 starts from the daily picture, not from the average.
Per calendar day and seed, and per hour of the day and seed: true defects, missed true defects, false calls,
released false calls. Hours come from the (anonymised) timestamps; the time of day is kept by the data set.
The window records must equal results/p5_final_test.json; the script stops if they do not.
Output: results/p5_daily.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import load, simulate  # noqa: E402

SYSTEM = {"interval": 14, "window": None, "m": 500, "rule": "np", "audit": 0.1}
FOREST = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
OUT = Path("results/p5_daily.json")


def main(path="data/dataset.csv"):
    X, y, cal_day, n_dev = load(path)
    n = len(y)
    stored = {r["seed"]: r["windows"] for r in json.load(open("results/p5_final_test.json"))["runs"]}
    days = np.unique(cal_day[n_dev:])
    hour = pd.to_datetime(pd.read_csv(path, usecols=["timestamp"])["timestamp"]).dt.hour.to_numpy()[n_dev:]
    slot = cal_day[n_dev:] * 24 + hour                       # one slot per production hour
    slots = np.unique(slot)
    res = {"days": days.tolist(), "hours": [[int(x // 24), int(x % 24)] for x in slots], "runs": []}
    for seed in range(5):
        rel = np.zeros(n, bool)
        rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, start_day=int(cal_day[n_dev]),
                       n_end=n, first_row=n_dev, out_rel=rel, **SYSTEM)
        if [(r["missed"], r["released"]) for r in rec] != [(r["missed"], r["released"]) for r in stored[seed]]:
            sys.exit(f"seed {seed}: records differ from the stored final test")
        d = cal_day[n_dev:]; yt = y[n_dev:]; rt = rel[n_dev:]
        run = {"seed": seed, "td": [], "missed": [], "fc": [], "released": []}
        for day in days:
            s = d == day
            run["td"].append(int((yt[s] == 1).sum())); run["missed"].append(int((rt[s] & (yt[s] == 1)).sum()))
            run["fc"].append(int((yt[s] == 0).sum())); run["released"].append(int((rt[s] & (yt[s] == 0)).sum()))
        h = {"td": [], "missed": [], "fc": [], "released": []}
        for x in slots:
            s_ = slot == x
            h["td"].append(int((yt[s_] == 1).sum())); h["missed"].append(int((rt[s_] & (yt[s_] == 1)).sum()))
            h["fc"].append(int((yt[s_] == 0).sum())); h["released"].append(int((rt[s_] & (yt[s_] == 0)).sum()))
        run["hourly"] = h
        res["runs"].append(run)
        print(seed, "ok", flush=True)
    OUT.write_text(json.dumps(res))


if __name__ == "__main__":
    main(*sys.argv[1:])
