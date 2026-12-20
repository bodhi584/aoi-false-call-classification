"""Step 1 of 2 for the web line simulation (docs/line_sim_model/). Then run scripts/line_sim_pack.py.
Export replay data for the model-only web line simulation (test half, frozen P5 system, seed 0, incl. 10 % audit)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
TMP = R / "results" / "line_sim_tmp"; TMP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from p4_sim import load, simulate
from p5_spc import FOREST, SYSTEM
from p5_spc_sample import phase1, switch

path = str(R / "data/dataset.csv")
X, y, cal_day, n_dev = load(path)
n = len(y)
df = pd.read_csv(path, usecols=["timestamp", "meta_feat1", "meta_feat2", "meta_feat3", "meta_feat4", "inspection_type"])
ts = pd.to_datetime(df["timestamp"])
board = df["timestamp"].factorize()[0][:n]
lim = phase1(y, cal_day, board)
ch = json.loads((R / "results/p5_spc_sample_dev.json").read_text())["chosen"]
print("chosen", ch, "UCL", lim[ch["limit"]])
rows = np.arange(n_dev, n)
kw = dict(start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev)
out = {"phase1": {k: lim[k] for k in ("centre", "c-chart", "boards")}, "chosen": ch, "seeds": []}
for seed in [0]:
    rel = np.zeros(n, bool); aud = np.zeros(n, bool); sc = np.full(n, np.nan)
    rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, out_audit=aud, out_score=sc, **SYSTEM, **kw)
    new, al, off, pts = switch(rel, y, board, rows, lim[ch["limit"]], ch["rule"], ch["hold"])
    np.savez_compressed(TMP / f"seed{seed}.npz", rel=rel[rows], aud=aud[rows], new=new[rows], score=sc[rows])
    out["seeds"].append({"seed": seed, "windows": [{"T": r["T"], "t": r["t"]} for r in rec]})
    print("seed", seed, "done", "aud", int(aud[rows].sum()), flush=True)
np.savez_compressed(TMP / "meta.npz", y=y[rows], cal_day=cal_day[rows], board=board[rows],
                    sec=(ts.dt.hour * 3600 + ts.dt.minute * 60 + ts.dt.second).to_numpy()[rows],
                    comp=df["meta_feat4"].to_numpy()[rows], itype=df["inspection_type"].to_numpy()[rows])
(TMP / "meta.json").write_text(json.dumps(out, indent=1))
