"""P5 application layer: manual review workload at the inspection station (test half, frozen system, 5 seeds).

Review time = boards reviewed x seconds per board + calls reviewed x seconds per call.
Before: every AOI call (and so every board) goes to the operator. After: the model releases calls; a random 10 %
audit sample of released calls still goes to the operator for labelling, so it counts as review work too. A board
is reviewed unless all its calls are released and none of them is audited. Both model-only and model + per-board
SPC (results/p5_spc_sample_dev.json, frozen) are saved to results/p5_workload.json. 20 s per call is the main
value (no time study exists for this line; published values range from a few seconds to 42-55 s, see
docs/results_story.md P5.11); 10 s per board handling is our assumption.

Usage: python scripts/p5_workload.py  -> results/p5_workload.json, docs/img/p5/13_review_workload.png
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src")); sys.path.insert(0, str(R / "scripts"))
from p4_sim import load, simulate
from p5_spc import FOREST, SYSTEM
from p5_spc_sample import phase1, switch

SEC_CALL, SEC_BOARD, SENS = 20, 10, [5, 20, 45, 60]
path = str(R / "data/dataset.csv")
X, y, cal_day, n_dev = load(path); n = len(y)
board = pd.read_csv(path, usecols=["timestamp"])["timestamp"].factorize()[0][:n]
ch = json.loads((R / "results/p5_spc_sample_dev.json").read_text())["chosen"]
ucl = phase1(y, cal_day, board)[ch["limit"]]
rows = np.arange(n_dev, n); b = board[rows]; bd = pd.Series(cal_day[rows]).groupby(b).first()
frames_spc, frames_mod = [], []
for seed in range(5):
    rel = np.zeros(n, bool)
    aud = np.zeros(n, bool)
    rec = simulate(X, y, cal_day, n_dev, seed=seed, forest=FOREST, out_rel=rel, out_audit=aud,
                   start_day=int(cal_day[n_dev]), n_end=n, first_row=n_dev, **SYSTEM)
    new = switch(rel, y, board, rows, ucl, ch["rule"], ch["hold"])[0]
    rev_spc = (~new[rows]) | aud[rows]
    rev_mod = (~rel[rows]) | aud[rows]
    g = pd.DataFrame({
        "n": 1,
        "aud": aud[rows].astype(int),
        "rev_spc": rev_spc.astype(int),
        "rev_mod": rev_mod.astype(int),
    }).groupby(b).sum()
    day_arr = bd.loc[g.index].to_numpy()
    frames_spc.append(pd.DataFrame({
        "day": day_arr, "boards_before": 1, "boards_after": (g.rev_spc > 0).astype(int),
        "calls_before": g.n, "calls_after": g.rev_spc, "audit_calls": g.aud,
    }).groupby("day").sum())
    frames_mod.append(pd.DataFrame({
        "day": day_arr, "boards_before": 1, "boards_after": (g.rev_mod > 0).astype(int),
        "calls_before": g.n, "calls_after": g.rev_mod, "audit_calls": g.aud,
    }).groupby("day").sum())
    td = y[rows] == 1
    print(f"seed {seed}: missed={100*(rel[rows]&td).sum()/td.sum():.6f}% "
          f"released={100*(rel[rows]&~td).sum()/(~td).sum():.6f}% "
          f"aud={int(aud[rows].sum())} ts={[round(r['t'], 8) for r in rec]}", flush=True)

def summarize(D):
    hours = lambda c, B, C: (D[B] * SEC_BOARD + D[C] * c) / 3600
    return {
        "per_day_mean": {k: float(D[k].mean()) for k in D.columns},
        "daily": {"day": D.index.astype(int).tolist(), **{k: D[k].round(1).tolist() for k in D.columns}},
        "sensitivity": [{
            "sec_per_call": c,
            "hours_before": float(hours(c, "boards_before", "calls_before").mean()),
            "hours_after": float(hours(c, "boards_after", "calls_after").mean()),
            "saved_per_day": float((hours(c, "boards_before", "calls_before") - hours(c, "boards_after", "calls_after")).mean()),
            "shifts_8h_per_day": float((hours(c, "boards_before", "calls_before") - hours(c, "boards_after", "calls_after")).mean() / 8),
        } for c in SENS],
    }

D = sum(frames_spc) / 5
Dm = sum(frames_mod) / 5
hours = lambda D_, c, B, C: (D_[B] * SEC_BOARD + D_[C] * c) / 3600
out = {
    "sec_per_call": SEC_CALL,
    "sec_per_board": SEC_BOARD,
    "audit": SYSTEM["audit"],
    "days": int(len(D)),
    **summarize(D),
    "model_only": summarize(Dm),
}
(R / "results/p5_workload.json").write_text(json.dumps(out, indent=1))
print("=== model + per-board SPC (incl. 10 % audit) ===")
print("per_day_mean:", out["per_day_mean"])
for s in out["sensitivity"]:
    print(s)
print("=== model only (incl. 10 % audit) ===")
print("per_day_mean:", out["model_only"]["per_day_mean"])
for s in out["model_only"]["sensitivity"]:
    print(s)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H0, H1 = hours(D, SEC_CALL, "boards_before", "calls_before"), hours(D, SEC_CALL, "boards_after", "calls_after")
fig, ax = plt.subplots(2, 1, figsize=(11, 6.2), gridspec_kw={"height_ratios": [3, 1.4]}, sharex=True)
x = np.arange(len(D))
ax[0].bar(x, H0, color="#c9d1cd", label="before: operator checks every AOI call")
ax[0].bar(x, H1, color="#0f5a3a", width=.55, label="model + per-board SPC (incl. 10 % audit)")
ax[0].set_ylabel("review hours per day"); ax[0].legend(frameon=False, loc="upper left")
ax[0].set_title(f"Manual review workload, test half, mean of 5 seeds, incl. 10 % audit ({SEC_CALL} s per call, {SEC_BOARD} s per board)\n"
                f"{H0.mean():.1f} -> {H1.mean():.1f} h per day: saved {(H0 - H1).mean():.1f} h/day ({100 * (1 - H1.sum() / H0.sum()):.0f} %), "
                f"{(H0 - H1).mean() / 8:.2f} shifts of 8 h", loc="left", fontsize=11)
ax[1].bar(x, D.boards_before, color="#c9d1cd"); ax[1].bar(x, D.boards_after, color="#0f5a3a", width=.55)
ax[1].set_ylabel("boards reviewed\nper day"); ax[1].set_xticks(x[::2]); ax[1].set_xticklabels(D.index[::2]); ax[1].set_xlabel("production day")
ax[1].text(.99, .9, f"boards: {D.boards_before.mean():.0f} -> {D.boards_after.mean():.0f} per day "
           f"(-{100 * (1 - D.boards_after.sum() / D.boards_before.sum()):.1f} %)", transform=ax[1].transAxes, ha="right", va="top")
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(R / "docs/img/p5/13_review_workload.png", dpi=160)
