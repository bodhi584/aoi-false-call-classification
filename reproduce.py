"""Reproduce every result of this project from the raw data, with one command.

    pip install -r requirements.txt
    python reproduce.py            # quick (about 5 min): data, tests, one spot check, all tables and figures
    python reproduce.py --full     # everything from scratch (many hours), then compares with the committed results

Data: the Siemens AOI data set (Pfab et al. 2024, CC BY-NC 3.0, Mendeley Data, DOI 10.17632/99jzmh9658.2)
is downloaded by scripts/download_data.py and checked by SHA-256. It is not stored in the repository.

--full runs all experiment scripts in their original order into results/ and keeps the committed files in
results_committed/ for the comparison. The P4 experiments use the development half (data days 1-64) only. The P5
scripts re-run the final test with the frozen code and seeds; this reproduces the same evaluation, it is not a new
test (nothing is tuned).
"""
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# experiment scripts in the order they were run; each writes one result file
EXPERIMENTS = [
    ("scripts/p4_data_prep.py", "p4_data_prep.json"),
    ("scripts/p4_run_dev.py", "p4_dev_runs.json"),          # Exp 1, also fixes T0 used by the later scripts
    ("scripts/p4_run_rules.py", "p4_dev_rules.json"),       # Exp 2
    ("scripts/p4_run_cap.py", "p4_dev_cap.json"),           # Exp 3
    ("scripts/p4_run_forest.py", "p4_dev_forest.json"),     # Exp 4
    ("scripts/p4_run_confirm.py", "p4_dev_confirm.json"),   # Exp 5
    ("scripts/p4_run_system2.py", "p4_dev_system2.json"),   # Exp 6
    ("scripts/p4_feature_importance.py", "p4_feature_importance.json"),
    ("scripts/p4_run_models.py", "p4_dev_models.json"),     # Exp 7
    ("scripts/p4_run_proof.py", "p4_dev_proof.json"),       # Exp 8
    ("scripts/p4_root_cause.py", "p4_root_cause.json"),
    ("scripts/p4_run_sweep.py", "p4_dev_sweep.json"),       # Exp 9
    ("scripts/p4_run_features.py", "p4_dev_features.json"), # Exp 10
    ("scripts/p4_why.py", "p4_why.json"),                   # diagnosis of the failing settings
    ("scripts/p5_final_test.py", "p5_final_test.json"),     # P5: final test of the frozen model (test half)
    ("scripts/p5_analysis.py", "p5_analysis.json"),         # P5: threshold sets, misses, baselines (after the test)
    ("scripts/p5_daily.py", "p5_daily.json"),               # P5: release and miss per production day
    ("scripts/p5_spc.py dev", "p5_spc_dev.json"),           # P5 SPC, one point per 10 min: rule chosen on dev
    ("scripts/p5_spc.py test", "p5_spc_test.json"),         #   ... run once on the test half
    ("scripts/p5_board.py dev", "p5_board_dev.json"),       # P5 board rule: k chosen on dev
    ("scripts/p5_board.py test", "p5_board_test.json"),     #   ... run once on the test half
    ("scripts/p5_spc_sample.py dev", "p5_spc_sample_dev.json"),    # P5 SPC, one point per board: chosen on dev
    ("scripts/p5_spc_sample.py test", "p5_spc_sample_test.json"),  #   ... run once on the test half
    ("scripts/p5_spc_component.py dev", "p5_spc_component_dev.json"),    # P5 SPC per component code: dev
    ("scripts/p5_spc_component.py test", "p5_spc_component_test.json"),  #   ... run once on the test half
    ("scripts/p5_board_release.py dev", "p5_board_release_dev.json"),    # P5.11 board-level release: dev
    ("scripts/p5_board_release.py test", "p5_board_release_test.json"),  #   ... run once on the test half
    ("scripts/p5_workload.py", "p5_workload.json"),                     # P5.11 operator workload
]
REPORTS = ["scripts/make_results_tables.py", "scripts/make_results_figures.py", "scripts/make_p5_figures.py"]


def run(args):
    print(">", " ".join(str(a) for a in args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def summary(path):
    """Per setting: worst missed % and mean released % (the two numbers every decision rests on)."""
    d = json.loads(Path(path).read_text())
    if "runs" not in d:
        return {}
    g = defaultdict(list)
    for r in d["runs"]:
        recs = r.get("windows") or r.get("days")
        if not recs or "periods" not in r:
            continue
        key = json.dumps({k: r[k] for k in ("model", "name", "param", "value") if k in r}
                         or r.get("setting", {}), sort_keys=True, default=str)
        rel = 100 * sum(w["released"] for w in recs) / sum(w["fc"] for w in recs)
        g[key].append((max(p["missed_pct"] for p in r["periods"]), rel))
    return {k: (max(a for a, _ in v), sum(b for _, b in v) / len(v)) for k, v in g.items()}


def compare(old_dir, new_dir):
    print("\nComparison with the committed results (largest difference per file, percentage points):")
    ok = True
    for _, name in EXPERIMENTS:
        a, b = Path(old_dir, name), Path(new_dir, name)
        if not (a.exists() and b.exists()):
            continue
        sa, sb = summary(a), summary(b)
        common = set(sa) & set(sb)
        if not common:
            print(f"  {name:32s} (no run records to compare)")
            continue
        dm = max(abs(sa[k][0] - sb[k][0]) for k in common)
        dr = max(abs(sa[k][1] - sb[k][1]) for k in common)
        flag = "same" if dm < 0.01 and dr < 0.01 else "DIFFERENT"
        ok &= flag == "same"
        print(f"  {name:32s} settings {len(common):3d}  worst missed Δ {dm:.3f}  released Δ {dr:.3f}  {flag}")
    print("\nAll identical." if ok else "\nSome numbers differ: check library versions against requirements.txt.")


def spot_check():
    """One run of the frozen model (seed 0, development half), compared with the committed record."""
    sys.path.insert(0, str(ROOT / "src"))
    from p4_sim import load, periods, simulate
    X, y, cal_day, n_dev = load(str(ROOT / "data/dataset.csv"))
    forest = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}
    rec = simulate(X, y, cal_day, n_dev, start_day=40, interval=14, window=None, m=500, rule="np", audit=0.1,
                   seed=0, forest=forest)
    committed = [r for r in json.loads((ROOT / "results/p4_dev_forest.json").read_text())["runs"]
                 if r["seed"] == 0 and r["setting"]["forest"] == forest][0]
    same = [(w["missed"], w["released"]) for w in rec] == [(w["missed"], w["released"]) for w in committed["windows"]]
    print("Spot check, frozen model seed 0:", [round(p["missed_pct"], 2) for p in periods(rec)],
          "->", "identical to the committed result" if same else "DIFFERENT from the committed result")
    return same


def main():
    full = "--full" in sys.argv
    run([PY, "scripts/download_data.py"])
    run([PY, "-m", "pytest", "-q"])
    if full:
        backup = ROOT / "results_committed"
        if not backup.exists():
            shutil.copytree(ROOT / "results", backup)
        for _, name in EXPERIMENTS:
            (ROOT / "results" / name).unlink(missing_ok=True)
        for script, _ in EXPERIMENTS:
            run([PY, *script.split()])
    else:
        spot_check()
    for script in REPORTS:
        run([PY, script])
    if full:
        compare(ROOT / "results_committed", ROOT / "results")
    print("\nDone. Tables: docs/results_tables.md · figures: docs/img/ · story: docs/results_story.md")


if __name__ == "__main__":
    main()
