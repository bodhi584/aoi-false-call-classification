"""All tables of P4 (model selection on the development half, data days 1-64) and P5 (final test on the test half,
data days 64-101, and its analysis), from the result files.

Output: docs/results_tables.md (every number in docs/results_story.md comes from this file).
Definitions: missed % = released true defects / true defects; released % = released false calls / false calls;
a period = consecutive data with >= 299 true defects; "worst missed" = maximum over all periods and all seeds;
"released" = released false calls / false calls over the whole run, mean of the seeds.
A setting PASSES if worst missed <= 1 %. Among passing settings the highest released share wins.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from p4_sim import load  # noqa: E402

R = Path("results")
OUT = []


def j(name):
    return json.loads((R / name).read_text())


def table(title, head, rows, note=None):
    OUT.append(f"\n### {title}\n")
    if note:
        OUT.append(note + "\n")
    OUT.append("| " + " | ".join(head) + " |")
    OUT.append("|" + "---|" * len(head))
    for r in rows:
        OUT.append("| " + " | ".join(str(c) for c in r) + " |")


def f2(x):
    return f"{x:.2f}"


def summarise(runs, key, recs="windows"):
    g = defaultdict(list)
    for r in runs:
        rel = 100 * sum(w["released"] for w in r[recs]) / sum(w["fc"] for w in r[recs])
        g[key(r)].append((max(p["missed_pct"] for p in r["periods"]), rel,
                          np.mean([p["missed_pct"] for p in r["periods"]])))
    out = []
    for k, v in g.items():
        out.append((k, max(a for a, _, _ in v), np.mean([b for _, b, _ in v]), min(b for _, b, _ in v),
                    max(b for _, b, _ in v), np.mean([c for _, _, c in v]), len(v)))
    return sorted(out, key=lambda r: (r[1] > 1, -r[2]))


def rows_of(s, chosen=None):
    return [[("**" + str(k) + "**") if k == chosen else k, f2(mm), "yes" if mm <= 1 else "no", f2(rel),
             f"{f2(lo)}–{f2(hi)}", f2(mean_m), n] for k, mm, rel, lo, hi, mean_m, n in s]


HEAD = ["setting", "worst missed %", "passes ≤ 1 %", "released % (mean)", "released % (min–max seeds)",
        "missed % (mean of periods)", "seeds"]


def sys_name(s):
    it = "train once" if s["interval"] is None else f"every {s['interval']} d"
    w = "all history" if s.get("window") is None else f"last {s['window']} d"
    cap = f", cap {s['cap']}/day" if s.get("cap") else ""
    grp = ", one threshold per inspection type" if s.get("per_type") or s.get("groups") else ""
    return f"{s['rule'].upper()}, {it}, {w}, m {s['m']}, audit {int(100 * s['audit'])} %{cap}{grp}"


def forest_name(f):
    samp = "1:1" if f["sampling_strategy"] == "all" else f"ratio {f['sampling_strategy']}"
    return f"{f['n_estimators']} trees, max_features {f['max_features']}, min leaf {f['min_samples_leaf']}, {samp}"


def data_tables():
    d, p = j("data_facts.json"), j("p4_data_prep.json")
    X, y, cal_day, n_dev = load("data/dataset.csv")
    table("D1 Data facts", ["fact", "value", "source"], [
        ["joints (AOI calls)", f"{d['joints']:,}", "data_facts.json"],
        ["boards", f"{d['boards']:,}", "data_facts.json"],
        ["days with data / calendar days", f"{d['days_with_data']} / {d['calendar_days']}", "data_facts.json"],
        ["true defects (joints)", f"{d['true_defect_joints']:,} ({d['true_defect_share_of_joints_pct']} %)", "data_facts.json"],
        ["columns: measurements + categorical", f"{p['measurements']} + {p['categorical']}", "p4_data_prep.json"],
        ["inputs after one-hot", p["inputs_after_one_hot"], "p4_data_prep.json"],
        ["missing values", p["missing_values"], "p4_data_prep.json"],
        ["constant measurements", len(p["constant_measurements"]), "p4_data_prep.json"],
        ["duplicate rows (kept)", f"{p['duplicate_rows']:,}", "p4_data_prep.json"],
        ["component codes (meta_feat1) only in test half", p["meta_feat1_codes_only_in_test_half"], "p4_data_prep.json"],
        ["drift: AUROC first vs last 30 % of days", d["drift_test_auroc_first_vs_last_30pct_days"], "data_facts.json"],
    ])
    n = len(y)
    table("D2 Split (same as [7]: first half of the rows / second half)", ["part", "rows", "data days", "calendar days",
          "true defects", "false calls", "use"], [
        ["development", f"{n_dev:,}", "1–64", f"{cal_day[0]}–{cal_day[n_dev - 1]}", f"{int(y[:n_dev].sum()):,}",
         f"{int((y[:n_dev] == 0).sum()):,}", "all design, tuning and selection"],
        ["test", f"{n - n_dev:,}", "64–101", f"{cal_day[n_dev]}–{cal_day[-1]}", f"{int(y[n_dev:].sum()):,}",
         f"{int((y[n_dev:] == 0).sum()):,}", "final test of the frozen model (P5)"],
    ], note="Day 64 is split between the halves (row order). P4 models and tunes on the development half only.")
    k = {m: None for m in (299, 500, 750, 1000)}
    from p4_sim import np_rank
    table("D3 Neyman–Pearson rank k (≤ 1 % missed with 95 % confidence) [14, Alg. 1]",
          ["threshold-set size m", "k (k-th lowest score is the threshold)", "plain 1 % quantile rank"],
          [[m, np_rank(m), int(np.floor(0.01 * m)) + 1] for m in k])


def p4_tables():
    runs = j("p4_dev_runs.json")["runs"]
    table("P4-1 Experiment 1: system parameters S1–S3, S5 (default forest), 40 settings × 5 seeds", HEAD,
          rows_of(summarise(runs, lambda r: sys_name(r["setting"]))),
          note="Development half, T0 = calendar day 40, periods from 14-day windows. Source: results/p4_dev_runs.json")
    table("P4-2 Experiment 2: threshold rules (weekly retraining, all history, m 299, audit 100 %)", HEAD,
          rows_of(summarise(j("p4_dev_rules.json")["runs"], lambda r: sys_name(r["setting"]))),
          note="CV = method of [7] (5-fold, recall ≥ 0.99, mean); HALF = classical 0.5 cut. Source: results/p4_dev_rules.json")
    table("P4-3 Experiment 3: day cap and per-type thresholds (observation only, not in the P3 plan)", HEAD,
          rows_of(summarise(j("p4_dev_cap.json")["runs"], lambda r: sys_name(r["setting"]))),
          note="Source: results/p4_dev_cap.json")
    best = forest_name({"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"})
    table("P4-4 Experiment 4: forest parameters F1–F4 on the chosen system (14 d, all history, m 500, audit 10 %)", HEAD,
          rows_of(summarise(j("p4_dev_forest.json")["runs"], lambda r: forest_name(r["setting"]["forest"])), best),
          note="Source: results/p4_dev_forest.json")
    table("P4-5 Experiment 5: system re-check with the tuned forest", HEAD,
          rows_of(summarise(j("p4_dev_confirm.json")["runs"], lambda r: sys_name(r["setting"]))),
          note="Source: results/p4_dev_confirm.json")
    table("P4-6 Experiment 6: threshold-set size m (S3) and audit share (S5) with the tuned forest", HEAD,
          rows_of(summarise(j("p4_dev_system2.json")["runs"], lambda r: sys_name(r["setting"]))),
          note="Source: results/p4_dev_system2.json")
    table("P4-9 Experiment 7: model choice and confidence S4, same system", HEAD,
          rows_of(summarise(j("p4_dev_models.json")["runs"], lambda r: r["model"]), "BRF (frozen)"),
          note="Every 14 d, all history, m 500, audit 10 %, NP 95 % unless stated; only the model changes. WRF = RF with "
               "class_weight balanced_subsample. NP 90 % gives the same rank k = 2 as 95 % for m = 500 (identical to "
               "the frozen model). Development half only. "
               "Source: results/p4_dev_models.json")
    table("P4-10 Experiment 8: threshold rules and retraining schedules on the frozen system", HEAD,
          rows_of(summarise(j("p4_dev_proof.json")["runs"], lambda r: r["name"])),
          note="Tuned BRF, every 14 d, all history, m 500, audit 10 %, NP 95 % unless stated. Development half only. "
               "Source: results/p4_dev_proof.json")
    fe = j("p4_dev_features.json")
    frozen = [r for r in j("p4_dev_forest.json")["runs"] if r["setting"]["forest"] ==
              {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 5, "sampling_strategy": "all"}]
    runs = [dict(r, k=str(r["k"])) for r in fe["runs"]] + [dict(r, k="all 75") for r in frozen]
    def lab(k):
        if k == "all 75":
            return "all 75 features, 206 inputs (frozen)"
        if k.startswith("pre-T0"):
            return f"top {k.split()[1]} by pre-T0 ranking (clean)"
        return f"top {k} by development ranking (overlaps the check windows)"
    rows = rows_of(summarise(runs, lambda r: lab(r["k"])), "all 75 features, 206 inputs (frozen)")
    table("P4-12 Experiment 10: feature selection (frozen system and BRF, 5 seeds)", HEAD, rows,
          note="Features ranked by permutation importance. 'Development ranking' = [P4-7], measured on the last 20 % of "
               "the development half, which overlaps the simulation's check windows, so it favours the selected "
               "features. 'Pre-T0 ranking' uses only rows before calendar day 40 and never sees the check windows. "
               "Source: results/p4_dev_features.json")
    rt = fe["runtime"]
    table("P4-13 Run time of the frozen model", ["step", "rows", "time", "machine"],
          [["one retraining (all development history)", f"{rt['fit_rows']:,} ({rt['fit_true_defects']:,} true defects)",
            f"{rt['fit_seconds']} s", f"{rt['cpus']} CPUs"],
           ["scoring one production day", f"{rt['score_rows']:,}", f"{rt['score_seconds']} s ({rt['score_ms_per_joint']} ms per joint)",
            f"{rt['cpus']} CPUs"]],
          note="Measured once with scripts/p4_run_features.py on the cloud workspace used for all experiments.")
    tc = j("p4_tuning_curves.json")
    rows = []
    for k, pts in tc.items():
        for q in pts:
            star = q["value"] == {"min_samples_leaf": 5, "n_estimators": 300, "max_features": "sqrt", "m": 500,
                                  "interval": 14, "audit": 0.1}[k]
            rows.append([k, ("**" + str(q["value"]) + "**") if star else q["value"], f2(q["worst_missed"]),
                         "yes" if q["passes"] else "no", f2(q["released"])])
    table("P4-11 Experiment 9: tuning curves, one parameter changed at a time around the frozen model",
          ["parameter", "value (frozen in bold)", "worst missed %", "passes ≤ 1 %", "released % (mean)"], rows,
          note="Development half, 5 seeds. Points from experiments 4–8 are reused; new points in results/p4_dev_sweep.json. "
               "Summary: results/p4_tuning_curves.json")
    fi = j("p4_feature_importance.json")
    top = list(fi["all"]["importance"].items())[:10]
    table("P4-7 Feature importance (permutation, drop in average precision; one-hot groups permuted together)",
          ["rank", "feature", "importance"], [[i + 1, k, f"{v:.3f}"] for i, (k, v) in enumerate(top)],
          note=f"Fit on the first 80 % of the development half, measured on the last 20 % ({fi['rows_measure']:,} rows, "
               f"{fi['true_defects_measure']} true defects); average precision of the model {fi['all']['average_precision']:.3f}. "
               "Source: results/p4_feature_importance.json")
    rows = []
    for t in sorted(k for k in fi if k.startswith("type_")):
        it = list(fi[t]["importance"].items())[:3]
        rows.append([t.replace("type_", ""), fi[t].get("true_defects", ""), f"{fi[t]['average_precision']:.3f}",
                     ", ".join(f"{k} ({v:.3f})" for k, v in it)])
    table("P4-8 Feature importance per inspection type", ["inspection type", "true defects (measure set)",
          "average precision", "top 3 features"], rows)


def burst_tables():
    """Descriptive data analysis (no model, no tuning): burst days in the whole file, call floods in the development half."""
    import pandas as pd
    X, y, cal_day, n_dev = load("data/dataset.csv")
    df = pd.DataFrame({"d": cal_day, "y": y, "test": np.arange(len(y)) >= n_dev})
    g = df.groupby(["test", "d"]).agg(td=("y", "sum"), calls=("y", "size")).reset_index()
    rows = []
    for _, r in g[g.td >= 60].sort_values(["test", "d"]).iterrows():
        med = g[(g.test == r.test) & (g.d < r.d) & (g.d >= r.d - 14)].calls.median()
        rows.append(["test" if r.test else "development", int(r.d), int(r.td), f"{int(r.calls):,}",
                     f"{r.calls / med:.1f}" if med == med else ""])
    table("B1 Burst days (≥ 60 true defects on one calendar day)", ["half", "calendar day", "true defects",
          "AOI calls", "calls / median of previous 14 days"], rows,
          note="Descriptive data analysis of the whole file (no model, no tuning).")
    comp = pd.read_csv("data/dataset.csv", usecols=["meta_feat1"])["meta_feat1"].to_numpy()[:n_dev]
    dv = pd.DataFrame({"d": cal_day[:n_dev], "comp": comp, "y": y[:n_dev]})
    gc = dv.groupby(["d", "comp"]).agg(calls=("y", "size"), td=("y", "sum")).reset_index()
    rows = []
    for d in (41, 48, 57):
        r = gc[gc.d == d].sort_values("calls", ascending=False).iloc[0]
        past = gc[(gc.comp == r.comp) & (gc.d < d) & (gc.d >= d - 20)].calls.median()
        rows.append([d, int(r.comp), f"{int(r.calls):,}", f"{past:.0f}", f"{r.calls / past:.0f}×", int(r.td),
                     f"{100 * r.td / r.calls:.2f}"])
    table("B2 Call floods: the component with the most calls on development days 41, 48 and 57",
          ["calendar day", "component with most calls", "its calls that day", "its median calls (previous 20 days)",
           "ratio", "true defects among them", "true-defect rate %"], rows,
          note="Development half, descriptive (no model).")


def rca_tables():
    r = j("p4_root_cause.json")
    m = r["measurements"]
    sc, sw = r["strength_counts"], r["strength_counts_within_type"]
    table("RCA-1 How strong are the associations? (64 varying measurements)",
          ["strength (Cohen, by |r|)", "all rows", "best within one inspection type"],
          [[k, sc.get(k, 0), sw.get(k, 0)] for k in ("strong", "moderate", "weak", "negligible")],
          note="|r| < 0.1 negligible, 0.1–0.3 weak, 0.3–0.5 moderate, ≥ 0.5 strong. Source: results/p4_root_cause.json")
    table("RCA-2 Top 15 measurements by |Pearson r| with the class",
          ["feature", "Pearson r", "Spearman ρ", "single-feature AUROC", "mutual information", "r dev / test",
           "strength", "best r within a type (type)", "model importance rank"],
          [[d["feature"].replace("inspection_", ""), f"{d['pearson_r']:.3f}", f"{d['spearman_rho']:.3f}",
            f"{d['auroc']:.3f}", f"{d['mutual_info']:.4f}", f"{d['r_dev']:.3f} / {d['r_test']:.3f}", d["strength"],
            (f"{d['within_type_r']:.3f} ({d['within_type_best']})" if d["within_type_r"] is not None else ""),
            d["perm_rank"] or ""] for d in m[:15]],
          note="AUROC 0.5 = no separation. Model importance rank = permutation importance of the BRF [P4-7].")
    table("RCA-3 Categorical features: Cramér's V with the class",
          ["feature", "levels", "Cramér's V (all)", "dev / test", "strength", "top-5 levels hold % of all true defects"],
          [[d["feature"], d["levels"], f"{d['cramers_v']:.3f}", f"{d['cramers_v_dev']:.3f} / {d['cramers_v_test']:.3f}",
            d["strength"], d["share_of_defects_top5_levels_pct"]] for d in r["categoricals"]])
    mf = [d for d in r["categoricals"] if d["feature"] == "meta_feat1"][0]
    table("RCA-4 Component codes (meta_feat1) with the highest true-defect rate (≥ 500 joints)",
          ["component code", "joints", "true defects", "true-defect rate %", "lift vs overall " + str(r["defect_rate_pct"]) + " %"],
          [[d["level"], f"{d['joints']:,}", d["true_defects"], d["rate_pct"], d["lift"]] for d in mf["top_levels"]])
    table("RCA-5 Burst days (≥ 60 true defects): which component and inspection type dominate",
          ["calendar day", "half", "true defects", "components involved", "top component (share %)", "top inspection type (share %)"],
          [[b["day"], b["half"], b["true_defects"], b["components"], f"{b['top_component']} ({b['top_component_share_pct']})",
            f"{b['top_inspection_type']} ({b['top_type_share_pct']})"] for b in r["bursts"]],
          note=f"{r['burst_days']} of {r['days_with_defects']} days with true defects are burst days; they hold "
               f"{r['defects_in_burst_days']:,} of {r['true_defects']:,} true defects ({r['defects_in_burst_days_pct']} %).")



# ---------------------------------------------------------------- P5: final test and its analysis
def p5_eval_tables():
    r = j("p5_final_test.json")
    R_ = r["runs"]
    ref = r["ref7_brfc2"]
    m = lambda f: np.mean([f(x) for x in R_])  # noqa: E731
    tot = ["missed_pct", "released_pct", "recall", "precision", "f1"]
    table("P5-1 Whole test half, per seed", ["seed", "missed %", "released %", "recall", "precision", "F1",
          "true defects", "false calls"],
          [[x["seed"]] + [f2(x["total"][k]) if k.endswith("pct") else f"{x['total'][k]:.4f}" for k in tot]
           + [x["total"]["td"], x["total"]["fc"]] for x in R_]
          + [["**mean**"] + [f2(m(lambda x, k=k: x["total"][k])) if k.endswith("pct") else
                             f"{m(lambda x, k=k: x['total'][k]):.4f}" for k in tot] + ["", ""]],
          note="Frozen model of P4, run once on the test half (script committed before the run). Positive = true defect; "
               "predicted positive = sent to the operator. Precision and F1 are low by nature: 99 % of the AOI calls are false calls.")
    table("P5-2 Per slice of [7] (5 equal chronological row slices of the test half)",
          ["slice", "true defects", "missed % mean", "missed % max (seeds)", "released % mean",
           "[7] BRFC2 missed %", "[7] BRFC2 released %"],
          [[i + 1, R_[0]["slices"][i]["td"], f2(m(lambda x, i=i: x["slices"][i]["missed_pct"])),
            f2(max(x["slices"][i]["missed_pct"] for x in R_)), f2(m(lambda x, i=i: x["slices"][i]["released_pct"])),
            ref["missed"][i], ref["released"][i]] for i in range(5)],
          note="[7], Sect. VI, Table IV, model BRFC2, mean of 10 runs. Slice 2 holds only 39 true defects: one miss is 2.6 %.")
    np_ = min(len(x["periods"]) for x in R_)
    table("P5-3 Per period (≥ 299 true defects)", ["period", "true defects", "missed % mean",
          "missed % max (seeds)", "seeds above 1 %", "released % mean"],
          [[i + 1, R_[0]["periods"][i]["td"], f2(m(lambda x, i=i: x["periods"][i]["missed_pct"])),
            f2(max(x["periods"][i]["missed_pct"] for x in R_)),
            sum(x["periods"][i]["missed_pct"] > 1 for x in R_),
            f2(m(lambda x, i=i: x["periods"][i]["released_pct"]))] for i in range(np_)],
          note="If the true defects were i.i.d., the Neyman-Pearson rule would let at most 5 % of the periods exceed 1 % "
               "(about 0.75 of these 15 seed-periods). Measured: 6 of 15, five of them in period 2 (burst day 119).")
    n = len(R_[0]["windows"])
    table("P5-4 Per 14-day window (one retraining each)", ["window", "start (calendar day)", "true defects",
          "false calls", "training true defects", "threshold t (mean)", "t min–max (seeds)", "missed % mean", "released % mean"],
          [[i + 1, R_[0]["windows"][i]["T"], R_[0]["windows"][i]["td"], R_[0]["windows"][i]["fc"],
            int(np.mean([x["windows"][i]["train_td"] for x in R_])), f"{np.mean([x['windows'][i]['t'] for x in R_]):.3f}",
            f"{min(x['windows'][i]['t'] for x in R_):.3f}–{max(x['windows'][i]['t'] for x in R_):.3f}",
            f2(np.mean([100 * x["windows"][i]["missed"] / x["windows"][i]["td"] for x in R_])),
            f2(np.mean([100 * x["windows"][i]["released"] / x["windows"][i]["fc"] for x in R_]))] for i in range(n)])


def p5_analysis_tables():
    import pandas as pd
    a = j("p5_analysis.json")
    # P5-5 threshold sets
    rows = []
    for half in ("dev", "test"):
        runs = a["frozen"][half]
        for i, th in enumerate(runs[0]["thresholds"]):
            ts = [r["thresholds"][i]["t"] for r in runs]
            rows.append([half, th["T"], th["m"], th["k"], f"{np.mean(ts):.3f}",
                         f"{np.mean([r['thresholds'][i]['quantiles']['0.5'] for r in runs]):.2f}",
                         ", ".join(f"{c} ({n})" for c, n in th["top_components"][:3]), th["days"]])
    table("P5-5 What the threshold is computed from, at every retraining (frozen model)",
          ["half", "retraining day T", "threshold-set size m", "rank k", "t = k-th lowest score (mean of seeds)",
           "median score of the set", "largest component codes in the set (seed 0)", "most defects from one day"], rows,
          note="Fixed: the rule (latest m = 500 labelled true defects, never trained on; t = their 2nd-lowest score). "
               "Changing at every retraining: which defects are in the set, the forest, their scores, and so t. "
               "Source: results/p5_analysis.json (re-run of the frozen model; window records identical to the stored runs).")
    # P5-6 baselines
    rows = []
    fr = j("p5_final_test.json")["runs"]
    rows.append(["**frozen model** (14 d, NP 95 %)", f2(max(p["missed_pct"] for x in fr for p in x["periods"])),
                 f2(np.mean([x["total"]["missed_pct"] for x in fr])), f2(np.mean([x["total"]["released_pct"] for x in fr]))])
    for name, runs in a["baselines"].items():
        rows.append([name, f2(max(p["missed_pct"] for x in runs for p in x["periods"])),
                     f2(np.mean([x["missed_pct"] for x in runs])), f2(np.mean([x["released_pct"] for x in runs]))])
    table("P5-6 Baselines on the test half (declared comparison after the final test, 5 seeds each)",
          ["system", "worst period missed %", "missed % (whole test half, mean)", "released % (mean)"], rows,
          note="Same frozen forest and data; only the retraining or the threshold rule changes. Run after the final test "
               "to compare, not to select: the frozen model stays as it is. Train once reports 7-day windows, pooled to "
               "periods of ≥ 299 true defects like the others.")
    # P5-7 misses by component
    df = pd.read_csv("data/dataset.csv", usecols=["timestamp", "meta_feat1", "class"])
    day = (pd.to_datetime(df["timestamp"]).dt.normalize() - pd.to_datetime(df["timestamp"]).dt.normalize().iloc[0]).dt.days
    td = pd.DataFrame({"day": day, "c": df["meta_feat1"].astype(str), "y": df["class"]})
    td = td[td.y == 1]
    runs = a["frozen"]["test"]
    cnt = defaultdict(float); days_of = defaultdict(set)
    for r in runs:
        for mi in r["missed"]:
            cnt[mi["component"]] += 1 / len(runs); days_of[mi["component"]].add(mi["day"])
    total = sum(cnt.values())
    rows = []
    for c, v in sorted(cnt.items(), key=lambda kv: -kv[1])[:8]:
        first = min(days_of[c]); T = max(t for t in (84, 98, 112, 126) if t <= first)
        rows.append([c, f"{v:.1f}", f"{100 * v / total:.0f}", ", ".join(str(d) for d in sorted(days_of[c])),
                     int(((td.c == c) & (td.day >= 84)).sum()), int(((td.c == c) & (td.day < T)).sum()), T])
    table("P5-7 Where the misses come from: component codes (test half, mean of 5 seeds)",
          ["component code", "missed (mean)", "share of all misses %", "days with misses",
           "its true defects in the test half", "its true defects before the retraining", "retraining day"], rows,
          note="Defects before the retraining = all true defects of that code before T (an upper bound of the training "
               "defects). The burst of day 119 was mostly component 3 (497 of 696); its defects were caught. The misses "
               "fall on codes with few earlier defects, as on the development half (results_story section 5.7a).")


def p5_daily_tables():
    d = j("p5_daily.json"); days = d["days"]
    A = lambda k: np.array([r[k] for r in d["runs"]], float)  # noqa: E731
    td, mi, fc, re = A("td"), A("missed"), A("fc"), A("released")
    rel = 100 * re / np.maximum(fc, 1)
    rows = []
    for i, day in enumerate(days):
        rows.append([day, f"{int(fc[0, i] + td[0, i]):,}", int(td[0, i]), f"{rel[:, i].mean():.1f}",
                     f"{rel[:, i].min():.1f}–{rel[:, i].max():.1f}", f"{re[:, i].mean():,.0f}", f"{mi[:, i].mean():.1f}",
                     "–" if td[0, i] == 0 else f"{100 * mi[:, i].mean() / td[0, i]:.1f}"])
    zero = int((mi.max(0) == 0).sum())
    table("P5-8 Every production day of the test half (frozen model, 5 seeds)",
          ["calendar day", "AOI calls", "true defects", "released % (mean)", "released % (seed range)",
           "false calls released (mean)", "missed (mean)", "missed % of the day's true defects"], rows,
          note=f"{len(days)} production days. {zero} days have no miss in any seed; {len(days) - zero} days have at least one. "
               f"The released share per day has median {np.median(rel.mean(0)):.1f} % (quartiles "
               f"{np.percentile(rel.mean(0), 25):.1f}–{np.percentile(rel.mean(0), 75):.1f} %). A day with few true defects "
               "cannot show 1 %: one miss among 41 is already 2.4 %.")
    H = d["hours"]
    h = lambda k: np.array([r["hourly"][k] for r in d["runs"]], float)  # noqa: E731
    htd, hmi, hfc, hre = h("td"), h("missed"), h("fc"), h("released")
    tot = hmi.mean(0).sum()
    calls = hfc[0] + htd[0]; sent = calls - hre.mean(0); hrel = 100 * hre.mean(0) / np.maximum(hfc[0], 1)
    table("P5-10 Every production hour of the test half, summarised (frozen model, mean of 5 seeds)",
          ["quantity", "value"],
          [["production hours", len(H)], ["hours with at least one true defect", int((htd[0] > 0).sum())],
           ["hours with a miss in any seed", int((hmi.max(0) > 0).sum())],
           ["hours with ≥ 1 miss on average", int((hmi.mean(0) >= 1).sum())],
           ["AOI calls per hour, median (90th percentile)", f"{np.median(calls):.0f} ({np.percentile(calls, 90):.0f})"],
           ["still sent to the operator per hour, median (90th percentile)", f"{np.median(sent):.0f} ({np.percentile(sent, 90):.0f})"],
           ["false calls released per hour %, median (quartiles)",
            f"{np.median(hrel):.1f} ({np.percentile(hrel, 25):.1f}–{np.percentile(hrel, 75):.1f})"],
           ["hours with nothing released", int((hre.mean(0) == 0).sum())],
           ["hours with more than 50 % released", int((hrel > 50).sum())]],
          note="Source: results/p5_daily.json (hourly records). Figure: docs/img/p5/10_hourly_overview.png.")
    order = np.argsort(-hmi.mean(0))[:8]
    table("P5-9 The production hours with the most misses (test half, mean of 5 seeds)",
          ["calendar day", "hour", "true defects in the hour", "missed (mean)", "share of all misses %",
           "cumulative share %", "false calls released in the hour %"],
          [[H[i][0], f"{H[i][1]:02d}:00", int(htd[0, i]), f"{hmi[:, i].mean():.1f}", f"{100 * hmi[:, i].mean() / tot:.0f}",
            f"{100 * hmi[:, order[:k + 1]].mean(0).sum() / tot:.0f}", f"{100 * hre[:, i].mean() / max(hfc[0, i], 1):.0f}"]
           for k, i in enumerate(order)],
          note=f"{len(H)} production hours in the test half. The hour of the anonymised timestamp is kept by the data set.")


def p5_spc_tables():
    t10d, t10, bd, bt = j("p5_spc_dev.json"), j("p5_spc_test.json"), j("p5_board_dev.json"), j("p5_board_test.json")
    sd, st = j("p5_spc_sample_dev.json"), j("p5_spc_sample_test.json")
    f = lambda v: f"{v:.2f}"  # noqa: E731
    rows = []
    for half, src, name in [("dev", t10d, "10-min"), ("dev", sd, "board"), ("test", t10, "10-min"), ("test", st, "board")]:
        for s in src["settings"]:
            label = ("frozen model alone" if s["rule"] == "none" else
                     f"{s['rule']}, hold {s['hold']} min" if name == "10-min" else
                     f"{s['limit']}, {s['rule']}, hold {s['hold']} boards")
            if s["rule"] == "none" and (name == "board"):
                continue
            ch = src.get("chosen", {}) if half == "dev" else {}
            mark = " **(chosen)**" if ch and s["rule"] == ch["rule"] and s["hold"] == ch["hold"] and \
                s.get("limit", ch.get("limit")) == ch.get("limit") else ""
            alarms = np.mean([r["alarms"] for r in s["runs"]])
            manual = np.mean([r["manual_share_pct"] for r in s["runs"]])
            rows.append([half, "per 10 min" if name == "10-min" else "per board", label + mark, f(s["worst_missed"]),
                         f(s["missed"]), f(s["released"]), f"{alarms:.0f}", f"{manual:.2f}"])
    table("P5-11 SPC switch to manual: rule fixed on the development half, run once on the test half (5 seeds)",
          ["half", "one chart point", "setting", "worst period missed %", "missed %", "released %", "alarms (mean)",
           "joints sent to manual by the chart %"], rows,
          note="Point = operator-confirmed true defects (10-min version: of rare component codes) per 10-minute bucket or "
               f"per inspected board. Phase I = days before 40. Per-board c-chart: c = {sd['phase1']['centre']:.3f}, "
               f"UCL = {sd['phase1']['c-chart']:.2f}; empirical 99.73 % limit = {sd['phase1']['empirical']:.0f}. "
               "10-min version chosen by the P4 rule; per-board version chosen safety first (lowest worst period, then "
               f"release) because the model alone already passes on the development half; the P4 rule would have picked "
               f"{sd['chosen']['p4_rule_would_pick']['limit']}, {sd['chosen']['p4_rule_would_pick']['rule']}. "
               "No training is involved. Scripts: p5_spc.py, p5_spc_sample.py.")
    rows = []
    for half, src in [("dev", bd), ("test", bt)]:
        for s in src["settings"]:
            mark = " **(chosen)**" if half == "dev" and s["k"] == bd["chosen"]["k"] else ""
            rows.append([half, ("frozen model alone" if s["k"] is None else f"k = {s['k']}") + mark, f(s["worst_missed"]),
                         f(s["missed"]), f(s["released"]), f"{s['boards_hit']:.0f}",
                         f"{np.mean([len(r['misses_caught']) for r in s['runs']]):.1f}"])
    table("P5-12 Board rule: whole board to the operator once k true defects are confirmed on it (5 seeds)",
          ["half", "setting", "worst period missed %", "missed %", "released %", "boards sent back (mean)",
           "misses caught (mean)"], rows,
          note="k chosen on the development half by the P4 rule (k in 1, 2, 3), frozen, run once on the test half. "
               "The board rule is the per-board SPC chart with a fixed limit k - 1. Script: p5_board.py.")


def p5_spc_daily_table():
    d = j("p5_spc_sample_test.json"); base, spc = d["settings"][0], d["settings"][1]
    day = base["runs"][0]["days"]["day"]; td = np.array(base["runs"][0]["days"]["td"])
    M = lambda st: np.array([r["days"]["missed"] for r in st["runs"]])  # noqa: E731
    m0, m1 = M(base), M(spc)
    cp = j("p5_spc_component_test.json")["settings"][2]; m2 = M(cp)
    p0, p1, p2 = (100 * m / np.maximum(td, 1) for m in (m0, m1, m2))
    rows = [[day[i], int(td[i])] + sum([[f"{m[:, i].min()}–{m[:, i].max()}", f"{q[:, i].max():.1f}"]
                                        for m, q in ((m0, p0), (m1, p1), (m2, p2))], [])
            for i in range(len(day)) if m0[:, i].max() > 0 or m1[:, i].max() > 0]
    table("P5-13 Production requirement per day (no day above 1 % missed): model alone vs model + SPC (test half, 5 seeds)",
          ["calendar day", "true defects", "missed, model alone (seed range)", "worst seed %, model alone",
           "missed, + board chart", "worst seed %, + board chart",
           "missed, + board and component charts", "worst seed %, + board and component charts"], rows,
          note=f"Only days with a miss in any seed are listed. Days above 1 % (any seed): model alone "
               f"{int((p0 > 1).any(0).sum())}, + board chart {int((p1 > 1).any(0).sum())}, + board and component charts "
               f"{int((p2 > 1).any(0).sum())} of {len(day)} (released {cp['released']:.1f} % instead of {spc['released']:.1f} %). "
               f"Days without any miss in any seed: {int((m0.max(0) == 0).sum())}, {int((m1.max(0) == 0).sum())} and "
               f"{int((m2.max(0) == 0).sum())}. A day with fewer than 100 true defects exceeds 1 % with a single miss. "
               "Board chart = per-board c chart; component charts = one c chart per component code, an alarm keeps that "
               "code manual until the end of the day (scripts/p5_spc_component.py). Application simulation layer, not "
               "part of the model.")

def p5_counts_table():
    X, y, cal_day, n_dev = load("data/dataset.csv")
    days = len(np.unique(cal_day[n_dev:]))
    R_ = j("p5_final_test.json")["runs"]
    rel = np.mean([x["total"]["tn"] for x in R_]); miss = np.mean([x["total"]["fn"] for x in R_])
    fc = R_[0]["total"]["fc"]; tdn = R_[0]["total"]["td"]
    table("C1 What the frozen model does on the test half (counts, mean of 5 seeds)",
          ["false calls", "released (no manual check)", "released per production day",
           "false calls still checked", "true defects", "true defects missed", "missed per production day"],
          [[f"{fc:,}", f"{rel:,.0f}", f"{rel / days:,.0f}", f"{fc - rel:,.0f}", f"{tdn:,}", f"{miss:.1f}", f"{miss / days:.2f}"]],
          note=f"Test half: {days} production days (calendar days with data). Operator time per joint is not in the "
               "data, so no hours are given.")


def main():
    OUT.append("# Results tables (generated by scripts/make_results_tables.py — do not edit by hand)")
    OUT.append(__doc__.split("\n", 2)[2])
    OUT.append("\n## Data and split")
    data_tables()
    OUT.append("\n## Root-cause analysis (statistical associations, whole data set)")
    rca_tables()
    OUT.append("\n## P4 model selection (development half only)")
    p4_tables()
    OUT.append("\n## P5 final test (test half, frozen model, run once) and its analysis")
    p5_daily_tables()
    p5_eval_tables()
    p5_analysis_tables()
    p5_counts_table()
    p5_spc_tables()
    p5_spc_daily_table()
    OUT.append("\n## Bursts and call floods (descriptive)")
    burst_tables()
    Path("docs/results_tables.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
