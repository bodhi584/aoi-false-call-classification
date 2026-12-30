# Results

Everything the experiments produced, in one place. The numbers and figures below are the result; the `*.json` files are the raw output they come from (one file per experiment, written by the scripts in [`../scripts`](../scripts)). Nothing here needs to be run to read it. To make the files again: `python reproduce.py` (see the [project page](../README.md#reproduce)).

Scope: the **development half** (data days 1–64) is used for all design and selection (P4); the **test half** (days 64–101) was used for the final test (P5). Model results are the mean of 5 runs (seeds 0–4).

## The data (D1, D2)

| fact | value | source file |
|---|---|---|
| joints (AOI calls) | 440,274 | data_facts.json |
| boards | 39,742 | data_facts.json |
| days with data / calendar days | 101 / 133 | data_facts.json |
| true defects (joints) | 4,622 (1.05 %) | data_facts.json |
| columns: measurements + categorical | 70 + 5 | p4_data_prep.json |
| inputs after one-hot | 206 | p4_data_prep.json |
| missing values | 0 | p4_data_prep.json |
| constant measurements | 6 | p4_data_prep.json |
| duplicate rows (kept) | 8,752 | p4_data_prep.json |
| component codes (meta_feat1) only in test half | 7 | p4_data_prep.json |
| drift: AUROC first vs last 30 % of days | 0.974 | data_facts.json |

| part | rows | data days | calendar days | true defects | false calls | use |
|---|---|---|---|---|---|---|
| development | 220,137 | 1–64 | 0–84 | 1,749 | 218,388 | all design, tuning and selection |
| test | 220,137 | 64–101 | 84–132 | 2,873 | 217,264 | final test of the frozen model (P5) |

![Drift of the data over time](../docs/img/data_drift.png)

## Final test on unseen data (P5)

Whole test half, one row per run (seed). Positive = true defect. Precision and F1 are low by nature: 99 % of the AOI calls are false calls.

| quantity | value |
|---|---|
| production hours | 436 |
| hours with at least one true defect | 182 |
| hours with a miss in any seed | 17 |
| hours with ≥ 1 miss on average | 12 |
| AOI calls per hour, median (90th percentile) | 270 (1247) |
| still sent to the operator per hour, median (90th percentile) | 203 (988) |
| false calls released per hour %, median (quartiles) | 10.6 (0.5–29.5) |
| hours with nothing released | 97 |
| hours with more than 50 % released | 48 |

Per time slice, against the baseline [7] (Table IV of the paper; the comparison with [7] always uses these five slices):

| slice | true defects | missed % mean | missed % max (seeds) | released % mean | [7] BRFC2 missed % | [7] BRFC2 released % |
|---|---|---|---|---|---|---|
| 1 | 152 | 0.66 | 0.66 | 24.64 | 7.3 | 67.5 |
| 2 | 39 | 0.00 | 0.00 | 22.24 | 5.3 | 48.7 |
| 3 | 357 | 0.34 | 0.56 | 31.34 | 8.6 | 65.3 |
| 4 | 956 | 2.53 | 3.35 | 30.11 | 9.4 | 78.0 |
| 5 | 1369 | 0.77 | 1.68 | 4.69 | 9.3 | 41.5 |

![Our system vs [7] on the five slices](../docs/img/p5_slides/05_vs_ref7.png)

Per period of at least 299 true defects (the unit in which the 1 % limit is judged):

| period | true defects | missed % mean | missed % max (seeds) | seeds above 1 % | released % mean |
|---|---|---|---|---|---|
| 1 | 460 | 0.48 | 0.65 | 0 | 26.70 |
| 2 | 1130 | 2.23 | 2.92 | 5 | 18.84 |
| 3 | 1283 | 0.75 | 1.71 | 1 | 9.20 |

Baselines on the same data, changing one part at a time:

| system | worst period missed % | missed % (whole test half, mean) | released % (mean) |
|---|---|---|---|
| **frozen model** (14 d, NP 95 %) | 2.92 | 1.29 | 22.67 |
| train once, NP | 4.05 | 2.24 | 21.14 |
| 14 d, plain 1 % quantile | 8.14 | 4.25 | 40.85 |
| 14 d, [7] cross-validated | 9.98 | 8.01 | 59.73 |
| 14 d, 0.5 cut | 36.24 | 31.58 | 91.75 |

![Ablations](../docs/img/p5_slides/11_ablations.png)

Hour by hour and day by day:

![Hour by hour](../docs/img/p5_slides/02_hourly_view.png)

![Day by day](../docs/img/p5_slides/03_daily_view.png)

All P5 tables, including every production day and hour: [`docs/results_tables.md`](../docs/results_tables.md). Production run (one run, seed 0): see the [project page](../README.md#simulated-production-run-single-run-input--system--output).

## How the model was chosen (P4, development half only)

Only the balanced random forest (BRF) with the Neyman–Pearson threshold keeps the missed share at or below 1 % in every period and every seed:

| setting | worst missed % | passes ≤ 1 % | released % (mean) | released % (min–max seeds) | missed % (mean of periods) | seeds |
|---|---|---|---|---|---|---|
| **BRF (frozen)** | 0.92 | yes | 8.12 | 5.99–12.54 | 0.63 | 5 |
| BRF, NP 99 % | 0.74 | yes | 3.70 | 2.93–4.23 | 0.07 | 5 |
| RF, 300 trees, leaf 1 | 0.00 | yes | 0.00 | 0.00–0.00 | 0.00 | 5 |
| WRF, 300 trees, leaf 1 | 0.00 | yes | 0.00 | 0.00–0.00 | 0.00 | 5 |
| XGBoost, no weights | 13.82 | no | 10.05 | 8.10–11.62 | 7.08 | 5 |
| RF, 300 trees, leaf 5 | 3.23 | no | 9.60 | 7.51–13.88 | 0.72 | 5 |
| WRF, 300 trees, leaf 5 | 1.84 | no | 9.20 | 8.24–10.79 | 0.56 | 5 |
| XGBoost, balanced weights | 20.05 | no | 7.08 | 2.33–11.85 | 10.21 | 5 |
| Neural network 64 | 32.03 | no | 3.48 | 1.33–7.96 | 4.27 | 5 |
| Neural network 128-64 | 30.65 | no | 2.87 | 0.45–8.43 | 5.46 | 5 |
| Logistic regression | 3.23 | no | 2.37 | 2.36–2.39 | 1.61 | 5 |
| Logistic regression, C 0.1 | 2.30 | no | 0.76 | 0.73–0.79 | 1.15 | 5 |

![Every tested setting, grouped](../docs/img/p4/dev_grid.png)

![Forest tuning](../docs/img/p4/forest_tuning.png)

Overview of the settings tested, one row per setting: [`p4_dev_summary.md`](p4_dev_summary.md). Every experiment with its table: [`docs/results_tables.md`](../docs/results_tables.md).

## Baseline reproduction (P2)

Our reimplementation of the method of [7] shows the same problem as the paper: it misses far more than 1 % of the true defects on later data.

![Reproduction of [7]](../docs/img/reproduction_pfab2025.png)

## What is in each file

| File | Contents | Made by | Table |
|---|---|---|---|
| `data_facts.json` | counts and facts about the whole data set (input of the table and figure scripts) | read by `scripts/make_results_tables.py` | D1 |
| `p3_drift.json` | drift of the data per week | `scripts/p3_drift_evidence.py` | |
| `p3_feature_relevance.json` | correlation of each measurement with the class | `scripts/p3_feature_relevance.py` | |
| `p4_data_prep.json` | what the inputs are and what was done to them | `scripts/p4_data_prep.py` | D1 |
| `p4_root_cause.json` | which factors are associated with true defects | `scripts/p4_root_cause.py` | RCA-1 to RCA-5 |
| `p4_dev_runs.json` | experiment 1: system parameters, 40 settings × 5 seeds | `scripts/p4_run_dev.py` | P4-1 |
| `p4_dev_rules.json` | experiment 2: threshold rules | `scripts/p4_run_rules.py` | P4-2 |
| `p4_dev_cap.json` | experiment 3: day cap, threshold per inspection type | `scripts/p4_run_cap.py` | P4-3 |
| `p4_dev_forest.json` | experiment 4: forest parameters | `scripts/p4_run_forest.py` | P4-4 |
| `p4_dev_confirm.json` | experiment 5: system re-check with the tuned forest | `scripts/p4_run_confirm.py` | P4-5 |
| `p4_dev_system2.json` | experiment 6: threshold-set size and audit share | `scripts/p4_run_system2.py` | P4-6 |
| `p4_feature_importance.json` | permutation importance of the features | `scripts/p4_feature_importance.py` | P4-7, P4-8 |
| `p4_dev_models.json` | experiment 7: model choice and confidence | `scripts/p4_run_models.py` | P4-9 |
| `p4_dev_proof.json` | experiment 8: threshold rules and retraining schedules | `scripts/p4_run_proof.py` | P4-10 |
| `p4_dev_sweep.json`, `p4_tuning_curves.json` | experiment 9: one parameter at a time | `scripts/p4_run_sweep.py` | P4-11 |
| `p4_dev_features.json` | experiment 10: feature selection and run time | `scripts/p4_run_features.py` | P4-12, P4-13 |
| `p4_why.json` | why the failing settings fail | `scripts/p4_why.py` | |
| `p4_dev_summary.json`, `p4_dev_summary.md` | overview of the settings tested in P4, one row per setting | `scripts/p4_figures.py` | |
| `p5_final_test.json` | final test: frozen model, run once on the test half | `scripts/p5_final_test.py` | P5-1 to P5-4, C1 |
| `p5_analysis.json` | the same run again with more records, baselines | `scripts/p5_analysis.py` | P5-5 to P5-7 |
| `p5_daily.json` | every production day and hour of the test half | `scripts/p5_daily.py` | P5-8 to P5-10 |
| `p5_workload.json` | manual review workload | `scripts/p5_workload.py` | |
| `p5_spc_*.json`, `p5_board_*.json` | process control (SPC) as an application layer on the line, run after the final test; not part of the model, needs new data | `scripts/p5_spc*.py`, `scripts/p5_board*.py` | P5-11 to P5-13 |
| `replication_pfab2025.json` | our reproduction of [7], per slice, 10 runs | `scripts/replicate_pfab2025.py` | |
| `tradeoff_recall_specificity.csv` | recall vs specificity at different thresholds | `scripts/run_tradeoff_experiment.py` | |
