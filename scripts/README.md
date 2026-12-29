# Scripts

Every number, table and figure of the project is made by one of these scripts. They read the data (downloaded, not stored here) or the files in [`../results`](../results) and write their output to `results/` or `docs/img/`. Run from the repository root, for example `python scripts/demo.py`. To run everything in the original order: `python reproduce.py` (quick, about 5 minutes) or `python reproduce.py --full`.

The scripts that start with `p4_` use the development half only (data days 1–64). `p5_` scripts run the frozen model on the test half. Which script makes which table: [`docs/scripts_and_tables.md`](../docs/scripts_and_tables.md). What each result file contains: [`results/README.md`](../results/README.md).

## Try it first

| Script | What it does |
|---|---|
| [`demo.py`](demo.py) | Live demo of the frozen system: one day of AOI alarms in, one decision per alarm out. `--alarm 207931` shows one solder joint: measurements, score, threshold, decision. |
| [`download_data.py`](download_data.py) | Downloads the Siemens AOI data set from Mendeley Data and checks it by SHA-256. |

## Baseline and data (P2, P3)

| Script | What it does |
|---|---|
| [`replicate_pfab2025.py`](replicate_pfab2025.py) | Our reimplementation of the method of [7] (threshold corrected, retraining added). |
| [`run_tradeoff_experiment.py`](run_tradeoff_experiment.py) | Recall against specificity at different thresholds. |
| [`p3_drift_evidence.py`](p3_drift_evidence.py) | Evidence of drift in the whole data set. |
| [`p3_feature_relevance.py`](p3_feature_relevance.py) | Correlation of each measurement with the class. |
| [`p4_data_prep.py`](p4_data_prep.py) | What the inputs are and what was done to them. |

## Model selection on the development half (P4)

| Script | What it does |
|---|---|
| [`p4_run_dev.py`](p4_run_dev.py) | Experiment 1: system parameters, every setting × 5 seeds. |
| [`p4_run_rules.py`](p4_run_rules.py) | Experiment 2: threshold rules side by side. |
| [`p4_run_cap.py`](p4_run_cap.py) | Experiment 3: day cap, one threshold per inspection type. |
| [`p4_run_forest.py`](p4_run_forest.py) | Experiment 4: forest parameters. |
| [`p4_run_confirm.py`](p4_run_confirm.py) | Experiment 5: system re-check with the tuned forest. |
| [`p4_run_system2.py`](p4_run_system2.py) | Experiment 6: threshold-set size and audit share. |
| [`p4_run_models.py`](p4_run_models.py) | Experiment 7: model choice (RF, XGBoost, logistic regression, neural network). |
| [`p4_run_proof.py`](p4_run_proof.py) | Experiment 8: threshold rules and retraining schedules on the frozen system. |
| [`p4_run_sweep.py`](p4_run_sweep.py) | Experiment 9: one parameter at a time around the frozen model. |
| [`p4_run_features.py`](p4_run_features.py) | Experiment 10: feature selection and run time. |
| [`p4_feature_importance.py`](p4_feature_importance.py) | Which features matter (permutation importance). |
| [`p4_root_cause.py`](p4_root_cause.py) | Which factors are associated with true defects. |
| [`p4_why.py`](p4_why.py) | Why the failing settings fail. |

## Final test on the test half (P5)

| Script | What it does |
|---|---|
| [`p5_final_test.py`](p5_final_test.py) | The frozen model, run once on the test half. |
| [`p5_analysis.py`](p5_analysis.py) | The same run again with more records; baselines. |
| [`p5_daily.py`](p5_daily.py) | Release and miss rates per day and per hour. |
| [`p5_workload.py`](p5_workload.py) | Manual review workload at the review station. |
| [`p5_spc.py`](p5_spc.py), [`p5_spc_sample.py`](p5_spc_sample.py), [`p5_spc_component.py`](p5_spc_component.py), [`p5_board.py`](p5_board.py), [`p5_board_release.py`](p5_board_release.py) | First experiments with process control (SPC) on the line, run after the final test. Not part of the P5 result; the starting point for P6. |

## Tables and figures

| Script | What it does |
|---|---|
| [`make_results_tables.py`](make_results_tables.py) | Turns `results/*.json` into all tables of [`docs/results_tables.md`](../docs/results_tables.md). |
| [`make_results_figures.py`](make_results_figures.py), [`p4_figures.py`](p4_figures.py) | Figures of the P4 model selection. |
| [`make_p5_figures.py`](make_p5_figures.py) | Figures of the P5 final test. |
| [`make_p2_figures.py`](make_p2_figures.py), [`make_p3_slide_figures.py`](make_p3_slide_figures.py), [`make_p4_part2_figures.py`](make_p4_part2_figures.py), [`make_p4_round_figures.py`](make_p4_round_figures.py) | Figures for the P2, P3 and P4 presentations. |
| [`line_sim_export.py`](line_sim_export.py), [`line_sim_pack.py`](line_sim_pack.py) | Make the data of the browser line simulation ([`docs/line_sim_model`](../docs/line_sim_model)). |
