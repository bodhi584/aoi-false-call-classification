# Which script made which table

Back to the [project page](../README.md).

Every table in [`docs/results_tables.md`](results_tables.md) is made in two steps: an experiment script writes `results/*.json`, then [`scripts/make_results_tables.py`](../scripts/make_results_tables.py) turns these files into the tables (do not edit `results_tables.md` by hand). The rolling simulation used by all experiments is [`src/p4_sim.py`](../src/p4_sim.py).

| Table | Experiment script | Output |
|---|---|---|
| RCA-1 to RCA-5 | [`scripts/p4_root_cause.py`](../scripts/p4_root_cause.py) | `results/p4_root_cause.json` |
| P4-1 (experiment 1) | [`scripts/p4_run_dev.py`](../scripts/p4_run_dev.py) | `results/p4_dev_runs.json` |
| P4-2 (experiment 2) | [`scripts/p4_run_rules.py`](../scripts/p4_run_rules.py) | `results/p4_dev_rules.json` |
| P4-3 (experiment 3) | [`scripts/p4_run_cap.py`](../scripts/p4_run_cap.py) | `results/p4_dev_cap.json` |
| P4-4 (experiment 4) | [`scripts/p4_run_forest.py`](../scripts/p4_run_forest.py) | `results/p4_dev_forest.json` |
| P4-5 (experiment 5) | [`scripts/p4_run_confirm.py`](../scripts/p4_run_confirm.py) | `results/p4_dev_confirm.json` |
| P4-6 (experiment 6) | [`scripts/p4_run_system2.py`](../scripts/p4_run_system2.py) | `results/p4_dev_system2.json` |
| P4-7, P4-8 | [`scripts/p4_feature_importance.py`](../scripts/p4_feature_importance.py) | `results/p4_feature_importance.json` |
| P4-9 (experiment 7) | [`scripts/p4_run_models.py`](../scripts/p4_run_models.py) | `results/p4_dev_models.json` |
| P4-10 (experiment 8) | [`scripts/p4_run_proof.py`](../scripts/p4_run_proof.py) | `results/p4_dev_proof.json` |
| P4-11 (experiment 9) | [`scripts/p4_run_sweep.py`](../scripts/p4_run_sweep.py) for the new points; summed up by [`scripts/make_results_figures.py`](../scripts/make_results_figures.py) | `results/p4_dev_sweep.json`, `results/p4_tuning_curves.json` |
| P4-12 (experiment 10), P4-13 (run time) | [`scripts/p4_run_features.py`](../scripts/p4_run_features.py) | `results/p4_dev_features.json` |
| P5-1 to P5-4, C1 (final test) | [`scripts/p5_final_test.py`](../scripts/p5_final_test.py) | `results/p5_final_test.json` |
| P5-5 (threshold sets), P5-6 (baselines), P5-7 (misses by component) | [`scripts/p5_analysis.py`](../scripts/p5_analysis.py) | `results/p5_analysis.json` |
| P5 daily figure | [`scripts/p5_daily.py`](../scripts/p5_daily.py) | `results/p5_daily.json` |
| P5-11 (SPC switch), P5-12 (board rule), P5-13 (per day) | [`scripts/p5_spc.py`](../scripts/p5_spc.py) (one point per 10 min), [`scripts/p5_spc_sample.py`](../scripts/p5_spc_sample.py) (one point per board), [`scripts/p5_spc_component.py`](../scripts/p5_spc_component.py) (one chart per component code), [`scripts/p5_board.py`](../scripts/p5_board.py); each run as `dev`, then `test` | `results/p5_spc_*.json`, `results/p5_board_*.json` |
| P5.11 (operator workload, board-level release) | [`scripts/p5_workload.py`](../scripts/p5_workload.py), [`scripts/p5_board_release.py`](../scripts/p5_board_release.py) (`dev`, then `test`) | `results/p5_workload.json`, `results/p5_board_release_*.json`, `docs/img/p5/13_review_workload.png` (not stored; the script regenerates it, an older version with SPC numbers was removed) |

- P4-11 reuses the points of experiments 4 to 8; only the new points come from `p4_run_sweep.py`.
- The P5 figures in [`docs/img/p5`](img/p5) are made by [`scripts/make_p5_figures.py`](../scripts/make_p5_figures.py) from the P5 result files.
- The "measured" explanations on the slides (why a setting fails) come from [`scripts/p4_why.py`](../scripts/p4_why.py) (`results/p4_why.json`); they belong to no numbered table.

