# Figures

All figures of the project, by topic. Click an image for full size. Each figure is made by a script in [`../../scripts`](../../scripts) (the figure scripts are listed in [`scripts/README.md`](../../scripts/README.md)).

## Problem and data

<table>
<tr><td valign="top"><a href="data_false_calls_per_inspection_type.png"><img src="data_false_calls_per_inspection_type.png" width="440" alt="Share of false calls per inspection type"></a><br><sub>Share of false calls per inspection type</sub></td><td valign="top"><a href="data_flagged_boards_and_true_defects_per_week.png"><img src="data_flagged_boards_and_true_defects_per_week.png" width="440" alt="Flagged boards and true defects per week"></a><br><sub>Flagged boards and true defects per week</sub></td></tr>
<tr><td valign="top"><a href="data_false_calls_per_component_type.png"><img src="data_false_calls_per_component_type.png" width="440" alt="Calls per component type"></a><br><sub>Calls per component type</sub></td><td valign="top"><a href="data_drift.png"><img src="data_drift.png" width="440" alt="Drift of the data over time"></a><br><sub>Drift of the data over time</sub></td></tr>
<tr><td valign="top"><a href="data_split.png"><img src="data_split.png" width="440" alt="Split: development half and test half"></a><br><sub>Split: development half and test half</sub></td><td valign="top"><a href="slides/target7.png"><img src="slides/target7.png" width="440" alt="Goal and baseline [7]"></a><br><sub>Goal and baseline [7]</sub></td></tr>
</table>

## Baseline [7] and method

<table>
<tr><td valign="top"><a href="reproduction_pfab2025.png"><img src="reproduction_pfab2025.png" width="440" alt="Reproduction of [7]"></a><br><sub>Reproduction of [7]</sub></td><td valign="top"><a href="pfab2025_slip.png"><img src="pfab2025_slip.png" width="440" alt="Missed true defects of [7]: fine on its test set, 5–15 % on later periods"></a><br><sub>Missed true defects of [7]: fine on its test set, 5–15 % on later periods</sub></td></tr>
<tr><td valign="top"><a href="recall_specificity_tradeoff.png"><img src="recall_specificity_tradeoff.png" width="440" alt="Recall against specificity"></a><br><sub>Recall against specificity</sub></td><td valign="top"><a href="benefit_pfab2025.png"><img src="benefit_pfab2025.png" width="440" alt="Released false calls against missed true defects: [7] and our baseline"></a><br><sub>Released false calls against missed true defects: [7] and our baseline</sub></td></tr>
<tr><td valign="top"><a href="method_route.png"><img src="method_route.png" width="440" alt="Route of the method"></a><br><sub>Route of the method</sub></td><td valign="top"><a href="system_diagram.png"><img src="system_diagram.png" width="440" alt="System design (P3)"></a><br><sub>System design (P3)</sub></td></tr>
<tr><td valign="top"><a href="np_sample_size.png"><img src="np_sample_size.png" width="440" alt="Neyman–Pearson: how many true defects are needed"></a><br><sub>Neyman–Pearson: how many true defects are needed</sub></td><td valign="top"><a href="literature_map.png"><img src="literature_map.png" width="440" alt="Literature map"></a><br><sub>Literature map</sub></td></tr>
</table>

## Root-cause analysis

<table>
<tr><td valign="top"><a href="rca/association_strength.png"><img src="rca/association_strength.png" width="440" alt="How strong are the associations with true defects"></a><br><sub>How strong are the associations with true defects</sub></td><td valign="top"><a href="rca/bursts_by_component.png"><img src="rca/bursts_by_component.png" width="440" alt="Bursts of true defects by component code"></a><br><sub>Bursts of true defects by component code</sub></td></tr>
</table>

## Model selection on the development half (P4)

<table>
<tr><td valign="top"><a href="p4/dev_grid.png"><img src="p4/dev_grid.png" width="440" alt="Every tested setting"></a><br><sub>Every tested setting</sub></td><td valign="top"><a href="p4/dev_rules.png"><img src="p4/dev_rules.png" width="440" alt="Threshold rules"></a><br><sub>Threshold rules</sub></td></tr>
<tr><td valign="top"><a href="p4/forest_tuning.png"><img src="p4/forest_tuning.png" width="440" alt="Forest tuning"></a><br><sub>Forest tuning</sub></td><td valign="top"><a href="p4/system_m_audit.png"><img src="p4/system_m_audit.png" width="440" alt="Threshold-set size and audit share"></a><br><sub>Threshold-set size and audit share</sub></td></tr>
<tr><td valign="top"><a href="p4/feature_importance.png"><img src="p4/feature_importance.png" width="440" alt="Feature importance"></a><br><sub>Feature importance</sub></td><td valign="top"><a href="p4/burst_threshold_set.png"><img src="p4/burst_threshold_set.png" width="440" alt="Bursts and the threshold set"></a><br><sub>Bursts and the threshold set</sub></td></tr>
<tr><td valign="top"><a href="evidence/1_model.png"><img src="evidence/1_model.png" width="440" alt="Model comparison"></a><br><sub>Model comparison</sub></td><td valign="top"><a href="evidence/8_tuning_curves.png"><img src="evidence/8_tuning_curves.png" width="440" alt="Tuning curves"></a><br><sub>Tuning curves</sub></td></tr>
</table>

## Final test on unseen data (P5): slide figures

<table>
<tr><td valign="top"><a href="p5_slides/02_hourly_view.png"><img src="p5_slides/02_hourly_view.png" width="440" alt="Hourly view"></a><br><sub>Hourly view</sub></td><td valign="top"><a href="p5_slides/03_daily_view.png"><img src="p5_slides/03_daily_view.png" width="440" alt="Daily view"></a><br><sub>Daily view</sub></td></tr>
<tr><td valign="top"><a href="p5_slides/04_confusion_matrix.png"><img src="p5_slides/04_confusion_matrix.png" width="440" alt="Whole test half: confusion matrix"></a><br><sub>Whole test half: confusion matrix</sub></td><td valign="top"><a href="p5_slides/05_vs_ref7.png"><img src="p5_slides/05_vs_ref7.png" width="440" alt="Comparison with [7] on its five slices"></a><br><sub>Comparison with [7] on its five slices</sub></td></tr>
<tr><td valign="top"><a href="p5_slides/06_input_system_output.png"><img src="p5_slides/06_input_system_output.png" width="440" alt="Production run: input, system, output"></a><br><sub>Production run: input, system, output</sub></td><td valign="top"><a href="p5_slides/07_deployment.png"><img src="p5_slides/07_deployment.png" width="440" alt="Deployment on a line"></a><br><sub>Deployment on a line</sub></td></tr>
<tr><td valign="top"><a href="p5_slides/08_misses_by_component.png"><img src="p5_slides/08_misses_by_component.png" width="440" alt="Misses by component code"></a><br><sub>Misses by component code</sub></td><td valign="top"><a href="p5_slides/11_ablations.png"><img src="p5_slides/11_ablations.png" width="440" alt="Ablations"></a><br><sub>Ablations</sub></td></tr>
</table>

## Final test (P5): analysis figures

<table>
<tr><td valign="top"><a href="p5/1_fixed_vs_changing.png"><img src="p5/1_fixed_vs_changing.png" width="440" alt="What is fixed and what changes"></a><br><sub>What is fixed and what changes</sub></td><td valign="top"><a href="p5/2_threshold_over_time.png"><img src="p5/2_threshold_over_time.png" width="440" alt="The threshold over the retrainings"></a><br><sub>The threshold over the retrainings</sub></td></tr>
<tr><td valign="top"><a href="p5/3_threshold_set_scores.png"><img src="p5/3_threshold_set_scores.png" width="440" alt="Scores of the threshold set"></a><br><sub>Scores of the threshold set</sub></td><td valign="top"><a href="p5/4_daily_release_miss.png"><img src="p5/4_daily_release_miss.png" width="440" alt="Release and miss rate per day"></a><br><sub>Release and miss rate per day</sub></td></tr>
<tr><td valign="top"><a href="p5/6_baselines.png"><img src="p5/6_baselines.png" width="440" alt="Baselines"></a><br><sub>Baselines</sub></td><td valign="top"><a href="p5/7_misses_by_component.png"><img src="p5/7_misses_by_component.png" width="440" alt="Misses by component"></a><br><sub>Misses by component</sub></td></tr>
<tr><td valign="top"><a href="p5/9_hourly_critical_days.png"><img src="p5/9_hourly_critical_days.png" width="440" alt="Hours of the critical days"></a><br><sub>Hours of the critical days</sub></td><td valign="top"><a href="p5/10_hourly_overview.png"><img src="p5/10_hourly_overview.png" width="440" alt="Every production hour"></a><br><sub>Every production hour</sub></td></tr>
</table>

Folders `slides/` and `slides_p4/` hold the figures made for the P3 and P4 presentations. `p5/11` to `p5/13` belong to the first experiments with process control (SPC) after the final test and are not part of the P5 result.
