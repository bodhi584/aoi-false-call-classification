# Binary Classification of AOI Alarms into True Defects and False Calls

**Final test on unseen data and industrial impact.** A second check with machine learning that releases most false calls of an automated optical inspection (AOI) without missing true defects.

Case study *Intelligent Systems in Production* · Technische Hochschule Deggendorf (THD) · Team 1 · Dr. Hamidreza Heidari

[![Live demo](https://img.shields.io/badge/live%20demo-model%20on%20the%20line-2b7de9)](https://bodhi584.github.io/aoi-false-call-classification/line_sim_model/)
[![Re-run in Colab](https://img.shields.io/badge/re--run-Google%20Colab-f9ab00)](https://colab.research.google.com/github/bodhi584/aoi-false-call-classification/blob/main/notebooks/reproduce_final_test.ipynb)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Code licence](https://img.shields.io/badge/code-MIT-green)
![Data](https://img.shields.io/badge/data-Siemens%20AOI%2C%20CC%20BY--NC%203.0-lightgrey)

## Project summary

After soldering, an AOI machine flags suspicious solder joints and a person checks every alarm. About 99 % of the alarms are false calls, so most of the manual work is wasted. We built a second check, a balanced random forest with a retraining schedule and a statistically derived threshold, that releases false calls without a manual check. It has two targets: miss at most **1 % of the true defects**, and release at least **40 % of the false calls**.

On 38 production days of unseen data the system **misses 1.29 % of the true defects and releases 22.7 % of the false calls** (mean of 5 runs). In a simulated production run it saves about **6.2 hours of manual review per day**. **Neither target is fully met.** The 1 % limit holds in two of three evaluation periods; one period with a burst of rare defects fails (2.23 %). The released share stays below 40 %. We state this openly in [Discussion and limitations](#8-discussion-and-limitations).

| | Result |
|---|---|
| True defects missed, whole test half | **1.29 %** (5 runs, range 0.70–1.95 %); target ≤ 1 % |
| False calls released, whole test half | **22.7 %** (5 runs, range 19.2–25.5 %); target ≥ 40 % |
| Same five slices as [7] | missed **0.0–2.5 %** (ours) vs **5.3–9.4 %** ([7]); released 4.7–31.3 % vs 41.5–78.0 % |
| Production run (seed 0, one run) | 1.15 % missed · 21.7 % released · 5,793 → 4,678 calls per day · **6.2 h review time saved per day** (at 20 s per call, an assumption) |

Evaluation of the model uses the mean of 5 runs (seeds 0–4); the production simulation uses one run (seed 0), because a real line runs one model. **Re-run it yourself:** one click in Colab, or `python run_final_test.py` (see [Reproduce](#10-reproduce-the-final-test)).

![Input, system and output of the production run](docs/img/p5_slides/06_input_system_output.png)

## Contents

1. [Background and problem](#1-background-and-problem)
2. [Goals and requirements](#2-goals-and-requirements)
3. [Data](#3-data)
4. [Method](#4-method)
5. [Implementation](#5-implementation)
6. [Results](#6-results)
7. [Industrial relevance](#7-industrial-relevance)
8. [Discussion and limitations](#8-discussion-and-limitations)
9. [Conclusion and future work](#9-conclusion-and-future-work)
10. [Reproduce the final test](#10-reproduce-the-final-test)
11. [Repository guide](#11-repository-guide)
12. [Project history](#12-project-history)
13. [Team](#13-team)

## 1. Background and problem

In electronics production, solder joints are inspected by an AOI machine after the reflow oven. The machine is set to be strict, so it flags many joints that are in fact fine: these are **false calls**. Every flagged joint goes to an operator at a review station, who decides by eye whether it is a **true defect** (to be repaired) or a false call. In our data, about 99 % of the flagged joints are false calls. The operator's time is spent mostly on joints that are fine.

A second check can release the joints that are clearly fine. The risk is a **missed true defect**: a defect released without review is not repaired. This is why the check needs a guarantee, not only a good average score.

The starting point is Pfab & Rothering (2025), called [7] in this project: a balanced random forest with a threshold chosen by cross-validation. On later data of the same line it misses 5.3–9.4 % of the true defects, more than the 1 % it aims for, because the data change over time (drift) and the threshold stays fixed.

## 2. Goals and requirements

- **Target 1, safety:** at most 1 % of the true defects are released, in every evaluation period of at least 299 true defects (the smallest number for which a 95 %-confidence statement about the 1 % quantile is possible).
- **Target 2, value:** at least 40 % of the false calls are released, so that the operators check fewer joints. [7] names both targets; where they conflict, the safety target comes first.
- **Outcome on the test half:** target 1 is met in two of three periods but not overall (1.29 %); target 2 is not met (22.7 %).
- **Honest evaluation:** develop on the first half of the data, test once on the second half in time order, with no information from the future.
- **Comparison:** against [7] on the same five time slices of the test half.
- **Usable on a line:** a decision for each flagged joint in a fraction of a second on a CPU, a safe fallback if the model is down.

## 3. Data

440,274 AOI-flagged solder joints from one Siemens line over 132 days, in time order, with 75 features each (70 measurements and 5 categorical codes: product, component and inspection type), labelled by the manual inspection ([Mendeley Data](https://data.mendeley.com/datasets/99jzmh9658/2), CC BY-NC 3.0, owned by Siemens AG). The data are anonymised and are not stored in this repository; `scripts/download_data.py` downloads them and checks the SHA-256.

The rows are split in time: the **first half is for development** (data days 1–64) and the **second half is the test half** (data days 64–101; calendar days 84–132, 38 production days). Everything was chosen on the development half; the test half is only run through the frozen system.

True defects are rare and their number varies strongly from week to week; the last weeks of the test half have the most.

![Flagged joints and true defects per calendar week](docs/img/data_flagged_boards_and_true_defects_per_week.png)

## 4. Method

A balanced random forest scores every flagged joint with a number between 0 and 1. Joints with a score below a threshold t are **released**, all others go to the operator. Two additions to [7] address drift and the safety requirement:

1. **Retraining every 14 days** on all labelled history, so that the forest follows the data.
2. **A Neyman–Pearson threshold, recomputed at every retraining:** t is the 2nd-lowest forest score among the latest 500 labelled true defects (which are held out from training). With 500 defects this rank gives at most 1 % released true defects with 95 % confidence.

A random **10 % audit** of the released joints is still checked by the operator and supplies labels, so that the system keeps learning about what it releases. A released joint that is not audited never gets a label.

All parameters were chosen on the development half only: 300 trees, √features per split, at least 5 rows per leaf, 1:1 sampling per tree; retraining every 14 days; threshold set of 500; 95 % confidence; 10 % audit. The balanced random forest with the Neyman–Pearson threshold is the only one of 12 model settings that holds the 1 % limit on the development half ([tables](docs/results_tables.md), [story](docs/results_story.md)). Theory, design choices and assumptions: [`docs/design_p3.md`](docs/design_p3.md).

The full pipeline is drawn in the [figure at the top](#project-summary) and in [section 7](#production-simulation-input--system--output).

## 5. Implementation

| Part | Where | What it does |
|---|---|---|
| Rolling simulation | [`src/p4_sim.py`](src/p4_sim.py) | Data preparation (206 model inputs from the 75 features), the Neyman–Pearson rank, the day-by-day loop: retrain, set t, score the window, release, audit, feed labels back |
| Experiments and figures | [`scripts/`](scripts) | One script per experiment, table or figure, grouped in [`scripts/README.md`](scripts/README.md); `p4_` scripts use the development half, `p5_` scripts run the frozen model on the test half |
| Results | [`results/`](results) | One result file per experiment, with charts and key tables in [`results/README.md`](results/README.md) |
| Tests | [`tests/`](tests) | 12 unit and data tests, run by GitHub Actions on Linux, Windows and macOS |
| Live demo | [`docs/line_sim_model/`](docs/line_sim_model), [`docs/line_sim/`](docs/line_sim) | Browser pages that replay the frozen system call by call (GitHub Pages) |

Python 3.11+, scikit-learn 1.9.1, imbalanced-learn 0.14.2 (balanced random forest), NumPy, pandas, SciPy. Random seeds are fixed. Code under the MIT licence.

## 6. Results

The test half (calendar days 84–132, 38 production days) was run through the frozen system. The numbers below are the mean of 5 runs unless stated otherwise.

### 6.1 Hourly view: risk concentrates in a few hours

Of 436 production hours (182 with true defects), true defects were released in only **17** (any of the 5 runs); 12 hours averaged at least one miss. **One hour (day 119, 18:00) holds 45 % of all misses**: rarely seen component codes (1 and 52) appeared that the model had barely seen. The large burst of that morning (component 3) was caught. The 8 worst hours hold 82 % of the misses. The median operator workload drops from 270 to 203 calls per hour.

![Hour by hour on the test half](docs/img/p5_slides/02_hourly_view.png)

### 6.2 Daily view: 29 of 38 days have zero misses

On 29 of 38 production days none of the 5 runs missed a true defect. The other 9 days have at least one miss; days 116–127 hold about 35 of the 37 misses. The share of released false calls per day has a median of 14 % (range 0–68 %). A single day cannot test the 1 % limit: most days have fewer than 50 true defects, so one miss is already above 2 %. The limit is therefore judged on periods of at least 299 true defects.

![Day by day on the test half](docs/img/p5_slides/03_daily_view.png)

### 6.3 Overall and period results: strong gains, one burst period fails

| Period (≥ 299 true defects) | Missed | Runs above 1 % | Released |
|---|---|---|---|
| 1 · days 84–111 (460 TD) | 0.48 % | 0 of 5 | 26.7 % |
| 2 · days 112–125 (1,130 TD) | **2.23 %** | 5 of 5 | 18.8 % |
| 3 · days 126–132 (1,283 TD) | 0.75 % | 1 of 5 | 9.2 % |
| Whole test half | 1.29 % | | 22.7 % |

![Confusion matrix of the whole test half](docs/img/p5_slides/04_confusion_matrix.png)

Whole test half, mean of 5 runs: recall 0.987, missed 1.29 %, released 22.7 %. Of 2,873 true defects, 2,836 went to the operator and 37 were released (missed); of the false calls, 168,015 went to the operator and 49,249 were released (work saved).

The limit holds in two of three periods. Period 2 contains the burst of day 119. About one true defect per day is missed on average. The threshold rule is fixed; its value follows the data: t is recomputed at every retraining (0.067, 0.084, 0.054, 0.031 for the production run).

### 6.4 Comparison with [7]

System of [7]: trained once, fixed threshold. Our system: retraining every 14 days and a Neyman–Pearson threshold. Both on the same five time slices of the test half (ours: mean of 5 runs; [7]: Table IV of the paper). The two systems sit at different points of the trade-off: [7] releases more false calls but misses 5.3–9.4 % of the true defects, above its own 1 % target; ours holds the 1 % limit in 4 of 5 slices and releases fewer false calls.

![Our system vs [7] on the five slices](docs/img/p5_slides/05_vs_ref7.png)

| Five slices of [7] | Ours | [7] |
|---|---|---|
| True defects missed | **0.0–2.5 %** | 5.3–9.4 % |
| False calls released | 4.7–31.3 % | 41.5–78.0 % |

Slice 4 is above 1 % in our system (2.5 %). The comparison with [7] always uses these five slices.

<details>
<summary>6.5 Ablations on our own system (whole test half, mean of 5 runs)</summary>

| Variant | Missed | Released |
|---|---|---|
| Frozen system (retraining every 14 days, Neyman–Pearson 95 %) | 1.29 % | 22.7 % |
| No retraining | 2.24 % | 21.1 % |
| Plain 1 % quantile threshold | 4.25 % | 40.9 % |
| Threshold rule of [7] on our forest | 8.01 % | 59.7 % |
| Classical 0.5 cut | 31.6 % | 91.8 % |

![Ablations](docs/img/p5_slides/11_ablations.png)

Each line changes one part of our system; same forest and data. These are whole-test-half numbers, not per slice, so they are not compared with the table of [7].
</details>

## 7. Industrial relevance

### Production simulation: input → system → output

A real line runs one model, so the production simulation uses one run (default seed 0, not selected) on the test half: **21.7 % of the false calls released, 1.15 % of the true defects missed** (33 of 2,873). Including the 10 % audit, the operator checks **4,678 instead of 5,793 calls per day (−19.3 %)**, which saves **about 6.2 h of review per day** (32.2 → 26.0 h, 0.77 shift) at an assumed 20 s per call (5 s: 1.5 h, 45 s: 14.0 h). In this run, 6 of 38 days are above 1 %.

![Input, system and output of the production run](docs/img/p5_slides/06_input_system_output.png)

**Live demo, no installation:**
[model scores and threshold, call by call](https://bodhi584.github.io/aoi-false-call-classification/line_sim_model/) · [workload and operator hours](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)

[![Line simulation](docs/img/demo_line_sim.png)](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)

### Deployment on a line

![Deployment on a real SMT line](docs/img/p5_slides/07_deployment.png)

The model runs on an industrial edge PC between the AOI and the review station; the AOI program stays untouched. The AOI sends the call data, the edge PC scores a board in about 0.02 s on one CPU core (no GPU, no cloud) and returns the release list. Operator verdicts and the 10 % audit go back to the edge PC, which retrains every 14 days; a quality engineer checks the new model before it goes live. If the edge PC is down, every call goes to the operator, exactly as today.

### Application layer on the line: statistical process control (not part of the model)

Sudden bursts of rare defects are what the model misses. On a real line a control chart can watch for them: one c chart point per inspected board (true defects confirmed by the operator; upper control limit 0.92), and when a board goes above it, the whole board is checked by hand. The model, its threshold and its parameters stay unchanged. Result on the test half (mean of 5 runs, [table P5-11 and P5-13](docs/results_tables.md)):

| | Model alone | Model + board chart |
|---|---|---|
| True defects missed | 1.29 % | 0.22 % |
| False calls released | 22.7 % | 22.2 % |
| Days above 1 % missed (in any run), of 38 | 7 | 3 |

**Read with care:** this was tried after the final test, on test data that had already been used, so it is not an independent result. The chart rule was chosen on the development half, but it needs confirmation on new data. The daily limit is still not met on 3 days, and the 40 % release target stays unmet.

## 8. Discussion and limitations

**Strengths.**
- On the five slices of [7]: 0.0–2.5 % missed against 5.3–9.4 %.
- 29 of 38 days with no miss in any run.
- Fits the line without changing the AOI: 19 % fewer calls, about 6.2 h less review per day.

**Limits.**
- 6 of 38 days above 1 % in the production run; most days have fewer than 50 true defects, so one miss is already above 2 %.
- **Misses sit on rare components:** codes 1, 12, 52 and 8 hold 85 % of all misses (mean of 5 runs).
- **Test half used more than once:** the frozen model was first evaluated on it in one batch of 5 runs; baselines, ablations and process-control experiments were added afterwards on the same data, without changing the model (declared in the [results story](docs/results_story.md#9-limitations) and in [`docs/REPRODUCE.md`](docs/REPRODUCE.md)). Any new design needs fresh data.
- Also: one production line over 132 days, anonymised data, labels with an unknown error rate; released joints are labelled only through the audit; the 20 s per call is an assumption.

![Test half: the misses fall on component codes with few earlier defects, not on the burst component 3](docs/img/p5_slides/08_misses_by_component.png)

**Why rare codes?** The burst itself (component 3) was caught. The misses were codes the forest had barely seen: component 1 had 9 true defects before day 112, component 52 only 1. The threshold set did not represent them either: 273 of its 500 defects were component 15.

## 9. Conclusion and future work

**Conclusion.** On the five slices of [7] the model misses 0.0–2.5 % (mean of 5 runs; [7]: 5.3–9.4 %, with more false calls released: 41.5–78.0 % against our 4.7–31.3 %). In the single production run it releases 21.7 % of the false calls and saves about 6.2 h of review per day (including the 10 % audit). The 1 % target is not met on every day yet (6 of 38 days, single run), one burst period fails it in all 5 runs, and the 40 % release target is not reached.

### Future work: fix the cause, then confirm it

1. **Fix the cause:** more training data for the rare component codes (1, 12, 52, 8; not in this dataset yet); for sudden defect bursts on one day, confirm the [process control at the review station](#application-layer-on-the-line-statistical-process-control-not-part-of-the-model) on new data.
2. **Confirm:** test on new line data with operator labels fed into retraining; a time study at the review station to replace the 20 s assumption.
3. **Extend:** threshold methods for shifting data (weighted or Mondrian conformal prediction); a board-level decision with its own guarantee (needs at least 299 defective boards; the development half has 272); a process investigation of the components with the highest defect rates.

## 10. Reproduce the final test

The test a reviewer can run again is the final test: the frozen system on the test half. **Recommended: the Jupyter notebook in Google Colab.** Click the badge, choose *Runtime → Run all*, wait about 5 to 10 minutes. It gets the code, installs five libraries, downloads the data (333 MB), runs the 5 runs, compares them with the reported numbers and plots the result. Nothing to install on your computer, and every reviewer runs the same Linux environment.

[![Re-run in Colab](https://img.shields.io/badge/re--run-Google%20Colab-f9ab00)](https://colab.research.google.com/github/bodhi584/aoi-false-call-classification/blob/main/notebooks/reproduce_final_test.ipynb) · notebook: [`notebooks/reproduce_final_test.ipynb`](notebooks/reproduce_final_test.ipynb), also runs in any local Jupyter. Checked in Colab on 29 Dec 2026: all reported numbers reproduced exactly (5 runs in about 6 minutes on 2 CPU cores).

Without Colab, one command on your own computer (Python 3.11+, internet, 1 GB disk, about 3 minutes):

```bash
git clone https://github.com/bodhi584/aoi-false-call-classification
cd aoi-false-call-classification
python run_final_test.py
```

| Number | Reported | Re-run |
|---|---|---|
| Missed, mean of 5 runs | 1.29 % | 1.29 % |
| Released, mean of 5 runs | 22.7 % | 22.7 % |
| Production run (seed 0) | 1.15 % missed, 21.7 % released | 1.15 %, 21.7 % |

All counts of all 20 windows are identical to the stored file on Linux and Windows; on macOS (Apple silicon) the numbers are close but not identical (mean 1.62 % missed, 24.5 % released), see [`docs/REPRODUCE.md`](docs/REPRODUCE.md). Full output: [`docs/reproduction_log.md`](docs/reproduction_log.md).

**What a re-run proves, and what it does not.** It shows that the numbers come from the code and the public data and are not typed in. It cannot show that the parameters were not adjusted to the test half: for that, the order of the commits in the git history is the evidence (parameters chosen on the development half on 27 Nov 2026, final-test script and result committed afterwards the same evening). The test half was **used again** for analysis after the first run (baselines, ablations, process-control and workload experiments), without changing the model. Details and the dates: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

Everything else: `python reproduce.py` (all tables and figures, about 5 minutes), `python reproduce.py --full` (all experiments from scratch, many hours), `python scripts/demo.py` (one day of alarms through the frozen system), `python -m pytest -q` (unit tests).

## 11. Repository guide

Every folder opens on a README with figures, tables or instructions.

| I want to see … | Go to |
|---|---|
| The whole story from requirement to result | [`docs/results_story.md`](docs/results_story.md) |
| All numbers as tables | [`docs/results_tables.md`](docs/results_tables.md) · [which script made which table](docs/scripts_and_tables.md) |
| Baseline and design | [`docs/design_p3.md`](docs/design_p3.md) · [test plan](docs/test_plan.md) |
| Literature and the papers we cite | [report](docs/milestones/literature_report.pdf) · [papers](docs/papers) · [`docs/literature/`](docs/literature) |
| Figures | [`docs/img`](docs/img) (with a [gallery](docs/img/README.md)) |
| Results, with charts and tables | [`results/`](results) |
| Code | [`src/`](src) · [`scripts/`](scripts) · [`tests/`](tests) |
| Interactive demo | [`docs/line_sim_model/`](docs/line_sim_model) · [`docs/line_sim/`](docs/line_sim) |
| Milestone slides and reports | [`docs/milestones/`](docs/milestones) |
| Final report and final presentation | [`docs/final/`](docs/final) (placed there once final) |
| How the team worked | [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) |

Numbers in brackets are the references of the [report](docs/milestones/literature_report.pdf); the papers are in [`docs/papers`](docs/papers). [7] = Pfab & Rothering (2025).

## 12. Project history

| Milestone | Material |
|---|---|
| P1 · 20 Oct | [proposal](docs/milestones/proposal.pdf) ([Word](docs/milestones/proposal.docx)) · [slides](docs/milestones/slides_p1.pdf) |
| P2 · 3 Nov | [report](docs/milestones/literature_report.pdf) · [slides](docs/milestones/slides_p2.pdf) · [test plan](docs/test_plan.md) · [baseline code](scripts/replicate_pfab2025.py) |
| P3 · 24 Nov | [slides (Google Slides)](https://docs.google.com/presentation/d/1fc6YqLswQVtB1T5kG8M6m11M_FwTKe3LpQccWNHI1P0/edit?usp=sharing) · [PDF](docs/milestones/slides_p3.pdf) · [design](docs/design_p3.md) |
| P4 · 8 Dec | [slides (PDF)](docs/milestones/slides_p4.pdf) · [development half: experiments and decisions](docs/results_story.md) · [figures](docs/img/p4) |
| P5 · 22 Dec | [slides (PDF)](docs/milestones/slides_p5.pdf) · [final test and analysis](docs/results_story.md#p5-final-test-of-the-frozen-model-test-half-run-once) · [figures](docs/img/p5) |
| Final · 12 Jan | final report and presentation: [`docs/final/`](docs/final) (to be added when final) |

## 13. Team

Yu Han · Meron Hagos · Alejandro Rivas, Team 1. Supervisor: Dr. Hamidreza Heidari, Technische Hochschule Deggendorf.

Code: MIT licence ([LICENSE](LICENSE)). Data: Siemens AG, CC BY-NC 3.0, not included.
