# Second check of AOI alarms with machine learning

**Release most false calls of an automated optical inspection (AOI) without missing true defects.**
Case study *Intelligent Systems in Production* · Technische Hochschule Deggendorf (THD) · Team 1 · Prof. Dr.-Ing. Hamidreza Heidari
Yu Han · Meron Hagos · Alejandro Rivas

[![Live demo](https://img.shields.io/badge/live%20demo-model%20on%20the%20line-2b7de9)](https://bodhi584.github.io/aoi-false-call-classification/line_sim_model/)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Code licence](https://img.shields.io/badge/code-MIT-green)
![Data](https://img.shields.io/badge/data-Siemens%20AOI%2C%20CC%20BY--NC%203.0-lightgrey)

## Project summary

**Problem.** After soldering, an AOI machine flags suspicious solder joints and a person checks every alarm. About 99 % of the alarms are false calls, so most of the manual work is wasted. We want a second check that releases false calls without a manual check, but lets at most **1 % of the true defects** pass in every period.

**Data.** 440,274 AOI-flagged solder joints from one Siemens line over 132 days, in time order, 75 features each, labelled by the manual inspection ([Mendeley Data](https://data.mendeley.com/datasets/99jzmh9658/2), CC BY-NC 3.0). The first half is for development, the second half is for one final test on unseen data.

**Starting point.** The balanced random forest of Pfab & Rothering (2025), called [7] below. On later data it misses 5.3–9.4 % of the true defects instead of 1 %.

**Our system.** A balanced random forest scores every flagged joint. Joints below a threshold are released, all others go to the operator. Two additions to [7]: **retraining every 14 days** against drift of the data, and a **Neyman–Pearson threshold** recomputed at every retraining, so that at most 1 % of the true defects are released (95 % confidence). A random 10 % audit of the released joints supplies labels.

![System](docs/img/system_diagram.png)

**Result.** On unseen data the system misses **1.29 %** of the true defects and releases **22.7 %** of the false calls (mean of 5 runs). In a simulated production run it saves about **6.2 hours of manual review per day**.

## Key results

| | Result |
|---|---|
| True defects missed, whole test half | **1.29 %** (5 runs, range 0.70–1.95 %); limit 1 % |
| False calls released, whole test half | **22.7 %** (5 runs, range 19.2–25.5 %) |
| Same five slices as [7] | missed **0.0–2.5 %** vs **5.3–9.4 %** in [7] |
| Production run (seed 0, one run) | 1.15 % missed · 21.7 % released · 5,793 → 4,678 calls per day · **6.2 h review time saved per day** (at 20 s per call, an assumption) |

Evaluation of the model uses the mean of 5 runs (seeds 0–4); the production simulation uses one run (seed 0), because a real line runs one model. Full numbers: [results story](docs/results_story.md) and [results tables](docs/results_tables.md).

## Results and evaluation (P5, final test on unseen data)

The test half (days 84–132, 38 production days) was evaluated once with the frozen system.

### Hour by hour: the risk sits in a few hours

True defects were released in only **17 of 436 production hours**. **One hour (day 119, 18:00) holds 45 % of all misses**: rarely seen component codes (1 and 52) appeared that the model had barely seen. The large burst of that morning (component 3) was caught. The 8 worst hours hold 82 % of the misses. The median operator workload drops from 270 to 203 calls per hour.

![Hour by hour on the test half](docs/img/p5/10_hourly_overview.png)

### Day by day: 29 of 38 days have no miss

On 29 of 38 production days none of the 5 runs missed a true defect; days 116–127 hold nearly all misses. The share of released false calls per day has a median of 14 % (range 0–68 %). A single day cannot test the 1 % limit: most days have fewer than 50 true defects, so one miss is already above 2 %. The limit is therefore judged on periods of at least 299 true defects.

![Day by day on the test half](docs/img/p5/4_daily_release_miss.png)

### Periods and the whole test half

| Period (≥ 299 true defects) | Missed | Runs above 1 % | Released |
|---|---|---|---|
| 1 · days 84–111 (460 TD) | 0.48 % | 0 of 5 | 26.7 % |
| 2 · days 112–125 (1,130 TD) | **2.23 %** | 5 of 5 | 18.8 % |
| 3 · days 126–132 (1,283 TD) | 0.75 % | 1 of 5 | 9.2 % |
| Whole test half | 1.29 % | | 22.7 % |

The limit holds in two of three periods. Period 2 contains the burst of day 119. About one true defect per day is missed on average. The threshold rule is fixed; its value follows the data: t is recomputed at every retraining (0.067, 0.084, 0.054, 0.031 for the production run).

### Comparison with the baseline [7]

System of [7]: trained once, fixed threshold. Our system: retraining every 14 days and a Neyman–Pearson threshold. Both on the same five time slices of the test half (ours: mean of 5 runs; [7]: Table IV of the paper). In every slice ours misses fewer true defects and releases fewer false calls.

![Our system vs [7] on the five slices](docs/img/p5/5_vs_ref7.png)

| Five slices of [7] | Ours | [7] |
|---|---|---|
| True defects missed | **0.0–2.5 %** | 5.3–9.4 % |
| False calls released | 4.7–31.3 % | 41.5–78.0 % |

Our system stays under 1 % in 4 of 5 slices; slice 4, with the burst of day 119, is at 2.5 %.

<details>
<summary>Ablations on our own system (whole test half, mean of 5 runs)</summary>

| Variant | Missed | Released |
|---|---|---|
| Frozen system (retraining every 14 days, Neyman–Pearson 95 %) | 1.29 % | 22.7 % |
| No retraining | 2.24 % | 21.1 % |
| Plain 1 % quantile threshold | 4.25 % | 40.9 % |
| Threshold rule of [7] on our forest | 8.01 % | 59.7 % |
| Classical 0.5 cut | 31.6 % | 91.8 % |

Each line changes one part of our system. These are not per slice, so they are not compared with the table of [7].
</details>

## Industrial relevance

### Simulated production run

A real line runs one model, so the simulation replays the test half board by board with one model (seed 0): **21.7 % of the false calls released, 1.15 % of the true defects missed** (33 of 2,873). Including the 10 % audit, the operator checks **4,678 instead of 5,793 calls per day (−19 %)**, which saves **about 6.2 h of review per day** (32.2 → 26.0 h, 0.77 shift) at an assumed 20 s per call (5 s: 1.5 h, 45 s: 14.0 h). In this run, 6 of 38 days are above 1 %.

**Live demo, no installation:**
[model scores and threshold, call by call](https://bodhi584.github.io/aoi-false-call-classification/line_sim_model/) · [workload and operator hours](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)

[![Line simulation](docs/img/demo_line_sim.png)](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)

### Deployment on a line

The model runs on an industrial edge PC between the AOI and the review station; the AOI program stays untouched. The AOI sends the call data, the edge PC scores a board in about 0.02 s on one CPU core (no GPU, no cloud) and returns the release list. Operator verdicts and the 10 % audit go back to the edge PC, which retrains every 14 days; a quality engineer checks the new model before it goes live. If the edge PC is down, every call goes to the operator, exactly as today.

## Critical discussion

**Strengths.**
- On the five slices of [7]: 0.0–2.5 % missed against 5.3–9.4 %.
- 29 of 38 days with no miss in any run.
- Fits the line without changing the AOI: 19 % fewer calls, about 6.2 h less review per day.

**Limits.**
- 6 of 38 days above 1 % in the production run; most days have fewer than 50 true defects, so one miss is already above 2 %.
- Component codes 1, 12, 52 and 8 hold 85 % of the misses: the forest had barely seen them (component 1 had 9 true defects before day 112, component 52 only 1), and the threshold set did not represent them either.
- The test half is used up: the frozen model was evaluated on it once, and baselines and analysis were added afterwards on the same data (declared in the [results story](docs/results_story.md#9-limitations)). Any new design needs fresh data.
- One production line over 132 days, anonymised data, labels with an unknown error rate; released joints are labelled only through the audit. The 20 s per call is an assumption.

## Future work

1. **Fix the cause:** more training data for the rare component codes (not in this dataset); for sudden bursts on one day, statistical process control (SPC) at the review station that sends suspicious boards back to manual inspection.
2. **Confirm:** test on new line data with operator labels fed into retraining; a time study at the review station to replace the 20 s assumption.
3. **Extend:** threshold methods for shifting data (weighted or Mondrian conformal prediction); a board-level decision with its own guarantee; a process investigation of the components with the highest defect rates.

## How we got here (P1–P4)

Baseline reproduction, theory and design are in [`docs/design_p3.md`](docs/design_p3.md). All parameters of the frozen system were chosen on the development half only (days 1–64): 300 trees, retraining every 14 days on all history, threshold from the latest 500 true defects, 10 % audit. The balanced random forest with the Neyman–Pearson threshold is the only one of 12 model settings that holds the 1 % limit there ([tables](docs/results_tables.md), [story](docs/results_story.md)).

## Repository guide

| I want to see … | Go to |
|---|---|
| The whole story from requirement to result | [`docs/results_story.md`](docs/results_story.md) |
| All numbers as tables | [`docs/results_tables.md`](docs/results_tables.md) · [which script made which table](docs/scripts_and_tables.md) |
| Baseline and design (P2, P3) | [`docs/design_p3.md`](docs/design_p3.md) · [test plan](docs/test_plan.md) |
| Literature and the papers we cite | [report](docs/milestones/literature_report.pdf) · [papers](docs/papers) |
| Figures | [`docs/img`](docs/img) |
| Code | [`src/p4_sim.py`](src/p4_sim.py) (rolling simulation) · [`scripts/`](scripts) (experiments, figures) · [`tests/`](tests) |
| Raw results | [`results/`](results) (JSON, one file per experiment) |

### Milestones

| Milestone | Material |
|---|---|
| P1 · 20 Oct | [proposal](docs/milestones/proposal.pdf) ([Word](docs/milestones/proposal.docx)) · [slides](docs/milestones/slides_p1.pdf) |
| P2 · 3 Nov | [report](docs/milestones/literature_report.pdf) · [slides](docs/milestones/slides_p2.pdf) · [test plan](docs/test_plan.md) · [baseline code](scripts/replicate_pfab2025.py) |
| P3 · 24 Nov | [slides (Google Slides)](https://docs.google.com/presentation/d/1fc6YqLswQVtB1T5kG8M6m11M_FwTKe3LpQccWNHI1P0/edit?usp=sharing) · [PDF](docs/milestones/slides_p3.pdf) · [design](docs/design_p3.md) |
| P4 · 8 Dec | [development half: experiments and decisions](docs/results_story.md) · [figures](docs/img/p4) |
| P5 · 22 Dec | [slides (Google Slides)](https://docs.google.com/presentation/d/1qKZJdTTRalB9Fy-s4-rNNu-dOXQYi3kTs3rDdN1fjV0/edit) · [final test and analysis](docs/results_story.md#p5-final-test-of-the-frozen-model-test-half-run-once) · [figures](docs/img/p5) |
| Final · 12 Jan | final presentation and report (planned) |

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py            # quick, about 5 minutes
python reproduce.py --full     # all experiments from scratch
python scripts/demo.py         # one day of alarms -> frozen system -> decisions
python -m pytest -q            # unit tests
```

The data are downloaded from Mendeley Data and checked by SHA-256; they are not stored here. To work on the project, see [CONTRIBUTING.md](docs/CONTRIBUTING.md).

## References and licence

Numbers in brackets are the references of the [report](docs/milestones/literature_report.pdf); the papers are in [`docs/papers`](docs/papers). [7] = Pfab & Rothering (2025). Code: MIT licence ([LICENSE](LICENSE)).
