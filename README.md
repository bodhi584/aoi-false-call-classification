# Second check of AOI alarms with machine learning

**Release most false calls of an automated optical inspection (AOI) without missing true defects.**
Case study *Intelligent Systems in Production* · Technische Hochschule Deggendorf (THD) · Team 1 · Prof. Dr.-Ing. Hamidreza Heidari
Yu Han · Meron Hagos · Alejandro Rivas

[![Live demo](https://img.shields.io/badge/live%20demo-line%20simulation-2b7de9)](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Code licence](https://img.shields.io/badge/code-MIT-green)
![Data](https://img.shields.io/badge/data-Siemens%20AOI%2C%20CC%20BY--NC%203.0-lightgrey)

## Key results

Siemens production data, 440,274 AOI-flagged solder joints in time order. The model is built on the first half of the days and tested **once** on the unseen second half.

| | Result | Requirement |
|---|---|---|
| **True defects missed** | **1.29 %** (5 runs, 0.70–1.95 %) | at most 1 % |
| **False calls released** (no manual check) | **22.7 %** (5 runs, 19.2–25.5 %) | as many as possible |
| **Against the baseline [7]**, same five slices | missed **0.0–2.5 %** vs **5.3–9.4 %** | |
| **Operator time on the line** (one production run) | **about 1,100 fewer calls per day, 6.2 h saved per day** (32.2 → 26.0 h) | |

[7] = Pfab & Rothering (2025), the balanced random forest we start from. Model results are the mean of 5 runs (seeds); the line simulation shows one production run (seed 0: 1.15 % missed, 21.7 % released). Full numbers and caveats: [results story](docs/results_story.md).

![Our model vs the baseline [7] on the five test slices](docs/img/p5/5_vs_ref7.png)

## The problem

The AOI flags solder joints and a person checks every alarm. About 99 % of the alarms are false calls. We want a second check that releases false calls, but lets at most 1 % of the true defects pass in every period. The model of [7] releases enough false calls, but on later data it misses 5.3–9.4 % of the true defects instead of 1 %.

![Goal and baseline](docs/img/slides/target7.png)

## Our solution

A balanced random forest scores every flagged joint. Joints below a threshold are released; all others go to the operator. Two additions to [7]:

- **Retraining every 14 days** on all labelled history, against drift of the data.
- **A Neyman–Pearson threshold**, recomputed at every retraining, so that at most 1 % of the true defects are released (95 % confidence). A random 10 % audit of the released joints supplies the labels.

![System](docs/img/system_diagram.png)

All parameters were chosen on the development half only (days 1–64): 300 trees, 14-day retraining, threshold from the latest 500 true defects, 10 % audit. It is the only one of 12 model settings that holds the 1 % limit there ([P4 tables](docs/results_tables.md)).

## Results on unseen data

Hour by hour: true defects were released in only 17 of 436 production hours. One hour (day 119, 18:00, a burst of rarely seen component codes) holds 45 % of all misses.

![Hour by hour on the test half](docs/img/p5/10_hourly_overview.png)

More detail: [threshold over time](docs/img/p5/2_threshold_over_time.png) · [day by day](docs/img/p5/4_daily_release_miss.png) · [baselines](docs/img/p5/6_baselines.png) · [misses by component](docs/img/p5/7_misses_by_component.png) · all figures in [`docs/img/p5`](docs/img/p5).

## Live demo: the model on a production line

**[Open the line simulation](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)** (in the browser, no installation). It replays the test half board by board: where every AOI call goes, how the model decides call by call, what it misses and how many operator hours it saves.

[![Line simulation](docs/img/demo_line_sim.png)](https://bodhi584.github.io/aoi-false-call-classification/line_sim/)

## Limits and next steps

- One production line over 132 days, anonymised data, labels with unknown error rate; released joints are labelled only through the audit.
- Rare component codes with few earlier defects cause most of the remaining misses; they need more training data.
- A sudden batch of defects on one day can still break the 1 % limit on that day. Future work: control the line with statistical process control (SPC) on top of the model.
- The test half is used up: the frozen model was evaluated on it once, and baselines and analysis were added afterwards on the same data ([declared](docs/results_story.md#9-limitations)). Any new design needs fresh data.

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
| P2 · 3 Nov | [report](docs/milestones/literature_report.pdf) · [slides](docs/milestones/slides_p2.pdf) · [test plan](docs/test_plan.md) · [baseline code](scripts/replicate_pfab2025.py) · [data understanding](notebooks/data_understanding.ipynb) |
| P3 · 24 Nov | [slides (Google Slides)](https://docs.google.com/presentation/d/1fc6YqLswQVtB1T5kG8M6m11M_FwTKe3LpQccWNHI1P0/edit?usp=sharing) · [PDF](docs/milestones/slides_p3.pdf) · [design](docs/design_p3.md) |
| P4 · 8 Dec | [development half: experiments and decisions](docs/results_story.md) · [figures](docs/img/p4) |
| P5 · 22 Dec | [final test and analysis](docs/results_story.md#p5-final-test-of-the-frozen-model-test-half-run-once) · [figures](docs/img/p5) · [live demo](https://bodhi584.github.io/aoi-false-call-classification/line_sim/) |
| Final · 12 Jan | final presentation and report (planned) |

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py            # quick, about 5 minutes
python reproduce.py --full     # all experiments from scratch
python scripts/demo.py         # one day of alarms -> frozen system -> decisions
python -m pytest -q            # unit tests
```

The data are downloaded from [Mendeley Data](https://data.mendeley.com/datasets/99jzmh9658/2) and checked by SHA-256; they are not stored here (CC BY-NC 3.0). To work on the project, see [CONTRIBUTING.md](docs/CONTRIBUTING.md).

## References and licence

Numbers in brackets are the references of the [report](docs/milestones/literature_report.pdf); the papers are in [`docs/papers`](docs/papers). Code: MIT licence ([LICENSE](LICENSE)).
