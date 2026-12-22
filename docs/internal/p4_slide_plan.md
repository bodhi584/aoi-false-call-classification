# P4 slide plan — 8 Dec 2026 (Detailed Modeling, Algorithm Development & Implementation)

**10 minutes, 9 content slides.** Meron and Alejandro each pick their slides and write their own name in the "Speaker" column.

**Rules for every slide (Yu Han, 2 Dec): detailed slides, simple talk.** The lecturer reads the slides and asks questions; he does not follow a long talk.
- The title is the message. The slide is **detailed**: the figure plus the full table or numbers behind it, each with its table ID, so every likely question can be answered by pointing at the slide.
- The **talk is short**: 2–3 sentences per slide (about 20–30 seconds). Everything else stays on the slide, in the notes or in a backup slide.
- Every number comes from [`results_tables.md`](../results_tables.md); the table ID is given per slide.
- Each slide has a **hook**: a question we want the lecturer to ask. The answer is prepared in the speaker notes, taken from [`results_story.md`](../results_story.md).
- **P4 shows only the development half (data days 1–64).** The final test of the frozen model belongs to P5 (22 Dec: "results, evaluation, discussion"). Slide 10 announces it.

**Lecturer's list for 8 Dec, and where each item is covered:**

| lecturer item | slides |
|---|---|
| Model development (mathematical or computational) | 2, 7 |
| Algorithm steps and decision logic | 2 |
| Implementation progress (code, software architecture) | 3 |
| Data preparation: preprocessing, feature selection, parameters | 4, 5 |
| Experimental design: test scenarios, metrics, baselines, validation | 6, 7, 8 |
| Technical challenges and fixes | 9 |

---

## Slides

| # | Title (the message) | Figure | Data | Hook question → answer | Speaker |
|---|---|---|---|---|---|
| 1 | Title · progress since P3: "From design to a frozen, tested model" | **P3 plan → P4 result table** (below) | [P4-1]–[P4-11], [RCA-5] | "What changed since P3?" → every open design choice is now decided by data; one assumption (i.i.d. true defects) broke | |
| 2 | **Model and algorithm: score → Neyman–Pearson threshold → release; retrain every 14 days** | `../img/slides/rolling_steps.png` (P3 slide 3a), updated with the frozen values, and the 3 formulas: s(x) = share of trees voting defect; k = max{r : Binom(r−1; m, 0.01) ≤ 0.05}; release if s(x) < t = s(k) | [D3]; story §3 | "Why the 2nd lowest score?" → for m = 500, k = 2 is the largest rank with ≤ 5 % risk of more than 1 % misses; the plain quantile (rank 6) keeps the limit only about half the time | |
| 3 | **Implementation: a day-by-day production simulation in Python** | code architecture: `src/p4_sim.py` (data, threshold, rolling simulation) → `scripts/p4_run_*.py` (experiments) → `results/*.json` → `make_results_tables.py` / `make_results_figures.py`; scikit-learn 1.9.1, imbalanced-learn 0.14.2; 11 tests; `reproduce.py` rebuilds everything; **run time [P4-13]: one retraining on 220,137 joints takes 6.7 s, scoring takes 0.014 ms per joint (2 CPUs)** | story §13, [P4-13] | "Where do labels of released joints come from?" → only a random 10 % audit, as in production; the other released joints stay unlabelled in the simulation | |
| 4 | **Data preparation: 75 features → 206 inputs; development = days 1–64, test = days 64–101 (final test in P5)** | split bar (development / test, T0 = day 40, periods of ≥ 299 true defects) | [D1], [D2] | "Why periods of 299 true defects?" → smallest sample where 1 % can be checked at 95 % (0.99^299 = 4.95 %) | |
| 5 | **Which feature relates to defects? No strong correlation; the component code is the strongest factor** (answers the lecturer's P3 questions 1 and 2) | `../img/rca/association_strength.png`; feature selection table [P4-12] | [RCA-1]–[RCA-4], [P4-7], [P4-12] | "So what is the root cause?" → defects are event-driven: 14 days hold 79.7 % of all true defects, mostly from one component each (`../img/rca/bursts_by_component.png`, backup) | |
| 6 | **Experimental design: 9 experiments, one selection rule** | table: scenario → what varies → table ID; rule: worst period ≤ 1 % missed in every seed, then the highest released share; metrics: worst missed %, released %; baselines: [7]'s cross-validated threshold, 0.5 cut, train once; validation: development half only, 5 seeds | story §4, [P4-1]–[P4-11] | "Why the worst case and not the mean?" → the 1 % is a guarantee per period; the mean would hide the burst periods | |
| 7 | **Only the balanced random forest and only the Neyman–Pearson threshold hold 1 %** (answers lecturer question 3) | `../img/evidence/1_model.png` and `../img/evidence/2_threshold.png` (two panels or two half-slides) | [P4-9], [P4-10] | "Why not XGBoost?" → in the same system it missed up to 20 %; "Why Neyman–Pearson?" → the others miss 14–54 % | |
| 8 | **Tuning: 300 trees, sqrt, leaf 5; m = 500, every 14 days, audit 10 % → frozen model** | `../img/evidence/8_tuning_curves.png` | [P4-4], [P4-6], [P4-11] | "Is that the optimum?" → trees, features and audit peak at the chosen value; m and the interval sit at the edge of the safe region; leaf 5 passes but is not robust (honest limitation) | |
| 9 | **Technical challenges and fixes** | 4 rows: problem → evidence → fix | story §5.1, §5.4, §6 | "Why does the 1 % break?" → bursts and call floods break the i.i.d. assumption of the threshold | |
| 10 | **Next (22 Dec, P5): final test of the frozen model on days 64–101, run once** | one line, no numbers | — | "Will it hold 1 %?" → "That is the question of the final test in P5." | |
| 11 | Thank you | — | — | — | |
| 12 | References | — | — | — | |
| B1–B5 | Backup: `evidence/3_retraining.png`, `evidence/4_m_audit.png`, `evidence/5_forest.png`, `rca/bursts_by_component.png`, `p4/burst_threshold_set.png` | | | only if asked | |

**Slide 1 content: P3 plan → P4 result**

| P3 said (24 Nov) | P4 result | evidence |
|---|---|---|
| retraining interval: an experiment factor, start weekly | every 14 days; all 7- and 10-day settings fail | [P4-5], [P4-11] |
| training window: all history or sliding | all history (the 28-day window misses more) | [P4-5] |
| threshold set m ≥ 299, size decided in the simulation | m = 500; m = 299 misses 34–54 % | [P4-1], [P4-6] |
| audit share small, an experiment factor | 10 % | [P4-6] |
| forest F1–F4 = library defaults, to be tuned | 300 trees, sqrt, leaf 5, 1:1: released 3.1 % → 8.1 % | [P4-4] |
| BRF vs weighted RF: no clear winner in theory | BRF holds 1 %, weighted RF does not (1.84 %) | [P4-9] |
| drift → retrain on a fixed schedule | confirmed: every 14 days releases more than train once (8.12 % vs 7.28 %) | [P4-10] |
| assumption: true defects are i.i.d. (NP) | **broken**: 14 days hold 79.7 % of all true defects | [RCA-5] |
| assumption: the most recent data are the most informative | only partly: all history beats a 28-day window | [P4-5] |
| assumption: labels are mostly correct; labels are back before the next retraining | not testable in the data; kept as limitations | story §10 |

**Slide 9 content (four challenges):**

| challenge | evidence | fix |
|---|---|---|
| Defect bursts: 286 of the first 299 threshold-set defects came from one day | `p4/burst_threshold_set.png`; m = 299 fails with 34–54 % missed [P4-1] | larger threshold set (m = 500) |
| Score ties: with leaf 1, the threshold was exactly 0 in 74–75 % of retrainings, so nothing was released | story §5.4 | min samples per leaf 5 → 3.1 % → 8.1 % released |
| No true defects in a short training window → the training crashed | story §5.1 | keep the previous model if a window has < 50 true defects |
| Call floods: one component's AOI calls rise far above their usual level on single days | [B2] (descriptive, development half) | per-component monitoring (future work) |

---

## Split into three parts (about 3 minutes each)

| part | slides | story line | lecturer's questions it must answer |
|---|---|---|---|
| **1 · What we built** — Alejandro | 1 title, 2 model and algorithm, 3 implementation, 4 data preparation | the system: score → threshold → release, retrain every 14 days; how it is coded; how the data are prepared and split | Why the 2nd lowest score? Where do labels of released joints come from? Why periods of 299 true defects? |
| **2 · How we chose** — Yu Han ([slides](p4_part2_slides.md)) | 5 features, 6 experimental design, 7 model and threshold comparison | what the data say, how we test, and that only BRF and only Neyman–Pearson hold 1 % | Which feature relates most to defects, and what is it physically? Why the worst case? Why not XGBoost? Why Neyman–Pearson? |
| **3 · What we tuned, what broke, what is next** — Meron | 8 tuning, 9 technical challenges, 10 outlook to 22 Dec, 11 thank you | the frozen model, its honest weak point (leaf 5), the four challenges and their fixes, and the teaser for the final test | Is it the optimum? Why does the 1 % break? Will it hold on the test data? |

Part 2 carries the three questions the lecturer asked at P3, so its speaker should know §5.7–§5.10 and §7 of the story well.
