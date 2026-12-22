# AOI false-call release: how the final model was chosen (P4) and how it did on unseen data (P5)

Team 1 · Intelligent Systems in Production · THD · status 9 Dec 2026

This document is the team's base for P4 (8 Dec) and P5 (22 Dec). It tells the story from the requirement to the frozen model, gives the data behind every decision, the final test on unseen data, and answers the questions we expect. **Sections 1–5 and 6–7 (P4) use the development half only (data days 1–64). The section "P5" is the final test of the frozen model on the test half (days 64–101), run once, and its analysis.** Every number comes from [`docs/results_tables.md`](results_tables.md), which `scripts/make_results_tables.py` generates from the result files in [`results/`](../results). Table IDs in brackets (for example **[P4-4]**) point to that file.

---

## 0. The answer in one page

**What we built.** A second check after the AOI. For each joint that the AOI calls, a balanced random forest (BRF) gives a score. Joints that score below a threshold are released without a manual check; all others go to the operator. The threshold comes from the Neyman–Pearson rule, so that at most 1 % of true defects are released, with 95 % confidence. The model is retrained every 14 days, and a random 10 % of the released joints are audited.

**How we chose it.** We designed, tuned and selected everything on the development half (data days 1–64). The rule was strict: missed ≤ 1 % in **every** period of ≥ 299 true defects and for **every** seed, then the highest released share. The experiments chose the frozen model:

| part | chosen | evidence |
|---|---|---|
| S1 retraining | every 14 days | [P4-1], [P4-5], [P4-6] |
| S2 training window | all labelled history | [P4-1], [P4-5] |
| S3 threshold set m | latest 500 true defects (k = 2) | [D3], [P4-1], [P4-6] |
| S4 confidence | 95 % (δ = 5 %) | P3 design, [P4-9] |
| S5 audit share | 10 % | [P4-6] |
| F1–F4 forest | 300 trees, max_features sqrt, min leaf 5, 1:1 sampling | [P4-4] |
| model | balanced random forest: the only model of 12 settings (RF, weighted RF, XGBoost, logistic regression, neural network) that holds 1 % | [P4-9] |

**Result on the development half:** worst period 0.92 % missed, 8.12 % of false calls released (mean of 5 seeds) [P4-4].

**What limits it.** True defects come in bursts concentrated on a few component codes [RCA-5], [B1]. A burst breaks the i.i.d. assumption of the Neyman–Pearson threshold; most failing settings fail on defects of component codes the training data has barely seen (section 5.7a).

**Final test (P5, test half, data days 64–101, run once, 5 seeds), hour by hour and day by day first** [P5-8], [P5-9], [P5-10]:

- A true defect was released in only **17 of 436 production hours**; on **29 of 38 production days** none at all (any seed). The released share per day ranges from 0 to 68 % (median 14 %).
- The misses sit in a few hours: **one hour (day 119, 18:00) holds 45 % of them**, when 29 defects of two rarely seen component codes (1 and 52) appeared. The large burst of that day (component 3, 03:00) was caught.

**Over periods and the whole test half** [P5-1], [P5-2], [P5-3]:

Comparison with [7] always on the same five slices of [7] (per slice: ours = mean of 5 seeds, [7] = Table IV, mean of 10 runs):

| per slice of [7] | ours (frozen model) | [7] BRFC2 |
|---|---|---|
| true defects missed | **0.0–2.5 %** | 5.3–9.4 % |
| false calls released | **4.7–31.3 %** | 41.5–78.0 % |

Our whole test half (one number per seed; not compared with [7], whose numbers are per slice): missed **1.29 %** (0.70–1.95), released **22.7 %** (19.2–25.5).

| whole test half | ours (frozen model) |
|---|---|
| recall | 0.987 |
| periods with missed ≤ 1 % (mean of seeds) | 2 of 3; period 2 (burst of day 119) 2.23 %, all 5 seeds above 1 % |

- About **1,300 false calls fewer to check per production day**, about **one missed true defect per day** [C1].
- **What is fixed and what changes.** The rule is fixed in P4 (BRF, 14-day retraining, latest 500 true defects, t = 2nd-lowest score). The number t is recomputed at every retraining: 0.071 → 0.085 → 0.055 → 0.031 on the test half [P5-4], [P5-5].
- **Where it fails.** The misses fall on burst days, and on component codes with few earlier true defects (codes 1, 12, 52, 8), not on the burst component itself [P5-7]. The next retraining recovers.
- **Baselines on the same data** [P5-6]: without retraining 2.24 % missed; with the plain 1 % quantile 4.25 %; with the threshold of [7] 8.01 %. Only the frozen system stays near 1 %.
- **Application simulation (not part of the model): SPC on the line** [P5-11], [P5-13]. The model alone is not usable by the production requirement (no day above 1 %; it fails on 7 of 38 days). One chart point per inspected board (operator-confirmed true defects, UCL from Phase I); an alarm sends the whole board to the operator. Fixed on the development half, run once on the test half: **missed 0.22 %, all periods ≤ 1 % (worst 0.71 %), released 22.2 %**. Days above 1 %: 7 → 3 of 38 (the remaining three have 30–73 true defects). A chart with one point per 10 minutes did not help (1.25 %), because the worst hour was a single board.

---

## 1. Problem and requirement

- **Process.** After reflow soldering, the AOI flags joints. Most flagged joints are **false calls**: in our data only 1.05 % of the flagged joints are true defects [D1]. An operator checks every flagged joint by hand.
- **Goal.** Release as many false calls as possible without a manual check, while releasing **at most 1 % of the true defects**.
  - The 1 % limit comes from [7] (p. 4, Sect. IV, "realistic requirements from the industrial shopfloor").
  - [7] also names a 40 % release target. We treat 1 % as the hard limit and 40 % as a reference.
- **Baseline.** Pfab & Rothering [7], same Siemens data, same split (first half of the rows / second half), five chronological test slices.
  - Their best balanced random forest (BRFC2) releases 41.5–78.0 % of the false calls and misses 5.3–9.4 % of the true defects in the slices [7, Sect. VI, Table IV].
  - [7] never meets its own 1 % limit on the slices.

**Metrics.**
- **Missed %** = released true defects / true defects (= 1 − recall).
- **Released %** = released false calls / false calls.
- A **period** = consecutive data with at least 299 true defects. With 299 true defects and no miss, the miss rate is ≤ 1 % with 95 % confidence (0.99^299 = 4.95 %). So 299 is the smallest sample in which 1 % can be checked at all.

---

## 2. Data and split

**Data facts [D1].**
- 440,274 flagged joints, 39,742 boards, 101 days with data, 4,622 true defects (1.05 %).
- 70 measurements and 5 categorical features. One-hot coding gives 206 inputs.
- 0 missing values; 6 constant measurements, kept and harmless for trees; 8,752 duplicate rows, kept because they are real repeated calls.
- 7 component codes (meta_feat1) appear only in the test half.
- **Drift:** a classifier separates the first from the last 30 % of the days with AUROC 0.974.

These facts and the root-cause analysis (section 7) describe the structure of the whole data set. They involve no training and no tuning.

**Split [D2].**

| part | rows | data days | true defects | use |
|---|---|---|---|---|
| development | 220,137 | 1–64 | 1,749 | all design, tuning, selection (P4) |
| test | 220,137 | 64–101 | 2,873 | final test of the frozen model (P5), run once |

- **Why this split.** It is the split of [7], so our results compare one-to-one with theirs.
- **Day 64 is cut in the middle**, because the split is by rows.
- **Inside the development half**, the simulation starts at calendar day 40 (T0). That is the first day with at least 2 × 299 labelled true defects before it, enough for a threshold set and a training set.
- **Every model is trained, tuned and selected on the development half only.** The test half is used once, for the final test in P5.

---

## 3. The system (from P3, unchanged)

**Decision path.**
1. The AOI flags a joint.
2. 75 features are coded into 206 inputs.
3. The BRF gives a score s(x) = share of trees that vote "defect".
4. If s(x) < t, the joint is released; otherwise it goes to the operator.

**Adaptation loop**, at every retraining day T:
1. **Threshold set** = the latest m labelled true defects before T. They are never used for training.
2. **Training set** = all other labelled joints before T. The BRF is trained on it.
3. **Threshold** t = the k-th lowest score of the threshold set. k = the largest r with Binom(r − 1; m, 0.01) ≤ 0.05 [14, Alg. 1]; for m = 500, k = 2 [D3].
4. **Check**: the joints until the next retraining are decided with this model and threshold.

**Labels.**
- Every joint sent to the operator gets a label.
- Of the released joints, only the random audit share (10 %) gets one.
- The released joints that are not audited stay unlabelled: in production nobody looks at them.

**Why these four design choices** (P3, from theory, not from results):

| choice | data fact | reason | source |
|---|---|---|---|
| Random forest | linear relations are weak (highest \|r\| = 0.18); labels contain errors | tree models beat neural networks on tabular data; a forest is more robust to label noise than boosting | [8, Sect. 4.2, 5.3], [10, Sect. 2.1], [4, Sect. 3] |
| Balanced RF | 1.05 % true defects | each tree draws a balanced sample; cheaper retraining than weighted RF; no clear winner in accuracy | [10, Sect. 2.2–2.3, 4] |
| Periodic retraining | drift (AUROC 0.974; weekly defect share 0.08–6.65 %) | the most recent data are the most informative; a BRF is a batch model, so we retrain instead of updating incrementally | [12, Sect. 3.1.1, 3.3.1] |
| Neyman–Pearson threshold | the limit is a bound on one class, not a cost | NP controls P(release \| true defect) ≤ α with probability ≥ 1 − δ; it is defined inside the true-defect class, so p(y) drift does not break it | [14] |

**Evidence for every P3 choice.** Each design choice was first derived from theory (P3) and then tested against alternatives on our own development data:

| P3 choice | alternatives tested on our data | result | table |
|---|---|---|---|
| model: BRF | RF, weighted RF, XGBoost, logistic regression, neural network (12 settings) | only BRF holds 1 % | [P4-9] |
| forest parameters F1–F4 | 24 combinations | 300 trees, sqrt, leaf 5, 1:1 | [P4-4] |
| threshold: Neyman–Pearson | 0.5 cut, [7] cross-validated, plain 1 % quantile (on the frozen system); day cap, per type | only NP holds 1 %; the others miss 14–54 % | [P4-10], [P4-2], [P4-3] |
| confidence S4 = 95 % | 90 %, 99 % | 90 % identical; 99 % halves the release | [P4-9] |
| retraining S1 | train once, every 7, 14, 28 d (on the frozen system) | 14 d releases most (8.12 %); once 7.28 %, 28 d 5.21 %, 7 d fails | [P4-10], [P4-5], [P4-6] |
| training window S2 | all history, last 28 d | all history | [P4-1], [P4-5] |
| threshold-set size S3 | m = 299, 500, 750, 1000 | 500 | [P4-1], [P4-6] |
| audit share S5 | 5, 10, 20, 100 % | 10 % | [P4-1], [P4-6] |
| feature selection (all 206 inputs) | top 10 / 20 / 40 of 75 features | all features is the best passing choice | [P4-12] |
| retraining instead of incremental learning | not tested | theory only: a BRF is a batch model [12, Sect. 3.3.1] | — |
| methodology CRISP-DM | not applicable | process standard | — |

**Six evidence figures** (one per method or tool, same layout: released share left, worst-period missed right, 1 % limit in red, the chosen option in green; development half only):

| figure | what it proves |
|---|---|
| [1 Model](img/evidence/1_model.png) | BRF is the only model that holds 1 % |
| [2 Threshold rule](img/evidence/2_threshold.png) | only Neyman–Pearson holds 1 %; 95 % releases twice as much as 99 % |
| [3 Retraining](img/evidence/3_retraining.png) | every 14 days with all history releases most while holding 1 % |
| [4 m and audit](img/evidence/4_m_audit.png) | m = 500 with a 10 % audit is the best passing pair |
| [5 Forest parameters](img/evidence/5_forest.png) | 300 trees, sqrt, leaf 5, 1:1 is the best of 24 settings |
| [8 Tuning curves](img/evidence/8_tuning_curves.png) | trees, features per split and audit peak at the chosen value; m and interval are trade-offs with the optimum at the safe boundary; min leaf 5 is an isolated passing point |

**Parameters.**
- **Forest F1–F4:** number of trees, max_features, min_samples_leaf, sampling ratio.
- **System S1–S5:** retraining interval, training window, threshold-set size m, confidence, audit share.

---

## 4. Selection rule and procedure (P4)

**Rule** (fixed in P3, before any run):
1. A setting **passes** if missed ≤ 1 % in every period and for every seed (5 seeds).
2. Among the passing settings, the one with the highest released share wins.

Using the worst case, not the mean, is deliberate: the limit is a guarantee, not an average.

**Procedure** (one factor group at a time, then re-checked):

| step | question | table |
|---|---|---|
| Exp 1 | which system parameters (S1, S2, S3, S5) with the library-default forest? | [P4-1] |
| Exp 2 | which threshold rule? | [P4-2] |
| Exp 3 | does a day cap or a per-type threshold help? (observation only, not in the P3 plan) | [P4-3] |
| Exp 4 | which forest parameters (F1–F4) on the chosen system? | [P4-4] |
| Exp 5 | is the system still the best with the tuned forest? | [P4-5] |
| Exp 6 | m and audit share with the tuned forest | [P4-6] |
| Exp 7 | is BRF the right model, and is 95 % the right confidence? (check of the P3 choice) | [P4-9] |
| Exp 8 | threshold rules and retraining schedules on the frozen system (check of the P3 choices) | [P4-10] |
| Exp 9 | tuning curves around the frozen model | [P4-11] |
| Exp 10 | feature selection and run time | [P4-12], [P4-13] |

---

## 5. P4 results and decisions (development half)

### 5.1 Experiment 1: system parameters [P4-1]

- **Only NP with m = 500 passes.**
  - Every m = 299 setting fails, with a worst period of 34–54 % missed.
  - The plain 1 % quantile never passes.
- **Passing settings:** train once 5.79 %; every 14 d with all history 3.14 %; every 7 d with the last 28 d 2.02 % (audit 100 %) and 1.66 % (audit 10 %).
- **Decision: every 14 days, all history**, over "train once", although train once released more on this half. Three reasons:
  1. The data drift (AUROC 0.974). A model trained once cannot adapt and cannot learn the 7 component codes that appear only later [D1]. Retraining is a P3 design choice that follows from the drift fact; the experiment chooses its parameters.
  2. Train once is unstable across seeds: one seed released 0 %, another 11.09 %.
  3. With the tuned forest, 14 d reaches 8.12 % [P4-4], more than train once with the default forest.

**On the frozen system** [P4-10]: train once 7.28 % released (worst 0.98 %), every 28 d 5.21 % (0.41 %), every 14 d 8.12 % (0.92 %). With the tuned forest, regular retraining releases more than training once.

![Retraining](img/evidence/3_retraining.png)

**Why m = 299 fails.** True defects come in bursts. The first threshold set held 286 of its 299 true defects from one calendar day (day 39, one component code). The following week was dominated by another burst (day 41, a different component), which the threshold did not represent. This is the i.i.d. challenge that P3 slide 11 predicted. Figure: [`docs/img/p4/burst_threshold_set.png`](img/p4/burst_threshold_set.png).

### 5.2 Experiment 2: threshold rules [P4-2]

Weekly retraining, all history, m = 299, audit 100 %:

| rule | worst missed % | released % |
|---|---|---|
| classical 0.5 cut | 61.65 | 85.59 |
| [7] cross-validated threshold (recall ≥ 0.99, mean of 5 folds) | 23.30 | 26.49 |
| plain 1 % quantile | 53.69 | 12.83 |
| Neyman–Pearson | 50.15 | 10.61 |
| NP + at most 50 per day in the threshold set | 3.92 | 7.05 |
| NP + at most 30 per day | 1.31 | 5.33 |

- No rule holds 1 % with m = 299 under bursts.
- NP is the only rule with a statistical guarantee. Its failure here comes from the burst, not from the rule.
- The day cap shows the cause: spreading the threshold set over more days brings missed down from 50 % to 1.3 %.
- **On the frozen system** (tuned BRF, m 500, every 14 d) the comparison is clearer [P4-10]: NP 95 % holds 1 % (8.12 % released); the plain 1 % quantile misses up to 17.05 % (16.82 % released); [7]'s cross-validated threshold up to 14.29 % (29.25 %); the 0.5 cut up to 54.38 % (82.93 %). The other rules release more only because they release true defects too.

![Threshold rules](img/evidence/2_threshold.png)

### 5.3 Experiment 3: day cap and per-type thresholds [P4-3]

- **Observation only**, because neither is in the P3 plan.
- A cap of 30/day with m = 500 and weekly retraining passes (0.98 %, 6.00 % released).
- A cap of 10/day, and one threshold per inspection type, release almost nothing (0–0.3 %): too few true defects per type for k ≥ 1.

### 5.4 Experiment 4: forest parameters [P4-4]

- 24 settings × 5 seeds on the chosen system.
- **Winner: 300 trees, max_features sqrt, min leaf 5, 1:1 sampling.** 8.12 % released, worst missed 0.92 %. The library defaults reach 3.14 %.
- **All log2 settings fail** (worst 1.30–5.99 %). log2(206) ≈ 7 features per split, against sqrt(206) ≈ 14; our reading is that each tree then sees too few informative features, but we did not test this further.
- **Why min leaf 5 helps (measured).** With leaf 1, the threshold t was exactly 0 in 74–75 % of all retrainings: the 2nd-lowest true-defect score was 0, and no joint can score below 0, so nothing was released. With leaf 5, t was never 0 (mean t 0.06). Larger leaves give finer, non-zero scores.
- **300 trees** gave a higher release than 100 trees with the same other settings (8.12 % vs 6.73 % with leaf 5) [P4-4].

![Forest tuning](img/p4/forest_tuning.png)

### 5.5 Experiment 5: system re-check with the tuned forest [P4-5]

| system | worst missed % | released % |
|---|---|---|
| **every 14 d, all history** | **0.92** | **8.12** |
| every 7 d, all history | 2.29 | 8.63 |
| every 14 d, last 28 d | 1.68 | 7.35 |
| every 7 d, last 28 d | 2.29 | 6.93 |

The choice from Exp 1 still holds.

### 5.6 Experiment 6: threshold-set size m and audit share [P4-6]

- **m = 500, audit 10 %: 8.12 % released; audit 20 %: 7.43 %. Chosen: audit 10 %.**
- **m = 1000** passes (0.56–0.74 %) but releases only about 2.8 %. Before T0 there are only 778 labelled true defects, so the threshold set takes all of them, no model can be trained, and nothing is released at first; later k = 5 is more conservative.
- **m = 750** fails at 14 d (2.79–3.35 %). We did not analyse why; a likely reason is that the threshold set then mixes burst and non-burst days differently, but this is not shown.
- **Every 7-day setting fails** (1.63–4.60 %).
- **Audit 5 %** fails narrowly (1.12 %). Fewer labels of released joints reach the training data; whether this is the cause or seed noise is not shown.

![m and audit](img/p4/system_m_audit.png)

### 5.6a Experiment 9: tuning curves [P4-11]

To check whether the chosen values sit at an optimum, each parameter was changed alone around the frozen model (development half, 5 seeds). **The selection is a constrained maximum**: the highest released share among the values that keep the worst period ≤ 1 %. So the optimum can be the top of a curve, or the boundary where the constraint starts to bind.

![Tuning curves](img/evidence/8_tuning_curves.png)

| parameter | shape of the curve | frozen value | reading |
|---|---|---|---|
| F1 number of trees | peak | 300 | released 6.7 → 7.3 → **8.1** → 6.7 % for 100 / 200 / **300** / 500; 50 and 100 fail. A true interior maximum |
| F2 features per split | peak among passing values | sqrt (14) | 7 (log2) releases more but fails (3.92 %); 20 fails narrowly (1.12 %); 51 passes with 3.89 %. 14 is the best passing value |
| S5 audit share | flat plateau with a small peak | 10 % | 7.3–8.1 % for 10–30 %; 5 % fails narrowly (1.12 %). Insensitive above 10 % |
| S3 threshold-set size m | monotonic trade-off | 500 | smaller m releases more (300: 19.1 %) but misses 39 %; **500 is the smallest m that passes**, so the optimum is the constraint boundary |
| S1 retraining interval | monotonic trade-off | 14 d | shorter intervals release more but 7 and 10 d fail; **14 d is the shortest interval that passes**: boundary optimum |
| F3 min samples per leaf | noisy, only 1 and 5 pass | 5 | released rises with larger leaves, but 2, 3, 8, 12, 20, 40 all fail (1.61–5.53 %). **5 is an isolated passing point**: its neighbours fail by about 0.6 percentage points |

**What this means.**
- Trees, features per split and audit share show a **concave curve** (an inverted U, or a plateau) with the frozen value at or near the top.
- m and the retraining interval are **trade-offs**: release and risk move together, so the best choice is the edge of the safe region, not a peak.
- **min leaf 5 is the weakest choice.** It passes, but its neighbours fail; the worst missed share is close to 1 % everywhere and depends on single seeds. With 5 seeds this is within the noise of the selection, so the release gain from leaf 5 should be called **not robust**. This is a limitation, not a reason to change the frozen model after the test.

### 5.6b Experiment 10: feature selection and run time [P4-12], [P4-13]

**Feature selection.** We kept only the top 10, 20 or 40 of the 75 original features, ranked by permutation importance, in the frozen system.
- **Clean ranking** (computed only on rows before T0, so it never sees the check windows): top 10 passes but releases only 5.92 %; top 20 and top 40 fail (1.84 %, 1.15 %). **All 75 features (8.12 %) is the best passing choice.**
- With the ranking from [P4-7], top 10 released 9.53 %. But that ranking was measured on the late development rows, which are also the simulation's check windows, so it favours the selected features. With the clean ranking the gain disappears.
- **Decision: keep all 206 inputs; no feature selection.** The forest weights the inputs itself, and the gain from a selection is not robust.

**Run time** (2 CPUs): one retraining on all 220,137 development joints takes 6.7 s; scoring one production day (14,313 joints) takes 0.2 s, 0.014 ms per joint. Retraining every 14 days and scoring in real time are no computational problem.

### 5.7 Experiment 7: model choice and confidence [P4-9]

Same system as the frozen model; only the model changes. Each model gets its library defaults and one variant. This experiment checks the P3 model choice on our own data. It uses the development half only.

| model | worst missed % | passes | released % (mean, min–max) |
|---|---|---|---|
| **BRF (frozen)** | **0.92** | **yes** | **8.12** (5.99–12.54) |
| BRF, NP 99 % | 0.74 | yes | 3.70 (2.93–4.23) |
| RF / weighted RF, leaf 1 | 0.00 | yes | 0.00 (releases nothing) |
| RF, leaf 5 | 3.23 | no | 9.60 (7.51–13.88) |
| weighted RF, leaf 5 | 1.84 | no | 9.20 (8.24–10.79) |
| XGBoost, no weights | 13.82 | no | 10.05 (8.10–11.62) |
| XGBoost, balanced weights | 20.05 | no | 7.08 (2.33–11.85) |
| neural network 64 / 128-64 | 32.03 / 30.65 | no | 3.48 / 2.87 |
| logistic regression / C 0.1 | 3.23 / 2.30 | no | 2.37 / 0.76 |

- **BRF is the only model that releases something and keeps 1 % in every period and seed.**
- **RF and weighted RF with leaf 5 release slightly more on average (9.2–9.6 %) but break the limit in some seeds** (worst 1.84–3.23 %). BRF is more stable across seeds; a likely reason is that each of its trees sees a fresh balanced sample of the true defects.
- **RF and weighted RF with leaf 1 release nothing.** Like BRF with leaf 1, their scores tie at 0, so the threshold is 0.
- **XGBoost** misses 13.8–20.1 % in the first period, the burst period. We did not analyse why; one likely reason is that boosting fits the training defects closely, so defects of a new kind get very low scores. [7] also reports an unstable threshold for XGBoost.
- **Neural networks** are unstable across seeds (worst 30–32 %) and release little. **Logistic regression** releases little and still misses 2.3–3.2 %, consistent with the weak linear relations in the data (highest \|r\| = 0.18) [RCA-2].
- **Confidence:** 90 % gives the same rank k = 2 as 95 % for m = 500, so it is identical. 99 % (k = 1) is safer but halves the release share (3.70 %). **95 % keeps the limit with twice the release.**

![Model comparison](img/evidence/1_model.png)

### 5.7a Why the failing settings fail (diagnosis, added 3 Dec)

The experiments above say *which* settings fail. [`scripts/p4_why.py`](../scripts/p4_why.py) (output `results/p4_why.json`) looks at *where* their missed true defects come from. Development half only; the model and every decision stay unchanged. It reproduces the stored runs exactly (same missed counts per window).

**Common thread.** At the first retraining (day 40) the forest has only **278 training true defects** (778 labelled, 500 held out for the threshold). Almost every missed defect in the failing runs belongs to a component code with **0–5 training defects** (codes 2, 8, 10, 12). Component 2 had 2 training defects and 162 in days 40–53 (burst day 41). This is the same finding as the root-cause analysis (section 7): defects are component-specific and come in bursts.

| Setting | Measured cause | Numbers |
|---|---|---|
| **XGBoost** (fails, 13.8–20.1 %) | Learns "component 2 = no defect" and gives the day-41 burst scores ≈ 0. | 84 of 87 missed defects are component 2 (2 training defects). 35 % of XGBoost's split weight is on the component code, 13 % for BRF. Window AUROC 0.53 (BRF 0.61–0.63). Same result in all 5 seeds. |
| **RF vs BRF** (RF leaf 5 fails in 1 of 5 seeds; RF leaf 1 releases nothing) | RF trees see 1 % defects, so true-defect scores pile up near 0. The rank-2 threshold sits in this pile and jumps with the seed. | RF t = 0.00003–0.00033 (×10 between seeds), missed 0–14 in days 40–53. BRF (each tree 1:1) t = 0.071–0.096, missed 1–4. RF ranks slightly better overall (AUROC 0.68–0.71), but the low tail, which decides the 1 %, is unstable. |
| **log2 features** (fails, 1.15–3.92 %) | Threshold 2–3× higher, so more joints fall below it, including defects of rare components. | t = 0.18–0.22 (sqrt: 0.07–0.10); released in days 40–53 19–22 % (sqrt 11–16 %); missed 5–17, all of components 2, 8, 10, 12. Component share of splits is unchanged (13 %). That log2 (7 inputs per split, sqrt 14) makes weaker trees with compressed scores is our reading. |
| **m = 750** (fails in 2 of 5 seeds, 2.79–3.35 %) | (1) At day 40 only 28 training defects are left (< 50): no model, nothing released for 14 days. (2) The larger held-out set takes component 12 out of training. | Component 12 training defects at day 68: 10 with m = 500, 3 with m = 750 (7 sit in the threshold set). Day 76 has 14 component-12 defects: m = 750 misses 10–11, m = 500 misses 0. |
| **7-day retraining** (fails, 1.31–2.29 %) | Not more misses: a smaller period. With 7-day windows the second period has only 306 true defects (14-day: 537), so the 1 % limit is 3 missed defects. | Total missed in the development half: 7-day 3–7, 14-day 5–8. Re-pooled with the 14-day period boundaries, every 7-day run passes (worst 0.93 %). Released 8.6 % vs 8.1 % (mean of seeds; seed range 6–12.5 %). Under the rule fixed before the experiments it fails; the difference is within seed noise, so 14 days stays. |

**What this means.** The 1 % limit is decided by a handful of joints (a period of 300–540 true defects allows 3–5 misses). The failures are not random noise in the model: they are defects of component codes the training data has barely seen. The remedy is more training data for these component codes (future work), not a rule added before the model.

### 5.8 Feature importance (lecturer question 1) [P4-7], [P4-8]

- **Method.** Permutation importance = drop in average precision when one feature is shuffled. The one-hot columns of a categorical feature are shuffled together. Fit on the first 80 % of the development half, measured on the last 20 % (44,028 rows, 326 true defects).
- **Overall top 5:** inspection_feat48 (0.131), inspection_feat24 (0.089), inspection_type (0.053), inspection_feat12 (0.053), inspection_feat95 (0.045).
- **Per inspection type, the most important feature differs:** type 0 meta_feat2; type 1 inspection_feat9; types 2 and 3 meta_feat1 (component code).
- **Answer to "which feature relates most to defects":** inspection_feat48. Shuffling it lowers the model's average precision from 0.241 by 0.131, the largest drop of all features; inspection_feat24 is second (0.089).
- **Why not correlation?** Correlation shows only linear relations (highest \|r\| = 0.18) [RCA-2]. Permutation importance measures what the non-linear model actually uses.

### 5.9 What the features physically are (lecturer question 2)

- The feature names are anonymised by Siemens. The data paper [4, Sect. 2] explains that the meaning of an inspection feature depends on the inspection type: for example x/y offset, pad size, solder bridging, angle and polarity checks.
- `mapping.json` lists which features each inspection type uses: 44 / 52 / 65 / 65 / 21 features for types 0–4.
- meta_feat1 is the component code: a product or component ID, not a measurement.
- So "feat48" has a physical meaning **within an inspection type**, and Siemens has not published it. We can say *which* features matter, not what they measure.

### 5.10 Why Neyman–Pearson, and which other threshold methods exist (lecturer question 3)

- **Why NP.** The requirement is a bound ("at most 1 % of true defects released"), not a cost trade-off. NP is the classification paradigm built for exactly this: error of one class ≤ α with probability ≥ 1 − δ [14].
- **Classical** (minimise the total error) and **cost-sensitive** methods weight the errors by the class shares, so they go out of date when p(y) drifts. They also give no probabilistic control of the 1 % [14].
- **Methods we compared [P4-2]:** 0.5 cut, [7]'s cross-validated threshold, plain 1 % quantile, NP, NP with a day cap, per-type NP [P4-3].
- **What NP needs:** i.i.d. true defects in the threshold set. Bursts break this. That is the main limitation we found.
- **Other methods from the literature, not tested:** conformal prediction (weighted, or per group / Mondrian) for distribution shift. Named as future work.

---

## P5. Final test of the frozen model (test half, run once)

### P5.1 Setup

- **What was tested.** The frozen model of P4, unchanged (section 0): BRF 300 trees, sqrt, leaf 5, 1:1; retraining every 14 days on all history; threshold set = latest 500 true defects, t = 2nd-lowest score (NP, 95 %); audit 10 %.
- **How.** [`scripts/p5_final_test.py`](../scripts/p5_final_test.py) was committed before the run and run once. All development rows are labelled history. T0 = calendar day 84, the day of the first test row. 4 windows of 14 days (retraining on days 84, 98, 112, 126). 5 seeds, as in development.
- **Reproducibility check (9 Dec).** [`scripts/p5_analysis.py`](../scripts/p5_analysis.py) and [`scripts/p5_daily.py`](../scripts/p5_daily.py) ran the frozen model again with more records (threshold-set scores, misses per day and component). Every window record of every seed is identical to the stored runs of P4 and P5; the scripts stop otherwise.

### P5.2 Hour by hour [P5-10], [P5-9]

In the plant the operator works hour by hour, so the results start from the single production hours, then the days, and only then the periods and the averages.

- **436 production hours.** True defects appear in 182 of them. **A true defect was released in only 17 hours** (in any seed); in 12 hours at least one on average.
- **Operator workload.** Median 270 AOI calls per hour; after the second check a median of 203 still go to the operator (90th percentile 1,247 → 988).
- **The released share per hour varies strongly:** median 10.6 % (quartiles 0.5–29.5 %). Nothing is released in 97 hours; more than half in 48 hours.

![Every production hour](img/p5/10_hourly_overview.png)

**The critical hours** [P5-9]:

- **Day 119, 03:00:** 540 true defects in one hour, 481 of them component 3. **1.2 missed.** The burst itself was caught.
- **Day 119, 18:00:** 38 true defects, 15 of component 52 and 14 of component 1, codes with 1 and 9 true defects before day 112. **16.6 missed, 45 % of all misses of the test half, in one hour.** In the same hour 46 % of the false calls were released.
- **Day 127, 10:00:** 447 true defects of several codes (15, 1, 2, 8): 5.8 missed (16 %).
- The 8 worst hours (of 436) hold 82 % of all misses.

![Hourly view of the critical days](img/p5/9_hourly_critical_days.png)

**What this means for operation.** The risk is not spread over the hours; it sits in a few hours when defects of rarely seen component codes appear. More training data for these rarely seen codes would target exactly these hours (future work; not tested here, because the test half is used).

### P5.3 Day by day [P5-8]

- **38 production days.** On **29 days no true defect was released in any seed.** On 9 days at least one was.
- **The work saved varies strongly from day to day.** Released false calls per day: median 14 % (quartiles 3.5–36 %), from 0 % to 68 %; in joints from 0 to about 6,300 a day. The share depends on how the day's false calls score against the current threshold t.
- **The misses cluster in two weeks.** Before day 116 only days 88 and 105 have misses (about one each). Days 116–127 hold about 35 of the 37 misses (mean of seeds).
- **A single day rarely shows 1 %.** Most days have fewer than 50 true defects, where one miss is already more than 2 %. The 1 % limit is therefore checked on periods of ≥ 299 true defects (P5.4).

![Daily release and miss](img/p5/4_daily_release_miss.png)

| day | true defects | released % | missed (mean of seeds) | what happened |
|---|---|---|---|---|
| 116 | 47 | 42.2 | 3.4 (7.2 %) | few defects, high release; misses of codes 8 and 12 |
| 117 | 73 | 14.2 | 2.2 (3.0 %) | code 12 |
| 119 | 696 | 41.8 | 17.8 (2.6 %) | burst of component 3 caught; misses at 18:00 (P5.2) |
| 126 | 637 | 15.4 | 2.2 (0.3 %) | after retraining: burst handled |
| 127 | 641 | 7.5 | 7.4 (1.2 %) | mixed burst (codes 15, 1, 2, 8) at 10:00 |

### P5.4 Periods and the whole test half [P5-1], [P5-2], [P5-3], [C1]

**Per period of ≥ 299 true defects [P5-3].**

| period | true defects | missed % mean (max) | seeds above 1 % | released % |
|---|---|---|---|---|
| 1 (days 84–111) | 460 | 0.48 (0.65) | 0 of 5 | 26.7 |
| 2 (days 112–125) | 1,130 | **2.23 (2.92)** | **5 of 5** | 18.8 |
| 3 (days 126–132) | 1,283 | 0.75 (1.71) | 1 of 5 | 9.2 |

**Whole test half.** Missed **1.29 %** (0.70–1.95 over seeds), released **22.7 %** (19.2–25.5), recall 0.987, precision 0.017, F1 0.033. In counts (mean of seeds): 49,249 of 217,264 false calls released (about 1,300 per production day); 37 of 2,873 true defects missed (about one per day on average, but in fact concentrated in a few hours, P5.2).

![Confusion counts](img/p5/8_confusion.png)

**Precision and F1 are low by nature.** Positive = true defect, predicted positive = sent to the operator. 99 % of the AOI calls are false calls, so most joints sent to the operator are still false calls even if every true defect is caught. The quantities that matter to the plant are missed % and released %.

**Per slice of [7] [P5-2]:** ours 0.0–2.5 % missed against 5.3–9.4 % for [7]; released 4.7–31.3 % against 41.5–78.0 %. Slice 2 holds only 39 true defects, where one miss is already 2.6 %.

![Final test vs [7]](img/p5/5_vs_ref7.png)

### P5.5 The threshold: fixed rule, changing number (lecturer question, 8 Dec)

- **Fixed (chosen once in P4, never changed):** the model and forest parameters, the 14-day schedule, the rule "latest m = 500 labelled true defects, never trained on; t = their k-th lowest score with k = 2".
- **Changing at every retraining (automatic):** the training data (+14 days of labels), the forest, which 500 true defects form the threshold set, their scores, and therefore t and the released share [P5-4], [P5-5].

![Fixed vs changing](img/p5/1_fixed_vs_changing.png)

| retraining day | half | t (mean of seeds) | released next 14 d | missed next 14 d |
|---|---|---|---|---|
| 40 | dev | 0.082 | 13.4 % | 0.51 % |
| 54 | dev | 0.063 | 5.1 % | 1.63 % (246 TD, pooled with day 68: 0.74 %) |
| 68 | dev | 0.057 | 3.2 % | 0.00 % |
| 84 | test | 0.071 | 22.6 % | 0.66 % |
| 98 | test | 0.085 | 29.1 % | 0.39 % |
| 112 | test | 0.055 | 18.8 % | **2.23 %** |
| 126 | test | 0.031 | 9.2 % | 0.75 % |

![Threshold over time](img/p5/2_threshold_over_time.png)

![Threshold-set scores](img/p5/3_threshold_set_scores.png)

**How to read it.**
- t is a score, not a share: it lies at 0.03–0.09, because a balanced forest gives most true defects high scores (median of the set 0.37–0.85) and only a few true defects score low.
- t follows the lowest scores of the set. On day 126 the set holds 212 defects of the day-119 burst (component 3); the new forest scores some true defects very low, t falls to 0.031, the limit holds again and the release drops to 9 %.
- So retraining **recovers** from a burst, at the next scheduled date.

### P5.6 Why period 2 failed [P5-7]

- **The burst itself was caught.** Day 119 had 696 true defects, 497 of component 3. The misses of that day were defects of **component 1 (about 10 per seed) and component 52 (about 6)**.
- **The missed codes had few earlier defects.** Before day 112: component 1 had 9 true defects and component 52 had 1, against 125 for component 3 and 433 for component 15. Components 12 and 8 (38 and 41 before day 112) give misses on several days. Together, codes 1, 12, 52 and 8 hold 85 % of all misses.
- **The threshold set did not represent them.** On day 112 the set held 273 of its 500 defects from component 15.
- This is the same mechanism as on the development half (section 5.7a): misses fall on component codes the forest has barely seen. Neyman–Pearson assumes i.i.d. true defects; with i.i.d. defects at most about 5 % of the periods would exceed 1 % (≈ 0.75 of 15 seed-periods). Measured: 6 of 15, five of them in period 2. The failure is systematic, not chance.

![Misses by component](img/p5/7_misses_by_component.png)

### P5.7 Comparison with baselines on the test half [P5-6]

Declared comparison after the final test: the same forest and data, only the retraining or the threshold rule changes. Nothing is re-selected; the frozen model stays as it is.

| system | worst period missed % | missed % (whole test half) | released % |
|---|---|---|---|
| **frozen model** (retrain every 14 d, NP 95 %) | **2.92** | **1.29** | **22.7** |
| train once (no retraining), NP | 4.05 | 2.24 | 21.1 |
| every 14 d, plain 1 % quantile | 8.14 | 4.25 | 40.9 |
| every 14 d, threshold of [7] (cross-validated, recall ≥ 0.99) | 9.98 | 8.01 | 59.7 |
| every 14 d, classical 0.5 cut | 36.24 | 31.58 | 91.8 |

- **Retraining matters on unseen data.** Without retraining the miss rate rises over time (period 3: 2.4–4.1 %), because the forest never learns the new component mix. Retraining every 14 days halves the misses at about the same release.
- **The Neyman–Pearson rule matters.** Rules that are not built for a bound (plain quantile, [7]'s threshold, 0.5 cut) release more only because they also release true defects.
- **The threshold rule is what makes the difference:** with the threshold of [7] on our own forest and retraining, the miss rate rises to 8.01 % (whole test half). This baseline was not evaluated per slice, so it is not set against the per-slice numbers of [7]; the comparison with [7] is P5-2.

![Baselines](img/p5/6_baselines.png)

### P5.8 Why the test released more than the development half (22.7 % vs 8.1 %)

At the test start the forest trains on 64 days of history (1,249 true defects); at the development start it had 278. More training defects give the forest sharper scores, so more false calls fall below t. This is our explanation, not a tested effect.

### P5.9 Run time [P4-13]

One retraining on the development half takes 6.7 s on 2 CPUs; scoring one production day takes 0.2 s (0.014 ms per joint). Retraining every 14 days and scoring in real time are no computational problem.

### P5.10 Application simulation: the model on the line, with SPC (industrial relevance) [P5-11], [P5-12], [P5-13]

P5 has two layers. **Layer 1 is the model** (score + Neyman–Pearson threshold, sections P5.1–P5.9). **Layer 2 is the application simulation**: how the model would be run on a real line. SPC belongs to layer 2, **not to the model**.

**Why layer 2 is needed.** By the production requirement the model alone is not usable: missed true defects must not exceed 1 % on **any single day**, otherwise a whole batch may have to be scrapped. The model alone exceeds 1 % on 7 of 38 test days [P5-13]. A real line controls quality with SPC: when a point exceeds the upper control limit (UCL), the alarm fires and the line switches to manual handling. We simulated this on top of the frozen model. **No training is involved**: the chart only counts what the operator confirms, so it cannot learn from the test half. Every rule was fixed on the development half and run once on the test half.

- **What the chart counts.** Only the operator's own confirmations are known in real time (released joints are not labelled). The point is the number of true defects the operator confirmed. Phase I (control limits) = development days before 40, every label known.
- **First try: one point per 10 minutes (time buckets).** Rule chosen on the development half: 2 of 3 points above UCL, then 30 minutes manual. On the test half: missed 1.29 → 1.25 %, worst period still 2.92 %. **It did not help.** The 35 true defects released in the worst hour (day 119, 18:00) were all on **one board, inspected in one second (18:16:07)**. A time-based chart can only alarm after that board has passed.
- **Correct form: one point per sample.** On a real line every collected sample enters the chart. The sample here is one inspection = one board. c-chart from Phase I: c = 0.078 confirmed defects per board, UCL = c + 3√c = 0.92, so **every board with a confirmed true defect alarms**, and the whole board goes back to the operator (containment). Chosen on the development half (c-chart, 1 point above UCL, no hold), frozen, run once: **missed 0.22 %, every period and seed ≤ 1 % (worst 0.71 %), released 22.2 %** (model alone: 1.29 %, worst 2.92 %, 22.7 %). The chart sends 3.5 % of the joints back to the operator. Figure: docs/img/p5/11_spc_per_board.png (c chart in the usual form: samples in order, CL, UCL, LCL from Phase I); comparison: docs/img/p5/12_spc_variants.png.
- **Board rule (same idea, a fixed limit).** If the operator confirms k true defects on a board, the whole board goes to the operator. k = 3 chosen on the development half (k = 1, 2, 3 all 0 % missed, k = 3 releases most), frozen, run once: missed 0.24 %, worst 0.71 %, released 22.6 % [P5-12]. It is the per-board chart with the limit k − 1.

**What has to be declared.** (1) The choice of the monitored quantity and of the board as the unit came from the P5 diagnosis of the test half; the parameters were not fitted on it. (2) For the per-board chart the selection criterion was set to "safety first" (lowest worst period, then release) after the development run and before the test run: on the development half the model alone already passes (0.92 %), so the P4 rule would pick the chart that alarms least and changes almost nothing. (3) The switch is applied to the decisions of the frozen run afterwards; the extra joints checked would also be labelled and enter retraining, which is not simulated.

**Against the daily requirement** [P5-13]: days above 1 % drop from 7 to 3 of 38 (any seed); 35 days have no miss at all. The burst days 119 and 127 are fully controlled. Still above 1 %: day 116 (47 true defects, 2–5 missed), day 117 (73, 2–3) and day 124 (30, 0–1). These are days with few true defects, where a single miss is already more than 1 %; on day 116 the misses are spread over boards on which the operator confirmed nothing, so the chart has no signal. **The daily requirement is therefore not yet met.**

**Second chart: one c chart per component code** (scripts/p5_spc_component.py). One sample = one board carrying that code; the point = confirmed true defects of that code; Phase I limits per code (53 codes; a code unseen in Phase I alarms on its first confirmed defect). Reaction plan: the code stays manual until the end of the production day. On the development half every hold length gives 0 days above 1 %, so the data could not choose; "until the end of the day" was fixed by the SPC reaction plan before the test run. Test half, run once [P5-13]: missed 0.18 %, released 19.0 % (instead of 22.2 %), **still 3 days above 1 % (116, 117, 124)**. The misses on these days happen before any alarm of their component that day: the first defect of a new problem is released before the operator has seen one. **A reactive chart cannot catch the first defect**; only a better model can, trained on more data for these codes. This is the limit of layer 2.


**Why it works.** The misses come from boards with many defects at once. On such a board the operator nearly always confirms at least one defect among the joints the model did not release; the chart then pulls the released joints of that board back. What remains are boards whose every defect was released.

### P5.11 Where the model sits on the line, and the operator workload it saves (industrial relevance)

**Place in the line.** Reflow → AOI → data pipeline (the AOI's result export: 70 measurements and 5 codes per call) → **model on an edge server** → manual inspection station (MIS) → repair or next process. The AOI program and its thresholds are not changed. Release happens **before the MIS**: a released call is removed from the operator's list; the per-board SPC chart (P5.10) sits at the MIS, because the operator's confirmations are only known there. Operator verdicts and the 10 % audit become the labels for retraining every 14 days. This is the place the same data's authors give the model (a decision gate between AOI and MIS, [Pfab & Rothering 2025](https://arxiv.org/abs/2506.14521)) and how a commercial false-call reduction is deployed (edge, results "before the operator needs to check the board", [Siemens Rastatt case](https://resources.sw.siemens.com/en-US/case-study-siemens-rastatt)). Interactive replay of the test half through this line: project page *AOI line simulation* (not in the repository).

**Workload (scripts/p5_workload.py, test half, 5 seeds, incl. 10 % audit of released calls).** Review time = calls checked × **20 s per call** (every board passes the review station, so board handling is the same before and after and is left out). Audited released calls still go to the operator for labelling, so they count as review work too. No time study exists for this line; published values per call range from a few seconds ([mfgcalcs](https://www.mfgcalcs.com/calculators/electronics-pcb-semiconductor-manufacturing/aoi-false-call-cost)) over 20 s ([Codetrace](https://www.codetrace.com.my/aoi-false-call-rate/), assumed) to 42–55 s in one vendor case ([iFactory](https://ifactoryapp.com/ai-vision-camera/electronics-manufacturer-reduces-aoi-false-calls-30-to-3)); none is peer-reviewed. 20 s is our main value, the others are a sensitivity range.

| per production day (mean of 38 days) | before (every call checked) | model only (incl. 10 % audit) | model + per-board SPC (incl. 10 % audit) |
|---|---|---|---|
| boards at the MIS (info only) | 470 | 461 (−1.9 %) | 461 (−1.9 %) |
| calls checked | 5,793 | 4,628 (−20.1 %, incl. 132 audit) | 4,654 (−19.7 %, incl. 132 audit) |
| review hours at 20 s per call | 32.2 h | 25.7 h: **saved 6.5 h/day, 0.81 shifts of 8 h** | 25.9 h: **saved 6.3 h/day, 0.79 shifts of 8 h** |

Sensitivity (model only / model + per-board SPC): 5 s → **1.6 / 1.6 h/day** saved; 45 s → **14.6 / 14.2 h**; 60 s → **19.4 / 19.0 h**. The saving is about 20 % of the review time whatever the time per call. Figure: docs/img/p5/13_review_workload.png. The data probably covers more than one line (5,800 calls per day), so the hours are not the staffing of one line.

**Why boards hardly change.** Release is per joint, but a board leaves the MIS only when all its calls are released and none is audited; a board has 12 calls on average, so only 1.9 % of the boards skip the station. The saving is fewer calls per board, not fewer boards. (For comparison, Siemens Rastatt reports 60 % less manual inspection analysis time; the case describes a decision per board, vendor-published.)

**Board-level release tried (scripts/p5_board_release.py, declared experiment after the final test).** Skip the whole board if its highest score is below k·t. k chosen on the development half by the P4 rule (largest share of skipped boards, every period ≤ 1 % on every seed): k = 2; frozen, run once on the test half. k = 1 reproduces P5.10 exactly.

| test half, 5 seeds | k = 1 (current) | k = 2 (per board) |
|---|---|---|
| boards skipping the MIS | 2.5 % | 10.9 % |
| review hours per day (20 s per call) | 26.4 h | 25.7 h |
| missed | 0.22 % | 0.42 % |
| worst period | 0.71 % | **1.42 % (fails)** |
| days above 1 % | 3 of 38 | 4 of 38 |

**It does not pay:** the boards that can be skipped have few calls, so little time is saved (0.7 h/day), while a skipped board gets no operator and no SPC signal, so its defects all escape. Board-level release stays future work and needs its own threshold guarantee (only 272 defective boards in the development half, fewer than the 299 needed to check 1 %).


---

## 6. Bursts and call floods [B1], [B2]

**Bursts [B1].** On 14 calendar days the AOI flags 60 or more true defects; 7 of them lie in the development half (days 32, 39, 41, 53, 57, 74, 78). A burst means many true defects of one kind arrive at once. They are not like the recent true defects in the threshold set, so the Neyman–Pearson threshold is not valid for them. This is why m = 299 fails: the first threshold set held 286 defects of day 39 alone (section 5.1, [P4-1]).

**Call floods [B2]** (development half). On single days one component code produces far more AOI calls than usual, with very few true defects among them:

| calendar day | component | its calls that day | usual (median, previous 20 days) | ratio | true defects |
|---|---|---|---|---|---|
| 48 | 2 | 1,616 | 26 | 62× | 6 |
| 57 | 2 | 10,591 | 98 | 108× | 10 |

- Burst days do not always come with more AOI calls (0.1× to 10.3× the usual volume [B1]); call volume alone is not a reliable burst signal.
- Per-component monitoring is future work (section 10).

---

## 7. Root-cause analysis: what is associated with true defects? [RCA-1] to [RCA-5]

The feature names are anonymised, so this analysis finds **statistical associations, not physical causes**. It uses all rows and checks each association in both halves. Script: `scripts/p4_root_cause.py`, result: `results/p4_root_cause.json`.

**1. No measurement is strongly associated with true defects [RCA-1], [RCA-2].**

| strength (by \|r\|) | all rows | best within one inspection type |
|---|---|---|
| strong (≥ 0.5) | 0 | 0 |
| moderate (0.3–0.5) | 0 | 0 |
| weak (0.1–0.3) | 1 | 8 |
| negligible (< 0.1) | 63 | 56 |

- The strongest is inspection_feat48: r = 0.179 overall, 0.288 within inspection type 1, stable in both halves (0.202 / 0.175). It is also rank 1 in the model's permutation importance.
- Some measurements have almost no linear correlation but carry information in a non-linear way. inspection_feat95 has r = −0.039, but the highest mutual information of all (0.045) and model rank 5; feat7 and feat2 behave similarly. This is why a non-linear tree model is needed (P3 choice 1).
- feat88–feat99 show r ≈ 0.07–0.09 but a single-feature AUROC of only 0.508. Each of them has one value for more than 99.9 % of the joints; the other values occur only in inspection type 1 (0.3 % of its joints). Their correlation comes from these few rare joints, so it is not a general measurement effect.

**2. The strongest factor is the component code (meta_feat1) [RCA-3], [RCA-4].**

| feature | Cramér's V | dev / test | strength |
|---|---|---|---|
| meta_feat1 (component code, 75 levels) | 0.260 | 0.263 / 0.352 | weak, strongest |
| meta_feat4 (49 levels) | 0.128 | 0.090 / 0.196 | weak |
| inspection_type (5 levels) | 0.070 | 0.046 / 0.097 | negligible |
| meta_feat2, meta_feat3 | 0.022, 0.013 | — | negligible |

- The top 5 component codes hold 56.6 % of all true defects.
- **Component 15**: true-defect rate 20.34 %, **19.4× the average of 1.05 %** (862 true defects in 4,238 joints).
- **Component 3**: 9.46 % (9.0×). **Component 27**: 5.02 % (4.8×).
- The association is stronger in the test half (V 0.352 vs 0.263): the defect mix drifts toward a few components.

**3. Defects are event-driven: bursts [RCA-5].**
- **14 of 82 days with true defects hold 79.7 % of all true defects** (3,683 of 4,622).
- In 10 of the 14 burst days, one component code gives 40 % or more of the day's defects (up to 89.7 % on day 105).
- **Component 15 recurs in 5 bursts across both halves** (days 74, 78, 105, 125, 126). Component 27 in days 32 and 39, component 16 in days 53 and 57.
- Day 119 (696 true defects, the largest burst): 71.4 % from component 3.

![Association strength](img/rca/association_strength.png)

![Bursts by component](img/rca/bursts_by_component.png)

**Root-cause conclusion.**
- True defects are not a gradual drift of one measurement. They come in **short events concentrated on a few components**. Component 15 recurs, and components 3 and 27 are next.
- Our hypothesis for the plant, not provable from this data: a recurring process problem on these components (for example paste printing, placement or the component lot). It should be checked by process engineers.
- **Consequences for our system:**
  1. The threshold set is dominated by whichever component burst last, so the i.i.d. assumption of NP breaks. This is why m = 299 fails [P4-1] and why the threshold set needs m = 500.
  2. AOI call volume is not a reliable burst signal (section 6). **Per-component monitoring of the true-defect rate** (a p-chart per component code) would be the natural next signal.
  3. For the plant, **fixing component 15 alone** would remove 18.6 % of all true defects (862 of 4,622) and several bursts.

## 8. Conclusions

1. **The frozen model holds the limit on the development half.** Worst period 0.92 % missed, 8.12 % of false calls released, in every seed [P4-4].
2. **Only the balanced random forest with the Neyman–Pearson threshold holds 1 %.** The other models miss 1.84–32 %, the other threshold rules 14–54 % [P4-9], [P4-10].
3. **Forest tuning mattered more than the system parameters.** min leaf 5 and 300 trees raised the release share from 3.1 % to 8.1 % [P4-1], [P4-4].
4. **Retraining every 14 days with all history** releases most among the passing schedules; train once 7.28 %, every 28 days 5.21 % [P4-10].
5. **The remaining risk is bursts.** True defects come in short events concentrated on a few component codes [RCA-5], [B1]; this breaks the i.i.d. assumption of the Neyman–Pearson threshold. The failing settings fail on component codes with almost no training defects (section 5.7a).
6. **Root cause: true defects are event-driven and component-specific.** No measurement is more than weakly correlated with true defects (highest |r| = 0.18); the component code is the strongest factor (Cramér's V 0.26) [RCA-1]–[RCA-5].
7. **On unseen data (P5) the frozen model missed 1.29 % and released 22.7 %**, against 5.3–9.4 % missed for [7] [P5-1], [P5-2]. It held 1 % in 2 of 3 periods; the period with the burst of day 119 reached 2.23 % [P5-3].
8. **The threshold rule is fixed, the threshold value is not.** t is recomputed at every retraining (0.031–0.085 on the test half) and the release share follows it [P5-4], [P5-5]. Retraining recovered the limit after the burst.
9. **Retraining and the Neyman–Pearson rule both matter on unseen data.** Without retraining 2.24 % missed; with other threshold rules 4.3–32 % [P5-6].
10. **The misses fall on component codes with few earlier true defects**, the same mechanism as on the development half [P5-7], section 5.7a.
11. **Application simulation (layer 2, not part of the model): an SPC chart with one point per inspected board closes most of the gap** (missed 0.22 %, worst period 0.71 %, release 22.2 %) without any training [P5-11]. The chart must count samples (boards), not time buckets: the worst event was one board. Against the daily requirement (no day above 1 %) it reduces the failing days from 7 to 3 of 38; the requirement is not yet met [P5-13]. A second chart per component code does not change this (still 3 days; it costs 3 points of release): a reactive chart cannot catch the first defect of a new problem.

## 9. Limitations

- **One plant, one product mix, 64 days of development data**; 5 seeds per setting.
- **Few bursts for design:** 7 burst days in the development half [B1].
- **Robustness of min leaf 5:** in the tuning curve, leaf 5 passes but its neighbours (3 and 8) fail by about 0.6 percentage points [P4-11]; the choice is not robust to small changes.
- **Periods:** the selection uses periods pooled from 14-day windows (≥ 299 true defects each); a finer cut of the periods would be stricter.
- **Labels** contain errors [4, Sect. 3]; the audit labels only 10 % of the released joints.
- **Feature meaning** is anonymised; we cannot name physical causes. Root-cause findings are associations.
- **No cost model:** operator time per joint and the cost of a missed defect are not in the data.
- **The test half is used up.** It was evaluated once with the frozen model (P5); the baselines [P5-6] and the re-run for the threshold figures were added afterwards on the same data and changed nothing. A third, untouched period would be needed for any new design.
- **The 1 % limit failed in one of three test periods** (burst of day 119). The Neyman–Pearson guarantee assumes i.i.d. true defects; bursts break it.
- **The SPC result is not a clean test.** The monitored quantity and the board unit came from the P5 diagnosis of the test half (no parameter was fitted on it), and the switch is applied after the frozen run (extra labels for retraining not simulated). It needs confirmation on new data.

## 10. Future work

- A same-day signal for bursts.
- Confirm the per-board SPC switch (P5.10) on new data, with the extra labels fed into retraining.
- Meet the daily requirement on low-defect days: the remaining misses are the first defects of a component on a day, which no reactive chart can see; the remedy is more training data for component codes with few training defects, so that the model scores them correctly.
- More training data for component codes with few training defects (section 5.7a), instead of rules added before the model.
- Threshold methods for shift: weighted or Mondrian conformal prediction.
- A time study at the inspection station (seconds per call and per board) to replace the 20 s assumption in P5.11; a board-level decision with its own guarantee (P5.11).
- For the plant: a process investigation of the component codes with the highest defect rates [RCA-4].

---

## 11. Questions we expect, with answers

**Design and method**

1. **Why a balanced random forest and not XGBoost, a neural network or logistic regression?** We tested all of them in the same system [P4-9]. Only BRF held 1 % in every period and seed (8.12 % released). XGBoost missed up to 20 %, neural networks up to 32 %, logistic regression 3.2 %. The literature points the same way: tree models beat neural networks on tabular data [8]; a forest is more robust to label noise than boosting [10].
2. **Why balanced RF and not a plain or weighted RF?** Plain and weighted RF with leaf 5 released slightly more on average (9.2–9.6 %) but broke 1 % in some seeds (worst 1.84–3.23 %); with leaf 1 they released nothing [P4-9]. BRF is the stable one. It is also cheaper to retrain, since each tree uses a small balanced sample [10].
3. **Why Neyman–Pearson?** See 5.10: the requirement is a bound, and NP is the method with a guarantee for a bound.
4. **What is k, and why the 2nd lowest score?** For m = 500, k = 2 is the largest rank whose binomial probability of more than 1 % misses stays ≤ 5 % [D3]. The plain 1 % quantile takes rank 6 [D3] and would exceed the limit in about 62 % of the cases (binomial probability of at most 5 defects below the true 1 % point); in our runs it missed 17.05 % [P4-10].
5. **Why m = 500 and not 299 or 1000?** 299 fails under bursts [P4-1]; 1000 passes but releases only 2.8 % [P4-6]; 750 fails; 500 is the passing value with the highest release.
6. **Why 14 days and not 7?** Every 7-day setting fails with the tuned forest (worst 1.63–4.60 %) [P4-5], [P4-6]; section 5.7a shows the reason: smaller periods, not more misses.
7. **Why not "train once"?** With the tuned forest, train once releases 7.28 %, every 14 days 8.12 %, both within 1 % [P4-10]. Retraining also follows the drift and learns new component codes.
8. **Why audit 10 %?** 10 % passes with the highest release; 5 % fails narrowly; 20 % releases less [P4-6].
9. **Why the worst case and not the mean?** The 1 % is a guarantee per period, not an average. The mean would hide exactly the burst periods.
10. **Did you check that the parameters are at an optimum?** Yes, with tuning curves [P4-11]: trees (300), features per split (sqrt) and audit (10 %) peak at the chosen value; m (500) and the interval (14 d) are the safe boundary of a trade-off; min leaf 5 passes but is not robust.
11. **Why 95 % confidence?** 90 % gives the same threshold for m = 500; 99 % is safe too but releases only 3.70 % instead of 8.12 % [P4-9].
12. **Why periods of 299 true defects?** It is the smallest sample in which 1 % can be checked at 95 % confidence (0.99^299 < 5 %).
13. **Why the same split as [7]?** For a one-to-one comparison with the baseline.

**Data and features**

14. **Which feature matters most?** inspection_feat48 overall; per inspection type it differs [P4-7], [P4-8].
15. **Is there a strong correlation anywhere? What is the root cause?** No measurement is moderately or strongly correlated (highest |r| = 0.18) [RCA-1], [RCA-2]. The strongest factor is the component code (Cramér's V 0.26) [RCA-3], [RCA-4]. 14 burst days hold 79.7 % of all true defects, mostly from one component each [RCA-5]. So the defects are event-driven and component-specific (section 7).
16. **Did you do feature selection?** We tested it [P4-12]: with a clean ranking, top 10 features release 5.92 %, top 20 and top 40 break 1 %; all 75 features release 8.12 %. So we keep all inputs.
17. **Is it fast enough for the line?** See [P4-13]: one retraining on the development half takes seconds, scoring far below a millisecond per joint.
18. **What do the features mean physically?** See 5.9. The meaning depends on the inspection type and is anonymised by Siemens [4, Sect. 2].

**Honesty and validity**

19. **Did you tune on the test data?** No. Every P4 choice uses the development half (data days 1–64) only. The test half was used for the final test in P5, run once with the frozen model; nothing was re-selected afterwards.
20. **Is 5 seeds enough?** The seeds vary the forest and the audit sample. The spread is shown for every setting (released min–max, worst missed). The decision rule already uses the worst seed.
21. **What about label errors?** The data paper states that labels contain errors [4, Sect. 3]. A forest is relatively robust to them [10]; we cannot correct them.
22. **Did it hold 1 % on unseen data?** On the whole test half 1.29 %, and in 2 of 3 periods. The period with the burst of day 119 reached 2.23 % [P5-3]. [7] missed 5.3–9.4 % on the same data.
23. **Is the threshold fixed or does it change?** The rule is fixed; the number changes. At every retraining (every 14 days) the latest 500 true defects are scored by the new forest, and t is their 2nd-lowest score [P5-5]. On the test half t went 0.071 → 0.085 → 0.055 → 0.031, and the released share followed (23 → 29 → 19 → 9 %).
24. **Why did the burst period fail?** The burst itself (component 3, 497 of 696 defects) was caught. The misses were defects of codes 1 and 52 on the same day, which had only 9 and 1 true defects before day 112, so the forest had hardly seen them [P5-7].

25. **Why not monitor with SPC as on a real line?** We did (P5.10). One point per inspected board, UCL from Phase I; an alarm sends the board to the operator. Missed 0.22 %, every period ≤ 1 %. One point per 10 minutes did not help, because the worst event was one board in one second.
26. **Is the SPC result tuned on the test data?** No parameter was fitted on it and SPC has no training. But the idea (count per board) came from the P5 diagnosis, and we say so (P5.10).

---

## 12. How to reproduce

Data: Siemens AOI data set, Mendeley Data, https://data.mendeley.com/datasets/99jzmh9658/2 (CC BY-NC 3.0), downloaded and checked by `scripts/download_data.py`.

```bash
pip install -r requirements.txt   # scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1
python reproduce.py               # quick: data, tests, spot check of the frozen model, all tables and figures
python reproduce.py --full        # all experiments from scratch, then a comparison with the committed results
```

`reproduce.py` lists every experiment script in the order it was run, with the result file it writes. All seeds are fixed.

**Code:**
- [`src/p4_sim.py`](../src/p4_sim.py): data, thresholds, 14-day rolling simulation.

## References

- [4] Siemens AOI data set paper (data description, Sect. 1–3).
- [7] Pfab & Rothering (2025), baseline.
- [8] tree models vs neural networks on tabular data.
- [10] random forest vs AdaBoost, balanced and weighted RF.
- [12] concept drift survey.
- [14] Tong et al. (2018), Neyman–Pearson classification.

Full entries are in the P3 references slide and [`docs/literature_report.pdf`](milestones/literature_report.pdf).
