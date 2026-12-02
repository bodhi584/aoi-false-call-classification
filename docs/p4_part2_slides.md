# P4 part 2 · "How we chose" — slides 5, 6, 7 (Yu Han, about 3 minutes)

Part 1 (Alejandro) ends with the data split; part 3 (Meron) starts with the tuning curves.
Every number below is in [`results_tables.md`](results_tables.md) (table ID in brackets).

---

## Slide 5 · No single measurement predicts a defect; the component code does

**Figure:** [`img/rca/association_strength.png`](img/rca/association_strength.png)

**On the slide (3 lines):**
- 63 of 64 measurements: negligible correlation; the strongest, feat48, only r = 0.18 [RCA-1, RCA-2]
- feat95: r ≈ 0, but the most information in a non-linear way → a tree model is needed [RCA-2]
- Strongest factor: the component code; component 15 has 19× the average defect rate [RCA-3, RCA-4]

**Speaker notes (about 60 s):**
At P3 you asked which feature relates most to defects. We measured the association of all 64 varying measurements with the true-defect label. 63 of them are negligible, below 0.1. The strongest is feat48, with r = 0.18. It is also the most important feature for our forest. But correlation only sees straight lines. feat95 has almost no correlation, yet it carries the most information when we measure it without assuming a straight line. So the information is spread over many weak, non-linear signals, which is why we use a tree model. The strongest single factor is not a measurement at all: it is the component code. Component 15 has a defect rate of 20 %, 19 times the average. And true defects come in bursts: 14 days hold 80 % of all true defects.

**Hook:** "What is feat48 physically?"
**Answer:** Siemens anonymised the names. The data paper says the meaning of a feature depends on the inspection type: for example offset, pad size, solder bridging, angle or polarity. Within inspection type 1 its correlation rises to 0.29. So we can say which feature matters, but not what it measures.

---

## Slide 6 · Experimental design: 9 experiments, one selection rule

**Figure:** a native table on the slide (no image):

| experiment | what changes | settings |
|---|---|---|
| 1 | system: interval, window, m, rule, audit | 40 |
| 2 | threshold rule | 6 |
| 4 | forest parameters F1–F4 | 24 |
| 5, 6 | system re-check, m and audit share | 22 |
| 7 | model (6 model types) | 12 |
| 8 | threshold rule and retraining schedule, frozen system | 5 |
| 9 | tuning curves | 18 |
| | **total: 141 settings × 5 seeds = 705 simulated runs** | |

**On the slide (3 lines):**
- Rule: a setting passes only if the **worst** period misses ≤ 1 % of true defects, in all 5 seeds; then the highest released share wins
- Metrics: worst-period missed %, released %; baselines: [7]'s cross-validated threshold, classical 0.5 cut, train once
- Validation: development half only (days 1–64), day-by-day production simulation, periods of ≥ 299 true defects

**Speaker notes (about 60 s):**
To choose every part of the system, we ran nine experiments on the development half only: 141 settings, each with 5 random seeds, 705 simulated runs. Each run replays production day by day: the model scores every flagged joint, releases the low scores, gets the labels back from the operator and the 10 % audit, and retrains on schedule. The selection rule was fixed before the first run. A setting passes only if its worst period stays at or below 1 % missed, in every seed. Among the passing settings, the one that releases the most false calls wins. We compare against three baselines: the threshold method of [7], the classical 0.5 cut, and a model trained only once.

**Hook:** "Why the worst period and not the average?"
**Answer:** The 1 % is a guarantee for every period, not an average. An average would hide exactly the burst periods where defects are missed.

---

## Slide 7 · Only the balanced random forest with the Neyman–Pearson threshold keeps 1 %

**Figure:** [`img/slides_p4/part2_model_threshold.png`](img/slides_p4/part2_model_threshold.png)

**On the slide (3 lines):**
- Same system, only the model changes: XGBoost misses up to 20 %, neural network 32 %, random forest 3.2 %; BRF 0.9 % [P4-9]
- Same BRF, only the threshold changes: [7]'s method 14 %, plain 1 % quantile 17 %, 0.5 cut 54 %; Neyman–Pearson 0.9 % [P4-10]
- The others release more only because they also release true defects

**Speaker notes (about 60 s):**
At P3 you also asked why Neyman–Pearson, and whether there are other threshold methods. We tested both choices against their alternatives in exactly the same system. On the left, only the model changes. XGBoost misses up to 20 % of the true defects in the worst period, the neural network 32 %, a normal random forest 3.2 %. Only the balanced random forest stays below 1 %. On the right, only the threshold rule changes. The method of [7] misses 14 %, the plain 1 % quantile 17 %, the classical 0.5 cut 54 %. Only Neyman–Pearson stays below 1 %, because it is the only rule with a statistical guarantee: at most 1 % missed with 95 % confidence. The other rules look better on release, but only because they release true defects too.

**Hook:** "Why does XGBoost fail so badly?"
**Answer:** It fails in the burst period: up to 20 % missed. We did not analyse the cause; a likely reason is that boosting fits the past defects very closely, so a new kind of defect gets a very low score.

---

## More questions on part 2, with short answers

| question | answer | source |
|---|---|---|
| Why not a plain or weighted random forest? They release a bit more. | They release 9.2–9.6 % but break 1 % in some seeds (worst 1.8–3.2 %); BRF is the stable one | [P4-9] |
| Why 95 % confidence? | 90 % gives the same threshold for m = 500; 99 % is safe too but releases 3.7 % instead of 8.1 % | [P4-9] |
| What does the Neyman–Pearson rule do? | It takes the k-th lowest score of the latest 500 true defects as the threshold; k = 2 is the largest rank with ≤ 5 % risk of more than 1 % missed | [D3] |
| Are there other threshold methods? | Classical, cost-sensitive, cross-validated (as in [7]), quantile; for drifting data also conformal prediction (future work) | story §5.10 |
| Why only 5 seeds? | The decision uses the worst seed, so more seeds could only make it stricter; the spread is shown for every setting | [P4-1]–[P4-11] |
| What is the root cause of the defects? | Event-driven and component-specific: 14 days hold 79.7 % of all true defects, mostly one component per day | [RCA-5] |
| Did you choose features before training? | No. All 206 inputs go in; the forest weights them. Feature analysis explains the model, it does not filter inputs | story §2 |
| Is the comparison fair to XGBoost? | Each model got its library defaults and one variant in exactly the same system and data | [P4-9] |
| Did you use the test data to choose? | No. All of this is on the development half (days 1–64) | story §2 |

**Note:** slides 5–7 show only development results. Final-test numbers belong to 22 Dec.
