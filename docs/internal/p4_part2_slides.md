# P4 part 2 · "How we chose" — slides 5, 6, 7 (Yu Han, about 3 minutes)

**Style: detailed slides, simple talk.** Each slide carries the figure plus the full numbers (with table IDs), so any question can be answered by pointing at it. The talk is 2–3 sentences per slide.
Part 1 (Alejandro) ends with the data split; part 3 (Meron) starts with the tuning curves.
Every number is in [`results_tables.md`](../results_tables.md).

---

## Slide 5 · No single measurement predicts a defect; the component code does

**Left: figure** [`../img/rca/association_strength.png`](../img/rca/association_strength.png)

**Right: three small tables**

*Association with true defects* [RCA-1]

| strength (\|r\|) | measurements | within one inspection type |
|---|---|---|
| strong ≥ 0.5 / moderate 0.3–0.5 | 0 / 0 | 0 / 0 |
| weak 0.1–0.3 | 1 (feat48, r = 0.18) | 8 (best: feat48, 0.29 in type 1) |
| negligible < 0.1 | 63 | 56 |

*Strongest factors* [RCA-2]–[RCA-4]

| factor | value |
|---|---|
| feat48 | r = 0.18; also the model's most important feature |
| feat95 | r ≈ 0, but the highest mutual information (non-linear) |
| component code (meta_feat1) | Cramér's V 0.26; component 15: 20.3 % defect rate = 19× average |
| bursts | 14 days hold 79.7 % of all true defects |

*Feature selection* [P4-12]

| inputs | worst missed | released |
|---|---|---|
| top 10 features (clean ranking) | 0.69 % | 5.92 % |
| top 20 / top 40 | 1.84 % / 1.15 % ✗ | — |
| **all 75 features (206 inputs)** | **0.92 %** | **8.12 %** |

**Say:** "No measurement is strongly related to a defect; the strongest, feat48, has r = 0.18. The information is spread and non-linear, so we keep all features in a tree model; selecting features did not help. The strongest single factor is the component code."

**Hook:** "What is feat48 physically?" → Anonymised by Siemens. The data paper says a feature's meaning depends on the inspection type (offset, pad size, bridging, angle, polarity). We can say which feature matters, not what it measures.

---

## Slide 6 · Experimental design: 10 experiments, one selection rule

**Left: experiment table**

| exp | what changes | settings |
|---|---|---|
| 1 | system: interval, window, m, rule, audit | 40 |
| 2, 8 | threshold rule | 6 + 3 |
| 3 | day cap, one threshold per inspection type (observation only) | 14 |
| 4, 9 | forest parameters F1–F4, tuning curves | 24 + 18 |
| 5, 6, 8 | retraining schedule, m, audit share | 4 + 18 + 2 |
| 7 | model type (6 types) | 12 |
| 10 | feature selection | 6 |
| | **147 settings × 5 seeds = 735 simulated production runs** | |

**Right: design boxes**

| element | choice |
|---|---|
| **selection rule** (fixed before the first run) | pass = the **worst** period misses ≤ 1 % of true defects, in **all 5 seeds**; then the highest released share wins |
| **metrics now** | worst-period missed %; released % (false calls released / false calls) |
| **metrics for P5** | in addition recall, precision, F1 |
| **baselines** | [7]'s cross-validated threshold · classical 0.5 cut · model trained once |
| **validation** | development half only (data days 1–64), day-by-day production simulation from day 40, periods of ≥ 299 true defects; the test half is not used in P4 |

**Say:** "We chose every part with 10 experiments, about 735 simulated production runs, all on the development half. A setting passes only if its worst period misses at most 1 % in every seed; then the one that releases most wins."

**Hook:** "Why the worst period and not the average?" → The 1 % is a guarantee for every period. An average would hide exactly the burst periods.

---

## Slide 7 · Only the balanced random forest with the Neyman–Pearson threshold keeps 1 %

**Figure (full width):** [`../img/slides_p4/part2_model_threshold.png`](../img/slides_p4/part2_model_threshold.png). Each bar is labelled with worst missed % and released %.

**Below: one line each**
- Same system, only the model changes [P4-9]: BRF 0.9 % · weighted RF 1.8 % · RF 3.2 % · logistic regression 3.2 % · XGBoost 20.0 % · neural network 32.0 %
- Same BRF, only the threshold changes [P4-10]: Neyman–Pearson 0.9 % · [7] cross-validated 14.3 % · plain 1 % quantile 17.1 % · 0.5 cut 54.4 %
- Confidence [P4-9]: 90 % = same threshold as 95 %; 99 % safe but releases 3.7 % instead of 8.1 %

**Say:** "We swapped one part at a time in the same system. Only the balanced random forest and only the Neyman–Pearson threshold keep the 1 % limit; the others release more only because they also release true defects."

**Hook:** "Why Neyman–Pearson, are there other methods?" → The requirement is a bound on one class; NP is the method built for a bound, with 95 % confidence. We tested the classical cut, [7]'s method and a plain quantile; all miss 14–54 %.

---

## Backup slides for part 2 (only if asked)

| backup | figure | answers |
|---|---|---|
| B-2a Bursts by component | `../img/rca/bursts_by_component.png` | "What is the root cause?" |
| B-2b Model comparison in detail | `../img/evidence/1_model.png` | "Show all model variants" |
| B-2c Threshold rules in detail | `../img/evidence/2_threshold.png` | "Show all threshold rules" |
| B-2d Neyman–Pearson rule | formula k = max{r : Binom(r−1; m, 0.01) ≤ 0.05}, m = 500 → k = 2 [D3] | "How does the threshold work?" |

## More questions on part 2, with short answers

| question | answer | source |
|---|---|---|
| Why not a plain or weighted random forest? They release a bit more. | 9.2–9.6 % released, but they break 1 % in some seeds (worst 1.8–3.2 %); BRF is stable | [P4-9] |
| Why 95 % confidence? | 90 % gives the same threshold; 99 % releases 3.7 % instead of 8.1 % | [P4-9] |
| Did you do feature selection? | Yes, tested: with a clean ranking, top 10 releases 5.92 %, top 20 and 40 break 1 %; all features 8.12 % | [P4-12] |
| Your first ranking showed top 10 releasing 9.53 %. Why not use it? | That ranking was measured on the same rows the simulation checks; with a clean ranking the gain disappears | [P4-12] |
| Why only 5 seeds? | The rule uses the worst seed, so more seeds can only make it stricter; the spread is shown for every setting | [P4-1]–[P4-12] |
| What is the root cause of the defects? | Event-driven and component-specific: 14 days hold 79.7 % of true defects, mostly one component per day | [RCA-5] |
| Is the comparison fair to XGBoost? | Each model got its library defaults and one variant, in exactly the same system and data | [P4-9] |
| Did you use the test data to choose? | No, all of this is on the development half | story §2 |
| Is it fast enough for the line? | One retraining 6.7 s, scoring 0.014 ms per joint on 2 CPUs | [P4-13] |

**Note:** slides 5–7 show only development results (data days 1–64).
