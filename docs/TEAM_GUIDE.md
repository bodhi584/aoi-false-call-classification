# Team guide: all results for P4, P5 and the final report

**For:** Meron, Alejandro (and your AI assistant). **Status:** 30 Nov 2026. The modelling is finished. Everything you need is in this repository; nothing has to be re-run.

## 1. Get the code, the data and reproduce everything

**Code** (download or clone):
- ZIP: https://github.com/bodhi584/aoi-false-call-classification/archive/refs/heads/main.zip
- `git clone https://github.com/bodhi584/aoi-false-call-classification.git`

**Data:** the Siemens AOI data set (Pfab et al. 2024), public on Mendeley Data under CC BY-NC 3.0: https://data.mendeley.com/datasets/99jzmh9658/2 (DOI 10.17632/99jzmh9658.2). The licence does not allow us to copy it into the repository, so the script below downloads it from Mendeley and checks it with SHA-256. If the automatic download fails, download `dataset.csv` and `mapping.json` from that page by hand and put them in the folder `data/`.

**Reproduce with one command** (Python 3.11 or 3.12, Windows, macOS or Linux):
```bash
cd aoi-false-call-classification
pip install -r requirements.txt
python reproduce.py          # about 5 minutes: downloads and checks the data, runs the tests,
                             # re-runs the frozen model once and checks it against the committed result,
                             # rebuilds all tables (docs/results_tables.md) and figures (docs/img/)
python reproduce.py --full   # everything from scratch, many hours on a laptop; then compares every
                             # experiment with the committed results and prints "same" or "DIFFERENT"
```
Every experiment can also be run on its own, for example `python scripts/p4_run_models.py` (the full list and order are in `reproduce.py`). All random seeds are fixed, so the same library versions give the same numbers.

## 2. Read in this order

| # | file | what it is |
|---|---|---|
| 1 | [`docs/results_story.md`](results_story.md) | **the main document**: the complete story, every decision with its data, conclusions, limitations, future work, and about 30 expected questions with answers |
| 2 | [`docs/p4_slide_plan.md`](p4_slide_plan.md) | **the P4 slide plan** (8 Dec): 9 content slides with title, figure, data and hook question; pick your slides here |
| 3 | [`docs/results_tables.md`](results_tables.md) | every table, generated from the result files; **all numbers on slides must come from here** |
| 4 | [`docs/img/evidence/`](img/evidence) | 8 evidence figures, one per method or tool (model, threshold, retraining, m and audit, forest, triggers, components, tuning curves) |
| 5 | [`docs/img/rca/`](img/rca), [`docs/img/p4/`](img/p4), [`docs/img/p5/`](img/p5), [`docs/img/p6/`](img/p6) | root-cause, development, final-test and improvement figures |
| 6 | [`results/`](../results) | raw result files (JSON) of every experiment |
| 7 | [`src/`](../src), [`scripts/`](../scripts) | the code |

## 3. Which material belongs to which presentation

| presentation | lecturer's topic | use these sections of `results_story.md` | do NOT show |
|---|---|---|---|
| **P4 · 8 Dec** | modelling, algorithm, implementation, data preparation, experimental design, technical challenges | §2–§5, §7a, §8a, §13; plan in `p4_slide_plan.md` | final-test numbers (§6) |
| **P5 · 22 Dec** | results as figures and tables, metrics, comparison with [7], discussion, industrial relevance, future work | §0, §6, §7, §8, §9–§11 | theory and model description again |
| **Final · 12 Jan** | final presentation and report | everything; the report follows the story | — |

## 4. Rules

1. **Numbers only from `results_tables.md`.** If a number is not there, ask Yu Han before you use it.
2. **Never change the model and then re-run the final test** (`scripts/p5_final_test.py`, `scripts/p6_final_test.py`). Re-running the frozen code to reproduce the result is fine (same seeds, same numbers); changing a setting and testing again would be tuning on the test data.
3. **Be honest about the limits.** They are listed in §10 of the story. In particular, min leaf 5 is not robust (tuning curves), and the improvements did not carry over to the test half.
4. **Detailed slides, simple talk.** The slide shows the figure and the full numbers (with table IDs); you say only 2–3 sentences. The lecturer reads and asks questions.
5. **Plant one hook question per slide**, and write its answer in the notes. The plan gives one for every slide.

## 5. Prompt for your AI assistant (copy and paste)

> I am presenting part of a university case study (THD, "Intelligent Systems in Production", Team 1) on 8 Dec 2026. The project: a second check after the AOI in SMT production that releases false calls automatically while missing at most 1 % of true defects (balanced random forest + Neyman–Pearson threshold + retraining every 14 days, Siemens data).
>
> I have unzipped the repository `aoi-false-call-classification` (code and results; the data can be downloaded and every result reproduced with `python reproduce.py`). Read, in this order: `docs/TEAM_GUIDE.md`, `docs/results_story.md`, `docs/p4_slide_plan.md`, `docs/results_tables.md`, and look at the figures in `docs/img/evidence/` and `docs/img/rca/`.
>
> I present slides [WRITE YOUR SLIDE NUMBERS] of the P4 slide plan. For each of my slides:
> 1. write the slide in detail: the title as one message, the figure to use (file path), and the full numbers or table behind it with their table IDs;
> 2. write what I say: only 2–3 simple English sentences (20–30 seconds);
> 3. write the hook question and a 2-sentence answer;
> 4. list 3 more questions the lecturer might ask on this slide, with short answers.
>
> Use only numbers that appear in `docs/results_tables.md`, and give the table ID for each number. Do not use any final-test numbers (section 6 of the story); they are for 22 Dec. If something is unclear or missing, say so instead of guessing.

## 6. Who to ask
Yu Han: for any number, figure or decision that is not in the documents.
