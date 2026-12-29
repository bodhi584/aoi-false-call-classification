# Reproduce the final test

The final test is the evaluation of the frozen system on the test half of the data: the second half of the 440,274 AOI-flagged solder joints, data days 64–101 (calendar days 84–132), which the development never used. This page shows how to run it again yourself with one command, what you will see, and, just as important, what a re-run can and cannot show.

## Recommended: Jupyter notebook in Google Colab

Open [`notebooks/reproduce_final_test.ipynb`](../notebooks/reproduce_final_test.ipynb) in Colab ([link](https://colab.research.google.com/github/bodhi584/aoi-false-call-classification/blob/main/notebooks/reproduce_final_test.ipynb)) and choose *Runtime → Run all*. Nothing is installed on your computer, no GPU is needed, and all reviewers run the same Linux environment, which should give the exact numbers of the table below (Linux on x86 did; see the status below). The notebook has four steps, each visible: get the code, install five libraries, download the data and run, comparison table and chart.

Checked in Colab on 29 Dec 2026 (Linux, Python 3.13.18, 2 CPU cores, scikit-learn 1.9.1, imbalanced-learn 0.14.2): **all reported numbers reproduced exactly**, all 20 window counts identical; the 5 runs took 357 s. Colab's default Python and machines can change over time; the script prints what it ran on.

## Alternative: one command on your own computer

You need Python 3.11 or newer, internet access, about 1 GB of free disk space and 4 GB of RAM. No GPU.

```bash
git clone https://github.com/bodhi584/aoi-false-call-classification
cd aoi-false-call-classification
python run_final_test.py
```

The script (1) creates a virtual environment `.venv` and installs five libraries ([`requirements-final-test.txt`](../requirements-final-test.txt)), (2) downloads the data set (333 MB) from Mendeley Data and checks its SHA-256, (3) runs the frozen system 5 times (seeds 0–4), (4) compares the result with the numbers reported in this project and with the stored file [`results/p5_final_test.json`](../results/p5_final_test.json). Your copy of the repository is not changed; the new files go to `reproduction_output/`.

| | |
|---|---|
| Language and tools | Python 3.11+, scikit-learn 1.9.1, imbalanced-learn 0.14.2 (balanced random forest), NumPy, pandas, SciPy |
| Download | 333 MB (data set, once); about 300 MB of libraries |
| Time | about 3 minutes on a 4-core laptop-class CPU (measured: 3 min 7 s from an empty environment: libraries, data and 5 runs of about 30 s each). The 5 runs alone take 110 to 160 s |
| Operating systems | Run end to end on GitHub's hosted machines (Python 3.12, workflow [`rerun-final-test.yml`](../.github/workflows/rerun-final-test.yml)): **Ubuntu** and **Windows**: every number and every window count identical; **macOS (Apple silicon)**: runs, but the numbers are close, not identical (see below). Also run from an empty environment on Linux with Python 3.13 (3 min 7 s) |

## What you should see

The last lines of the output are this table (our run, 29 Dec 2026, Linux, 4 cores, 157 s for the 5 runs; the file [`reproduction_log.md`](reproduction_log.md) keeps it):

| Number | Reported | Re-run | Match |
|---|---|---|---|
| Whole test half: true defects missed, mean of 5 runs (%) | 1.29 | 1.29 | yes |
| … lowest / highest of the 5 runs (%) | 0.70 / 1.95 | 0.70 / 1.95 | yes |
| Whole test half: false calls released, mean of 5 runs (%) | 22.7 | 22.7 | yes |
| … lowest / highest of the 5 runs (%) | 19.2 / 25.5 | 19.2 / 25.5 | yes |
| Five slices of [7]: missed, lowest / highest slice mean (%) | 0.0 / 2.5 | 0.0 / 2.5 | yes |
| Five slices of [7]: released, lowest / highest slice mean (%) | 4.7 / 31.3 | 4.7 / 31.3 | yes |
| Periods 1 / 2 / 3: missed (%) | 0.48 / 2.23 / 0.75 | 0.48 / 2.23 / 0.75 | yes |
| Production run (seed 0): missed / released (%) | 1.15 / 21.7 | 1.15 / 21.7 | yes |

All counts of every 14-day window of all 5 runs are identical to the stored file (20 of 20 windows). Only the last digit of the threshold t differs in a few windows (about 1e-17, floating-point order of summation); no count or percentage changes. A different version of scikit-learn or imbalanced-learn can change the numbers, which is why both are pinned.

**macOS on Apple silicon is not bit-identical.** On a GitHub macOS runner (arm64, Python 3.12, 182 s) the same code gave a mean of 1.62 % missed (range 1.25–2.82 %) and 24.5 % released (range 22.4–28.2 %) instead of 1.29 % and 22.7 %; none of the 20 windows had the same counts. A random forest is not guaranteed to be bit-for-bit the same on every CPU architecture (different floating-point order), and the thresholds react to small changes. The script then reports *not identical, but consistent* if the two means lie inside the range of the 5 reported runs, which they did (the whole-test-half mean was 1.62 % missed, inside 0.70–1.95 %). It also means the exact figures depend on the platform: the reported numbers are those of Linux and Windows. The 1 % limit in the burst period (period 2) fails on every platform.

## What the re-run shows, and what it does not

**It shows** that the reported numbers come out of the code and the public data, with fixed random seeds, and that they are not typed in by hand. Anyone can check this in a few minutes.

**It does not show** that the parameters were not adjusted to the test half. A re-run gives the same answer in either case. What speaks against tuning on the test half is the order of events in the git history of this repository (the commit times are the times the authors' machines wrote; GitHub's push times can be used to cross-check them):

1. All parameters of the frozen system were chosen on the **development half** only (days 1–64): the forest settings in `results/p4_dev_forest.json` and `p4_dev_confirm.json` (commit `b4aea41`, 27 Nov 2026, 09:13), the system settings in `p4_dev_system2.json` (commit `e291a5d`, 27 Nov 2026, 12:03). The values are 300 trees, √features per split, at least 5 rows per leaf, 1:1 sampling; retraining every 14 days, threshold from the latest 500 true defects with the Neyman–Pearson rule at 95 % confidence, 10 % audit.
2. The final-test script with exactly these values was committed in `74f7b7f` (27 Nov, 20:10), its first result file in `5a23907` (27 Nov, 20:14). Git proves the order of the commits; it cannot prove that the script was run for the first time only after its commit.
3. The test half was **used again afterwards** on the same data: a second evaluation (`bc3aeef`, 27 Nov, 22:08), the analysis of misses, baselines and ablations (9 Dec), and later experiments on process control and operator workload. None of them changed the frozen model or its parameters, but the test half is not "seen once". The [results story](results_story.md#9-limitations) states this as a limitation; any new design needs fresh data.

**No look into the future.** In the test half the system moves day by day. At the start of every 14-day window it retrains on the labels known *before* that day (the development half plus calls checked by the operator or audited in earlier windows), takes the latest 500 labelled true defects as a held-out threshold set, and sets the threshold from their scores. A released call that was not audited never gets a label. The code is `simulate()` in [`src/p4_sim.py`](../src/p4_sim.py). One detail: the list of component and product codes for the one-hot encoding is read from the whole file (codes only, no labels).

## Everything else

- All development experiments, tables and figures: `python reproduce.py` (about 5 minutes: data, unit tests, a spot check, all tables and figures) or `python reproduce.py --full` (all experiments from scratch, many hours; compares with the committed results).
- One day of alarms through the frozen system: `python scripts/demo.py`.
- Unit tests: `python -m pytest -q`.
