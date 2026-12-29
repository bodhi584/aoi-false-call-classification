<!-- Output of `python run_final_test.py`, run from an empty environment on 29 Dec 2026. Total time with library installation and data download: 3 min 7 s. -->
# Re-run of the final test

Machine: Linux-6.18.44-fc-v5796-x86_64-with-glibc2.39, Python 3.13.18, 4 CPU cores. Libraries: scikit-learn 1.9.1, imbalanced-learn 0.14.2.
Time for the 5 runs: 157 s.

| Number | Reported | Re-run | Match |
|---|---|---|---|
| Whole test half: true defects missed, mean of 5 runs (%) | 1.29 | 1.29 | yes |
|    ... lowest of the 5 runs (%) | 0.70 | 0.70 | yes |
|    ... highest of the 5 runs (%) | 1.95 | 1.95 | yes |
| Whole test half: false calls released, mean of 5 runs (%) | 22.7 | 22.7 | yes |
|    ... lowest of the 5 runs (%) | 19.2 | 19.2 | yes |
|    ... highest of the 5 runs (%) | 25.5 | 25.5 | yes |
| Five slices of [7]: missed, lowest slice mean (%) | 0.0 | 0.0 | yes |
| Five slices of [7]: missed, highest slice mean (%) | 2.5 | 2.5 | yes |
| Five slices of [7]: released, lowest slice mean (%) | 4.7 | 4.7 | yes |
| Five slices of [7]: released, highest slice mean (%) | 31.3 | 31.3 | yes |
| Period 1 (days 84-111): missed, mean of 5 runs (%) | 0.48 | 0.48 | yes |
| Period 2 (days 112-125): missed, mean of 5 runs (%) | 2.23 | 2.23 | yes |
| Period 3 (days 126-132): missed, mean of 5 runs (%) | 0.75 | 0.75 | yes |
| Production run (seed 0): missed (%) | 1.15 | 1.15 | yes |
| Production run (seed 0): released (%) | 21.7 | 21.7 | yes |

Counts of every 14-day window (true defects, false calls, missed, released) of all 5 runs against results/p5_final_test.json: 20 of 20 windows identical.

**Result: all reported numbers reproduced.**
