# AOI line simulation: model score and threshold

**Open it in the browser: [bodhi584.github.io/aoi-false-call-classification/line_sim_model/](https://bodhi584.github.io/aoi-false-call-classification/line_sim_model/)**

Replays the test half board by board with the frozen model (one run, seed 0): every call with its score, the threshold, the decision and what is missed. Press Play. No installation needed.

![Preview](../img/demo_line_sim.png)

Files here: `index.html` (the page; GitHub shows its source, the link above runs it) and `replay.json` (the data it replays). Made by [`scripts/line_sim_export.py`](../../scripts/line_sim_export.py) and [`scripts/line_sim_pack.py`](../../scripts/line_sim_pack.py).
