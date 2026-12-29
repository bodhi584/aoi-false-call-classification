# Notebook

[`reproduce_final_test.ipynb`](reproduce_final_test.ipynb): re-runs the final test with *Runtime → Run all* in Google Colab (or any Jupyter). Four visible steps: clone the repository, install five libraries, download the data and run the 5 runs, show the comparison table and a chart of the missed true defects per run. About 5 to 10 minutes.

[Open in Colab](https://colab.research.google.com/github/bodhi584/aoi-false-call-classification/blob/main/notebooks/reproduce_final_test.ipynb).

Tested: the notebook ran completely in a local Jupyter on Linux (all 15 reported numbers and all 20 window counts identical). Run in Google Colab on 29 Dec 2026: all reported numbers reproduced exactly (5 runs in 357 s on 2 cores). Without Colab or Jupyter: `python run_final_test.py`; see [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md).
