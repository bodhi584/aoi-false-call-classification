# Notebook

[`reproduce_final_test.ipynb`](reproduce_final_test.ipynb): re-runs the final test in Google Colab with one click (*Runtime → Run all*): it clones the repository, runs `python run_final_test.py --no-venv` (libraries, data download, 5 runs, comparison with the reported numbers) and shows the comparison table. About 5 to 10 minutes. It was validated as a file and its command was run on Linux; it has not been run inside Colab itself.

[Open in Colab](https://colab.research.google.com/github/bodhi584/aoi-false-call-classification/blob/main/notebooks/reproduce_final_test.ipynb) (works once this folder is on the `main` branch). Without Colab, run `python run_final_test.py` on your computer: see [`../docs/REPRODUCE.md`](../docs/REPRODUCE.md).
