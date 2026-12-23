# Tests

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

| File | What it checks | Needs the real data? |
|---|---|---|
| [`test_core.py`](test_core.py) | Code of the baseline method [7] (tests R1–R3 of the [test plan](../docs/test_plan.md)), on made-up data | no |
| [`test_p4.py`](test_p4.py) | Threshold rules and period pooling of the P4 system | no |
| [`test_data.py`](test_data.py) | Data checks D1–D3 of the test plan | yes: run `python scripts/download_data.py` first |
| [`conftest.py`](conftest.py) | Makes the scripts importable and provides small made-up data | no |

The tests run automatically on every push (GitHub Actions, [`.github/workflows/ci.yml`](../.github/workflows/ci.yml)).
