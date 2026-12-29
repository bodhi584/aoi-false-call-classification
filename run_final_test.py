"""One command: re-run the final test of the frozen system and compare it with the reported numbers.

    git clone https://github.com/bodhi584/aoi-false-call-classification
    cd aoi-false-call-classification
    python run_final_test.py

What it does (about 3 to 6 minutes in total, depending on the machine and the internet connection):
  1. creates a virtual environment in .venv and installs the 5 libraries of requirements-final-test.txt
     (skipped when they are already installed in the right versions; --no-venv installs nothing and uses
     the current Python, for example in Google Colab);
  2. downloads the Siemens AOI data set from Mendeley Data (333 MB) and checks its SHA-256;
  3. runs scripts/p5_final_test.py: the frozen system on the test half, 5 runs (seeds 0-4), about 20 s per run
     on 4 CPU cores. Nothing is tuned; the parameters are fixed in the script;
  4. compares the result with the numbers reported in the project, and with the stored file
     results/p5_final_test.json.

Nothing in the repository is overwritten: the new result goes to reproduction_output/.
Requirements: Python 3.11 or newer, internet access, about 1 GB free disk space, 4 GB RAM.
The data set is licensed CC BY-NC 3.0 and owned by Siemens AG, so it is downloaded, not stored here.
"""
import argparse
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "reproduction_output"
REQ = ROOT / "requirements-final-test.txt"
PINNED = {"scikit-learn": "1.9.1", "imbalanced-learn": "0.14.2"}   # the BRF defaults depend on these versions

# The numbers reported in the project (README, results story, final presentation). Each entry:
# (label, reported value, number of decimals reported, how it is computed from the 5 runs)
REPORTED = [
    ("Whole test half: true defects missed, mean of 5 runs (%)", 1.29, 2),
    ("   ... lowest of the 5 runs (%)", 0.70, 2),
    ("   ... highest of the 5 runs (%)", 1.95, 2),
    ("Whole test half: false calls released, mean of 5 runs (%)", 22.7, 1),
    ("   ... lowest of the 5 runs (%)", 19.2, 1),
    ("   ... highest of the 5 runs (%)", 25.5, 1),
    ("Five slices of [7]: missed, lowest slice mean (%)", 0.0, 1),
    ("Five slices of [7]: missed, highest slice mean (%)", 2.5, 1),
    ("Five slices of [7]: released, lowest slice mean (%)", 4.7, 1),
    ("Five slices of [7]: released, highest slice mean (%)", 31.3, 1),
    ("Period 1 (days 84-111): missed, mean of 5 runs (%)", 0.48, 2),
    ("Period 2 (days 112-125): missed, mean of 5 runs (%)", 2.23, 2),
    ("Period 3 (days 126-132): missed, mean of 5 runs (%)", 0.75, 2),
    ("Production run (seed 0): missed (%)", 1.15, 2),
    ("Production run (seed 0): released (%)", 21.7, 1),
]


# ------------------------------------------------------------------ step 0: environment
def libraries_ok():
    try:
        return all(md.version(k) == v for k, v in PINNED.items()) and all(
            importlib.util.find_spec(m) for m in ("numpy", "pandas", "scipy", "sklearn", "imblearn"))
    except md.PackageNotFoundError:
        return False


def ensure_environment(args):
    """Re-run this script inside .venv with the pinned libraries, unless the current Python already has them."""
    if sys.version_info < (3, 11):
        sys.exit(f"Python 3.11 or newer is needed (this is {platform.python_version()}).")
    if args.no_venv:
        if not libraries_ok():
            print("Installing the libraries into the current Python ...", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(REQ)], check=True)
        return
    if libraries_ok():
        return
    venv = ROOT / ".venv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not py.exists():
        print("Creating the virtual environment .venv ...", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    print("Installing the libraries (requirements-final-test.txt) ...", flush=True)
    subprocess.run([str(py), "-m", "pip", "install", "-q", "-r", str(REQ)], check=True)
    sys.exit(subprocess.run([str(py), str(Path(__file__).resolve()), "--no-venv", *sys.argv[1:]]).returncode)


# ------------------------------------------------------------------ step 1-3: data and run
def run_final_test():
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    os.chdir(ROOT)
    import download_data
    print("\nStep 1/3: data (Mendeley Data, 333 MB, checked by SHA-256)", flush=True)
    t0 = time.time()
    download_data.main()
    print(f"  data ready in {time.time() - t0:.0f} s", flush=True)

    print("\nStep 2/3: final test of the frozen system, 5 runs (seeds 0-4)", flush=True)
    import p5_final_test
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "p5_final_test_rerun.json"
    p5_final_test.OUT = out                      # keep the committed results/p5_final_test.json untouched
    t0 = time.time()
    p5_final_test.main()
    seconds = time.time() - t0
    print(f"  5 runs finished in {seconds:.0f} s", flush=True)
    return json.loads(out.read_text()), seconds


# ------------------------------------------------------------------ step 4: comparison
def headline(res):
    """The reported numbers, computed from a result file, in the order of REPORTED."""
    runs = res["runs"]
    tot = lambda key: [r["total"][key] for r in runs]
    slice_mean = lambda key: [sum(r["slices"][i][key] for r in runs) / len(runs) for i in range(5)]
    period_mean = lambda i: sum(r["periods"][i]["missed_pct"] for r in runs) / len(runs)
    m, rl = tot("missed_pct"), tot("released_pct")
    sm, sr = slice_mean("missed_pct"), slice_mean("released_pct")
    return [sum(m) / len(m), min(m), max(m), sum(rl) / len(rl), min(rl), max(rl),
            min(sm), max(sm), min(sr), max(sr), period_mean(0), period_mean(1), period_mean(2),
            runs[0]["total"]["missed_pct"], runs[0]["total"]["released_pct"]]


def same_counts(new, old):
    """Exact comparison with the stored file: every window of every run (true defects, false calls, missed, released)."""
    keys = ("T", "td", "fc", "missed", "released", "train_td")
    mism = 0
    for a, b in zip(new["runs"], old["runs"]):
        for wa, wb in zip(a["windows"], b["windows"]):
            mism += any(wa[k] != wb[k] for k in keys)
        mism += abs(len(a["windows"]) - len(b["windows"]))
    return mism, sum(len(r["windows"]) for r in old["runs"])


def compare(new, seconds):
    old = json.loads((ROOT / "results/p5_final_test.json").read_text())
    values = headline(new)
    lines = ["| Number | Reported | Re-run | Match |", "|---|---|---|---|"]
    ok = True
    for (label, rep, dec), val in zip(REPORTED, values):
        match = round(val, dec) == rep
        ok &= match
        lines.append(f"| {label} | {rep:.{dec}f} | {val:.{dec}f} | {'yes' if match else '**NO**'} |")
    mism, n_win = same_counts(new, old)
    exact_ok = ok and mism == 0
    exact = (f"Counts of every 14-day window (true defects, false calls, missed, released) of all 5 runs against "
             f"results/p5_final_test.json: {n_win - mism} of {n_win} windows identical.")
    # Random forests are not always bit-identical across CPU architectures and operating systems (different
    # floating-point summation order). Then the numbers move a little; we check that the whole-test-half means
    # still lie inside the range of the 5 reported runs.
    in_range = (REPORTED[1][1] <= values[0] <= REPORTED[2][1]) and (REPORTED[4][1] <= values[3] <= REPORTED[5][1])
    cpu = os.cpu_count()
    header = [
        "# Re-run of the final test",
        "",
        f"Machine: {platform.platform()}, Python {platform.python_version()}, {cpu} CPU cores. "
        f"Libraries: scikit-learn {md.version('scikit-learn')}, imbalanced-learn {md.version('imbalanced-learn')}.",
        f"Time for the 5 runs: {seconds:.0f} s.",
        "",
    ]
    if exact_ok:
        verdict = "**Result: all reported numbers reproduced exactly.**"
    elif in_range:
        verdict = ("**Result: not identical, but consistent.** The forest is not bit-for-bit the same on every CPU and "
                   "operating system, so single numbers move a little. The means over the 5 runs (missed and released) "
                   "still lie inside the range of the 5 reported runs.")
    else:
        verdict = ("**Result: differences found.** The means lie outside the range of the reported runs; check the "
                   "library versions against requirements-final-test.txt.")
    footer = ["", exact, "", verdict]
    text = "\n".join(header + lines + footer) + "\n"
    (OUT_DIR / "final_test_comparison.md").write_text(text)
    print("\nStep 3/3: comparison with the reported numbers\n")
    print(text)
    print(f"Saved: {OUT_DIR / 'final_test_comparison.md'} and {OUT_DIR / 'p5_final_test_rerun.json'}")
    return exact_ok or in_range


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-venv", action="store_true",
                    help="do not create .venv; install the libraries into the current Python (e.g. in Colab)")
    args = ap.parse_args()
    ensure_environment(args)
    result, seconds = run_final_test()
    sys.exit(0 if compare(result, seconds) else 1)


if __name__ == "__main__":
    main()
