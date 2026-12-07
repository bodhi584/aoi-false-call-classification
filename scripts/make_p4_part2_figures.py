"""Slide figure for P4 part 2 (slide 7): comparison tests 4 and 5 in one picture.
Four panels, one per part of the frozen system that is swapped: model, threshold rule, retraining schedule,
feature set. Bar = released share of false calls (mean of 5 seeds); colour = passes the 1 % limit in the worst
period or not; label = worst-period missed %. Development half, 5 seeds.
Output: docs/img/slides_p4/part2_model_threshold.png
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RED, GREEN, YELLOW = "#BF382B", "#2E7D4F", "#E3A21A"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def summ(name, key):
    g = defaultdict(list)
    for r in json.loads(Path("results", name).read_text())["runs"]:
        rel = 100 * sum(w["released"] for w in r["windows"]) / sum(w["fc"] for w in r["windows"])
        g[key(r)].append((max(p["missed_pct"] for p in r["periods"]), rel))
    return {k: (max(a for a, _ in v), sum(b for _, b in v) / len(v)) for k, v in g.items()}


mod = summ("p4_dev_models.json", lambda r: r["model"])
pro = summ("p4_dev_proof.json", lambda r: r["name"])
fea = summ("p4_dev_features.json", lambda r: str(r["k"]))
frozen = mod["BRF (frozen)"]

# The closest alternatives per part. Also tested, all failing (tables P4-9, P4-10): weighted RF, logistic
# regression, neural network; classical 0.5 cut. Feature sets use the pre-T0 ranking, which never sees the check
# windows (table P4-12).
panels = [
    ("Model", [("balanced random forest", frozen), ("random forest", mod["RF, 300 trees, leaf 5"]),
               ("XGBoost", mod["XGBoost, balanced weights"])]),
    ("Threshold rule", [("Neyman–Pearson", frozen), ("[7] cross-validated", pro["threshold: [7] cross-validated"]),
                        ("plain 1 % quantile", pro["threshold: plain 1 % quantile"])]),
    ("Retraining schedule", [("every 14 days", frozen), ("every 28 days", pro["retraining: every 28 d"]),
                             ("train once", pro["retraining: train once"])]),
    ("Feature set", [("all 75 features", frozen), ("top 10", fea["pre-T0 10"]), ("top 20", fea["pre-T0 20"]),
                     ("top 40", fea["pre-T0 40"])]),
]

fig, axes = plt.subplots(2, 2, figsize=(14, 4.9))
for ax, (title, rows) in zip(axes.flat, panels):
    names = [n for n, _ in rows][::-1]
    mm = [v[0] for _, v in rows][::-1]
    rel = [v[1] for _, v in rows][::-1]
    cols = [GREEN if i == len(rows) - 1 else (RED if m > 1 else YELLOW) for i, m in enumerate(mm)]
    ax.barh(names, rel, color=cols, height=0.6)
    xmax = 50 if title == "Threshold rule" else 15
    ax.set_xlim(0, xmax)
    for i, (m, r) in enumerate(zip(mm, rel)):
        ax.text(r + xmax * 0.01, i, f"{r:.2f} %  (missed {m:.2f} %)", va="center", fontsize=12)
    ax.set_title(f"Only the {title.upper()} changes", fontsize=13, loc="left")
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xticks(range(0, xmax + 1, 10 if xmax > 20 else 5))
fig.suptitle("Bar = false calls released (%, mean of 5 seeds); in brackets: true defects missed in the worst period\n"
             "green = frozen system · "
             "red = misses more than 1 % in the worst period · yellow = keeps 1 % but releases less", fontsize=12.5)
fig.tight_layout(w_pad=4)
fig.savefig("docs/img/slides_p4/part2_model_threshold.png", dpi=160, bbox_inches="tight")
