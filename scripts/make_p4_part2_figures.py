"""Slide figure for P4 part 2 (slide 7): model and threshold-rule comparison in one picture.
Bars = worst-period missed % (log scale, 1 % limit in red); label = released %. Development half, 5 seeds.
Output: docs/img/slides_p4/part2_model_threshold.png
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAVY, RED, GREEN, GRAY = "#14213D", "#BF382B", "#2E7D4F", "#8A93A0"
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})


def summ(name, key):
    g = defaultdict(list)
    for r in json.loads(Path("results", name).read_text())["runs"]:
        rel = 100 * sum(w["released"] for w in r["windows"]) / sum(w["fc"] for w in r["windows"])
        g[key(r)].append((max(p["missed_pct"] for p in r["periods"]), rel))
    return {k: (max(a for a, _ in v), sum(b for _, b in v) / len(v)) for k, v in g.items()}


mod = summ("p4_dev_models.json", lambda r: r["model"])
pro = summ("p4_dev_proof.json", lambda r: r["name"])
# Three per side (3 Dec): the closest alternatives. Also tested and all failing (tables P4-9, P4-10):
# weighted RF, logistic regression, neural network; classical 0.5 cut. They are named under the figure on the slide.
left = [("BRF (ours)", mod["BRF (frozen)"]), ("random forest", mod["RF, 300 trees, leaf 5"]),
        ("XGBoost", mod["XGBoost, balanced weights"])]
right = [("Neyman–Pearson (ours)", mod["BRF (frozen)"]), ("[7] cross-validated", pro["threshold: [7] cross-validated"]),
         ("plain 1 % quantile", pro["threshold: plain 1 % quantile"])]

fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
for ax, rows, title in ((axes[0], left, "Same system, only the MODEL changes"),
                        (axes[1], right, "Same BRF, only the THRESHOLD RULE changes")):
    names = [n for n, _ in rows][::-1]; mm = [v[0] for _, v in rows][::-1]; rel = [v[1] for _, v in rows][::-1]
    cols = [GREEN if "ours" in n else (RED if m > 1 else NAVY) for n, m in zip(names, mm)]
    ax.barh(names, mm, color=cols, height=0.55)
    ax.axvline(1, color=RED, ls="--", lw=2)
    ax.set_xscale("log"); ax.set_xlim(0.3, 150)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
    for i, (m, r) in enumerate(zip(mm, rel)):
        ax.text(m * 1.08, i, f"{m:.1f} % missed · {r:.1f} % released", va="center", fontsize=11)
    ax.set_xlabel("worst period: true defects missed (%, log scale) — limit 1 %")
    ax.set_title(title, fontsize=14, loc="left")
fig.suptitle("Only the balanced random forest with the Neyman–Pearson threshold keeps the 1 % limit "
             "(development half, 5 seeds)", fontsize=14)
fig.tight_layout()
fig.savefig("docs/img/slides_p4/part2_model_threshold.png", dpi=160)
