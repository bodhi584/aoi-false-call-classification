"""Figures for the P4 slides: every tested setting of each selection round, grouped and sorted.

Reads docs/results_tables.md (the single source of the numbers) and writes
docs/img/slides_p4/round_*.png. Each row: one column per parameter, bar = released share, released %, worst missed %.
Dark green bar on a green band = chosen, light green = passes (worst missed <= 1 %), red = fails.
"""
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/img/slides_p4"
GREEN, LIGHT, RED, INK, GREY = "#15803D", "#A7DDBF", "#F4B4B4", "#0F172A", "#64748B"


def read_tables():
    out, cur, hdr = {}, None, None
    for line in (ROOT / "docs/results_tables.md").read_text(encoding="utf-8").split("\n"):
        m = re.match(r"### (\S+) ", line)
        if m:
            cur, hdr = m.group(1), None
            continue
        if cur and line.startswith("|"):
            c = [x.strip() for x in line.strip("|").split("|")]
            if hdr is None:
                hdr = c
                continue
            if set(c[0]) <= set("-: ") or hdr[0] != "setting" or "passes ≤ 1 %" not in hdr:
                continue
            out.setdefault(cur, []).append((c[0].replace("**", ""), float(c[1]), c[2] == "yes", float(c[3])))
    return out


def order(rows):
    """Best first: passing by released share (high to low), then failing by worst missed (low to high)."""
    return sorted(rows, key=lambda r: (not r[2], -r[3] if r[2] else r[1]))


def panel(ax, title, cols, rows, chosen, xmax):
    """rows: (cells, worst missed, passes, released); cells = one text per column in cols."""
    rows = order(rows)
    n, k = len(rows), len(cols)
    xs = [0.52 * j / k for j in range(k)]
    ax.set_xlim(0, 1); ax.set_ylim(-(n + 2.1), 0.9); ax.axis("off")
    ax.text(0, 0.35, title, fontsize=10.5, color=INK, va="center")
    heads = list(zip(xs, cols, ["left"] * k)) + [(0.55, "released %", "left"), (1, "worst\nmissed %", "right")]
    for x, t, ha in heads:
        ax.text(x, -0.95, t, fontsize=7.5, color=GREY, ha=ha, va="center", linespacing=1.0)
    ax.plot([0, 1], [-1.65, -1.65], color="#CBD5E1", lw=0.6)
    for i, (cells, missed, ok, rel) in enumerate(rows):
        y = -(i + 2.4)
        sel = cells == chosen
        if sel:
            ax.barh(y, 1.02, left=-0.01, height=0.92, color="#DCFCE7", zorder=0)
        for x, t in zip(xs, cells):
            ax.text(x, y, t, fontsize=8.5, color=INK if sel else "#334155", va="center")
        ax.barh(y, max(rel / xmax * 0.19, 0.002), left=0.55, height=0.62, color=GREEN if sel else LIGHT if ok else RED, zorder=2)
        ax.text(0.83, y, f"{rel:.2f}", fontsize=8.5, ha="right", va="center", color=INK)
        ax.text(1, y, f"{missed:.2f}", fontsize=8.5, ha="right", va="center", color=GREEN if ok else "#B91C1C")


def figure(name, panels, ncols, nrows=1, height=4.6):
    """panels: list of (title, column label, rows, chosen label)."""
    plt.rcParams["font.family"] = ["DM Sans", "DejaVu Sans"]
    xmax = max(r[3] for p in panels for r in p[2])
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, height), squeeze=False)
    best = lambda p: order(p[2])[0]
    panels = sorted(panels, key=lambda p: (p[4], not best(p)[2], -best(p)[3] if best(p)[2] else best(p)[1]))
    flat = [axes[r][c] for r in range(nrows) for c in range(ncols)]
    for ax in flat:
        ax.axis("off")
    for ax, p in zip(flat, panels):
        panel(ax, p[0], p[1], p[2], p[3], xmax)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02, wspace=0.10, hspace=0.08)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)


def sys_label(s, keep):
    """'NP, every 14 d, all history, m 500, audit 10 %' -> the parts in keep, written out."""
    p = [x.strip() for x in s.split(",")]
    names = {"train once": "train once", "every 7 d": "every 7 days", "every 14 d": "every 14 days",
             "all history": "all history", "last 28 d": "last 28 days"}
    d = {"rule": p[0], "interval": names[p[1]], "window": names[p[2]], "m": p[3].replace("m ", ""), "audit": p[4]}
    return d, tuple(d[k] for k in keep)


def main():
    T = read_tables()

    # round 1: experiment 1, grouped by threshold rule and threshold-set size
    groups = {}
    for s, mi, ok, rel in T["P4-1"]:
        d, lab = sys_label(s, ["interval", "window", "audit"])
        rule = "Neyman–Pearson threshold" if d["rule"] == "NP" else "Plain 1 % quantile threshold"
        groups.setdefault(f"{rule}, threshold set m = {d['m']}", []).append((lab, mi, ok, rel))
    col = ["retraining interval", "training window", "audit share"]
    figure("round_1_system.png", [(g, col, r, ("every 14 days", "all history", "audit 10 %") if g.startswith("Neyman") and g.endswith("500") else None, 0)
                                  for g, r in groups.items()], ncols=2, nrows=2, height=5.2)

    # round 2: experiment 4, grouped by features per split
    groups = {}
    for s, mi, ok, rel in T["P4-4"]:
        p = [x.strip() for x in s.split(",")]
        feat = p[1].replace("max_features ", "")
        feat = {"sqrt": "sqrt (14 of 206)", "log2": "log2 (7 of 206)", "0.25": "25 % (51 of 206)"}[feat]
        samp = "1 : 1" if p[3] == "1:1" else "1 : 2"
        groups.setdefault(f"Features per split: {feat}", []).append(((p[0].replace(" trees", ""), p[2].replace("min leaf ", ""), samp), mi, ok, rel))
    col = ["trees", "min. leaf\nsize", "defects :\nfalse calls"]
    figure("round_2_forest.png", [(g, col, r, ("300", "5", "1 : 1") if "sqrt" in g else None, 0)
                                  for g, r in groups.items()], ncols=3, height=3.6)

    # rounds 3 and 4: experiments 5 and 6
    r3 = [(sys_label(s, ["interval", "window"])[1], mi, ok, rel) for s, mi, ok, rel in T["P4-5"]]
    panels = [("Experiment 5: interval and window, with the tuned forest", ["retraining interval", "training window"], r3,
               ("every 14 days", "all history"), 0)]
    groups = {}
    for s, mi, ok, rel in T["P4-6"]:
        d, lab = sys_label(s, ["interval", "audit"])
        groups.setdefault(f"Experiment 6: threshold set m = {d['m']}", []).append((lab, mi, ok, rel))
    panels += [(g, ["retraining interval", "audit share"], r, ("every 14 days", "audit 10 %") if g.endswith("= 500") else None, 1)
               for g, r in groups.items()]
    figure("round_3_4_recheck.png", panels, ncols=2, nrows=2, height=4.6)

    # round 5: experiment 7, grouped by model
    full = {"BRF": "Balanced random forest", "RF": "Random forest", "WRF": "Weighted random forest", "XGBoost": "XGBoost",
            "Neural network": "Neural network", "Logistic regression": "Logistic regression"}
    groups = {}
    for s, mi, ok, rel in T["P4-9"]:
        key = next(k for k in ["BRF", "WRF", "RF", "XGBoost", "Neural network", "Logistic regression"] if s.startswith(k))
        v = s[len(key):].strip(" ,")
        v = {"(frozen)": "confidence 95 % (frozen model)", "NP 99 %": "confidence 99 %", "300 trees, leaf 1": "300 trees, min leaf 1",
             "300 trees, leaf 5": "300 trees, min leaf 5", "": "library defaults", "64": "one hidden layer, 64 units",
             "128-64": "two hidden layers, 128 and 64 units", "C 0.1": "stronger regularisation (C = 0.1)"}.get(v, v)
        groups.setdefault(full[key], []).append(((v,), mi, ok, rel))
    # slide shows three model types (3 Dec); weighted RF, logistic regression, neural network stay in table P4-9
    groups = {g: r for g, r in groups.items() if g in ("Balanced random forest", "Random forest", "XGBoost")}
    figure("round_5_model.png", [(g, ["variant"], r, ("confidence 95 % (frozen model)",) if g.startswith("Balanced") else None, 0)
                                 for g, r in groups.items()], ncols=3, nrows=1, height=1.9)

    # rounds 6 and 7: experiments 8 and 10
    frozen = next(r for r in T["P4-9"] if "frozen" in r[0])
    sched = [("every 14 days (frozen model)",) + frozen[1:]] + [
        (s.replace("retraining: ", "").replace(" d", " days"), mi, ok, rel) for s, mi, ok, rel in T["P4-10"] if s.startswith("retraining")]
    rule = [("Neyman–Pearson (frozen model)",) + frozen[1:]] + [
        (s.replace("threshold: ", "").replace("0.5 cut", "classical 0.5 cut"), mi, ok, rel) for s, mi, ok, rel in T["P4-10"] if s.startswith("threshold") and "0.5 cut" not in s]
    feats = [(s.split(" by ")[0].replace(", 206 inputs (frozen)", " (frozen model)").replace("top", "top") +
              (" features" if s.startswith("top") else ""), mi, ok, rel) for s, mi, ok, rel in T["P4-12"] if "overlaps" not in s]
    sched, rule, feats = ([((a,), b, c, d) for a, b, c, d in x] for x in (sched, rule, feats))
    figure("round_6_7_checks.png", [
        ("Experiment 8: retraining schedule", ["schedule"], sched, ("every 14 days (frozen model)",), 0),
        ("Experiment 8: threshold rule", ["rule"], rule, ("Neyman–Pearson (frozen model)",), 1),
        ("Experiment 10: feature set", ["features used"], feats, ("all 75 features (frozen model)",), 2)], ncols=3, height=2.6)


if __name__ == "__main__":
    main()
