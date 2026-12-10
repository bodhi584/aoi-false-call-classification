"""P5 figures: final test of the frozen model, how the threshold changes, where the misses come from, baselines.

Inputs:  results/p5_final_test.json, results/p5_analysis.json, results/p5_daily.json, results/p5_spc_*.json,
         results/p5_board_test.json, data/dataset.csv (P5-7 counts)
Outputs: docs/img/p5/*.png
  1_fixed_vs_changing.png      what P4 fixed for good, what changes at every retraining
  2_threshold_over_time.png    t, released % and missed % at every retraining (development + test half)
  3_threshold_set_scores.png   the lowest scores of each threshold set; t = the 2nd lowest
  4_daily_release_miss.png     released % and missed % per production day (test half)
  5_vs_ref7.png                frozen model vs [7] per slice of the test half
  6_baselines.png              frozen model vs baselines on the test half (declared comparison after the test)
  7_misses_by_component.png    which component codes the missed true defects belong to
  8_confusion.png              confusion counts on the whole test half
  9_hourly_critical_days.png   true defects and misses per hour on the days with the most misses
  10_hourly_overview.png       every production hour: operator workload, release share, true defects and misses
  11_spc_per_board.png         c chart, one point per inspected board (test half, seed 0): day 119, zoom, ordinary period
  12_spc_variants.png          missed / worst period / released: model alone, 10-minute SPC, board rule, per-board SPC
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

R, P = Path("results"), Path("docs/img/p5")
BLUE, ORANGE, RED, GREY, INK, INK2, LIGHT = "#257de0", "#f47230", "#dc3c3d", "#b0b0b0", "#191919", "#666666", "#9dc8f7"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
RETRAIN_TEST = (84, 98, 112, 126)


def j(name):
    return json.loads((R / name).read_text())


def save(fig, name):
    P.mkdir(parents=True, exist_ok=True)
    fig.savefig(P / name, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("wrote", P / name)


def title(fig, text):
    fig.suptitle(text, x=0.06, ha="left", fontsize=14, fontweight="bold", color=INK)


def grid(a):
    a.grid(axis="y", color="#eeeeee")


# ---------------------------------------------------------------- 1
def fixed_vs_changing():
    w = j("p5_final_test.json")["runs"]
    t = [np.mean([r["windows"][i]["t"] for r in w]) for i in range(4)]
    rel = [np.mean([100 * r["windows"][i]["released"] / r["windows"][i]["fc"] for r in w]) for i in range(4)]
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")

    def box(x, color, fill, head, lines):
        ax.add_patch(FancyBboxPatch((x, 0.5), 4.6, 4.5, boxstyle="round,pad=0.02,rounding_size=0.12", ec=color, fc=fill, lw=2))
        ax.text(x + 0.2, 4.65, head, fontsize=13, fontweight="bold", color=color, va="top")
        for i, line in enumerate(lines):
            ax.text(x + 0.25, 4.05 - 0.42 * i, line, fontsize=10.5, color=INK, va="top")
    box(0.2, BLUE, "#eef5fd", "FIXED  (chosen once in P4)",
        ["• model: balanced random forest", "• 300 trees, sqrt features, min leaf 5, 1:1",
         "• retrain every 14 days, all history", "• threshold set = latest m = 500 true defects",
         "• rule: t = k-th lowest score, k = 2", "   (Neyman–Pearson, α = 1 %, 95 % confidence)",
         "• audit 10 % of released joints", "• decision: release if score < t"])
    box(6.2, ORANGE, "#fef1ea", "CHANGES every 14 days (automatic)",
        ["• training data: + 14 days of new labels", "• the trained forest (new trees)",
         "• which 500 true defects form the threshold set", "• their scores under the new forest",
         "• threshold t = 2nd-lowest of those scores", "   test half: " + " → ".join(f"{x:.3f}" for x in t),
         "• so the released share changes too", "   test half: " + " → ".join(f"{x:.0f} %" for x in rel)])
    ax.annotate("", xy=(6.15, 2.75), xytext=(4.85, 2.75), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=INK2))
    ax.text(5.5, 3.05, "applied to\nnew data", ha="center", fontsize=9.5, color=INK2)
    ax.text(0.2, 5.35, "The rule is fixed; the number it produces is recomputed at every retraining",
            fontsize=14, fontweight="bold", color=INK)
    ax.text(5.5, 0.15, "Test-half numbers: mean of 5 seeds, frozen model, run once (P5).", ha="center", fontsize=8.5, color=INK2)
    save(fig, "1_fixed_vs_changing.png")


# ---------------------------------------------------------------- 2
def threshold_over_time():
    a = j("p5_analysis.json")["frozen"]
    rows = []
    for half in ("dev", "test"):
        for s, r in enumerate(a[half]):
            ws = [w for w in r["windows"] if half == "test" or w["T"] < 82]   # dev window 82 holds 2 days only
            for i, w in enumerate(ws):
                rows.append((s, half, i, w["T"], w["t"], w["td"], 100 * w["missed"] / max(w["td"], 1), 100 * w["released"] / w["fc"]))
    Ts = sorted({r[3] for r in rows}); pos = {T: i + (0.6 if T >= 84 else 0) for i, T in enumerate(Ts)}
    td = {r[3]: r[5] for r in rows}
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True, gridspec_kw={"hspace": 0.38})
    specs = [(4, "1  Threshold t = 2nd-lowest score of the latest 500 true defects", "{:.3f}"),
             (7, "2  False calls released in the next 14 days (%)", "{:.0f}"),
             (6, "3  True defects missed in the next 14 days (%)", "{:.1f}")]
    for a_, (k, head, fmt) in zip(ax, specs):
        a_.set_title(head, loc="left", fontsize=11, color=INK, fontweight="bold"); grid(a_)
        a_.axvspan(pos[84] - 0.5, pos[Ts[-1]] + 0.5, color="#f4f4f4", zorder=0)
        for s in range(5):
            pts = sorted((pos[r[3]], r[k]) for r in rows if r[0] == s)
            a_.plot(*zip(*pts), color=GREY, lw=1, marker="o", ms=3, zorder=2)
        x = [pos[T] for T in Ts]; m = [np.mean([r[k] for r in rows if r[3] == T]) for T in Ts]
        a_.plot(x, m, color=BLUE, lw=2, marker="o", ms=7, zorder=3, markeredgecolor="white", markeredgewidth=1.5)
        for xi, v in zip(x, m):
            a_.annotate(fmt.format(v), (xi, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color=INK)
    small = [pos[T] for T in Ts if td[T] < 299]
    ms = [np.mean([r[6] for r in rows if r[3] == T]) for T in Ts if td[T] < 299]
    ax[2].scatter(small, ms, s=60, facecolor="white", edgecolor=BLUE, lw=1.5, zorder=4)
    ax[2].text(-0.3, 3.0, "hollow = window with < 299 true defects: 1 % not measurable alone;\n"
               "pooled with the next window into one period (P4 rule)", fontsize=8, color=INK2)
    ax[2].axhline(1, color=RED, lw=1.5, ls="--"); ax[2].text(pos[Ts[-1]] + 0.55, 1.15, "1 % limit", color=RED, fontsize=9)
    ax[2].annotate("burst day 119\n(696 true defects)", (pos[112], np.mean([r[6] for r in rows if r[3] == 112])),
                   xytext=(pos[112] + 0.5, 3.3), fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2))
    ax[0].set_ylim(0, 0.115); ax[2].set_ylim(-0.15, 4.4)
    ax[0].text(np.mean([pos[T] for T in Ts if T < 84]), 0.107, "development half (P4)", ha="center", color=INK2, fontsize=9)
    ax[0].text(np.mean([pos[T] for T in Ts if T >= 84]), 0.107, "test half (P5, run once)", ha="center", color=INK2, fontsize=9)
    ax[2].set_xticks([pos[T] for T in Ts], [f"day {T}\n{td[T]} TD" for T in Ts], fontsize=8.5)
    ax[2].set_xlabel("retraining day (calendar) · true defects (TD) in the following 14-day window", fontsize=9)
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=2, marker="o", label="mean of 5 seeds"),
                        plt.Line2D([], [], color=GREY, lw=1, marker="o", ms=3, label="single seed")],
               loc="upper right", frameon=False, ncol=2, fontsize=9)
    title(fig, "Same rule, new number every 14 days")
    save(fig, "2_threshold_over_time.png")


# ---------------------------------------------------------------- 3
def threshold_set_scores():
    a = j("p5_analysis.json")["frozen"]
    sets = [("dev", th) for th in a["dev"][0]["thresholds"]] + [("test", th) for th in a["test"][0]["thresholds"]]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for i, (half, th) in enumerate(sets):
        y = len(sets) - 1 - i
        low = np.array(th["lowest10"])
        ax.scatter(low, [y] * len(low), s=28, color=GREY, zorder=2)
        ax.scatter([low[0]], [y], s=40, facecolor="white", edgecolor=INK2, zorder=3)
        ax.scatter([th["t"]], [y], s=90, color=BLUE if half == "dev" else ORANGE, zorder=4)
        ax.text(0.245, y, f"t = {th['t']:.3f}   ·   median of all 500: {th['quantiles']['0.5']:.2f}   ·   "
                f"largest code: {th['top_components'][0][0]} ({th['top_components'][0][1]})", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(sets)), [f"{'dev' if h == 'dev' else 'test'} · day {th['T']}" for h, th in sets][::-1])
    ax.set_xlim(0, 0.62); ax.set_xticks(np.arange(0, 0.25, 0.05))
    ax.axvspan(0.235, 0.62, color="white", zorder=1)
    ax.set_xlabel("score s(x) of the threshold-set true defects (10 lowest of 500 shown; the other 490 lie further right)")
    grid(ax); ax.grid(axis="x", color="#eeeeee")
    ax.legend(handles=[plt.Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, label="lowest score (k = 1)"),
                       plt.Line2D([], [], ls="", marker="o", color=BLUE, ms=9, label="t = 2nd lowest (k = 2), development"),
                       plt.Line2D([], [], ls="", marker="o", color=ORANGE, ms=9, label="t = 2nd lowest (k = 2), test"),
                       plt.Line2D([], [], ls="", marker="o", color=GREY, label="next lowest scores")],
              loc="upper center", frameon=False, fontsize=8.5, ncol=4, bbox_to_anchor=(0.5, -0.13))
    title(fig, "At every retraining: score the latest 500 true defects, take the 2nd lowest as t (seed 0)")
    save(fig, "3_threshold_set_scores.png")


# ---------------------------------------------------------------- 4
def daily():
    d = j("p5_daily.json"); days = np.array(d["days"])
    A = lambda k: np.array([r[k] for r in d["runs"]], float)  # noqa: E731
    td, mi, fc, re = A("td"), A("missed"), A("fc"), A("released")
    rel = 100 * re / np.maximum(fc, 1); mis = np.where(td > 0, 100 * mi / np.maximum(td, 1), np.nan)
    fig, ax = plt.subplots(3, 1, figsize=(12, 8.4), sharex=True, gridspec_kw={"hspace": 0.32, "height_ratios": [1, 1, 0.75]})
    for a_ in ax:
        grid(a_)
        for T in RETRAIN_TEST:
            a_.axvline(T - 0.5, color="#999999", lw=1, ls=":", zorder=0)

    def panel(a_, y, head):
        with np.errstate(all="ignore"):
            m = np.nanmean(y, 0); lo = np.nanmin(y, 0); hi = np.nanmax(y, 0)
        ok = ~np.isnan(m)
        a_.vlines(days[ok], lo[ok], hi[ok], color=GREY, lw=3, zorder=1)
        a_.plot(days[ok], m[ok], "o", color=BLUE, ms=5, zorder=3)
        a_.set_title(head, loc="left", fontsize=11, fontweight="bold", color=INK)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel(ax[0], rel, "False calls released per day (%)  ·  dot = mean of 5 seeds, grey bar = seed range")
        panel(ax[1], mis, "True defects missed per day (%)  ·  the 1 % limit applies to periods of ≥ 299 true defects, not to single days")
    ax[1].axhline(1, color=RED, lw=1.5, ls="--"); ax[1].text(days[-1] + 1.2, 1.4, "1 %", color=RED, fontsize=9)
    tdm, mim = td.mean(0), mi.mean(0)
    ax[2].bar(days, tdm, color=LIGHT, width=0.8, label="true defects")
    ax[2].bar(days, mim, color=RED, width=0.8, label="missed (mean of seeds)")
    ax[2].set_yscale("symlog", linthresh=10); ax[2].set_ylim(0, 1500)
    ax[2].set_title("True defects per day, and how many were missed (log scale)", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax[2].legend(frameon=False, fontsize=9, loc="upper left")
    for day, txt in ((105, "213"), (119, "696"), (126.5, "637 · 641")):
        ax[2].text(day, 800, txt, ha="center", fontsize=8, color=INK2)
    for i, T in enumerate(RETRAIN_TEST):
        ax[0].text(T - 0.3, ax[0].get_ylim()[1] * 0.95, f"retrain {i + 1}", fontsize=8, color=INK2, va="top")
    ax[2].set_xlabel("calendar day (test half; days without production have no point)")
    title(fig, "Frozen P4 model on the test half: daily release and miss rates")
    save(fig, "4_daily_release_miss.png")


# ---------------------------------------------------------------- 5
def vs_ref7():
    r = j("p5_final_test.json"); R_ = r["runs"]; ref = r["ref7_brfc2"]
    m = lambda k, i: np.mean([x["slices"][i][k] for x in R_])  # noqa: E731
    x = np.arange(5); w = 0.38
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for a_, k, rk, head in ((ax[0], "missed_pct", "missed", "True defects missed (%)  ·  lower is safer"),
                            (ax[1], "released_pct", "released", "False calls released (%)  ·  higher saves more work")):
        ours = [m(k, i) for i in range(5)]
        a_.bar(x - w / 2, ours, w, color=BLUE, label="ours (frozen model, mean of 5 seeds)")
        a_.bar(x + w / 2, ref[rk], w, color=GREY, label="[7] BRFC2 (Table IV)")
        for xi, v in zip(x, ours):
            a_.text(xi - w / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK)
        for xi, v in zip(x, ref[rk]):
            a_.text(xi + w / 2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, color=INK2)
        a_.set_xticks(x, [f"slice {i + 1}\n{R_[0]['slices'][i]['td']} TD" for i in range(5)], fontsize=9)
        a_.set_title(head, loc="left", fontsize=11, fontweight="bold", color=INK); grid(a_)
    ax[0].axhline(1, color=RED, ls="--", lw=1.5); ax[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    title(fig, "Test half, the five slices of [7]: 4–14× fewer missed defects, about half the release")
    fig.subplots_adjust(top=0.82)
    save(fig, "5_vs_ref7.png")


# ---------------------------------------------------------------- 6
def baselines():
    a = j("p5_analysis.json")["baselines"]
    fr = j("p5_final_test.json")["runs"]
    rows = [("frozen model\n(14 d, NP 95 %)", [p["missed_pct"] for x in fr for p in x["periods"]],
             np.mean([x["total"]["released_pct"] for x in fr]))]
    names = {"train once, NP": "train once\n(no retraining), NP", "14 d, plain 1 % quantile": "14 d, plain\n1 % quantile",
             "14 d, [7] cross-validated": "14 d, threshold\nof [7] (CV)", "14 d, 0.5 cut": "14 d,\n0.5 cut"}
    for k, lab in names.items():
        if k in a and len(a[k]) == 5:
            rows.append((lab, [p["missed_pct"] for x in a[k] for p in x["periods"]], np.mean([x["released_pct"] for x in a[k]])))
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, per, rel) in zip(y, rows):
        c = BLUE if yi == y[0] else GREY
        ax[0].barh(yi, max(per), color=c, height=0.55); ax[0].text(max(per), yi, f" {max(per):.2f}", va="center", fontsize=9)
        ax[1].barh(yi, rel, color=c, height=0.55); ax[1].text(rel, yi, f" {rel:.1f}", va="center", fontsize=9)
    ax[0].axvline(1, color=RED, ls="--", lw=1.5)
    ax[0].set_yticks(y, [r[0] for r in rows], fontsize=9); ax[1].set_yticks(y, [""] * len(rows))
    ax[0].set_xscale("symlog", linthresh=10); ax[0].set_xlim(0, 100)
    ax[0].set_title("Worst period: true defects missed (%)", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax[1].set_title("False calls released (%)", loc="left", fontsize=11, fontweight="bold", color=INK)
    for a_ in ax:
        a_.grid(axis="x", color="#eeeeee")
    title(fig, "Test half: frozen model vs baselines (same forest; compared after the test, nothing re-selected)")
    fig.subplots_adjust(top=0.84)
    save(fig, "6_baselines.png")


# ---------------------------------------------------------------- 7
def misses_by_component():
    runs = j("p5_analysis.json")["frozen"]["test"]
    cnt = defaultdict(float); by_day = defaultdict(lambda: defaultdict(float))
    for r in runs:
        for m in r["missed"]:
            cnt[m["component"]] += 1 / len(runs); by_day[m["component"]][m["day"]] += 1 / len(runs)
    top = sorted(cnt, key=lambda c: -cnt[c])[:6]
    days = sorted({d for c in top for d in by_day[c]})
    fig, ax = plt.subplots(figsize=(10, 4.6))
    left = np.zeros(len(top))
    cols = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647"]
    big = [d for d in days if sum(by_day[c][d] for c in top) >= 2]
    for i, d in enumerate(big):
        v = np.array([by_day[c][d] for c in top])
        ax.barh(range(len(top)), v, left=left, color=cols[i % len(cols)], height=0.6, label=f"day {d}",
                edgecolor="white", lw=1.5)
        left += v
    rest = np.array([cnt[c] for c in top]) - left
    ax.barh(range(len(top)), rest, left=left, color=GREY, height=0.6, label="other days", edgecolor="white", lw=1.5)
    for i, c in enumerate(top):
        ax.text(cnt[c] + 0.2, i, f"{cnt[c]:.1f}", va="center", fontsize=9, color=INK)
    import pandas as pd
    df = pd.read_csv("data/dataset.csv", usecols=["timestamp", "meta_feat1", "class"])
    dd = pd.to_datetime(df["timestamp"]).dt.normalize(); day = (dd - dd.iloc[0]).dt.days
    early = {c: int(((df["meta_feat1"].astype(str) == c) & (df["class"] == 1) & (day < 112)).sum()) for c in top}
    ax.set_yticks(range(len(top)), [f"component {c}\n{early[c]} true defects before day 112" for c in top], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("missed true defects (mean of 5 seeds), by day"); ax.grid(axis="x", color="#eeeeee")
    ax.legend(frameon=False, fontsize=8.5, ncol=4, loc="lower right")
    title(fig, "Test half: the misses fall on component codes with few earlier defects, not on the burst component 3")
    ax.text(0, -0.75, "For comparison: component 3 (497 of the 696 defects of day 119) had 125 true defects before day 112; component 15 had 433.", fontsize=8.5, color=INK2)
    save(fig, "7_misses_by_component.png")


# ---------------------------------------------------------------- 8
def confusion():
    R_ = j("p5_final_test.json")["runs"]
    tp, fn, fp, tn = (np.mean([x["total"][k] for x in R_]) for k in ("tp", "fn", "fp", "tn"))
    fig, ax = plt.subplots(figsize=(6.4, 4.4)); ax.axis("off"); ax.set_xlim(0, 3); ax.set_ylim(0, 3)
    cells = [(1, 1.5, f"{tp:,.0f}", "true defects\nsent to operator", "#e5f4e4"),
             (2, 1.5, f"{fn:,.0f}", "true defects\nreleased (missed)", "#fbebeb"),
             (1, 0.5, f"{fp:,.0f}", "false calls\nsent to operator", "#f0efec"),
             (2, 0.5, f"{tn:,.0f}", "false calls\nreleased (work saved)", "#e7f1fb")]
    for x, y, n, lab, c in cells:
        ax.add_patch(plt.Rectangle((x - 0.5, y - 0.5), 1, 1, fc=c, ec="white", lw=3))
        ax.text(x, y + 0.12, n, ha="center", fontsize=15, fontweight="bold", color=INK)
        ax.text(x, y - 0.22, lab, ha="center", fontsize=8.5, color=INK2)
    ax.text(1, 2.15, "sent to operator", ha="center", fontsize=10, color=INK)
    ax.text(2, 2.15, "released", ha="center", fontsize=10, color=INK)
    ax.text(0.45, 1.5, "true defect", ha="right", va="center", fontsize=10, color=INK)
    ax.text(0.45, 0.5, "false call", ha="right", va="center", fontsize=10, color=INK)
    ax.text(0.05, 2.75, f"Whole test half, mean of 5 seeds:  recall {tp / (tp + fn):.3f} · missed {100 * fn / (tp + fn):.2f} % · "
            f"released {100 * tn / (tn + fp):.1f} %", fontsize=9.5, color=INK)
    save(fig, "8_confusion.png")



# ---------------------------------------------------------------- 9
def hourly(days=(116, 119, 126, 127)):
    d = j("p5_daily.json"); H = d["hours"]
    h = lambda k: np.array([r["hourly"][k] for r in d["runs"]], float)  # noqa: E731
    td, mi, fc, re = h("td"), h("missed"), h("fc"), h("released")
    fig, ax = plt.subplots(len(days), 1, figsize=(11, 2.3 * len(days)), sharex=True, gridspec_kw={"hspace": 0.55})
    for a_, D in zip(ax, days):
        idx = [i for i, (dd, _) in enumerate(H) if dd == D]
        hr = np.array([H[i][1] for i in idx])
        t_, m_ = td[0, idx], mi[:, idx].mean(0)
        a_.bar(hr - 0.2, t_, 0.4, color=LIGHT, label="true defects")
        a_.bar(hr + 0.2, m_, 0.4, color=RED, label="missed (mean of seeds)")
        a_.set_yscale("symlog", linthresh=10); a_.set_ylim(0, 2000); grid(a_)
        for x, v, n in zip(hr, m_, t_):
            if v >= 1:
                a_.text(x + 0.2, v * 1.25 + 0.3, f"{v:.1f} of {int(n)}", ha="center", fontsize=8, color=RED)
        a_.set_title(f"day {D}: {int(td[0, idx].sum())} true defects, {mi[:, idx].mean(0).sum():.1f} missed (mean of seeds), "
                     f"{100 * re[:, idx].mean(0).sum() / fc[0, idx].sum():.0f} % of false calls released",
                     loc="left", fontsize=9.5, color=INK)
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper right", ncol=2)
    ax[-1].set_xticks(range(24)); ax[-1].set_xlabel("hour of the day")
    title(fig, "Inside the critical days: the misses come in single hours")
    fig.subplots_adjust(top=0.9)
    save(fig, "9_hourly_critical_days.png")


# ---------------------------------------------------------------- 10
def hourly_overview():
    d = j("p5_daily.json"); H = np.array(d["hours"])
    h = lambda k: np.array([r["hourly"][k] for r in d["runs"]], float)  # noqa: E731
    td, mi, fc, re = h("td"), h("missed"), h("fc"), h("released")
    x = H[:, 0] + H[:, 1] / 24                     # calendar day + hour as a fraction
    calls = fc[0] + td[0]; sent = calls - re.mean(0)
    rel = 100 * re.mean(0) / np.maximum(fc[0], 1)
    fig, ax = plt.subplots(3, 1, figsize=(13, 8.4), sharex=True, gridspec_kw={"hspace": 0.32})
    for a_ in ax:
        grid(a_)
        for T in RETRAIN_TEST:
            a_.axvline(T, color="#999999", lw=1, ls=":", zorder=0)
    ax[0].bar(x, calls, width=1 / 24, color=LIGHT, label="AOI calls")
    ax[0].bar(x, sent, width=1 / 24, color=BLUE, label="still sent to the operator")
    ax[0].set_title("Operator workload per hour: AOI calls and what is still checked by hand", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax[0].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax[1].scatter(x, rel, s=8, color=BLUE)
    ax[1].set_title("False calls released per hour (%), mean of 5 seeds", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax[2].bar(x, td[0], width=1 / 24, color=LIGHT, label="true defects")
    ax[2].bar(x, mi.mean(0), width=1 / 24 * 1.6, color=RED, label="missed (mean of seeds)")
    ax[2].set_yscale("symlog", linthresh=10); ax[2].set_ylim(0, 1500)
    ax[2].set_title("True defects and misses per hour (log scale)", loc="left", fontsize=11, fontweight="bold", color=INK)
    ax[2].legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    for i in np.argsort(-mi.mean(0))[:3]:
        ax[2].annotate(f"day {H[i, 0]} {H[i, 1]:02d}:00\n{mi[:, i].mean():.1f} of {int(td[0, i])} missed", (x[i], mi[:, i].mean()),
                       xytext=(0, 26), textcoords="offset points", ha="center", fontsize=8, color=RED,
                       arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
    ax[2].set_xlabel("calendar day (each bar = one production hour; dotted = retraining)")
    n_miss = int((mi.max(0) > 0).sum())
    title(fig, f"Test half hour by hour: {len(H)} production hours, misses in {n_miss} of them")
    save(fig, "10_hourly_overview.png")


# ---------------------------------------------------------------- 11
def spc_per_board():
    """c chart in the usual shop-floor form: samples in order, points joined, CL / UCL / LCL from Phase I."""
    d = j("p5_spc_sample_test.json"); ch = d["settings"][1]["runs"][0]["chart"]; ph = d["phase1"]
    full = np.zeros(ch["boards"]); full[ch["board_pos"]] = ch["count"]
    day = np.array(ch["day"]); bp = np.array(ch["board_pos"])
    c, ucl = ph["centre"], ph["c-chart"]; lcl = max(0.0, c - 3 * np.sqrt(c))
    d119 = bp[day == 119]
    wins = [("A  Day 119 (burst day), all inspected boards of the day", d119.min() - 20, d119.max() + 20),
            ("B  Zoom: 120 consecutive boards at the start of the burst", d119.min() + 20, d119.min() + 140),
            ("C  For comparison: 120 consecutive boards of an ordinary period", 6000, 6120)]
    fig, ax = plt.subplots(3, 1, figsize=(13, 10.5), gridspec_kw={"hspace": 0.5})
    CAP = 10                                   # y axis cut at 10 so that CL / UCL / LCL stay readable
    for a_, (ttl, lo, hi) in zip(ax, wins):
        x = np.arange(lo, hi); v_true = full[lo:hi]; out = v_true > ucl
        big = v_true > CAP; v = np.minimum(v_true, CAP + 0.6)
        a_.plot(x, v, color=BLUE, lw=0.9, zorder=2)
        a_.scatter(x[~out], v[~out], s=10 if hi - lo > 300 else 18, color=BLUE, zorder=3)
        a_.scatter(x[out & ~big], v[out & ~big], s=22 if hi - lo > 300 else 34, color=RED, zorder=4, marker="o",
                   label="out of control (rule 1: point above UCL) \u2192 whole board to the operator")
        if big.any():
            a_.scatter(x[big], v[big], s=40, color=RED, zorder=4, marker="^", label=f"off scale (> {CAP}), value written")
            last = -1e9
            for xx, vv in zip(x[big], v_true[big]):
                if xx - last >= (hi - lo) / 60:
                    a_.text(xx, CAP + 1.1, f"{vv:.0f}", ha="center", fontsize=7.5, color=RED); last = xx
        for yv, lab, col, ls, va in [(ucl, f"UCL = {ucl:.2f}", RED, "--", "center"),
                                     (c, f"CL = c\u0304 = {c:.3f}", "#2e7d32", "-", "bottom"),
                                     (lcl, f"LCL = {lcl:.0f}", RED, "--", "top")]:
            a_.axhline(yv, color=col, lw=1.2, ls=ls, zorder=1)
            a_.text(1.005, yv, lab, transform=a_.get_yaxis_transform(), va=va, fontsize=8.5, color=col)
        top = CAP + 2 if big.any() else max(v.max(), 2) * 1.15
        a_.set_ylim(-0.04 * top, top); a_.set_xlim(lo - 0.5, hi - 0.5)
        a_.set_ylabel("c = confirmed true\ndefects per board"); grid(a_)
        n_out = int(out.sum())
        a_.set_title(f"{ttl}: {hi - lo} samples, {n_out} out of control, largest {v_true.max():.0f}", loc="left", fontsize=10.5,
                     fontweight="bold", color=INK)
    ax[0].legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.36, 1.0))
    ax[-1].set_xlabel("sample number (one sample = one inspected board, in inspection order; test half = Phase II)")
    title(fig, "c chart, Phase II (test half, seed 0): confirmed true defects per inspected board")
    fig.text(0.06, 0.005, f"Phase I = development days before 40: {ph['boards']:,} boards, c\u0304 = {c:.3f}; "
             "UCL = c\u0304 + 3\u221ac\u0304, LCL = max(0, c\u0304 \u2212 3\u221ac\u0304). Limits frozen before Phase II. "
             "Reaction plan: on an out-of-control point the whole board goes to the operator (containment).",
             fontsize=8.5, color=INK2)
    fig.subplots_adjust(top=0.92, bottom=0.07)
    save(fig, "11_spc_per_board.png")


# ---------------------------------------------------------------- 12
def spc_variants():
    t10, bo, sp = j("p5_spc_test.json"), j("p5_board_test.json"), j("p5_spc_sample_test.json")
    rows = [("frozen model alone", t10["settings"][0]), ("SPC, one point per 10 min", t10["settings"][1]),
            ("board rule, k = 3", bo["settings"][1]), ("SPC, one point per board", sp["settings"][1])]
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"wspace": 0.6})
    for a_, key, lab in [(ax[0], "missed", "true defects missed, % (whole test half)"),
                         (ax[1], "worst_missed", "worst period, missed % (target \u2264 1 %)"),
                         (ax[2], "released", "false calls released, %")]:
        v = [r[1][key] for r in rows]; y_ = np.arange(len(rows))[::-1]
        a_.barh(y_, v, color=[GREY, LIGHT, BLUE, BLUE], height=0.6)
        for yy, vv in zip(y_, v):
            a_.text(vv, yy, f" {vv:.2f}", va="center", fontsize=9, color=INK)
        a_.set_yticks(y_); a_.set_yticklabels([r[0] for r in rows] if a_ is ax[0] else [])
        if key == "worst_missed":
            a_.axvline(1, color=RED, lw=1, ls="--")
        a_.set_title(lab, loc="left", fontsize=9.5, color=INK); a_.set_xlim(0, max(v) * 1.3); a_.grid(axis="x", color="#eeeeee"); a_.set_axisbelow(True)
    title(fig, "Test half, each rule fixed on the development half and run once (mean / worst of 5 seeds)")
    fig.subplots_adjust(top=0.78)
    save(fig, "12_spc_variants.png")


if __name__ == "__main__":
    fixed_vs_changing(); threshold_over_time(); threshold_set_scores(); daily(); vs_ref7(); misses_by_component(); confusion()
    baselines(); hourly(); hourly_overview(); spc_per_board(); spc_variants()
