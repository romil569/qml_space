"""The final results table and three charts, drawn only from the saved result files."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .arch import RESULTS

INK, SOFT, BLUE, ORANGE, AQUA = "#191919", "#666666", "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False})
A = json.load((RESULTS / "ablation.json").open()); S = A["scores"]
KIND = lambda k: "Classical" if "XGB" in k or "twin" in k else "Rule" if "Rule" in k else "Quantum"
COLOR = {"Quantum": BLUE, "Classical": ORANGE, "Rule": AQUA}
NAME = {"Rule": "Latest-risk rule", "V0": "V0 original circuit", "V1": "V1 + residual (kept)", "V2": "V2 + temporal", "V3": "V3 + re-uploading", "V4": "V4 + uncertainty", "Full stack V1+V2+V3+V4": "All modules together", "V1 twin": "V1 classical twin"}


def save(fig, name, note):
    fig.text(.01, .012, note, fontsize=8.5, color=SOFT); fig.savefig(RESULTS / f"{name}.png", dpi=170, facecolor="white"); plt.close(fig)


def f2_chart():
    ks = ["XGBoost, all features", "XGBoost, 8 features", "Rule", "V1", "V3", "V4", "V2", "V1 twin", "Full stack V1+V2+V3+V4", "V0"]; ks = sorted(ks, key=lambda k: S[k]["f2"][0])
    fig, ax = plt.subplots(figsize=(9, 5.4))
    for i, k in enumerate(ks):
        lo, hi = S[k]["f2_interval"]; c = COLOR[KIND(k)]
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round"); ax.plot(S[k]["f2"][0], i, "o", ms=9, color=c, mec="white", mew=1.5); ax.text(.572, i, f"{S[k]['f2'][0]:.3f}", va="center", ha="right")
    ax.set_yticks(range(len(ks)), [NAME.get(k, k) for k in ks]); ax.set_xlim(.29, .575); ax.set_xlabel("F2 score (higher is better)"); ax.grid(axis="x", color="#eeeeee"); ax.set_axisbelow(True); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=k) for k, c in COLOR.items()], frameon=False, loc="lower right", bbox_to_anchor=(.93, .0))
    ax.set_title("XGBoost has the best F2 (0.466); no quantum version reaches it", loc="left", fontweight="bold", x=-.32)
    fig.subplots_adjust(left=.255, right=.98, top=.92, bottom=.15); save(fig, "chart1_f2", "Bars: 95% intervals from resampling events. 10 seeds, 8,293 training events, 66 risky. Judge a pair by the interval of its difference, not by overlap.")


def twin_chart():
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for i, v in enumerate(("V0", "V1", "V2", "V3", "V4")):
        for dx, k, c in ((-.09, v, BLUE), (.09, v + " twin", ORANGE)):
            m, (lo, hi) = S[k]["f2"][0], S[k]["f2_interval"]; ax.plot([i + dx] * 2, [lo, hi], color=c, lw=2, solid_capstyle="round"); ax.plot(i + dx, m, "o", ms=9, color=c, mec="white", mew=1.5)
            ax.text(i + dx + (-.05 if dx < 0 else .05), m, f"{m:.3f}", ha="right" if dx < 0 else "left", va="center", fontsize=10)
        g = A["versus"][v][v + " twin"]; ax.text(i, .275, f"difference {g['gain']:+.3f}\n[{g['interval'][0]:+.3f}, {g['interval'][1]:+.3f}]", ha="center", fontsize=9, color=SOFT)
    ax.set_xticks(range(5), ["V0 original", "V1 + residual", "V2 + temporal", "V3 + re-uploading", "V4 + uncertainty"]); ax.tick_params(length=0); ax.set_ylim(.26, .53); ax.set_xlim(-.5, 4.5); ax.set_ylabel("F2 score"); ax.grid(axis="y", color="#eeeeee"); ax.set_axisbelow(True)
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=2, label=k) for k, c in (("Quantum version", BLUE), ("Classical twin, similar size", ORANGE))], frameon=False, ncol=2, loc="upper right")
    ax.set_title("Every quantum version ties its classical twin", loc="left", fontweight="bold")
    fig.subplots_adjust(left=.08, right=.98, top=.92, bottom=.14); save(fig, "chart2_twins", "95% intervals from resampling events, 10 seeds. Each difference interval includes zero, so no gain can be credited to the quantum part.")


def catch_chart():
    fig, ax = plt.subplots(figsize=(9, 5.4))
    spots = {"Rule": (0, 12, "center"), "XGBoost, all features": (0, 12, "center"), "XGBoost, 8 features": (10, -4, "left"), "V0": (0, -19, "center"), "V1": (0, 12, "center"), "V1 twin": (10, -14, "left"), "V2": (0, -19, "center"), "V3": (0, 12, "center"), "V4": (12, 1, "left"), "Full stack V1+V2+V3+V4": (0, -19, "center")}
    for k, (dx, dy, ha) in spots.items():
        x, y = S[k]["fp"][0], S[k]["tp"][0]; ax.plot(x, y, "o", ms=11, color=COLOR[KIND(k)], mec="white", mew=1.5); ax.annotate(NAME.get(k, k), (x, y), (dx, dy), textcoords="offset points", ha=ha, fontsize=10)
    ax.set_xlim(135, 280); ax.set_ylim(32, 50); ax.set_xlabel("False alarms per run (fewer is better)"); ax.set_ylabel("Risky events caught, out of 66"); ax.grid(color="#eeeeee"); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.legend(handles=[plt.Line2D([], [], color=c, marker="o", lw=0, ms=9, label=k) for k, c in COLOR.items()], frameon=False, loc="lower right")
    ax.set_title("XGBoost catches about as many risky events with far fewer false alarms", loc="left", fontweight="bold")
    fig.subplots_adjust(left=.08, right=.98, top=.92, bottom=.15); save(fig, "chart3_caught_vs_false_alarms", "Average of 10 seeds on 8,293 training events. Axes do not start at zero.")


def main():
    f2_chart(); twin_chart(); catch_chart(); n = A["events"]
    rows = ["| Model | F2 (95% interval) | Recall | Precision | PR-AUC | Caught of 66 | False alarms | Accuracy |", "|---|---|---|---|---|---|---|---|", f"| Always safe | 0 | 0 | none | {66/n:.3f} | 0 | 0 | {1-66/n:.2%} |"]
    for k in sorted(S, key=lambda k: -S[k]["f2"][0]):
        s = S[k]; f = lambda m: f"{s[m][0]:.3f} ± {s[m][1]:.3f}"
        rows.append(f"| {NAME.get(k, k)} | {f('f2')} ({s['f2_interval'][0]:.3f} to {s['f2_interval'][1]:.3f}) | {f('recall')} | {f('precision')} | {f('pr_auc')} | {s['tp'][0]:.1f} | {s['fp'][0]:.1f} | {1-(s['fp'][0]+s['fn'][0])/n:.2%} |")
    (RESULTS / "final_table.md").write_text("\n".join(rows) + "\n"); print("\n".join(rows))


if __name__ == "__main__":
    main()
