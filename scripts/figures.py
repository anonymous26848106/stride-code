"""Figures of the covered shares and of the case-study intervals, from the tables in results/ (needs matplotlib)."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import folders
from stride.experiments import SIZES

DAMAGE = (("none", "No damage", "#4B5563", "o"), ("extra", "Extra", "#2B6CB0", "s"), ("missing", "Missing", "#C05621", "D"),
          ("reversed", "Reversed", "#6B46C1", "^"))
PLUGIN, STRIDE = "#C05621", "#2B6CB0"
LABEL = {"gdp": "GDP", "policy_rate": "policy rate", "price": "price level", "return": "return"}
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 9,
         "axes.spines.top": False, "axes.spines.right": False}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"CreationDate": None})
    print("wrote", path)


def covered(results):
    rows = {(int(r["p"]), int(r["T"]), r["damage"]): r for r in read(results / "main_test.csv")}
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 4.1), sharey="row", sharex="col",
                             gridspec_kw={"width_ratios": [5, 4, 3], "height_ratios": [1.25, 1], "wspace": 0.06, "hspace": 0.1})
    for (p, sizes), (top, bottom) in zip(SIZES.items(), axes.T):
        for i, T in enumerate(sizes):
            if rows[p, T, "none"]["factor"] == "abstain":
                for ax in (top, bottom):
                    ax.axvspan(i - 0.45, i + 0.45, color="#F1F1F1", lw=0)
                top.text(i, 0.885, "abstains", rotation=90, ha="center", va="center", color="#666666")
                continue
            for j, (kind, _, color, marker) in enumerate(DAMAGE):
                r, x = rows[p, T, kind], i + (j - 1.5) * 0.19
                top.plot([x, x], [float(r["lower"]), float(r["upper"])], color=color, lw=1.3)
                top.plot(x, float(r["share"]), marker, color=color, ms=4.4)
                bottom.plot(x, float(r["share_uncalibrated"]), marker, mfc="white", mec=color, ms=4.4, mew=1.1)
        top.axhline(0.9, color="#111111", lw=0.8, ls="--")
        top.set_title(f"Lag order {p}", fontsize=9)
        bottom.set_xticks(range(len(sizes)), sizes)
        bottom.set_xlim(-0.55, len(sizes) - 0.45)
        bottom.set_xlabel("Sample size $T$")
    axes[0, 0].set(ylim=(0.8, 0.97), ylabel="Calibrated")
    axes[1, 0].set(ylim=(0.15, 0.7), ylabel="Uncalibrated ($c=1$)")
    fig.supylabel("Covered share of test topologies", fontsize=9, x=0.005)
    handles = [plt.Line2D([], [], color=c, marker=m, ls="", ms=4.5, label=name) for _, name, c, m in DAMAGE]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=8, handletextpad=0.1)
    fig.subplots_adjust(left=0.115, right=0.995, top=0.94, bottom=0.19)
    save(fig, results / "figures" / "covered.pdf")


def case(results):
    rows = {(r["method"], r["stated"], r["cause"], r["effect"]): r for r in read(results / "panel_observed.csv")}
    value = lambda r, *keys: [float(r[k]) for k in keys]  # noqa: E731
    pairs = sorted({key[2:] for key in rows}, key=lambda q: value(rows["plugin", "none", *q], "estimate"))
    fig, axes = plt.subplots(2, 1, figsize=(6.9, 4.5), sharex=True, sharey=True, gridspec_kw={"hspace": 0.16})
    for ax, stated, title in zip(axes, ("none", "4 missing"), ("(a) STRIDE with no stated damage", "(b) STRIDE with 4 stated missing edges")):
        for i, q in enumerate(pairs):
            a, b = rows["plugin", "none", *q], rows["stride", stated, *q]
            bold = a["excludes_zero"] == "True"
            ax.plot([i - 0.17] * 2, value(a, "lower", "upper"), color=PLUGIN, lw=2.4 if bold else 1.3, solid_capstyle="butt")
            ax.plot(i - 0.17, *value(a, "estimate"), "s", color=PLUGIN, ms=3.6 if bold else 2.4)
            ax.plot([i + 0.17] * 2, value(b, "lower", "upper"), color=STRIDE, lw=1.5, solid_capstyle="butt")
            ax.plot(i + 0.17, *value(b, "estimate"), "o", color=STRIDE, ms=2.6)
        ax.axhline(0, color="#111111", lw=0.8, ls="--")
        ax.set_title(title, fontsize=9, loc="left", pad=3)
        ax.set_xlim(-0.8, len(pairs) - 0.2)
        ax.set_xticks([])
    labels = [(i, q) for i, q in enumerate(pairs) if rows["plugin", "none", *q]["excludes_zero"] == "True"]
    for n, (i, q) in enumerate(labels):
        left = i < len(pairs) / 2
        end = value(rows["plugin", "none", *q], "lower" if left else "upper")[0]
        x, y = (i + (1.5 if n == 0 else 12), -8.6) if left else (i - 7, 8.6 if n == len(labels) - 2 else 12.0)
        axes[0].annotate(rf"{LABEL[q[0]]} $\rightarrow$ {LABEL[q[1]]}", (i - 0.17, end), xytext=(x, y), fontsize=7.5, color=PLUGIN,
                         ha="left" if left else "right", va="center", arrowprops={"arrowstyle": "-", "color": PLUGIN, "lw": 0.6})
    axes[1].set_xlabel("42 ordered pairs of observed variables, sorted by the plug-in estimate")
    fig.supylabel("Cumulative effect (standard deviations)", fontsize=9, x=0.012)
    handles = [plt.Line2D([], [], color=PLUGIN, marker="s", ms=3.6, lw=1.3, label="RB plug-in (thick: excludes zero)"),
               plt.Line2D([], [], color=STRIDE, marker="o", ms=3, lw=1.5, label="STRIDE")]
    fig.legend(handles=handles, ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=8)
    fig.subplots_adjust(left=0.085, right=0.995, top=0.95, bottom=0.115)
    save(fig, results / "figures" / "case.pdf")


def main():
    a = folders(__doc__).parse_args()
    plt.rcParams.update(STYLE)
    covered(a.results)
    case(a.results)


if __name__ == "__main__":
    main()
