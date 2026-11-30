"""Charts for the report, from results/*.csv  ->  docs/figures/*.png"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES, OUT = ROOT / "results", ROOT / "docs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
# categorical palette, fixed order (validated default palette, light mode)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def grouped_barh(ax, labels, series, names, log=False, fmt="{:.2g}", value_labels=True):
    n = len(series)
    h = 0.8 / n
    for i, (vals, name) in enumerate(zip(series, names)):
        ys = [j - ((n - 1) / 2 - i) * h for j in range(len(labels))]
        ax.barh(ys, vals, height=h * 0.9, color=C[i], label=name, edgecolor="white", linewidth=1)
        if value_labels:
            for y, v in zip(ys, vals):
                txt = f"{v:,.0f}" if v >= 100 else fmt.format(v)
                ax.text(v * (1.08 if log else 1.01), y, txt, va="center",
                        fontsize=7, color=MUTED)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
    ax.grid(axis="y", visible=False)


def fig_workload():
    b = pd.read_csv(RES / "baseline_workload.csv")
    f = pd.read_csv(RES / "final_workload.csv")
    labels = [f"{q}  {t}" for q, t in zip(b["query"], b["title"])]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    grouped_barh(ax, labels, [b["median_ms"], f["median_ms"]], ["Baseline (PK/UNIQUE only)", "Final design"],
                 log=True, fmt="{:.3g}")
    ax.set_xlabel("Median latency, ms (log scale)")
    ax.set_title("Whole workload: baseline vs final physical design", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    ax.set_xlim(right=ax.get_xlim()[1] * 2.2)
    fig.savefig(OUT / "f1_workload.png")


def fig_e1():
    d = pd.read_csv(RES / "E1_latest_reviews.csv")
    cfgs = list(dict.fromkeys(d["config"]))
    rest = list(dict.fromkeys(d["restaurant"]))
    names = [c.replace("B-tree", "B+-tree") for c in cfgs]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    grouped_barh(ax, rest, [d[d.config == c]["median_ms"].tolist() for c in cfgs], names, log=True, fmt="{:.2f}")
    ax.set_xlabel("Median latency, ms (log scale)")
    ax.set_title("E1  Q5 'newest 10 reviews': index choice", pad=30)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
    ax.set_xlim(right=ax.get_xlim()[1] * 1.6)
    fig.savefig(OUT / "f2_e1.png")


def fig_e3():
    d = pd.read_csv(RES / "E3_json.csv")
    cfgs = list(dict.fromkeys(d["config"]))
    sizes = list(dict.fromkeys(d["table_rows"]))
    labels = [f"{int(float(s)):,} rows" for s in sizes]
    fig, ax = plt.subplots(figsize=(7.2, 2.2))
    grouped_barh(ax, labels, [d[d.config == c]["median_ms"].astype(float).tolist() for c in cfgs], cfgs,
                 log=True, fmt="{:.2f}")
    ax.set_xlabel("Median latency, ms (log scale)")
    ax.set_title("E3  Q2 JSON attribute filter: no index vs B+-tree, at 1x and 20x table size", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=7.5)
    fig.savefig(OUT / "f3_e3.png")


def fig_e4():
    d = pd.read_csv(RES / "E4_vector_ann.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, k in zip(axes, (10, 100)):
        x = d[d.k == k]
        ex = x[x.config.str.startswith("exact")].iloc[0]
        for i, fam in enumerate(["HNSW"]):
            s = x[x.config.str.startswith(fam)]
            ax.plot(s["median_ms"], s["recall"], "-o", color=C[i], lw=2, ms=5, label=fam,
                    markeredgecolor="white", markeredgewidth=1)
            for j, (_, r) in enumerate(s.iterrows()):
                p = r["config"].split()[-1].replace("ef_search=", "ef=")
                ax.annotate(p, (r["median_ms"], r["recall"]), textcoords="offset points",
                            xytext=(-14, 6) if j % 2 == 0 else (2, -12), fontsize=6.5, color=C[i])
        ax.plot([ex["median_ms"]], [ex["recall"]], "s", color=C[1], ms=7, label="Exact scan",
                markeredgecolor="white")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.08)
        ax.set_title(f"k = {k}")
        ax.set_xlabel("Median latency, ms (log)")
    axes[0].set_ylabel("Recall vs exact")
    axes[0].legend(loc="lower right", fontsize=7.5)
    fig.suptitle("E4  Nearest-neighbour search over all review vectors: HNSW index vs exact scan", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "f4_e4.png")


def fig_e5():
    d = pd.read_csv(RES / "E5_hybrid_filtered_knn.csv")
    strategies = list(dict.fromkeys(d["strategy"]))
    filt = list(dict.fromkeys(d["filter"]))
    labels = [f"{f} ({d[d['filter'] == f]['selectivity_pct'].iloc[0]:.2g}% of reviews)" for f in filt]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), sharey=True)
    axes[1].set_xlim(1, 4000)
    grouped_barh(axes[0], labels, [d[d.strategy == s]["recall@20"].tolist() for s in strategies], strategies,
                 fmt="{:.2f}")
    axes[0].set_xlim(0, 1.18)
    axes[0].set_xlabel("Recall@20 vs exact")
    axes[0].set_title("Quality")
    grouped_barh(axes[1], labels, [d[d.strategy == s]["median_ms"].tolist() for s in strategies], strategies,
                 log=True, fmt="{:.3g}")
    axes[1].set_xlabel("Median latency, ms (log)")
    axes[1].set_title("Latency")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("E5  Hybrid search: filter selectivity vs vector-index strategy", x=0.01, ha="left",
                 fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "f5_e5.png")


def fig_e6():
    d = pd.read_csv(RES / "E6_write_cost.csv")
    fig, ax = plt.subplots(figsize=(7.2, 1.6))
    ax.barh(d["config"], d["reviews_per_s"], color=C[0], height=0.55)
    for y, v in enumerate(d["reviews_per_s"]):
        ax.text(v + 60, y, f"{v:,.0f}/s", va="center", fontsize=7, color=MUTED)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Reviews + embeddings inserted per second")
    ax.set_title("E6  Write cost of the physical design")
    fig.savefig(OUT / "f6_e6.png")


if __name__ == "__main__":
    for f in (fig_workload, fig_e1, fig_e3, fig_e4, fig_e5, fig_e6):
        f()
        print("wrote", f.__name__)
