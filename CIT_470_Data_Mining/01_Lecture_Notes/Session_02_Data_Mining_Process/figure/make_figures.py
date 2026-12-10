"""
make_figures.py -- CIT471 Week 2 lecture figures (regeneration script)

Generates the seven PNG figures used in data_mining_wk2.tex:
  fig_preprocessing.png   raw vs. cleaned energy sensor data
  fig_classification.png  two classes + decision boundary (ad-click example)
  fig_regression.png      scatter + fitted line (energy prediction)
  fig_clustering.png      three clusters with centroids
  fig_anomaly.png         time series with one flagged anomaly
  fig_link_analysis.png   directed graph, node size = authority (in-links)
  fig_exploratory.png     heavy-tailed histogram of web in-links

Usage:  python make_figures.py     (run from this figure/ folder)
Requires: matplotlib, numpy
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRIMARY = "#0c0a82"   # deep blue
ACCENT = "#e63946"    # vibrant red
SECONDARY = "#6c757d" # gray
plt.rcParams.update({"font.size": 9, "axes.edgecolor": SECONDARY})


def fig_preprocessing():
    hours = list(range(24))
    raw = [6.1, 5.9, 6.0, 6.2, 6.5, 6.8, 7.5, 8.4, None, None, None,
           9.3, 8.9, 9.0, 9.2, 9.4, 9.1, 8.7, 12.8, 7.7, 7.1, 6.7, 6.4, 6.2]
    clean = [6.1, 6.0, 6.0, 6.1, 6.4, 6.7, 7.4, 8.3, 9.0, 9.3, 9.2,
             9.3, 8.9, 9.0, 9.2, 9.4, 9.1, 8.7, 8.2, 7.7, 7.1, 6.7, 6.4, 6.2]
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.6, 4.6), sharex=True)
    x = [h for h, v in zip(hours, raw) if v is not None]
    y = [v for v in raw if v is not None]
    a.plot(x, y, "o", ms=4, color=PRIMARY)
    a.plot(18, 12.8, "o", ms=7, color=ACCENT)
    a.annotate("outlier?", (18, 12.8), xytext=(19.2, 12.6), color=ACCENT)
    a.add_patch(plt.Rectangle((7.5, 7.8), 3.0, 2.0, fill=False,
                              ls="--", ec=ACCENT))
    a.annotate("missing (3 h)", (9, 7.6), xytext=(9, 6.3), color=ACCENT,
               ha="center", arrowprops=dict(arrowstyle="->", color=ACCENT))
    a.annotate("noise", (12, 8.9), xytext=(13.4, 10.9), color=SECONDARY,
               arrowprops=dict(arrowstyle="->", color=SECONDARY))
    a.set_ylabel("energy (kW)")
    a.set_title("Raw data: noisy, missing, outlier", fontsize=9)
    b.plot(hours, clean, "-o", ms=3.5, lw=1.4, color=PRIMARY)
    b.annotate("gap filled (interpolated)", (9, 9.3), xytext=(4.2, 11.0),
               color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY))
    b.annotate("outlier removed", (18, 8.2), xytext=(17.4, 10.4),
               color=SECONDARY, arrowprops=dict(arrowstyle="->", color=SECONDARY))
    b.set_xlabel("hour")
    b.set_ylabel("energy (kW)")
    b.set_title("Cleaned data: ready for mining", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_preprocessing.png", dpi=200)
    plt.close(fig)


def fig_classification():
    no_x = [1.0, 1.4, 1.8, 1.2, 2.0, 1.6]
    no_y = [1.2, 1.1, 1.4, 1.8, 1.9, 2.2]
    yes_x = [5.0, 5.4, 5.8, 6.2, 5.6, 6.5]
    yes_y = [3.2, 3.0, 3.4, 3.1, 3.9, 3.7]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    # decision boundary x + y = 4.5 -> region shading
    xs = np.linspace(0.4, 7.2, 10)
    ax.fill_between(xs, 0, 4.5 - xs, color=PRIMARY, alpha=0.06)
    ax.fill_between(xs, 4.5 - xs, 4.6, color=ACCENT, alpha=0.06)
    ax.plot(xs, 4.5 - xs, color=PRIMARY, lw=2)
    ax.plot(no_x, no_y, "o", ms=7, color=PRIMARY, label="No click")
    ax.plot(yes_x, yes_y, "^", ms=8, color=ACCENT, label="Click")
    ax.plot([4.9], [2.9], marker="*", ms=20, color=ACCENT,
            mec="black", mew=0.6, ls="none", label="new record")
    ax.text(1.0, 0.45, "predicted: No", color=PRIMARY)
    ax.text(5.1, 4.15, "predicted: Click", color=ACCENT)
    ax.text(2.9, 2.35, "decision boundary", rotation=-38, fontsize=8,
            color=PRIMARY)
    ax.set_xlabel("Visits (feature 1)")
    ax.set_ylabel("Time on site (feature 2)")
    ax.set_xlim(0.4, 7.2)
    ax.set_ylim(0.3, 4.6)
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("fig_classification.png", dpi=200)
    plt.close(fig)


def fig_regression():
    rng = np.random.default_rng(7)
    temp = np.array([15, 17, 19, 21, 23, 25, 27, 29, 31, 33])
    energy = 8.05 * temp + 45 + rng.normal(0, 11, temp.size)
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    xs = np.array([14, 34])
    ax.plot(xs, 8.05 * xs + 45, "--", color=SECONDARY, lw=1.8,
            label="regression model")
    ax.plot(temp, energy, "o", ms=6, color=PRIMARY, label="observed days")
    ax.plot([25], [8.05 * 25 + 45], "*", ms=19, color=ACCENT,
            mec="black", mew=0.6, ls="none", label="prediction (25°C)")
    ax.set_xlabel("average temperature (°C)")
    ax.set_ylabel("energy (kWh)")
    ax.set_xlim(14, 34)
    ax.set_ylim(140, 340)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig("fig_regression.png", dpi=200)
    plt.close(fig)


def fig_clustering():
    g = np.random.default_rng(3)
    c1 = g.normal([1.0, 0.9], 0.32, (6, 2))
    c2 = g.normal([4.05, 2.65], 0.30, (6, 2))
    c3 = g.normal([2.3, 4.4], 0.28, (6, 2))
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for c, col in ((c1, PRIMARY), (c2, ACCENT), (c3, SECONDARY)):
        ax.add_patch(plt.Ellipse(c.mean(0), 1.7, 1.35, fill=False,
                                 ls="--", ec=col, lw=1.3))
        ax.plot(c[:, 0], c[:, 1], "o", ms=6, color=col)
        ax.plot([c[:, 0].mean()], [c[:, 1].mean()], "x", ms=11, mew=2.6,
                color="black")
    ax.text(1.0, 0.05, "cluster 1", color=PRIMARY, ha="center")
    ax.text(4.05, 1.75, "cluster 2", color=ACCENT, ha="center")
    ax.text(2.3, 5.15, "cluster 3", color=SECONDARY, ha="center")
    ax.text(4.6, 0.15, "× = centroid (group mean)", fontsize=8)
    ax.set_xlabel("feature 1 (e.g., daytime use)")
    ax.set_ylabel("feature 2 (e.g., night use)")
    ax.set_xlim(0, 5.6)
    ax.set_ylim(0, 5.4)
    fig.tight_layout()
    fig.savefig("fig_clustering.png", dpi=200)
    plt.close(fig)


def fig_anomaly():
    rng = np.random.default_rng(11)
    hours = np.arange(24)
    vals = 46 + 5 * np.sin(hours / 3.1) + rng.normal(0, 2.2, 24)
    vals[14] = 92.0
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    ax.axhspan(36, 58, color=SECONDARY, alpha=0.13)
    ax.text(0.4, 55.5, "normal range", fontsize=8, color=SECONDARY)
    ax.plot(hours, vals, "-o", ms=4, lw=1.4, color=PRIMARY)
    ax.plot([14], [92], "o", ms=9, color=ACCENT)
    ax.annotate("anomaly (faulty sensor?)", (14, 92), xytext=(14.6, 84),
                color=ACCENT, arrowprops=dict(arrowstyle="->", color=ACCENT))
    ax.set_xlabel("hour")
    ax.set_ylabel("energy use (kW)")
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(30, 100)
    fig.tight_layout()
    fig.savefig("fig_anomaly.png", dpi=200)
    plt.close(fig)


def fig_link_analysis():
    # node: (x, y, in-link count)
    nodes = {"A": (0.6, 3.0, 1), "B": (3.4, 2.2, 3),
             "C": (1.0, 0.6, 1), "D": (4.2, 4.3, 0)}
    edges = [("A", "B"), ("C", "B"), ("D", "A"), ("D", "B"), ("D", "C")]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for u, v in edges:
        (x1, y1, _), (x2, y2, _) = nodes[u], nodes[v]
        r1 = 0.30 + 0.13 * nodes[u][2]
        r2 = 0.30 + 0.13 * nodes[v][2]
        d = np.hypot(x2 - x1, y2 - y1)
        ax.annotate("", (x2 - (x2 - x1) / d * r2, y2 - (y2 - y1) / d * r2),
                    (x1 + (x2 - x1) / d * r1, y1 + (y2 - y1) / d * r1),
                    arrowprops=dict(arrowstyle="-|>", color=SECONDARY, lw=1.6))
    for name, (x, y, k) in nodes.items():
        ax.plot([x], [y], "o", ms=26 + 55 * (k / 3), color=PRIMARY,
                alpha=0.25 + 0.55 * (k / 3), mec=PRIMARY)
        ax.text(x, y, f"{name}\n({k})", ha="center", va="center",
                fontsize=9, color="white" if k else PRIMARY, weight="bold")
    ax.text(0.1, 4.9, "node size = authority (number of in-links)",
            fontsize=8, color=SECONDARY)
    ax.set_xlim(0, 5.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig("fig_link_analysis.png", dpi=200)
    plt.close(fig)


def fig_exploratory():
    counts = [100, 62, 42, 30, 22, 17, 13, 10, 8, 6, 5, 4, 3, 2.5, 2]
    k = np.arange(1, 16)
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(k, counts, 0.62, color=PRIMARY, alpha=0.75, ec=PRIMARY)
    ax.annotate("few pages,\nmany in-links", (1.6, 95), xytext=(4.0, 88),
                fontsize=8, color=PRIMARY,
                arrowprops=dict(arrowstyle="->", color=PRIMARY))
    ax.annotate("many pages,\nfew in-links", (13, 4), xytext=(9.3, 26),
                fontsize=8, color=PRIMARY,
                arrowprops=dict(arrowstyle="->", color=PRIMARY))
    ax.set_xlabel("number of in-links to a page")
    ax.set_ylabel("pages (thousands)")
    ax.set_xticks(k)
    fig.tight_layout()
    fig.savefig("fig_exploratory.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_preprocessing()
    fig_classification()
    fig_regression()
    fig_clustering()
    fig_anomaly()
    fig_link_analysis()
    fig_exploratory()
    print("All figures written to this folder.")
