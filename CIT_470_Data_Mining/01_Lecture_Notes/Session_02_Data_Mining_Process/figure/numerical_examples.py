"""
numerical_examples.py -- CIT471 Week 2: figures for the numerical examples
(2 worked examples per data mining technique).

Run with the tfenv environment:
  C:\\Users\\sumant.kumar\\AppData\\Local\\miniconda3\\envs\\tfenv\\python.exe numerical_examples.py

Outputs (this folder):
  fig_class_1nn.png      1-NN query point with distances
  fig_reg_examples.png   two-point line + 3-point least squares
  fig_clust_examples.png 1-D k-means + 2-D nearest-centroid assignment
  fig_assoc_examples.png transaction grid for support/confidence
  fig_anom_examples.png  mean+2sigma rule + IQR (boxplot) rule
  fig_link_examples.png  in-degree graph + mini PageRank
  fig_exploratory2.png   skewed histogram (mean vs median) + correlation
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRIMARY = "#0c0a82"
ACCENT = "#e63946"
SECONDARY = "#6c757d"
GREEN = "#2a9d8f"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": SECONDARY})


def fig_class_1nn():
    pts = {"A(No)": (1, 2), "B(No)": (2, 1), "C(Yes)": (5, 4), "D(Yes)": (6, 5)}
    P = np.array([4, 3])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for name, (x, y) in pts.items():
        yes = "Yes" in name
        ax.plot([x], [y], "o" if not yes else "^", ms=10,
                color=PRIMARY if not yes else ACCENT)
        ax.annotate(name, (x, y), xytext=(x + 0.08, y + 0.18), fontsize=8)
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(P[0] + np.sqrt(2) * np.cos(th), P[1] + np.sqrt(2) * np.sin(th),
            ls="--", color=ACCENT, lw=1.4)
    ax.plot([P[0]], [P[1]], "*", ms=20, color=ACCENT, mec="k", mew=0.6)
    ax.annotate("P (4,3)", P, xytext=(P[0] - 1.15, P[1] + 0.25), fontsize=9)
    ax.text(0.55, 6.35,
            "d(P,A)=3.16   d(P,B)=2.83\nnearest: C  d=1.41  ->  Yes\nd(P,C)=1.41   d(P,D)=2.83",
            fontsize=8,
            bbox=dict(fc="white", ec=SECONDARY, alpha=0.9))
    ax.set_xlabel("feature 1 (e.g., visits)")
    ax.set_ylabel("feature 2 (e.g., time on site)")
    ax.set_xlim(0, 7.6)
    ax.set_ylim(0, 7)
    fig.tight_layout()
    fig.savefig("fig_class_1nn.png", dpi=150)
    plt.close(fig)


def fig_reg_examples():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.5))
    xs = np.array([13, 27])
    a.plot(xs, 8 * xs + 60, "--", color=SECONDARY, lw=1.6)
    a.plot([15, 25], [180, 260], "o", ms=8, color=PRIMARY)
    a.plot([20], [8 * 20 + 60], "*", ms=17, color=ACCENT, mec="k", mew=0.6)
    a.annotate("x=20 -> y=220", (20, 220), xytext=(13.6, 244), fontsize=8,
               arrowprops=dict(arrowstyle="->"))
    a.set_title("(a) two points:  y = 8x + 60", fontsize=9)
    a.set_xlabel("temperature (°C)")
    a.set_ylabel("energy (kWh)")
    xs2 = np.array([0.3, 4.5])
    b.plot(xs2, 1.5 * xs2 + 2 / 3, "--", color=SECONDARY, lw=1.6)
    b.plot([1, 2, 3], [2, 4, 5], "o", ms=8, color=PRIMARY)
    b.plot([4], [1.5 * 4 + 2 / 3], "*", ms=17, color=ACCENT, mec="k", mew=0.6)
    b.annotate("x=4 -> y=6.67", (4, 6.67), xytext=(2.6, 1.4), fontsize=8,
               arrowprops=dict(arrowstyle="->"))
    b.set_title("(b) least squares:  y = 1.5x + 0.67", fontsize=9)
    b.set_xlabel("x")
    b.set_ylabel("y")
    fig.tight_layout()
    fig.savefig("fig_reg_examples.png", dpi=150)
    plt.close(fig)


def fig_clust_examples():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    a.axhline(0, color=SECONDARY, lw=1)
    a.plot([1, 2], [0, 0], "o", ms=10, color=PRIMARY)
    a.plot([9, 10], [0, 0], "o", ms=10, color=ACCENT)
    a.plot([1.5, 9.5], [0, 0], "x", ms=12, mew=2.6, color="k")
    a.annotate("c1=1.5", (1.5, 0), xytext=(1.0, 0.35), fontsize=8)
    a.annotate("c2=9.5", (9.5, 0), xytext=(9.0, 0.35), fontsize=8)
    a.set_title("(a) 1-D k-means: {1,2} and {9,10}", fontsize=9)
    a.set_xlim(0, 11)
    a.set_ylim(-0.8, 1.0)
    a.set_yticks([])
    a.set_xlabel("value")
    c1 = np.array([[1, 1], [3, 1], [2, 3]], float)
    cent1 = c1.mean(0)
    cent2 = np.array([8, 8.0])
    q = np.array([4, 2.0])
    b.plot(c1[:, 0], c1[:, 1], "o", ms=9, color=PRIMARY)
    for p in (cent1, cent2):
        b.plot([p[0]], [p[1]], "x", ms=12, mew=2.6, color="k")
    b.plot([q[0]], [q[1]], "*", ms=19, color=ACCENT, mec="k", mew=0.6)
    b.annotate("", cent1, q, arrowprops=dict(arrowstyle="-", ls="--",
                color=PRIMARY))
    b.annotate("", cent2, q, arrowprops=dict(arrowstyle="-", ls="--",
                color=SECONDARY))
    b.text(2.4, 2.1, "d=2.03", fontsize=8, color=PRIMARY, rotation=27)
    b.text(5.6, 5.6, "d=7.21", fontsize=8, color=SECONDARY, rotation=37)
    b.annotate("query (4,2)", q, xytext=(4.3, 1.1), fontsize=8)
    b.annotate("centroid (2, 1.67)", cent1, xytext=(0.2, 0.3), fontsize=8)
    b.annotate("(8, 8)", cent2, xytext=(8.25, 8.15), fontsize=8)
    b.set_title("(b) assign to nearest centroid", fontsize=9)
    b.set_xlim(0, 10.5)
    b.set_ylim(0, 10.5)
    b.set_xlabel("x")
    b.set_ylabel("y")
    fig.tight_layout()
    fig.savefig("fig_clust_examples.png", dpi=150)
    plt.close(fig)


def fig_assoc_examples():
    items = ["Bread", "Milk", "Diapers"]
    trans = [[1, 1, 0], [1, 0, 1], [1, 1, 1], [0, 1, 1], [1, 1, 0]]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for i, row in enumerate(trans):
        for j, v in enumerate(row):
            if v:
                ax.add_patch(plt.Rectangle((j, 4 - i), 0.92, 0.92,
                            fc=PRIMARY if j < 2 else "white",
                            ec=SECONDARY, alpha=0.75 if j < 2 else 1.0))
            else:
                ax.add_patch(plt.Rectangle((j, 4 - i), 0.92, 0.92,
                            fc="white", ec=SECONDARY, alpha=0.4))
    for j, it in enumerate(items):
        ax.text(j + 0.46, 5.25, it, ha="center", fontsize=9)
    for i in range(5):
        ax.text(-0.25, 4 - i + 0.46, f"T{i+1}", ha="right", fontsize=9)
    # highlight Bread∧Milk transactions
    for i, row in enumerate(trans):
        if row[0] and row[1]:
            ax.add_patch(plt.Rectangle((-0.05, 4 - i - 0.05), 2.02, 1.02,
                        fill=False, ec=ACCENT, lw=2.2))
    ax.text(3.35, 3.5, "supp(Bread) = 4/5\nsupp(Bread∧Milk) = 3/5\n"
            "conf(Bread→Milk)\n   = (3/5)/(4/5) = 75%",
            fontsize=8.5, va="center",
            bbox=dict(fc="#f8f9fa", ec=SECONDARY))
    ax.set_xlim(-0.8, 6.6)
    ax.set_ylim(-0.4, 5.7)
    ax.axis("off")
    ax.set_title("5 transactions (Bread∧Milk rows boxed)", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_assoc_examples.png", dpi=150)
    plt.close(fig)


def fig_anom_examples():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    data = [5, 5, 6, 5, 6, 20]
    mean, sd = np.mean(data), np.std(data)
    a.axhspan(mean - 2 * sd, mean + 2 * sd, color=SECONDARY, alpha=0.15)
    a.axhline(mean, color=SECONDARY, lw=1.2)
    a.plot(range(6), data, "-o", ms=6, color=PRIMARY)
    a.plot([5], [20], "o", ms=10, color=ACCENT)
    a.annotate("20 > 18.75\n(flagged)", (5, 20), xytext=(3.1, 17.2),
               color=ACCENT, fontsize=8,
               arrowprops=dict(arrowstyle="->", color=ACCENT))
    a.text(0.05, 11.6, f"mean={mean:.2f}, σ={sd:.2f}\nmean+2σ={mean+2*sd:.2f}",
           fontsize=8)
    a.set_title("(a) mean ± 2σ rule", fontsize=9)
    a.set_xlabel("reading #")
    a.set_ylabel("value")
    a.set_ylim(0, 24)
    data2 = [12, 13, 14, 16, 19, 41]
    bp = b.boxplot(data2, widths=0.5,
                   flierprops=dict(marker="o", markerfacecolor=ACCENT,
                                   markersize=9, markeredgecolor=ACCENT))
    b.annotate("41 > fence 28\n(IQR rule: Q3+1.5·IQR)", (1.06, 41),
               xytext=(1.32, 33), color=ACCENT, fontsize=8,
               arrowprops=dict(arrowstyle="->", color=ACCENT))
    b.text(1.22, 15, "Q1=13, Q3=19\nIQR=6, fence=28", fontsize=8)
    b.set_title("(b) IQR (boxplot) rule", fontsize=9)
    b.set_xticks([])
    b.set_ylabel("recycling rate (%)")
    fig.tight_layout()
    fig.savefig("fig_anom_examples.png", dpi=150)
    plt.close(fig)


def fig_link_examples():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.8))
    # (a) in-degree
    pos = {"A": (0.4, 0.8), "B": (1.6, 0.5), "C": (0.9, 0.1), "D": (1.9, 1.0)}
    indeg = {"A": 1, "B": 2, "C": 1, "D": 0}
    edges = [("A", "B"), ("C", "B"), ("B", "C"), ("D", "A")]
    for u, v in edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        a.annotate("", (x2 - 0.14, y2 - 0.08), (x1 + 0.14, y1 + 0.08),
                   arrowprops=dict(arrowstyle="-|>", color=SECONDARY, lw=1.6))
    for n, (x, y) in pos.items():
        k = indeg[n]
        a.plot([x], [y], "o", ms=15 + 16 * k, color=PRIMARY,
               alpha=0.3 + 0.22 * k, mec=PRIMARY)
        a.text(x, y, f"{n}\n{k}", ha="center", va="center", fontsize=8,
               color="white" if k else PRIMARY, weight="bold")
    a.set_title("(a) in-degrees: B=2 top", fontsize=9)
    a.set_xlim(0, 2.4)
    a.set_ylim(-0.15, 1.35)
    a.axis("off")
    # (b) mini PageRank
    pos = {"1": (0.3, 0.5), "2": (0.3, 0.1), "3": (1.5, 0.3)}
    rank = {"1": 1.0, "2": 0.15, "3": 1.85}
    edges = [("1", "3"), ("2", "3"), ("3", "1")]
    for u, v in edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        b.annotate("", (x2 - 0.14, y2), (x1 + 0.14, y1),
                   arrowprops=dict(arrowstyle="-|>", color=SECONDARY, lw=1.6))
    for n, (x, y) in pos.items():
        r = rank[n]
        b.plot([x], [y], "o", ms=13 + 22 * r, color=PRIMARY,
               alpha=0.3 + 0.3 * r, mec=PRIMARY)
        b.text(x, y, f"{n}\n{r}", ha="center", va="center", fontsize=8,
               color="white", weight="bold")
    b.text(0.05, 1.18, "1 iteration, d=0.85:\nr3=0.15+0.85(1+1)=1.85\n"
           "r1=0.15+0.85(1)=1.0, r2=0.15", fontsize=8)
    b.set_title("(b) mini PageRank: 3 > 1 > 2", fontsize=9)
    b.set_xlim(0, 2.4)
    b.set_ylim(-0.15, 1.5)
    b.axis("off")
    fig.tight_layout()
    fig.savefig("fig_link_examples.png", dpi=150)
    plt.close(fig)


def fig_exploratory2():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.4))
    data = [4, 5, 5, 6, 5, 20]
    a.hist(data, bins=np.arange(2, 24, 2), color=PRIMARY, alpha=0.75,
           ec=PRIMARY)
    a.axvline(np.mean(data), color=ACCENT, lw=2)
    a.axvline(np.median(data), color=GREEN, lw=2)
    a.text(np.mean(data) + 0.4, 2.55, f"mean {np.mean(data):.1f}",
           color=ACCENT, fontsize=8)
    a.text(np.median(data) - 3.8, 2.55, f"median {np.median(data):.0f}",
           color=GREEN, fontsize=8)
    a.set_title("(a) solar production: right-skewed", fontsize=9)
    a.set_xlabel("daily production (kWh)")
    a.set_ylabel("count")
    x = np.array([20, 24, 28, 32, 36])
    y = np.array([300, 340, 410, 390, 460])
    r = np.corrcoef(x, y)[0, 1]
    b.plot(x, y, "o", ms=8, color=PRIMARY)
    k = np.polyfit(x, y, 1)
    b.plot([18, 38], np.polyval(k, [18, 38]), "--", color=SECONDARY, lw=1.5)
    b.text(19.5, 432, f"r = {r:.2f}\nstrong positive", fontsize=8)
    b.set_title("(b) temperature vs demand", fontsize=9)
    b.set_xlabel("temperature (°C)")
    b.set_ylabel("energy demand (kWh)")
    fig.tight_layout()
    fig.savefig("fig_exploratory2.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_class_1nn()
    fig_reg_examples()
    fig_clust_examples()
    fig_assoc_examples()
    fig_anom_examples()
    fig_link_examples()
    fig_exploratory2()
    print("7 example figures written.")
