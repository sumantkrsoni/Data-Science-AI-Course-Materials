"""
week3_figures.py -- CIT471 Week 3 figures: Types of Data & Data Quality.

Run with tfenv:
  C:\\Users\\sumant.kumar\\AppData\\Local\\miniconda3\\envs\\tfenv\\python.exe week3_figures.py

Outputs (this folder):
  fig_data_types.png      5 panels: numeric / categorical / set / sequence / graph
  fig_noise_outliers.png  noise vs outlier on an energy signal
  fig_missing_values.png  table with missing cells (before) and after imputation
  fig_sample_size.png     8000 / 2000 / 500 points, same structure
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


def fig_data_types():
    rng = np.random.default_rng(42)
    fig, axs = plt.subplots(1, 5, figsize=(11.0, 2.7))
    # (a) numeric: points in space
    a = axs[0]
    a.scatter(rng.normal(1, .45, 12), rng.normal(2, .5, 12), s=22, color=PRIMARY)
    a.scatter(rng.normal(3, .5, 10), rng.normal(4, .45, 10), s=22, color=ACCENT)
    a.set_title("(a) Numeric\npoints in space", fontsize=8)
    a.set_xticks([])
    a.set_yticks([])
    # (b) categorical: bar counts
    b = axs[1]
    b.bar(["Solar", "Wind", "Gas"], [12, 9, 5], color=[PRIMARY, ACCENT, SECONDARY])
    b.set_title("(b) Categorical\ncategory counts", fontsize=8)
    b.tick_params(labelsize=7)
    # (c) set: transactions
    c = axs[2]
    c.axis("off")
    c.set_title("(c) Set\ntransactions", fontsize=8)
    for i, s in enumerate(["{Bread, Milk}", "{Bread, Milk, Diapers}", "{Milk}"]):
        c.add_patch(plt.Rectangle((0.02, 0.72 - i * 0.32), 0.96, 0.26,
                    fc="#f8f9fa", ec=SECONDARY))
        c.text(0.5, 0.85 - i * 0.32, s, ha="center", fontsize=8)
    c.set_xlim(0, 1)
    c.set_ylim(0, 1.05)
    # (d) sequence: time series
    d = axs[3]
    t = np.arange(0, 10, .5)
    d.plot(t, 3 + np.sin(t) + .3 * rng.standard_normal(t.size), "-o", ms=3,
           color=PRIMARY)
    d.set_title("(d) Ordered\nsequences", fontsize=8)
    d.set_xticks([])
    d.set_yticks([])
    # (e) graph
    e = axs[4]
    pos = {1: (.1, .5), 2: (.4, .85), 3: (.7, .6), 4: (.4, .15), 5: (.95, .3)}
    edges = [(1, 2), (2, 3), (3, 5), (4, 3), (4, 1), (2, 4)]
    for u, v in edges:
        e.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=SECONDARY,
               zorder=1)
    for n, (x, y) in pos.items():
        e.scatter([x], [y], s=250, color=PRIMARY, zorder=2)
        e.text(x, y, str(n), color="white", ha="center", va="center", fontsize=8)
    e.set_title("(e) Graph\nnodes + links", fontsize=8)
    e.set_xticks([])
    e.set_yticks([])
    e.set_xlim(0, 1.05)
    e.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig("fig_data_types.png", dpi=150)
    plt.close(fig)


def fig_noise_outliers():
    rng = np.random.default_rng(5)
    t = np.arange(0, 24)
    true = 40 + 8 * np.sin(t / 3.5)
    obs = true + rng.normal(0, 2.5, 24)
    obs[17] = 85.0
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(t, true, "--", color=SECONDARY, lw=1.6, label="true signal")
    ax.plot(t, obs, "o", ms=5, color=PRIMARY, label="observed")
    ax.plot([17], [85], "o", ms=10, color=ACCENT)
    ax.annotate("outlier:\nfar from normal\n(persistent, extreme)", (17, 85),
                xytext=(11.5, 74), color=ACCENT, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=ACCENT))
    ax.annotate("noise:\nrandom error\naround the truth", (8, true[8]),
                xytext=(3.2, 58), color=PRIMARY, fontsize=8,
                arrowprops=dict(arrowstyle="->", color=PRIMARY))
    ax.set_xlabel("hour")
    ax.set_ylabel("energy (kW)")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig("fig_noise_outliers.png", dpi=150)
    plt.close(fig)


def fig_missing_values():
    head = ["Time", "Temp", "Occ", "kWh"]
    before = [["08:00", "24.0", "12", "5.1"],
              ["09:00", None, "10", "4.8"],
              ["10:00", "26.0", None, None],
              ["11:00", "27.0", "14", "5.3"],
              ["12:00", None, "16", "5.9"],
              ["13:00", "29.0", "11", "6.2"]]
    after = [["08:00", "24.0", "12", "5.1"],
             ["09:00", "26.5*", "10", "4.8"],
             ["10:00", "26.0", "12.6*", "5.5*"],
             ["11:00", "27.0", "14", "5.3"],
             ["12:00", "26.5*", "16", "5.9"],
             ["13:00", "29.0", "11", "6.2"]]
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.2))
    for ax, data, title in ((axs[0], before, "Before: 4 of 24 cells missing"),
                            (axs[1], after, "After: imputation (mean)")):
        ax.axis("off")
        ax.set_title(title, fontsize=9)
        for j, h in enumerate(head):
            ax.add_patch(plt.Rectangle((j, 6), 1, 0.7, fc="#e9ecef",
                        ec=SECONDARY))
            ax.text(j + .5, 6.35, h, ha="center", va="center", fontsize=8,
                    weight="bold")
        for i, row in enumerate(data):
            for j, v in enumerate(row):
                imp = v is not None and v.endswith("*")
                ax.add_patch(plt.Rectangle((j, 5 - i), 1, 1,
                            fc="white" if v is not None else "#ffe3e3",
                            ec=ACCENT if (v is None or imp) else SECONDARY,
                            lw=1.6 if (v is None or imp) else .8))
                ax.text(j + .5, 5.5 - i, "?" if v is None else v,
                        ha="center", va="center", fontsize=8,
                        color=GREEN if imp else "#212529")
        ax.set_xlim(-.1, 4.1)
        ax.set_ylim(-.4, 6.9)
    fig.tight_layout()
    fig.savefig("fig_missing_values.png", dpi=150)
    plt.close(fig)


def fig_sample_size():
    rng = np.random.default_rng(9)
    centers = np.array([[0, 0], [4, 3], [2, 6]])
    colors = [PRIMARY, ACCENT, GREEN]

    def draw(n, ax):
        idx = rng.integers(0, 3, n)
        pts = centers[idx] + rng.normal(0, .55, (n, 2))
        for k in range(3):
            m = idx == k
            ax.scatter(pts[m, 0], pts[m, 1], s=8, color=colors[k], alpha=.6)
        ax.set_title(f"N = {n}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.2), sharex=True,
                            sharey=True)
    for n, ax in zip((8000, 2000, 500), axs):
        draw(n, ax)
    fig.suptitle("Same structure, smaller samples", fontsize=9, y=1.0)
    fig.tight_layout()
    fig.savefig("fig_sample_size.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_data_types()
    fig_noise_outliers()
    fig_missing_values()
    fig_sample_size()
    print("4 week-3 figures written.")
