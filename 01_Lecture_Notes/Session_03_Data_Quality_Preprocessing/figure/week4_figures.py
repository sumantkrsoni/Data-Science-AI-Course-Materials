"""
week4_figures.py -- CIT471 Week 4 figures: Data Preprocessing.

Run with tfenv:
  C:\\Users\\sumant.kumar\\AppData\\Local\\miniconda3\\envs\\tfenv\\python.exe week4_figures.py

Outputs (this folder):
  fig_normalization.png  raw scales (kWh vs temp) vs after min-max / z-score
  fig_binning.png        equal-width vs equal-frequency discretization
  fig_pca.png            PCA: projection with PC axes + variance explained (scree)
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


def fig_normalization():
    """Left: raw energy (kWh, 200-720) dwarfs temp (24-29 C).
    Right: after min-max both attributes live on [0, 1]."""
    days = np.arange(1, 13)
    energy = 200 + 520 * (0.5 + 0.5 * np.sin(days / 2.2)) + 15
    temp = 24 + 5 * (0.5 + 0.5 * np.cos(days / 2.2))

    def minmax(v):
        return (v - v.min()) / (v.max() - v.min())

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3))
    a = axs[0]
    a.plot(days, energy, "-o", ms=4, color=PRIMARY, label="energy (kWh: 200--720)")
    a.plot(days, temp, "-o", ms=4, color=ACCENT, label="temperature ($^\\circ$C: 24--29)")
    a.set_title("RAW: kWh attribute dominates every distance", fontsize=9)
    a.set_xlabel("day")
    a.legend(fontsize=8, frameon=False)
    b = axs[1]
    b.plot(days, minmax(energy), "-o", ms=4, color=PRIMARY, label="energy (min-max)")
    b.plot(days, minmax(temp), "-o", ms=4, color=ACCENT, label="temperature (min-max)")
    b.set_title("AFTER min-max: both on [0, 1] -- comparable", fontsize=9)
    b.set_xlabel("day")
    b.set_ylim(-0.05, 1.1)
    b.legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig("fig_normalization.png", dpi=150)
    plt.close(fig)


def fig_binning():
    """Equal-width (fixed bin width, uneven counts) vs
    equal-frequency / quantile bins (equal counts, varying widths)."""
    rng = np.random.default_rng(7)
    data = np.concatenate([rng.normal(28, 1.2, 90), rng.normal(34, 1.5, 12)])
    data = np.clip(data, 24, 40)

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3))
    a = axs[0]
    edges = np.linspace(data.min(), data.max(), 5)
    a.hist(data, bins=edges, color=PRIMARY, edgecolor="white")
    for e in edges:
        a.axvline(e, color=ACCENT, lw=1.2, ls="--")
    a.set_title("Equal-WIDTH: same bin width ($w=3.9$),\nuneven counts", fontsize=9)
    a.set_xlabel("noon temperature ($^\\circ$C)")
    a.set_ylabel("count")
    b = axs[1]
    qs = np.quantile(data, [0, .25, .5, .75, 1])
    b.hist(data, bins=qs, color=GREEN, edgecolor="white")
    for e in qs:
        b.axvline(e, color=ACCENT, lw=1.2, ls="--")
    b.set_title("Equal-FREQUENCY: ~26 per bin,\nvarying bin widths", fontsize=9)
    b.set_xlabel("noon temperature ($^\\circ$C)")
    fig.tight_layout()
    fig.savefig("fig_binning.png", dpi=150)
    plt.close(fig)


def fig_pca():
    """Left: correlated 2-D data with PC1 / PC2 direction arrows.
    Right: scree plot of variance explained for a 3-D meter dataset."""
    rng = np.random.default_rng(21)

    # -- left panel: 2-D projection idea
    t = rng.normal(5, 1.2, 120)
    x = t + rng.normal(0, .45, 120)          # kW
    y = 0.95 * t + rng.normal(0, .5, 120)    # kVA (strongly correlated)
    X = np.column_stack([x, y])
    Xc = X - X.mean(axis=0)
    C = np.cov(Xc.T)
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    L = 2.6 * np.sqrt(evals)

    a_plots = [(Xc[:, 0], Xc[:, 1], PRIMARY, "readings (kW, kVA)")]
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6))
    a = axs[0]
    a.scatter(Xc[:, 0], Xc[:, 1], s=12, color=PRIMARY, alpha=.55)
    for ev, l, name, col in zip(evecs.T, L, ("PC1", "PC2"),
                                 (ACCENT, GREEN)):
        a.annotate("", xy=(ev[0] * l, ev[1] * l), xytext=(0, 0),
                   arrowprops=dict(arrowstyle="->", color=col, lw=2.4))
        a.text(ev[0] * l * 1.12, ev[1] * l * 1.12, name,
               color=col, fontsize=10, weight="bold",
               ha="left" if ev[0] > 0 else "right")
    a.set_title("PCA: keep the direction of max variance", fontsize=9)
    a.set_xlabel("kW (centered)")
    a.set_ylabel("kVA (centered)")
    a.axhline(0, color=SECONDARY, lw=.6)
    a.axvline(0, color=SECONDARY, lw=.6)

    # -- right panel: scree of a 3-D correlated meter dataset
    base = rng.normal(0, 1, 300)
    D = np.column_stack([base, 0.98 * base + rng.normal(0, .15, 300),
                         0.95 * base + rng.normal(0, .25, 300)])
    C3 = np.cov((D - D.mean(axis=0)).T)
    ev3 = np.sort(np.linalg.eigvalsh(C3))[::-1]
    var_exp = 100 * ev3 / ev3.sum()
    b = axs[1]
    bars = b.bar([f"PC{i+1}" for i in range(3)], var_exp,
                 color=[ACCENT, PRIMARY, SECONDARY], width=.55)
    for r, v in zip(bars, var_exp):
        b.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}%",
               ha="center", fontsize=9)
    b.set_ylim(0, 100)
    b.set_ylabel("% of variance explained")
    b.set_title("Scree: PC1 alone explains > 92% -- keep 1, drop 2",
                fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_pca.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_normalization()
    fig_binning()
    fig_pca()
    print("3 week-4 figures written.")
