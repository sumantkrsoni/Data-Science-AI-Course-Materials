"""
week5_stats_figures.py -- CIT471 Week 5: statistics refresher figures.

Run with tfenv:
  C:\\Users\\sumant.kumar\\AppData\\Local\\miniconda3\\envs\\tfenv\\python.exe week5_stats_figures.py

Outputs (this folder):
  fig_mean_median_mode.png  symmetric vs skewed vs categorical (mode)
  fig_variance_std.png      spread comparison + 68/95 std bands
  fig_dist_views.png        histogram (bins/threshold) + boxplot (IQR rule)
  fig_plot_gallery.png      7 plot types on ONE numerical example dataset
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


def fig_mean_median_mode():
    rng = np.random.default_rng(11)
    fig, axs = plt.subplots(1, 3, figsize=(11.0, 3.1))

    # (a) symmetric: mean = median = mode
    a = rng.normal(8, 1.5, 900)
    axs[0].hist(a, bins=28, color=PRIMARY, alpha=.55)
    axs[0].axvline(a.mean(), color=ACCENT, lw=2.4, label="mean")
    axs[0].axvline(np.median(a), color=GREEN, lw=2.0, ls="--", label="median")
    axs[0].axvline(8, color=SECONDARY, lw=1.6, ls=":", label="mode")
    axs[0].set_title("(a) Symmetric:\nmean = median = mode", fontsize=9)
    axs[0].set_yticks([])
    axs[0].legend(fontsize=7, frameon=False)

    # (b) right-skewed + outlier: mean pulled right of median
    b = np.concatenate([rng.lognormal(0, .45, 500) * 2 + 1, [24.0]])
    axs[1].hist(b, bins=32, color=PRIMARY, alpha=.55)
    axs[1].axvline(b.mean(), color=ACCENT, lw=2.4, label=f"mean = {b.mean():.1f}")
    axs[1].axvline(np.median(b), color=GREEN, lw=2.0, ls="--",
                   label=f"median = {np.median(b):.1f}")
    axs[1].annotate("outlier pulls\nthe mean", (24, 4), xytext=(14.5, 28),
                    color=ACCENT, fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=ACCENT))
    axs[1].set_title("(b) Skewed + outlier:\nmean $>$ median", fontsize=9)
    axs[1].set_yticks([])
    axs[1].legend(fontsize=7, frameon=False)

    # (c) categorical: mode = most frequent category
    cats = ["Academic", "Residential", "Laboratory"]
    counts = [12, 7, 3]
    bars = axs[2].bar(cats, counts,
                      color=[PRIMARY, ACCENT, SECONDARY])
    axs[2].set_title("(c) Categorical:\nmode = Academic", fontsize=9)
    axs[2].set_ylabel("count")
    axs[2].tick_params(labelsize=8)
    axs[2].bar_label(bars, fontsize=8)
    for s in ("top", "right"):
        axs[2].spines[s].set_visible(False)

    fig.tight_layout()
    fig.savefig("fig_mean_median_mode.png", dpi=150)
    plt.close(fig)


def fig_variance_std():
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3))
    mu = 6.0

    # (a) same mean, different spread
    x = np.linspace(mu - 12, mu + 12, 400)
    n = lambda s: np.exp(-.5 * ((x - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    axs[0].plot(x, n(1.0), color=PRIMARY, lw=2.4, label="$\\sigma = 1$ (low spread)")
    axs[0].plot(x, n(3.0), color=ACCENT, lw=2.4, label="$\\sigma = 3$ (high spread)")
    axs[0].axvline(mu, color=SECONDARY, ls=":", lw=1.6)
    axs[0].text(mu + .3, .39, "same\nmean", fontsize=8, color=SECONDARY)
    axs[0].set_title("(a) Same mean, different spread", fontsize=9)
    axs[0].set_yticks([])
    axs[0].legend(fontsize=8, frameon=False)

    # (b) 68 / 95 bands
    s = 2.0
    y = n(s)
    axs[1].plot(x, y, color=PRIMARY, lw=2.4)
    axs[1].fill_between(x, y, where=np.abs(x - mu) <= 1 * s,
                        color=GREEN, alpha=.55, label="68% within $\\pm 1\\sigma$")
    axs[1].fill_between(x, y, where=np.abs(x - mu) <= 2 * s,
                        color=GREEN, alpha=.18, label="95% within $\\pm 2\\sigma$")
    for k in (1, 2):
        axs[1].axvline(mu + k * s, color=SECONDARY, ls=":", lw=1.2)
        axs[1].axvline(mu - k * s, color=SECONDARY, ls=":", lw=1.2)
    axs[1].axvline(mu, color=ACCENT, lw=2.0, label="mean $\\mu$")
    axs[1].set_title("(b) The $\\sigma$ yardstick ($\\mu=6$, $\\sigma=2$)",
                     fontsize=9)
    axs[1].set_yticks([])
    axs[1].legend(fontsize=7, frameon=False, loc="upper left")

    fig.tight_layout()
    fig.savefig("fig_variance_std.png", dpi=150)
    plt.close(fig)


def fig_dist_views():
    rng = np.random.default_rng(4)
    inc = np.concatenate([rng.lognormal(3.6, .45, 460), [10.0, 11.2, 12.5]]) * 9
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3))

    # (a) histogram + candidate split threshold
    axs[0].hist(inc, bins=24, color=PRIMARY, alpha=.6)
    axs[0].axvline(80, color=ACCENT, lw=2.4)
    axs[0].text(83, axs[0].get_ylim()[1] * .8, "candidate tree split\nIncome > 80K",
                color=ACCENT, fontsize=8)
    axs[0].set_title("(a) Histogram: shape, bins, thresholds", fontsize=9)
    axs[0].set_xlabel("taxable income (K)")
    axs[0].set_yticks([])

    # (b) boxplot with IQR annotations
    bp = axs[1].boxplot(inc, orientation="horizontal", widths=.45,
                        patch_artist=True,
                        flierprops=dict(marker="o", markerfacecolor=ACCENT,
                                        markersize=5, linestyle="none"))
    bp["boxes"][0].set(facecolor=PRIMARY, alpha=.35)
    q1, q3 = np.percentile(inc, [25, 75])
    med = np.median(inc)
    axs[1].annotate(f"median = {med:.0f}", (med, 1.32),
                    (med + 26, 1.42), color=GREEN, fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=GREEN))
    axs[1].annotate(f"box = IQR\n(Q1={q1:.0f}, Q3={q3:.0f})", (q3, 1.0),
                    (q3 + 30, 0.55), color=PRIMARY, fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=PRIMARY))
    axs[1].annotate("outliers:\nbeyond 1.5$\\times$IQR", (11.2 * 9, 1.0),
                    (103, 0.42), color=ACCENT, fontsize=8,
                    arrowprops=dict(arrowstyle="->", color=ACCENT))
    axs[1].set_title("(b) Boxplot: median, IQR, outliers", fontsize=9)
    axs[1].set_yticks([])
    axs[1].set_xlabel("taxable income (K)")

    fig.tight_layout()
    fig.savefig("fig_dist_views.png", dpi=150)
    plt.close(fig)


def fig_plot_gallery():
    """One numerical dataset (campus energy readings) rendered as
    histogram / boxplot / pie / line / scatter / correlation / heatmap."""
    rng = np.random.default_rng(23)
    types = np.array(["Academic", "Residential", "Laboratory"])
    base = {"Academic": 5.0, "Residential": 3.4, "Laboratory": 2.2}
    tcol = {"Academic": PRIMARY, "Residential": ACCENT, "Laboratory": SECONDARY}

    n_days = 10                       # 10 days x 24 h x 3 types = 720 rows
    day = np.repeat(np.arange(n_days), 24 * 3)
    hour = np.tile(np.repeat(np.arange(24), 3), n_days)
    btype = np.tile(np.repeat(types, 24), n_days)

    temp = 21 + 6.5 * np.exp(-((hour - 14) / 5.0) ** 2) \
        + rng.normal(0, .7, len(hour))
    day_f = 1 + 0.06 * rng.normal(0, 1, len(hour))
    peak = 0.55 + 0.95 * np.exp(-((hour - 13) / 4.5) ** 2) \
        + 0.45 * np.exp(-((hour - 19) / 2.0) ** 2)
    energy = np.array([base[t] for t in btype]) * peak * day_f \
        + 0.35 * (temp - 21) + rng.normal(0, .35, len(hour))
    energy = np.clip(energy, .15, None)

    kwh_by = {t: energy[btype == t] for t in types}
    r = np.corrcoef(temp, energy)[0, 1]

    fig, axs = plt.subplots(2, 4, figsize=(14.0, 6.2))

    # (a) histogram
    a = axs[0, 0]
    a.hist(energy, bins=26, color=PRIMARY, alpha=.6)
    a.axvline(energy.mean(), color=ACCENT, lw=1.8, label="mean")
    a.axvline(np.median(energy), color=GREEN, lw=1.6, ls="--", label="median")
    a.set_title("(a) Histogram: distribution", fontsize=9.5)
    a.set_xlabel("energy (kWh)"); a.set_yticks([])
    a.legend(fontsize=7, frameon=False)

    # (b) boxplot by building type
    b_ = axs[0, 1]
    data = [kwh_by[t] for t in types]
    bp = b_.boxplot(data, tick_labels=types, patch_artist=True, widths=.55,
                    flierprops=dict(marker="o", markersize=3.5,
                                    markerfacecolor=ACCENT, linestyle="none"))
    for p, t in zip(bp["boxes"], types):
        p.set(facecolor=tcol[t], alpha=.35)
    b_.set_title("(b) Boxplot: spread by group", fontsize=9.5)
    b_.set_ylabel("energy (kWh)")
    b_.tick_params(axis="x", labelsize=7, rotation=12)

    # (c) pie: composition
    c = axs[0, 2]
    shares = [kwh_by[t].sum() for t in types]
    c.pie(shares, labels=types, colors=[tcol[t] for t in types],
          autopct="%1.0f%%", textprops={"fontsize": 8},
          wedgeprops={"edgecolor": "white"})
    c.set_title("(c) Pie: composition", fontsize=9.5)

    # (d) line: hourly pattern
    d = axs[0, 3]
    hourly = [energy[hour == h].mean() for h in range(24)]
    d.plot(range(24), hourly, "-o", ms=3.5, color=PRIMARY)
    d.set_title("(d) Line plot: hourly trend", fontsize=9.5)
    d.set_xlabel("hour of day"); d.set_ylabel("mean energy (kWh)")
    d.set_xticks(range(0, 24, 4)); d.tick_params(labelsize=7.5)

    # (e) scatter
    e = axs[1, 0]
    idx = rng.choice(len(hour), 160, replace=False)
    e.scatter(temp[idx], energy[idx], s=11, color=PRIMARY, alpha=.45)
    e.set_title("(e) Scatter: temp vs energy", fontsize=9.5)
    e.set_xlabel("temperature ($^\\circ$C)")
    e.set_ylabel("energy (kWh)")

    # (f) correlation plot: same pairs + fit + r
    f_ = axs[1, 1]
    f_.scatter(temp[idx], energy[idx], s=11, color=PRIMARY, alpha=.45)
    k, m = np.polyfit(temp, energy, 1)
    xs = np.linspace(temp.min(), temp.max(), 50)
    f_.plot(xs, k * xs + m, color=ACCENT, lw=2.2)
    f_.text(.05, .90, f"$r = {r:.2f}$", transform=f_.transAxes,
            fontsize=11, color=ACCENT,
            bbox=dict(boxstyle="round", fc="white", ec=ACCENT))
    f_.set_title("(f) Correlation: fit + $r$", fontsize=9.5)
    f_.set_xlabel("temperature ($^\\circ$C)")
    f_.set_ylabel("energy (kWh)")

    # (g) heatmap: day x 4-hour-block mean energy
    g = axs[1, 2]
    blocks = np.digitize(hour, [4, 8, 12, 16, 20])   # 0..5
    mat = np.zeros((7, 6))
    for di in range(7):
        for bl in range(6):
            m_ = (day == di) & (blocks == bl)
            mat[di, bl] = energy[m_].mean()
    im = g.imshow(mat, cmap="YlGnBu", aspect="auto")
    g.set_xticks(range(6),
                 ["0-4", "4-8", "8-12", "12-16", "16-20", "20-24"],
                 fontsize=6.5)
    g.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                 fontsize=7)
    for i in range(7):
        for j in range(6):
            g.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center",
                   fontsize=6, color="white" if mat[i, j] > mat.max() * .6
                   else "#212529")
    g.set_title("(g) Heatmap: day $\\times$ block", fontsize=9.5)
    fig.colorbar(im, ax=g, fraction=.046, pad=.03)

    # (h) dataset card
    h = axs[1, 3]
    h.axis("off")
    h.set_title("(h) The one example dataset", fontsize=9.5)
    card = (
        "Campus energy log\n"
        "--------------------------------\n"
        "720 hourly readings\n"
        "= 10 days $\\times$ 24 h\n"
        "$\\times$ 3 building types\n\n"
        "columns:\n"
        "  hour, temperature,\n"
        "  building, kWh\n\n"
        "same data $\\rightarrow$ 7 views"
    )
    h.text(.02, .97, card, transform=h.transAxes, fontsize=8.5,
           va="top", ha="left", family="sans-serif",
           bbox=dict(boxstyle="round,pad=0.55", fc="#f8f9fa",
                     ec=SECONDARY))

    fig.tight_layout()
    fig.savefig("fig_plot_gallery.png", dpi=150)
    plt.close(fig)
    print(f"gallery: r = {r:.2f}")


if __name__ == "__main__":
    fig_mean_median_mode()
    fig_variance_std()
    fig_dist_views()
    fig_plot_gallery()
    print("4 statistics-refresher figures written.")
