"""
lab_figures.py -- CIT471 Lab Manual (Weeks 1-3) figures.

Run with tfenv:
  C:\\Users\\sumant.kumar\\AppData\\Local\\miniconda3\\envs\\tfenv\\python.exe lab_figures.py

Outputs (this folder):
  fig_lab1_energy.png     campus load curve + consumption by building type
  fig_lab1_waste.png      monthly waste streams + recycling-rate trend
  fig_lab2_solar_carbon.png  solar production + CO2 by sector
  fig_lab3_missing.png    missing-value pattern in a weather dataset
  fig_lab3_cleaned.png    raw vs smoothed air-quality signal
  fig_lab3_normalize.png  before/after min-max normalization
  fig_lab3_discretize.png equal-width binning illustration
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PRIMARY = "#0c0a82"
ACCENT = "#e63946"
SECONDARY = "#6c757d"
GREEN = "#2a9d8f"
ORANGE = "#e9930f"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": SECONDARY})


def fig_lab1_energy():
    rng = np.random.default_rng(1)
    h = np.arange(24)
    wk = 180 + 130 * np.exp(-((h - 9) / 3.2) ** 2) + 110 * np.exp(-((h - 15) / 3.0) ** 2)
    we = 120 + 70 * np.exp(-((h - 14) / 4.0) ** 2)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.4))
    a.plot(h, wk + rng.normal(0, 6, 24), "-o", ms=3.5, color=PRIMARY,
           label="weekday")
    a.plot(h, we + rng.normal(0, 5, 24), "-s", ms=3.5, color=ACCENT,
           label="weekend")
    a.set_xlabel("hour of day")
    a.set_ylabel("campus load (kW)")
    a.set_title("(a) Daily load curves", fontsize=9)
    a.legend(fontsize=8, frameon=False)
    kinds = ["Academic", "Residences", "Labs", "Services", "Data centre"]
    vals = [3.4, 2.7, 1.9, 1.1, 2.2]
    b.barh(kinds, vals, color=[PRIMARY, ACCENT, GREEN, SECONDARY, ORANGE])
    for i, v in enumerate(vals):
        b.text(v + 0.06, i, f"{v:.1f}", va="center", fontsize=8)
    b.set_xlabel("annual consumption (GWh)")
    b.set_title("(b) Consumption by building type", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_lab1_energy.png", dpi=150)
    plt.close(fig)


def fig_lab1_waste():
    rng = np.random.default_rng(2)
    m = np.arange(1, 13)
    labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    landfill = 40 + 6 * np.sin(m / 2) + rng.normal(0, 2, 12)
    recycle = 26 + 0.45 * m + rng.normal(0, 2, 12)
    compost = 12 + 2 * np.sin(m / 3) + rng.normal(0, 1, 12)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.4))
    a.bar(labels, landfill, color=SECONDARY, label="landfill")
    a.bar(labels, recycle, bottom=landfill, color=GREEN, label="recycling")
    a.bar(labels, compost, bottom=landfill + recycle, color=ORANGE,
          label="compost")
    a.set_xlabel("month")
    a.set_ylabel("waste (tonnes)")
    a.set_title("(a) Monthly waste by stream", fontsize=9)
    a.legend(fontsize=8, frameon=False)
    rate = 100 * recycle / (landfill + recycle + compost)
    b.plot(labels, rate, "-o", ms=4, color=PRIMARY)
    b.axhline(35, ls="--", color=ACCENT)
    b.text(0.1, 35.6, "target 35%", color=ACCENT, fontsize=8)
    b.set_ylim(0, 50)
    b.set_xlabel("month")
    b.set_ylabel("recycling rate (%)")
    b.set_title("(b) Recycling rate vs target", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_lab1_waste.png", dpi=150)
    plt.close(fig)


def fig_lab2_solar_carbon():
    rng = np.random.default_rng(3)
    m = np.arange(1, 13)
    labels = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    solar = np.array([148, 165, 205, 235, 262, 275, 270, 252, 224, 190, 155,
                      138], float) + rng.normal(0, 8, 12)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.4))
    a.bar(labels, solar, color=ORANGE)
    a.axhline(solar.mean(), ls="--", color=PRIMARY)
    a.text(0.1, solar.mean() + 6, f"mean {solar.mean():.0f} MWh", fontsize=8,
           color=PRIMARY)
    a.set_xlabel("month")
    a.set_ylabel("production (MWh)")
    a.set_title("(a) Solar energy production", fontsize=9)
    sectors = ["Electricity & heat", "Transport", "Industry", "Buildings",
               "Waste"]
    vals = [42, 28, 18, 9, 3]
    b.barh(sectors, vals, color=[PRIMARY, ACCENT, GREEN, SECONDARY, ORANGE])
    for i, v in enumerate(vals):
        b.text(v + 0.7, i, f"{v}%", va="center", fontsize=8)
    b.set_xlim(0, 50)
    b.set_xlabel("share of emissions (%)")
    b.set_title("(b) CO$_2$ emissions by sector", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_lab2_solar_carbon.png", dpi=150)
    plt.close(fig)


def fig_lab3_missing():
    rng = np.random.default_rng(7)
    cols = ["temp", "humid", "pm25", "no2", "water", "occup"]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    miss = rng.random((14, 6))
    for i in range(14):
        for j in range(6):
            if miss[i, j] < 0.12:
                ax.add_patch(plt.Rectangle((j, 13 - i), 1, 1, fc="#ffe3e3",
                            ec=ACCENT, lw=1.4))
                ax.text(j + .5, 13.5 - i, "?", ha="center", va="center",
                        color=ACCENT, fontsize=9)
            else:
                v = rng.integers(10, 90)
                ax.add_patch(plt.Rectangle((j, 13 - i), 1, 1, fc="white",
                            ec=SECONDARY, lw=.6))
                ax.text(j + .5, 13.5 - i, str(v), ha="center", va="center",
                        fontsize=7.5, color="#212529")
    for j, c in enumerate(cols):
        ax.text(j + .5, 14.35, c, ha="center", fontsize=9, weight="bold")
    ax.text(-0.35, 15.0, "day", fontsize=9)
    ax.set_xlim(-0.6, 6.1)
    ax.set_ylim(-0.4, 15.4)
    ax.axis("off")
    ax.set_title("Weather/air-quality matrix: 10 of 84 cells (12%) missing",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_lab3_missing.png", dpi=150)
    plt.close(fig)


def fig_lab3_cleaned():
    rng = np.random.default_rng(11)
    d = np.arange(0, 30)
    true = 38 + 10 * np.sin(d / 4.5)
    raw = true + rng.normal(0, 4.0, 30)
    raw[17] += 45
    raw[22] -= 30
    smooth = np.convolve(np.pad(raw, (1, 1), mode="edge"), np.ones(3) / 3,
                         "valid")
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.plot(d, raw, "o", ms=5, color=SECONDARY, label="raw PM2.5 (noise + 2 outliers)")
    ax.plot(d, smooth, "-", lw=2, color=PRIMARY, label="3-day moving average")
    ax.set_xlabel("day")
    ax.set_ylabel("PM2.5 ($\\mu$g/m$^3$)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig("fig_lab3_cleaned.png", dpi=150)
    plt.close(fig)


def fig_lab3_normalize():
    rng = np.random.default_rng(13)
    raw = rng.lognormal(6.3, 0.55, 1200)  # kWh values ~ 300-3000
    norm = (raw - raw.min()) / (raw.max() - raw.min())
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.2))
    a.hist(raw, bins=30, color=SECONDARY)
    a.set_xlabel("daily consumption (kWh)")
    a.set_ylabel("count")
    a.set_title("(a) Before: kWh scale", fontsize=9)
    b.hist(norm, bins=30, color=PRIMARY)
    b.set_xlabel("normalized value  x' = (x - min) / (max - min)")
    b.set_ylabel("count")
    b.set_title("(b) After: [0, 1] scale", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_lab3_normalize.png", dpi=150)
    plt.close(fig)


def fig_lab3_discretize():
    rng = np.random.default_rng(17)
    vals = rng.uniform(100, 500, 40)
    fig, ax = plt.subplots(figsize=(7.8, 2.8))
    bins = np.linspace(100, 500, 5)
    names = ["Low", "Medium", "High", "Very high"]
    cols = [GREEN, ORANGE, ACCENT, PRIMARY]
    for k in range(4):
        ax.axvspan(bins[k], bins[k + 1], color=cols[k], alpha=0.18)
        ax.text((bins[k] + bins[k + 1]) / 2, 1.35, names[k], ha="center",
                fontsize=9, color=cols[k], weight="bold")
    ax.scatter(vals, np.ones_like(vals), s=42, color=PRIMARY, zorder=3)
    for edge in bins:
        ax.axvline(edge, color=SECONDARY, ls="--", lw=1)
    for i, v in enumerate(vals[:6]):
        ax.text(v, 1.1, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_ylim(0.85, 1.6)
    ax.set_yticks([])
    ax.set_xlabel("daily consumption (kWh), width = (500-100)/4 = 100")
    ax.set_title("Equal-width discretization into 4 bins", fontsize=9)
    fig.tight_layout()
    fig.savefig("fig_lab3_discretize.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    fig_lab1_energy()
    fig_lab1_waste()
    fig_lab2_solar_carbon()
    fig_lab3_missing()
    fig_lab3_cleaned()
    fig_lab3_normalize()
    fig_lab3_discretize()
    print("7 lab figures written.")
