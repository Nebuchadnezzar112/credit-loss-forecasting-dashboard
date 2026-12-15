"""
eda.py - exploratory charts for the modelling dataset (Section 3.9).

Run from the project folder (after src/build_macro.py):   python src/eda.py

Outputs (data/processed/eda/):
  clr_distribution.png         histogram of usable CLR (annualised bps), central 98% shown, tails counted
  clr_median_by_quarter.png    median CLR per quarter with interquartile band, banks per quarter
  clr_median_by_country.png    small multiples: median CLR per country over time vs the all-bank median
  feature_correlation.png      correlation heatmap of the default features (training rows)
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "eda"

# palette (validated reference palette, light mode): series blue, recessive greys, blue<->red diverging
BLUE, BLUE_WASH, INK, MUTED, GRID, SURF = "#2a78d6", "#2a78d6", "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
REF = "#a3a29b"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#184f95", "#2a78d6", "#9ec5f4", "#f0efec",
                                                           "#f2a5a4", "#e34948", "#a32a2a"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.titlecolor": INK})


def quarter_date(period):
    return pd.PeriodIndex(period.str[:4] + "Q" + period.str[-1], freq="Q").to_timestamp(how="end").normalize()


def title(fig, main, sub):
    fig.text(0.01, 0.985, main, fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.01, 0.94, sub, fontsize=9, color=MUTED, va="top")


def clr_distribution(p):
    v = p["clr_bps_ann"].dropna()
    lo, hi = v.quantile([0.01, 0.99])
    inner = v[v.between(lo, hi)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(top=0.82)
    ax.hist(inner, bins=80, color=BLUE, edgecolor=SURF, linewidth=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    med = v.median()
    ax.axvline(med, color=INK, lw=1)
    ax.text(med, ax.get_ylim()[1] * 0.97, f"  median {med:.0f} bps", color=INK, va="top", fontsize=9)
    ax.set_xlabel("CLR, annualised basis points (quarterly impairment x 4 / previous-quarter gross loans)")
    ax.set_ylabel("Bank-quarters")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    neg = (v < 0).mean()
    title(fig, "Distribution of the Credit Loss Rate",
          f"{len(v):,} usable bank-quarters, 2018Q4-2025Q2; {neg:.1%} negative (net reversals).\n"
          f"Central 98% shown ({lo:.0f} to {hi:.0f} bps); {int((v < lo).sum())} below and {int((v > hi).sum())} "
          f"above, min {v.min():.0f}, max {v.max():.0f} bps.")
    fig.savefig(OUT / "clr_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def clr_by_quarter(p):
    g = p.groupby("period")["clr_bps_ann"].agg(q25=lambda s: s.quantile(.25), med="median",
                                               q75=lambda s: s.quantile(.75), n="count").reset_index()
    g["date"] = quarter_date(g["period"])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    fig.subplots_adjust(top=0.82)
    ax.fill_between(g["date"], g["q25"], g["q75"], color=BLUE_WASH, alpha=0.15, linewidth=0, label="Interquartile range")
    ax.plot(g["date"], g["med"], color=BLUE, lw=2, marker="o", ms=4, label="Median")
    ax.axhline(0, color=MUTED, lw=0.8)
    for lab, d in [("COVID-19\nprovisioning", "2020-06-30"), ("overlay\nreleases", "2021-06-30"), ("rate\ncycle", "2022-09-30")]:
        ax.axvline(pd.Timestamp(d), color=REF, lw=0.8)
        ax.text(pd.Timestamp(d), ax.get_ylim()[1], " " + lab, fontsize=7.5, color=MUTED, va="top")
    pk = g.loc[g["med"].idxmax()]
    ax.annotate(f"{pk['med']:.0f} bps", (pk["date"], pk["med"]), xytext=(8, 4), textcoords="offset points",
                fontsize=8.5, color=INK)
    ax.set_ylabel("CLR, annualised bps")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.02), ncol=2, fontsize=8.5)
    title(fig, "Median Credit Loss Rate by quarter",
          f"Usable bank-quarters per quarter: {g['n'].min()}-{g['n'].max()}. Band = 25th to 75th percentile across banks.")
    fig.savefig(OUT / "clr_median_by_quarter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def clr_by_country(p):
    p = p.copy()
    p["date"] = quarter_date(p["period"])
    allmed = p.groupby("date")["clr_bps_ann"].median()
    banks = p.groupby("country")["lei"].nunique()
    countries = banks.sort_values(ascending=False).index.tolist()
    ncol = 6
    nrow = int(np.ceil(len(countries) / ncol))
    med = p.groupby(["country", "date"])["clr_bps_ann"].median()
    ylo, yhi = med.quantile(0.02), med.quantile(0.98)
    pad = 0.08 * (yhi - ylo)
    ylo, yhi = ylo - pad, yhi + pad
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 2.1 * nrow + 1.1), sharex=True, sharey=True)
    fig.subplots_adjust(top=1 - 1.0 / (2.1 * nrow + 1.1), hspace=0.55, wspace=0.12)
    full = pd.date_range(allmed.index.min(), allmed.index.max(), freq="QE")
    clipped = []
    for ax, c in zip(axes.flat, countries):
        s = med.loc[c].reindex(full)
        ax.plot(allmed.index, allmed.values, color=REF, lw=1.2)
        ax.plot(s.index, s.values.clip(ylo, yhi), color=BLUE, lw=2)
        if (s > yhi).any() or (s < ylo).any():
            clipped.append(c)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_ylim(ylo, yhi)
        ax.set_title(f"{c}  ({banks[c]} bank{'s' if banks[c] > 1 else ''})", loc="left", fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%y"))
    for ax in list(axes.flat)[len(countries):]:
        ax.axis("off")
    fig.text(0.01, 1 - 0.15 / (2.1 * nrow + 1.1), "Median Credit Loss Rate by country (annualised bps)",
             fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.01, 1 - 0.55 / (2.1 * nrow + 1.1),
             "Blue: median across the country's banks; grey: median across all banks. Countries ordered by number of "
             f"banks; shared y-axis, values outside {ylo:.0f} to {yhi:.0f} bps are clipped"
             + (f" ({', '.join(clipped)})." if clipped else "."), fontsize=9, color=MUTED, va="top")
    fig.savefig(OUT / "clr_median_by_country.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def feature_correlation(m, features, groups):
    tr = m[m["split"] == "train"]
    c = tr[features].corr()
    n = len(features)
    fig, ax = plt.subplots(figsize=(13, 11.5))
    fig.subplots_adjust(top=0.9)
    im = ax.imshow(c.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(n), features, rotation=90, fontsize=8)
    ax.set_yticks(range(n), features, fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color=SURF, lw=1.5)
    ax.tick_params(which="minor", length=0)
    for i in range(n):
        for j in range(n):
            v = c.values[i, j]
            if i != j and abs(v) >= 0.5:
                ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center", fontsize=6.5,
                        color="white" if abs(v) >= 0.75 else INK)
    # family boundaries
    fam = [groups.get(f, "") for f in features]
    for k in range(1, n):
        if fam[k] != fam[k - 1]:
            ax.axhline(k - 0.5, color=INK, lw=0.8)
            ax.axvline(k - 0.5, color=INK, lw=0.8)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Pearson correlation")
    cb.outline.set_visible(False)
    fig.text(0.01, 0.975, "Correlation of the default features", fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.01, 0.95, f"Training rows (targets 2018Q4-2021Q4, n = {len(tr):,}, pairwise complete). Values shown "
             "where |r| >= 0.5; lines separate variable families (feature_groups.csv).", fontsize=9, color=MUTED, va="top")
    fig.savefig(OUT / "feature_correlation.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(PROC / "bank_panel.csv")
    p = p[p["clr_flag"] == "ok"]
    m = pd.read_csv(PROC / "model_dataset.csv")
    features = (PROC / "features_default.txt").read_text(encoding="utf-8").split()
    groups = pd.read_csv(PROC / "feature_groups.csv").set_index("feature")["group"].to_dict()
    clr_distribution(p)
    clr_by_quarter(p)
    clr_by_country(p)
    feature_correlation(m, features, groups)
    print(f"EDA charts written to {OUT}")


if __name__ == "__main__":
    main()
