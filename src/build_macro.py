"""
build_macro.py - final modelling dataset: bank panel + target + bank controls + lagged macro and global features.

Run from the project folder (after src/build_panel.py):   python src/build_macro.py
Then, for the EDA charts:                                    python src/eda.py

Follows the revised proposal, Sections 3.5-3.8 and 3.11:
  * one row per bank and forecast origin t; the target is CLR(t+1) of the same bank (clr_next);
  * bank controls are observed at the origin t (Table 3): CLR at t and t-1, NPL ratio, Stage 2 share,
    coverage ratio, log total assets, CET1 ratio, RWA density, loan growth q/q;
  * macro predictors enter at lags 1, 2 and 4 relative to the target quarter t+1 (quarters t, t-1, t-3),
    matched on the bank's head-office country; global controls (Brent in EUR, VIX) at lags 1 and 2.
    Nothing dated t+1 enters; lag-1 values are published before the origin (~45 days after t);
  * monthly and daily series -> quarterly averages (a monthly quarter needs all 3 months);
  * euro-area countries use 3-month Euribor as short rate and get fx_depr_yoy = 0 (zero variance);
  * no imputation: missing predictors (e.g. Norway, Iceland, Liechtenstein rates) stay missing and are imputed
    inside training folds later (Section 3.8). Data are latest vintage (Section 3.6).
  * split by TARGET quarter: train 2018Q4-2021Q4, test 2022Q1-2024Q4, holdout 2025Q1-2025Q2 (Section 3.11).

Outputs (data/processed/):
  macro_country_quarter.csv     country x quarter, unlagged base variables (2010Q1 onwards)
  model_dataset.csv             one row per bank-origin, with target, split, bank controls, lagged features
  model_dataset_dictionary.csv  every column; default features marked
  features_default.txt          default feature list, one per line
  feature_groups.csv            default features by variable family (for grouped SHAP, Section 3.14)
  macro_report.md               splits, effective sample size, variance decomposition, coverage, limitations
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

EUROSTAT_GEO = {"EL": "GR", "UK": "GB"}          # Eurostat codes -> ISO codes used in the bank panel
# year of euro adoption (only entries after 2010 matter for the feature window)
EURO_ENTRY = {"AT": 1999, "BE": 1999, "DE": 1999, "ES": 1999, "FI": 1999, "FR": 1999, "IE": 1999, "IT": 1999,
              "LU": 1999, "NL": 1999, "PT": 1999, "GR": 2001, "SI": 2007, "CY": 2008, "MT": 2008, "SK": 2009,
              "EE": 2011, "LV": 2014, "LT": 2015, "HR": 2023, "BG": 2026}
CURRENCY = {"BG": "BGN", "CZ": "CZK", "DK": "DKK", "HR": "HRK", "HU": "HUF", "PL": "PLN", "RO": "RON", "SE": "SEK",
            "NO": "NOK", "IS": "ISK", "LI": "CHF", "GB": "GBP"}
COUNTRY_LAGS = [1, 2, 4]
GLOBAL_LAGS = [1, 2]
SPLITS = [("train", "2018Q4", "2021Q4"), ("test", "2022Q1", "2024Q4"), ("holdout", "2025Q1", "2025Q2")]

COUNTRY_VARS = {
    "gdp_qoq": ("Real GDP growth, % change on previous quarter, SCA (Eurostat namq_10_gdp)", "%"),
    "gdp_yoy": ("Real GDP growth, % change on same quarter of previous year, SCA (Eurostat namq_10_gdp)", "%"),
    "unemp": ("Unemployment rate, % of labour force, SA, quarterly average (Eurostat une_rt_m)", "%"),
    "d_unemp_qoq": ("Change in unemployment rate vs previous quarter", "pp"),
    "d_unemp_yoy": ("Change in unemployment rate vs same quarter of previous year", "pp"),
    "hicp_yoy": ("HICP all items, annual rate, quarterly average (Eurostat prc_hicp_manr; ECB HICP fills gaps)", "%"),
    "short_rate": ("3-month rate, quarterly average: Euribor for euro-area members, national 3-month money market rate otherwise (ECB FM / Eurostat irt_st_m)", "%"),
    "d_short_rate_yoy": ("Change in short_rate vs same quarter of previous year", "pp"),
    "long_rate": ("10-year government bond yield, convergence criterion, quarterly average (ECB IRS)", "%"),
    "d_long_rate_yoy": ("Change in long_rate vs same quarter of previous year", "pp"),
    "slope": ("Yield-curve slope: long_rate - short_rate", "pp"),
    "real_short_rate": ("Real short rate: short_rate - hicp_yoy (not in the default list: r = 0.82 with hicp_yoy)", "pp"),
    "fx_depr_yoy": ("Local currency depreciation vs EUR, % change of the quarterly average EUR rate (units of local currency per EUR) on a year earlier; positive = depreciation; 0 for euro-area members (ECB EXR)", "%"),
    "is_euro": ("1 if the country is a euro-area member in that quarter", "0/1"),
}
GLOBAL_VARS = {
    "brent_eur": ("Global: Brent crude oil in EUR per barrel = monthly average Brent USD / monthly ECB USD per EUR rate, quarterly average (EIA, ECB EXR)", "EUR/bbl"),
    "brent_usd": ("Global: Brent crude oil price, quarterly average (EIA)", "USD/bbl"),
    "brent_yoy": ("Global: % change of brent_usd on a year earlier", "%"),
    "vix": ("Global: CBOE VIX, quarterly average (Cboe)", "index"),
    "us10y": ("Global: US 10-year Treasury yield, quarterly average (US Treasury). Kept, not in the default list", "%"),
    "d_us10y_yoy": ("Global: change in us10y vs same quarter of previous year", "pp"),
}
BANK_CONTROLS = {
    "clr_t": ("CLR of the bank at origin t (= clr)", "ratio"),
    "clr_tm1": ("CLR of the bank at t-1 (exact previous quarter)", "ratio"),
    "npl_ratio": ("NPL ratio: npl_gross / gross_loans_ac (numerator also covers loans at fair value)", "ratio"),
    "stage2_share": ("Stage 2 share: stage2_loans_ac / gross_loans_ac", "ratio"),
    "coverage_ratio": ("Coverage ratio: accum_impairment_ac / npl_gross", "ratio"),
    "log_total_assets": ("Natural log of total assets (EUR m)", "log EUR m"),
    "cet1_ratio": ("CET1 ratio: cet1 / rwa (transitional)", "ratio"),
    "rwa_density": ("RWA density: rwa / total_assets", "ratio"),
    "loan_growth_qoq": ("Gross loans at amortised cost, % change q/q as a ratio (see structural_break for >20% moves)", "ratio"),
}

# Default feature list (Section 3.7: about 20-25 macro/global predictors chosen by economic reasoning).
DEFAULT_MACRO = [
    "gdp_yoy_L1", "gdp_yoy_L2", "gdp_yoy_L4", "gdp_qoq_L1",
    "unemp_L1", "d_unemp_yoy_L1", "d_unemp_yoy_L2", "d_unemp_yoy_L4",
    "hicp_yoy_L1", "hicp_yoy_L4",
    "short_rate_L1", "d_short_rate_yoy_L1", "long_rate_L1", "slope_L1", "slope_L4",
    "fx_depr_yoy_L1", "fx_depr_yoy_L4",
]
DEFAULT_GLOBAL = ["brent_eur_L1", "brent_eur_L2", "vix_L1", "vix_L2"]
DEFAULT_BANK = list(BANK_CONTROLS)
DEFAULT_FEATURES = DEFAULT_MACRO + DEFAULT_GLOBAL + DEFAULT_BANK

FEATURE_GROUPS = {
    "growth": ["gdp_yoy_L1", "gdp_yoy_L2", "gdp_yoy_L4", "gdp_qoq_L1"],
    "labour_market": ["unemp_L1", "d_unemp_yoy_L1", "d_unemp_yoy_L2", "d_unemp_yoy_L4"],
    "inflation": ["hicp_yoy_L1", "hicp_yoy_L4"],
    "interest_rates": ["short_rate_L1", "d_short_rate_yoy_L1", "long_rate_L1", "slope_L1", "slope_L4"],
    "exchange_rate": ["fx_depr_yoy_L1", "fx_depr_yoy_L4"],
    "global_oil": ["brent_eur_L1", "brent_eur_L2"],
    "global_risk": ["vix_L1", "vix_L2"],
    "bank_persistence": ["clr_t", "clr_tm1"],
    "bank_asset_quality": ["npl_ratio", "stage2_share", "coverage_ratio"],
    "bank_size": ["log_total_assets"],
    "bank_capital": ["cet1_ratio", "rwa_density"],
    "bank_growth": ["loan_growth_qoq"],
}
GROUP_NOTES = {
    "interest_rates": "short_rate_L1 and long_rate_L1 are 0.84 correlated; slope_L1 = long_rate_L1 - short_rate_L1 "
                      "exactly. Interpret SHAP for this family as a group.",
}


def q_index(year, quarter):
    return year * 4 + (quarter - 1)


def qidx_to_period(q):
    return f"{q // 4}Q{q % 4 + 1}"


def period_to_qidx(p):
    return q_index(int(p[:4]), int(p[-1]))


def monthly_to_quarterly(df, geo_col, value_col="OBS_VALUE", min_months=3):
    """Monthly 'YYYY-MM' -> quarterly mean; a quarter is kept only with min_months observations."""
    d = df[[geo_col, "TIME_PERIOD", value_col]].copy()
    d["value"] = pd.to_numeric(d[value_col], errors="coerce")
    d = d.dropna(subset=["value"])
    dt = pd.to_datetime(d["TIME_PERIOD"], format="%Y-%m")
    d["qidx"] = q_index(dt.dt.year, dt.dt.quarter)
    g = d.groupby([geo_col, "qidx"])["value"].agg(["mean", "count"]).reset_index()
    g = g[g["count"] >= min_months]
    return g.rename(columns={geo_col: "country", "mean": "value"})[["country", "qidx", "value"]]


def daily_series(path):
    d = pd.read_csv(path)
    d["value"] = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
    d["date"] = pd.to_datetime(d["TIME_PERIOD"])
    return d.dropna(subset=["value"]).set_index("date")["value"]


def complete_quarters(s_daily):
    """Daily -> quarterly mean, dropping the current incomplete quarter."""
    g = s_daily.groupby(q_index(s_daily.index.year, s_daily.index.quarter)).mean()
    today = pd.Timestamp.today()
    return g[g.index < q_index(today.year, today.quarter)]


def eurostat(name):
    d = pd.read_csv(RAW / "eurostat" / f"{name}.csv")
    d["geo"] = d["geo"].replace(EUROSTAT_GEO)
    return d


def build_global(first, last):
    brent = daily_series(RAW / "fred" / "fred_DCOILBRENTEU.csv")
    vix = daily_series(RAW / "fred" / "fred_VIXCLS.csv")
    us10 = daily_series(RAW / "fred" / "fred_DGS10.csv")
    # Brent in EUR: monthly average USD price / monthly average USD per EUR, then quarterly average of 3 months
    fx = pd.read_csv(RAW / "ecb" / "ecb_fx_rates_vs_eur.csv")
    usd = fx[fx["CURRENCY"] == "USD"].set_index("TIME_PERIOD")["OBS_VALUE"]
    bm = brent.groupby(brent.index.strftime("%Y-%m")).mean()
    be = (bm / usd).dropna().rename("OBS_VALUE").rename_axis("TIME_PERIOD").reset_index()
    be["geo"] = "global"
    brent_eur = monthly_to_quarterly(be, "geo").set_index("qidx")["value"]

    g = pd.DataFrame({"brent_eur": brent_eur, "brent_usd": complete_quarters(brent), "vix": complete_quarters(vix),
                      "us10y": complete_quarters(us10)}).reindex(range(first, last + 1))
    g["brent_yoy"] = (g["brent_usd"] / g["brent_usd"].shift(4) - 1) * 100
    g["d_us10y_yoy"] = g["us10y"] - g["us10y"].shift(4)
    return g.rename_axis("qidx").reset_index()


def build_country_quarter():
    parts = {}
    for var, f in [("gdp_qoq", "eurostat_gdp_growth_qoq"), ("gdp_yoy", "eurostat_gdp_growth_yoy")]:
        d = eurostat(f)
        d["value"] = pd.to_numeric(d["OBS_VALUE"], errors="coerce")
        d["qidx"] = q_index(d["TIME_PERIOD"].str[:4].astype(int), d["TIME_PERIOD"].str[-1].astype(int))
        parts[var] = d.dropna(subset=["value"]).rename(columns={"geo": "country"})[["country", "qidx", "value"]]
    parts["unemp"] = monthly_to_quarterly(eurostat("eurostat_unemployment"), "geo")

    # HICP: Eurostat, ECB HICP dataflow fills missing country-quarters (e.g. 2026, where Eurostat stops)
    h = monthly_to_quarterly(eurostat("eurostat_hicp_inflation"), "geo").merge(
        monthly_to_quarterly(pd.read_csv(RAW / "ecb" / "ecb_hicp_inflation_by_country.csv"), "REF_AREA"),
        on=["country", "qidx"], how="outer", suffixes=("", "_ecb"))
    h["value"] = h["value"].fillna(h["value_ecb"])
    parts["hicp_yoy"] = h[["country", "qidx", "value"]]
    parts["long_rate"] = monthly_to_quarterly(pd.read_csv(RAW / "ecb" / "ecb_long_term_yields_by_country.csv"), "REF_AREA")

    euribor = monthly_to_quarterly(pd.read_csv(RAW / "ecb" / "ecb_euribor_3m.csv"), "REF_AREA").set_index("qidx")["value"]
    national_short = monthly_to_quarterly(eurostat("eurostat_short_rate_3m"), "geo").set_index(["country", "qidx"])["value"]
    fx = monthly_to_quarterly(pd.read_csv(RAW / "ecb" / "ecb_fx_rates_vs_eur.csv"), "CURRENCY").set_index(["country", "qidx"])["value"]

    countries = sorted(set(pd.read_csv(OUT / "bank_panel.csv")["country"]))
    first = q_index(2010, 1)
    today = pd.Timestamp.today()
    last = q_index(today.year, today.quarter) - 1
    grid = pd.MultiIndex.from_product([countries, range(first, last + 1)], names=["country", "qidx"]).to_frame(index=False)
    for var, d in parts.items():
        grid = grid.merge(d.rename(columns={"value": var}), on=["country", "qidx"], how="left")

    grid["is_euro"] = [int(c in EURO_ENTRY and q >= q_index(EURO_ENTRY[c], 1)) for c, q in zip(grid["country"], grid["qidx"])]
    grid["short_rate"] = [euribor.get(q, np.nan) if e else national_short.get((c, q), np.nan)
                          for c, q, e in zip(grid["country"], grid["qidx"], grid["is_euro"])]
    grid["fx_level"] = [np.nan if e or c not in CURRENCY else fx.get((CURRENCY[c], q), np.nan)
                        for c, q, e in zip(grid["country"], grid["qidx"], grid["is_euro"])]

    grid = grid.sort_values(["country", "qidx"])
    lag = lambda col, k: grid.groupby("country")[col].shift(k)      # grid is complete, so shifts are exact quarters
    grid["d_unemp_qoq"] = grid["unemp"] - lag("unemp", 1)
    grid["d_unemp_yoy"] = grid["unemp"] - lag("unemp", 4)
    grid["d_short_rate_yoy"] = grid["short_rate"] - lag("short_rate", 4)
    grid["d_long_rate_yoy"] = grid["long_rate"] - lag("long_rate", 4)
    grid["slope"] = grid["long_rate"] - grid["short_rate"]
    grid["real_short_rate"] = grid["short_rate"] - grid["hicp_yoy"]
    grid["fx_depr_yoy"] = np.where(grid["is_euro"] == 1, 0.0, (grid["fx_level"] / lag("fx_level", 4) - 1) * 100)

    grid = grid.merge(build_global(first, last), on="qidx", how="left")
    grid["period"] = grid["qidx"].map(qidx_to_period)
    return grid[["country", "period", "qidx"] + list(COUNTRY_VARS) + list(GLOBAL_VARS)]


def ratio(a, b):
    """a / b, missing where b is missing or not positive."""
    return np.where(b > 0, a / b.where(b > 0), np.nan)


def build_model_dataset(macro):
    p = pd.read_csv(OUT / "bank_panel.csv", parse_dates=["ref_date"])
    p["qidx"] = q_index(p["ref_date"].dt.year, p["ref_date"].dt.quarter)

    # target: the same bank's CLR in the next quarter (exactly t+1)
    nxt = p[["lei", "qidx", "clr", "clr_bps_ann", "clr_flag", "period"]].copy()
    nxt["qidx"] -= 1
    nxt = nxt.rename(columns={"clr": "clr_next", "clr_bps_ann": "clr_next_bps_ann", "clr_flag": "clr_next_flag",
                              "period": "target_period"})
    p = p.merge(nxt, on=["lei", "qidx"], how="left")
    p["target_period"] = p["target_period"].fillna(p["qidx"].add(1).map(qidx_to_period))
    p["clr_next_flag"] = p["clr_next_flag"].fillna("next_quarter_not_in_panel")
    p["has_target"] = p["clr_next"].notna().astype(int)
    tq = p["target_period"].map(period_to_qidx)
    p["split"] = "none"
    for name, lo, hi in SPLITS:
        p.loc[tq.between(period_to_qidx(lo), period_to_qidx(hi)) & (p["has_target"] == 1), "split"] = name

    # bank controls at origin t
    prev = p[["lei", "qidx", "clr"]].assign(qidx=lambda d: d["qidx"] + 1).rename(columns={"clr": "clr_tm1"})
    p = p.merge(prev, on=["lei", "qidx"], how="left")
    p["clr_t"] = p["clr"]
    p["npl_ratio"] = ratio(p["npl_gross"], p["gross_loans_ac"])
    p["stage2_share"] = ratio(p["stage2_loans_ac"], p["gross_loans_ac"])
    p["coverage_ratio"] = ratio(p["accum_impairment_ac"], p["npl_gross"])
    p["log_total_assets"] = np.log(p["total_assets"].where(p["total_assets"] > 0))
    p["cet1_ratio"] = ratio(p["cet1"], p["rwa"])
    p["rwa_density"] = ratio(p["rwa"], p["total_assets"])

    # macro lags 1, 2, 4 and global lags 1, 2, relative to target t+1 (lag k = quarter t+1-k)
    cvars, gvars = list(COUNTRY_VARS), list(GLOBAL_VARS)
    for k in COUNTRY_LAGS:
        m = macro[["country", "qidx"] + cvars].copy()
        m["qidx"] += k - 1
        p = p.merge(m.rename(columns={v: f"{v}_L{k}" for v in cvars}), on=["country", "qidx"], how="left")
    g = macro.drop_duplicates("qidx")[["qidx"] + gvars]
    for k in GLOBAL_LAGS:
        gk = g.assign(qidx=g["qidx"] + k - 1).rename(columns={v: f"{v}_L{k}" for v in gvars})
        p = p.merge(gk, on="qidx", how="left")
    p["ref_date"] = p["ref_date"].dt.date
    return p


def dictionary(model):
    rows = [
        ("qidx", "Quarter index (year*4 + quarter-1) of the forecast origin t", "int", "derived"),
        ("target_period", "Target quarter t+1", "YYYYQn", "derived"),
        ("clr_next", "TARGET: CLR of the same bank in quarter t+1 (see clr)", "ratio", "bank_panel"),
        ("clr_next_bps_ann", "clr_next x 4 x 10,000", "bps p.a.", "bank_panel"),
        ("clr_next_flag", "clr_flag of quarter t+1, or next_quarter_not_in_panel", "-", "bank_panel"),
        ("has_target", "1 if clr_next is available (modelling sample)", "0/1", "derived"),
        ("split", "train (targets 2018Q4-2021Q4) / test (2022Q1-2024Q4) / holdout (2025Q1-2025Q2) / none (no target)", "-", "derived"),
    ]
    rows += [(k, d, u, "derived from bank_panel at origin t") for k, (d, u) in BANK_CONTROLS.items()]
    for k in COUNTRY_LAGS:
        q = "t" if k == 1 else f"t-{k - 1}"
        rows += [(f"{v}_L{k}", f"{d}. Lag {k} relative to target quarter t+1 = value of quarter {q}", u,
                  "macro_country_quarter.csv") for v, (d, u) in COUNTRY_VARS.items()]
    for k in GLOBAL_LAGS:
        q = "t" if k == 1 else f"t-{k - 1}"
        rows += [(f"{v}_L{k}", f"{d}. Lag {k} relative to target quarter t+1 = value of quarter {q}", u,
                  "macro_country_quarter.csv") for v, (d, u) in GLOBAL_VARS.items()]
    d = pd.DataFrame(rows, columns=["variable", "description", "unit", "source"])
    bank = pd.read_csv(OUT / "bank_panel_dictionary.csv")
    d = pd.concat([bank, d], ignore_index=True)
    d = d[d["variable"].isin(model.columns)]
    d["default_feature"] = d["variable"].isin(DEFAULT_FEATURES).astype(int)
    d["feature_group"] = d["variable"].map({f: g for g, fs in FEATURE_GROUPS.items() for f in fs})
    return d


def variance_decomposition(df, y="clr_next_bps_ann"):
    """Share of target variance explained by cell means (country x target quarter, country, quarter)."""
    d = df.dropna(subset=[y])
    v = d[y]
    tot = ((v - v.mean()) ** 2).sum()
    out = {}
    for name, keys in [("country-quarter", ["country", "target_period"]), ("quarter", ["target_period"]),
                       ("country", ["country"])]:
        cm = d.groupby(keys)[y].transform("mean")
        out[name] = ((cm - v.mean()) ** 2).sum() / tot
    # one-way ANOVA intra-class correlation on country-quarter cells, and effective sample size
    cells = d.groupby(["country", "target_period"])[y]
    n_i, k, N = cells.size(), cells.ngroups, len(d)
    ssb = (n_i * (cells.mean() - v.mean()) ** 2).sum()
    ssw = ((v - d.groupby(["country", "target_period"])[y].transform("mean")) ** 2).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    icc = max((msb - msw) / (msb + (n0 - 1) * msw), 0)
    m = N / k
    out.update({"icc": icc, "cells": k, "N": N, "mean_banks_per_cell": m, "singleton_cells": int((n_i == 1).sum()),
                "n_eff": N / (1 + (m - 1) * icc)})
    return out


def pct(x):
    return f"{100 * x:.1f}%"


def write_report(macro, model, path):
    s = model[model["has_target"] == 1]
    tr = s[s["split"] == "train"]
    L = ["# Modelling dataset: features, splits and coverage\n",
         f"Generated by `src/build_macro.py` on {pd.Timestamp.today():%Y-%m-%d}. "
         f"Default features: `features_default.txt` ({len(DEFAULT_FEATURES)}); families: `feature_groups.csv`.\n",
         "## Design\n",
         "- One row per bank and forecast origin t (`model_dataset.csv`); target `clr_next` = CLR of quarter t+1.",
         "- Bank controls at origin t: CLR at t and t-1, NPL ratio, Stage 2 share, coverage ratio, log total assets, "
         "CET1 ratio, RWA density, loan growth q/q.",
         "- Country macro variables at lags 1, 2, 4 relative to the target quarter (quarters t, t-1, t-3), matched on "
         "the bank's head-office country. Global controls (Brent in EUR, VIX) at lags 1 and 2.",
         "- Monthly series are averaged to quarters (all three months required); daily series likewise. Brent in EUR "
         "= monthly average USD price / monthly ECB USD-per-EUR rate, then averaged over the quarter.",
         "- Euro-area members: short rate = 3-month Euribor; `fx_depr_yoy` = 0.",
         "- All lag-1 values (quarter t) are published before the forecast origin (~45 days after t): no look-ahead. "
         "Data are latest vintage; first-release vintages are a later sensitivity check (Section 3.6).",
         "- No imputation here: missing predictors stay missing, to be imputed inside training folds (Section 3.8).\n",
         "## Default feature list\n",
         f"- Macro, country level ({len(DEFAULT_MACRO)}): {', '.join(DEFAULT_MACRO)}",
         f"- Global ({len(DEFAULT_GLOBAL)}): {', '.join(DEFAULT_GLOBAL)}",
         f"- Bank controls ({len(DEFAULT_BANK)}): {', '.join(DEFAULT_BANK)}",
         "- Kept in the file but not in the default list: `real_short_rate_*` (r = 0.82 with `hicp_yoy_L1`), "
         "`us10y_*`, `brent_usd_*`, `brent_yoy_*`, other lags and changes.",
         "- The country identifier (`country`, Table 3) is in the file; it is encoded inside the model pipeline "
         "(one-hot for linear models), so it is not in the numeric feature list.",
         "- **Collinearity for SHAP and linear models:** `short_rate_L1` and `long_rate_L1` are 0.84 correlated "
         "(group them as `interest_rates` when reading SHAP), and `slope_L1` = `long_rate_L1` - `short_rate_L1` "
         "exactly. Elastic Net and trees cope with this, but the OLS panel ARDL needs one of the three dropped.\n"]

    L.append("## Splits (by target quarter, Section 3.11)\n")
    L.append("| Split | Target quarters | Rows | Banks | Countries | Distinct target quarters |\n|---|---|---|---|---|---|")
    for name, lo, hi in SPLITS:
        d = s[s["split"] == name]
        L.append(f"| {name} | {lo}-{hi} | {len(d):,} | {d['lei'].nunique()} | {d['country'].nunique()} | "
                 f"{d['target_period'].nunique()} |")
    L.append(f"| total | | {len(s):,} | {s['lei'].nunique()} | {s['country'].nunique()} | {s['target_period'].nunique()} |\n")

    vec = tr[DEFAULT_MACRO].round(6).drop_duplicates()
    L.append("## Effective macro sample size, training period only (Section 3.7)\n")
    L.append(f"- Distinct country-quarter cells (country x origin quarter): **{tr.groupby(['country', 'qidx']).ngroups}** "
             f"({tr['country'].nunique()} countries x {tr['qidx'].nunique()} quarters, unbalanced)")
    L.append(f"- Distinct country-level macro feature vectors (default macro features): {len(vec)}")
    L.append(f"- Distinct time periods for common shocks: {tr['target_period'].nunique()}")
    L.append(f"- Training rows per country-quarter cell: mean {len(tr) / tr.groupby(['country', 'qidx']).ngroups:.1f}\n")

    L.append("## Variance decomposition of the target (CLR t+1, annualised bps)\n")
    L.append("Share of the variance of `clr_next` explained by group means; the remainder is bank-specific deviation "
             "from the group mean. Cells with a single bank attribute all their variance to the cell mean, which "
             "inflates the country-quarter share; the winsorised rows cap the 1st/99th percentiles (training "
             "percentiles) because a few extreme bank-quarters dominate raw variance.\n")
    lo, hi = tr["clr_next_bps_ann"].quantile([0.01, 0.99])
    L.append("| Sample | N | Country-quarter means | Bank-specific deviation | Quarter means only | Country means only | "
             "ICC (country-quarter) | Mean banks per cell | Single-bank cells | n_eff |\n|---|---|---|---|---|---|---|---|---|---|")
    for label, d in [("Training, raw", tr), ("Training, winsorised 1/99", tr.assign(clr_next_bps_ann=tr["clr_next_bps_ann"].clip(lo, hi))),
                     ("All targets, raw", s), ("All targets, winsorised 1/99", s.assign(clr_next_bps_ann=s["clr_next_bps_ann"].clip(lo, hi)))]:
        v = variance_decomposition(d)
        L.append(f"| {label} | {v['N']:,} | {pct(v['country-quarter'])} | {pct(1 - v['country-quarter'])} | "
                 f"{pct(v['quarter'])} | {pct(v['country'])} | {v['icc']:.2f} | {v['mean_banks_per_cell']:.1f} | "
                 f"{v['singleton_cells']} of {v['cells']} | {v['n_eff']:,.0f} |")
    L.append("\nn_eff = N / [1 + (m - 1) ICC], with m the mean banks per cell (Section 3.7). The ICC here is computed "
             "on the target itself; the proposal's version uses model residuals and will be recomputed after "
             "modelling.\n")

    L.append(f"## Missingness of the default features (all {len(s):,} rows with a target)\n")
    L.append("| Feature | Group | Missing (all) | Missing (train) | Countries with any missing |\n|---|---|---|---|---|")
    grp = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    for c in DEFAULT_FEATURES:
        miss = s[c].isna()
        cty = sorted(s.loc[miss, "country"].unique())
        cty_txt = ", ".join(cty) if len(cty) <= 10 else f"{len(cty)} countries"
        L.append(f"| {c} | {grp[c]} | {pct(miss.mean())} | {pct(tr[c].isna().mean())} | {cty_txt if cty else '-'} |")
    L.append("\n`clr_tm1` is missing when the bank's CLR at t-1 is missing (first quarters, merger quarters). Bank ratios "
             "are missing for the national-GAAP reporters without IFRS 9 staging.\n")

    L.append("## Gaps by country (country macro variables, quarters needed by the modelling sample)\n")
    need = s.groupby("country")["qidx"].agg(["min", "max"])
    L.append("| Country | Banks with target | Missing base variables |\n|---|---|---|")
    base = [v for v in COUNTRY_VARS if v != "is_euro"]
    for c, (qlo, qhi) in need.iterrows():
        m = macro[(macro["country"] == c) & macro["qidx"].between(qlo - 3, qhi)]
        gaps = [f"{v} ({pct(m[v].isna().mean())})" for v in base if m[v].isna().any()]
        L.append(f"| {c} | {s.loc[s['country'] == c, 'lei'].nunique()} | {', '.join(gaps) if gaps else 'none'} |")
    L.append("")
    L.append("## Limitations\n")
    nil = s[s["country"].isin(["NO", "IS", "LI"])]
    L.append(f"- **Norway, Iceland and Liechtenstein gaps are deliberately not filled.** Norway and Iceland have no "
             "short rate or 10-year yield in the ECB/Eurostat series (so no slope or rate changes either), and "
             "Liechtenstein has no Eurostat or ECB macro series at all. These values stay missing and will be "
             "imputed within training folds with missingness indicators (Section 3.8), which treats these countries "
             f"as if they had typical rates. Affected: {nil['lei'].nunique()} banks, {len(nil)} rows with a target "
             f"({pct(len(nil) / len(s))}), of which {int((nil['split'] == 'train').sum())} in training. A robustness "
             "check can drop these countries.")
    L.append("- Estonia has no 10-year government bond yield before 2020-06; Eurostat's Bulgarian 3-month rate stops "
             "in 2018-06; UK series stop around Brexit (UK banks leave the panel in 2020Q2).")
    L.append("- Macro data are latest vintage, not first release (Section 3.6).")
    L.append("- `cet1_ratio` has a long right tail from public-sector funding agencies with near-zero risk weights "
             "(Kommuninvest, median CET1 ratio about 340%, RWA density 0.5%; Kuntarahoitus about 95%). These are "
             "genuine values; winsorisation fitted on training folds (Section 3.8) handles them for linear models.")
    L.append("- Banks are matched to head-office macro conditions, although large groups lend across borders "
             "(exposure-weighted macro is a planned robustness check, Section 3.6).\n")
    c_tr, c_all = tr[DEFAULT_FEATURES].corr(), s[DEFAULT_FEATURES].corr()
    pairs = [(a, b) for i, a in enumerate(DEFAULT_FEATURES) for b in DEFAULT_FEATURES[i + 1:]
             if max(abs(c_tr.loc[a, b]), abs(c_all.loc[a, b])) > 0.8]
    L.append("## Highly correlated default-feature pairs (|r| > 0.8 in training or in all rows with a target)\n")
    L.append("| Feature A | Feature B | r, training | r, all rows |\n|---|---|---|---|")
    for a, b in sorted(pairs, key=lambda x: -max(abs(c_tr.loc[x]), abs(c_all.loc[x]))):
        L.append(f"| {a} | {b} | {c_tr.loc[a, b]:.2f} | {c_all.loc[a, b]:.2f} |")
    L.append("\nCorrelations shift between periods: `short_rate_L1` vs `long_rate_L1` is about 0.5 in training and 0.84 "
             "over all rows (the 2022-23 rate cycle), while Brent and VIX move together in training "
             "(about -0.9; 13 training quarters, dominated by COVID-19). The global features take only 13 distinct "
             "values in training, so treat `global_oil` and `global_risk` as one source of common-shock information "
             "when reading SHAP. Chart (training rows): `eda/feature_correlation.png`.")
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    macro = build_country_quarter()
    macro.to_csv(OUT / "macro_country_quarter.csv", index=False)
    model = build_model_dataset(macro)
    missing = [f for f in DEFAULT_FEATURES if f not in model.columns]
    assert not missing, f"default features not built: {missing}"
    model.to_csv(OUT / "model_dataset.csv", index=False)
    dictionary(model).to_csv(OUT / "model_dataset_dictionary.csv", index=False)
    (OUT / "features_default.txt").write_text("\n".join(DEFAULT_FEATURES) + "\n", encoding="utf-8")
    pd.DataFrame([{"feature": f, "group": g, "note": GROUP_NOTES.get(g, "")}
                  for g, fs in FEATURE_GROUPS.items() for f in fs]).to_csv(OUT / "feature_groups.csv", index=False)
    write_report(macro, model, OUT / "macro_report.md")

    s = model[model["has_target"] == 1]
    print(f"macro_country_quarter.csv: {len(macro):,} rows, {macro['country'].nunique()} countries, "
          f"{macro['period'].min()} to {macro['period'].max()}")
    print(f"model_dataset.csv: {len(model):,} rows, {model.shape[1]} columns; with target: {len(s):,}")
    print("splits:", s["split"].value_counts().to_dict())
    print(f"default features: {len(DEFAULT_FEATURES)} -> features_default.txt")


if __name__ == "__main__":
    main()
