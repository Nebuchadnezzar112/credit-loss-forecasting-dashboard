"""
build_panel.py - bank-quarter panel and Credit Loss Rate (CLR) from the EBA Transparency Exercise.

Run from the project folder:   python src/build_panel.py
Re-running is safe: all outputs in data/processed/ are rebuilt from data/raw/.

Follows the revised proposal, Sections 3.3-3.7:
  CLR(i,t) = quarterly impairment flow(i,t) / gross loans and advances at amortised cost(i,t-1)
  * numerator: FINREP F 02.00 'impairment or (-) reversal of impairment on financial assets not measured at
    FVTPL' (YTD in the P&L template), differenced to quarterly flows on each bank's own fiscal calendar
    (n_quarters field); positive = cost (this is already the EBA sign; checked below).
  * denominator: gross carrying amount of loans and advances at amortised cost = Stage 1 + 2 + 3
    (the template has no total row), previous quarter.
  * negative CLRs (reversals) are kept; CLR is set to missing (with a flag) when the previous quarter is missing,
    or gross loans move by more than 20% q/q (possible merger -> structural_break = 1).
  * when the same bank and date appear in two releases the later release is kept and >1% differences flagged.

Outputs (data/processed/):
  bank_panel.csv, bank_panel_dictionary.csv, feasibility_report.md, reconciliation.png, reconciliation_country_quarter.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
EBA = RAW / "eba"
OUT = ROOT / "data" / "processed"

# (release label, folder, tr_oth file, tr_cre file, metadata, dictionary, item prefix). Order = release order.
RELEASES = [
    ("TE2019", "2019", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "19"),
    ("TE2020S", "2020", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "20"),        # Dec 2019 data
    ("TE2020A", "2020", "tr_oth_2.csv", "tr_cre_2.csv", "TR_Metadata_2.xlsx", "SDD_2.xlsx", "20"),  # Jun 2020 data
    ("TE2021", "2021", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "21"),
    ("TE2022", "2022", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "22"),
    ("TE2023", "2023", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "23"),
    ("TE2024", "2024", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "24"),
    ("TE2025", "2025", "tr_oth.csv", "tr_cre.csv", "TR_Metadata.xlsx", "SDD.xlsx", "25"),
]

# variable -> (item suffix, file, how, expected label start). Full code = release prefix + suffix.
ITEMS = {
    "impairment_ytd":      ("20324", "oth", "total", "(Impairment or (-) reversal of impairment on financial assets not measured at fair value"),
    "impairment_ac_ytd":   ("20326", "oth", "total", "(Financial assets at amortised cost)"),
    "gross_loans_ac":      ("21019", "oth", "stages123", "Gross carrying amount: Financial assets at amortised cost, Loans and advances"),
    "stage2_loans_ac":     ("21019", "oth", "stage2", "Gross carrying amount: Financial assets at amortised cost, Loans and advances"),
    "stage3_loans_ac":     ("21019", "oth", "stage3", "Gross carrying amount: Financial assets at amortised cost, Loans and advances"),
    "accum_impairment_ac": ("21029", "oth", "stages123_neg", "Accumulated impairment: Financial assets at amortised cost, Loans and advances"),
    "npl_gross":           ("20603", "cre", "nonperforming", "Gross carrying amount on Loans and advances (including at amortised cost"),
    "cet1":                ("20102", "oth", "total", "COMMON EQUITY TIER 1 CAPITAL (net of deductions and after applying transitional"),
    "rwa":                 ("20138", "oth", "total", "TOTAL RISK EXPOSURE AMOUNT"),
    "total_assets":        ("21010", "oth", "total", "Total Assets"),
}
CORE_VARS = ["impairment_ytd", "gross_loans_ac", "stage2_loans_ac", "npl_gross", "accum_impairment_ac",
             "cet1", "rwa", "total_assets"]
RESTATE_TOL = 0.01      # >1% difference between releases = restatement flag
MERGER_TOL = 0.20       # >20% q/q change in gross loans = structural break
MIN_RUN = 12            # feasibility gate: consecutive usable CLR quarters


def num(s):
    """EBA amounts: 2019 uses thousands separators ('68,350.1168'); later releases plain decimals."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip(), errors="coerce")


def read_dictionary(path):
    raw = pd.read_excel(path, header=None)
    hdr = raw.index[raw.apply(lambda r: "Item" in r.values and "Label" in r.values, axis=1)][0]
    d = raw.iloc[hdr + 1:].copy()
    d.columns = raw.iloc[hdr]
    d = d.dropna(subset=["Item"])
    d["Item"] = d["Item"].astype(str).str.replace(r"\.0$", "", regex=True)
    return d.set_index("Item")["Label"].astype(str)


def read_bank_list(path):
    """First sheet of TR_Metadata: LEI, name, country, financial year end."""
    raw = pd.read_excel(path, sheet_name=0, header=None)
    hdr = raw.index[raw.apply(lambda r: any("LEI" in str(v) for v in r.values) and "Name" in r.values, axis=1)][0]
    d = raw.iloc[hdr + 1:].copy()
    d.columns = [str(c) for c in raw.iloc[hdr]]
    lei_col = next(c for c in d.columns if c.replace(" ", "_") == "LEI_Code")
    cty_col = next(c for c in d.columns if c in ("Country code", "Country"))
    fy_col = next((c for c in d.columns if c in ("Financial year end", "Fin_year_end")), None)
    out = pd.DataFrame({"lei": d[lei_col].astype(str).str.strip(), "bank_name": d["Name"].astype(str).str.strip(),
                        "meta_country": d[cty_col].astype(str).str.strip(),
                        "fin_year_end": d[fy_col].astype(str).str.strip() if fy_col else np.nan})
    return out[out.lei.str.fullmatch(r"[A-Z0-9]{20}")]


def check_labels(release, sdd, prefix):
    rows = []
    for var, (suffix, _, _, expected) in ITEMS.items():
        code = prefix + suffix
        label = sdd.get(code, "")
        ok = label.strip().lower().startswith(expected.lower())
        rows.append({"release": release, "variable": var, "item": code, "label": label, "label_matches": ok})
        if not ok:
            sys.exit(f"STOP: {release} item {code} label '{label}' does not match expected '{expected}'")
    return rows


def read_oth(path, prefix):
    codes = {prefix + v[0] for v in ITEMS.values() if v[1] == "oth"}
    d = pd.read_csv(path, dtype=str, encoding="latin-1")
    d = d[d["Item"].isin(codes)].copy()
    for c in ("ASSETS_FV", "Exposure", "Financial_instruments"):        # dimensions that must be 'no breakdown'
        if c in d:
            d = d[d[c] == "0"]
    d["Amount"] = num(d["Amount"])
    d["n_quarters"] = pd.to_numeric(d.get("n_quarters"), errors="coerce")
    return d


def read_cre_npl(path, prefix):
    code = prefix + ITEMS["npl_gross"][0]
    parts = []
    for ch in pd.read_csv(path, dtype=str, encoding="latin-1", chunksize=1_000_000):
        ch = ch[(ch["Item"] == code) & (ch["Perf_Status"] == "2")]
        for c in ("Portfolio", "Country", "Country_rank", "Exposure", "Status", "NACE_codes", "Financial_instruments"):
            if c in ch:
                ch = ch[ch[c] == "0"]
        parts.append(ch[["LEI_Code", "NSA", "Period", "Amount"]])
    d = pd.concat(parts)
    d["Amount"] = num(d["Amount"])
    return d


def extract_release(rel):
    label, folder, oth_f, cre_f, meta_f, sdd_f, prefix = rel
    base = EBA / folder
    sdd = read_dictionary(base / sdd_f)
    label_rows = check_labels(label, sdd, prefix)
    oth = read_oth(base / oth_f, prefix)
    cre = read_cre_npl(base / cre_f, prefix)

    key = ["LEI_Code", "NSA", "Period"]
    frames = []
    for var, (suffix, src, how, _) in ITEMS.items():
        code = prefix + suffix
        if src == "cre":
            grp = cre.groupby(key)["Amount"]
            dup = grp.size().gt(1).sum()
            if dup:
                print(f"   WARNING {label} {var}: {dup} bank-dates with >1 NPL row after filtering (summed)")
            v = grp.sum(min_count=1).rename(var).reset_index()
        else:
            x = oth[oth["Item"] == code]
            if how == "total":
                x = x[x["ASSETS_Stages"] == "0"]
                if x.duplicated(key).any():
                    sys.exit(f"STOP: duplicate rows for {label} {code}")
                v = x[key + ["Amount"]].rename(columns={"Amount": var})
                if var == "impairment_ytd":
                    v = v.merge(x[key + ["n_quarters"]], on=key)
            elif how.startswith("stages123"):
                x = x[x["ASSETS_Stages"].isin(["1", "2", "3"])]
                v = x.groupby(key)["Amount"].sum(min_count=1).rename(var).reset_index()
                if how.endswith("_neg"):
                    v[var] = -v[var]            # reported as negative balances; positive = allowance
            else:                               # single stage
                v = x[x["ASSETS_Stages"] == how[-1]][key + ["Amount"]].rename(columns={"Amount": var})
        frames.append(v.set_index(key))
    wide = pd.concat(frames, axis=1).reset_index()
    # national-GAAP reporters (e.g. HASPA, S-Finanzgruppe) fill every IFRS 9 stage with 0: treat as not reported
    no_staging = wide["gross_loans_ac"].eq(0)
    wide.loc[no_staging, ["gross_loans_ac", "stage2_loans_ac", "stage3_loans_ac", "accum_impairment_ac"]] = np.nan
    wide["release"] = label
    wide["release_order"] = [r[0] for r in RELEASES].index(label)
    banks = read_bank_list(base / meta_f)
    banks["release"] = label
    print(f"   {label}: {wide.LEI_Code.nunique()} LEIs, periods {sorted(wide.Period.unique())}")
    return wide, banks, label_rows


def combine_releases(wide):
    """Keep the later release for duplicated bank-dates; flag >1% differences."""
    wide = wide.sort_values(["LEI_Code", "Period", "release_order"])
    vals = list(ITEMS)
    dup_mask = wide.duplicated(["LEI_Code", "Period"], keep=False)
    restate = []
    for (lei, per), g in wide[dup_mask].groupby(["LEI_Code", "Period"]):
        later, earlier = g.iloc[-1], g.iloc[-2]
        changed = []
        for v in vals:
            a, b = earlier[v], later[v]
            if pd.notna(a) and pd.notna(b) and abs(a - b) > RESTATE_TOL * max(abs(a), abs(b), 1e-9):
                changed.append(v)
            elif pd.isna(a) != pd.isna(b):
                changed.append(v + "(availability)")
        restate.append({"LEI_Code": lei, "Period": per, "restated_vars": ";".join(changed),
                        "earlier_release": earlier["release"]})
    panel = wide.drop_duplicates(["LEI_Code", "Period"], keep="last").copy()
    panel["n_releases"] = panel.merge(wide.groupby(["LEI_Code", "Period"]).size().rename("n").reset_index(),
                                      on=["LEI_Code", "Period"])["n"].values
    if restate:
        r = pd.DataFrame(restate)
        panel = panel.merge(r[["LEI_Code", "Period", "restated_vars"]], on=["LEI_Code", "Period"], how="left")
    else:
        panel["restated_vars"] = np.nan
    panel["restated"] = panel["restated_vars"].fillna("").ne("").astype(int)
    return panel, len(restate)


def quarterly_flows(p):
    """YTD -> quarterly flow on the bank's own fiscal calendar, using the n_quarters field."""
    p = p.sort_values(["lei", "ref_date"]).copy()
    p["qidx"] = p["ref_date"].dt.year * 4 + (p["ref_date"].dt.month - 1) // 3
    prev = p[["lei", "qidx", "n_quarters", "impairment_ytd", "impairment_ac_ytd", "gross_loans_ac"]].copy()
    prev["qidx"] += 1
    p = p.merge(prev, on=["lei", "qidx"], how="left", suffixes=("", "_prevq"))
    p["has_prev_quarter"] = p["n_quarters_prevq"].notna() | p["gross_loans_ac_prevq"].notna() | p["impairment_ytd_prevq"].notna()

    first = p["n_quarters"] == 1
    chain_ok = p["n_quarters_prevq"] == p["n_quarters"] - 1
    for v in ("impairment", "impairment_ac"):
        ytd, ytd_prev = p[f"{v}_ytd"], p[f"{v}_ytd_prevq"]
        p[f"{v}_q"] = np.where(first, ytd, np.where(chain_ok, ytd - ytd_prev, np.nan))
    p["ytd_status"] = np.select(
        [p["impairment_ytd"].isna(), p["n_quarters"].isna(), first, chain_ok & p["impairment_ytd_prevq"].notna()],
        ["missing_ytd", "missing_n_quarters", "q1_of_fiscal_year", "differenced"], default="previous_ytd_unavailable")
    return p


def build_clr(p):
    p = p.rename(columns={"gross_loans_ac_prevq": "gross_loans_ac_prev"})
    p["loan_growth_qoq"] = p["gross_loans_ac"] / p["gross_loans_ac_prev"] - 1
    p["structural_break"] = (p["loan_growth_qoq"].abs() > MERGER_TOL).astype(int)
    conds = [
        p["impairment_q"].isna() & ~p["has_prev_quarter"] & (p["n_quarters"] != 1),
        p["impairment_q"].isna(),
        ~p["has_prev_quarter"],
        p["gross_loans_ac_prev"].isna(),
        p["gross_loans_ac_prev"] <= 0,
        p["gross_loans_ac"].isna(),
        p["structural_break"] == 1,
    ]
    flags = ["no_prev_quarter", "no_impairment_flow", "no_prev_quarter", "missing_prev_loans", "nonpositive_prev_loans",
             "no_current_loans_merger_check_impossible", "loan_jump_gt20pct"]
    p["clr_flag"] = np.select(conds, flags, default="ok")
    ok = p["clr_flag"] == "ok"
    p["clr"] = np.where(ok, p["impairment_q"] / p["gross_loans_ac_prev"], np.nan)
    p["clr_ac"] = np.where(ok, p["impairment_ac_q"] / p["gross_loans_ac_prev"], np.nan)
    p["clr_bps_ann"] = p["clr"] * 4 * 10_000
    p["clr_ac_bps_ann"] = p["clr_ac"] * 4 * 10_000
    return p


def longest_run(qidx):
    q = np.sort(np.asarray(qidx))
    if len(q) == 0:
        return 0
    best = cur = 1
    for a, b in zip(q[:-1], q[1:]):
        cur = cur + 1 if b == a + 1 else 1
        best = max(best, cur)
    return best


DICTIONARY = [
    ("lei", "Legal Entity Identifier (bank key across releases)", "-", "EBA TR_Metadata / CSV"),
    ("bank_name", "Bank name (latest release in which the bank appears)", "-", "EBA TR_Metadata bank list"),
    ("country", "Country of the reporting bank (NSA column, head office)", "ISO-2", "EBA CSV 'NSA'"),
    ("period", "Reference quarter", "YYYYQn", "EBA 'Period'"),
    ("ref_date", "Reference date (quarter end)", "date", "EBA 'Period'"),
    ("release", "Transparency Exercise release the row is taken from (latest available)", "-", "derived"),
    ("n_releases", "Number of releases reporting this bank-date", "count", "derived"),
    ("restated", "1 if the bank-date appears in two releases and any variable differs by >1%", "0/1", "derived"),
    ("restated_vars", "Variables that differ by >1% between releases", "-", "derived"),
    ("fin_year_end", "Financial year end from the bank list", "-", "EBA TR_Metadata"),
    ("n_quarters", "Number of quarters in the YTD P&L figure (fiscal calendar)", "count", "EBA CSV 'n_quarters'"),
    ("impairment_ytd", "Impairment or (-) reversal of impairment on financial assets not measured at FVTPL, year to date; positive = cost", "EUR m", "item XX20324 (tr_oth, P&L)"),
    ("impairment_q", "Quarterly impairment flow (YTD differenced on fiscal calendar); positive = cost. CLR numerator", "EUR m", "derived from XX20324"),
    ("impairment_ac_ytd", "Of which: financial assets at amortised cost, year to date (sensitivity)", "EUR m", "item XX20326 (tr_oth, P&L)"),
    ("impairment_ac_q", "Quarterly flow of impairment_ac_ytd (sensitivity numerator)", "EUR m", "derived from XX20326"),
    ("ytd_status", "How impairment_q was derived: q1_of_fiscal_year / differenced / previous_ytd_unavailable / missing_ytd / missing_n_quarters", "-", "derived"),
    ("gross_loans_ac", "Gross carrying amount of loans and advances at amortised cost, Stage 1+2+3", "EUR m", "item XX21019 (tr_oth, Assets), ASSETS_Stages 1-3 summed"),
    ("gross_loans_ac_prev", "gross_loans_ac at the end of the previous quarter. CLR denominator", "EUR m", "derived"),
    ("loan_growth_qoq", "gross_loans_ac / gross_loans_ac_prev - 1", "ratio", "derived"),
    ("stage2_loans_ac", "Gross carrying amount, loans and advances at amortised cost, Stage 2", "EUR m", "item XX21019, ASSETS_Stages = 2"),
    ("stage3_loans_ac", "Gross carrying amount, loans and advances at amortised cost, Stage 3", "EUR m", "item XX21019, ASSETS_Stages = 3"),
    ("npl_gross", "Non-performing loans and advances, gross carrying amount (amortised cost and fair value)", "EUR m", "item XX20603 (tr_cre, NPE), Perf_Status = 2, other dimensions = 0"),
    ("accum_impairment_ac", "Accumulated impairment on loans and advances at amortised cost, Stage 1+2+3, sign flipped (positive = allowance)", "EUR m", "item XX21029 (tr_oth, Assets)"),
    ("cet1", "Common Equity Tier 1 capital (transitional)", "EUR m", "item XX20102 (tr_oth, Capital)"),
    ("rwa", "Total risk exposure amount", "EUR m", "item XX20138 (tr_oth, Capital)"),
    ("total_assets", "Total assets", "EUR m", "item XX21010 (tr_oth, Assets)"),
    ("structural_break", "1 if |loan_growth_qoq| > 20% (possible merger / perimeter change)", "0/1", "derived"),
    ("clr_flag", "ok, or reason CLR is missing: no_prev_quarter / no_impairment_flow / missing_prev_loans / nonpositive_prev_loans / no_current_loans_merger_check_impossible / loan_jump_gt20pct", "-", "derived"),
    ("clr", "Credit Loss Rate = impairment_q / gross_loans_ac_prev (quarterly, decimal). Negative = net reversal", "ratio", "derived"),
    ("clr_bps_ann", "clr x 4 x 10,000", "bps p.a.", "derived"),
    ("clr_ac", "Sensitivity CLR with amortised-cost-only numerator (impairment_ac_q / gross_loans_ac_prev)", "ratio", "derived"),
    ("clr_ac_bps_ann", "clr_ac x 4 x 10,000", "bps p.a.", "derived"),
]


def reconcile(panel):
    """Country-quarter aggregates vs ECB SUP cost of risk (percent, annualised, YTD basis)."""
    ecb = pd.read_csv(RAW / "ecb" / "ecb_cost_of_risk_by_country.csv")
    ecb = ecb.rename(columns={"REF_AREA": "country", "TIME_PERIOD": "period_ecb", "OBS_VALUE": "ecb_cor_pct"})
    ecb["period"] = ecb["period_ecb"].str.replace("-", "", regex=False)
    ecb = ecb[["country", "period", "ecb_cor_pct"]].dropna()

    u = panel[panel["clr_flag"] == "ok"]
    q = u.groupby(["country", "period"]).agg(imp=("impairment_q", "sum"), den=("gross_loans_ac_prev", "sum"),
                                              n_banks=("lei", "nunique")).reset_index()
    q["eba_quarterly_ann_pct"] = q["imp"] / q["den"] * 4 * 100
    # YTD-annualised basis (as in ECB SBS): calendar-year banks with YTD impairment and current gross loans
    y = panel[(panel["n_quarters"] == ((panel["ref_date"].dt.month - 1) // 3 + 1)) &
              panel["impairment_ytd"].notna() & panel["gross_loans_ac"].gt(0)].copy()
    y["imp_ann"] = y["impairment_ytd"] * 4 / y["n_quarters"]
    y = y.groupby(["country", "period"]).agg(imp_ann=("imp_ann", "sum"), gl=("gross_loans_ac", "sum")).reset_index()
    y["eba_ytd_ann_pct"] = y["imp_ann"] / y["gl"] * 100
    # trailing four-quarter basis: sum of the last 4 quarterly flows (4 consecutive quarters) / current gross loans
    t = panel.sort_values(["lei", "qidx"]).copy()
    t["imp4"] = t.groupby("lei")["impairment_q"].transform(lambda s: s.rolling(4).sum())
    t.loc[t.groupby("lei")["qidx"].diff(3) != 3, "imp4"] = np.nan
    t = t[t["imp4"].notna() & t["gross_loans_ac"].gt(0)]
    t = t.groupby(["country", "period"]).agg(imp4=("imp4", "sum"), gl=("gross_loans_ac", "sum")).reset_index()
    t["eba_trailing4q_pct"] = t["imp4"] / t["gl"] * 100
    m = q.merge(y[["country", "period", "eba_ytd_ann_pct", "imp_ann", "gl"]], on=["country", "period"], how="outer")
    m = m.merge(t[["country", "period", "eba_trailing4q_pct"]], on=["country", "period"], how="outer")
    m = m.merge(ecb, on=["country", "period"], how="inner")
    # SSM-wide: EBA banks in SSM countries vs ECB B01
    ssm = m[m["country"] != "B01"].groupby("period")[["imp_ann", "gl"]].sum()
    ssm["eba_ytd_ann_pct"] = ssm["imp_ann"] / ssm["gl"] * 100
    ssm_t = t[t["country"].isin(set(ecb["country"]) - {"B01"})].groupby("period")[["imp4", "gl"]].sum()
    ssm["eba_trailing4q_pct"] = ssm_t["imp4"] / ssm_t["gl"] * 100
    ssm = ssm.join(ecb[ecb["country"] == "B01"].set_index("period")["ecb_cor_pct"], how="inner").reset_index()
    m = m[m["country"] != "B01"].drop(columns=["imp_ann", "gl"])
    return m, ssm


def plot_reconciliation(m, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    EBA_C, ECB_C, INK, MUTED, GRID, SURF = "#2a78d6", "#eb6834", "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURF, "axes.facecolor": SURF})
    d = m.dropna(subset=["eba_ytd_ann_pct", "ecb_cor_pct"]).copy()
    d["date"] = pd.PeriodIndex(d["period"].str[:4] + "Q" + d["period"].str[-1], freq="Q").to_timestamp(how="end")
    countries = sorted(d["country"].unique())
    ncol = 5
    nrow = int(np.ceil(len(countries) / ncol))
    fig = plt.figure(figsize=(13, 3.2 + 2.0 * nrow))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1.6] + [1] * nrow, hspace=0.65, wspace=0.28)

    ax = fig.add_subplot(gs[0, :2])
    ax.scatter(d["ecb_cor_pct"], d["eba_ytd_ann_pct"], s=14, color=EBA_C, alpha=0.6, edgecolor=SURF, linewidth=0.5)
    lim = [min(d["ecb_cor_pct"].min(), d["eba_ytd_ann_pct"].min()), max(d["ecb_cor_pct"].max(), d["eba_ytd_ann_pct"].max())]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax.text(lim[1], lim[1], "  45°", color=MUTED, va="center", fontsize=8)
    r = d["ecb_cor_pct"].corr(d["eba_ytd_ann_pct"])
    ax.set_xlabel("ECB SUP cost of risk, % p.a.")
    ax.set_ylabel("EBA bank-level aggregate, % p.a. (YTD basis)")
    ax.set_title(f"Country-quarters: r = {r:.2f}, n = {len(d)}", loc="left", fontsize=10, color=INK)
    ax.grid(color=GRID, lw=0.6)

    ax0 = fig.add_subplot(gs[0, 2:])
    ax0.axis("off")
    ax0.text(0, 0.85, "Reconciliation: aggregated bank-level CLR vs ECB SUP cost of risk",
             fontsize=13, color=INK, weight="bold", transform=ax0.transAxes)
    ax0.text(0, 0.55,
             "EBA aggregate = Σ YTD impairment × 4/n_quarters ÷ Σ gross loans at amortised cost,\n"
             "calendar-year banks in the EBA Transparency Exercise, by head-office country.\n"
             "ECB = cost of risk of significant institutions by country (SUP), percent, annualised.\n"
             "Samples differ: EBA covers the largest groups at highest consolidation; ECB covers all SIs.",
             fontsize=8.5, color=MUTED, transform=ax0.transAxes, va="top")
    ax0.plot([0.0, 0.06], [0.08, 0.08], color=EBA_C, lw=2, transform=ax0.transAxes)
    ax0.text(0.075, 0.08, "EBA bank-level aggregate", va="center", fontsize=9, color=INK, transform=ax0.transAxes)
    ax0.plot([0.42, 0.48], [0.08, 0.08], color=ECB_C, lw=2, transform=ax0.transAxes)
    ax0.text(0.495, 0.08, "ECB SUP cost of risk", va="center", fontsize=9, color=INK, transform=ax0.transAxes)

    for i, c in enumerate(countries):
        a = fig.add_subplot(gs[1 + i // ncol, i % ncol])
        g = d[d["country"] == c].set_index("date").sort_index()
        full = pd.period_range(g.index.min(), g.index.max(), freq="Q").to_timestamp(how="end").normalize()
        g.index = g.index.normalize()
        g = g.reindex(full).rename_axis("date").reset_index()          # NaN rows break the line at gaps
        a.plot(g["date"], g["ecb_cor_pct"], color=ECB_C, lw=2)
        a.plot(g["date"], g["eba_ytd_ann_pct"], color=EBA_C, lw=2)
        rc = g["ecb_cor_pct"].corr(g["eba_ytd_ann_pct"]) if len(g) > 2 else np.nan
        a.set_title(f"{c}  r = {rc:.2f}" if pd.notna(rc) else c, loc="left", fontsize=9, color=INK)
        a.axhline(0, color=MUTED, lw=0.6)
        a.grid(axis="y", color=GRID, lw=0.6)
        a.tick_params(labelsize=7)
        a.xaxis.set_major_locator(matplotlib.dates.YearLocator(2))
        a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%y"))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pct(x):
    return f"{100 * x:.1f}%"


def write_report(panel, stats, recon, label_rows, path):
    p = panel
    usable = p[p["clr_flag"] == "ok"]
    runs = usable.groupby("lei")["qidx"].apply(longest_run)
    long_banks = runs[runs >= MIN_RUN].index
    bank_cty = p.drop_duplicates("lei", keep="last").set_index("lei")["country"]
    cty_counts = bank_cty.loc[long_banks].value_counts()
    cty_ok = cty_counts[cty_counts >= 2]
    miss = {v: p[v].isna().mean() for v in CORE_VARS + ["impairment_q", "clr"]}
    core_max = max(miss[v] for v in CORE_VARS)

    # target-construction criterion: impairment identifiable and YTD reconcilable
    ident = p["impairment_ytd"].notna().mean()
    # reconcilable = quarterly flow derivable, among bank-quarters that report YTD impairment, excluding each bank's
    # first observation (cannot be differenced by construction unless it is Q1 of the fiscal year)
    first_obs = p["qidx"] == p.groupby("lei")["qidx"].transform("min")
    rep = p[p["impairment_ytd"].notna() & ~first_obs]
    reconcilable = rep["impairment_q"].notna().mean()
    reconcilable_all = p.loc[~first_obs, "impairment_q"].notna().mean()

    recon, ssm = recon
    r_ytd = recon.dropna(subset=["eba_ytd_ann_pct", "ecb_cor_pct"])
    r_q = recon.dropna(subset=["eba_quarterly_ann_pct", "ecb_cor_pct"])
    r_t = recon.dropna(subset=["eba_trailing4q_pct", "ecb_cor_pct"])
    corr_ytd = r_ytd["eba_ytd_ann_pct"].corr(r_ytd["ecb_cor_pct"])
    corr_q = r_q["eba_quarterly_ann_pct"].corr(r_q["ecb_cor_pct"])
    corr_t = r_t["eba_trailing4q_pct"].corr(r_t["ecb_cor_pct"])
    ssm_ytd = ssm["eba_ytd_ann_pct"].corr(ssm["ecb_cor_pct"])
    ssm_t = ssm["eba_trailing4q_pct"].corr(ssm["ecb_cor_pct"])
    by_c = r_ytd.groupby("country").apply(lambda g: g["eba_ytd_ann_pct"].corr(g["ecb_cor_pct"]) if len(g) > 2 else np.nan,
                                          include_groups=False).dropna()

    gates = [
        ("Banks with >= 12 consecutive usable CLR quarters", ">= 80", f"{len(long_banks)}", len(long_banks) >= 80),
        ("Countries with >= 2 such banks", ">= 15", f"{len(cty_ok)}", len(cty_ok) >= 15),
        ("Impairment item identifiable (bank-quarters)", ">= 90%", pct(ident), ident >= 0.9),
        ("YTD differencing reconcilable (reporting bank-quarters, excl. each bank's first quarter)", ">= 90%",
         pct(reconcilable), reconcilable >= 0.9),
        ("Correlation with ECB SUP cost of risk (country-quarter, YTD basis)", "> 0.8", f"{corr_ytd:.2f}", corr_ytd > 0.8),
        ("Missing, worst core variable", "< 20%", pct(core_max), core_max < 0.2),
    ]

    by_year = usable.assign(year=usable["ref_date"].dt.year).groupby("year")["clr_bps_ann"]
    dist = by_year.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99])
    dist["share_negative"] = by_year.apply(lambda s: (s < 0).mean())

    L = []
    L.append("# Feasibility report: EBA bank-quarter panel and Credit Loss Rate\n")
    L.append(f"Generated by `src/build_panel.py` on {pd.Timestamp.today():%Y-%m-%d}. Criteria from Section 3.3 (Table 5) of the revised proposal.\n")
    L.append("## Feasibility gate (Section 3.3)\n")
    L.append("| Criterion | Threshold | Result | Pass |\n|---|---|---|---|")
    for g in gates:
        L.append(f"| {g[0]} | {g[1]} | {g[2]} | {'PASS' if g[3] else 'FAIL'} |")
    L.append("")
    L.append("## Panel size\n")
    L.append(f"- Bank-quarter rows: {len(p):,}")
    L.append(f"- Banks (LEI): {p['lei'].nunique()}")
    L.append(f"- Countries: {p['country'].nunique()} ({', '.join(sorted(p['country'].unique()))})")
    L.append(f"- Quarters: {p['period'].nunique()} ({p['period'].min()} to {p['period'].max()})")
    L.append(f"- Usable CLR observations: {len(usable):,} ({usable['period'].min()} to {usable['period'].max()}), "
             f"{usable['lei'].nunique()} banks")
    L.append(f"- Distinct country-quarter cells with a usable CLR: {usable.groupby(['country', 'period']).ngroups}")
    L.append(f"- Bank-dates in more than one release: {stats['n_dupes']} (restated by >1%: {int(p['restated'].sum())})")
    L.append(f"- Structural breaks (|gross loan change| > 20% q/q): {int(p['structural_break'].sum())} bank-quarters, "
             f"{p.loc[p['structural_break'] == 1, 'lei'].nunique()} banks")
    L.append("")
    L.append(f"## Banks with >= {MIN_RUN} consecutive usable CLR quarters\n")
    L.append(f"{len(long_banks)} of {p['lei'].nunique()} banks. Distribution of the longest run per bank (banks with any usable CLR):\n")
    rc = runs.value_counts().sort_index()
    L.append("| Longest run (quarters) | Banks |\n|---|---|")
    for k, v in rc.items():
        L.append(f"| {k} | {v} |")
    L.append("")
    L.append(f"## Countries with >= 2 such banks: {len(cty_ok)}\n")
    L.append("| Country | Banks with >= 12-quarter run | Banks in panel |\n|---|---|---|")
    allc = bank_cty.value_counts()
    for c in sorted(allc.index):
        L.append(f"| {c} | {int(cty_counts.get(c, 0))} | {int(allc[c])} |")
    L.append("")
    L.append("## Missing values (share of all bank-quarter rows)\n")
    L.append("| Variable | Missing | Core |\n|---|---|---|")
    for v, m in miss.items():
        L.append(f"| {v} | {pct(m)} | {'yes' if v in CORE_VARS else 'derived'} |")
    L.append("\n`impairment_q` and `clr` are missing by construction in each bank's first quarter "
             "(no previous YTD figure or previous loans).\n")
    L.append("Reasons CLR is missing:\n")
    L.append("| clr_flag | Rows |\n|---|---|")
    for k, v in p["clr_flag"].value_counts().items():
        L.append(f"| {k} | {v} |")
    L.append("")
    L.append("## Negative CLRs (net reversals)\n")
    L.append(f"{pct((usable['clr'] < 0).mean())} of usable CLR observations are negative "
             f"({int((usable['clr'] < 0).sum())} of {len(usable)}). They are kept, not floored.\n")
    L.append("## CLR distribution by year (annualised bps)\n")
    cols = ["count", "mean", "1%", "5%", "25%", "50%", "75%", "95%", "99%", "share_negative"]
    L.append("| Year | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1))
    for yr, row in dist[cols].iterrows():
        cells = [f"{int(row['count'])}"] + [f"{row[c]:.0f}" for c in cols[1:-1]] + [pct(row["share_negative"])]
        L.append(f"| {yr} | " + " | ".join(cells) + " |")
    L.append("\nThe tails are wide (see the 1% and 99% columns); per Section 3.4 winsorisation is applied later, "
             "on training data only.\n")
    L.append("## Reconciliation with ECB SUP cost of risk\n")
    L.append("ECB file `ecb_cost_of_risk_by_country.csv`: series SUP Q..W0._Z.I2110._T.SII._Z._Z._Z.PCT.C, "
             "'Cost of risk, Significant institutions', unit **percent** (UNIT_MEASURE = PC, UNIT_MULT = 0), an "
             "annual rate (SSM-wide values 0.4-0.75). The file does not state how flows are accumulated, so three "
             "EBA bases are compared, all loan-weighted aggregates of the banks in each head-office country, in %:\n")
    L.append("1. **YTD (primary)**: Σ YTD impairment × 4/n_quarters ÷ Σ gross loans at amortised cost, calendar-year banks;")
    L.append("2. quarterly flow: Σ quarterly impairment × 4 ÷ Σ previous-quarter gross loans (the CLR definition);")
    L.append("3. trailing four quarters: Σ last-4-quarter impairment ÷ Σ gross loans.\n")
    L.append("| Basis | Country-quarter r | n | SSM-wide r (vs ECB B01, over time) |\n|---|---|---|---|")
    L.append(f"| YTD (primary) | **{corr_ytd:.2f}** | {len(r_ytd)} | {ssm_ytd:.2f} |")
    L.append(f"| Quarterly flow | {corr_q:.2f} | {len(r_q)} | - |")
    L.append(f"| Trailing 4 quarters | {corr_t:.2f} | {len(r_t)} | {ssm_t:.2f} |")
    L.append("")
    L.append("The SSM-wide series fits best on the trailing-four-quarter basis, which suggests ECB SUP smooths flows "
             "over the year; at country-quarter level all bases give similar correlations, so the shortfall against "
             "the 0.8 threshold comes from sample differences within countries, not from the time basis. Note also "
             "that ECB SUP reports negative cost of risk for Greece in 2019-2020 (e.g. -2.27% in 2020Q2), when the "
             "four Greek banks in the EBA panel report large positive impairment.\n")
    L.append(f"- Countries compared: {r_ytd['country'].nunique()}")
    L.append(f"- Median within-country correlation over time (YTD basis): {by_c.median():.2f} "
             f"(range {by_c.min():.2f} to {by_c.max():.2f})")
    L.append(f"- Mean level: EBA {r_ytd['eba_ytd_ann_pct'].mean():.2f}% vs ECB {r_ytd['ecb_cor_pct'].mean():.2f}%")
    L.append("\nChart: `reconciliation.png`; data: `reconciliation_country_quarter.csv`. Differences are expected because "
             "the samples differ: the EBA panel holds the largest groups at their highest level of consolidation, "
             "mapped to the head-office country, while ECB SUP aggregates all significant institutions per country.\n")
    L.append("Within-country correlation (YTD basis):\n")
    L.append("| Country | r | Quarters |\n|---|---|---|")
    for c, v in by_c.sort_values().items():
        L.append(f"| {c} | {v:.2f} | {int((r_ytd['country'] == c).sum())} |")
    L.append("")
    L.append("## Construction notes\n")
    L.append(f"- Impairment is missing for {pct(1 - ident)} of bank-quarters: banks that do not report the IFRS P&L and "
             "Assets templates (national-GAAP reporters such as Münchener Hypothekenbank, apoBank, Spuerkeess, and "
             "US-owned dealer subsidiaries). Gross loans are missing for the same rows. Counting those banks, and "
             f"each bank's first quarter, as failures, the share of differenced flows would be {pct(reconcilable_all)}.")
    L.append("- Item codes are the same in every release apart from the two-digit release prefix; each label was "
             "checked against that release's own SDD.xlsx at run time (all match).")
    L.append("- Units: EUR millions. Impairment sign: already positive = cost in the EBA files "
             f"(share of positive YTD impairment in 2020: {pct((p.loc[p['ref_date'].dt.year == 2020, 'impairment_ytd'] > 0).mean())}).")
    L.append("- Gross loans at amortised cost = Stage 1 + 2 + 3 (no total row in the template); POCI assets outside "
             "the stages are not included. Three German national-GAAP reporters (Erwerbsgesellschaft der "
             "S-Finanzgruppe, HASPA Finanzholding, State Street Europe Holdings Germany) report impairment but put 0 "
             "in every stage; these zeros are treated as missing, so those banks have no CLR.")
    L.append("- NPL is from the NPE template and covers loans at amortised cost and at fair value.")
    L.append("- YTD differencing uses the `n_quarters` field so that banks with a non-December financial year are "
             "differenced on their own fiscal calendar.")
    L.append("- Banks are mapped to the country in the EBA 'NSA' column (head office).")
    path.write_text("\n".join(L), encoding="utf-8")
    return gates, long_banks, cty_ok, corr_ytd, corr_q, miss


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Reading EBA releases ...")
    wides, banks, labels = [], [], []
    for rel in RELEASES:
        w, b, l = extract_release(rel)
        wides.append(w)
        banks.append(b)
        labels += l
    wide = pd.concat(wides, ignore_index=True)
    # drop EBA's 'All other banks' aggregate (LEI 'XXXXXXXXXXXXXXXXXXXX', NSA 'OT') and any malformed LEI
    wide = wide[wide["LEI_Code"].str.fullmatch(r"[A-Z0-9]{20}") & (wide["NSA"] != "OT")
                & ~wide["LEI_Code"].str.fullmatch(r"X{20}")]
    pd.DataFrame(labels).to_csv(OUT / "item_codes_by_release.csv", index=False)

    panel, n_dupes = combine_releases(wide)
    print(f"Combined: {len(panel):,} bank-dates; {n_dupes} bank-dates reported in two releases")

    panel = panel.rename(columns={"LEI_Code": "lei", "NSA": "country"})
    panel["ref_date"] = pd.to_datetime(panel["Period"], format="%Y%m") + pd.offsets.MonthEnd(0)
    panel["period"] = panel["ref_date"].dt.year.astype(str) + "Q" + panel["ref_date"].dt.quarter.astype(str)

    b = pd.concat(banks, ignore_index=True)
    b["order"] = b["release"].map({r[0]: i for i, r in enumerate(RELEASES)})
    names = b.sort_values("order").drop_duplicates("lei", keep="last").set_index("lei")
    panel["bank_name"] = panel["lei"].map(names["bank_name"])
    panel["fin_year_end"] = panel["lei"].map(names["fin_year_end"])

    panel = quarterly_flows(panel)
    panel = build_clr(panel)

    cols = [c for c, *_ in DICTIONARY]
    panel = panel.sort_values(["country", "lei", "ref_date"])
    panel["ref_date"] = panel["ref_date"].dt.date
    panel[cols].to_csv(OUT / "bank_panel.csv", index=False)
    pd.DataFrame(DICTIONARY, columns=["variable", "description", "unit", "source"]).to_csv(
        OUT / "bank_panel_dictionary.csv", index=False)
    panel["ref_date"] = pd.to_datetime(panel["ref_date"])

    recon, ssm = reconcile(panel)
    recon.to_csv(OUT / "reconciliation_country_quarter.csv", index=False)
    plot_reconciliation(recon, OUT / "reconciliation.png")
    gates, long_banks, cty_ok, corr_ytd, corr_q, miss = write_report(
        panel, {"n_dupes": n_dupes}, (recon, ssm), labels, OUT / "feasibility_report.md")

    print(f"\nPanel: {len(panel):,} rows, {panel['lei'].nunique()} banks, {panel['country'].nunique()} countries, "
          f"{panel['period'].nunique()} quarters; usable CLR: {(panel['clr_flag'] == 'ok').sum():,}")
    print("Feasibility gate:")
    for g in gates:
        print(f"  {'PASS' if g[3] else 'FAIL'}  {g[0]}: {g[2]} (threshold {g[1]})")
    print(f"Outputs written to {OUT}")


if __name__ == "__main__":
    main()
