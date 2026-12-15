"""
pull_data.py - downloads all raw data for the Credit Loss Rate capstone project.

Run from the project folder:   python pull_data.py
Re-running is safe: files are overwritten with fresh copies and the catalogue is rebuilt.
Re-pull one ECB series only:   python pull_data.py --only ecb_hicp_inflation_by_country

Sources
  1. ECB Data Portal (no key needed)  - country cost of risk, Euribor, long-term yields, FX rates
  2. Eurostat (no key needed)         - GDP, unemployment, HICP inflation, 3-month interest rates
  3. FRED (no key needed)             - Brent oil, US 10-year yield, VIX
  4. EBA Transparency Exercise        - bank-by-bank data, 2019-2025 releases (zip/csv files)

Outputs
  data/raw/ecb/*.csv, data/raw/eurostat/*.csv, data/raw/fred/*.csv, data/raw/eba/<year>/*
  data/catalogue.xlsx   - one row per downloaded file: source, series, frequency, coverage, rows, missing, date
  data/pull_log.txt     - what worked and what failed
"""

import datetime as dt
import io
import re
import sys
import time
from pathlib import Path
from urllib.parse import urljoin

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
START_YEAR = 2010            # macro history start (lags need data before 2018)
TODAY = dt.date.today().isoformat()
HEADERS = {"User-Agent": "Mozilla/5.0 (capstone research data download; Python requests)"}

catalogue = []
log_lines = []


def log(msg):
    print(msg)
    log_lines.append(msg)


def get(url, **kw):
    """HTTP GET with 3 retries."""
    for attempt in range(3):
        try:
            r = requests.get(url, headers=HEADERS, timeout=120, **kw)
            r.raise_for_status()
            return r
        except Exception as e:
            if attempt == 2:
                raise
            log(f"   retry {attempt + 1} after error: {e}")
            time.sleep(3)


def add_to_catalogue(source, name, series, freq, description, path, df=None, time_col=None, value_col=None):
    row = {"source": source, "dataset": name, "series_or_key": series, "frequency": freq,
           "description": description, "file": str(path.relative_to(ROOT)), "download_date": TODAY,
           "rows": None, "first_period": None, "last_period": None, "missing_values": None, "areas": None}
    if df is not None and len(df):
        row["rows"] = len(df)
        if time_col and time_col in df:
            row["first_period"] = str(df[time_col].min())
            row["last_period"] = str(df[time_col].max())
        if value_col and value_col in df:
            row["missing_values"] = int(pd.to_numeric(df[value_col], errors="coerce").isna().sum())
        for c in ("REF_AREA", "geo", "CURRENCY"):
            if c in df:
                row["areas"] = int(df[c].nunique())
                break
    catalogue.append(row)


# --------------------------------------------------------------------------- 1. ECB
ECB_API = "https://data-api.ecb.europa.eu/service/data/{flow}/{key}"
ECB_SERIES = [
    # (file name, dataflow, key, frequency, description)   - empty position in key = all countries
    ("ecb_cost_of_risk_by_country", "SUP", "Q..W0._Z.I2110._T.SII._Z._Z._Z.PCT.C", "Q",
     "Cost of risk, significant institutions, by country (Supervisory Banking Statistics)"),
    ("ecb_euribor_3m", "FM", "M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA", "M",
     "3-month Euribor, monthly average"),
    ("ecb_long_term_yields_by_country", "IRS", "M..L.L40.CI.0000..N.Z", "M",
     "10-year government bond yield (convergence criterion), by country"),
    ("ecb_fx_rates_vs_eur", "EXR", "M..EUR.SP00.A", "M",
     "Exchange rates against the euro, monthly average"),
    # Backup for Eurostat prc_hicp_manr, which stops at 2025-12. The old ECB 'ICP' dataflow stops there too;
    # 2026 onwards is published in the new 'HICP' dataflow (ECOICOP v2, history back-calculated).
    # EU-27 + aggregates only (no NO/IS/LI).
    ("ecb_hicp_inflation_by_country", "HICP", "M..N.000000.4D0.ANR", "M",
     "HICP all items, annual rate of change, by country (ECB HICP dataflow, ECOICOP v2)"),
]


def pull_ecb(only=None):
    log("\n[1/4] ECB Data Portal")
    out = RAW / "ecb"
    out.mkdir(parents=True, exist_ok=True)
    for name, flow, key, freq, desc in ECB_SERIES:
        if only and name not in only:
            continue
        url = ECB_API.format(flow=flow, key=key)
        try:
            r = get(url, params={"format": "csvdata", "startPeriod": str(START_YEAR)})
            df = pd.read_csv(io.StringIO(r.text))
            path = out / f"{name}.csv"
            df.to_csv(path, index=False)
            add_to_catalogue("ECB Data Portal", flow, key, freq, desc, path, df, "TIME_PERIOD", "OBS_VALUE")
            log(f"   OK   {name}: {len(df):,} rows")
        except Exception as e:
            log(f"   FAIL {name}: {e}")


# --------------------------------------------------------------------------- 2. Eurostat
EUROSTAT_SERIES = [
    # (file name, dataset code, filters, frequency, description)
    ("eurostat_gdp_growth_qoq", "namq_10_gdp",
     {"unit": ["CLV_PCH_PRE"], "s_adj": ["SCA"], "na_item": ["B1GQ"]}, "Q",
     "Real GDP, % change on previous quarter, seasonally and calendar adjusted"),
    ("eurostat_gdp_growth_yoy", "namq_10_gdp",
     {"unit": ["CLV_PCH_SM"], "s_adj": ["SCA"], "na_item": ["B1GQ"]}, "Q",
     "Real GDP, % change on same quarter of previous year, seasonally and calendar adjusted"),
    ("eurostat_unemployment", "une_rt_m",
     {"s_adj": ["SA"], "age": ["TOTAL"], "sex": ["T"], "unit": ["PC_ACT"]}, "M",
     "Unemployment rate, % of labour force, seasonally adjusted (ILO)"),
    ("eurostat_hicp_inflation", "prc_hicp_manr",
     {"coicop": ["CP00"], "unit": ["RCH_A"]}, "M",
     "HICP all items, annual rate of change"),
    ("eurostat_short_rate_3m", "irt_st_m",
     {"int_rt": ["IRT_M3"]}, "M",
     "3-month money market interest rate, by country"),
]


def pull_eurostat():
    log("\n[2/4] Eurostat")
    try:
        import eurostat
    except ImportError:
        log("   FAIL: package 'eurostat' not installed. Run:  pip install eurostat")
        return
    out = RAW / "eurostat"
    out.mkdir(parents=True, exist_ok=True)
    for name, code, filters, freq, desc in EUROSTAT_SERIES:
        try:
            pars = dict(filters)
            pars["startPeriod"] = str(START_YEAR) + ("-Q1" if freq == "Q" else "-01")
            wide = eurostat.get_data_df(code, filter_pars=pars)
            if wide is None or wide.empty:
                raise ValueError("no data returned")
            geo_col = [c for c in wide.columns if str(c).startswith("geo")][0]
            period_cols = [c for c in wide.columns if re.match(r"^\d{4}", str(c))]
            id_cols = [c for c in wide.columns if c not in period_cols]
            long = wide.melt(id_vars=id_cols, value_vars=period_cols, var_name="TIME_PERIOD", value_name="OBS_VALUE")
            long = long.rename(columns={geo_col: "geo"})
            path = out / f"{name}.csv"
            long.to_csv(path, index=False)
            add_to_catalogue("Eurostat", code, str(filters), freq, desc, path, long, "TIME_PERIOD", "OBS_VALUE")
            log(f"   OK   {name}: {len(long):,} rows, {long['geo'].nunique()} countries")
        except Exception as e:
            log(f"   FAIL {name}: {e}")


# --------------------------------------------------------------------------- 3. FRED
FRED_SERIES = [
    ("DCOILBRENTEU", "D", "Brent crude oil price, USD per barrel"),
    ("DGS10", "D", "US 10-year Treasury constant maturity yield"),
    ("VIXCLS", "D", "CBOE Volatility Index (VIX)"),
]


BROWSER_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                                 "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36",
                   "Accept": "text/csv,application/vnd.ms-excel,*/*", "Accept-Language": "en-US,en;q=0.9"}


# Fallbacks: the original publishers FRED takes these series from. Each returns a DataFrame with
# columns TIME_PERIOD (YYYY-MM-DD) and OBS_VALUE, i.e. the same layout as the FRED file.
def _brent_from_eia():
    r = requests.get("https://www.eia.gov/dnav/pet/hist_xls/RBRTEd.xls", headers=BROWSER_HEADERS, timeout=120)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content), sheet_name="Data 1", skiprows=2)   # needs: pip install xlrd
    df.columns = ["TIME_PERIOD", "OBS_VALUE"]
    return df


def _us10y_from_treasury():
    url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
           "{y}/all?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")
    parts = []
    for y in range(START_YEAR, dt.date.today().year + 1):
        r = requests.get(url.format(y=y), headers=BROWSER_HEADERS, timeout=120)
        r.raise_for_status()
        d = pd.read_csv(io.StringIO(r.text))
        parts.append(d[["Date", "10 Yr"]].rename(columns={"Date": "TIME_PERIOD", "10 Yr": "OBS_VALUE"}))
    return pd.concat(parts)


def _vix_from_cboe():
    r = requests.get("https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
                     headers=BROWSER_HEADERS, timeout=120)
    r.raise_for_status()
    d = pd.read_csv(io.StringIO(r.text))
    return d[["DATE", "CLOSE"]].rename(columns={"DATE": "TIME_PERIOD", "CLOSE": "OBS_VALUE"})


FRED_FALLBACKS = {
    "DCOILBRENTEU": ("EIA (FRED fallback)", "EIA RBRTE daily Brent spot price", _brent_from_eia),
    "DGS10": ("US Treasury (FRED fallback)", "Treasury daily par yield curve, 10 Yr", _us10y_from_treasury),
    "VIXCLS": ("Cboe (FRED fallback)", "Cboe VIX_History.csv, daily close", _vix_from_cboe),
}


def _clean_daily(df):
    df["TIME_PERIOD"] = pd.to_datetime(df["TIME_PERIOD"]).dt.strftime("%Y-%m-%d")
    df["OBS_VALUE"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")   # FRED uses '.' for missing
    df = df[df["TIME_PERIOD"] >= f"{START_YEAR}-01-01"]
    return df.sort_values("TIME_PERIOD").drop_duplicates("TIME_PERIOD").reset_index(drop=True)


def pull_fred():
    log("\n[3/4] FRED")
    out = RAW / "fred"
    out.mkdir(parents=True, exist_ok=True)
    fred_reachable = True
    for sid, freq, desc in FRED_SERIES:
        path = out / f"fred_{sid}.csv"
        df = None
        if fred_reachable:
            try:
                # one quick attempt with browser-like headers; FRED is blocked on some networks
                r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                                 params={"id": sid, "cosd": f"{START_YEAR}-01-01"},
                                 headers=BROWSER_HEADERS, timeout=45)
                r.raise_for_status()
                df = pd.read_csv(io.StringIO(r.text))
                df.columns = ["TIME_PERIOD", "OBS_VALUE"]
                df = _clean_daily(df)
                df.to_csv(path, index=False)
                add_to_catalogue("FRED", sid, sid, freq, desc, path, df, "TIME_PERIOD", "OBS_VALUE")
                log(f"   OK   {sid}: {len(df):,} rows")
                continue
            except Exception as e:
                fred_reachable = False      # don't wait on timeouts again for the other series
                log(f"   FAIL {sid} from FRED ({e}); using original publisher instead")
        source, detail, fetch = FRED_FALLBACKS[sid]
        try:
            df = _clean_daily(fetch())
            df.to_csv(path, index=False)
            add_to_catalogue(source, sid, detail, freq, desc, path, df, "TIME_PERIOD", "OBS_VALUE")
            log(f"   OK   {sid} via {source}: {len(df):,} rows")
        except Exception as e:
            log(f"   FAIL {sid} via {source}: {e}")


# --------------------------------------------------------------------------- 4. EBA Transparency Exercise
EBA_BASE = "https://www.eba.europa.eu"
EBA_PAGES = {
    2019: ["/risk-analysis-and-data/eu-wide-transparency-exercise/2019",
           "/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2019-eu-wide-transparency"],
    2020: ["/risk-analysis-and-data/eu-wide-transparency-exercise/2020",
           "/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2020-eu-wide-transparency"],
    2021: ["/risk-analysis-and-data/eu-wide-transparency-exercise/2021",
           "/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2021-eu-wide-transparency"],
    2022: ["/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2022-eu-wide-transparency-exercise"],
    2023: ["/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2023-eu-wide-transparency-exercise"],
    2024: ["/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2024-eu-wide-transparency-exercise"],
    2025: ["/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise/2025-eu-wide-transparency-exercise",
           "/node/18852"],
}
# links we want: full database files, item dictionaries / metadata, and the user guide
WANT = re.compile(r"(full[_ -]?database|metadata|dictionar|tr_?(cre|oth|mrk|sov)|guide)", re.I)
FILE_EXT = re.compile(r"\.(zip|csv|xlsx|xls|pdf)(\?|$)", re.I)


def pull_eba():
    log("\n[4/4] EBA Transparency Exercise (2019-2025 releases)")
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        log("   FAIL: package 'beautifulsoup4' not installed. Run:  pip install beautifulsoup4")
        return
    missing = []
    for year, pages in EBA_PAGES.items():
        out = RAW / "eba" / str(year)
        out.mkdir(parents=True, exist_ok=True)
        links, page_used = set(), None
        for p in pages:
            try:
                html = get(EBA_BASE + p).text
            except Exception:
                continue
            soup = BeautifulSoup(html, "html.parser")
            for a in soup.find_all("a", href=True):
                href, text = a["href"].strip(), a.get_text(" ", strip=True)   # 2024 page has 'tr_cre.csv '
                if FILE_EXT.search(href) and (WANT.search(href) or WANT.search(text)):
                    links.add(urljoin(EBA_BASE, href))
            if links:
                page_used = EBA_BASE + p
                break
        if not links:
            log(f"   FAIL {year}: no download links found automatically")
            missing.append(year)
            continue
        n_ok = 0
        for url in sorted(links):
            fname = re.sub(r"[^\w.\-]", "_", url.split("/")[-1].split("?")[0])
            path = out / fname
            try:
                with requests.get(url, headers=HEADERS, timeout=600, stream=True) as r:
                    r.raise_for_status()
                    with open(path, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                size_mb = path.stat().st_size / 1e6
                add_to_catalogue("EBA Transparency Exercise", f"TE{year}", url, "Quarterly reference dates",
                                 f"{year} release file ({size_mb:.1f} MB)", path)
                n_ok += 1
                log(f"   OK   {year}: {fname} ({size_mb:.1f} MB)")
            except Exception as e:
                log(f"   FAIL {year}: {fname}: {e}")
        if n_ok == 0:
            missing.append(year)
        else:
            log(f"        (links found on {page_used})")
    if missing:
        log("\n   MANUAL STEP NEEDED for EBA years: " + ", ".join(map(str, missing)))
        log("   Open https://www.eba.europa.eu/risk-and-data-analysis/risk-analysis/eu-wide-transparency-exercise ,")
        log("   open each missing year, download the 'Full database' files and the metadata/dictionary file,")
        log("   and save them in data/raw/eba/<year>/ . Then re-run:  python pull_data.py --catalogue-only")


# --------------------------------------------------------------------------- catalogue
def catalogue_existing_eba():
    """Add any manually downloaded EBA files to the catalogue."""
    known = {r["file"] for r in catalogue}
    for path in sorted((RAW / "eba").glob("*/*")):
        rel = str(path.relative_to(ROOT))
        if path.is_file() and rel not in known:
            add_to_catalogue("EBA Transparency Exercise", f"TE{path.parent.name}", path.name,
                             "Quarterly reference dates", f"{path.parent.name} release file (manual download)", path)


def write_outputs(merge=False):
    """merge=True (used by --only): update just the re-pulled rows of the existing catalogue and append to the log."""
    cat_path = ROOT / "data" / "catalogue.xlsx"
    cat_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = ROOT / "data" / "pull_log.txt"
    if merge and cat_path.exists():
        old = pd.read_excel(cat_path)
        new = pd.DataFrame(catalogue)
        cat = pd.concat([old[~old["file"].isin(new["file"])] if len(new) else old, new], ignore_index=True)
        prev_log = log_path.read_text(encoding="utf-8") + "\n\n" if log_path.exists() else ""
    else:
        catalogue_existing_eba()
        cat = pd.DataFrame(catalogue)
        prev_log = ""
    cat.to_excel(cat_path, index=False)
    log_path.write_text(prev_log + "\n".join(log_lines), encoding="utf-8")
    fails = sum(1 for l in log_lines if "FAIL" in l)
    log(f"\nDone. {len(cat)} files catalogued in data/catalogue.xlsx ; {fails} failure(s) - see data/pull_log.txt")


if __name__ == "__main__":
    log(f"Capstone data pull - {TODAY}")
    if "--only" in sys.argv:
        # re-pull selected ECB series only, e.g.:  python pull_data.py --only ecb_hicp_inflation_by_country
        names = sys.argv[sys.argv.index("--only") + 1:]
        log("Partial pull: " + ", ".join(names))
        pull_ecb(only=names)
        write_outputs(merge=True)
        sys.exit(0)
    if "--catalogue-only" not in sys.argv:
        pull_ecb()
        pull_eurostat()
        pull_fred()
        pull_eba()
    else:
        # rebuild the catalogue from files already on disk
        for p in sorted(RAW.glob("*/*.csv")):
            df = pd.read_csv(p)
            add_to_catalogue(p.parent.name.upper(), p.stem, "", "", "existing file", p, df, "TIME_PERIOD", "OBS_VALUE")
    write_outputs()
