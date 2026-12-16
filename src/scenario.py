"""
scenario.py - conditional scenario forecasts (Sections 3.5, 3.15) and the link to the capital bridge (3.16).

Back-end for the Streamlit dashboard. No model is retrained: the saved artefacts in models/ are loaded once.

How a scenario forecast works
-----------------------------
* Start quarter s = the forecast origin, normally the bank's latest quarter in model_dataset.csv (2025Q2).
* A macro path gives values for the quarters after s (s+1, s+2, ...; up to 12) for one or more countries:
  PATH_VARS = gdp_yoy, gdp_qoq, unemp, hicp_yoy, short_rate, long_rate, fx_depr_yoy (country) and brent_eur, vix
  (global, the same in every country row). Quarters up to s come from the observed data
  (data/processed/macro_country_quarter.csv). Derived variables are rebuilt on the combined series exactly as in
  src/build_macro.py: d_unemp_yoy, d_unemp_qoq, d_short_rate_yoy, d_long_rate_yoy, slope = long - short.
* Forecasts are made recursively for target quarters s+1 ... s+H. The forecast for target T is made at origin
  T-1 with the same lag structure as training: country macro at lags 1, 2, 4 (quarters T-1, T-2, T-4), global at
  lags 1, 2. So a path value for quarter q first affects the forecast for q+1. No feature dated T or later is used.
* Static balance sheet: NPL ratio, Stage 2 share, coverage, log total assets, CET1 ratio and RWA density are held
  at their values at s; loan growth is the observed value at s for the first forecast (made at s, as in
  training) and 0 afterwards (constant loans). Each predicted CLR is fed back as the lagged
  CLR (clr_t, clr_tm1) of the next step, separately for each model.
* A path shorter than the horizon is extended with the baseline path (macro held at the values of quarter s).
  shock_path() holds a shock for the whole horizon by default; duration=N reverts to the baseline after N quarters.
* Models: Random Forest (main); Elastic Net as trained; 'enet_linear' = the same Elastic Net without clipping its
  inputs to the training 1st-99th percentiles, i.e. linear extrapolation (the Section 3.15 comparison); the bank's
  trailing four-quarter mean CLR (rolled forward on its own forecasts, so it ignores the scenario).
  NOTE: the saved Random Forest and Elastic Net clip inputs to the training 1st-99th percentiles (as in
  training), so values beyond that range are treated as if they were at the limit. The range flags show where.
* Checks (Section 3.15): every path variable (and derived variable) is flagged amber outside the training
  1st-99th percentile and red outside the training min-max; a Mahalanobis distance of each forecast step's
  macro feature vector from the training distribution (Ledoit-Wolf covariance) with its percentile among the
  training vectors (amber above the 95th percentile, red above the training maximum).

Outputs are in annualised basis points. All results are conditional forecasts given the path, and the capital
figures are illustrative sensitivity estimates, not regulatory capital assessments.
"""

import copy
import re
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capital_bridge as CB  # noqa: E402
from ml_models import MLModel  # noqa: E402,F401  (needed to unpickle the saved models)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

PATH_VARS = ["gdp_yoy", "gdp_qoq", "unemp", "hicp_yoy", "short_rate", "long_rate", "fx_depr_yoy", "brent_eur", "vix"]
GLOBAL_VARS = ["brent_eur", "vix"]
DERIVED_VARS = ["d_unemp_yoy", "d_unemp_qoq", "d_short_rate_yoy", "d_long_rate_yoy", "slope"]
FLAG_VARS = ["gdp_yoy", "gdp_qoq", "unemp", "d_unemp_yoy", "hicp_yoy", "short_rate", "d_short_rate_yoy",
             "long_rate", "slope", "fx_depr_yoy", "brent_eur", "vix"]
SCENARIO_NAMES = ["baseline", "adverse", "severe adverse"]
TEMPLATE_COLUMNS = ["scenario", "country", "quarter"] + PATH_VARS
MODELS = ["rf", "enet", "enet_linear", "naive_mean4"]
MODEL_LABELS = {"rf": "Random Forest (main)", "enet": "Elastic Net", "enet_linear": "Elastic Net, linear (no clipping)",
                "naive_mean4": "Trailing 4-quarter mean"}
MAX_H = 12
STATIC_BANK = ["npl_ratio", "stage2_share", "coverage_ratio", "log_total_assets", "cet1_ratio", "rwa_density"]
ANN = 4 * 10_000


# ---- quarter helpers --------------------------------------------------------------------------------------------
QRE = re.compile(r"^(\d{4})Q([1-4])$")


def qnum(q):
    m = QRE.match(str(q).strip())
    if not m:
        raise ValueError(f"bad quarter {q!r}; expected e.g. 2025Q3")
    return int(m.group(1)) * 4 + int(m.group(2)) - 1


def qstr(n):
    return f"{n // 4}Q{n % 4 + 1}"


class ScenarioUploadError(ValueError):
    """Raised by read_scenario_csv; .errors holds the row-level messages."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__("Scenario file rejected:\n" + "\n".join(f"- {e}" for e in self.errors))


# ---- engine -----------------------------------------------------------------------------------------------------
class ScenarioEngine:
    def __init__(self, root=ROOT):
        proc = Path(root) / "data" / "processed"
        self.data = pd.read_csv(proc / "model_dataset.csv")
        self.data["qn"] = self.data["period"].map(qnum)
        self.macro = pd.read_csv(proc / "macro_country_quarter.csv")
        self.macro["qn"] = self.macro["period"].map(qnum)
        self.panel = pd.read_csv(proc / "bank_panel.csv")
        self.panel["qn"] = self.panel["period"].map(qnum)
        self.feats = (proc / "features_default.txt").read_text(encoding="utf-8").split()
        self.macro_feats = [f for f in self.feats if f.rsplit("_", 1)[-1] in ("L1", "L2", "L4")]
        mdir = Path(root) / "models" / "ml"
        self.models = {"rf": joblib.load(mdir / "rf.joblib"), "enet": joblib.load(mdir / "enet.joblib")}
        lin = copy.deepcopy(self.models["enet"])
        lin.pp.bounds_ = None                    # no clipping of inputs: linear extrapolation (Section 3.15)
        self.models["enet_linear"] = lin
        self.countries = sorted(self.macro["country"].unique())
        self._fit_checks()

    # -- training distributions for the range flags and the Mahalanobis score
    def _fit_checks(self):
        tr = self.data[self.data["split"] == "train"]
        self.ranges = pd.DataFrame({v: {"p01": tr[f"{v}_L1"].quantile(0.01), "p99": tr[f"{v}_L1"].quantile(0.99),
                                        "min": tr[f"{v}_L1"].min(), "max": tr[f"{v}_L1"].max()} for v in FLAG_VARS}).T
        vec = tr.drop_duplicates(["country", "qn"])[self.macro_feats].dropna()
        self._mh_median = tr[self.macro_feats].median()
        self._mh_mean = vec.mean()
        self._lw = LedoitWolf().fit(vec.values)
        self._mh_train = np.sqrt(self._lw.mahalanobis(vec.values))
        self._mh_p95, self._mh_max = np.quantile(self._mh_train, 0.95), self._mh_train.max()

    # -- bank information
    def bank_info(self, lei, start=None):
        rows = self.data[self.data["lei"] == lei]
        if rows.empty:
            raise ValueError(f"unknown bank LEI {lei!r}")
        s = rows["qn"].max() if start is None else qnum(start)
        r = rows[rows["qn"] == s]
        if r.empty:
            raise ValueError(f"bank {lei} has no data for start quarter {qstr(s)}; latest is {qstr(rows['qn'].max())}")
        r = r.iloc[0]
        p = self.panel[(self.panel["lei"] == lei) & (self.panel["qn"] == s)]
        bal = p.iloc[0] if len(p) else None
        return {"lei": lei, "bank_name": r["bank_name"], "country": r["country"], "start": qstr(s), "start_qn": s,
                "row": r, "gross_loans": None if bal is None else bal["gross_loans_ac"],
                "cet1": None if bal is None else bal["cet1"], "rwa": None if bal is None else bal["rwa"]}

    # -- paths
    def baseline_path(self, countries, start, horizon=MAX_H, scenario="baseline"):
        """Macro held at the values of the start quarter (the latest observed as of the forecast origin)."""
        s = qnum(start)
        countries = [countries] if isinstance(countries, str) else list(countries)
        rows = []
        for c in countries:
            h = self.macro[(self.macro["country"] == c) & (self.macro["qn"] == s)]
            if h.empty:
                raise ValueError(f"no macro data for {c} in {qstr(s)}")
            vals = h.iloc[0][PATH_VARS].to_dict()
            for k in range(1, horizon + 1):
                rows.append({"scenario": scenario, "country": c, "quarter": qstr(s + k), **vals})
        return pd.DataFrame(rows, columns=TEMPLATE_COLUMNS)

    @staticmethod
    def shock_path(base, changes, duration=None, scenario="adverse"):
        """Apply shocks to a path. changes = {var: ("set", value) | ("add", delta)}.

        duration=None (default): the shock is held for the whole path (every quarter of `base`, i.e. the full
        horizon when `base` covers it). duration=N: the shock lasts the first N quarters, after which the path
        reverts to the `base` (baseline) values."""
        if duration is not None and (int(duration) != duration or duration < 1):
            raise ValueError(f"duration must be a whole number of quarters >= 1 or None, got {duration!r}")
        p = base.copy()
        p["scenario"] = scenario
        quarters = sorted(p["quarter"].unique(), key=qnum)
        hit = quarters if duration is None else quarters[:int(duration)]
        m = p["quarter"].isin(hit)
        for var, (how, val) in changes.items():
            p.loc[m, var] = val if how == "set" else p.loc[m, var] + val
        return p

    def _country_path(self, path, country, s, horizon):
        """Path rows for one country, checked to start at s+1, extended with the baseline to the horizon."""
        p = path[path["country"] == country].copy()
        if p.empty:
            raise ValueError(f"the scenario path has no rows for country {country}")
        p["qn"] = p["quarter"].map(qnum)
        p = p.sort_values("qn")
        if p["qn"].iloc[0] != s + 1:
            raise ValueError(f"the path for {country} must start in {qstr(s + 1)} (the quarter after the start "
                             f"quarter {qstr(s)}), not {qstr(p['qn'].iloc[0])}")
        if (np.diff(p["qn"]) != 1).any():
            raise ValueError(f"the path for {country} has gaps")
        p = p[p["qn"] <= s + horizon]
        if p["qn"].max() < s + horizon:
            ext = self.baseline_path(country, qstr(s), horizon)
            ext["qn"] = ext["quarter"].map(qnum)
            p = pd.concat([p, ext[ext["qn"] > p["qn"].max()]], ignore_index=True)
        return p.set_index("qn")[PATH_VARS].astype(float)

    def series(self, country, path, s, horizon):
        """Combined quarterly series (observed up to s, path after s) with derived variables, indexed by quarter."""
        hist = self.macro[(self.macro["country"] == country) & (self.macro["qn"] <= s)].set_index("qn")
        hist = hist[PATH_VARS + DERIVED_VARS]
        fut = self._country_path(path, country, s, horizon)
        allq = pd.concat([hist[PATH_VARS], fut]).sort_index()
        allq = allq[~allq.index.duplicated(keep="last")]
        full = allq.reindex(range(allq.index.min(), allq.index.max() + 1))
        lag = lambda v, k: full[v].shift(k)
        der = pd.DataFrame({"d_unemp_yoy": full["unemp"] - lag("unemp", 4), "d_unemp_qoq": full["unemp"] - lag("unemp", 1),
                            "d_short_rate_yoy": full["short_rate"] - lag("short_rate", 4),
                            "d_long_rate_yoy": full["long_rate"] - lag("long_rate", 4),
                            "slope": full["long_rate"] - full["short_rate"]}, index=full.index)
        der.loc[der.index <= s] = hist[DERIVED_VARS].reindex(der.index[der.index <= s]).values   # keep observed
        return pd.concat([full, der], axis=1)

    def macro_features(self, ser, target_qn):
        """Lagged macro features for one target quarter, and the source quarter of every feature."""
        vals, src = {}, {}
        for f in self.macro_feats:
            base, lag = f.rsplit("_", 1)
            q = target_qn - int(lag[1:])
            vals[f] = ser[base].get(q, np.nan)
            src[f] = q
        return vals, src

    # -- forecasting
    def forecast(self, lei, path, start=None, horizon=MAX_H, return_features=False):
        """Recursive conditional forecast for one bank. Returns a DataFrame (one row per target quarter) with the
        prediction of every model in annualised bps; with return_features=True also the feature rows used."""
        if not 1 <= horizon <= MAX_H:
            raise ValueError(f"horizon must be 1-{MAX_H} quarters")
        info = self.bank_info(lei, start)
        s, c, r0 = info["start_qn"], info["country"], info["row"]
        ser = self.series(c, path, s, horizon)
        static = {k: r0[k] for k in STATIC_BANK}
        state = {m: [r0["clr_tm1"], r0["clr_t"]] for m in ("rf", "enet", "enet_linear")}   # ratios, oldest first
        hist = self.panel[(self.panel["lei"] == lei) & (self.panel["clr_flag"] == "ok") & (self.panel["qn"] <= s)]
        naive = dict(zip(hist["qn"], hist["clr_bps_ann"]))
        out, feat_rows = [], []
        for k in range(1, horizon + 1):
            T = s + k
            mf, src = self.macro_features(ser, T)
            row = {"target_quarter": qstr(T), "step": k, "origin": qstr(T - 1)}
            # Step 1 is made at the start quarter s, whose loan growth (s-1 -> s) is observed data: use it as in
            # training (missing stays missing, so the model's own imputation applies). From step 2 the origin is a
            # future quarter and the static balance sheet holds loans constant, so growth is 0.
            loan_growth = r0["loan_growth_qoq"] if k == 1 else 0.0
            for m in ("rf", "enet", "enet_linear"):
                x = {**mf, **static, "loan_growth_qoq": loan_growth, "clr_tm1": state[m][-2], "clr_t": state[m][-1],
                     "country": c}
                pred = float(self.models[m].predict(pd.DataFrame([x])).iloc[0])
                row[m] = pred
                state[m].append(pred / ANN)
                if m == "rf":
                    feat_rows.append({"target_quarter": qstr(T), **x, "_sources": src})
            last4 = [naive[q] for q in range(T - 4, T) if q in naive and pd.notna(naive[q])]
            row["naive_mean4"] = float(np.mean(last4)) if last4 else np.nan
            naive[T] = row["naive_mean4"]
            out.append(row)
        res = pd.DataFrame(out)
        return (res, feat_rows) if return_features else res

    # -- checks
    def range_flags(self, country, path, start, horizon=MAX_H):
        """Amber/red flags for every path and derived variable in the path quarters."""
        s = qnum(start)
        ser = self.series(country, path, s, horizon)
        fut = ser.loc[s + 1: s + horizon]
        rows = []
        for q, r in fut.iterrows():
            for v in FLAG_VARS:
                x, lim = r[v], self.ranges.loc[v]
                if pd.isna(x):
                    flag = "missing"
                elif x < lim["min"] or x > lim["max"]:
                    flag = "red"
                elif x < lim["p01"] or x > lim["p99"]:
                    flag = "amber"
                else:
                    flag = "green"
                rows.append({"country": country, "quarter": qstr(q), "variable": v, "value": x,
                             "derived": v in DERIVED_VARS, "train_p01": lim["p01"], "train_p99": lim["p99"],
                             "train_min": lim["min"], "train_max": lim["max"], "flag": flag})
        return pd.DataFrame(rows)

    def mahalanobis(self, country, path, start, horizon=MAX_H):
        """Mahalanobis distance of each forecast step's macro feature vector from the training distribution."""
        s = qnum(start)
        ser = self.series(country, path, s, horizon)
        rows = []
        for k in range(1, horizon + 1):
            mf, _ = self.macro_features(ser, s + k)
            v = pd.Series(mf)[self.macro_feats]
            filled = v.isna().sum()
            v = v.fillna(self._mh_median)
            d = float(np.sqrt(self._lw.mahalanobis(v.values.reshape(1, -1))[0]))
            pct = float((self._mh_train <= d).mean())
            flag = "red" if d > self._mh_max else "amber" if d > self._mh_p95 else "green"
            rows.append({"target_quarter": qstr(s + k), "mahalanobis": d, "train_percentile": pct, "flag": flag,
                         "inputs_filled_with_training_median": int(filled)})
        return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def get_engine():
    """Load the saved models and data once (the dashboard calls this repeatedly)."""
    return ScenarioEngine()


# ---- official scenario uploads ----------------------------------------------------------------------------------
def write_template(path, countries=None, start=None, horizon=MAX_H, engine=None):
    """CSV template for official scenario uploads: one row per scenario x country x quarter, prefilled with the
    baseline values (macro held at the start quarter) for all three scenario names, to be overwritten."""
    eng = engine or get_engine()
    start = start or qstr(int(eng.data["qn"].max()))
    countries = countries or sorted(eng.data.loc[eng.data["qn"] == qnum(start), "country"].unique())
    t = pd.concat([eng.baseline_path(countries, start, horizon, scenario=n) for n in SCENARIO_NAMES],
                  ignore_index=True)
    t.to_csv(path, index=False)
    return t


def validate_scenario_frame(df, known_countries=None, max_quarters=MAX_H):
    """Schema and content checks. Returns (clean DataFrame or None, errors, warnings); row numbers refer to the
    line in the CSV file (header = line 1)."""
    errors, warnings = [], []
    known = set(known_countries or get_engine().countries)
    cols = [str(c).strip() for c in df.columns]
    df = df.copy()
    df.columns = cols
    missing = [c for c in TEMPLATE_COLUMNS if c not in cols]
    if missing:
        errors.append(f"missing column(s): {', '.join(missing)}. Required: {', '.join(TEMPLATE_COLUMNS)}")
        return None, errors, warnings
    extra = [c for c in cols if c not in TEMPLATE_COLUMNS]
    if extra:
        warnings.append(f"ignored extra column(s): {', '.join(extra)}")
    if df.empty:
        return None, ["the file has no data rows"], warnings
    clean = pd.DataFrame(index=df.index)
    for i, r in df.iterrows():
        line = i + 2
        name = str(r["scenario"]).strip().lower().replace("_", " ")
        if name not in SCENARIO_NAMES:
            errors.append(f"line {line}: scenario {r['scenario']!r} not recognised; use one of {', '.join(SCENARIO_NAMES)}")
        clean.loc[i, "scenario"] = name
        ctry = str(r["country"]).strip().upper()
        if ctry not in known:
            errors.append(f"line {line}: unknown country code {r['country']!r} (use ISO-2 codes such as DE, IT, SE)")
        clean.loc[i, "country"] = ctry
        q = str(r["quarter"]).strip().upper()
        if not QRE.match(q):
            errors.append(f"line {line}: bad quarter {r['quarter']!r}; expected format YYYYQn, e.g. 2025Q3")
        clean.loc[i, "quarter"] = q
        for v in PATH_VARS:
            raw = r[v]
            if pd.isna(raw) or str(raw).strip() == "":
                warnings.append(f"line {line}: {v} is empty (treated as missing and imputed by the model)")
                clean.loc[i, v] = np.nan
                continue
            try:
                clean.loc[i, v] = float(str(raw).strip())
            except ValueError:
                errors.append(f"line {line}: {v} = {raw!r} is not a number")
    if errors:
        return None, errors, warnings
    dup = clean.duplicated(["scenario", "country", "quarter"], keep=False)
    for (sc, c, q), g in clean[dup].groupby(["scenario", "country", "quarter"]):
        errors.append(f"lines {', '.join(str(i + 2) for i in g.index)}: duplicate rows for {sc} / {c} / {q}")
    clean["qn"] = clean["quarter"].map(qnum)
    for (sc, c), g in clean.groupby(["scenario", "country"]):
        qs = sorted(g["qn"])
        gaps = [qstr(x) for x in range(qs[0], qs[-1] + 1) if x not in set(qs)]
        if gaps:
            errors.append(f"{sc} / {c}: the path has gaps, missing quarter(s) {', '.join(gaps)}")
        if qs[-1] - qs[0] + 1 > max_quarters:
            errors.append(f"{sc} / {c}: the path covers {qs[-1] - qs[0] + 1} quarters; the maximum is {max_quarters}")
    for (sc, q), g in clean.groupby(["scenario", "quarter"]):
        for v in GLOBAL_VARS:
            if g[v].nunique(dropna=True) > 1:
                errors.append(f"{sc} / {q}: global variable {v} differs across countries "
                              f"({', '.join(f'{c}={x}' for c, x in zip(g['country'], g[v]))}); it must be the same")
    if errors:
        return None, errors, warnings
    return clean.drop(columns="qn").reset_index(drop=True), errors, warnings


def read_scenario_csv(path, known_countries=None):
    """Read and validate an uploaded scenario file. Returns (DataFrame, warnings); raises ScenarioUploadError."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
    except Exception as e:                      # unreadable file
        raise ScenarioUploadError([f"the file could not be read as CSV: {e}"]) from None
    clean, errors, warnings = validate_scenario_frame(df, known_countries)
    if errors:
        raise ScenarioUploadError(errors)
    return clean, warnings


# ---- Part 3: scenario + capital bridge in one call (what the dashboard calls) ------------------------------------
def run_bank_scenario(lei, baseline_path, scenario_path, start=None, horizon=MAX_H, tax=0.25, rwa_growth=0.0,
                      bridge_horizon=4, add_back=0.0, pre_provision_profit=0.0, engine=None):
    """Baseline and scenario forecasts for one bank, checks, and the capital bridge.

    Returns a dict with:
      bank         name, country, start quarter, starting gross loans / CET1 / RWA (EUR m)
      clr_paths    long DataFrame: target_quarter, model, baseline_bps, scenario_bps (annualised bps)
      range_flags  amber/red flags for the scenario path (country of the bank)
      mahalanobis  plausibility score per forecast step, baseline and scenario
      capital      bridge result per model at the chosen tax / RWA growth / horizon
      sensitivity  grid tax {0,15,25,30%} x RWA growth {0,5,10%} x H {4,8,12} per model
      label        the illustrative-estimate label; notes: caveats to display
    """
    eng = engine or get_engine()
    info = eng.bank_info(lei, start)
    s, c = info["start"], info["country"]
    base_fc = eng.forecast(lei, baseline_path, s, horizon)
    scen_fc = eng.forecast(lei, scenario_path, s, horizon)
    paths = []
    for m in MODELS:
        paths.append(pd.DataFrame({"target_quarter": base_fc["target_quarter"], "model": m,
                                   "model_label": MODEL_LABELS[m], "baseline_bps": base_fc[m],
                                   "scenario_bps": scen_fc[m]}))
    paths = pd.concat(paths, ignore_index=True)
    flags = eng.range_flags(c, scenario_path, s, horizon)
    mh = pd.concat([eng.mahalanobis(c, baseline_path, s, horizon).assign(path="baseline"),
                    eng.mahalanobis(c, scenario_path, s, horizon).assign(path="scenario")], ignore_index=True)
    notes = ["Conditional forecasts given the macro path, not predictions of what will happen.",
             "Static balance sheet: bank variables held at the start quarter; loan growth observed for the first "
             "quarter, 0 afterwards.",
             "Random Forest and Elastic Net clip inputs to the training 1st-99th percentiles; tree models do not "
             "extrapolate beyond the training range (see amber/red flags). 'Elastic Net, linear' shows linear "
             "extrapolation for comparison.",
             CB.LABEL]
    capital, sens = None, None
    if any(pd.isna(info[k]) or info[k] is None for k in ("gross_loans", "cet1", "rwa")):
        notes.append("Capital bridge not computed: gross loans, CET1 or RWA missing for this bank and quarter.")
    else:
        cap_rows, sens_rows = [], []
        for m in MODELS:
            b, sc = list(base_fc[m]), list(scen_fc[m])
            if any(pd.isna(b[:bridge_horizon])) or any(pd.isna(sc[:bridge_horizon])):
                continue
            cap_rows.append({"model": m, "model_label": MODEL_LABELS[m],
                             **CB.capital_impact(b, sc, info["gross_loans"], info["cet1"], info["rwa"], tax,
                                                 rwa_growth, bridge_horizon, add_back, pre_provision_profit).as_dict()})
            for g in CB.sensitivity_grid(b, sc, info["gross_loans"], info["cet1"], info["rwa"], add_back,
                                         pre_provision_profit):
                sens_rows.append({"model": m, "model_label": MODEL_LABELS[m], **g})
        capital, sens = pd.DataFrame(cap_rows), pd.DataFrame(sens_rows)
    bank = {k: info[k] for k in ("lei", "bank_name", "country", "start", "gross_loans", "cet1", "rwa")}
    return {"bank": bank, "clr_paths": paths, "range_flags": flags, "mahalanobis": mh, "capital": capital,
            "sensitivity": sens, "label": CB.LABEL, "notes": notes}
