"""
core.py - shared loading, computation and chart helpers for the dashboard (no retraining; saved artefacts only).

Everything expensive is cached: models and data with st.cache_resource / st.cache_data, scenario runs by input.
"""

import io
import sys
import tempfile
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import capital_bridge as CB  # noqa: E402
import scenario as S  # noqa: E402
from ardl import ANN, ARDL  # noqa: E402,F401  (needed to unpickle the benchmark models)

PROC = ROOT / "data" / "processed"
SHAP_DIR = ROOT / "models" / "ml" / "shap"

BANNER = "Decision-support prototype. Forecasts are illustrative estimates, not a regulatory capital assessment."
EXTRAPOLATION_NOTE = "Current conditions lie outside the 2018-2021 training data; all forecasts are extrapolations."
SHAP_NOTE = "SHAP shows predictive associations learned from 2018-2021 data, not causal effects."

# one colour per model across all tabs (validated reference categorical palette, fixed order)
MODEL_COLORS = {"rf": "#2a78d6", "enet": "#eb6834", "enet_linear": "#1baf7a", "naive_mean4": "#eda100",
                "xgb": "#e87ba4", "ardl_pooled": "#008300", "ardl_fe": "#6250d6", "naive_last": "#e34948",
                "actual": "#888780"}
MODEL_LABELS = {**S.MODEL_LABELS, "xgb": "XGBoost", "ardl_pooled": "Pooled ARDL", "ardl_fe": "Panel ARDL (bank FE)",
                "naive_last": "Naive: CLR(t)", "actual": "Actual CLR"}
SELECTABLE = ["rf", "enet", "enet_linear", "naive_mean4"]
HIST_MODELS = ["rf", "xgb", "enet", "ardl_pooled", "ardl_fe", "naive_mean4", "naive_last"]
PATH_LABELS = {"gdp_yoy": "GDP growth y/y (%)", "gdp_qoq": "GDP growth q/q (%)", "unemp": "Unemployment (%)",
               "hicp_yoy": "Inflation, HICP y/y (%)", "short_rate": "3-month rate (%)",
               "long_rate": "10-year yield (%)", "fx_depr_yoy": "FX depreciation vs EUR y/y (%)",
               "brent_eur": "Brent (EUR/bbl)", "vix": "VIX (index)"}
FLAG_ICON = {"green": "🟢", "amber": "🟠", "red": "🔴", "missing": "⚪"}
PRESETS = {
    "mild adverse": {"gdp_yoy": ("set", -1.0), "gdp_qoq": ("set", -0.25), "unemp": ("add", 1.0), "vix": ("set", 30.0)},
    "severe adverse": {"gdp_yoy": ("set", -3.0), "gdp_qoq": ("set", -0.75), "unemp": ("add", 3.0), "vix": ("set", 40.0)},
}


# ---- cached loading ---------------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading models and data ...")
def engine():
    return S.get_engine()


@st.cache_resource(show_spinner=False)
def extra_models():
    return {"xgb": joblib.load(ROOT / "models" / "ml" / "xgb.joblib"),
            "ardl_fe": joblib.load(ROOT / "models" / "benchmarks" / "ardl_fe.joblib"),
            "ardl_pooled": joblib.load(ROOT / "models" / "benchmarks" / "ardl_pooled.joblib")}


@st.cache_resource(show_spinner=False)
def shap_explainer():
    return joblib.load(SHAP_DIR / "rf_tree_explainer.joblib")


@st.cache_data(show_spinner=False)
def predictions():
    return pd.read_csv(PROC / "predictions_models.csv")


@st.cache_data(show_spinner=False)
def shap_groups():
    return pd.read_parquet(SHAP_DIR / "rf_shap_groups.parquet")


@st.cache_data(show_spinner=False)
def column_groups():
    return pd.read_csv(SHAP_DIR / "rf_column_groups.csv")


@st.cache_data(show_spinner=False)
def data_as_of():
    try:
        cat = pd.read_excel(ROOT / "data" / "catalogue.xlsx")
        downloaded = str(cat["download_date"].max())
    except Exception:
        downloaded = "unknown"
    return downloaded


@st.cache_data(show_spinner=False)
def bank_options():
    eng = engine()
    latest = eng.data["qn"].max()
    d = eng.data[eng.data["qn"] == latest][["lei", "bank_name", "country"]].drop_duplicates("lei")
    d = d.sort_values(["bank_name"]).reset_index(drop=True)
    d["label"] = d["bank_name"] + " (" + d["country"] + ")"
    return d, S.qstr(int(latest))


@st.cache_data(show_spinner=False)
def interval_halfwidths():
    p = predictions()
    out = {}
    for m in HIST_MODELS:
        if f"{m}_lo80" in p:
            ok = p[m].notna() & p[f"{m}_lo80"].notna()
            out[m] = {80: float((p.loc[ok, m] - p.loc[ok, f"{m}_lo80"]).median()),
                      90: float((p.loc[ok, m] - p.loc[ok, f"{m}_lo90"]).median())}
    return out


# ---- bank history and next-quarter forecasts --------------------------------------------------------------------
def clr_history(lei):
    eng = engine()
    h = eng.panel[(eng.panel["lei"] == lei)][["period", "qn", "clr_bps_ann", "clr_flag"]].sort_values("qn")
    return h


@st.cache_data(show_spinner=False)
def next_quarter(lei):
    """Forecasts for the quarter after the bank's latest origin, every model, with conformal intervals."""
    eng = engine()
    info = eng.bank_info(lei)
    r = eng.data[(eng.data["lei"] == lei) & (eng.data["qn"] == info["start_qn"])].copy()
    r["ar1"], r["ar2"] = r["clr_t"] * ANN, r["clr_tm1"] * ANN
    preds = {m: float(eng.models[m].predict(r).iloc[0]) for m in ("rf", "enet", "enet_linear")}
    xm = extra_models()
    preds["xgb"] = float(xm["xgb"].predict(r).iloc[0])
    for m in ("ardl_fe", "ardl_pooled"):
        v = xm[m].predict(r).iloc[0]
        preds[m] = float(v) if pd.notna(v) else np.nan
    preds["naive_last"] = float(r["ar1"].iloc[0]) if pd.notna(r["ar1"].iloc[0]) else np.nan
    h = clr_history(lei)
    h = h[(h["clr_flag"] == "ok") & (h["qn"] <= info["start_qn"]) & (h["qn"] > info["start_qn"] - 4)]
    preds["naive_mean4"] = float(h["clr_bps_ann"].mean()) if len(h) >= 1 else np.nan
    hw = interval_halfwidths()
    rows = []
    for m, v in preds.items():
        w = hw.get(m, {})
        rows.append({"model": m, "Model": MODEL_LABELS[m], "forecast_bps": v,
                     "lo80": v - w[80] if 80 in w else np.nan, "hi80": v + w[80] if 80 in w else np.nan,
                     "lo90": v - w[90] if 90 in w else np.nan, "hi90": v + w[90] if 90 in w else np.nan})
    return pd.DataFrame(rows), S.qstr(info["start_qn"] + 1), info["start"]


# ---- scenarios --------------------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False, max_entries=64)
def baseline_path(country, start, horizon):
    return engine().baseline_path(country, start, horizon)


def preset_path(country, start, horizon, preset, duration=None):
    base = baseline_path(country, start, horizon)
    if preset == "baseline":
        return base.copy()
    return engine().shock_path(base, PRESETS[preset], duration=duration, scenario=preset)


@st.cache_data(show_spinner=False, max_entries=64)
def run_scenario(lei, base, scen, horizon, bridge_horizon=4):
    return S.run_bank_scenario(lei, base, scen, horizon=horizon, bridge_horizon=min(bridge_horizon, horizon),
                               engine=engine())


@st.cache_data(show_spinner=False)
def baseline_checks(lei, horizon=4):
    """Range flags and Mahalanobis score of the bank's current baseline (for the standing extrapolation note)."""
    eng = engine()
    info = eng.bank_info(lei)
    base = baseline_path(info["country"], info["start"], horizon)
    flags = eng.range_flags(info["country"], base, info["start"], horizon)
    mh = eng.mahalanobis(info["country"], base, info["start"], horizon)
    outside = bool(flags["flag"].isin(["amber", "red"]).any() or mh["flag"].isin(["amber", "red"]).any())
    return outside, flags, mh


def scenario_shap(lei, path, horizon):
    """Random Forest SHAP by family for every step of a scenario forecast."""
    eng = engine()
    fc, feats = eng.forecast(lei, path, horizon=horizon, return_features=True)
    X = pd.DataFrame([{k: v for k, v in f.items() if k not in ("target_quarter", "_sources")} for f in feats])
    rf = eng.models["rf"]
    M = rf._matrix(X)
    sv = pd.DataFrame(shap_explainer().shap_values(M.values, check_additivity=False), columns=M.columns)
    cg = column_groups().set_index("column")["family"]
    g = sv.T.groupby(cg.reindex(sv.columns).fillna("other")).sum().T
    base = float(np.ravel(shap_explainer().expected_value)[0])
    g.index = [f["target_quarter"] for f in feats]
    return g, base, fc.set_index("target_quarter")["rf"]


# ---- uploads ----------------------------------------------------------------------------------------------------
def template_bytes(start=None):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "scenario_template.csv"
        S.write_template(p, start=start, engine=engine())
        return p.read_bytes()


def parse_upload(name, data, known_countries=None):
    """Read an uploaded CSV or Excel file and validate it. Returns (clean DataFrame or None, errors, warnings)."""
    try:
        if str(name).lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(data), dtype=str).fillna("")
        else:
            df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    except Exception as e:
        return None, [f"The file could not be read ({type(e).__name__}). Upload the CSV template or an Excel copy "
                      "of it."], []
    known = known_countries or engine().countries
    return S.validate_scenario_frame(df, known)


# ---- charts -----------------------------------------------------------------------------------------------------
def color_scale(models):
    return alt.Scale(domain=[MODEL_LABELS[m] for m in models], range=[MODEL_COLORS[m] for m in models])


def quarter_domain(*quarters):
    """Chronological list of quarter labels ('2020Q3') covering every quarter in the given collections, from the
    earliest to the latest, including any quarters in between that have no data (so time is evenly spaced).

    Used as the explicit x-axis order of every layer of a chart: with sort=None, Altair/Vega-Lite orders an
    ordinal axis by first appearance across layers, which scrambles quarters when layers start at different
    dates."""
    found = {str(q) for qs in quarters if qs is not None for q in (qs if not isinstance(qs, str) else [qs])
             if pd.notna(q)}
    if not found:
        return []
    nums = [S.qnum(q) for q in found]
    return [S.qstr(n) for n in range(min(nums), max(nums) + 1)]


def quarter_axis(field, title, domain):
    """Ordinal quarter x encoding whose order comes only from the explicit chronological scale domain (no sort=),
    shared by all layers."""
    return alt.X(f"{field}:O", title=title, scale=alt.Scale(domain=domain), axis=alt.Axis(labelAngle=-45))


def history_chart(hist, preds, nq, model, nq_quarter):
    """Actual CLR, the selected model's historical forecasts with 80/90% bands, and the next-quarter forecast."""
    layers = []
    a = hist[hist["clr_flag"] == "ok"].assign(series=MODEL_LABELS["actual"])
    models = ["actual", model]
    has_nq = nq is not None and pd.notna(nq["forecast_bps"])
    domain = quarter_domain(a["period"], None if preds is None else preds["period"], nq_quarter if has_nq else None)
    x = quarter_axis("period", "Quarter", domain)
    if preds is not None and len(preds):
        band90 = alt.Chart(preds).mark_area(opacity=0.12, color=MODEL_COLORS[model]).encode(
            x=x, y=alt.Y("lo90:Q", title="CLR, annualised bps"), y2="hi90:Q")
        band80 = alt.Chart(preds).mark_area(opacity=0.22, color=MODEL_COLORS[model]).encode(x=x, y="lo80:Q", y2="hi80:Q")
        line = alt.Chart(preds.assign(series=MODEL_LABELS[model])).mark_line(point=True, strokeWidth=2).encode(
            x=x, y="pred:Q", color=alt.Color("series:N", scale=color_scale(models), title=None),
            tooltip=[alt.Tooltip("period:O", title="Target quarter"), alt.Tooltip("pred:Q", title="Forecast (bps)", format=".1f"),
                     alt.Tooltip("lo80:Q", title="80% low", format=".1f"), alt.Tooltip("hi80:Q", title="80% high", format=".1f")])
        layers += [band90, band80, line]
    act = alt.Chart(a).mark_line(point=True, strokeWidth=2.5).encode(
        x=x, y=alt.Y("clr_bps_ann:Q", title="CLR, annualised bps"),
        color=alt.Color("series:N", scale=color_scale(models), title=None),
        tooltip=[alt.Tooltip("period:O", title="Quarter"), alt.Tooltip("clr_bps_ann:Q", title="Actual (bps)", format=".1f")])
    layers.append(act)
    if has_nq:
        n = pd.DataFrame([{"period": nq_quarter, **nq}])
        layers.append(alt.Chart(n).mark_rule(strokeWidth=2, color=MODEL_COLORS[model]).encode(x=x, y="lo90:Q", y2="hi90:Q"))
        layers.append(alt.Chart(n).mark_point(size=140, filled=True, shape="diamond", color=MODEL_COLORS[model]).encode(
            x=x, y="forecast_bps:Q",
            tooltip=[alt.Tooltip("period:O", title="Next quarter"), alt.Tooltip("forecast_bps:Q", title="Forecast", format=".1f"),
                     alt.Tooltip("lo90:Q", title="90% low", format=".1f"), alt.Tooltip("hi90:Q", title="90% high", format=".1f")]))
    return alt.layer(*layers).properties(height=360)


def scenario_chart(paths, highlight, models):
    d = paths[paths["model"].isin(models)].melt(id_vars=["target_quarter", "model", "model_label"],
                                                value_vars=["baseline_bps", "scenario_bps"], var_name="path",
                                                value_name="bps")
    d["path"] = d["path"].map({"baseline_bps": "Baseline", "scenario_bps": "Scenario"})
    d["Model"] = d["model"].map(MODEL_LABELS)
    d["width"] = np.where(d["model"] == highlight, 3.5, 1.8)
    # Lines without point markers: with point=True the Path legend falls back to filled black dots, which are
    # identical for both paths and invisible on a dark background. A stroke legend in a mid-grey shows the
    # dashed (baseline) and solid (scenario) line styles on both light and dark themes.
    return alt.Chart(d).mark_line().encode(
        x=quarter_axis("target_quarter", "Target quarter", quarter_domain(d["target_quarter"])),
        y=alt.Y("bps:Q", title="Forecast CLR, annualised bps"),
        color=alt.Color("Model:N", scale=color_scale(models), title="Model"),
        strokeDash=alt.StrokeDash("path:N", scale=alt.Scale(domain=["Baseline", "Scenario"], range=[[6, 4], [1, 0]]),
                                  title="Path",
                                  legend=alt.Legend(symbolType="stroke", symbolStrokeColor=MODEL_COLORS["actual"],
                                                    symbolStrokeWidth=3, symbolSize=600)),
        strokeWidth=alt.StrokeWidth("width:Q", legend=None),
        tooltip=["Model", "path", "target_quarter", alt.Tooltip("bps:Q", format=".1f", title="CLR (bps)")]
    ).properties(height=360)


def waterfall_chart(contrib, base, pred, title):
    """Cascade from the base value to the forecast, families ordered by |contribution|."""
    c = contrib[contrib.abs() > 1e-9].sort_values(key=np.abs, ascending=False)
    rows, cum = [], base
    for g, v in c.items():
        rows.append({"family": g, "start": cum, "end": cum + v, "value": v,
                     "direction": "raises forecast" if v > 0 else "lowers forecast"})
        cum += v
    rows.append({"family": "= forecast", "start": 0.0, "end": pred, "value": pred, "direction": "forecast"})
    d = pd.DataFrame(rows)
    d["label"] = d["value"].map(lambda v: f"{v:+.1f}")
    d.loc[d["family"] == "= forecast", "label"] = f"{pred:.1f}"
    order = list(d["family"])
    y = alt.Y("family:N", sort=order, title=None)
    bars = alt.Chart(d).mark_bar(cornerRadius=3).encode(
        y=y, x=alt.X("start:Q", title="Contribution to forecast, annualised bps"), x2="end:Q",
        color=alt.Color("direction:N", scale=alt.Scale(domain=["raises forecast", "lowers forecast", "forecast"],
                                                       range=["#e34948", "#2a78d6", "#888780"]), title=None),
        tooltip=["family", alt.Tooltip("value:Q", format=".2f", title="bps")])
    text = alt.Chart(d).mark_text(align="left", dx=4, fontSize=11).encode(
        y=y, x=alt.X("max_x:Q"), text="label:N").transform_calculate(max_x="max(datum.start, datum.end)")
    rule = alt.Chart(pd.DataFrame({"x": [base]})).mark_rule(strokeDash=[3, 3], color="#888780").encode(x="x:Q")
    return alt.layer(bars, text, rule).properties(height=30 * len(d) + 40, title=title)


def friendly_error(where, exc):
    """Show a readable message instead of a crash, with technical details tucked away."""
    import traceback
    msg = str(exc) if isinstance(exc, (ValueError, CB.BridgeInputError, S.ScenarioUploadError)) else \
        "an unexpected error occurred while preparing this view."
    st.error(f"**{where} could not be shown.** {msg}", icon="⚠️")
    with st.expander("Technical details"):
        st.code("".join(traceback.format_exception(exc)))
