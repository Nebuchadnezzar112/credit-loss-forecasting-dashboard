"""Tab 4 - Explainability: grouped global SHAP importance and waterfalls (Random Forest)."""

import altair as alt
import pandas as pd
import streamlit as st

import core as C
import scenario as S

LEVEL_COLORS = {"bank-specific": "#2a78d6", "global": "#eb6834", "country macro": "#1baf7a",
                "country identifier": "#eda100"}


def render(ctx):
    st.info(C.SHAP_NOTE, icon="ℹ️")
    if ctx["model"] != "rf":
        st.caption(f"SHAP values are shown for the Random Forest (main model); the sidebar model is "
                   f"{C.MODEL_LABELS[ctx['model']]}.")
    g = C.shap_groups()
    cg = C.column_groups().drop_duplicates("family").set_index("family")["level"]
    test = g[(g["split"] == "test") & (g["has_target"] == 1)]
    cols = [c for c in g.columns if c.startswith("group__")]
    imp = test[cols].abs().mean()
    imp.index = [c.replace("group__", "") for c in imp.index]
    d = pd.DataFrame({"family": imp.index, "share": imp.values / imp.sum() * 100})
    d["level"] = d["family"].map(cg).fillna("other")
    lv = d.groupby("level")["share"].sum().sort_values(ascending=False)
    st.subheader("What drives the forecasts (Random Forest, test period 2022-2024)")
    cols_m = st.columns(len(lv))
    for col, (k, v) in zip(cols_m, lv.items()):
        col.metric(k.capitalize(), f"{v:.0f}%")
    chart = alt.Chart(d).mark_bar(cornerRadiusEnd=3).encode(
        y=alt.Y("family:N", sort="-x", title=None), x=alt.X("share:Q", title="Share of total attribution (%)"),
        color=alt.Color("level:N", title="Level", scale=alt.Scale(domain=list(LEVEL_COLORS), range=list(LEVEL_COLORS.values()))),
        tooltip=["family", "level", alt.Tooltip("share:Q", format=".1f", title="share %")]).properties(height=380)
    st.altair_chart(chart, width="stretch", theme="streamlit")
    st.caption("Mean absolute SHAP value per variable family (sum of the family's features), as a share of the total. "
               "Correlated variables share attribution; read families, not single lags (shap_report.md).")

    st.subheader("Why this forecast? (waterfall)")
    lei = ctx["lei"]
    sres = st.session_state.get("scenario_results", {}).get(lei)
    src = st.radio("Explain", ["Bank-quarter forecast", "Scenario forecast (from the Scenario Builder)"],
                   horizontal=True, key="explain_src")
    if src.startswith("Bank"):
        rows = g[g["lei"] == lei].copy()
        rows = rows.iloc[sorted(range(len(rows)), key=lambda i: S.qnum(rows["period"].iloc[i]))]
        opts = [f"{t} (forecast made at {p})" for p, t in zip(rows["period"], rows["target_period"])]
        pick = st.selectbox("Target quarter", opts, index=len(opts) - 1, key=f"wf::{lei}")
        r = rows.iloc[opts.index(pick)]
        contrib = r[cols]
        contrib.index = [c.replace("group__", "") for c in cols]
        title = f"{r['bank_name']}: forecast for {r['target_period']} = {r['prediction']:.1f} bps"
        st.altair_chart(C.waterfall_chart(contrib.astype(float), float(r["base_value"]), float(r["prediction"]), title),
                        width="stretch", theme="streamlit")
    else:
        if not sres:
            st.info("Run a scenario in the Scenario Builder tab first.")
            return
        with st.spinner("Computing SHAP values for the scenario forecast ..."):
            gs, base, pred = C.scenario_shap(lei, sres["path"], sres["horizon"])
        q = st.selectbox("Scenario target quarter", list(gs.index), key=f"wfs::{lei}")
        title = f"Scenario forecast for {q} = {pred[q]:.1f} bps (Random Forest)"
        st.altair_chart(C.waterfall_chart(gs.loc[q].astype(float), base, float(pred[q]), title),
                        width="stretch", theme="streamlit")
    st.caption("Bars start at the base value (average training forecast) and add each family's contribution; red "
               "raises the forecast, blue lowers it. Predictive associations, not causal effects.")
