"""Tab 1 - Credit Loss Forecast: history, next-quarter forecast with 80/90% intervals, benchmarks."""

import pandas as pd
import streamlit as st

import core as C

MIN_HISTORY = 4
NO_INTERVAL_REASON = {
    "enet_linear": "it is a scenario-comparison variant (the Elastic Net without input clipping) with no out-of-sample "
                   "forecast history, and the 80%/90% intervals are calibrated on each model's own out-of-sample "
                   "errors (split conformal)",
}


def render(ctx):
    lei, model = ctx["lei"], ctx["model"]
    hist = C.clr_history(lei)
    usable = hist[hist["clr_flag"] == "ok"]
    nq, nq_quarter, start = C.next_quarter(lei)
    st.caption(f"Bank data as of the {start} reference date (EBA Transparency Exercise); forecast for {nq_quarter}. "
               f"Data downloaded {C.data_as_of()}. CLR = quarterly impairment / previous-quarter gross loans at "
               "amortised cost, annualised, in basis points.")

    sel = nq.set_index("model").loc[model]
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{C.MODEL_LABELS[model]}: forecast for {nq_quarter}",
              f"{sel['forecast_bps']:.0f} bps" if pd.notna(sel["forecast_bps"]) else "n/a")
    if pd.notna(sel["lo80"]):
        c2.metric("80% interval", f"{sel['lo80']:.0f} to {sel['hi80']:.0f} bps")
        c3.metric("90% interval", f"{sel['lo90']:.0f} to {sel['hi90']:.0f} bps")
    else:
        c2.info("No prediction interval for this model (it is a scenario-comparison variant).")
    last = usable["clr_bps_ann"].iloc[-1] if len(usable) else None
    if last is not None:
        st.caption(f"Latest actual CLR ({usable['period'].iloc[-1]}): {last:.0f} bps. Intervals are split-conformal, "
                   "calibrated on 2020-2021 validation quarters; they were wider than needed in the 2022-2024 test "
                   "period (coverage 90-97% for nominal 80/90%).")

    if len(usable) < MIN_HISTORY:
        st.warning(f"Not enough history to chart for this bank: {len(usable)} usable CLR quarter(s) "
                   f"(at least {MIN_HISTORY} needed). The forecasts above are shown, but treat them with extra care.",
                   icon="ℹ️")
    else:
        p = C.predictions()
        p = p[p["lei"] == lei]
        hist_model = model if model in p.columns else None
        if hist_model is None:
            st.info(f"{C.MODEL_LABELS[model]} has no historical out-of-sample forecasts (it is used for scenario "
                    "comparison only); the chart shows the actual CLR and the next-quarter forecast.")
            preds = None
        else:
            preds = p[["target_period", hist_model, f"{hist_model}_lo80", f"{hist_model}_hi80",
                       f"{hist_model}_lo90", f"{hist_model}_hi90", "split"]].dropna(subset=[hist_model])
            preds.columns = ["period", "pred", "lo80", "hi80", "lo90", "hi90", "split"]
        chart = C.history_chart(hist, preds, sel.to_dict(), model, nq_quarter)
        st.altair_chart(chart, width="stretch", theme="streamlit")
        st.caption("Grey: actual CLR. Coloured line and bands: the selected model's out-of-sample forecasts for "
                   "each target quarter (2020Q2-2021Q4 out-of-fold validation, 2022-2025 from the model fitted on "
                   "2018Q4-2021Q4) with 80% (darker) and 90% bands. Diamond: next-quarter forecast with its 90% interval.")

    st.subheader(f"All models: forecast for {nq_quarter}")
    t = nq.copy()
    order = ["rf", "xgb", "enet", "enet_linear", "ardl_pooled", "ardl_fe", "naive_mean4", "naive_last"]
    t["order"] = t["model"].map({m: i for i, m in enumerate(order)})
    t = t.sort_values("order")
    show = t[["Model", "forecast_bps", "lo80", "hi80", "lo90", "hi90"]].rename(columns={
        "forecast_bps": "Forecast (bps)", "lo80": "80% low", "hi80": "80% high", "lo90": "90% low", "hi90": "90% high"})
    # format as text so missing values read "n/a" (st.dataframe shows raw NaN as "None", ignoring Styler na_rep)
    num_cols = list(show.columns[1:])
    show[num_cols] = show[num_cols].apply(lambda col: col.map(lambda v: "n/a" if pd.isna(v) else f"{v:.1f}"))
    st.dataframe(show, hide_index=True, width="stretch")
    notes = []
    for _, r in t.iterrows():
        if pd.isna(r["forecast_bps"]):
            notes.append(f"**{r['Model']}**: n/a because this model needs inputs that are missing for this bank "
                         "(its recent CLR history), so it makes no forecast and has no interval.")
        elif pd.isna(r["lo80"]):
            notes.append(f"**{r['Model']}**: no interval because {NO_INTERVAL_REASON.get(r['model'], 'it has no out-of-sample forecast history to calibrate one')}.")
    if notes:
        st.caption("n/a: " + " ".join(notes))
    st.caption("Test-period RMSE (2022-2024, annualised bps): Random Forest 40.0, XGBoost 41.1, trailing mean 44.5, "
               "Elastic Net 44.4, pooled ARDL 45.8, CLR(t) 55.9, panel ARDL 61.5 (model_report.md).")
