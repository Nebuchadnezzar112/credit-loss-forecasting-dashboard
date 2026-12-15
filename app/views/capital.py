"""Tab 5 - Capital Impact and Early Warning: bridge inputs, thresholds, alerts, sensitivity grid."""

import pandas as pd
import streamlit as st

import core as C
import scenario as S

LABEL = C.CB.LABEL


def render(ctx):
    eng = C.engine()
    lei, h, model = ctx["lei"], ctx["horizon"], ctx["model"]
    info = eng.bank_info(lei)
    if any(pd.isna(info[k]) or info[k] is None for k in ("gross_loans", "cet1", "rwa")):
        st.warning("Gross loans, CET1 or RWA are missing for this bank at the start quarter, so the capital bridge "
                   "cannot be computed (e.g. national-GAAP reporters without IFRS 9 staging).")
        return
    st.warning(f"⚠️ {LABEL}. Static balance sheet; tax shield, add-backs and RWA migration simplified (Section 3.16).")

    srcs = ["Severe adverse preset (held for the horizon)", "Mild adverse preset (held for the horizon)",
            "Scenario Builder path"]
    src = st.radio("Stress scenario", srcs, horizontal=True, key="cap_src")
    if src.startswith("Scenario Builder"):
        sres = st.session_state.get("scenario_results", {}).get(lei)
        if not sres:
            st.info("Run a scenario in the Scenario Builder tab first.")
            return
        res = sres["result"]
    else:
        preset = "severe adverse" if src.startswith("Severe") else "mild adverse"
        base = C.baseline_path(info["country"], info["start"], h)
        scen = C.preset_path(info["country"], info["start"], h, preset)
        with st.spinner("Running scenario ..."):
            res = C.run_scenario(lei, base, scen, h)

    st.subheader("Assumptions")
    c1, c2, c3, c4, c5 = st.columns(5)
    tax = c1.slider("Tax rate (%)", 0, 50, 25, key="tax") / 100
    rwa_g = c2.slider("RWA growth (%)", 0, 30, 0, key="rwag") / 100
    hz = c3.slider("Horizon (quarters)", 1, h, min(4, h), key=f"hz::{h}")
    add_back = c4.slider("Add-back factor", 0.0, 1.0, 0.0, 0.05, key="addback",
                         help="Share of the after-tax incremental impairment added back to CET1 (e.g. IFRS 9 transitional).")
    ppp = c5.number_input("Pre-provision profit over horizon (EUR m)", min_value=0.0, value=0.0, step=100.0, key="ppp")
    t1, t2 = st.columns(2)
    clr_thr = t1.number_input("Early-warning threshold: CLR (annualised bps)", min_value=0.0, value=100.0, step=10.0, key="clr_thr")
    cet_thr = t2.number_input("Early-warning threshold: CET1 ratio (%)", min_value=0.0, max_value=100.0, value=10.5,
                              step=0.5, key="cet_thr")

    p = res["clr_paths"]
    pm = p[p["model"] == model].reset_index(drop=True)
    if pm[["baseline_bps", "scenario_bps"]].head(hz).isna().any().any():
        st.warning(f"{C.MODEL_LABELS[model]} has no forecast for part of the horizon for this bank.")
        return
    r = C.CB.capital_impact(list(pm["baseline_bps"]), list(pm["scenario_bps"]), info["gross_loans"], info["cet1"],
                            info["rwa"], tax, rwa_g, hz, add_back, ppp)

    st.subheader(f"Capital impact: {C.MODEL_LABELS[model]}, {hz} quarter(s)")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Incremental impairment", f"EUR {r.incremental_impairment:,.0f} m")
    m1.caption(f"⚠️ {LABEL}")
    m2.metric("CET1 ratio at start", f"{r.cet1_ratio_start * 100:.2f}%")
    m2.caption(f"⚠️ {LABEL}")
    m3.metric("CET1 ratio post-stress", f"{r.cet1_ratio_post * 100:.2f}%", f"{r.cet1_ratio_change_pp:+.2f} pp",
              delta_color="normal")
    m3.caption(f"⚠️ {LABEL}")
    m4.metric("Post-stress CET1", f"EUR {r.cet1_post:,.0f} m")
    m4.caption(f"⚠️ {LABEL}")
    st.caption(f"Starting gross loans EUR {info['gross_loans']:,.0f} m, CET1 EUR {info['cet1']:,.0f} m, RWA "
               f"EUR {info['rwa']:,.0f} m ({info['start']}). Cumulative CLR over the horizon: baseline "
               f"{r.cumulative_clr_baseline * 100:.2f}%, stressed {r.cumulative_clr_stressed * 100:.2f}%.")

    st.subheader("Early warning")
    alerts = []
    peak = pm["scenario_bps"].head(hz).max()
    if peak > clr_thr:
        q = pm.loc[pm["scenario_bps"].head(hz).idxmax(), "target_quarter"]
        alerts.append(f"Scenario CLR reaches {peak:.0f} bps in {q}, above the {clr_thr:.0f} bps threshold.")
    nq, nq_q, _ = C.next_quarter(lei)
    nq_v = nq.set_index("model").loc[model, "forecast_bps"]
    if pd.notna(nq_v) and nq_v > clr_thr:
        alerts.append(f"Next-quarter baseline forecast ({nq_q}) is {nq_v:.0f} bps, above the {clr_thr:.0f} bps threshold.")
    if r.cet1_ratio_post * 100 < cet_thr:
        alerts.append(f"Post-stress CET1 ratio {r.cet1_ratio_post * 100:.2f}% is below the {cet_thr:.1f}% threshold "
                      f"({LABEL.lower()}).")
    if r.cet1_ratio_start * 100 < cet_thr:
        alerts.append(f"The starting CET1 ratio {r.cet1_ratio_start * 100:.2f}% is already below the {cet_thr:.1f}% threshold.")
    if alerts:
        for a in alerts:
            st.error(f"**ALERT:** {a}", icon="🚨")
    else:
        st.success(f"No threshold breached (CLR ≤ {clr_thr:.0f} bps; post-stress CET1 ratio ≥ {cet_thr:.1f}%).", icon="✅")

    st.subheader("Sensitivity grid: post-stress CET1 ratio")
    grid = pd.DataFrame(C.CB.sensitivity_grid(list(pm["baseline_bps"]), list(pm["scenario_bps"]), info["gross_loans"],
                                              info["cet1"], info["rwa"], add_back, ppp))
    if grid.empty:
        st.info("The forecast horizon is shorter than 4 quarters; increase it in the sidebar to see the grid.")
    else:
        piv = grid.pivot_table(index=["horizon", "rwa_growth"], columns="tax", values="cet1_ratio_post") * 100
        piv.index = [f"H = {hh} q, RWA +{g * 100:.0f}%" for hh, g in piv.index]
        piv.columns = [f"tax {t * 100:.0f}%" for t in piv.columns]
        st.dataframe(piv.style.format("{:.2f}%").apply(
            lambda col: ["background-color: rgba(227,73,72,0.35)" if v < cet_thr else "" for v in col]),
            width="stretch")
        st.caption(f"⚠️ {LABEL}. Shaded cells fall below the CET1 threshold. Horizons beyond the sidebar horizon "
                   "are omitted.")
