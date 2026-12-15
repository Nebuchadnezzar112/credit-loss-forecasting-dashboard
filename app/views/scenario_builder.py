"""Tab 2 - Scenario Builder: editable macro path, presets, flags, baseline vs scenario CLR paths."""

import numpy as np
import pandas as pd
import streamlit as st

import core as C
import scenario as S

COMPARE = ["rf", "enet", "enet_linear"]


def _state_key(ctx):
    return f"path::{ctx['lei']}::{ctx['horizon']}"


def flag_table(flags):
    piv_v = flags.pivot(index="variable", columns="quarter", values="value")
    piv_f = flags.pivot(index="variable", columns="quarter", values="flag")
    cols = sorted(piv_v.columns, key=S.qnum)
    order = [v for v in S.FLAG_VARS if v in piv_v.index]
    piv_v, piv_f = piv_v.loc[order, cols], piv_f.loc[order, cols]
    shade = {"green": "", "amber": "background-color: rgba(237,161,0,0.35)",
             "red": "background-color: rgba(227,73,72,0.45)", "missing": "color: #888780"}
    styles = piv_f.apply(lambda col: col.map(lambda f: shade.get(f, "")))
    return piv_v.style.format("{:.2f}", na_rep="-").apply(lambda _: styles, axis=None)


def render(ctx):
    eng = C.engine()
    lei, h = ctx["lei"], ctx["horizon"]
    info = eng.bank_info(lei)
    country, start = info["country"], info["start"]
    key = _state_key(ctx)
    st.markdown(f"Macro path for **{country}** for the {h} quarter(s) after the start quarter **{start}**, pre-filled "
                "with the baseline (macro held at the start-quarter values). Edit any cell, or apply a preset. A path "
                "value for quarter q first affects the forecast for quarter q+1.")

    c1, c2, c3, c4 = st.columns([1, 1, 1, 2])
    duration = c4.slider("Shock duration (quarters)", 1, h, h, key=f"dur::{lei}::{h}",
                         help="Presets hold the shock for the whole horizon by default; a shorter duration reverts "
                              "to the baseline afterwards.")
    if key not in st.session_state:
        st.session_state[key] = C.preset_path(country, start, h, "baseline")
        st.session_state[key + "::ver"] = 0
        st.session_state[key + "::name"] = "baseline"
    for col, name in [(c1, "baseline"), (c2, "mild adverse"), (c3, "severe adverse")]:
        if col.button(name.capitalize(), key=f"btn::{name}::{key}", width="stretch"):
            st.session_state[key] = C.preset_path(country, start, h, name, None if duration == h else duration)
            st.session_state[key + "::ver"] += 1
            st.session_state[key + "::name"] = name
    st.caption("Mild adverse: GDP -1% y/y, unemployment +1 pt, VIX 30. Severe adverse: GDP -3% y/y, unemployment "
               f"+3 pts, VIX 40. Current preset: **{st.session_state[key + '::name']}** (edits are applied on top).")

    cur = st.session_state[key]
    edit_cols = ["quarter"] + S.PATH_VARS
    edited = st.data_editor(
        cur[edit_cols], key=f"editor::{key}::{st.session_state[key + '::ver']}", hide_index=True,
        width="stretch", disabled=["quarter"], num_rows="fixed",
        column_config={v: st.column_config.NumberColumn(C.PATH_LABELS[v], format="%.2f") for v in S.PATH_VARS})
    if edited[S.PATH_VARS].isna().any().any():
        st.warning("Some cells are empty; the models will impute them as in training.", icon="ℹ️")
    scen = edited.assign(scenario="scenario", country=country)[S.TEMPLATE_COLUMNS]
    base = C.baseline_path(country, start, h)

    with st.spinner("Running baseline and scenario forecasts ..."):
        res = C.run_scenario(lei, base, scen, h)
    st.session_state.setdefault("scenario_results", {})[lei] = {"path": scen, "result": res, "horizon": h}

    flags, mh = res["range_flags"], res["mahalanobis"]
    n_red, n_amber = int((flags["flag"] == "red").sum()), int((flags["flag"] == "amber").sum())
    mh_s = mh[mh["path"] == "scenario"]
    any_red = n_red > 0 or (mh_s["flag"] == "red").any()
    if any_red:
        reds = sorted(flags.loc[flags["flag"] == "red", "variable"].unique())
        st.error("🔴 **Extrapolation warning.** " + (f"{', '.join(reds)} lie(s) outside the training min-max. " if reds else "")
                 + ("The macro combination is less plausible than anything in the training data (Mahalanobis). " if (mh_s["flag"] == "red").any() else "")
                 + "Tree models cannot extrapolate beyond the training range and both saved models clip inputs at the "
                 "training 1st/99th percentiles, so the response is likely understated. Random Forest is shown beside "
                 "Elastic Net (clipped and unclipped) for comparison; treat results as indicative only.")
    elif n_amber:
        st.warning(f"🟠 {n_amber} value(s) lie outside the training 1st-99th percentile (amber).")
    else:
        st.success("🟢 All path values lie within the training 1st-99th percentile.")

    models = COMPARE + ["naive_mean4"]          # Random Forest always beside Elastic Net (clipped and unclipped)
    st.subheader("CLR path: baseline vs scenario")
    st.altair_chart(C.scenario_chart(res["clr_paths"], ctx["model"], models), width="stretch", theme="streamlit")
    st.caption(f"Dashed: baseline; solid: scenario. Thicker line: the model selected in the sidebar "
               f"({C.MODEL_LABELS[ctx['model']]}). Static balance sheet; predicted CLR fed back recursively.")
    p = res["clr_paths"]
    wide = p.pivot(index="target_quarter", columns="model_label", values=["baseline_bps", "scenario_bps"])
    wide.columns = [f"{m}: {'baseline' if k == 'baseline_bps' else 'scenario'}" for k, m in wide.columns]
    wide = wide.loc[sorted(wide.index, key=S.qnum)]
    with st.expander("Table: CLR paths per model (annualised bps)"):
        st.dataframe(wide.style.format("{:.1f}"), width="stretch")

    st.subheader("Scenario checks")
    st.markdown(f"Range flags (🟠 amber: outside the training 1st-99th percentile; 🔴 red: outside the training "
                f"min-max): **{n_red} red, {n_amber} amber** cells. Derived variables (changes, slope) are included "
                "because the models use them.")
    st.dataframe(flag_table(flags), width="stretch")
    m2 = mh.pivot(index="target_quarter", columns="path", values="mahalanobis")
    m2 = m2.loc[sorted(m2.index, key=S.qnum)]
    f2 = mh.pivot(index="target_quarter", columns="path", values="flag").loc[m2.index]
    m2 = m2.round(2).astype(str) + " " + f2.apply(lambda c: c.map(C.FLAG_ICON))
    st.markdown(f"Mahalanobis distance of each step's macro feature vector from the training data (amber > training "
                f"95th percentile {eng._mh_p95:.2f}; red > training maximum {eng._mh_max:.2f}):")
    st.dataframe(m2, width="stretch")
    with st.expander("Training ranges used for the flags"):
        r = eng.ranges.copy()
        r.index = [C.PATH_LABELS.get(i, i) for i in r.index]
        st.dataframe(r.style.format("{:.2f}"), width="stretch")
