"""
Credit Loss Rate early-warning and stress dashboard (proposal Sections 3.17-3.18).

Run from the project folder:   streamlit run app/app.py

Uses the saved artefacts only (no retraining): src/scenario.py (engine, scenario runs, flags, bridge),
src/capital_bridge.py, data/processed/predictions_models.csv, models/ml/shap/.
"""

import sys
from pathlib import Path

import streamlit as st

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
sys.path.insert(0, str(APP / "views"))

import core as C  # noqa: E402

st.set_page_config(page_title="Credit Loss Rate dashboard", page_icon="📉", layout="wide")


def sidebar():
    banks, latest = C.bank_options()
    labels = banks["label"].tolist()
    default = next((i for i, l in enumerate(labels) if l.startswith("DEUTSCHE BANK")), 0)
    st.sidebar.header("Selection")
    label = st.sidebar.selectbox("Bank (type to search)", labels, index=default, key="bank",
                                 help=f"{len(labels)} banks reporting at the latest quarter ({latest}).")
    model = st.sidebar.selectbox("Model", C.SELECTABLE, index=0, key="model", format_func=lambda m: C.MODEL_LABELS[m],
                                 help="Random Forest is the main model; the others are shown for comparison.")
    horizon = st.sidebar.slider("Scenario horizon (quarters)", 1, 12, 8, key="horizon")
    lei = banks.loc[banks["label"] == label, "lei"].iloc[0]
    st.sidebar.divider()
    st.sidebar.caption(f"Bank data: EBA Transparency Exercise, latest reference date {latest}. Models fitted on "
                       "2018Q4-2021Q4 and evaluated on 2022-2024. Units: CLR in annualised basis points; capital in "
                       "EUR millions.")
    return {"lei": lei, "label": label, "model": model, "horizon": horizon, "latest": latest}


def main():
    try:
        ctx = sidebar()
    except Exception as e:                              # data or models missing
        C.friendly_error("The dashboard", e)
        st.stop()
    st.warning(C.BANNER, icon="⚠️")
    st.title("Credit Loss Rate: forecasts, scenarios and capital impact")
    st.markdown(f"**{ctx['label']}** · model: **{C.MODEL_LABELS[ctx['model']]}** · scenario horizon: **{ctx['horizon']} "
                f"quarter(s)**")
    try:
        outside, _, _ = C.baseline_checks(ctx["lei"])
        if outside:
            st.info(f"**Note:** {C.EXTRAPOLATION_NOTE}", icon="🧭")
    except Exception as e:
        C.friendly_error("The baseline check", e)

    import capital
    import explain
    import forecast
    import scenario_builder
    import upload
    tabs = st.tabs(["Credit Loss Forecast", "Scenario Builder", "Official Scenario Upload", "Explainability",
                    "Capital Impact and Early Warning"])
    for tab, (name, view) in zip(tabs, [("Credit Loss Forecast", forecast), ("Scenario Builder", scenario_builder),
                                        ("Official Scenario Upload", upload), ("Explainability", explain),
                                        ("Capital Impact and Early Warning", capital)]):
        with tab:
            try:
                view.render(ctx)
            except Exception as e:
                C.friendly_error(name, e)


main()
