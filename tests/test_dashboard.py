"""Smoke tests for the Streamlit dashboard (app/app.py) using Streamlit's AppTest, plus the upload parser."""

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app" / "app.py"
sys.path.insert(0, str(ROOT / "app"))

BANKS = {
    "Deutsche Bank (long history)": "DEUTSCHE BANK AKTIENGESELLSCHAFT (DE)",
    "Swedbank (non-euro)": "Swedbank - Grupp (SE)",
    "Revolut (short history)": "Revolut Holdings Europe UAB (LT)",
    "J.P. Morgan SE (no usable CLR, no gross loans)": "J.P. Morgan SE (DE)",
}
TABS = ["Credit Loss Forecast", "Scenario Builder", "Official Scenario Upload", "Explainability",
        "Capital Impact and Early Warning"]


@pytest.fixture(scope="module")
def app():
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    return at


def assert_healthy(at):
    assert not at.exception, [e.value for e in at.exception]
    failed = [e.value for e in at.error if "could not be shown" in e.value]
    assert not failed, failed
    assert len(at.tabs) == 5 and [t.label for t in at.tabs] == TABS
    assert any("Decision-support prototype" in w.value for w in at.warning), "banner missing"


def test_app_opens_with_banner_and_five_tabs(app):
    assert_healthy(app)
    assert any("outside the 2018-2021 training data" in i.value for i in app.info), "extrapolation note missing"
    assert any("SHAP shows predictive associations" in i.value for i in app.info)


@pytest.mark.parametrize("case", list(BANKS))
def test_every_tab_loads_for_each_bank(app, case):
    app.selectbox(key="bank").set_value(BANKS[case]).run()
    assert_healthy(app)
    if "short history" in case or "no usable" in case:
        assert any("Not enough history" in w.value for w in app.warning)
    if "no gross loans" in case:
        assert any("capital bridge cannot be computed" in w.value for w in app.warning)
    else:
        assert any(m.label == "CET1 ratio post-stress" for m in app.metric)


def test_comparison_models_and_short_horizon(app):
    app.selectbox(key="bank").set_value(BANKS["Deutsche Bank (long history)"])
    for model in ("enet", "enet_linear", "naive_mean4"):
        app.selectbox(key="model").set_value(model).run()
        assert_healthy(app)
    app.selectbox(key="model").set_value("rf")
    app.slider(key="horizon").set_value(2).run()
    assert_healthy(app)


def test_upload_parser_accepts_template_and_rejects_broken_file():
    import core as C
    good = C.template_bytes("2025Q2")
    clean, errors, warnings = C.parse_upload("scenario_template.csv", good)
    assert not errors and clean is not None and set(clean["scenario"]) == {"baseline", "adverse", "severe adverse"}
    df = pd.read_csv(pd.io.common.BytesIO(good), dtype=str)
    df.loc[0, "country"] = "ZZ"
    df.loc[1, "quarter"] = "Q3-2025"
    df.loc[2, "vix"] = "forty"
    clean, errors, warnings = C.parse_upload("broken.csv", df.to_csv(index=False).encode())
    text = "\n".join(errors)
    assert clean is None
    assert "line 2: unknown country code 'ZZ'" in text
    assert "line 3: bad quarter 'Q3-2025'" in text
    assert "line 4: vix = 'forty' is not a number" in text
    clean, errors, _ = C.parse_upload("garbage.xlsx", b"not an excel file")
    assert clean is None and "could not be read" in errors[0]


# ---- quarter order on chart x-axes -------------------------------------------------------------------------------
def _x_domains(spec):
    """x-axis scale domains of every layer of a (possibly layered) Vega-Lite spec."""
    layers = spec.get("layer", [spec])
    for layer in layers:
        assert "sort" not in layer["encoding"]["x"], "quarter order must come from the scale domain only"
    return [layer["encoding"]["x"]["scale"]["domain"] for layer in layers]


def _chronological(domain):
    import scenario as S
    nums = [S.qnum(q) for q in domain]
    return nums == list(range(nums[0], nums[0] + len(nums)))


def test_quarter_domain_is_chronological_with_gaps():
    import core as C
    assert C.quarter_domain(["2021Q1", "2019Q4", "2020Q2"], "2021Q2") == \
        ["2019Q4", "2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2"]
    assert C.quarter_domain([], None) == []


def test_forecast_chart_quarters_chronological_in_every_layer():
    """Regression: the forecast layers start at 2020Q2 while actual CLR starts in 2018Q4, so first-appearance
    ordering put 2018Q4-2020Q1 after 2025Q2. Every layer must share one chronological domain."""
    import core as C
    lei, model = "7LTWFZYICNSX8D621K86", "rf"                 # Deutsche Bank
    hist = C.clr_history(lei)
    nq, nq_quarter, _ = C.next_quarter(lei)
    p = C.predictions()
    p = p[p["lei"] == lei]
    preds = p[["target_period", model, f"{model}_lo80", f"{model}_hi80", f"{model}_lo90", f"{model}_hi90",
               "split"]].dropna(subset=[model])
    preds.columns = ["period", "pred", "lo80", "hi80", "lo90", "hi90", "split"]
    nq_row = nq.set_index("model").loc[model].to_dict()
    spec = C.history_chart(hist, preds, nq_row, model, nq_quarter).to_dict()
    domains = _x_domains(spec)
    assert len(domains) == 6 and all(d == domains[0] for d in domains)     # 2 bands, forecast, actual, rule, point
    d = domains[0]
    actual = hist.loc[hist["clr_flag"] == "ok", "period"]
    assert _chronological(d)
    assert d[0] == min(actual, key=lambda q: C.S.qnum(q)) and d[-1] == nq_quarter
    assert d.index(d[0]) < d.index("2020Q2") < d.index("2025Q2") < d.index(nq_quarter)


def test_scenario_chart_quarters_chronological_even_if_rows_shuffled():
    import core as C
    q = [f"{y}Q{k}" for y in (2025, 2026, 2027) for k in (1, 2, 3, 4)][2:12]
    paths = pd.DataFrame([{"target_quarter": t, "model": m, "model_label": C.MODEL_LABELS[m],
                           "baseline_bps": 1.0, "scenario_bps": 2.0} for m in ("rf", "enet") for t in q])
    paths = paths.sample(frac=1, random_state=0)
    d = _x_domains(C.scenario_chart(paths, "rf", ["rf", "enet"]).to_dict())[0]
    assert d == q and _chronological(d)
