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
