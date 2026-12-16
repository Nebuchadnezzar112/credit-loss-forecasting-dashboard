"""Tests for the scenario engine (Sections 3.5, 3.15). Uses the saved models and processed data."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import scenario as S  # noqa: E402

LEI = "7LTWFZYICNSX8D621K86"          # Deutsche Bank (DE), latest quarter 2025Q2


@pytest.fixture(scope="module")
def eng():
    return S.get_engine()


@pytest.fixture(scope="module")
def base(eng):
    return eng.baseline_path("DE", eng.bank_info(LEI)["start"], 12)


def test_no_future_dated_feature(eng, base):
    fc, feats = eng.forecast(LEI, base, horizon=12, return_features=True)
    for row in feats:
        target = S.qnum(row["target_quarter"])
        assert max(row["_sources"].values()) <= target - 1, f"future-dated feature for {row['target_quarter']}"


def test_changing_a_path_quarter_never_moves_earlier_forecasts(eng, base):
    """Perturbing the path in quarter q may only affect targets after q."""
    ref = eng.forecast(LEI, base, horizon=12)
    q = sorted(base["quarter"], key=S.qnum)[5]                      # 6th path quarter
    shocked = base.copy()
    shocked.loc[shocked["quarter"] == q, ["vix", "unemp", "gdp_yoy"]] = [33.0, 15.0, -10.0]
    new = eng.forecast(LEI, shocked, horizon=12)
    upto = ref["target_quarter"].map(S.qnum) <= S.qnum(q)
    for m in ("rf", "enet", "enet_linear"):
        assert np.allclose(ref.loc[upto, m], new.loc[upto, m]), m
    assert not np.allclose(ref.loc[~upto, "enet_linear"], new.loc[~upto, "enet_linear"])


def test_range_flags_trigger(eng, base):
    lim = eng.ranges.loc["vix"]
    s = eng.bank_info(LEI)["start"]
    p = base.copy()
    qs = sorted(p["quarter"], key=S.qnum)
    mid = (lim["p01"] + lim["p99"]) / 2
    amber_low = lim["min"] + 0.5 * (lim["p01"] - lim["min"]) if lim["p01"] > lim["min"] else None
    p.loc[p["quarter"] == qs[0], "vix"] = mid
    p.loc[p["quarter"] == qs[1], "vix"] = lim["max"] + 10           # beyond training max -> red
    p.loc[p["quarter"] == qs[2], "vix"] = lim["min"] - 1             # below training min -> red
    if amber_low is not None:
        p.loc[p["quarter"] == qs[3], "vix"] = amber_low              # between min and p01 -> amber
    f = eng.range_flags("DE", p, s).query("variable == 'vix'").set_index("quarter")["flag"]
    assert f[qs[0]] == "green" and f[qs[1]] == "red" and f[qs[2]] == "red"
    if amber_low is not None:
        assert f[qs[3]] == "amber"
    # amber on the high side: unemployment change between the training p99 and max
    lu = eng.ranges.loc["d_unemp_yoy"]
    target = (lu["p99"] + lu["max"]) / 2
    hist_unemp = eng.macro.set_index(["country", "period"]).loc[("DE", s), "unemp"]
    p2 = base.copy()
    p2.loc[p2["quarter"] == qs[0], "unemp"] = hist_unemp + target    # one year after s-3 ~ change vs s-3
    fl = eng.range_flags("DE", p2, s).query("variable == 'd_unemp_yoy' and quarter == @qs[0]")["flag"].iloc[0]
    val = eng.range_flags("DE", p2, s).query("variable == 'd_unemp_yoy' and quarter == @qs[0]")["value"].iloc[0]
    expected = "red" if val > lu["max"] else "amber" if val > lu["p99"] else "green"
    assert fl == expected


def test_recursion_runs_full_12_quarters(eng, base):
    fc, feats = eng.forecast(LEI, base, horizon=12, return_features=True)
    assert len(fc) == 12 and fc["step"].tolist() == list(range(1, 13))
    assert fc[["rf", "enet", "enet_linear", "naive_mean4"]].notna().all().all()
    for k in range(1, 12):                                           # prediction fed back as lagged CLR
        assert feats[k]["clr_t"] == pytest.approx(fc.loc[k - 1, "rf"] / S.ANN)
        assert feats[k]["clr_tm1"] == pytest.approx(feats[k - 1]["clr_t"])


def test_first_scenario_quarter_uses_the_trained_inputs_for_every_bank(eng):
    """The baseline's first forecast is made at the start quarter, so its inputs must equal the bank's stored
    model_dataset row (as used in training and in the Credit Loss Forecast tab), loan growth included."""
    latest = eng.data["qn"].max()
    for _, r in eng.data[eng.data["qn"] == latest].iterrows():
        base = eng.baseline_path(r["country"], S.qstr(int(latest)), 1)
        fc, feats = eng.forecast(r["lei"], base, horizon=1, return_features=True)
        for f in eng.feats:
            a, b = r[f], feats[0][f]
            assert (pd.isna(a) and pd.isna(b)) or a == pytest.approx(b, abs=1e-12), (r["bank_name"], f, a, b)
        stored = pd.DataFrame([r])
        for m in ("rf", "enet", "enet_linear"):
            assert fc.loc[0, m] == pytest.approx(float(eng.models[m].predict(stored).iloc[0]), abs=1e-9), (r["bank_name"], m)


def test_loan_growth_observed_at_step_one_then_zero(eng, base):
    fc, feats = eng.forecast(LEI, base, horizon=4, return_features=True)
    observed = eng.bank_info(LEI)["row"]["loan_growth_qoq"]
    assert feats[0]["loan_growth_qoq"] == pytest.approx(observed)
    assert all(f["loan_growth_qoq"] == 0.0 for f in feats[1:])


def test_short_path_is_extended_and_bad_start_rejected(eng, base):
    short = base[base["quarter"].map(S.qnum) <= S.qnum(base["quarter"].iloc[0]) + 3]
    assert len(eng.forecast(LEI, short, horizon=12)) == 12
    late = base.iloc[1:]
    with pytest.raises(ValueError, match="must start in"):
        eng.forecast(LEI, late, horizon=12)


def test_shock_path_holds_by_default_and_reverts_after_duration(eng, base):
    changes = {"vix": ("set", 40.0), "unemp": ("add", 3.0)}
    held = eng.shock_path(base, changes)                              # default: whole horizon
    assert (held["vix"] == 40.0).all()
    assert np.allclose(held["unemp"], base["unemp"] + 3.0)
    four = eng.shock_path(base, changes, duration=4)
    order = four["quarter"].map(S.qnum).rank(method="first").astype(int)
    assert (four.loc[order <= 4, "vix"] == 40.0).all()
    assert np.allclose(four.loc[order > 4, "vix"], base.loc[order > 4, "vix"])
    assert np.allclose(four.loc[order > 4, "unemp"], base.loc[order > 4, "unemp"])
    with pytest.raises(ValueError, match="duration"):
        eng.shock_path(base, changes, duration=0)
    # holding the shock keeps the year-on-year unemployment change at 0 after year 1 (no artificial fall)
    s = eng.bank_info(LEI)["start"]
    f = eng.range_flags("DE", held, s).query("variable == 'd_unemp_yoy'").sort_values("quarter", key=lambda q: q.map(S.qnum))
    assert (f["value"].iloc[4:] > -0.5).all()


def test_upload_validator_rejects_broken_file(tmp_path, eng):
    good = S.write_template(tmp_path / "template.csv", countries=["DE", "IT"], start="2025Q2", horizon=4, engine=eng)
    clean, warnings = S.read_scenario_csv(tmp_path / "template.csv")
    assert len(clean) == len(good) and not warnings

    broken = pd.read_csv(tmp_path / "template.csv", dtype=str)
    broken.loc[0, "scenario"] = "mild"            # unknown scenario name   -> line 2
    broken.loc[1, "country"] = "XX"               # unknown country code    -> line 3
    broken.loc[2, "quarter"] = "2025Q5"           # bad quarter             -> line 4
    broken.loc[3, "vix"] = "high"                 # non-numeric value       -> line 5
    broken.to_csv(tmp_path / "broken.csv", index=False)
    with pytest.raises(S.ScenarioUploadError) as e:
        S.read_scenario_csv(tmp_path / "broken.csv")
    msgs = "\n".join(e.value.errors)
    assert "line 2: scenario 'mild' not recognised" in msgs
    assert "line 3: unknown country code 'XX'" in msgs
    assert "line 4: bad quarter '2025Q5'" in msgs
    assert "line 5: vix = 'high' is not a number" in msgs


def test_upload_validator_missing_columns_and_gaps(tmp_path, eng):
    t = S.write_template(tmp_path / "t.csv", countries=["DE"], start="2025Q2", horizon=4, engine=eng)
    t.drop(columns=["vix", "unemp"]).to_csv(tmp_path / "nocols.csv", index=False)
    with pytest.raises(S.ScenarioUploadError, match="missing column"):
        S.read_scenario_csv(tmp_path / "nocols.csv")
    gap = t[~((t["scenario"] == "adverse") & (t["quarter"] == "2025Q4"))]
    gap.to_csv(tmp_path / "gap.csv", index=False)
    with pytest.raises(S.ScenarioUploadError, match=r"adverse / DE: the path has gaps, missing quarter\(s\) 2025Q4"):
        S.read_scenario_csv(tmp_path / "gap.csv")
    two = pd.concat([t, t.assign(country="IT", vix=t["vix"] + 1)])
    two.to_csv(tmp_path / "vix.csv", index=False)
    with pytest.raises(S.ScenarioUploadError, match="global variable vix differs across countries"):
        S.read_scenario_csv(tmp_path / "vix.csv")
