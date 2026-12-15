"""Tests for the deterministic capital impact bridge (Section 3.16)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import capital_bridge as CB  # noqa: E402

GL, CET1, RWA = 50_000, 6_000, 40_000


def worked(**kw):
    """Section 3.16 example: cumulative CLR 0.50% (baseline) vs 1.30% (stressed) over 4 quarters."""
    return CB.capital_impact_from_cumulative(0.005, 0.013, GL, CET1, RWA, horizon=4, **kw)


def test_worked_example_incremental_impairment():
    assert worked().incremental_impairment == pytest.approx(400.0)


def test_worked_example_ratios():
    assert worked(tax=0.25).cet1_ratio_post == pytest.approx(0.1425)
    assert worked(tax=0.0).cet1_ratio_post == pytest.approx(0.1400)
    assert worked(tax=0.25, rwa_growth=0.10).cet1_ratio_post == pytest.approx(5_700 / 44_000)
    assert round(worked(tax=0.25, rwa_growth=0.10).cet1_ratio_post * 100, 2) == 12.95


def test_worked_example_from_annualised_bps_paths():
    # 0.50% over 4 quarters = 0.125% per quarter = 50 bps annualised; 1.30% -> 130 bps annualised
    r = CB.capital_impact([50] * 4, [130] * 4, GL, CET1, RWA)
    assert r.incremental_impairment == pytest.approx(400.0)
    assert r.cet1_ratio_post == pytest.approx(0.1425)
    assert r.label == CB.LABEL


def test_unit_conversion():
    assert CB.bps_ann_to_quarterly_rate(100) == pytest.approx(0.0025)


def test_zero_shock_leaves_ratio_unchanged():
    path = [35.0, 40.0, 45.0, 50.0, 30.0, 20.0]
    for t in (0.0, 0.25):
        r = CB.capital_impact(path, path, GL, CET1, RWA, tax=t, horizon=6)
        assert r.incremental_impairment == pytest.approx(0.0)
        assert r.cet1_ratio_post == pytest.approx(CET1 / RWA)
        assert r.cet1_ratio_change_pp == pytest.approx(0.0)


def test_monotonic_higher_stress_never_raises_ratio():
    base = [40.0] * 12
    prev = None
    for level in range(0, 600, 25):
        for h in (1, 4, 8, 12):
            r = CB.capital_impact(base, [float(level)] * 12, GL, CET1, RWA, horizon=h)
            assert r.cet1_ratio_post <= CET1 / RWA + 1e-12 or level < 40
        r4 = CB.capital_impact(base, [float(level)] * 12, GL, CET1, RWA).cet1_ratio_post
        if prev is not None:
            assert r4 <= prev + 1e-15
        prev = r4


def test_negative_incremental_impairment_is_handled():
    r = CB.capital_impact([80.0] * 4, [20.0] * 4, GL, CET1, RWA)        # stressed below baseline
    assert r.incremental_impairment == pytest.approx(-(60 / 4 / 10_000) * 4 * GL)
    assert r.cet1_post > CET1
    assert r.cet1_ratio_post > CET1 / RWA


def test_add_back_and_pre_provision_profit():
    assert worked(add_back=1.0).cet1_ratio_post == pytest.approx(CET1 / RWA)              # full add-back
    assert worked(pre_provision_profit=400).cet1_post == pytest.approx(6_000)            # profit offsets loss


@pytest.mark.parametrize("kw, msg", [
    ({"gross_loans": -1}, "gross_loans"),
    ({"rwa": 0}, "rwa must be > 0"),
    ({"tax": 1.5}, "tax must be between 0 and 1"),
    ({"tax": -0.1}, "tax must be between 0 and 1"),
    ({"horizon": 0}, "horizon"),
    ({"horizon": 13}, "horizon"),
    ({"horizon": 2.5}, "horizon"),
    ({"cet1": "abc"}, "cet1 must be a number"),
])
def test_invalid_inputs_raise_clear_errors(kw, msg):
    args = {"baseline_clr_bps": [50] * 12, "stressed_clr_bps": [130] * 12, "gross_loans": GL, "cet1": CET1,
            "rwa": RWA, **kw}
    with pytest.raises(CB.BridgeInputError, match=msg):
        CB.capital_impact(**args)


def test_path_shorter_than_horizon_raises():
    with pytest.raises(CB.BridgeInputError, match="quarters but horizon"):
        CB.capital_impact([50] * 3, [130] * 3, GL, CET1, RWA, horizon=4)


def test_sensitivity_grid_shape_and_label():
    g = CB.sensitivity_grid([50] * 12, [130] * 12, GL, CET1, RWA)
    assert len(g) == 4 * 3 * 3
    assert {r["tax"] for r in g} == {0.0, 0.15, 0.25, 0.30}
    assert {r["rwa_growth"] for r in g} == {0.0, 0.05, 0.10}
    assert {r["horizon"] for r in g} == {4, 8, 12}
    assert all(r["label"] == CB.LABEL for r in g)
    # longer horizon with a constant shock -> larger impairment
    by_h = {r["horizon"]: r["incremental_impairment"] for r in g if r["tax"] == 0.25 and r["rwa_growth"] == 0}
    assert by_h[4] < by_h[8] < by_h[12]
