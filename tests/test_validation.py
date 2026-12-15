"""Unit tests for the leakage-safe validation tools (Section 3.11: no validation or test quarter in training)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import validation as v  # noqa: E402

PERIODS = [f"{y}Q{q}" for y in range(2018, 2026) for q in range(1, 5)]
PERIODS = PERIODS[PERIODS.index("2018Q4"):PERIODS.index("2025Q2") + 1]


@pytest.fixture
def panel():
    rng = np.random.default_rng(0)
    rows = [{"lei": f"B{b}", "country": "DE" if b < 5 else "NO", "target_period": p, "x": rng.normal(), "y": rng.normal()}
            for b in range(10) for p in PERIODS]
    return pd.DataFrame(rows)


def test_folds_never_train_on_validation_quarters(panel):
    for k, tr, va in v.quarter_folds(panel):
        trq, vaq = set(panel.loc[tr, "target_period"]), set(panel.loc[va, "target_period"])
        assert not trq & vaq
        assert max(map(v.qnum, trq)) < min(map(v.qnum, vaq))


def test_folds_keep_all_banks_of_a_quarter_together(panel):
    for k, tr, va in v.quarter_folds(panel):
        for q in panel.loc[va, "target_period"].unique():
            assert set(panel.loc[va][panel.loc[va, "target_period"] == q].index) == set(panel.index[panel["target_period"] == q])


def test_test_and_holdout_never_in_any_training_index(panel):
    test = panel.index[v.in_range(panel["target_period"], *v.TEST)]
    hold = panel.index[v.in_range(panel["target_period"], *v.HOLDOUT)]
    train_full = panel.index[v.in_range(panel["target_period"], *v.TRAIN)]
    for k, tr, va in v.quarter_folds(panel):
        assert not set(tr) & (set(test) | set(hold))
    assert not set(train_full) & (set(test) | set(hold))


def test_assert_no_leakage_raises_on_overlap():
    with pytest.raises(AssertionError):
        v.assert_no_leakage(["2021Q1", "2021Q2"], ["2021Q2"])
    with pytest.raises(AssertionError):
        v.assert_no_leakage(["2022Q1"], ["2021Q4"])


def test_preprocessor_learns_from_training_rows_only(panel):
    tr = panel.iloc[:100].copy()
    ev = panel.iloc[100:].copy()
    tr.loc[tr.index[:5], "x"] = np.nan
    ev["x"] = 1e6                                   # extreme evaluation values must not move learned statistics
    pp = v.Preprocessor(["x"]).fit(tr[["x"]], tr["country"])
    before = (pp.overall_median_.copy(), pp.bounds_.copy())
    out = pp.transform(ev[["x"]], ev["country"])
    assert pp.overall_median_.equals(before[0]) and pp.bounds_.equals(before[1])
    assert out["x"].max() <= pp.bounds_.loc[0.99, "x"]          # clipped at training bound
    filled = pp.transform(tr[["x"]], tr["country"])
    assert filled["x"].notna().all() and filled["x_missing"].sum() == 5


def test_conformal_quarter_weighting():
    # one quarter with many small residuals must not dominate a quarter with few large ones
    res = np.r_[np.full(99, 1.0), np.full(1, 10.0)]
    q = np.r_[np.full(99, "A"), np.full(1, "B")]
    assert v.conformal_quantiles(res, q, levels=(0.9,))[0.9] == 10.0
