"""
validation.py - shared, leakage-safe tools for every model (Sections 3.8, 3.11-3.13).

  * calendar-quarter splits: expanding-window folds on TARGET quarters (Table 8), test and holdout periods;
  * Preprocessor: imputation (training medians by country, then overall) + missingness indicators +
    1st/99th percentile winsorisation, all fitted on the training rows passed to fit() only;
  * metrics in basis points, Diebold-Mariano test on per-quarter average loss differentials;
  * split-conformal intervals calibrated on validation residuals with equal weight per calendar quarter.
"""

import numpy as np
import pandas as pd
from scipy import stats

TRAIN = ("2018Q4", "2021Q4")
TEST = ("2022Q1", "2024Q4")
HOLDOUT = ("2025Q1", "2025Q2")
# Table 8 of the proposal: (training target quarters, validation target quarters)
FOLDS = [
    (("2018Q4", "2020Q1"), ("2020Q2", "2020Q3")),
    (("2018Q4", "2020Q3"), ("2020Q4", "2021Q1")),
    (("2018Q4", "2021Q1"), ("2021Q2", "2021Q3")),
    (("2018Q4", "2021Q3"), ("2021Q4", "2021Q4")),
]


def qnum(period):
    """'2020Q3' -> sortable integer."""
    period = pd.Series(period).astype(str) if not isinstance(period, str) else period
    if isinstance(period, str):
        return int(period[:4]) * 4 + int(period[-1]) - 1
    return period.str[:4].astype(int) * 4 + period.str[-1].astype(int) - 1


def in_range(periods, lo, hi):
    q = qnum(periods)
    return (q >= qnum(lo)) & (q <= qnum(hi))


def assert_no_leakage(train_periods, eval_periods):
    """No evaluation quarter may appear in training, and training must end before evaluation starts."""
    tr, ev = set(pd.Series(train_periods).astype(str)), set(pd.Series(eval_periods).astype(str))
    overlap = tr & ev
    assert not overlap, f"leakage: quarters in both training and evaluation: {sorted(overlap)}"
    if tr and ev:
        assert max(map(qnum, tr)) < min(map(qnum, ev)), "training quarters must precede evaluation quarters"


def quarter_folds(df, col="target_period"):
    """Yield (fold number, train index, validation index); all banks of a quarter stay in the same fold."""
    for k, ((tlo, thi), (vlo, vhi)) in enumerate(FOLDS, start=1):
        tr = df.index[in_range(df[col], tlo, thi)]
        va = df.index[in_range(df[col], vlo, vhi)]
        assert_no_leakage(df.loc[tr, col], df.loc[va, col])
        yield k, tr, va


class Preprocessor:
    """Training-fold-only imputation, missingness indicators and winsorisation (Section 3.8)."""

    def __init__(self, features, winsorise=True, q=(0.01, 0.99)):
        self.features, self.winsorise, self.q = list(features), winsorise, q

    def fit(self, X, country):
        X = X[self.features]
        self.bounds_ = X.quantile(list(self.q)) if self.winsorise else None
        Xw = self._clip(X)
        self.country_median_ = Xw.groupby(country.values).median()
        self.overall_median_ = Xw.median()
        self.indicators_ = [f for f in self.features if X[f].isna().any()]
        return self

    def _clip(self, X):
        if self.bounds_ is None:
            return X
        return X.clip(self.bounds_.iloc[0], self.bounds_.iloc[1], axis=1)

    def transform(self, X, country):
        X = X[self.features]
        miss = X[self.indicators_].isna().astype(float).add_suffix("_missing")
        Xw = self._clip(X)
        cm = self.country_median_.reindex(country.values)
        cm.index = Xw.index
        Xi = Xw.fillna(cm).fillna(self.overall_median_)
        return pd.concat([Xi, miss], axis=1)


def winsorise_target(y_train, q=(0.01, 0.99)):
    lo, hi = np.nanquantile(y_train, q)
    return lo, hi


def metrics(y, yhat, y_train_mean=None):
    """Errors in annualised bps (inputs are annualised bps). Out-of-time R2 is relative to the evaluation mean."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    out = {"n": len(y), "rmse_bps_ann": np.sqrt(np.mean(e ** 2)), "mae_bps_ann": np.mean(np.abs(e)),
           "r2_oot": 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2), "bias_bps_ann": np.mean(yhat - y)}
    out["rmse_bps_q"], out["mae_bps_q"] = out["rmse_bps_ann"] / 4, out["mae_bps_ann"] / 4
    return out


def dm_test(quarters, e_a, e_b, power=2):
    """Diebold-Mariano test on the cross-sectional average loss differential per quarter (one obs per quarter),
    with the Harvey-Leybourne-Newbold small-sample correction (h = 1). Negative stat = model A more accurate."""
    d = pd.DataFrame({"q": np.asarray(quarters), "d": np.abs(e_a) ** power - np.abs(e_b) ** power})
    d = d.groupby("q")["d"].mean()
    n = len(d)
    if n < 3 or d.std(ddof=1) == 0:
        return {"dm_stat": np.nan, "p_value": np.nan, "n_quarters": n}
    dm = d.mean() / np.sqrt(d.var(ddof=1) / n)
    hln = dm * np.sqrt((n - 1) / n)          # h = 1: sqrt((n + 1 - 2h + h(h-1)/n) / n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return {"dm_stat": hln, "p_value": p, "n_quarters": n, "mean_loss_diff": d.mean()}


def conformal_quantiles(residuals, quarters, levels=(0.8, 0.9)):
    """Quantiles of |residual| with equal total weight per calendar quarter (dependence-respecting calibration)."""
    r = pd.DataFrame({"a": np.abs(np.asarray(residuals, float)), "q": np.asarray(quarters)}).dropna()
    r["w"] = 1.0 / r.groupby("q")["a"].transform("size")
    r = r.sort_values("a")
    cw = r["w"].cumsum() / r["w"].sum()
    n = len(r)
    out = {}
    for lvl in levels:
        target = min(lvl * (1 + 1 / n), 1.0)          # finite-sample split-conformal adjustment
        out[lvl] = float(r["a"].iloc[np.searchsorted(cw.values, target)])
    return out
