"""
ardl.py - panel ARDL benchmark (Section 3.10), importable so saved models (joblib) can be reloaded elsewhere.

CLR(t+1) = a_i + sum_k phi_k CLR(t-k) + sum_j b_j' X_c(t+1-j) + g' Z_i(t) + e
  fe=True : within (bank fixed effects) OLS, Driscoll-Kraay standard errors (linearmodels PanelOLS, kernel cov)
  fe=False: pooled OLS with a constant, Driscoll-Kraay standard errors
Inside fit(): imputation + missingness indicators + 1/99 winsorisation of features and target, learned on the
training rows only (validation.Preprocessor). Banks not seen in training get the average bank effect.
"""

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS, PooledOLS

import validation as V

ANN = 4 * 10_000                                   # ratio -> annualised bps
LAGSETS = {"L1": ["L1"], "L124": ["L1", "L2", "L4"]}
DROP_FOR_OLS = ["slope_L1"]                        # exact linear combination of long_rate_L1 and short_rate_L1


def ardl_features(feats, lagset):
    keep = LAGSETS[lagset]
    macro = [f for f in feats if f.rsplit("_", 1)[-1] in ("L1", "L2", "L4")]
    bank = [f for f in feats if f not in macro and f not in ("clr_t", "clr_tm1")]
    macro = [f for f in macro if f.rsplit("_", 1)[-1] in keep and f not in DROP_FOR_OLS]
    return macro + bank


class ARDL:
    def __init__(self, feats, p=1, lagset="L124", fe=True, winsorise=True):
        self.p, self.lagset, self.fe, self.winsorise = p, lagset, fe, winsorise
        self.ar = ["ar1", "ar2"][:p]
        self.x = ardl_features(feats, lagset)

    def _rows(self, d):
        return d.dropna(subset=self.ar)

    def design(self, d):
        """Preprocessed regressor matrix (with constant) aligned to the fitted columns."""
        X = self.pp.transform(d[self.x + self.ar], d["country"]).assign(const=1.0)
        return X.reindex(columns=self.cols, fill_value=0.0)

    def fit(self, d):
        d = self._rows(d.dropna(subset=["y"]))
        self.pp = V.Preprocessor(self.x + self.ar, winsorise=self.winsorise).fit(d[self.x + self.ar], d["country"])
        X = self.pp.transform(d[self.x + self.ar], d["country"])
        X = X.loc[:, X.std() > 1e-12]                 # zero-variance columns (e.g. an always-0 indicator)
        y = d["y"].copy()
        if self.winsorise:
            lo, hi = V.winsorise_target(y)
            y = y.clip(lo, hi)
        idx = pd.MultiIndex.from_arrays([d["lei"], d["qnum"]], names=["lei", "q"])
        Xp, yp = X.set_axis(idx), y.set_axis(idx)
        if self.fe:
            res = PanelOLS(yp, Xp, entity_effects=True, drop_absorbed=True, check_rank=False).fit(
                cov_type="kernel", kernel="bartlett")
        else:
            Xp = Xp.assign(const=1.0)
            res = PooledOLS(yp, Xp, check_rank=False).fit(cov_type="kernel", kernel="bartlett")
        self.res, self.cols = res, list(res.params.index)
        self.beta = res.params
        resid = yp - Xp[self.cols] @ self.beta
        if self.fe:
            self.alpha = resid.groupby(level="lei").mean()
            self.alpha_default = float(resid.mean())
        else:
            self.alpha, self.alpha_default = pd.Series(dtype=float), 0.0
        self.x_sd, self.y_sd = Xp[self.cols].std(), yp.std()
        self.n_train, self.n_banks = len(yp), d["lei"].nunique()
        return self

    def predict(self, d):
        out = pd.Series(np.nan, index=d.index)
        r = self._rows(d)
        if r.empty:
            return out
        pred = self.design(r) @ self.beta
        if self.fe:
            pred = pred + r["lei"].map(self.alpha).fillna(self.alpha_default).values
        out.loc[r.index] = pred.values
        return out

    def coefficients(self):
        t = pd.DataFrame({"coef": self.beta, "se_driscoll_kraay": self.res.std_errors, "t": self.res.tstats,
                          "p_value": self.res.pvalues})
        t["std_coef"] = t["coef"] * self.x_sd.reindex(t.index) / self.y_sd
        return t
