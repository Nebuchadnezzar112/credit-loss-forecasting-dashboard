"""
ml_models.py - Elastic Net, Random Forest and XGBoost wrappers (Section 3.10), importable so saved models
(joblib) can be reloaded by later steps (SHAP, dashboard).

Every fit() learns all preprocessing from its own training rows only (Section 3.8):
  * validation.Preprocessor: imputation (training medians by country, then overall), missingness indicators,
    1st/99th percentile winsorisation of features;
  * target winsorised at the training 1st/99th percentiles (Section 3.4);
  * Elastic Net: standardisation + one-hot country; Random Forest: one-hot country;
    XGBoost: native categorical country; early stopping on the last 2 target quarters of the training window,
    then refit on the whole window with the best number of trees.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

import validation as V

SEED = 2026


class MLModel:
    def __init__(self, kind, params, feats, winsorise=True):
        self.kind, self.params, self.feats, self.winsorise = kind, dict(params), list(feats), winsorise

    # ---- design matrices -------------------------------------------------------------------------------------
    def _matrix(self, d):
        X = self.pp.transform(d[self.feats], d["country"])
        if self.kind == "xgb":
            X = X.copy()
            X["country"] = pd.Categorical(d["country"].values, categories=self.countries_)
            return X
        dummies = pd.DataFrame({f"country_{c}": (d["country"].values == c).astype(float) for c in self.countries_},
                               index=X.index)
        X = pd.concat([X, dummies], axis=1)
        if self.kind == "enet":
            X = pd.DataFrame(self.scaler.transform(X), index=X.index, columns=X.columns)
        return X

    def _target(self, d):
        y = d["y"].astype(float)
        if self.winsorise:
            lo, hi = V.winsorise_target(y)
            y = y.clip(lo, hi)
        return y

    # ---- fit / predict ---------------------------------------------------------------------------------------
    def fit(self, d):
        d = d.dropna(subset=["y"])
        self.pp = V.Preprocessor(self.feats, winsorise=self.winsorise).fit(d[self.feats], d["country"])
        self.countries_ = sorted(d["country"].unique())
        if self.kind == "enet":
            X0 = self.pp.transform(d[self.feats], d["country"])
            X0 = pd.concat([X0, pd.DataFrame({f"country_{c}": (d["country"].values == c).astype(float)
                                              for c in self.countries_}, index=X0.index)], axis=1)
            self.scaler = StandardScaler().fit(X0)
        X, y = self._matrix(d), self._target(d)
        self.columns_ = list(X.columns)
        if self.kind == "enet":
            self.est = ElasticNet(alpha=self.params["alpha"], l1_ratio=self.params["l1_ratio"], max_iter=50_000,
                                  random_state=SEED).fit(X, y)
        elif self.kind == "rf":
            self.est = RandomForestRegressor(n_estimators=self.params.get("n_estimators", 500),
                                             max_depth=self.params["max_depth"],
                                             min_samples_leaf=self.params["min_samples_leaf"],
                                             max_features=self.params["max_features"], n_jobs=-1,
                                             random_state=SEED).fit(X, y)
        elif self.kind == "xgb":
            self.best_n_ = self._early_stopping_rounds(d)
            self.est = self._xgb(self.best_n_).fit(X, y, verbose=False)
        self.n_train = len(d)
        return self

    def _xgb(self, n_estimators, early_stopping_rounds=None):
        p = self.params
        return xgb.XGBRegressor(n_estimators=n_estimators, learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                                subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                                reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"],
                                min_child_weight=p["min_child_weight"], tree_method="hist", enable_categorical=True,
                                max_cat_to_onehot=1, random_state=SEED, n_jobs=-1,
                                early_stopping_rounds=early_stopping_rounds)

    def _early_stopping_rounds(self, d):
        """Inner split on the training window: last 2 target quarters for early stopping (no outer-fold data)."""
        q = V.qnum(d["target_period"])
        last2 = q >= q.max() - 1
        inner = MLModel(self.kind, self.params, self.feats, self.winsorise)
        inner.pp = V.Preprocessor(self.feats, winsorise=self.winsorise).fit(d.loc[~last2, self.feats], d.loc[~last2, "country"])
        inner.countries_ = self.countries_
        Xtr, Xes = inner._matrix(d[~last2]), inner._matrix(d[last2])
        ytr = inner._target(d[~last2])
        lo, hi = (V.winsorise_target(d.loc[~last2, "y"]) if self.winsorise else (-np.inf, np.inf))
        yes = d.loc[last2, "y"].clip(lo, hi)
        m = self._xgb(3000, early_stopping_rounds=100).fit(Xtr, ytr, eval_set=[(Xes, yes)], verbose=False)
        return int(m.best_iteration) + 1

    def predict(self, d):
        return pd.Series(self.est.predict(self._matrix(d)), index=d.index)

    def coefficients(self):
        """Standardised Elastic Net coefficients (features are standardised; divide by sd(y) for std_coef)."""
        assert self.kind == "enet"
        return pd.Series(self.est.coef_, index=self.columns_)
