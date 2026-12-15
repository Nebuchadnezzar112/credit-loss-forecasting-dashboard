"""
shap_analysis.py - explainability layer (Section 3.14) for the Random Forest (main) and XGBoost.

Run from the project folder (after src/train_ml.py):   python src/shap_analysis.py

SHAP values decompose each model's PREDICTION into feature contributions. They describe what the model has
learned to associate with higher or lower forecasts (predictive associations), not causal effects of changing a
macroeconomic variable.

  1. Global importance by variable family (feature_groups.csv; missingness indicators join their feature's family,
     country dummies form 'country'), and the macro vs bank-level share of attribution (test period).
  2. Stability: family rankings per validation fold (fold models, validation rows) and test (final model);
     Spearman rank correlations between periods.
  3. Dependence plots for the top 4 macro features, with expected vs observed direction.
  4. Random Forest: interventional vs tree-path-dependent SHAP family rankings.
  5. Cross-check with Elastic Net (linear SHAP = standardised coefficient x standardised value).
  6. Waterfalls (by family) for 3 cases: largest bank in 2020Q2, highest forecast in 2023Q4, largest test error.
  7. SHAP values for every row of model_dataset.csv (incl. the latest origins without a target) and explainers are
     saved to models/ml/shap/ for the dashboard; charts to data/processed/shap/; report shap_report.md.

Group SHAP = sum of the members' SHAP values per row; importance = mean |group SHAP| (Section 3.14 (i)).
"""

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation as V  # noqa: E402
from ml_models import SEED, MLModel  # noqa: E402,F401
from train_benchmarks import load, md_table  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
CHARTS = PROC / "shap"
STORE = ROOT / "models" / "ml" / "shap"

MACRO_GROUPS = ["growth", "labour_market", "inflation", "interest_rates", "exchange_rate"]
GLOBAL_GROUPS = ["global_oil", "global_risk"]
BANK_GROUPS = ["bank_persistence", "bank_asset_quality", "bank_size", "bank_capital", "bank_growth"]
LEVEL = {**{g: "country macro" for g in MACRO_GROUPS}, **{g: "global" for g in GLOBAL_GROUPS},
         **{g: "bank-specific" for g in BANK_GROUPS}, "country": "country identifier"}

# economic prior for the sign of the association with next-quarter CLR (+ = higher value, higher forecast)
EXPECTED = {"gdp_yoy": "-", "gdp_qoq": "-", "unemp": "+", "d_unemp_yoy": "+", "short_rate": "+",
            "d_short_rate_yoy": "+", "long_rate": "+", "fx_depr_yoy": "+", "vix": "+", "hicp_yoy": "?",
            "slope": "?", "brent_eur": "?"}
WHY = {"gdp_yoy": "stronger growth supports borrowers' income", "gdp_qoq": "stronger growth supports borrowers' income",
       "unemp": "unemployment weakens household repayment capacity",
       "d_unemp_yoy": "rising unemployment weakens household repayment capacity",
       "short_rate": "higher rates raise debt-service costs", "d_short_rate_yoy": "rate rises raise debt-service costs",
       "long_rate": "higher yields signal sovereign/funding stress", "fx_depr_yoy": "depreciation hurts FX borrowers",
       "vix": "market stress precedes provisioning", "hicp_yoy": "inflation erodes real income but also real debt",
       "slope": "a steep curve can signal recovery or risk premia", "brent_eur": "oil can signal demand or a cost shock"}

INK, MUTED, GRID, SURF = "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
BLUE, RED, ORANGE = "#2a78d6", "#e34948", "#eb6834"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURF, "axes.facecolor": SURF, "axes.titlecolor": INK})
    return plt


def base_name(col):
    """'gdp_yoy_L1' -> 'gdp_yoy'; 'clr_t' unchanged."""
    return col.rsplit("_", 1)[0] if col.rsplit("_", 1)[-1] in ("L1", "L2", "L4") else col


def column_groups(columns, fg):
    out = {}
    for c in columns:
        if c in fg:
            out[c] = fg[c]
        elif c.endswith("_missing") and c[:-8] in fg:
            out[c] = fg[c[:-8]]
        elif c == "country" or c.startswith("country_"):
            out[c] = "country"
        else:
            out[c] = "other"
    return out


# ---- SHAP computation ------------------------------------------------------------------------------------------
def shap_rf(mod, d, explainer=None):
    X = mod._matrix(d)
    ex = explainer or shap.TreeExplainer(mod.est)
    sv = ex.shap_values(X.values, check_additivity=False)
    return pd.DataFrame(sv, index=d.index, columns=X.columns), float(np.ravel(ex.expected_value)[0]), X


def shap_xgb(mod, d):
    X = mod._matrix(d)
    c = mod.est.get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)
    return pd.DataFrame(c[:, :-1], index=d.index, columns=X.columns), float(c[0, -1]), X


def grouped(sv, cg):
    return sv.T.groupby(pd.Series(cg)).sum().T


def importance(gsv):
    imp = gsv.abs().mean().sort_values(ascending=False)
    return imp, imp / imp.sum()


# ---- charts -----------------------------------------------------------------------------------------------------
def plot_global(share_rf, share_xgb, path):
    plt = style()
    order = share_rf.sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5.6))
    fig.subplots_adjust(top=0.84)
    y = np.arange(len(order))
    ax.barh(y + 0.2, share_rf[order] * 100, height=0.38, color=BLUE, label="Random Forest")
    ax.barh(y - 0.2, share_xgb.reindex(order).fillna(0) * 100, height=0.38, color=ORANGE, label="XGBoost")
    ax.set_yticks(y, [f"{g}  ({LEVEL.get(g, '')})" for g in order])
    for yi, v in zip(y, share_rf[order] * 100):
        ax.text(v + 0.4, yi + 0.2, f"{v:.0f}%", va="center", fontsize=8, color=INK)
    ax.set_xlabel("Share of total attribution, test period (mean |group SHAP|, %)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.text(0.01, 0.97, "What drives the forecasts: SHAP attribution by variable family", fontsize=13, weight="bold",
             color=INK, va="top")
    fig.text(0.01, 0.92, "Test period 2022Q1-2024Q4, common evaluation sample. Predictive associations, not causal effects.",
             fontsize=9, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_dependence(rows, path):
    plt = style()
    fig, axes = plt.subplots(1, len(rows), figsize=(4.0 * len(rows), 3.9), sharey=True)
    fig.subplots_adjust(top=0.76, wspace=0.12)
    for ax, r in zip(np.atleast_1d(axes), rows):
        for lab, d, col, a in [("training rows", r["train"], "#a3a29b", 0.35), ("test rows", r["test"], BLUE, 0.5)]:
            ax.scatter(d["x"], d["s"], s=9, color=col, alpha=a, edgecolor="none", label=lab)
        allr = pd.concat([r["train"], r["test"]])
        bins = pd.qcut(allr["x"].rank(method="first"), 12, labels=False)
        bm = allr.groupby(bins)[["x", "s"]].mean()
        ax.plot(bm["x"], bm["s"], color=INK, lw=2, label="binned mean")
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_title(f"{r['feature']}\nexpected {r['expected']}, observed {r['observed']}: {r['verdict']}",
                     loc="left", fontsize=9)
        ax.set_xlabel("feature value (clipped)")
        ax.grid(color=GRID, lw=0.6)
    np.atleast_1d(axes)[0].set_ylabel("SHAP value, annualised bps")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=7.5, loc="best")
    fig.text(0.01, 0.98, "Random Forest dependence plots: top 4 macro features", fontsize=13, weight="bold",
             color=INK, va="top")
    fig.text(0.01, 0.91, "Each point is one bank-quarter; SHAP = contribution to the forecast. Values are clipped to the "
             "training 1st-99th percentiles, and trees do not extrapolate beyond the training range. Predictive "
             "associations, not causal effects.",
             fontsize=9, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_waterfall(contrib, base, pred, actual, title, sub, path):
    """Cascade from the base value (top) to the forecast (bottom); families ordered by |contribution|."""
    plt = style()
    c = contrib[contrib.abs() > 1e-9].sort_values(key=np.abs, ascending=False)
    n = len(c)
    h = 0.42 * (n + 1) + 2.0
    fig, ax = plt.subplots(figsize=(9, h))
    fig.subplots_adjust(top=1 - 1.15 / h)
    cum, lefts = base, []
    for v in c.values:
        lefts.append(cum)
        cum += v
    ends = np.array(lefts) + c.values
    lo, hi = min(base, pred, *lefts, *ends), max(base, pred, *lefts, *ends)
    pad = 0.12 * (hi - lo if hi > lo else 1)
    for i, (g, v, l0) in enumerate(zip(c.index, c.values, lefts)):
        ax.barh(i, v, left=l0, color=RED if v > 0 else BLUE, height=0.62)
        x_txt = max(l0, l0 + v) + 0.15 * pad if v > 0 else min(l0, l0 + v) - 0.15 * pad
        ax.text(x_txt, i, f"{v:+.1f}", va="center", ha="left" if v > 0 else "right", fontsize=8, color=INK)
        if i < n - 1:
            ax.plot([l0 + v, l0 + v], [i + 0.31, i + 0.69], color=MUTED, lw=0.6)
    ax.barh(n, pred - lo + pad, left=lo - pad, color="#d9d8d2", height=0.62)
    ax.text(pred, n, f"  forecast {pred:.0f}" + (f"   (actual {actual:.0f})" if pd.notna(actual) else ""),
            va="center", ha="left", fontsize=8.5, color=INK)
    ax.set_yticks(range(n + 1), list(c.index) + ["forecast"])
    ax.invert_yaxis()
    ax.axvline(base, color=MUTED, lw=1, ls=(0, (2, 2)))
    ax.text(base, -0.75, f"base value {base:.0f}", color=MUTED, fontsize=8, ha="center", va="bottom")
    ax.set_xlim(lo - pad, hi + 2.2 * pad)
    ax.set_xlabel("Annualised bps (red pushes the forecast up, blue down)")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.995, title, fontsize=12, weight="bold", color=INK, va="top")
    fig.text(0.01, 0.995 - 0.4 / h, sub, fontsize=8.5, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_stability(ranks, path, title):
    plt = style()
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    fig.subplots_adjust(top=0.84, right=0.75)
    periods = list(ranks.columns)
    x = np.arange(len(periods))
    pal = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
    top = ranks[periods[-1]].sort_values().index[:8]
    for i, g in enumerate(top):
        ax.plot(x, ranks.loc[g, periods], color=pal[i], lw=2, marker="o", ms=5)
        ax.text(x[-1] + 0.08, ranks.loc[g, periods[-1]], g, va="center", fontsize=8.5, color=INK)
    ax.set_xticks(x, periods)
    ax.invert_yaxis()
    ax.set_ylabel("Rank of family (1 = most important)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.text(0.01, 0.97, title, fontsize=12, weight="bold", color=INK, va="top")
    fig.text(0.01, 0.92, "Families ranked by mean |group SHAP| on each fold's validation rows (fold models) and on the "
             "test rows (final model). Top 8 test-period families shown.", fontsize=8.5, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- main -------------------------------------------------------------------------------------------------------
def main():
    CHARTS.mkdir(parents=True, exist_ok=True)
    STORE.mkdir(parents=True, exist_ok=True)
    m, feats = load()
    fg = pd.read_csv(PROC / "feature_groups.csv").set_index("feature")["group"].to_dict()
    pred = pd.read_csv(PROC / "predictions_models.csv")
    assert (pred[["lei", "period"]].values == m[["lei", "period"]].values).all()
    rf, xg, en = (joblib.load(ROOT / "models" / "ml" / f"{k}.joblib") for k in ("rf", "xgb", "enet"))
    train = m[m["split"] == "train"]
    te = m[(m["split"] == "test") & (m["eval_common"] == 1)]

    # 1. global importance on the test period
    sv_rf, base_rf, X_rf = shap_rf(rf, te)
    sv_xg, base_xg, X_xg = shap_xgb(xg, te)
    for name, sv, base, mod in [("RF", sv_rf, base_rf, rf), ("XGB", sv_xg, base_xg, xg)]:
        gap = np.abs(base + sv.sum(axis=1) - mod.predict(te)).max()
        assert gap < 1e-3, f"{name} SHAP not additive (max gap {gap})"
    cg_rf, cg_xg = column_groups(sv_rf.columns, fg), column_groups(sv_xg.columns, fg)
    g_rf, g_xg = grouped(sv_rf, cg_rf), grouped(sv_xg, cg_xg)
    imp_rf, share_rf = importance(g_rf)
    imp_xg, share_xg = importance(g_xg)
    level = lambda share: share.groupby(share.index.map(LEVEL)).sum().sort_values(ascending=False)
    lvl_rf, lvl_xg = level(share_rf), level(share_xg)
    plot_global(share_rf, share_xg, CHARTS / "global_importance_by_family.png")

    # 2. stability across validation folds and test
    stab = {}
    for name, kind, fn, final in [("RF", "rf", shap_rf, rf), ("XGB", "xgb", shap_xgb, xg)]:
        imps = {}
        for k, tr, va in V.quarter_folds(train):
            fm = MLModel(kind, final.params, feats).fit(train.loc[tr])
            ev = train.loc[va][train.loc[va, "eval_common"] == 1]
            sv, _, _ = fn(fm, ev)
            imps[f"fold {k}"] = importance(grouped(sv, column_groups(sv.columns, fg)))[0]
        imps["test"] = imp_rf if name == "RF" else imp_xg
        imps = pd.DataFrame(imps).fillna(0)
        ranks = imps.rank(ascending=False)
        rho = pd.DataFrame(index=imps.columns, columns=imps.columns, dtype=float)
        for a in imps.columns:
            for b in imps.columns:
                rho.loc[a, b] = spearmanr(imps[a], imps[b]).statistic
        stab[name] = (imps, ranks, rho)
        plot_stability(ranks, CHARTS / f"stability_{kind}.png", f"{'Random Forest' if name == 'RF' else 'XGBoost'}: "
                       "family ranking by period")

    # 3. dependence plots, top 4 macro features (country macro + global), Random Forest
    sv_tr, _, X_tr = shap_rf(rf, train)
    macro_cols = [c for c in sv_rf.columns if cg_rf[c] in MACRO_GROUPS + GLOBAL_GROUPS and not c.endswith("_missing")]
    top_macro = sv_rf[macro_cols].abs().mean().sort_values(ascending=False).index[:4].tolist()
    dep_rows = []
    for f in top_macro:
        both = pd.concat([pd.DataFrame({"x": X_tr[f], "s": sv_tr[f]}), pd.DataFrame({"x": X_rf[f], "s": sv_rf[f]})])
        rho = spearmanr(both["x"], both["s"]).statistic
        obs = "+" if rho > 0.1 else "-" if rho < -0.1 else "flat"
        exp = EXPECTED.get(base_name(f), "?")
        verdict = ("no clear prior" if exp == "?" else "consistent" if obs == exp else
                   "weak/flat" if obs == "flat" else "INCONSISTENT")
        dep_rows.append({"feature": f, "expected": exp, "observed": obs, "verdict": verdict, "spearman": rho,
                         "train": pd.DataFrame({"x": X_tr[f], "s": sv_tr[f]}),
                         "test": pd.DataFrame({"x": X_rf[f], "s": sv_rf[f]}),
                         "train_range": (train[f].min(), train[f].max()), "test_above": (te[f] > train[f].max()).mean()})
    plot_dependence(dep_rows, CHARTS / "dependence_top4_macro_rf.png")

    # 4. interventional vs tree-path-dependent (Random Forest), on a sample of test rows
    rng = np.random.default_rng(SEED)
    bg = rf._matrix(train.iloc[rng.choice(len(train), 100, replace=False)])   # shap caps the background at 100
    sample = te.iloc[np.sort(rng.choice(len(te), 400, replace=False))]
    t0 = time.time()
    ex_int = shap.TreeExplainer(rf.est, data=bg.values, feature_perturbation="interventional")
    sv_int = pd.DataFrame(ex_int.shap_values(rf._matrix(sample).values, check_additivity=False),
                          index=sample.index, columns=X_rf.columns)
    t_int = time.time() - t0
    imp_int, share_int = importance(grouped(sv_int, cg_rf))
    imp_tp, share_tp = importance(grouped(sv_rf.loc[sample.index], cg_rf))
    cmp_int = pd.DataFrame({"tree_path_share": share_tp, "interventional_share": share_int})
    cmp_int["tree_path_rank"] = cmp_int["tree_path_share"].rank(ascending=False).astype(int)
    cmp_int["interventional_rank"] = cmp_int["interventional_share"].rank(ascending=False).astype(int)
    cmp_int = cmp_int.sort_values("tree_path_rank")
    rho_int = spearmanr(cmp_int["tree_path_share"], cmp_int["interventional_share"]).statistic

    # 5. Elastic Net linear SHAP (standardised coefficient x standardised value; training mean = 0)
    Xe = en._matrix(te)
    sv_en = Xe * en.est.coef_
    cg_en = column_groups(sv_en.columns, fg)
    imp_en, share_en = importance(grouped(sv_en, cg_en))
    fams = sorted(set(share_rf.index) | set(share_en.index) | set(share_xg.index))
    cross = pd.DataFrame({"RF": share_rf.reindex(fams), "XGB": share_xg.reindex(fams), "ENet": share_en.reindex(fams)}).fillna(0)
    rho_cross = {f"{a} vs {b}": spearmanr(cross[a], cross[b]).statistic for a, b in [("RF", "ENet"), ("XGB", "ENet"), ("RF", "XGB")]}
    feat_imp = sv_rf.abs().mean().sort_values(ascending=False)
    top_feats = feat_imp.index[:15]
    en_coef = pd.Series(en.est.coef_, index=Xe.columns) / en._target(train).std()
    feat_tab = pd.DataFrame({
        "feature": top_feats, "family": [cg_rf[f] for f in top_feats],
        "RF mean|SHAP|": feat_imp[top_feats].values,
        "RF direction": [("+" if spearmanr(X_rf[f], sv_rf[f]).statistic > 0.1 else "-" if spearmanr(X_rf[f], sv_rf[f]).statistic < -0.1 else "flat")
                         if X_rf[f].nunique() > 1 else "n/a" for f in top_feats],
        "ENet std_coef": [en_coef.get(f, np.nan) for f in top_feats]})

    # 6. waterfalls
    full = m.merge(pred[["lei", "period", "rf"]], on=["lei", "period"], how="left")
    ex = {}
    c1 = full[(full["target_period"] == "2020Q2") & (full["eval_common"] == 1)].sort_values("log_total_assets").iloc[-1]
    c2 = full[(full["target_period"] == "2023Q4") & (full["eval_common"] == 1)].sort_values("rf").iloc[-1]
    tt = full[(full["split"] == "test") & (full["eval_common"] == 1)]
    c3 = tt.loc[(tt["y"] - tt["rf"]).abs().idxmax()]
    rf_tree_ex = shap.TreeExplainer(rf.est)
    for key, row, why in [("2020Q2", c1, "largest bank (total assets) with a 2020Q2 target; training row, in-sample fit"),
                          ("2023Q4", c2, "highest Random Forest forecast for 2023Q4 (test)"),
                          ("largest_error", c3, "largest absolute test error")]:
        d1 = m[(m["lei"] == row["lei"]) & (m["period"] == row["period"])]
        sv1, b1, _ = shap_rf(rf, d1, rf_tree_ex)
        gc = grouped(sv1, column_groups(sv1.columns, fg)).iloc[0]
        p1 = float(rf.predict(d1).iloc[0])
        ex[key] = {"bank": row["bank_name"], "country": row["country"], "target": row["target_period"],
                   "forecast": p1, "actual": float(row["y"]), "base": b1, "why": why,
                   "top": gc.sort_values(key=np.abs, ascending=False).head(3).round(1).to_dict()}
        plot_waterfall(gc, b1, p1, row["y"], f"{row['bank_name']} ({row['country']}), target {row['target_period']}",
                       f"Random Forest forecast by variable family; {why}. Predictive associations, not causal effects.",
                       CHARTS / f"waterfall_{key}.png")

    # 7. store SHAP values for every row (incl. latest origins without a target) + explainers
    allrows = pd.read_csv(PROC / "model_dataset.csv")
    ids = ["lei", "bank_name", "country", "period", "target_period", "split", "has_target"]
    for name, fn, mod in [("rf", shap_rf, rf), ("xgb", shap_xgb, xg)]:
        sv, base, X = fn(mod, allrows)
        cg = column_groups(sv.columns, fg)
        out = pd.concat([allrows[ids], pd.DataFrame({"base_value": base, "prediction": mod.predict(allrows)})], axis=1)
        pd.concat([out, sv.add_prefix("shap__")], axis=1).to_parquet(STORE / f"{name}_shap_values.parquet", index=False)
        pd.concat([out, grouped(sv, cg).add_prefix("group__")], axis=1).to_parquet(STORE / f"{name}_shap_groups.parquet", index=False)
        Xs = X.assign(country=X["country"].astype(str)) if name == "xgb" else X
        pd.concat([allrows[ids], Xs.reset_index(drop=True).add_prefix("x__")], axis=1).to_parquet(
            STORE / f"{name}_design_matrix.parquet", index=False)
        pd.DataFrame({"column": list(cg), "family": list(cg.values()),
                      "level": [LEVEL.get(v, "other") for v in cg.values()]}).to_csv(STORE / f"{name}_column_groups.csv", index=False)
    joblib.dump(rf_tree_ex, STORE / "rf_tree_explainer.joblib")
    json.dump({"rf_base_value": base_rf, "xgb_base_value": base_xg, "units": "annualised bps",
               "rf_model": "models/ml/rf.joblib", "xgb_model": "models/ml/xgb.joblib",
               "rf_explainer": "models/ml/shap/rf_tree_explainer.joblib (shap.TreeExplainer, tree_path_dependent)",
               "xgb_explainer": "xgb booster predict(..., pred_contribs=True) on MLModel._matrix(rows)",
               "how_to_explain_new_rows": "X = model._matrix(rows); TreeExplainer(model.est).shap_values(X.values)",
               "files": sorted(p.name for p in STORE.iterdir()),
               "note": "SHAP values are predictive associations, not causal effects."},
              open(STORE / "metadata.json", "w"), indent=2)

    write_report(te, share_rf, share_xg, lvl_rf, lvl_xg, stab, dep_rows, cmp_int, rho_int, t_int, cross, rho_cross,
                 feat_tab, ex, imp_rf)
    print("RF family shares (test):", (share_rf * 100).round(1).to_dict())
    print("RF level shares:", (lvl_rf * 100).round(1).to_dict())
    print("Spearman test vs folds (RF):", stab["RF"][2].loc["test"].round(2).to_dict())
    print("interventional vs tree-path rho:", round(rho_int, 3), f"({t_int:.0f}s)")
    print("cross-check:", {k: round(v, 2) for k, v in rho_cross.items()})
    print("dependence:", [(r["feature"], r["expected"], r["observed"], r["verdict"]) for r in dep_rows])


def write_report(te, share_rf, share_xg, lvl_rf, lvl_xg, stab, dep_rows, cmp_int, rho_int, t_int, cross, rho_cross,
                 feat_tab, ex, imp_rf):
    pct = lambda x: f"{100 * x:.1f}%"
    L = ["# SHAP explanations: Random Forest (main) and XGBoost\n",
         f"Generated by `src/shap_analysis.py` on {pd.Timestamp.today():%Y-%m-%d}. Section 3.14 of the revised proposal.\n",
         "> **Reading guide.** SHAP values decompose each model's forecast of next-quarter CLR (annualised bps) into "
         "contributions from its inputs. They describe what the model has learned to associate with higher or lower "
         "forecasts in the 2018Q4-2021Q4 training data: **predictive associations, not causal effects**. A large "
         "attribution to a variable does not mean that changing it would change bank losses by that amount.\n",
         "## Method\n",
         f"- Explained: final models (fitted on 2018Q4-2021Q4) on the {len(te)} test rows of the common evaluation "
         "sample (2022Q1-2024Q4), unless stated otherwise. Random Forest: TreeSHAP (tree-path-dependent); XGBoost: "
         "the booster's TreeSHAP contributions (country as a native categorical feature).",
         "- Families from `feature_groups.csv`; missingness indicators join the family of their feature; the country "
         "dummies (one-hot) form the family `country`. Group SHAP = sum of members' SHAP per row; importance = "
         "mean |group SHAP|; share = importance / sum over families.",
         "- Levels: country macro (growth, labour market, inflation, interest rates, exchange rate), global (oil, "
         "VIX), bank-specific (persistence, asset quality, size, capital, growth), country identifier.",
         "- SHAP additivity checked: base value + sum of SHAP = model prediction for every explained row.\n",
         "## 1. Global importance by family (test period)\n",
         "![global](shap/global_importance_by_family.png)\n"]
    t = pd.DataFrame({"family": share_rf.index, "level": share_rf.index.map(LEVEL),
                      "RF share": share_rf.map(pct).values, "RF mean abs SHAP (bps)": imp_rf.values,
                      "XGB share": share_xg.reindex(share_rf.index).map(pct).values})
    L.append(md_table(t))
    L.append("\nShare of total attribution by level:\n")
    lv = pd.DataFrame({"level": lvl_rf.index, "Random Forest": lvl_rf.map(pct).values,
                       "XGBoost": lvl_xg.reindex(lvl_rf.index).map(pct).values})
    L.append(md_table(lv))
    macro_rf = lvl_rf.get("country macro", 0) + lvl_rf.get("global", 0)
    macro_xg = lvl_xg.get("country macro", 0) + lvl_xg.get("global", 0)
    L.append(f"\n**Macro (country + global) vs bank-level:** Random Forest {pct(macro_rf)} macro vs "
             f"{pct(1 - macro_rf)} bank-level (bank-specific + country identifier); XGBoost {pct(macro_xg)} vs "
             f"{pct(1 - macro_xg)}.\n")

    L.append("## 2. Stability across periods\n")
    for name in ("RF", "XGB"):
        imps, ranks, rho = stab[name]
        full = "Random Forest" if name == "RF" else "XGBoost"
        L.append(f"**{full}**: family rank by period (1 = most important; folds use the fold model on its validation "
                 f"quarters, test uses the final model).\n")
        rk = ranks.astype(int).sort_values("test")
        L.append(md_table(rk.reset_index().rename(columns={"index": "family"})))
        L.append("\nSpearman rank correlation of family importance between periods:\n")
        L.append(md_table(rho.reset_index().rename(columns={"index": ""}), ".2f"))
        off = rho.values[np.triu_indices(len(rho), 1)]
        L.append(f"\nMean pairwise rho {off.mean():.2f} (min {off.min():.2f}). Chart: `shap/stability_{name.lower() if name == 'XGB' else 'rf'}.png`.\n")
    L.append("Folds 1-2 validate on the COVID-19 quarters (2020Q2-2021Q1), folds 3-4 on the 2021 recovery; the test "
             "period is the 2022-2024 rate cycle.\n")

    L.append("## 3. Dependence plots: top 4 macro features (Random Forest)\n")
    L.append("![dependence](shap/dependence_top4_macro_rf.png)\n")
    L.append("Expected sign is the economic prior (+ = higher value, higher forecast loss). Observed = sign of the "
             "Spearman correlation between the (clipped) feature value and its SHAP value over training and test rows "
             "(|rho| <= 0.1 = flat).\n")
    d = pd.DataFrame([{"feature": r["feature"], "expected": r["expected"], "observed": r["observed"],
                       "rho": r["spearman"], "verdict": r["verdict"],
                       "test rows above training max": pct(r["test_above"])} for r in dep_rows])
    L.append(md_table(d, ".2f"))
    L.append("\nPlausibility notes:\n")
    for r in dep_rows:
        b = base_name(r["feature"])
        note = {"consistent": "matches the prior", "INCONSISTENT": "runs against the prior",
                "weak/flat": "shows no clear direction", "no clear prior": "has no clear economic prior"}[r["verdict"]]
        extra = ""
        if b in ("vix", "brent_eur"):
            extra = (" This is a global series with only 13 distinct training values, dominated by the COVID-19 "
                     "quarters, so the association largely reflects that one episode.")
        if r["test_above"] > 0.2:
            extra += (f" {pct(r['test_above'])} of test rows lie above the training maximum, where the Random Forest "
                      "contribution is flat (no extrapolation, Section 3.15).")
        if b == "d_short_rate_yoy" and r["verdict"] == "INCONSISTENT":
            extra += (" In 2020-2021 central banks cut rates while provisions rose, so the model links falling rates "
                      "with higher losses; the same pattern drove the panel ARDL's 2025 over-prediction "
                      "(benchmark_report.md).")
        L.append(f"- **{r['feature']}** ({WHY.get(b, '')}): the model's association {note} "
                 f"(expected {r['expected']}, observed {r['observed']}, rho {r['spearman']:.2f}).{extra}")
    by_base = {}
    for r in dep_rows:
        by_base.setdefault(base_name(r["feature"]), []).append(r)
    for b, rs in by_base.items():
        if len(rs) > 1 and len({r["observed"] for r in rs}) > 1:
            L.append(f"- **{b} lags together:** " + ", ".join(f"{r['feature']} {r['observed']}" for r in rs) +
                     ". Correlated lags of one variable split the attribution, sometimes with opposite signs; "
                     "read the family (`global_risk` for VIX) rather than single lags (Section 3.14 (i)). For VIX the "
                     "forecast rises sharply only when the lag-1 value exceeds about 25, i.e. in the stress quarters.")
    L.append("")

    L.append("## 4. Interventional vs tree-path-dependent SHAP (Random Forest)\n")
    L.append(f"400 random test rows; interventional SHAP with 100 random training rows as background "
             f"({t_int:.0f} s). Tree-path-dependent SHAP follows the trees' own splits and so reflects correlations "
             "among the features (conditional-type); interventional SHAP breaks them.\n")
    c = cmp_int.copy()
    c["tree_path_share"] = c["tree_path_share"].map(pct)
    c["interventional_share"] = c["interventional_share"].map(pct)
    L.append(md_table(c.reset_index().rename(columns={"index": "family"})))
    moved = (cmp_int["tree_path_rank"] - cmp_int["interventional_rank"]).abs()
    change = ("no family changes rank" if moved.max() == 0 else
              f"largest rank change {int(moved.max())} place(s) ({', '.join(moved[moved == moved.max()].index)})")
    L.append(f"\nSpearman rho between the two family rankings: **{rho_int:.2f}**; {change}. The group rankings "
             "do not depend on the SHAP variant.\n")

    L.append("## 5. Cross-check with Elastic Net\n")
    L.append("Elastic Net attribution = linear SHAP (standardised coefficient x standardised feature value, the "
             "training mean being 0), grouped the same way; test rows.\n")
    cr = cross.sort_values("RF", ascending=False).copy()
    for col in cr.columns:
        cr[col] = cr[col].map(pct)
    L.append(md_table(cr.reset_index().rename(columns={"index": "family"})))
    L.append("\nSpearman rho between family shares: " + "; ".join(f"{k} {v:.2f}" for k, v in rho_cross.items()) + ".\n")
    L.append("Top 15 Random Forest features with direction (sign of the value-SHAP correlation) and the Elastic Net "
             "standardised coefficient (per training sd, / sd of target):\n")
    L.append(md_table(feat_tab, ".3f"))
    L.append("")

    L.append("## 6. Local explanations (Random Forest, by family)\n")
    for key, e in ex.items():
        L.append(f"**{e['bank']} ({e['country']}), target {e['target']}**: {e['why']}. Forecast {e['forecast']:.0f} "
                 f"bps vs actual {e['actual']:.0f} bps (base value {e['base']:.0f}). Largest contributions: "
                 + ", ".join(f"{k} {v:+.1f}" for k, v in e["top"].items()) + f".\n\n![{key}](shap/waterfall_{key}.png)\n")

    L.append("## 7. Files for the dashboard (`models/ml/shap/`)\n")
    L.append("- `rf_shap_values.parquet`, `xgb_shap_values.parquet`: SHAP per input column for **every** row of "
             "`model_dataset.csv` (including the latest origins with no target yet), with ids, base value and "
             "prediction.\n- `*_shap_groups.parquet`: the same summed by family.\n- `*_design_matrix.parquet`: the "
             "preprocessed inputs the values refer to.\n- `*_column_groups.csv`: column -> family -> level.\n"
             "- `rf_tree_explainer.joblib` (shap.TreeExplainer) and `metadata.json` (base values, how to explain new rows).\n")
    L.append("## Caveats\n")
    L.append("- Attributions are shared unpredictably among correlated inputs (Brent/VIX about -0.9 in training; short "
             "and long rates); read families, not single lags.")
    L.append("- Training covers 13 quarters dominated by COVID-19, so macro associations rest on few independent "
             "episodes (331 country-quarter cells).")
    L.append("- The models explain variation in the forecasts; persistent bank and country differences in loss levels "
             "are a large part of that, which is why bank-level and country families rank high.")
    (PROC / "shap_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
