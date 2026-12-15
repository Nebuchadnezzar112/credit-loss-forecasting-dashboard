"""
train_ml.py - Elastic Net, Random Forest and XGBoost (Sections 3.10-3.13), compared with the benchmarks.

Run from the project folder (after src/train_benchmarks.py):   python src/train_ml.py

* Features: features_default.txt (30) + missingness indicators + country (one-hot for Elastic Net and Random
  Forest, native categorical for XGBoost). Training uses every training row with a target (missing features,
  including lagged CLR, are imputed inside the fold with indicators); evaluation uses the benchmarks'
  common sample (eval_common), so all seven models are scored on the same rows.
* Tuning: mean validation RMSE over the four expanding-window folds (Table 8); grids per Table 7:
    Elastic Net   alpha (10 values, log scale) x l1_ratio {0.1, 0.3, 0.5, 0.7, 0.9, 1.0}
    Random Forest max_depth {2,3,4,6,8} x min_samples_leaf {30,50,100} x max_features {0.33,0.5,1.0}, 500 trees
    XGBoost       40 random draws: learning rate, depth 2-5, subsample, colsample, L1/L2, min_child_weight >= 30;
                  number of trees by early stopping on the last 2 quarters of each training window
* Final models refitted on 2018Q4-2021Q4, test 2022Q1-2024Q4 used once, holdout 2025Q1-Q2 reported separately.
* Intervals: split conformal on validation-fold residuals, equal weight per calendar quarter.
* Section 3.12 rule: a nonlinear model adds value only if it cuts test RMSE by >= 5% against both the panel ARDL
  and Elastic Net, the Diebold-Mariano test rejects at 10%, and the gain is not confined to one year or country.

Outputs:
  data/processed/predictions_models.csv   all seven models, validation (out-of-fold), test and holdout + intervals
  data/processed/model_report.md          tuning, test/holdout comparison, DM tests, Section 3.12 verdict, breakdowns
  data/processed/models.png               actual vs predicted by quarter, RMSE by test year
  models/ml/                              fitted models (joblib), tuning tables, Elastic Net coefficients
"""

import itertools
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation as V  # noqa: E402
from ml_models import SEED, MLModel  # noqa: E402
from train_benchmarks import breakdown, load, md_table  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = ROOT / "models" / "ml"

GRIDS = {
    "enet": [{"alpha": a, "l1_ratio": r} for a in np.logspace(-2, 2.5, 10) for r in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0)],
    "rf": [{"max_depth": d, "min_samples_leaf": l, "max_features": f, "n_estimators": 500}
           for d, l, f in itertools.product((2, 3, 4, 6, 8), (30, 50, 100), (0.33, 0.5, 1.0))],
}
_rng = np.random.default_rng(SEED)
_space = {"learning_rate": (0.01, 0.03, 0.05, 0.1), "max_depth": (2, 3, 4, 5), "subsample": (0.6, 0.8, 1.0),
          "colsample_bytree": (0.5, 0.7, 1.0), "reg_alpha": (0, 1, 10), "reg_lambda": (1, 10, 50),
          "min_child_weight": (30, 50, 100)}
GRIDS["xgb"] = [{k: (v[_rng.integers(len(v))]).item() if hasattr(v[0], "item") else v[_rng.integers(len(v))]
                 for k, v in _space.items()} for _ in range(40)]

ML = ["enet", "rf", "xgb"]
BENCH = ["naive_last", "naive_mean4", "ardl_fe", "ardl_pooled"]
ALL = BENCH + ML
LABELS = {"naive_last": "Naive: CLR(t)", "naive_mean4": "Naive: trailing 4-quarter mean",
          "ardl_fe": "Panel ARDL, bank FE", "ardl_pooled": "Pooled ARDL", "enet": "Elastic Net",
          "rf": "Random Forest", "xgb": "XGBoost"}


def tune(train, feats, kind):
    rows = []
    for i, params in enumerate(GRIDS[kind]):
        for k, tr, va in V.quarter_folds(train):
            ev = train.loc[va][train.loc[va, "eval_common"] == 1]
            mod = MLModel(kind, params, feats).fit(train.loc[tr])
            r = {"config": i, **params, "fold": k, **V.metrics(ev["y"], mod.predict(ev))}
            if kind == "xgb":
                r["n_trees"] = mod.best_n_
            rows.append(r)
    t = pd.DataFrame(rows)
    summ = t.groupby("config")["rmse_bps_ann"].agg(["mean", "std"]).sort_values("mean")
    return t, summ


def oof(train, feats, kind, params):
    parts = []
    for k, tr, va in V.quarter_folds(train):
        mod = MLModel(kind, params, feats).fit(train.loc[tr])
        parts.append(pd.DataFrame({"pred": mod.predict(train.loc[va]), "fold": k}, index=va))
    return pd.concat(parts)


def evaluate(d, models):
    rows = []
    for mname in models:
        r = {"model": LABELS[mname], **V.metrics(d["y"], d[mname])}
        for lvl in (80, 90):
            r[f"cover{lvl}"] = ((d["y"] >= d[f"{mname}_lo{lvl}"]) & (d["y"] <= d[f"{mname}_hi{lvl}"])).mean()
        rows.append(r)
    t = pd.DataFrame(rows).set_index("model")
    for ref in ("naive_mean4", "ardl_fe", "enet"):
        t[f"skill_vs_{ref}"] = 1 - t["rmse_bps_ann"] / t.loc[LABELS[ref], "rmse_bps_ann"]
    return t.reset_index()


def verdict(te, model, refs=("ardl_fe", "enet")):
    """Section 3.12 rule for one nonlinear model."""
    rmse = lambda c, d=te: np.sqrt(np.mean((d["y"] - d[c]) ** 2))
    out = {"model": LABELS[model]}
    ok = True
    for ref in refs:
        red = 1 - rmse(model) / rmse(ref)
        dm = V.dm_test(te["target_period"], te["y"] - te[model], te["y"] - te[ref])
        passed = red >= 0.05 and dm["p_value"] < 0.10 and dm["dm_stat"] < 0
        out[f"vs {LABELS[ref]}: RMSE reduction"] = f"{100 * red:.1f}%"
        out[f"vs {LABELS[ref]}: DM p"] = f"{dm['p_value']:.3f}"
        ok &= passed
    best_ref = te[list(refs)].sub(te["y"], axis=0).pow(2)
    years = te.assign(year=te["target_period"].str[:4]).groupby("year")
    yr_wins = sum(rmse(model, g) < min(rmse(r, g) for r in refs) for _, g in years)
    big = te.groupby("country").filter(lambda g: len(g) >= 30).groupby("country")
    cty_wins = sum(rmse(model, g) < min(rmse(r, g) for r in refs) for _, g in big)
    broad = yr_wins >= 2 and cty_wins > big.ngroups / 2
    out["better in years"] = f"{yr_wins} of {years.ngroups}"
    out["better in countries (>= 30 rows)"] = f"{cty_wins} of {big.ngroups}"
    out["adds value (Section 3.12)"] = "YES" if ok and broad else "NO"
    del best_ref
    return out


def plot(pred, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, SURF = "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
    COLORS = {"naive_mean4": "#eb6834", "ardl_pooled": "#eda100", "enet": "#6250d6", "rf": "#e87ba4", "xgb": "#008300"}
    show = list(COLORS)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                         "axes.facecolor": SURF})
    d = pred[pred["eval_common"] == 1].copy()
    d["date"] = pd.PeriodIndex(d["target_period"].str[:4] + "Q" + d["target_period"].str[-1], freq="Q").to_timestamp(how="end")
    g = d.groupby("date")[["y"] + show].mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.subplots_adjust(top=0.8, wspace=0.18)
    for name, (lo, hi) in [("validation folds", ("2020Q2", "2021Q4")), ("test", V.TEST), ("holdout", V.HOLDOUT)]:
        x0, x1 = pd.Period(lo, "Q").start_time, pd.Period(hi, "Q").end_time
        a1.axvspan(x0, x1, color=GRID if name != "test" else "#dcebfa", alpha=0.5, lw=0)
        a1.text(x0, 1.0, " " + name, transform=a1.get_xaxis_transform(), fontsize=8, color=MUTED, va="bottom")
    a1.plot(g.index, g["y"], color=INK, lw=2.4, label="Actual")
    for mname in show:
        a1.plot(g.index, g[mname], color=COLORS[mname], lw=2, label=LABELS[mname])
    a1.axhline(0, color=MUTED, lw=0.6)
    a1.set_ylabel("Mean CLR across banks, annualised bps")
    a1.grid(axis="y", color=GRID, lw=0.6)
    a1.legend(frameon=False, ncol=6, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08))
    t = d[d["split"] == "test"].assign(year=lambda x: x["target_period"].str[:4])
    yrs = sorted(t["year"].unique())
    w = 0.8 / len(show)
    for i, mname in enumerate(show):
        r = [np.sqrt(np.mean((gy["y"] - gy[mname]) ** 2)) for _, gy in t.groupby("year")]
        a2.bar(np.arange(len(yrs)) + (i - (len(show) - 1) / 2) * w, r, width=w * 0.9, color=COLORS[mname])
    a2.set_xticks(range(len(yrs)), yrs)
    a2.set_ylabel("Test RMSE, annualised bps")
    a2.grid(axis="y", color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    fig.text(0.01, 0.97, "Machine learning vs benchmark forecasts of next-quarter CLR", fontsize=13, weight="bold",
             color=INK, va="top")
    fig.text(0.01, 0.92, "Left: mean across banks of actual and predicted CLR by target quarter (validation folds "
             "out-of-fold; test and holdout from models fitted on 2018Q4-2021Q4). Right: test RMSE by year. "
             "Common evaluation sample; panel ARDL with bank FE and CLR(t) omitted for legibility.",
             fontsize=9, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m, feats = load()
    train = m[m["split"] == "train"]
    bench = pd.read_csv(PROC / "predictions_benchmarks.csv")
    assert (bench[["lei", "period"]].values == m[["lei", "period"]].values).all(), "row order differs from benchmarks"

    pred = bench.copy()
    tuning, chosen, finals = {}, {}, {}
    for kind in ML:
        t0 = time.time()
        tab, summ = tune(train, feats, kind)
        best = int(summ.index[0])
        params = GRIDS[kind][best]
        tuning[kind] = (tab, summ, best)
        chosen[kind] = params
        tab.to_csv(OUT / f"tuning_{kind}.csv", index=False)
        final = MLModel(kind, params, feats).fit(train)
        finals[kind] = final
        joblib.dump(final, OUT / f"{kind}.joblib")
        o = oof(train, feats, kind, params)
        pred[kind] = np.nan
        pred.loc[o.index, kind] = o["pred"]
        later = pred.index[pred["split"].isin(["test", "holdout"])]
        pred.loc[later, kind] = final.predict(m.loc[later])
        print(f"{kind}: {len(GRIDS[kind])} configs, best validation RMSE {summ.iloc[0]['mean']:.1f} "
              f"({params}){' trees=' + str(final.best_n_) if kind == 'xgb' else ''} [{time.time() - t0:.0f}s]")

    # conformal intervals for the ML models (benchmark intervals already in the file)
    cal = pred[pred["fold"].notna() & (pred["eval_common"] == 1)]
    qs = {}
    for kind in ML:
        qs[kind] = V.conformal_quantiles(cal["y"] - cal[kind], cal["target_period"])
        for lvl, qv in qs[kind].items():
            pred[f"{kind}_lo{int(lvl * 100)}"] = pred[kind] - qv
            pred[f"{kind}_hi{int(lvl * 100)}"] = pred[kind] + qv
    pred.to_csv(PROC / "predictions_models.csv", index=False)

    va = pred[pred["fold"].notna() & (pred["eval_common"] == 1)]
    te = pred[(pred["split"] == "test") & (pred["eval_common"] == 1)]
    ho = pred[(pred["split"] == "holdout") & (pred["eval_common"] == 1)]
    res_val = pd.DataFrame([{"model": LABELS[k], **V.metrics(va["y"], va[k])} for k in ALL])
    res_test, res_hold = evaluate(te, ALL), evaluate(ho, ALL)
    dm = pd.DataFrame([{"model A": LABELS[a], "model B": LABELS[b],
                        **V.dm_test(te["target_period"], te["y"] - te[a], te["y"] - te[b])}
                       for a in ML for b in ["naive_mean4", "ardl_pooled", "ardl_fe", "enet"] if a != b])
    verdicts = pd.DataFrame([verdict(te, k) for k in ("rf", "xgb")])
    verdicts_naive = pd.DataFrame([verdict(te, k, refs=("naive_mean4",)) for k in ("enet", "rf", "xgb")])

    size_cut = train["log_total_assets"].quantile([1 / 3, 2 / 3]).values
    tb = te.assign(year=te["target_period"].str[:4],
                   size_tercile=pd.cut(te["log_total_assets"], [-np.inf, *size_cut, np.inf],
                                       labels=["small", "medium", "large"]).astype(str),
                   loss_level=np.where(te["y"] > train["y"].quantile(0.75), "high (> training p75)", "low/normal"))
    show = ["naive_mean4", "ardl_pooled", "ardl_fe", "enet", "rf", "xgb"]
    bks = {k: breakdown(tb, show, k) for k in ("year", "size_tercile", "loss_level", "country")}
    bks["country"] = bks["country"][bks["country"]["n"] >= 30].sort_values("n", ascending=False)

    # Elastic Net coefficients (standardised features; std_coef = coef / sd(y_train))
    en = finals["enet"]
    coef = en.coefficients()
    ysd = en._target(train).std()
    coef = pd.DataFrame({"coef_per_sd": coef, "std_coef": coef / ysd})
    coef = coef.reindex(coef["std_coef"].abs().sort_values(ascending=False).index)
    coef.to_csv(OUT / "enet_coefficients.csv")

    plot(pred, PROC / "models.png")
    write_report(m, train, te, ho, tuning, chosen, finals, res_val, res_test, res_hold, dm, verdicts, verdicts_naive,
                 bks, qs, coef)
    print("\nTest (2022Q1-2024Q4), common sample:")
    print(res_test[["model", "rmse_bps_ann", "mae_bps_ann", "r2_oot", "skill_vs_naive_mean4", "skill_vs_ardl_fe",
                    "skill_vs_enet", "cover80", "cover90"]].round(3).to_string(index=False))
    print("\nSection 3.12 verdict:")
    print(verdicts.to_string(index=False))


def write_report(m, train, te, ho, tuning, chosen, finals, res_val, res_test, res_hold, dm, verdicts, verdicts_naive,
                 bks, qs, coef):
    pct = lambda x: f"{100 * x:.1f}%" if pd.notna(x) else "-"
    L = ["# Model comparison: Elastic Net, Random Forest, XGBoost vs benchmarks\n",
         f"Generated by `src/train_ml.py` on {pd.Timestamp.today():%Y-%m-%d}. Target: CLR of quarter t+1, annualised "
         "bps. Sections 3.10-3.13 of the revised proposal. Benchmarks from `src/train_benchmarks.py`.\n",
         "## Setup\n",
         f"- Features: the {len((PROC / 'features_default.txt').read_text().split())} default features + missingness "
         "indicators + country (one-hot for Elastic Net and Random Forest, native categorical for XGBoost). Imputation, "
         "indicators, winsorisation (features and target, 1/99) and, for Elastic Net, standardisation are fitted on "
         "each training window only.",
         f"- Training rows: all {len(train)} training rows with a target (lagged CLR imputed with an indicator where "
         f"missing). Evaluation: the common sample of the benchmarks (test {len(te)}, holdout {len(ho)} rows).",
         "- XGBoost early stopping uses the last two target quarters of each training window (never the validation "
         "quarters), then refits on the whole window with that number of trees.",
         "- Selection by mean RMSE over the four expanding-window folds; the test period was used once, after selection.\n",
         "## Tuning\n"]
    for kind in ML:
        tab, summ, best = tuning[kind]
        folds = tab[tab["config"] == best].set_index("fold")["rmse_bps_ann"]
        extra = f", {finals[kind].best_n_} trees (early stopping)" if kind == "xgb" else ""
        L.append(f"- **{LABELS[kind]}** ({len(GRIDS[kind])} configurations): {chosen[kind]}{extra}. Validation RMSE "
                 f"{summ.iloc[0]['mean']:.1f} (folds: {', '.join(f'{v:.1f}' for v in folds)}); runner-up "
                 f"{summ.iloc[1]['mean']:.1f}.")
    L.append("\nValidation RMSE, all models (out-of-fold, common sample, annualised bps):\n")
    L.append(md_table(res_val[["model", "n", "rmse_bps_ann", "mae_bps_ann", "r2_oot"]].assign(
        r2_oot=lambda d: d["r2_oot"].map(lambda x: f"{x:.3f}"))))
    L.append("")
    L.append("## Test period 2022Q1-2024Q4 (used once)\n")
    t = res_test[["model", "n", "rmse_bps_ann", "mae_bps_ann", "r2_oot", "bias_bps_ann", "skill_vs_naive_mean4",
                  "skill_vs_ardl_fe", "skill_vs_enet", "cover80", "cover90"]].copy()
    for c in ["skill_vs_naive_mean4", "skill_vs_ardl_fe", "skill_vs_enet", "cover80", "cover90"]:
        t[c] = t[c].map(pct)
    t["r2_oot"] = t["r2_oot"].map(lambda x: f"{x:.3f}")
    L.append(md_table(t))
    L.append("\nSkill = % RMSE reduction against the named model (positive = better). Coverage of the 80% / 90% "
             "conformal intervals.\n")
    L.append("## Section 3.12 verdict: do the nonlinear models add value?\n")
    L.append("Rule: test RMSE at least 5% below both the panel ARDL (bank FE) and Elastic Net, Diebold-Mariano rejects "
             "equal accuracy at 10% against each, and the gain is not confined to one year or one country "
             "(better than both references in at least 2 of 3 years and in more than half of the countries with "
             "at least 30 test rows).\n")
    L.append(md_table(verdicts))
    L.append("\nThe same test against the strongest benchmark, the bank's trailing four-quarter mean CLR "
             "(not required by Section 3.12, but the bar that matters in practice; Guerrieri and Welch, 2012):\n")
    L.append(md_table(verdicts_naive))
    L.append("")
    L.append("## Diebold-Mariano tests (test period, squared error, per-quarter averages)\n")
    L.append("Negative statistic = model A more accurate; one observation per quarter (12), HLN correction.\n")
    L.append(md_table(dm[["model A", "model B", "dm_stat", "p_value", "n_quarters"]], ".3f"))
    L.append("")
    L.append("## Test breakdowns (RMSE, annualised bps)\n")
    names = {k: LABELS[k] for k in LABELS}
    for key, title in [("year", "By year"), ("size_tercile", "By bank size (training terciles of log total assets)"),
                       ("loss_level", "By loss level (actual above the training 75th percentile)"),
                       ("country", "By country (at least 30 test rows)")]:
        L.append(f"{title}:\n\n" + md_table(bks[key].rename(columns=names)) + "\n")
    L.append("## Supplementary holdout 2025Q1-Q2 (models fitted on 2018Q4-2021Q4)\n")
    h = res_hold[["model", "n", "rmse_bps_ann", "mae_bps_ann", "r2_oot", "skill_vs_naive_mean4", "cover80", "cover90"]].copy()
    for c in ["skill_vs_naive_mean4", "cover80", "cover90"]:
        h[c] = h[c].map(pct)
    h["r2_oot"] = h["r2_oot"].map(lambda x: f"{x:.3f}")
    L.append(md_table(h))
    L.append("")
    L.append("## Conformal half-widths of the ML models (annualised bps)\n")
    L.append(md_table(pd.DataFrame([{"model": LABELS[k], "80%": v[0.8], "90%": v[0.9]} for k, v in qs.items()])))
    L.append("")
    L.append("## Elastic Net coefficients (largest 15 by standardised size)\n")
    L.append("Features standardised on the training window; `std_coef` = coefficient per training sd of the feature "
             "/ sd of the target. Zero = removed by the L1 penalty. Predictive associations, not causal effects.\n")
    c = coef.head(15).reset_index().rename(columns={"index": "feature"})
    L.append(md_table(c, ".3f"))
    L.append(f"\n{int((coef['std_coef'] == 0).sum())} of {len(coef)} inputs set to zero. Full table: "
             "`models/ml/enet_coefficients.csv`. Tree-model explanations follow in the SHAP step (Section 3.14).\n")
    L.append("## Notes\n")
    L.append("- Tree models are piecewise constant: beyond the training range of a predictor (e.g. Brent in EUR, "
             "above its training maximum in every test row; inflation and short rates above it in about half) "
             "their predictions stop changing (Section 3.15).")
    L.append("- Chart: `models.png`. Row-level predictions with intervals: `predictions_models.csv`.")
    (PROC / "model_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
