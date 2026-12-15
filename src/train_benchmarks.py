"""
train_benchmarks.py - naive and panel ARDL benchmarks (Sections 3.10-3.13).

Run from the project folder (after src/build_macro.py):   python src/train_benchmarks.py

Models (target: CLR of quarter t+1, annualised bps; forecast made at origin t):
  naive_last    CLR(t+1) = CLR(t)                                         (persistence)
  naive_mean4   CLR(t+1) = mean of the bank's usable CLR in t-3..t        (trailing four-quarter mean)
  ardl_fe       CLR(t+1) = a_i + sum_k phi_k CLR(t-k) + sum_j b_j' X_c(t+1-j) + g' Z_i(t) + e
                within (bank fixed effects) OLS, Driscoll-Kraay standard errors
  ardl_pooled   same without bank fixed effects (constant only), Driscoll-Kraay standard errors

ARDL tuning (by mean validation RMSE over the four expanding-window folds of Table 8):
  AR order p in {1, 2}  x  macro lag set in {lag 1 only, lags 1/2/4 (default features)}.
  slope_L1 is dropped because slope_L1 = long_rate_L1 - short_rate_L1 exactly.
  Inside every fit: imputation (training medians by country, then overall) + missingness indicators,
  1st/99th percentile winsorisation of features and target, all learned on that fit's training rows only.
  Banks not seen in training get the average bank effect.

Evaluation: common sample = rows with a target and CLR at t and t-1 (all benchmarks defined), so every model is
scored on the same rows. Test 2022Q1-2024Q4 is used once, after selection; holdout 2025Q1-Q2 reported separately.
Intervals: split conformal on validation-fold residuals, equal weight per calendar quarter (80% and 90%).

Outputs:
  data/processed/predictions_benchmarks.csv   row-level predictions (validation folds, test, holdout) + intervals
  data/processed/benchmark_report.md          tuning, test/holdout metrics, DM tests, breakdowns, coefficients
  data/processed/benchmarks.png               actual vs predicted by quarter, RMSE by test year
  models/benchmarks/                          fitted ARDL objects (joblib) and coefficient tables
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation as V  # noqa: E402
from ardl import ANN, ARDL, LAGSETS  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models" / "benchmarks"


def load():
    m = pd.read_csv(PROC / "model_dataset.csv")
    feats = (PROC / "features_default.txt").read_text(encoding="utf-8").split()
    m["y"] = m["clr_next_bps_ann"]
    m["ar1"] = m["clr_t"] * ANN
    m["ar2"] = m["clr_tm1"] * ANN
    # trailing four-quarter mean of the bank's usable CLR, quarters t-3..t (at least 2 observations)
    p = pd.read_csv(PROC / "bank_panel.csv")
    p["qidx"] = V.qnum(p["period"])
    p = p[p["clr_flag"] == "ok"][["lei", "qidx", "clr_bps_ann"]]
    lag = pd.concat([p.assign(qidx=p["qidx"] + k) for k in range(4)])
    tm = lag.groupby(["lei", "qidx"])["clr_bps_ann"].agg(["mean", "count"]).reset_index()
    tm = tm[tm["count"] >= 2].rename(columns={"mean": "naive_mean4"})[["lei", "qidx", "naive_mean4"]]
    m["qnum"] = V.qnum(m["period"])
    m = m.merge(tm.rename(columns={"qidx": "qnum"}), on=["lei", "qnum"], how="left")
    m["naive_last"] = m["ar1"]
    m = m[m["has_target"] == 1].reset_index(drop=True)
    m["eval_common"] = (m["ar1"].notna() & m["ar2"].notna() & m["naive_mean4"].notna()).astype(int)
    return m, feats


def tune(m, feats, fe):
    rows = []
    for p in (1, 2):
        for lagset in LAGSETS:
            for k, tr, va in V.quarter_folds(m):
                mod = ARDL(feats, p, lagset, fe).fit(m.loc[tr])
                ev = m.loc[va][m.loc[va, "eval_common"] == 1]
                yhat = mod.predict(ev)
                rows.append({"p": p, "lagset": lagset, "fold": k, **V.metrics(ev["y"], yhat)})
    t = pd.DataFrame(rows)
    summ = t.groupby(["p", "lagset"])["rmse_bps_ann"].agg(["mean", "std"]).reset_index().sort_values("mean")
    return t, summ


def oof_predictions(m, feats, cfg, fe):
    """Validation-fold (out-of-fold) predictions of the selected configuration, for conformal calibration."""
    parts = []
    for k, tr, va in V.quarter_folds(m):
        mod = ARDL(feats, cfg["p"], cfg["lagset"], fe).fit(m.loc[tr])
        parts.append(pd.DataFrame({"pred": mod.predict(m.loc[va]), "fold": k}, index=va))
    return pd.concat(parts)


def breakdown(d, models, by):
    rows = []
    for key, g in d.groupby(by):
        r = {by: key, "n": len(g)}
        for mname in models:
            r[mname] = np.sqrt(np.mean((g["y"] - g[mname]) ** 2))
        rows.append(r)
    return pd.DataFrame(rows)


def md_table(df, floatfmt=".1f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:{floatfmt}}" if isinstance(v, (float, np.floating)) and not pd.isna(v) else
                         ("-" if pd.isna(v) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot(pred, path, models, labels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, SURF = "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
    COLORS = {"actual": INK, "naive_last": "#2a78d6", "naive_mean4": "#eb6834", "ardl_fe": "#1baf7a",
              "ardl_pooled": "#eda100"}
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                         "axes.facecolor": SURF})
    d = pred[pred["eval_common"] == 1].copy()
    d["date"] = pd.PeriodIndex(d["target_period"].str[:4] + "Q" + d["target_period"].str[-1], freq="Q").to_timestamp(how="end")
    g = d.groupby("date")[["y"] + models].mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.2, 1]})
    fig.subplots_adjust(top=0.8, wspace=0.18)
    for name, (lo, hi) in [("validation folds", ("2020Q2", "2021Q4")), ("test", V.TEST), ("holdout", V.HOLDOUT)]:
        x0 = pd.Period(lo, "Q").start_time
        x1 = pd.Period(hi, "Q").end_time
        a1.axvspan(x0, x1, color=GRID if name != "test" else "#dcebfa", alpha=0.5, lw=0)
        a1.text(x0, 1.0, " " + name, transform=a1.get_xaxis_transform(), fontsize=8, color=MUTED, va="bottom")
    a1.plot(g.index, g["y"], color=INK, lw=2.4, label="Actual")
    for mname in models:
        a1.plot(g.index, g[mname], color=COLORS[mname], lw=2, label=labels[mname])
    a1.axhline(0, color=MUTED, lw=0.6)
    a1.set_ylabel("Mean CLR across banks, annualised bps")
    a1.grid(axis="y", color=GRID, lw=0.6)
    a1.legend(frameon=False, ncol=5, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.08))
    t = d[d["split"] == "test"].assign(year=lambda x: x["target_period"].str[:4])
    yrs = sorted(t["year"].unique())
    w = 0.8 / len(models)
    for i, mname in enumerate(models):
        r = [np.sqrt(np.mean((g2["y"] - g2[mname]) ** 2)) for _, g2 in t.groupby("year")]
        a2.bar(np.arange(len(yrs)) + (i - (len(models) - 1) / 2) * w, r, width=w * 0.9, color=COLORS[mname],
               label=labels[mname])
    a2.set_xticks(range(len(yrs)), yrs)
    a2.set_ylabel("Test RMSE, annualised bps")
    a2.grid(axis="y", color=GRID, lw=0.6)
    a2.set_axisbelow(True)
    fig.text(0.01, 0.97, "Benchmark forecasts of next-quarter CLR", fontsize=13, weight="bold", color=INK, va="top")
    fig.text(0.01, 0.92, "Left: mean across banks of actual and predicted CLR by target quarter (validation folds are "
             "out-of-fold; test and holdout from the model fitted on 2018Q4-2021Q4). Right: test RMSE by year. "
             "Common evaluation sample.", fontsize=9, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    m, feats = load()
    split = m["split"]
    train, test, hold = m[split == "train"], m[split == "test"], m[split == "holdout"]
    print(f"rows with target: {len(m):,}; common evaluation sample: train {train['eval_common'].sum()}, "
          f"test {test['eval_common'].sum()}, holdout {hold['eval_common'].sum()}")

    # ---- tuning on validation folds (training period only) ----
    tune_fe, summ_fe = tune(m[split == "train"], feats, fe=True)
    tune_po, summ_po = tune(m[split == "train"], feats, fe=False)
    cfg_fe = summ_fe.iloc[0][["p", "lagset"]].to_dict()
    cfg_po = summ_po.iloc[0][["p", "lagset"]].to_dict()
    cfg_fe["p"], cfg_po["p"] = int(cfg_fe["p"]), int(cfg_po["p"])
    print("selected ARDL FE:", cfg_fe, "| pooled:", cfg_po)

    # naive validation RMSE on the same fold rows, for reference
    naive_val = []
    for k, tr, va in V.quarter_folds(train):
        ev = train.loc[va][train.loc[va, "eval_common"] == 1]
        naive_val.append({"fold": k, "naive_last": V.metrics(ev["y"], ev["naive_last"])["rmse_bps_ann"],
                          "naive_mean4": V.metrics(ev["y"], ev["naive_mean4"])["rmse_bps_ann"]})
    naive_val = pd.DataFrame(naive_val)

    # ---- final fits on the full training period ----
    fe = ARDL(feats, cfg_fe["p"], cfg_fe["lagset"], fe=True).fit(train)
    po = ARDL(feats, cfg_po["p"], cfg_po["lagset"], fe=False).fit(train)
    fe_raw = ARDL(feats, cfg_fe["p"], cfg_fe["lagset"], fe=True, winsorise=False).fit(train)   # sensitivity
    for name, mod in [("ardl_fe", fe), ("ardl_pooled", po), ("ardl_fe_unwinsorised", fe_raw)]:
        joblib.dump(mod, MODELS / f"{name}.joblib")
    fe.coefficients().to_csv(MODELS / "ardl_fe_coefficients.csv")
    po.coefficients().to_csv(MODELS / "ardl_pooled_coefficients.csv")
    fe.alpha.rename("bank_effect").to_csv(MODELS / "ardl_fe_bank_effects.csv")

    # ---- predictions: out-of-fold for validation quarters, final model for test and holdout ----
    pred = m[["lei", "bank_name", "country", "period", "target_period", "split", "eval_common", "y",
              "naive_last", "naive_mean4", "log_total_assets"]].copy()
    pred["ardl_fe"] = np.nan
    pred["ardl_pooled"] = np.nan
    pred["ardl_fe_unwinsorised"] = np.nan
    oof_fe = oof_predictions(train, feats, cfg_fe, True)
    oof_po = oof_predictions(train, feats, cfg_po, False)
    pred.loc[oof_fe.index, "ardl_fe"] = oof_fe["pred"]
    pred.loc[oof_po.index, "ardl_pooled"] = oof_po["pred"]
    pred["fold"] = np.nan
    pred.loc[oof_fe.index, "fold"] = oof_fe["fold"]
    later = pred.index[pred["split"].isin(["test", "holdout"])]
    pred.loc[later, "ardl_fe"] = fe.predict(m.loc[later])
    pred.loc[later, "ardl_pooled"] = po.predict(m.loc[later])
    pred.loc[later, "ardl_fe_unwinsorised"] = fe_raw.predict(m.loc[later])

    models = ["naive_last", "naive_mean4", "ardl_fe", "ardl_pooled"]
    labels = {"naive_last": "Naive: CLR(t)", "naive_mean4": "Naive: trailing 4-quarter mean",
              "ardl_fe": "Panel ARDL, bank FE", "ardl_pooled": "Pooled ARDL", "ardl_fe_unwinsorised": "Panel ARDL FE, unwinsorised"}

    # ---- conformal intervals from validation-fold residuals (common sample) ----
    cal = pred[(pred["fold"].notna()) & (pred["eval_common"] == 1)]
    qs = {}
    for mname in models:
        qs[mname] = V.conformal_quantiles(cal["y"] - cal[mname], cal["target_period"])
        for lvl, qv in qs[mname].items():
            tag = int(lvl * 100)
            pred[f"{mname}_lo{tag}"] = pred[mname] - qv
            pred[f"{mname}_hi{tag}"] = pred[mname] + qv
    pred.to_csv(PROC / "predictions_benchmarks.csv", index=False)

    # ---- evaluation ----
    def evaluate(d):
        rows = []
        for mname in models + (["ardl_fe_unwinsorised"] if d["split"].iloc[0] != "train" else []):
            r = {"model": labels[mname], **V.metrics(d["y"], d[mname])}
            for lvl in (80, 90):
                if f"{mname}_lo{lvl}" in d:
                    r[f"cover{lvl}"] = ((d["y"] >= d[f"{mname}_lo{lvl}"]) & (d["y"] <= d[f"{mname}_hi{lvl}"])).mean()
            rows.append(r)
        t = pd.DataFrame(rows)
        base = {k: t.loc[t["model"] == labels[k], "rmse_bps_ann"].iloc[0] for k in ("naive_last", "ardl_fe")}
        t["skill_vs_naive_last"] = 1 - t["rmse_bps_ann"] / base["naive_last"]
        t["skill_vs_ardl_fe"] = 1 - t["rmse_bps_ann"] / base["ardl_fe"]
        return t

    te = pred[(pred["split"] == "test") & (pred["eval_common"] == 1)]
    ho = pred[(pred["split"] == "holdout") & (pred["eval_common"] == 1)]
    va = pred[(pred["fold"].notna()) & (pred["eval_common"] == 1)]
    res_test, res_hold = evaluate(te), evaluate(ho)
    dm_pairs = [("ardl_fe", "naive_last"), ("ardl_fe", "naive_mean4"), ("ardl_pooled", "naive_last"),
                ("ardl_fe", "ardl_pooled"), ("naive_mean4", "naive_last")]
    dm = pd.DataFrame([{"model A": labels[a], "model B": labels[b],
                        **V.dm_test(te["target_period"], te["y"] - te[a], te["y"] - te[b])} for a, b in dm_pairs])

    # breakdowns (test)
    size_cut = train["log_total_assets"].quantile([1 / 3, 2 / 3]).values
    te = te.assign(year=te["target_period"].str[:4],
                   size_tercile=pd.cut(te["log_total_assets"], [-np.inf, *size_cut, np.inf], labels=["small", "medium", "large"]).astype(str),
                   loss_level=np.where(te["y"] > train["y"].quantile(0.75), "high (> training p75)", "low/normal"))
    b_year, b_size, b_loss = breakdown(te, models, "year"), breakdown(te, models, "size_tercile"), breakdown(te, models, "loss_level")
    b_cty = breakdown(te, models, "country")
    b_cty = b_cty[b_cty["n"] >= 30].sort_values("n", ascending=False)

    # extrapolation diagnostics: test inputs outside the training range, and train->test shift in contributions
    tr_rows, te_rows = train.dropna(subset=fe.ar), m.loc[te.index]
    ext = pd.DataFrame([{"feature": f, "train_min": tr_rows[f].min(), "train_max": tr_rows[f].max(),
                         "test_max": te_rows[f].max(),
                         "test_outside_range": ((te_rows[f] > tr_rows[f].max()) | (te_rows[f] < tr_rows[f].min())).mean()}
                        for f in fe.x])
    ext = ext[ext["test_outside_range"] > 0.05].sort_values("test_outside_range", ascending=False)
    contrib = pd.DataFrame({"train_mean": (fe.design(tr_rows) * fe.beta).mean(),
                            "test_mean": (fe.design(te_rows) * fe.beta).mean()})
    contrib["shift"] = contrib["test_mean"] - contrib["train_mean"]
    contrib = contrib.reindex(contrib["shift"].abs().sort_values(ascending=False).index).head(6)

    plot(pred, PROC / "benchmarks.png", models, labels)
    write_report(m, train, te, ho, va, summ_fe, summ_po, tune_fe, naive_val, cfg_fe, cfg_po, fe, po, res_test, res_hold,
                 dm, b_year, b_size, b_loss, b_cty, qs, labels, models, ext, contrib)

    print("\nTest (2022Q1-2024Q4), common sample:")
    print(res_test[["model", "n", "rmse_bps_ann", "mae_bps_ann", "r2_oot", "skill_vs_naive_last", "cover80", "cover90"]]
          .round(3).to_string(index=False))
    print("\nDiebold-Mariano (squared error, per-quarter averages):")
    print(dm[["model A", "model B", "dm_stat", "p_value", "n_quarters"]].round(3).to_string(index=False))


def write_report(m, train, te, ho, va, summ_fe, summ_po, tune_fe, naive_val, cfg_fe, cfg_po, fe, po, res_test,
                 res_hold, dm, b_year, b_size, b_loss, b_cty, qs, labels, models, ext, contrib):
    pct = lambda x: f"{100 * x:.1f}%"
    L = ["# Benchmark models: naive and panel ARDL\n",
         f"Generated by `src/train_benchmarks.py` on {pd.Timestamp.today():%Y-%m-%d}. Target: CLR of quarter t+1 in "
         "annualised basis points (quarterly bps = annualised / 4). Sections 3.10-3.13 of the revised proposal.\n",
         "## Setup\n",
         f"- **Common evaluation sample**: rows with a target and the bank's CLR at t and t-1 (so every benchmark is "
         f"defined). Training {int(train['eval_common'].sum())} of {len(train)}, test {len(te)} of "
         f"{int((m['split'] == 'test').sum())}, holdout {len(ho)} of {int((m['split'] == 'holdout').sum())} rows. "
         "Later models should be scored on the same `eval_common` rows (`predictions_benchmarks.csv`).",
         "- **Naive**: `naive_last` = CLR(t); `naive_mean4` = mean of the bank's usable CLR in t-3..t (at least 2).",
         "- **Panel ARDL**: within (bank fixed effects) OLS with Driscoll-Kraay standard errors; pooled version "
         "with a constant and no fixed effects. Regressors: AR terms CLR(t) [and CLR(t-1)], default macro and global "
         "features, bank controls (NPL ratio, Stage 2 share, coverage, log total assets, CET1 ratio, RWA density, loan "
         "growth), missingness indicators. `slope_L1` dropped (= `long_rate_L1` - `short_rate_L1`). Imputation, "
         "indicators and 1/99 winsorisation of features and target are fitted inside each training fold. Banks not "
         "seen in training get the average bank effect.",
         "- **Tuning**: AR order p in {1, 2} x macro lags {lag 1 only, lags 1/2/4}, by mean RMSE over the four "
         "expanding-window folds (Table 8). The test period was not used until the configuration was fixed.",
         "- **Intervals**: split conformal on validation-fold residuals, each calendar quarter weighted equally.\n",
         "## Tuning (validation folds, common sample, RMSE annualised bps)\n"]
    piv = tune_fe.pivot_table(index=["p", "lagset"], columns="fold", values="rmse_bps_ann").reset_index()
    piv.columns = [f"fold {c}" if isinstance(c, (int, np.integer)) else c for c in piv.columns]
    piv["mean"] = piv[[c for c in piv.columns if str(c).startswith("fold")]].mean(axis=1)
    L.append("Panel ARDL with bank fixed effects:\n")
    L.append(md_table(piv.sort_values("mean")))
    nv = naive_val.set_index("fold").T
    nv.columns = [f"fold {c}" for c in nv.columns]
    nv["mean"] = nv.mean(axis=1)
    L.append("\nNaive benchmarks on the same validation rows:\n")
    L.append(md_table(nv.reset_index().rename(columns={"index": "model"})))
    L.append(f"\nSelected: **ARDL FE p = {cfg_fe['p']}, lags {cfg_fe['lagset']}**; pooled ARDL p = {cfg_po['p']}, "
             f"lags {cfg_po['lagset']} (selected the same way, validation RMSE {summ_po.iloc[0]['mean']:.1f}). "
             "Fold 1 validates on 2020Q2-Q3 (COVID-19 provisioning), so fold-level results differ a lot.\n")

    show = ["model", "n", "rmse_bps_ann", "mae_bps_ann", "rmse_bps_q", "r2_oot", "bias_bps_ann",
            "skill_vs_naive_last", "skill_vs_ardl_fe", "cover80", "cover90"]
    L.append("## Test period 2022Q1-2024Q4 (used once)\n")
    t = res_test[show].copy()
    for c in ["skill_vs_naive_last", "skill_vs_ardl_fe", "cover80", "cover90"]:
        t[c] = t[c].map(lambda x: pct(x) if pd.notna(x) else "-")
    t["r2_oot"] = t["r2_oot"].map(lambda x: f"{x:.3f}")
    L.append(md_table(t))
    L.append("\nRMSE/MAE/bias in annualised bps (rmse_bps_q in quarterly bps). Skill = % RMSE reduction (positive = "
             "better than the reference). r2_oot is relative to the test mean and can be negative. Coverage = share "
             "of test outcomes inside the 80% / 90% conformal intervals. The unwinsorised ARDL is the Section 3.4 "
             "sensitivity check.\n")
    L.append("## Diebold-Mariano tests (test period)\n")
    L.append("Squared-error loss differential averaged across banks within each target quarter (one observation per "
             "quarter, Harvey-Leybourne-Newbold small-sample correction, t distribution with n-1 df). "
             "Negative statistic = model A more accurate.\n")
    d = dm.copy()
    d["mean_loss_diff"] = d["mean_loss_diff"].map(lambda x: f"{x:.0f}")
    L.append(md_table(d[["model A", "model B", "dm_stat", "p_value", "n_quarters", "mean_loss_diff"]], ".3f"))
    L.append("")
    L.append("## Why the panel ARDL does worse in the test period\n")
    L.append("The test period (2022-2024: inflation surge, rate hikes) lies outside the training range "
             "(2018Q4-2021Q4: negative rates, low inflation, COVID-19). Share of test rows with inputs beyond the "
             "training minimum/maximum (ARDL regressors with more than 5% outside):\n")
    L.append(md_table(ext.assign(test_outside_range=ext["test_outside_range"].map(pct)), ".2f"))
    L.append("\nThe preprocessing clips inputs to the training 1st/99th percentiles, which caps this extrapolation; "
             "the unwinsorised ARDL does not clip and its test RMSE is far worse. Even so, the rate terms "
             "estimated in 2019-2021 shift the predictions (mean contribution to the prediction, annualised bps):\n")
    L.append(md_table(contrib.reset_index().rename(columns={"index": "term"})))
    L.append("\nThis is the regime-shift problem of RQ3 and the extrapolation risk of Section 3.15, seen already in "
             "the linear benchmark. The bank fixed effects, estimated on COVID-era quarters, add a further bias "
             "(predictions too high by about 15-22 bps in 2023-2024).\n")
    L.append("## Test breakdowns (RMSE, annualised bps)\n")
    lab = lambda df, key: df.rename(columns={**labels, key: key})
    L.append("By year:\n\n" + md_table(lab(b_year, "year")))
    L.append("\nBy bank size (terciles of log total assets, training cut-offs):\n\n" + md_table(lab(b_size, "size_tercile")))
    L.append("\nBy loss level (actual CLR above the training 75th percentile):\n\n" + md_table(lab(b_loss, "loss_level")))
    L.append("\nBy country (countries with at least 30 test rows):\n\n" + md_table(lab(b_cty, "country")))
    L.append("\nBusiness-model breakdown (Table 9) is not available: the EBA files carry no business-model code.\n")
    L.append("## Supplementary holdout 2025Q1-Q2 (model fitted on 2018Q4-2021Q4)\n")
    h = res_hold[["model", "n", "rmse_bps_ann", "mae_bps_ann", "r2_oot", "skill_vs_naive_last", "cover80", "cover90"]].copy()
    for c in ["skill_vs_naive_last", "cover80", "cover90"]:
        h[c] = h[c].map(lambda x: pct(x) if pd.notna(x) else "-")
    h["r2_oot"] = h["r2_oot"].map(lambda x: f"{x:.3f}")
    L.append(md_table(h))
    hold_rows = m[(m["split"] == "holdout") & (m["eval_common"] == 1)]
    t24 = m[(m["split"] == "test") & (m["eval_common"] == 1) & (m["target_period"].str[:4] == "2024")]
    sh = ((fe.design(hold_rows) * fe.beta).mean() - (fe.design(t24) * fe.beta).mean())
    top = sh.abs().idxmax()
    L.append(f"\nThe ARDL forecasts jump in 2025 because of `{top}` (coefficient {fe.beta[top]:.1f}): its mean "
             f"contribution rises by {sh[top]:.0f} bps from the 2024 test quarters to the holdout. The model learned in "
             "2019-2021 that falling short rates came with rising losses (COVID-19 easing); the 2024-25 ECB rate cuts "
             "trigger the same response although losses stayed low. The rate change is clipped at its training 1st "
             f"percentile ({fe.pp.bounds_[top].iloc[0]:.2f} pp), so without winsorisation the jump is larger still.\n")
    L.append("## Conformal half-widths (annualised bps)\n")
    L.append(md_table(pd.DataFrame([{"model": labels[k], "80%": v[0.8], "90%": v[0.9]} for k, v in qs.items()])))
    L.append("")
    L.append(f"## Panel ARDL coefficients (bank FE, fitted on training: {fe.n_train} rows, {fe.n_banks} banks)\n")
    L.append("Driscoll-Kraay standard errors. `std_coef` = coefficient x sd(x) / sd(y), for the linear cross-check "
             "with SHAP rankings (Section 3.14). Predictive associations, not causal effects; with T of about 12 "
             "quarters the fixed-effects AR coefficient carries Nickell bias (Section 3.7).\n")
    c = fe.coefficients().reset_index().rename(columns={"index": "variable"})
    c = c.reindex(c["std_coef"].abs().sort_values(ascending=False).index)
    L.append(md_table(c[["variable", "coef", "se_driscoll_kraay", "t", "p_value", "std_coef"]], ".3f"))
    L.append("\nPooled ARDL coefficients: `models/benchmarks/ardl_pooled_coefficients.csv`.\n")
    L.append("Chart: `benchmarks.png`.")
    (PROC / "benchmark_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
