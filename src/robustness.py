"""
robustness.py - pre-declared robustness checks (Section 3.12), reported separately from the main results.

Run from the project folder (after src/train_ml.py):   python src/robustness.py

Models: Random Forest and Elastic Net (hyperparameters fixed at the main tuned values, so only the stated change
differs) and the trailing four-quarter mean naive benchmark. Test 2022Q1-2024Q4, common evaluation sample.
  (a) COVID indicator: covid_target = 1 for target quarters 2020Q2-2021Q4 (0 throughout the test period)
  (b) training excludes the 2020-2021 target quarters (train on 2018Q4-2019Q4 targets only)
  (c) rates as changes instead of levels: short_rate_L1, long_rate_L1, slope_L1, slope_L4 replaced by
      d_short_rate_yoy_L1 (already in) and d_long_rate_yoy_L1
  (d) drop each of the 3 largest countries (DE, ES, IT by training rows) from training and evaluation
Post-hoc check (labelled as such): conformal intervals recalibrated on validation folds 3-4 only (2021Q2-Q4),
never on test data. The main intervals are unchanged.

Output: data/processed/robustness_report.md
"""

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validation as V  # noqa: E402
from ml_models import MLModel  # noqa: E402
from train_benchmarks import load, md_table  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
COVID = ("2020Q2", "2021Q4")
RATE_LEVELS = ["short_rate_L1", "long_rate_L1", "slope_L1", "slope_L4"]


def run(train, test, feats, params, label, note):
    rf = MLModel("rf", params["rf"], feats).fit(train)
    en = MLModel("enet", params["enet"], feats).fit(train)
    te = test[test["eval_common"] == 1]
    y, p_rf, p_en, p_nv = te["y"], rf.predict(te), en.predict(te), te["naive_mean4"]
    rmse = lambda p: np.sqrt(np.mean((y - p) ** 2))
    r_rf, r_en, r_nv = rmse(p_rf), rmse(p_en), rmse(p_nv)
    dm_rf = V.dm_test(te["target_period"], y - p_rf, y - p_nv)
    dm_en = V.dm_test(te["target_period"], y - p_en, y - p_nv)
    return {"check": label, "change": note, "train rows": len(train), "test rows": len(te),
            "RF": r_rf, "ENet": r_en, "Naive mean4": r_nv,
            "RF vs naive": 1 - r_rf / r_nv, "ENet vs naive": 1 - r_en / r_nv, "RF vs ENet": 1 - r_rf / r_en,
            "DM p RF vs naive": dm_rf["p_value"], "DM p ENet vs naive": dm_en["p_value"]}


def main():
    m, feats = load()
    params = {k: joblib.load(ROOT / "models" / "ml" / f"{k}.joblib").params for k in ("rf", "enet")}
    m["covid_target"] = V.in_range(m["target_period"], *COVID).astype(float)
    train, test = m[m["split"] == "train"], m[m["split"] == "test"]
    largest = train["country"].value_counts().index[:3].tolist()

    rows = [run(train, test, feats, params, "Main (reference)", "as in model_report.md")]
    rows.append(run(train, test, feats + ["covid_target"], params, "(a) COVID indicator",
                    "covid_target = 1 for targets 2020Q2-2021Q4"))
    pre = train[~V.in_range(train["target_period"], "2020Q1", "2021Q4")]
    rows.append(run(pre, test, feats, params, "(b) Exclude 2020-2021 targets",
                    f"train on targets {pre['target_period'].min()}-{pre['target_period'].max()} only"))
    chg = [f for f in feats if f not in RATE_LEVELS] + ["d_long_rate_yoy_L1"]
    rows.append(run(train, test, chg, params, "(c) Rates as changes",
                    "levels and slope replaced by d_short_rate_yoy_L1, d_long_rate_yoy_L1"))
    for c in largest:
        rows.append(run(train[train["country"] != c], test[test["country"] != c], feats, params,
                        f"(d) Drop {c}", f"{c} removed from training and evaluation"))
    res = pd.DataFrame(rows)

    # post-hoc interval check: calibrate on folds 3-4 only (validation quarters 2021Q2-Q4); never on test
    pred = pd.read_csv(PROC / "predictions_models.csv")
    te = pred[(pred["split"] == "test") & (pred["eval_common"] == 1)]
    cal_all = pred[pred["fold"].notna() & (pred["eval_common"] == 1)]
    cal34 = cal_all[cal_all["fold"].isin([3, 4])]
    ivl = []
    for k, lab in [("rf", "Random Forest"), ("enet", "Elastic Net"), ("naive_mean4", "Naive mean4"), ("xgb", "XGBoost")]:
        r = {"model": lab}
        for name, cal in [("main (folds 1-4)", cal_all), ("post-hoc (folds 3-4)", cal34)]:
            q = V.conformal_quantiles(cal["y"] - cal[k], cal["target_period"])
            for lvl in (0.8, 0.9):
                r[f"{name} {int(lvl * 100)}% half-width"] = q[lvl]
                r[f"{name} {int(lvl * 100)}% coverage"] = (np.abs(te["y"] - te[k]) <= q[lvl]).mean()
        ivl.append(r)
    ivl = pd.DataFrame(ivl)
    write_report(res, ivl, largest, len(cal34))
    print(res[["check", "RF", "ENet", "Naive mean4", "RF vs naive", "DM p RF vs naive"]].round(3).to_string(index=False))


def write_report(res, ivl, largest, n_cal34):
    pct = lambda x: f"{100 * x:+.1f}%"
    L = ["# Robustness checks (pre-declared, Section 3.12)\n",
         f"Generated by `src/robustness.py` on {pd.Timestamp.today():%Y-%m-%d}. These checks are reported "
         "**separately**; they never replace the main results in `model_report.md`.\n",
         "Random Forest and Elastic Net keep the hyperparameters selected in the main tuning (no re-tuning), so each "
         "row differs from the reference only by the stated change. Trailing four-quarter mean = naive benchmark. "
         "Test period 2022Q1-2024Q4, common evaluation sample. RMSE in annualised bps; skill = % RMSE reduction "
         "(positive = first model better); DM = Diebold-Mariano p-value on per-quarter average squared-error "
         "differentials (12 quarters).\n",
         f"Largest countries by training rows: {', '.join(largest)}.\n",
         "## Results\n"]
    t = res.copy()
    for c in ("RF vs naive", "ENet vs naive", "RF vs ENet"):
        t[c] = t[c].map(pct)
    L.append(md_table(t[["check", "change", "train rows", "test rows", "RF", "ENet", "Naive mean4", "RF vs naive",
                         "ENet vs naive", "RF vs ENet", "DM p RF vs naive", "DM p ENet vs naive"]], ".2f"))
    main = res.iloc[0]
    rob = res.iloc[1:]
    L.append("\n## Reading\n")
    L.append(f"- Random Forest beats the trailing mean in {int((rob['RF vs naive'] > 0).sum())} of {len(rob)} checks "
             f"(main: {pct(main['RF vs naive'])}); skill ranges from {pct(rob['RF vs naive'].min())} to "
             f"{pct(rob['RF vs naive'].max())}. DM p < 0.10 in {int((rob['DM p RF vs naive'] < 0.10).sum())} of "
             f"{len(rob)} checks.")
    L.append(f"- Random Forest beats Elastic Net in {int((rob['RF vs ENet'] > 0).sum())} of {len(rob)} checks "
             f"(main: {pct(main['RF vs ENet'])}).")
    L.append(f"- Elastic Net vs the trailing mean: skill from {pct(rob['ENet vs naive'].min())} to "
             f"{pct(rob['ENet vs naive'].max())}.")
    L.append("- (b) leaves only five pre-COVID training quarters; (d) changes the test sample, so compare each "
             "row's models with each other rather than across rows.\n")
    L.append("## Post-hoc check: prediction intervals recalibrated on folds 3-4\n")
    L.append(f"> **POST-HOC CHECK, NOT A MAIN RESULT.** The main intervals (calibrated on all four validation folds) "
             "over-cover in the test period. After seeing that, the calibration was repeated using only folds 3-4 "
             f"(validation quarters 2021Q2-2021Q4, {n_cal34} rows), which exclude the COVID-19 quarters. No test "
             "data are used for calibration, but the choice of folds was made after the test coverage was known, so "
             "these coverages are optimistic and are reported for information only. The main intervals are "
             "unchanged.\n")
    show = ivl.copy()
    for c in show.columns:
        if "coverage" in c:
            show[c] = show[c].map(lambda x: f"{100 * x:.1f}%")
    L.append(md_table(show, ".1f"))
    (PROC / "robustness_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
