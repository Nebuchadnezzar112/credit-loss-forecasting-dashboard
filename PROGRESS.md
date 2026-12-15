# Progress: Credit Loss Rate capstone

Last updated: 2026-11-24 (end of day). Proposal: `docs/CreditLoss_Project_Proposal_Revised_MAY26-MAIDS-0873U.pdf`.

## Pipeline (run in this order from the project folder)

| Step | Command | Time | Main outputs |
|---|---|---|---|
| 1. Download raw data | `python pull_data.py` | ~10 min | `data/raw/`, `data/catalogue.xlsx`, `data/pull_log.txt` |
| 2. Bank panel + CLR | `python src/build_panel.py` | ~20 s | `data/processed/bank_panel.csv`, `feasibility_report.md`, `reconciliation.png` |
| 3. Features + modelling dataset | `python src/build_macro.py` | ~5 s | `model_dataset.csv`, `features_default.txt`, `feature_groups.csv`, `macro_report.md` |
| 4. EDA charts | `python src/eda.py` | ~10 s | `data/processed/eda/*.png` |
| 5. Benchmarks | `python src/train_benchmarks.py` | ~1 min | `benchmark_report.md`, `predictions_benchmarks.csv`, `models/benchmarks/` |
| 6. ML models | `python src/train_ml.py` | ~11 min | `model_report.md`, `predictions_models.csv`, `models/ml/` |
| 7. SHAP | `python src/shap_analysis.py` | ~1 min | `shap_report.md`, `data/processed/shap/`, `models/ml/shap/` |
| 8. Robustness | `python src/robustness.py` | ~1 min | `robustness_report.md` |
| 9. Scenario + bridge demo | `python src/scenario_demo.py` | ~20 s | `scenario_report.md`, `bridge_check.csv`, `scenario_demo.png`, `scenario_template.csv` |
| Dashboard | `streamlit run app/app.py` | ~10 s to open | http://localhost:8501 (see README.md) |
| Tests | `python -m pytest tests` | ~1 min | 39 tests: validation/leakage, capital bridge, scenario engine, dashboard smoke tests |

Environment: the project `.venv` is empty; scripts were run with the system Python 3.15, which has the packages
in `requirements.txt` (`xlrd` added for the EIA file). `data/raw/eba/` (1.8 GB) is not in git: re-create it with
`python pull_data.py`.

## Done

1. **Data pull** (`pull_data.py`). ECB (cost of risk, Euribor, 10-year yields, FX, HICP), Eurostat (GDP,
   unemployment, HICP, 3-month rates) and EBA Transparency Exercise 2019-2025 (all releases, 57 files).
   Fixes: FRED is blocked on this network, so Brent/US 10-year/VIX come from the original publishers
   (EIA, US Treasury, Cboe) into the same files; EBA 2024 links had a trailing space; Eurostat and the old ECB
   `ICP` HICP stop at 2025-12, so the new ECB `HICP` dataflow (ECOICOP v2) was added
   (`python pull_data.py --only ecb_hicp_inflation_by_country` re-pulls just that series).
2. **Bank panel and CLR** (`src/build_panel.py`). 3,371 bank-quarters, 164 banks, 28 countries, 2018Q3-2025Q2.
   CLR = quarterly impairment flow / previous-quarter gross loans at amortised cost; 2,755 usable CLRs.
3. **Feasibility gate (Section 3.3)**: 97 banks with >= 12 consecutive usable quarters (>= 80 required), 21
   countries with >= 2 such banks (>= 15), worst core-variable missingness 10.9% (< 20%), impairment item
   identifiable 91.6%, YTD differencing reconcilable 98.5%. **Fails** the reconciliation criterion: correlation
   with ECB SUP country cost of risk 0.71 (> 0.8 required); 0.87 at SSM-wide level on a trailing-4-quarter basis.
   Explained by sample differences (see `feasibility_report.md`). **To discuss with the supervisor.**
4. **Modelling dataset** (`src/build_macro.py`). One row per bank and forecast origin t, target = CLR(t+1).
   30 default features: 17 country macro (lags 1/2/4 relative to the target quarter), 4 global (Brent in EUR,
   VIX; lags 1/2), 9 bank controls. Splits by target quarter: train 1,349 rows (2018Q4-2021Q4), test 1,207
   (2022-2024), holdout 199 (2025Q1-Q2). 331 distinct country-quarter macro cells in training.
   Variance decomposition: country-quarter means explain 51% of target variance (61% winsorised; inflated by
   single-bank cells), quarter means alone 8-10%; ICC 0.35-0.48, effective training n about 550-650.
5. **Benchmarks** (`src/train_benchmarks.py`) and **ML models** (`src/train_ml.py`), all tuned on the four
   expanding-window folds of Table 8, test used once, scored on the same common sample (`eval_common`).

6. **SHAP (Section 3.14)** (`src/shap_analysis.py`) for Random Forest (main) and XGBoost: family importance,
   stability, dependence plots, interventional vs tree-path SHAP, Elastic Net cross-check, 3 waterfalls. SHAP
   values for every row (incl. latest origins without a target), design matrices and the RF explainer saved in
   `models/ml/shap/` for the dashboard (`metadata.json` explains how to load them).
7. **Robustness (Section 3.12)** (`src/robustness.py`): COVID indicator, training without 2020-2021, rates as
   changes, dropping DE / ES / IT; plus a clearly labelled post-hoc interval check (folds 3-4 only).

8. **Scenario engine** (`src/scenario.py`, Sections 3.5/3.15): recursive conditional forecasts up to 12 quarters
   for a bank and a macro path (same lag structure as training, static balance sheet, predicted CLR fed back);
   Random Forest, Elastic Net, Elastic Net without input clipping (linear extrapolation), trailing mean; amber/red
   range flags and a Mahalanobis plausibility score; baseline/shock path helpers; upload template + validator.
9. **Capital bridge** (`src/capital_bridge.py`, Section 3.16): pure Python, validated inputs, 36-cell sensitivity
   grid, every output labelled "Illustrative sensitivity estimate - not a regulatory capital assessment".
   `scenario.run_bank_scenario()` connects the two and is the dashboard entry point. `shock_path()` now holds a
   shock for the whole horizon by default (`duration=N` reverts to baseline after N quarters).
10. **Streamlit dashboard** (`app/app.py`, `app/core.py`, `app/views/`; Sections 3.17-3.18): sidebar (searchable
    bank, model, horizon), permanent banner, standing extrapolation note, five tabs (forecast with 80/90%
    intervals and benchmarks; scenario builder with presets, shock duration, flags, Mahalanobis, RF beside
    clipped/unclipped Elastic Net; official upload with template and row-level validation; SHAP importance and
    waterfalls for bank-quarter or scenario forecasts; capital impact with thresholds, alerts and sensitivity grid,
    illustrative label beside every capital figure). Errors are caught and shown as friendly messages. Smoke
    tests with Streamlit AppTest for 4 banks (incl. short history and no-CLR banks), model switches and uploads.

## Key results (test 2022Q1-2024Q4, 1,151 rows, RMSE in annualised bps)

| Model | RMSE | R2 | Note |
|---|---|---|---|
| Naive: CLR(t) | 55.9 | -0.43 | |
| Naive: trailing 4-quarter mean | 44.5 | 0.10 | strongest benchmark |
| Panel ARDL, bank FE | 61.5 | -0.73 | breaks down under the 2022-24 regime shift |
| Pooled ARDL | 45.8 | 0.04 | |
| Elastic Net | 44.4 | 0.10 | |
| **Random Forest** | **40.0** | **0.27** | best |
| XGBoost | 41.1 | 0.23 | |

- **Section 3.12 rule passed** by Random Forest and XGBoost: RMSE 33-35% below the panel ARDL and 7.5-10% below
  Elastic Net, Diebold-Mariano p <= 0.008, better in all 3 years and in 11-13 of 13 countries.
- **But against the trailing-mean naive benchmark** the gain (7.7-10%) is not significant (DM p = 0.20 / 0.33),
  holds in 2 of 3 years and 5 of 13 countries, and disappears in the 2025 holdout (34.0 vs 33.2).
- Regime shift: about half of the test rows have inflation or short rates above the training maximum; Brent in
  EUR is above it in every test row. The ARDL extrapolates badly (rate terms; 2025 rate cuts read as stress);
  tree models cannot extrapolate at all (Section 3.15 caveat).
- Conformal intervals over-cover (90-97% for nominal 80/90%): calibrated on COVID-dominated validation folds.
- Elastic Net's largest coefficients are bank-level (NPL ratio, lagged CLR, country) rather than macro.

**SHAP (test period; predictive associations, not causal effects)**
- Random Forest attribution: bank-specific 76% (persistence 48%, asset quality 23%), global 10.5% (mostly VIX),
  country macro 9.6%, country identifier 3.7%, so **about 20% macro vs 80% bank-level**. XGBoost: 39% macro
  (country macro 27%) vs 61% bank-level, with more weight on country effects.
- Family rankings are stable: Spearman rho between folds and test 0.77-0.92 (RF; mean 0.88), XGB mean 0.84.
- Interventional and tree-path SHAP give identical RF family rankings (rho 1.00).
- Cross-check: family-share rho RF vs Elastic Net 0.74, XGB vs Elastic Net 0.90, RF vs XGB 0.91.
- Top macro features (RF): VIX lag 1 (forecast jumps when VIX > ~25; flat otherwise), VIX lag 2 (negative,
  lags split the attribution: read the family), change in short rate (negative, against the prior: COVID-era
  rate cuts coincided with rising provisions, same pattern as the ARDL failure), 10-year yield (positive, as
  expected).

**Robustness (Random Forest vs trailing mean)**: RF better in all 6 checks (skill +8.7% to +11.0%, RF also beats
Elastic Net in all) but DM never significant (p 0.18-0.26). The conclusion of the main results holds:
clear gain over linear models, modest and not statistically established gain over persistence.
Post-hoc interval check (folds 3-4): narrower intervals, coverage 86-89% (80%) and 94-95% (90%), still
over-covering; main intervals unchanged.

**Scenario demo** (adverse: GDP -3% y/y, unemployment +3 pts, VIX 40 for 4 quarters; start 2025Q2; H = 4,
tax 25%): Random Forest CET1 ratio impact -0.14 pp (Deutsche Bank), -0.18 pp (Intesa), -0.17 pp (Swedbank);
incremental impairment EUR 638 m / 725 m / 181 m. Elastic Net gives a *lower* adverse CLR for all three banks
(implausible GDP/unemployment signs, offsetting VIX lags) - reported, not corrected. Flags: VIX 40 red,
unemployment change amber; the 2025 baseline itself is outside the training distribution (short rate amber,
Mahalanobis at/above the training maximum), so all current forecasts are extrapolations. Bridge verified against
the Section 3.16 worked example (400; 14.25% / 14.00% / 12.95%).

**Scenario response is driven by VIX.** For the Random Forest, a mild adverse path (VIX 30, unemployment +1 pt)
and the severe one (VIX 40, GDP -3%, unemployment +3 pts) give almost the same capital impact for Intesa
(EUR 718 m vs 725 m incremental impairment): the forecast jumps once VIX exceeds about 25, VIX is capped at its
training maximum (34.5), and GDP/unemployment add little. Worth stating in the thesis as a limitation of the main
model as a stress tool (RQ4).

## Decisions made

- Item codes per release confirmed with the user: impairment `XX20324` (amortised-cost-only `XX20326` as a
  sensitivity), gross loans at amortised cost = Stage 1+2+3 of `XX21019`, Stage 2 from `XX21019`, NPL from the
  NPE template (`XX20603`, Perf_Status 2, covers AC + FV), accumulated impairment `XX21029`, CET1 `XX20102`,
  RWA `XX20138`, total assets `XX21010`.
- YTD differencing on each bank's fiscal calendar (`n_quarters`); CLR missing (flagged) when the previous quarter
  is missing or gross loans move > 20% q/q; negative CLRs kept.
- Excluded: EBA "All other banks" aggregate; zero-staging national-GAAP reporters (HASPA, S-Finanzgruppe,
  State Street Germany) have no CLR. UK banks kept until they leave (2020Q2).
- Features: real short rate and US 10-year yield kept in the file but not in the default list; short rate and
  10-year yield both kept (correlation 0.51 in training, 0.84 overall: group as `interest_rates` in SHAP);
  `slope_L1` dropped only in the OLS ARDL (exact linear combination).
- Norway, Iceland and Liechtenstein macro gaps deliberately **not** filled (limitation; imputed within folds).
- Preprocessing inside every training fold: medians by country then overall, missingness indicators, 1/99
  winsorisation of features and target. XGBoost early stopping on the last 2 quarters of the training window.
- Holdout 2025 predicted with the models fitted on 2018Q4-2021Q4 (no refit).

## Open issues / for the supervisor

- Reconciliation criterion (0.71 vs 0.8): accept with explanation, or use the SSM-wide comparison (0.87).
- Whether to add the trailing-mean naive benchmark to the Section 3.12 rule.
- Panel ARDL: implausible within-bank unemployment sign; bank effects biased by COVID-era estimation.
- No business-model breakdown possible (no code in the EBA files).

- RQ1 answer will be modest: macro families carry about 20% (RF) to 39% (XGB) of attribution; some macro
  associations (short-rate change) run against economic priors because of the COVID-dominated training window.

## Status at end of 2026-11-24

- All build steps 1-9 and the dashboard are done and committed; 39 tests pass (`python -m pytest tests`).
- Dashboard: works (AppTest smoke tests for 4 banks, valid/broken uploads); the server is **stopped**. Restart with
  `streamlit run app/app.py` and open http://localhost:8501 (serves on localhost only, `.streamlit/config.toml`).
  It was not visually checked in a browser in this session; do that before taking thesis screenshots. The
  machine ran low on memory while it was running, so close other heavy programs first.
- Known open items: reconciliation criterion (0.71 vs 0.8) to agree with the supervisor; intervals over-cover;
  Random Forest scenario response dominated by VIX; Elastic Net has implausible GDP/unemployment signs.

## Next steps

1. **First-release macro check (Section 3.6, robustness item iv).** Compare test RMSE of Random Forest and Elastic
   Net using first-release (real-time) GDP and unemployment instead of the latest vintage, for countries where both
   exist. Source vintages from the OECD Original Release Data and Revisions Database (MEI vintages) and/or the ECB
   Real-Time Database; add a pull step to `pull_data.py`, build vintage-consistent lag features (value as known at
   each forecast origin), re-score the saved models (no retraining needed for a pure input-vintage check, or retrain
   once as a sensitivity), and add a section to `robustness_report.md`. If vintages cannot be downloaded in time,
   document it as a limitation and future work.
2. **Packaging.**
   - Pin versions in `requirements.txt` (`pip freeze` of the working environment, Python 3.15) and recreate the
     empty `.venv` from it to confirm a clean install works; add `pypdf`/`pyarrow`/`altair` if needed.
   - Fresh-clone test: clone the repo to a new folder, install, run `python -m pytest tests` and
     `streamlit run app/app.py` (the 1.8 GB `data/raw/eba/` is not needed to run the dashboard).
   - Tidy the repo: README sections for reproduction and data sources/licences; remove task files from `docs/`
     or move them to `docs/tasks/`; consider a release tag (e.g. `v1.0-submission`) and a zip of the repository
     without `data/raw/eba/` for submission.
3. **Final report** (thesis chapters 4-5 and appendices). Draw on `feasibility_report.md`, `macro_report.md`,
   `benchmark_report.md`, `model_report.md`, `shap_report.md`, `robustness_report.md`, `scenario_report.md` and
   their charts. Structure by research question: RQ1 (macro vs bank-level attribution, ~20-39% macro), RQ2 (trees
   beat linear models clearly, beat persistence modestly and not significantly), RQ3 (regime shift, stability of
   SHAP rankings), RQ4 (scenario and capital responses, VIX dominance, extrapolation flags). Include limitations
   (COVID-dominated training window, regime shift, latest-vintage macro, static balance sheet, illustrative
   capital estimates), dashboard screenshots, and the feasibility-gate outcome agreed with the supervisor.
4. Optional if time remains: other robustness items (target variants: zero floor, alternative denominator;
   exposure-weighted macro; 2014-2018 semi-annual extension) - otherwise list as future work.
