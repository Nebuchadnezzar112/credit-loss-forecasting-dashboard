"""
scenario_demo.py - demonstration of the scenario engine and capital bridge (task Part 5).

Run from the project folder:   python src/scenario_demo.py

Baseline (macro held at the start quarter) and adverse scenario for 3 banks from different countries:
  adverse = real GDP growth -3% y/y (gdp_yoy = -3, gdp_qoq = -0.75, the same annual fall spread evenly),
            unemployment +3 points above the start quarter, VIX 40, held for the whole 12-quarter horizon
            (shock_path default; the sensitivity grid needs 12 quarters).

Outputs:
  data/processed/bridge_check.csv        inputs and outputs of every bridge calculation (recheck in Excel)
  data/processed/scenario_template.csv   CSV template for official scenario uploads
  data/processed/scenario_demo.png       CLR paths per model, baseline vs adverse
  data/processed/scenario_report.md      how the engine works, results, flags, limitations
"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capital_bridge as CB  # noqa: E402
import scenario as S  # noqa: E402
from train_benchmarks import md_table  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
BANKS = {"7LTWFZYICNSX8D621K86": "DE", "2W8N8UU78PMDQKZENC08": "IT", "M312WZV08Y7LYUC71685": "SE"}
SHOCK = {"gdp_yoy": ("set", -3.0), "gdp_qoq": ("set", -0.75), "unemp": ("add", 3.0), "vix": ("set", 40.0)}
SHOCK_DURATION, HORIZON = None, 12          # None = shock held for the whole horizon
COLORS = {"rf": "#008300", "enet": "#6250d6", "enet_linear": "#e87ba4", "naive_mean4": "#eb6834"}


def bridge_rows(res):
    b, paths = res["bank"], res["clr_paths"]
    rows = []
    for _, cap in res["capital"].iterrows():
        rows.append((cap["model"], "default", cap.to_dict()))
    for _, g in res["sensitivity"][res["sensitivity"]["model"] == "rf"].iterrows():
        rows.append(("rf", "sensitivity grid", g.to_dict()))
    out = []
    for model, kind, r in rows:
        p = paths[paths["model"] == model]
        rec = {"bank": b["bank_name"], "lei": b["lei"], "country": b["country"], "start_quarter": b["start"],
               "model": model, "calculation": kind, "gross_loans_eur_m": b["gross_loans"], "cet1_eur_m": b["cet1"],
               "rwa_eur_m": b["rwa"], "tax": r["tax"], "rwa_growth": r["rwa_growth"], "horizon_q": r["horizon"],
               "add_back": r["add_back"], "pre_provision_profit": r["pre_provision_profit"]}
        rec.update({f"clr_base_q{k}_bps_ann": v for k, v in enumerate(p["baseline_bps"], start=1)})
        rec.update({f"clr_stress_q{k}_bps_ann": v for k, v in enumerate(p["scenario_bps"], start=1)})
        rec.update({"cum_clr_base": r["cumulative_clr_baseline"], "cum_clr_stress": r["cumulative_clr_stressed"],
                    "incremental_impairment_eur_m": r["incremental_impairment"], "cet1_post_eur_m": r["cet1_post"],
                    "rwa_post_eur_m": r["rwa_post"], "cet1_ratio_start": r["cet1_ratio_start"],
                    "cet1_ratio_post": r["cet1_ratio_post"], "cet1_ratio_change_pp": r["cet1_ratio_change_pp"],
                    "label": CB.LABEL})
        out.append(rec)
    return out


def plot(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, SURF = "#0b0b0b", "#6b6a64", "#e6e5e0", "#fcfcfb"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURF,
                         "axes.facecolor": SURF, "axes.titlecolor": INK})
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4.6), sharey=True)
    fig.subplots_adjust(top=0.78, bottom=0.2, wspace=0.08)
    for ax, res in zip(axes, results):
        p = res["clr_paths"]
        qs = p["target_quarter"].unique()
        x = np.arange(len(qs))
        for m in S.MODELS:
            g = p[p["model"] == m]
            ax.plot(x, g["baseline_bps"], color=COLORS[m], lw=1.2, ls=(0, (1.5, 1.5)))
            ax.plot(x, g["scenario_bps"], color=COLORS[m], lw=2, label=S.MODEL_LABELS[m])
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xticks(x[::2], qs[::2], rotation=45, fontsize=7.5)
        b = res["bank"]
        ax.set_title(f"{b['bank_name'][:34]} ({b['country']})", loc="left", fontsize=10)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].set_ylabel("Forecast CLR, annualised bps")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=4)
    fig.text(0.01, 0.98, "Conditional CLR forecasts: baseline (dotted) vs adverse scenario (solid)", fontsize=13,
             weight="bold", color=INK, va="top")
    fig.text(0.01, 0.92, "Adverse: GDP -3% y/y, unemployment +3 pts, VIX 40, held for the whole horizon. "
             "A path quarter first affects the forecast of the following quarter. Static balance sheet; models fitted "
             "on 2018Q4-2021Q4.", fontsize=8.5, color=MUTED, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    eng = S.get_engine()
    S.write_template(PROC / "scenario_template.csv", engine=eng)
    results, rows = [], []
    for lei, ctry in BANKS.items():
        s = eng.bank_info(lei)["start"]
        base = eng.baseline_path(ctry, s, HORIZON)
        adv = eng.shock_path(base, SHOCK, SHOCK_DURATION)
        res = S.run_bank_scenario(lei, base, adv, horizon=HORIZON, engine=eng)
        results.append(res)
        rows += bridge_rows(res)
    pd.DataFrame(rows).to_csv(PROC / "bridge_check.csv", index=False)
    plot(results, PROC / "scenario_demo.png")
    write_report(results, eng)
    for res in results:
        c = res["capital"]
        print(res["bank"]["bank_name"], "|", ", ".join(f"{m}: {r*100:.2f}%" for m, r in zip(c["model"], c["cet1_ratio_post"])),
              f"(start {c['cet1_ratio_start'].iloc[0]*100:.2f}%)")


def write_report(results, eng):
    pct2 = lambda x: f"{100 * x:.2f}%"
    L = ["# Scenario engine and capital impact bridge\n",
         f"Generated by `src/scenario_demo.py` on {pd.Timestamp.today():%Y-%m-%d}. Proposal Sections 3.5 "
         "(conditional mode), 3.15 (extrapolation safeguards) and 3.16 (capital bridge). Code: `src/scenario.py`, "
         "`src/capital_bridge.py`; tests: `tests/test_scenario.py`, `tests/test_capital_bridge.py`.\n",
         f"> **{CB.LABEL}.** Scenario results are conditional forecasts given an assumed macro path, produced by models "
         "fitted on 2018Q4-2021Q4; they are not predictions of what will happen and not regulatory stress-test results.\n",
         "## How the engine works\n",
         "1. **Start quarter** = the forecast origin, by default the bank's latest quarter (2025Q2). Quarters up to "
         "the start come from the observed macro data; the scenario path supplies the quarters after it (up to 12): "
         f"`{', '.join(S.PATH_VARS)}` (Brent in EUR and VIX are global and identical across countries).",
         "2. **Features** are rebuilt per target quarter with the training lag structure (`src/build_macro.py`): "
         "country macro at lags 1, 2, 4 and global at lags 1, 2 relative to the target quarter; changes and the "
         "slope are recomputed on the combined observed + path series. A path value for quarter q therefore first "
         "affects the forecast for q+1; a test checks that no feature is ever dated at or after its target quarter.",
         "3. **Static balance sheet**: NPL ratio, Stage 2 share, coverage, size, CET1 ratio and RWA density held at "
         "the start quarter; loan growth observed for the first forecast quarter (as in training), 0 afterwards. "
         "**Recursive**: each model's predicted CLR becomes its lagged CLR in the "
         "next step.",
         "4. **Models**: Random Forest (main); Elastic Net as trained; Elastic Net *linear* (same coefficients, inputs "
         "not clipped to the training 1st-99th percentiles, i.e. linear extrapolation, the Section 3.15 comparison); "
         "trailing four-quarter mean (rolled forward on itself, insensitive to the scenario).",
         "5. **Paths**: `baseline_path()` holds macro at the start-quarter values; `shock_path()` applies set/add "
         "shocks, held for the whole horizon by default or for the first N quarters (`duration=N`); paths shorter than the horizon are extended with the baseline; uploads use "
         "`scenario_template.csv` and `read_scenario_csv()` (row-level messages for missing columns, unknown "
         "countries, bad quarters, non-numeric values, duplicates, gaps, inconsistent global variables).",
         "6. **Checks**: each path and derived variable is flagged amber outside the training 1st-99th percentile "
         "and red outside the training min-max; a Mahalanobis distance (Ledoit-Wolf covariance) of each step's macro "
         "feature vector, with its percentile among the 331 training country-quarter vectors (amber > 95th "
         "percentile, red > training maximum).",
         "7. **Bridge** (`capital_bridge.py`): incremental impairment = sum over H quarters of (stressed - baseline) "
         "CLR x starting gross loans, with CLR converted from annualised bps to quarterly rates (/4/10,000); "
         "post-stress CET1 = CET1 - incremental impairment x (1 - tax) [x (1 - add-back)] [+ pre-provision profit x "
         "(1 - tax)]; ratio = post-stress CET1 / (RWA x (1 + RWA growth)). Defaults: tax 25%, RWA growth 0%, H 4, "
         "add-back 0, profit 0. Sensitivity grid: tax {0, 15, 25, 30%} x RWA growth {0, 5, 10%} x H {4, 8, 12}. "
         "Checked against the Section 3.16 worked example (400 incremental impairment; 14.25% / 14.00% / 12.95%).",
         "8. **Dashboard entry point**: `run_bank_scenario(lei, baseline_path, scenario_path)` returns the CLR paths "
         "per model, range flags, Mahalanobis scores, the bridge per model and the sensitivity grid.\n",
         "## Demonstration\n",
         "Adverse scenario: GDP growth -3% y/y (entered as `gdp_yoy` = -3, `gdp_qoq` = -0.75), unemployment +3 "
         "points above the start quarter, VIX 40, held for the whole 12-quarter horizon "
         "(2025Q3-2028Q2; the `shock_path()` default). Baseline: macro held at 2025Q2 values. Banks from three countries "
         "(Sweden outside the euro area).\n",
         "![demo](scenario_demo.png)\n"]
    summ = []
    for res in results:
        b, p, c = res["bank"], res["clr_paths"], res["capital"].set_index("model")
        for m in S.MODELS:
            g = p[p["model"] == m].head(4)
            summ.append({"bank": f"{b['bank_name'][:30]} ({b['country']})", "model": S.MODEL_LABELS[m],
                         "baseline CLR, mean q1-4": g["baseline_bps"].mean(), "adverse CLR, mean q1-4": g["scenario_bps"].mean(),
                         "peak adverse CLR": p[p["model"] == m]["scenario_bps"].max(),
                         "incremental impairment (EUR m, H=4)": c.loc[m, "incremental_impairment"],
                         "CET1 ratio start": pct2(c.loc[m, "cet1_ratio_start"]),
                         "CET1 ratio post (25% tax)": pct2(c.loc[m, "cet1_ratio_post"]),
                         "change (pp)": c.loc[m, "cet1_ratio_change_pp"]})
    L.append("CLR in annualised bps; capital in EUR m; H = 4 quarters, tax 25%, RWA growth 0%.\n")
    L.append(md_table(pd.DataFrame(summ), ".2f"))
    L.append("")
    r0 = results[0]
    sg = r0["sensitivity"][r0["sensitivity"]["model"] == "rf"]
    piv = sg.pivot_table(index=["horizon", "rwa_growth"], columns="tax", values="cet1_ratio_post").reset_index()
    piv.columns = ["H (quarters)", "RWA growth"] + [f"tax {int(t * 100)}%" for t in piv.columns[2:]]
    for col in piv.columns[2:]:
        piv[col] = piv[col].map(pct2)
    piv["RWA growth"] = piv["RWA growth"].map(lambda x: f"{x:.0%}")
    L.append(f"Sensitivity grid, Random Forest, {r0['bank']['bank_name']} (post-stress CET1 ratio; start "
             f"{pct2(r0['capital']['cet1_ratio_start'].iloc[0])}):\n")
    L.append(md_table(piv))
    L.append("\nAll inputs and outputs, per quarter, are in `bridge_check.csv` (one row per bank x model at the default "
             "settings, plus the full Random Forest grid). To recheck a row in Excel: cum_clr = SUM(clr_q1..clr_qH)/4/10000; "
             "incremental impairment = (cum_clr_stress - cum_clr_base) x gross_loans; CET1 post = CET1 - incremental x "
             "(1 - tax); ratio = CET1 post / (RWA x (1 + RWA growth)).\n")

    L.append("## Flags raised\n")
    fl = []
    for res in results:
        f = res["range_flags"]
        shock_q = sorted(f["quarter"].unique(), key=S.qnum)[:4]
        for v, g in f[f["flag"].isin(["amber", "red"])].groupby("variable"):
            fl.append({"bank country": res["bank"]["country"], "variable": v, "derived": bool(g["derived"].iloc[0]),
                       "red quarters": int((g["flag"] == "red").sum()), "amber quarters": int((g["flag"] == "amber").sum()),
                       "in first 4 quarters": int(g["quarter"].isin(shock_q).sum()),
                       "value range": f"{g['value'].min():.2f} to {g['value'].max():.2f}",
                       "training p01-p99": f"{g['train_p01'].iloc[0]:.2f} to {g['train_p99'].iloc[0]:.2f}",
                       "training min-max": f"{g['train_min'].iloc[0]:.2f} to {g['train_max'].iloc[0]:.2f}"})
    L.append("Range flags in the adverse path (12 quarters):\n")
    L.append(md_table(pd.DataFrame(fl)))
    mh = pd.concat([r["mahalanobis"].assign(country=r["bank"]["country"]) for r in results])
    mhs = mh.groupby(["country", "path"]).agg(steps=("mahalanobis", "size"), max_distance=("mahalanobis", "max"),
                                              max_percentile=("train_percentile", "max"),
                                              red_steps=("flag", lambda x: int((x == "red").sum())),
                                              amber_steps=("flag", lambda x: int((x == "amber").sum()))).reset_index()
    L.append(f"\nMahalanobis plausibility (training distances: 95th percentile {eng._mh_p95:.2f}, maximum "
             f"{eng._mh_max:.2f}):\n")
    L.append(md_table(mhs, ".2f"))
    L.append("\n**Reading the flags.** VIX 40 is red (above the training maximum of "
             f"{eng.ranges.loc['vix', 'max']:.1f}); the unemployment change is amber in the first year of the shock (it returns to 0 once the higher "
             "level has been held for four quarters). The short rate and some rate changes are amber or red even "
             "in the baseline: the 2025 rate level lies outside the 2018-2021 training range. For the same reason the "
             "Mahalanobis score of the *baseline* is already at or above the training maximum for the first quarters, "
             "so every forecast from the current starting point is an extrapolation, not only the stressed ones.\n")

    L.append("## What the demonstration shows\n")
    rf_inc = {r["bank"]["country"]: r["capital"].set_index("model").loc["rf", "cet1_ratio_change_pp"] for r in results}
    en_inc = {r["bank"]["country"]: r["capital"].set_index("model").loc["enet", "incremental_impairment"] for r in results}
    L.append(f"- **Random Forest** raises the forecast CLR in the shock quarters and the CET1 ratio falls modestly "
             f"({', '.join(f'{k} {v:+.2f} pp' for k, v in rf_inc.items())} at H = 4). The response is capped: VIX 40 is "
             "treated like the training maximum and the trees cannot extrapolate.")
    n_neg = sum(v < 0 for v in en_inc.values())
    which = "all three banks" if n_neg == len(en_inc) else f"{n_neg} of {len(en_inc)} banks"
    L.append(f"- **Elastic Net** gives a *lower* adverse than baseline CLR for {which} (incremental impairment "
             f"{', '.join(f'{k} {v:,.0f}' for k, v in en_inc.items())} EUR m): its GDP and unemployment coefficients have "
             "implausible signs and its two VIX lags largely cancel (see `shap_report.md` and `model_report.md`). This "
             "is reported, not corrected; it is a reason to treat the linear model as a cross-check only.")
    L.append("- **Elastic Net, linear** (no clipping) produces much higher baseline forecasts because the 2025 rate "
             "and inflation inputs lie beyond the training range: linear extrapolation without the guard rails.")
    L.append("- **Trailing mean** ignores the scenario by construction (zero incremental impairment).")
    L.append("- The shock is held for the whole horizon (the `shock_path()` default). With `duration=N` the path "
             "reverts to the baseline after N quarters; the year-on-year unemployment change then turns negative and "
             "forecasts dip below baseline for a year, which is why holding the shock is the default.\n")
    L.append("## Limitations\n")
    L.append("- **Static balance sheet**: loans, RWA and bank ratios do not react to the scenario (EBA stress-test "
             "convention); RWA growth is only a sensitivity input.")
    L.append("- **No extrapolation by tree models**: beyond the training range (2018Q4-2021Q4) the Random Forest "
             "response is flat, and both saved models clip inputs at the training 1st/99th percentiles, so severe "
             "scenarios are likely understated. The amber/red flags and the linear Elastic Net show where this bites.")
    L.append("- **Regime shift**: the current macro environment (2025 rates and inflation) is itself outside the "
             "training distribution, so baseline forecasts are extrapolations too.")
    L.append("- **Timing**: with lagged predictors, a shock affects forecasts from the following quarter; there is no "
             "contemporaneous macro effect.")
    L.append("- **Illustrative capital estimates only**: tax shield, add-backs, profit, RWA migration and "
             "regulatory filters are simplified (Section 3.16); results are sensitivity estimates, not capital "
             "assessments.")
    L.append("- **Country mapping**: banks receive their head-office country path, although large groups lend abroad.")
    (PROC / "scenario_report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
