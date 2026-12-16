"""Tab 3 - Official Scenario Upload: template, validation, baseline / adverse / severe adverse comparison."""

import altair as alt
import pandas as pd
import streamlit as st

import core as C
import scenario as S


def render(ctx):
    eng = C.engine()
    lei, h, model = ctx["lei"], ctx["horizon"], ctx["model"]
    info = eng.bank_info(lei)
    country, start = info["country"], info["start"]
    st.markdown("Upload an official scenario file with up to three scenarios (**baseline**, **adverse**, **severe "
                f"adverse**). Paths must start in **{S.qstr(info['start_qn'] + 1)}** (the quarter after the start "
                f"quarter {start}); one row per scenario x country x quarter; columns: `{', '.join(S.TEMPLATE_COLUMNS)}`.")
    st.download_button("Download the CSV template (pre-filled with baseline values for every country)",
                       data=C.template_bytes(start), file_name="scenario_template.csv", mime="text/csv")
    up = st.file_uploader("Upload scenario file (CSV or Excel)", type=["csv", "xlsx"], key="upload")
    if up is None:
        st.info("No file uploaded yet.")
        return
    clean, errors, warnings = C.parse_upload(up.name, up.getvalue())
    if errors:
        st.error(f"**The file was rejected ({len(errors)} problem(s)).** Fix these and upload again:")
        st.markdown("\n".join(f"- {e}" for e in errors))
        return
    for w in warnings[:10]:
        st.warning(w)
    st.success(f"File accepted: {len(clean)} rows, scenarios: {', '.join(sorted(clean['scenario'].unique()))}.")
    mine = clean[clean["country"] == country]
    if mine.empty:
        st.warning(f"The file has no rows for {country}, the country of the selected bank.")
        return
    if "baseline" in set(mine["scenario"]):
        base = mine[mine["scenario"] == "baseline"][S.TEMPLATE_COLUMNS]
        base_src = "uploaded baseline"
    else:
        base = C.baseline_path(country, start, h)
        base_src = "engine baseline (macro held at the start quarter); the file has no baseline rows"
    st.caption(f"Baseline used: {base_src}.")

    results = {}
    for name in ("adverse", "severe adverse"):
        sc = mine[mine["scenario"] == name][S.TEMPLATE_COLUMNS]
        if sc.empty:
            continue
        try:
            results[name] = C.run_scenario(lei, base, sc, h)
        except ValueError as e:
            st.error(f"{name.capitalize()} could not be run: {e}")
    if not results:
        st.warning("No adverse or severe adverse rows for this country; nothing to compare.")
        return

    first = next(iter(results.values()))["clr_paths"]
    long = [first[["target_quarter", "model", "model_label", "baseline_bps"]].rename(columns={"baseline_bps": "bps"})
            .assign(scenario="baseline")]
    for name, r in results.items():
        long.append(r["clr_paths"][["target_quarter", "model", "model_label", "scenario_bps"]]
                    .rename(columns={"scenario_bps": "bps"}).assign(scenario=name))
    long = pd.concat(long, ignore_index=True)

    sel = long[long["model"] == model]
    side = sel.pivot(index="target_quarter", columns="scenario", values="bps")
    side = side.loc[sorted(side.index, key=S.qnum), [c for c in ("baseline", "adverse", "severe adverse") if c in side]]
    st.subheader(f"{C.MODEL_LABELS[model]}: CLR by scenario (annualised bps)")
    c1, c2 = st.columns([1, 1.4])
    c1.dataframe(side.style.format("{:.1f}"), width="stretch")
    chart = alt.Chart(sel).mark_line(point=True, strokeWidth=2.5).encode(
        x=C.quarter_axis("target_quarter", "Target quarter", C.quarter_domain(sel["target_quarter"])),
        y=alt.Y("bps:Q", title="Forecast CLR, annualised bps"),
        strokeDash=alt.StrokeDash("scenario:N", title="Scenario",
                                  scale=alt.Scale(domain=["baseline", "adverse", "severe adverse"],
                                                  range=[[4, 3], [8, 2], [1, 0]])),
        color=alt.value(C.MODEL_COLORS[model]),
        tooltip=["scenario", "target_quarter", alt.Tooltip("bps:Q", format=".1f")]).properties(height=320)
    c2.altair_chart(chart, width="stretch", theme="streamlit")
    st.caption("Line style distinguishes the scenarios; colour identifies the model (as in every tab).")

    cap = []
    for name, r in results.items():
        if r["capital"] is not None and len(r["capital"]):
            row = r["capital"].set_index("model").loc[model] if model in set(r["capital"]["model"]) else None
            if row is not None:
                cap.append({"scenario": name, "incremental impairment (EUR m)": row["incremental_impairment"],
                            "CET1 ratio start": row["cet1_ratio_start"] * 100, "CET1 ratio post-stress": row["cet1_ratio_post"] * 100,
                            "horizon (quarters)": row["horizon"]})
        n_red = int((r["range_flags"]["flag"] == "red").sum())
        if n_red:
            st.error(f"🔴 {name.capitalize()}: {n_red} red range flag(s) - extrapolation beyond the training data; "
                     "results are indicative only.")
    if cap:
        st.subheader("Capital impact (tax 25%, RWA growth 0%)")
        st.dataframe(pd.DataFrame(cap).style.format({"incremental impairment (EUR m)": "{:,.0f}",
                                                     "CET1 ratio start": "{:.2f}%", "CET1 ratio post-stress": "{:.2f}%"}),
                     hide_index=True, width="stretch")
        st.caption(f"⚠️ {C.CB.LABEL}.")
    out = long.assign(bank=info["bank_name"], lei=lei, country=country, start_quarter=start, label=C.CB.LABEL)
    st.download_button("Download results (CSV, all models and scenarios)", data=out.to_csv(index=False).encode(),
                       file_name=f"scenario_results_{lei}.csv", mime="text/csv")
