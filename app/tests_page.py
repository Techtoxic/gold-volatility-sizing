"""About page: what the app does, how the models were tested, and what the two tests found.

Every result number comes from app/data/test_summary.json, which `build-app-data` copies from the result files.
The worked example in "How it works" is computed live from the sidebar settings.
"""

import altair as alt
import pandas as pd
import streamlit as st

from common import (ARM_NAMES, COLOURS, MODEL_NAMES, PERIOD_TEXT, decision, disclaimer, hero, load_summary, p_text,
                    step, tile, trade_settings)

s = trade_settings()
hero("XAU/USD · next-hour volatility · position sizing",
     "Safer lot sizes for gold, from a volatility forecast",
     "Every hour a model forecasts how far gold is likely to move in the next hour. The lot is sized so that a "
     "stop that far away loses a fixed share of the account. Calm hours allow a bigger lot; busy hours, such as "
     "a US jobs report, get a smaller one or a skip. It does not predict direction.",
     [("Tested on 2024, run once", "gold"), ("Re-tested on 2025-26", "gold"), ("HAR-X sizes the lots", "muted")])
disclaimer()

summary = load_summary()
if not summary:
    st.error("Test results not found (app/data/test_summary.json). Run build-app-data.")
    st.stop()
a, b = summary
forecast_arms = ("har", "harx", "best_ml_lgbm")


def span(values, fmt=".1%"):
    lo, hi = min(values), max(values)
    return f"{lo:{fmt}}" if f"{lo:{fmt}}" == f"{hi:{fmt}}" else f"{lo:{fmt}}-{hi:{fmt}}"


st.subheader("The results in four numbers")
c = st.columns(4)
tile(c[0], "Fixed lot, 2025-26", f"{b['exceedance']['fixed']:.1%}",
     f"of hours lost more than 1% on the wrong side ({a['exceedance']['fixed']:.1%} in 2024)")
tile(c[1], "Sized by forecast, 2025-26", span([b["exceedance"][k] for k in forecast_arms]),
     f"of hours lost more than 1% ({span([a['exceedance'][k] for k in forecast_arms])} in 2024)")
worst_p = max(t["criterion"][m]["p_holm_vs_har"] for t in summary for m in t["criterion"])
tile(c[2], "Machine learning vs HAR", "Better",
     f"in both tests (largest Holm-adjusted {p_text(worst_p)}); its edge over HAR-X held only in 2024")
small = [b["small_account_skip_share"][k] for k in forecast_arms]
tile(c[3], f"${b['small_account_usd']:,} account", span(small, ".0%"),
     "of 2025-26 hours: even 0.01 lot risked more than 1%, so skip")

st.write("")
st.subheader("How it works")
example_move = 10.0
ex = decision(s, example_move)
c = st.columns(3)
step(c[0], 1, "Forecast the move", f"A model forecasts F, the typical dollar move of the next hour. "
     f"Example: F = ${example_move:,.0f}.")
step(c[1], 2, "Place the stop", f"Stop = k x F = {s['k']:g} x ${example_move:,.0f} = ${ex['stop_usd']:,.2f} "
     "from the entry.")
step(c[2], 3, "Size the lot", f"Lots = {s['risk_pct']:g}% of ${s['balance']:,.0f} / (stop x {s['contract']:g} oz), "
     f"rounded down: {ex['message'].lower()}.")
st.caption("The example uses your settings in the sidebar.")

st.write("")
st.subheader("How the models were tested")
c = st.columns(2)
for col, t in zip(c, summary):
    with col.container(border=True):
        st.markdown(PERIOD_TEXT[t["label"]])
        st.markdown(f'<span class="pill pill-muted">{t["hours"]:,} trading hours</span>'
                    f'<span class="pill pill-news">{t["news_hours"]} with a US release</span>',
                    unsafe_allow_html=True)
st.caption("Forecasts are made at the end of each hour for the next one, using only data available then. "
           "Six forecasting models are compared (seasonal average, HAR, HAR-X, GARCH, LightGBM, LSTM); lots "
           "sized by HAR, HAR-X and LightGBM are compared with a fixed lot and a monthly fixed lot.")

st.write("")
st.subheader("What the tests found")
safety, accuracy, accounts = st.tabs(["1 · Does it keep losses near 1%?", "2 · Did machine learning help?",
                                      "3 · Small accounts"])

with safety:
    st.markdown("Share of hours where a trader **on the wrong side** would have lost **more than 1%** of the "
                "account. Lower is safer.")
    rows = [{"test": t["label"], "method": ARM_NAMES[k], "share": v}
            for t in summary for k, v in t["exceedance"].items()]
    order = [ARM_NAMES[k] for k in ("fixed", "monthly", "har", "harx", "best_ml_lgbm")]
    base = alt.Chart().encode(
        x=alt.X("share:Q", title="Hours losing more than 1% if wrong", axis=alt.Axis(format="%", grid=False)),
        y=alt.Y("method:N", sort=order, title=None),
        tooltip=[alt.Tooltip("test:N"), alt.Tooltip("method:N"), alt.Tooltip("share:Q", format=".1%")])
    bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
        color=alt.Color("method:N", sort=order, legend=None,
                        scale=alt.Scale(domain=order, range=[COLOURS[m] for m in order])))
    labels = base.mark_text(align="left", dx=5, color="#c9c7c0").encode(text=alt.Text("share:Q", format=".1%"))
    chart = alt.layer(bars, labels, data=pd.DataFrame(rows)).properties(height=150, width=520).facet(
        row=alt.Row("test:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=14,
                                                            labelFontWeight="bold")))
    st.altair_chart(chart.configure_view(stroke=None), use_container_width=False)
    st.success(
        f"**Yes.** A fixed lot sized on the previous year exceeded 1% in {a['exceedance']['fixed']:.1%} of hours "
        f"in 2024 and {b['exceedance']['fixed']:.1%} in 2025-26, when gold became far more volatile. Lots sized "
        f"by a forecast stayed near 5% in both tests ({span([a['exceedance'][k] for k in forecast_arms])} and "
        f"{span([b['exceedance'][k] for k in forecast_arms])}).")
    st.caption("Monthly fixed lot = a fixed lot recalibrated each month on the previous month.")

with accuracy:
    st.markdown("Forecast error (QLIKE; **lower is better**). HAR is the standard simple model; HAR-X is HAR plus "
                "the calendar of US releases. The rule, fixed before the test: machine learning adds value only "
                "if it beats HAR with a significant test (Holm-adjusted p below 0.05).")
    table = pd.DataFrame({t["label"]: {MODEL_NAMES[m]: v for m, v in t["qlike"].items()} for t in summary})
    table = table.loc[["LightGBM", "LSTM", "HAR-X", "HAR", "GARCH", "Seasonal average"]]
    st.dataframe(table.style.format("{:.4f}").highlight_min(axis=0, color="rgba(29,158,117,.35)"),
                 use_container_width=False)
    for t in summary:
        parts = []
        for m, crit in t["criterion"].items():
            better = ("beat HAR-X" if crit["p_one_sided_vs_harx"] < 0.05
                      else "did **not** significantly beat HAR-X")
            parts.append(f"{MODEL_NAMES[m]} beat HAR ({crit['verdict']}, {p_text(crit['p_holm_vs_har'])}) and "
                         f"{better} ({p_text(crit['p_one_sided_vs_harx'])})")
        st.markdown(f"- **{t['label']}:** " + "; ".join(parts) + ".")
    st.info("So machine learning beat the standard model in both tests, but its edge over a simple model that "
            "knows the release calendar held in 2024 and not in 2025-26. That is why the app sizes lots with "
            "**HAR-X** and shows LightGBM beside it (a choice made after seeing the 2025-26 results).")

with accounts:
    for t in summary:
        skip = [t["small_account_skip_share"][k] for k in forecast_arms]
        st.markdown(f"- **{t['label']}:** with ${t['small_account_usd']:,} and a 0.01-lot minimum, even the "
                    f"smallest lot risked more than 1% in **{span(skip)}** of hours, so the honest answer was "
                    "\"skip\".")
    st.caption("Gold's dollar moves grew with its price, so the same account can trade fewer hours at 1% risk.")

with st.expander("Words used in this app"):
    st.markdown(
        "- **Volatility / forecast move F:** how far the price typically moves in one hour, in dollars.\n"
        "- **Stop:** k x F away from the entry (k = 2 by default).\n"
        "- **Exceedance:** an hour where the loss on the wrong side was more than the chosen risk.\n"
        "- **QLIKE:** the standard score for volatility forecasts; it punishes under-forecasting hardest.\n"
        "- **HAR:** a linear model of the last hour's, day's and week's volatility plus the time of day.\n"
        "- **HAR-X:** HAR plus flags for scheduled US releases. **LightGBM:** gradient-boosted trees. "
        "**LSTM:** a small neural network that reads the last 48 hours.\n"
        "- **Diebold-Mariano test (p):** whether one model's errors are reliably smaller than another's.")
st.caption(f"Sources: `{a['source']}` and `{b['source']}` in the project repository.")
