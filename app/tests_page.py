"""About page: what the app does, how the models were tested, and what the two tests found.

Every number comes from app/data/test_summary.json, which `build-app-data` copies from the result files.
"""

import altair as alt
import pandas as pd
import streamlit as st

from common import ARM_NAMES, MODEL_NAMES, PERIOD_TEXT, disclaimer, load_summary, p_text

st.title("Safer lot sizes for gold, from a volatility forecast")
disclaimer()
st.markdown(
    "Every hour, a model forecasts **how much gold (XAU/USD) is likely to move in the next hour**. The lot size "
    "is then set so that a stop placed **2 forecast moves** away loses **1% of the account**. A calm hour allows "
    "a bigger lot; a busy hour, such as a US jobs report, gets a smaller one or a \"skip\". "
    "The app does not predict direction.")

summary = load_summary()
if not summary:
    st.error("Test results not found (app/data/test_summary.json). Run build-app-data.")
    st.stop()

st.header("How the models were tested")
for t in summary:
    st.markdown(f"- {PERIOD_TEXT[t['label']]} {t['hours']:,} trading hours, {t['news_hours']} of them with a "
                "scheduled US release (jobs report, inflation, Fed decision).")

st.header("1. Does sizing by forecast keep losses near 1%?")
st.markdown("Share of hours where a trader **on the wrong side** would have lost **more than 1%** of the "
            "account. Lower is safer.")
rows = [{"test": t["label"], "method": ARM_NAMES[a], "share": v}
        for t in summary for a, v in t["exceedance"].items()]
df = pd.DataFrame(rows)
order = [ARM_NAMES[a] for a in ("fixed", "monthly", "har", "harx", "best_ml_lgbm")]
base = alt.Chart().encode(
    x=alt.X("share:Q", title="Hours losing more than 1% if wrong", axis=alt.Axis(format="%")),
    y=alt.Y("method:N", sort=order, title=None),
    tooltip=[alt.Tooltip("test:N"), alt.Tooltip("method:N"), alt.Tooltip("share:Q", format=".1%")])
bars = base.mark_bar(cornerRadiusEnd=4, size=18).encode(
    color=alt.Color("method:N", sort=order, legend=None,
                    scale=alt.Scale(domain=order, range=["#b4b2a9", "#b4b2a9", "#378add", "#1d9e75", "#7f77dd"])))
labels = base.mark_text(align="left", dx=4, color="#888").encode(text=alt.Text("share:Q", format=".1%"))
chart = alt.layer(bars, labels, data=df).properties(height=150, width=480).facet(
    row=alt.Row("test:N", title=None, header=alt.Header(labelAngle=0, labelAlign="left", labelFontSize=13)))
st.altair_chart(chart, use_container_width=False)
a, b = summary
st.markdown(
    f"**Yes.** A fixed lot sized on the previous year exceeded 1% in **{a['exceedance']['fixed']:.1%}** of hours "
    f"in 2024 and **{b['exceedance']['fixed']:.1%}** in 2025-26, when gold became far more volatile. Lots sized "
    f"by a forecast stayed near 5% in both tests "
    f"({min(a['exceedance'][k] for k in ('har', 'harx', 'best_ml_lgbm')):.1%}-"
    f"{max(a['exceedance'][k] for k in ('har', 'harx', 'best_ml_lgbm')):.1%} and "
    f"{min(b['exceedance'][k] for k in ('har', 'harx', 'best_ml_lgbm')):.1%}-"
    f"{max(b['exceedance'][k] for k in ('har', 'harx', 'best_ml_lgbm')):.1%}).")

st.header("2. Did machine learning forecast better?")
st.markdown("Forecast error (QLIKE; **lower is better**). HAR is the standard simple model; HAR-X is HAR plus "
            "the calendar of US releases. The pre-registered rule: machine learning adds value only if it beats "
            "HAR with a significant test (Holm-adjusted p below 0.05).")
table = pd.DataFrame({t["label"]: {MODEL_NAMES[m]: round(v, 4) for m, v in t["qlike"].items()} for t in summary})
table = table.loc[["LightGBM", "LSTM", "HAR-X", "HAR", "GARCH", "Seasonal average"]]
st.dataframe(table, use_container_width=False)
for t in summary:
    parts = []
    for m, c in t["criterion"].items():
        better = "beat HAR-X" if c["p_one_sided_vs_harx"] < 0.05 else "did **not** significantly beat HAR-X"
        parts.append(f"{MODEL_NAMES[m]} beat HAR ({c['verdict']}, {p_text(c['p_holm_vs_har'])}) and {better} "
                     f"({p_text(c['p_one_sided_vs_harx'])})")
    st.markdown(f"- **{t['label']}:** " + "; ".join(parts) + ".")
st.markdown("So machine learning beat the standard model in both tests, but its edge over a simple model that "
            "knows the release calendar held in 2024 and not in 2025-26. That is why the app sizes lots with "
            "**HAR-X** and shows LightGBM beside it (a choice made after seeing the 2025-26 results).")

st.header("3. Small accounts")
for t in summary:
    skip = [t["small_account_skip_share"][k] for k in ("har", "harx", "best_ml_lgbm")]
    st.markdown(f"- **{t['label']}:** with ${t['small_account_usd']:,} and a 0.01-lot minimum, even the smallest "
                f"lot risked more than 1% in **{min(skip):.1%}-{max(skip):.1%}** of hours, so the honest answer "
                "was \"skip\".")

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
st.caption(f"Sources: `{summary[0]['source']}` and `{summary[1]['source']}` in the project repository.")
