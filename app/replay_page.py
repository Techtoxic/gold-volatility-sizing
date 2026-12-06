"""Replay page: pick any scored hour of the 2024 test or the 2025-26 extra test and see the lot size.

Reads only app/data/ (precomputed by `python -m volsize --config configs/config_ext.yaml build-app-data`).
No model is trained or run here.
"""

import altair as alt
import pandas as pd
import streamlit as st

from common import (COLOURS, DATA, MODEL_NOTE, NY, PERIOD_TEXT, both_clocks, decision_card, disclaimer, hero,
                    load_events, show_events, trade_settings)

s = trade_settings()


@st.cache_data
def load_hours():
    d = pd.read_parquet(DATA / "replay_hours.parquet")
    d["target_ny"] = pd.DatetimeIndex(d["target_hour"]).tz_convert(NY)
    return d


hours = load_hours()
events = load_events()

hero("Replay a past hour", "Pick any hour from the two tests. See the lot each method chose before the hour, "
     "then what the price did. The forecasts were made by models frozen in advance.")
disclaimer()

with st.container(border=True):
    c1, c2, c3 = st.columns([2, 2, 2])
    period = c1.radio("Test period", list(hours["period"].unique()), horizontal=True)
    d = hours[hours["period"] == period].reset_index(drop=True)
    days = sorted(d["target_ny"].dt.date.unique())
    first_news = d.loc[d["is_news"], "target_ny"].dt.date
    day = c2.date_input("Day (New York)", value=first_news.iloc[0] if len(first_news) else days[0],
                        min_value=days[0], max_value=days[-1])
    on_day = d[d["target_ny"].dt.date == day]
    if on_day.empty:
        st.info("No scored hour on this day (weekend, holiday, or a missing hour). Pick another day.")
        st.stop()
    labels = [f"{t:%H:%M}" + ("  · news" if n else "") for t, n in zip(on_day["target_ny"], on_day["is_news"])]
    default = int(on_day["is_news"].to_numpy().argmax()) if on_day["is_news"].any() else 0
    pick = c3.selectbox("Hour (New York start time)", range(len(on_day)), index=default,
                        format_func=lambda i: labels[i])
row = on_day.iloc[pick]
move = row["price_next"] - row["price"]

tags = [(period, "plain"), (f"Price ${row['price']:,.2f} when the forecast was made", "plain")]
if row["is_news"]:
    tags.insert(0, ("Scheduled US release this hour", "news"))
st.subheader(both_clocks(row["target_hour"]))
st.markdown("".join(f'<span class="tag tag-{k}">{x}</span>' for x, k in tags), unsafe_allow_html=True)
st.write("")

with st.expander("Try your own forecast"):
    override = st.number_input("Your own forecast move F in dollars (0 = use the models)", min_value=0.0,
                               value=0.0, step=1.0)

arms = [("harx", "HAR-X", "sizes the lots", row["F_harx"]), ("lgbm", "LightGBM", "shown beside", row["F_lgbm"]),
        ("fixed", "Fixed lot", "previous year's average", row["F_fixed"])]
if override > 0:
    arms = [("own", "Your forecast", "typed above", override)]

st.subheader("The lot each method chose")
for col, (key, name, role, f) in zip(st.columns(len(arms)), arms):
    with col:
        dec, card = decision_card(key, name, role, f, s)
        if not dec["skip"]:
            loss = dec["lots"] * s["contract"] * abs(move) / s["balance"] * 100
            card.caption(f"On the wrong side: **{loss:.2f}%** of the balance lost.")

realised = row["realised_move_usd"]
a, b, c = st.container(key="outcome").columns(3)
a.metric("Price change over the hour", f"{'+' if move >= 0 else '-'}${abs(move):,.2f}",
         help="Close to close, no stop.")
b.metric("Realised volatility of the hour", f"${realised:,.2f}",
         help="Square root of the sum of the hour's squared one-minute returns, times the price.")
c.metric("HAR-X forecast was", f"${row['F_harx']:,.2f}",
         delta=f"{(row['F_harx'] / realised - 1):+.0%} vs realised" if realised > 0 else None, delta_color="off")
st.caption(MODEL_NOTE + " Lots are rounded down to the lot step; \"risk taken\" is after rounding.")

left, right = st.columns([3, 1])
with left:
    st.subheader("Last 5 days: forecast against realised")
    t = pd.Timestamp(row["target_hour"])
    window = d[(d["target_hour"] > t - pd.Timedelta(days=5)) & (d["target_hour"] <= t)].copy()
    window["time"] = window["target_ny"].dt.tz_localize(None)
    long = window.melt(id_vars="time", value_vars=["realised_move_usd", "F_harx", "F_lgbm"], var_name="series",
                       value_name="dollars").replace({"series": {"realised_move_usd": "realised",
                                                                 "F_harx": "HAR-X", "F_lgbm": "LightGBM"}})
    names = ["realised", "HAR-X", "LightGBM"]
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("time:T", title="New York time", axis=alt.Axis(grid=False, format="%a %H:%M")),
        y=alt.Y("dollars:Q", title="Hourly move ($)"),
        color=alt.Color("series:N", scale=alt.Scale(domain=names, range=[COLOURS[n] for n in names]),
                        legend=alt.Legend(orient="top", title=None)),
        strokeOpacity=alt.condition(alt.datum.series == "realised", alt.value(0.45), alt.value(1.0)),
        tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "series:N",
                 alt.Tooltip("dollars:Q", format="$.2f")])
    now_rule = alt.Chart(pd.DataFrame({"time": [window["time"].iloc[-1]]})).mark_rule(
        color="#d4a72c", strokeDash=[4, 3]).encode(x="time:T")
    st.altair_chart((lines + now_rule).properties(height=280).configure_view(stroke=None),
                    use_container_width=True)
    st.caption("Realised = the hour's realised volatility in dollars. The dashed line is the chosen hour. The "
               "evidence for the models comes from the full tests, not from single hours.")
with right:
    st.subheader("Next 24 hours")
    show_events(events, pd.Timestamp(row["decision_hour"]) + pd.Timedelta(hours=1))
    st.write("")
    st.info(PERIOD_TEXT[period])
