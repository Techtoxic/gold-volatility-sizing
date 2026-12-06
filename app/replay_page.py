"""Replay page: pick any scored hour of the 2024 test or the 2025-26 extra test and see the lot size.

Reads only app/data/ (precomputed by `python -m volsize --config configs/config_ext.yaml build-app-data`).
No model is trained or run here.
"""

import pandas as pd
import streamlit as st

from common import (DATA, MODEL_NOTE, NY, PERIOD_TEXT, both_clocks, disclaimer, events_next_24h, load_events,
                    trade_settings)
from volsize.sizing import lot_decision

st.title("Replay a past hour")
st.markdown("Pick any trading hour from the two tests and see the lot size each method would have chosen, and "
            "what the price then did. The forecasts were made before each hour, by models frozen in advance.")
disclaimer()
s = trade_settings()


@st.cache_data
def load_hours():
    d = pd.read_parquet(DATA / "replay_hours.parquet")
    d["target_ny"] = pd.DatetimeIndex(d["target_hour"]).tz_convert(NY)
    return d


hours = load_hours()
events = load_events()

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
labels = [f"{t:%H:%M}" + ("  (news)" if n else "") for t, n in zip(on_day["target_ny"], on_day["is_news"])]
default = int(on_day["is_news"].to_numpy().argmax()) if on_day["is_news"].any() else 0
pick = c3.selectbox("Hour (New York start time)", range(len(on_day)), index=default, format_func=lambda i: labels[i])
row = on_day.iloc[pick]

st.info(PERIOD_TEXT[period])
news = " **Scheduled US release in this hour.**" if row["is_news"] else ""
st.markdown(f"#### {both_clocks(row['target_hour'])}")
st.caption(f"Forecast made at the end of the previous hour, at price ${row['price']:,.2f}.{news}")
st.caption(MODEL_NOTE)
override = st.number_input("Or type your own forecast move F in dollars (0 = use the models)", min_value=0.0,
                           value=0.0, step=1.0)

risk = s["risk_pct"] / 100
args = dict(k=s["k"], contract_oz=s["contract"], lot_step=s["lot_step"], min_lot=s["min_lot"])
arms = [("HAR-X", "sizes the lots", row["F_harx"]), ("LightGBM", "shown beside", row["F_lgbm"]),
        ("Fixed lot", "previous year's average move", row["F_fixed"])]
if override > 0:
    arms = [("Your forecast", "typed above", override)]

move = row["price_next"] - row["price"]
cols = st.columns(len(arms))
for col, (name, role, f) in zip(cols, arms):
    dec = lot_decision(s["balance"], risk, f, **args)
    with col, st.container(border=True):
        st.markdown(f"**{name}**")
        st.caption(role)
        st.metric("Forecast move F", f"${f:,.2f}")
        st.metric("Stop (k x F)", f"${dec['stop_usd']:,.2f}")
        st.metric("Lots", "skip" if dec["skip"] else f"{dec['lots']:.2f}")
        st.metric("Risk taken", "-" if dec["skip"] else f"{dec['risk_pct_after_rounding']:.2f}%")
        (st.error if dec["skip"] else st.success)(dec["message"])
        if not dec["skip"]:
            loss = dec["lots"] * s["contract"] * abs(move) / s["balance"] * 100
            st.caption(f"On the wrong side this lot would have lost **{loss:.2f}%** of the balance.")

st.caption(f"What happened: the price moved {'+' if move >= 0 else '-'}${abs(move):,.2f} over the hour "
           f"(close to close; no stop). Lots are rounded down to the lot step; \"risk taken\" is after rounding.")

st.subheader("Scheduled US events in the next 24 hours")
st.write(events_next_24h(events, pd.Timestamp(row["decision_hour"]) + pd.Timedelta(hours=1)))

st.subheader("Last 5 days: forecast against realised hourly volatility (dollars, New York time)")
t = pd.Timestamp(row["target_hour"])
window = d[(d["target_hour"] > t - pd.Timedelta(days=5)) & (d["target_hour"] <= t)].copy()
window["New York time"] = window["target_ny"].dt.tz_localize(None)
window = window.set_index("New York time")
st.line_chart(window[["realised_move_usd", "F_harx", "F_lgbm"]].rename(columns={
    "realised_move_usd": "realised", "F_harx": "HAR-X forecast", "F_lgbm": "LightGBM forecast"}))
st.caption("Realised = realised volatility of the hour x price (one standard deviation, in dollars). The "
           "evidence for the models comes from the full 2024 and 2025-26 tests, not from single hours.")
