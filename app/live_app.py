"""Live page: the current next-hour gold volatility forecast, the lot size for YOUR balance and risk, and the log.

Needs `python -m volsize --config configs/config_ext.yaml live` running on the same machine. This page only reads
the files live mode writes (live/forecasts.csv, live/realised.csv, live/status.json) and the event calendar. It
never connects to MetaTrader 5 and never reads any trading account. Lot sizes come from the settings typed in.

On the hosted copy (Streamlit Community Cloud) there is no live folder at all, so the page explains that live mode
runs on the presenter's laptop instead of showing an error.
"""

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from common import (COLOURS, MODEL_NOTE, ROOT, both_clocks, decision_card, disclaimer, hero, load_events,
                    show_events, trade_settings)

LIVE = Path(os.environ.get("VOLSIZE_LIVE_DIR", ROOT / "live"))   # tests point this at a temporary folder
MODELS = [("harx", "HAR-X", "sizes the lots", "move_usd_harx"), ("lgbm", "LightGBM", "shown beside", "move_usd_lgbm")]
STATE_PILL = {"open": ("Market open", "ok"), "closed": ("Market closed", "muted"), "stale": ("No fresh prices", "bad"),
              "error": ("Feed error", "bad")}

s = trade_settings()


def read_csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def next_forecast_time(now):
    """Live mode forecasts at hh:59:05 UTC for the next hour."""
    t = now.floor("h") + pd.Timedelta(minutes=59, seconds=5)
    return t if t > now else t + pd.Timedelta(hours=1)


@st.fragment(run_every=20)
def live_panel():
    now = pd.Timestamp.now(tz="UTC")
    status_path = LIVE / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
    fresh = status is not None and now - pd.Timestamp(status["now_utc"]) <= pd.Timedelta(minutes=2)

    if status is None:
        hero("Live · XAU/USD", "Next-hour gold volatility",
             "Live mode runs on the presenter's laptop, next to a MetaTrader 5 price feed. This hosted copy has no "
             "price feed, so it shows no live forecast.", [("No live feed here", "muted")])
        disclaimer()
        st.info("To see the method on real hours, open **Replay a past hour** in the menu: every hour of the 2024 "
                "and 2025-26 tests, with the forecasts the frozen models made at the time.")
        return

    pill = STATE_PILL.get(status["state"], ("Unknown", "muted")) if fresh else ("Live mode not running", "bad")
    upcoming = (f" Next forecast at {both_clocks(next_forecast_time(now))}."
                if fresh and status["state"] == "open" else "")
    hero("Live · XAU/USD", "Next-hour gold volatility", f"Checked {both_clocks(status['now_utc'])}.{upcoming}",
         [pill, (f"Feed: {status.get('symbol', '')}", "muted")])
    disclaimer()
    if not fresh:
        st.error("Live mode is not running (no status in the last 2 minutes). Nothing below is current.")
    else:
        box = {"open": st.success, "closed": st.info, "stale": st.warning, "error": st.error}[status["state"]]
        box(status["message"])
        if status.get("forecast_note"):
            st.caption(status["forecast_note"])

    forecasts = read_csv(LIVE / "forecasts.csv")
    realised = read_csv(LIVE / "realised.csv")
    current = pd.DataFrame()
    if len(forecasts):
        start = pd.to_datetime(forecasts["target_hour_utc"], utc=True)
        current = forecasts[(start <= now) & (now < start + pd.Timedelta(hours=1))]

    main, side = st.columns([3, 1])
    with main:
        st.subheader("This hour")
        if current.empty or not fresh or status.get("state") != "open":
            st.caption("No forecast for the current hour (market closed, no fresh prices, or the first hour after "
                       "the open). No lot size is shown.")
        else:
            f = current.iloc[-1]
            st.markdown(f"**{both_clocks(f['target_hour_utc'])}** · forecast made {both_clocks(f['made_utc'])} at "
                        f"price ${f['price_at_decision']:,.2f}")
            if isinstance(f["news_in_target_hour"], str) and f["news_in_target_hour"]:
                st.warning(f"Scheduled US release this hour: {f['news_in_target_hour']}.")
            for col, (key, name, role, column) in zip(st.columns(len(MODELS)), MODELS):
                with col:
                    decision_card(key, name, role, float(f[column]), s)
            st.caption(MODEL_NOTE)
    with side:
        st.subheader("Next 24 hours")
        show_events(load_events(), now)

    st.subheader("Log: forecast against realised (last 5 days)")
    if forecasts.empty:
        st.caption("No forecasts logged yet.")
        return
    log = forecasts.merge(realised, on="target_hour_utc", how="left") if len(realised) else forecasts.assign(
        realised_move_usd=np.nan)
    log["hour"] = pd.to_datetime(log["target_hour_utc"], utc=True)
    recent = log[log["hour"] >= now - pd.Timedelta(days=5)].copy()
    if len(recent):
        recent["time"] = recent["hour"].dt.tz_convert("Africa/Nairobi").dt.tz_localize(None)
        long = recent.melt(id_vars="time", value_vars=["realised_move_usd", "move_usd_harx", "move_usd_lgbm"],
                           var_name="series", value_name="dollars").dropna().replace({"series": {
                               "realised_move_usd": "realised", "move_usd_harx": "HAR-X",
                               "move_usd_lgbm": "LightGBM"}})
        names = ["realised", "HAR-X", "LightGBM"]
        chart = alt.Chart(long).mark_line(point=True, strokeWidth=2).encode(
            x=alt.X("time:T", title="Nairobi time", axis=alt.Axis(grid=False, format="%a %H:%M")),
            y=alt.Y("dollars:Q", title="Hourly move ($)"),
            color=alt.Color("series:N", scale=alt.Scale(domain=names, range=[COLOURS[n] for n in names]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "series:N",
                     alt.Tooltip("dollars:Q", format="$.2f")])
        st.altair_chart(chart.properties(height=260).configure_view(stroke=None), use_container_width=True)
    show = log[["target_hour_new_york", "target_hour_nairobi", "made_utc", "move_usd_harx", "move_usd_lgbm",
                "realised_move_usd", "news_in_target_hour"]].iloc[::-1]
    st.dataframe(show, hide_index=True, use_container_width=True, column_config={
        "target_hour_new_york": "Hour (New York)", "target_hour_nairobi": "Hour (Nairobi)",
        "made_utc": "Forecast made (UTC)",
        "move_usd_harx": st.column_config.NumberColumn("HAR-X F", format="$%.2f"),
        "move_usd_lgbm": st.column_config.NumberColumn("LightGBM F", format="$%.2f"),
        "realised_move_usd": st.column_config.NumberColumn("Realised", format="$%.2f"),
        "news_in_target_hour": "US release"})
    n = int(log["realised_move_usd"].notna().sum())
    st.caption(f"{len(log)} forecasts logged, {n} with a realised value. Each forecast row is written before its "
               "hour starts and never edited. The evidence for the models is the 2024 and 2025-26 tests; this "
               "log only shows the system running on today's market.")


live_panel()
