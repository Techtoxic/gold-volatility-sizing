"""Live page: the current next-hour gold volatility forecast, the lot size for YOUR balance and risk, and the log.

Needs `python -m volsize --config configs/config_ext.yaml live` running on the same machine. This page only reads
the files live mode writes (live/forecasts.csv, live/realised.csv, live/status.json) and the event calendar. It
never connects to MetaTrader 5 and never reads any trading account. Lot sizes come from the settings typed in.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from common import MODEL_NOTE, ROOT, both_clocks, disclaimer, events_next_24h, load_events, trade_settings
from volsize.sizing import lot_decision

LIVE = Path(os.environ.get("VOLSIZE_LIVE_DIR", ROOT / "live"))   # tests point this at a temporary folder
MODELS = [("HAR-X (sizes the lots)", "move_usd_harx"), ("LightGBM (shown beside)", "move_usd_lgbm")]

st.title("Next-hour gold volatility: live")
disclaimer()
s = trade_settings()


def read_csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.fragment(run_every=20)
def live_panel():
    now = pd.Timestamp.now(tz="UTC")
    status_path = LIVE / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
    fresh = status is not None and now - pd.Timestamp(status["now_utc"]) <= pd.Timedelta(minutes=2)
    if not fresh:
        st.error("Live mode is not running (no status in the last 2 minutes). Nothing below is current.")
    else:
        box = {"open": st.success, "closed": st.info, "stale": st.warning, "error": st.error}[status["state"]]
        box(f"{status['message']}  (checked {both_clocks(status['now_utc'])})")
        if status.get("forecast_note"):
            st.caption(status["forecast_note"])

    forecasts = read_csv(LIVE / "forecasts.csv")
    realised = read_csv(LIVE / "realised.csv")
    current = pd.DataFrame()
    if len(forecasts):
        start = pd.to_datetime(forecasts["target_hour_utc"], utc=True)
        current = forecasts[(start <= now) & (now < start + pd.Timedelta(hours=1))]

    st.subheader("This hour")
    if current.empty or not fresh or status.get("state") != "open":
        st.write("No forecast for the current hour (market closed, no fresh prices, or the first hour after the "
                 "open). No lot size is shown.")
    else:
        f = current.iloc[-1]
        st.caption(f"Hour {both_clocks(f['target_hour_utc'])}; forecast made {both_clocks(f['made_utc'])} at price "
                   f"${f['price_at_decision']:,.2f}.")
        st.markdown(MODEL_NOTE)
        cols = st.columns(len(MODELS))
        for col, (name, column) in zip(cols, MODELS):
            move = float(f[column])
            dec = lot_decision(s["balance"], s["risk_pct"] / 100, move, k=s["k"], contract_oz=s["contract"],
                               lot_step=s["lot_step"], min_lot=s["min_lot"])
            with col:
                st.subheader(name)
                st.metric("Forecast move this hour", f"${move:,.2f}")
                st.metric("Stop distance", f"${dec['stop_usd']:,.2f}")
                st.metric("Lot size (rounded down)", "skip" if dec["skip"] else f"{dec['lots']:.2f}")
                st.metric("Risk after rounding", "-" if dec["skip"] else f"{dec['risk_pct_after_rounding']:.2f}%")
                (st.error if dec["skip"] else st.success)(dec["message"])
        if isinstance(f["news_in_target_hour"], str) and f["news_in_target_hour"]:
            st.warning(f"Scheduled US release this hour: {f['news_in_target_hour']}.")

    st.subheader("Scheduled US events in the next 24 hours")
    st.write(events_next_24h(load_events(), now))

    st.subheader("Log: forecast against realised (last 5 days)")
    if forecasts.empty:
        st.write("No forecasts logged yet.")
        return
    log = forecasts.merge(realised, on="target_hour_utc", how="left") if len(realised) else forecasts.assign(
        realised_move_usd=np.nan)
    log["hour"] = pd.to_datetime(log["target_hour_utc"], utc=True)
    recent = log[log["hour"] >= now - pd.Timedelta(days=5)].set_index("hour")
    if len(recent):
        st.line_chart(recent[["realised_move_usd", "move_usd_harx", "move_usd_lgbm"]].rename(columns={
            "realised_move_usd": "realised ($)", "move_usd_harx": "HAR-X forecast ($)",
            "move_usd_lgbm": "LightGBM forecast ($)"}))
    show = log[["target_hour_new_york", "target_hour_nairobi", "made_utc", "move_usd_harx", "move_usd_lgbm",
                "realised_move_usd", "news_in_target_hour"]].iloc[::-1]
    st.dataframe(show, hide_index=True)
    n = int(log["realised_move_usd"].notna().sum())
    st.caption(f"{len(log)} forecasts logged, {n} with a realised value. Each forecast row is written before its "
               "hour starts and never edited. The evidence for the models is the 2024 and 2025-26 tests; this "
               "log only shows the system running on today's market.")


live_panel()
