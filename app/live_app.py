"""Live page: the current next-hour gold volatility forecast, the lot size for YOUR balance and risk, and the log.

Run (with `python -m volsize --config configs/config_ext.yaml live` running in another window):
    streamlit run app/live_app.py

This page only reads the files that live mode writes (live/forecasts.csv, live/realised.csv, live/status.json)
and the event calendar. It never connects to MetaTrader 5 and never reads any trading account. Lot sizes are
computed from the balance and risk typed in on this page only.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volsize.sizing import risk_at_min_lot, round_lots, size_oz  # noqa: E402

LIVE = Path(os.environ.get("VOLSIZE_LIVE_DIR", ROOT / "live"))   # tests point this at a temporary folder
EVENTS = [ROOT / "data" / "processed" / "ext" / "us_events.csv", ROOT / "configs" / "live_scheduled_events.csv"]
NY, NAIROBI = "America/New_York", "Africa/Nairobi"
DISCLAIMER = ("Educational tool. It does not predict direction and does not make trading profitable. "
              "Most retail CFD accounts lose money.")

st.set_page_config(page_title="Gold volatility - live", layout="wide")
st.title("Next-hour gold volatility: live")
st.warning(DISCLAIMER)


def read_csv(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def both_clocks(t):
    t = pd.Timestamp(t)
    return f"{t.tz_convert(NY):%a %d %b %H:%M} New York / {t.tz_convert(NAIROBI):%H:%M} Nairobi"


with st.sidebar:
    st.header("Your trade settings")
    balance = st.number_input("Account balance (USD)", min_value=100.0, value=10_000.0, step=500.0)
    risk_pct = st.number_input("Risk per trade (%)", min_value=0.1, max_value=10.0, value=1.0, step=0.1)
    k = st.number_input("Stop multiple k (stop = k x forecast move)", min_value=0.5, value=2.0, step=0.5)
    contract = st.number_input("Contract size (oz per lot)", min_value=1.0, value=100.0, step=1.0)
    lot_step = st.number_input("Lot step", min_value=0.001, value=0.01, step=0.01, format="%.3f")
    min_lot = st.number_input("Minimum lot", min_value=0.001, value=0.01, step=0.01, format="%.3f")
    st.caption("Lot sizes use only the numbers above, not any connected account.")


@st.fragment(run_every=20)
def live_panel():
    now = pd.Timestamp.now(tz="UTC")
    status_path = LIVE / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else None
    if status is None or now - pd.Timestamp(status["now_utc"]) > pd.Timedelta(minutes=2):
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
    fresh = status is not None and status.get("state") == "open" and \
        now - pd.Timestamp(status["now_utc"]) <= pd.Timedelta(minutes=2)

    st.subheader("This hour")
    if current.empty or not fresh:
        st.write("No forecast for the current hour (market closed, no fresh prices, or the first hour after the "
                 "open). No lot size is shown.")
    else:
        f = current.iloc[-1]
        move = float(f["forecast_move_usd"])
        stop = k * move
        exact_oz = float(size_oz(balance, risk_pct / 100, move, k))
        lots, below = round_lots(exact_oz, contract, lot_step, min_lot)
        lots, below = float(lots), bool(below)
        actual_risk = lots * contract * stop / balance * 100
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Forecast move this hour", f"${move:,.2f}")
        c2.metric("Stop distance", f"${stop:,.2f}")
        c3.metric("Lot size (rounded down)", "skip" if below else f"{lots:.2f}")
        c4.metric("Risk after rounding", "-" if below else f"{actual_risk:.2f}%")
        st.caption(f"Hour {both_clocks(f['target_hour_utc'])}; forecast made {both_clocks(f['made_utc'])} "
                   f"at price ${f['price_at_decision']:,.2f}.")
        if isinstance(f["news_in_target_hour"], str) and f["news_in_target_hour"]:
            st.warning(f"Scheduled US release this hour: {f['news_in_target_hour']}.")
        if below:
            r = float(risk_at_min_lot(balance, move, k, contract, min_lot)) * 100
            st.error(f"Even the minimum lot ({min_lot:.2f}) risks more than {risk_pct:.1f}%: "
                     f"skip, or accept {r:.2f}% risk.")

    files = [p for p in EVENTS if p.exists()]
    if files:
        ev = pd.concat([pd.read_csv(p) for p in files]).drop_duplicates(subset=["event_type", "release_utc"])
        ev["release_utc"] = pd.to_datetime(ev["release_utc"], utc=True)
        soon = ev[(ev["release_utc"] >= now) & (ev["release_utc"] < now + pd.Timedelta(hours=24))]
        st.subheader("Scheduled US events in the next 24 hours")
        st.write("None." if soon.empty else
                 "; ".join(f"{e.event_type} {both_clocks(e.release_utc)}" for e in soon.itertuples()))

    st.subheader("Log: forecast against realised (last 5 days)")
    if forecasts.empty:
        st.write("No forecasts logged yet.")
        return
    log = forecasts.merge(realised, on="target_hour_utc", how="left") if len(realised) else forecasts.assign(
        realised_move_usd=np.nan)
    log["hour"] = pd.to_datetime(log["target_hour_utc"], utc=True)
    recent = log[log["hour"] >= now - pd.Timedelta(days=5)].set_index("hour")
    if len(recent):
        st.line_chart(recent[["forecast_move_usd", "realised_move_usd"]].rename(
            columns={"forecast_move_usd": "forecast move ($)", "realised_move_usd": "realised move ($)"}))
    show = log[["target_hour_new_york", "target_hour_nairobi", "made_utc", "forecast_move_usd",
                "realised_move_usd", "news_in_target_hour"]].iloc[::-1]
    st.dataframe(show, hide_index=True)
    n = int(log["realised_move_usd"].notna().sum()) if "realised_move_usd" in log else 0
    st.caption(f"{len(log)} forecasts logged, {n} with a realised value. Each forecast row is written before its "
               "hour starts and never edited. The evidence for the model is the 2024 and 2025-26 tests; this "
               "log only shows the system running on today's market.")


live_panel()
