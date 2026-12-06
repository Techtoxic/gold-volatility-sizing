"""Shared pieces of the app pages: disclaimer, trade settings, time formatting, data paths."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "app" / "data"
NY, NAIROBI = "America/New_York", "Africa/Nairobi"
DISCLAIMER = ("Educational tool. It does not predict direction and does not make trading profitable. "
              "Most retail CFD accounts lose money.")
MODEL_NOTE = ("Lots are sized with **HAR-X** (a linear model with the news calendar); LightGBM's forecast and lot "
              "are shown beside it. This choice was made after the 2025-26 results: LightGBM did not beat HAR-X "
              "there (p = 0.18) and was worse on news hours.")


def disclaimer():
    st.warning(DISCLAIMER)


def trade_settings():
    """Sidebar inputs (brief section 9). Values are kept when switching pages."""
    defaults = {"balance": 10_000.0, "risk_pct": 1.0, "k": 2.0, "contract": 100.0, "lot_step": 0.01, "min_lot": 0.01}
    for key, value in defaults.items():
        st.session_state.setdefault(f"keep_{key}", value)

    def field(label, key, **kw):
        st.session_state[key] = st.session_state[f"keep_{key}"]
        return st.number_input(label, key=key, on_change=lambda: st.session_state.update(
            {f"keep_{key}": st.session_state[key]}), **kw)

    with st.sidebar:
        st.header("Your trade settings")
        s = {"balance": field("Account balance (USD)", "balance", min_value=100.0, step=500.0),
             "risk_pct": field("Risk per trade (%)", "risk_pct", min_value=0.1, max_value=10.0, step=0.1),
             "k": field("Stop multiple k (stop = k x forecast move)", "k", min_value=0.5, step=0.5),
             "contract": field("Contract size (oz per lot)", "contract", min_value=1.0, step=1.0),
             "lot_step": field("Lot step", "lot_step", min_value=0.001, step=0.01, format="%.3f"),
             "min_lot": field("Minimum lot", "min_lot", min_value=0.001, step=0.01, format="%.3f")}
        st.caption("Lot sizes use only the numbers above, never a connected trading account.")
    return s


def both_clocks(t):
    t = pd.Timestamp(t)
    return f"{t.tz_convert(NY):%a %d %b %Y %H:%M} New York / {t.tz_convert(NAIROBI):%H:%M} Nairobi"


def events_next_24h(events, t):
    soon = events[(events["release_utc"] >= t) & (events["release_utc"] < t + pd.Timedelta(hours=24))]
    return "None." if soon.empty else "; ".join(f"{e.event_type} {both_clocks(e.release_utc)}"
                                                for e in soon.itertuples())


def load_events():
    path = DATA / "events.csv"
    if not path.exists():
        return pd.DataFrame({"event_type": [], "release_utc": pd.to_datetime([], utc=True)})
    ev = pd.read_csv(path)
    ev["release_utc"] = pd.to_datetime(ev["release_utc"], utc=True)
    return ev


ARM_NAMES = {"fixed": "Fixed lot", "monthly": "Monthly fixed lot", "har": "HAR", "harx": "HAR-X",
             "best_ml_lgbm": "LightGBM"}
MODEL_NAMES = {"seasonal": "Seasonal average", "har": "HAR", "harx": "HAR-X", "garch": "GARCH",
               "lgbm": "LightGBM", "lstm": "LSTM"}
PERIOD_TEXT = {
    "2024 test": ("**2024 test (the main test).** The models were built and tuned on 2019-2023 only, their "
                  "settings were frozen, and 2024 was run once. This test decides whether machine learning "
                  "adds value."),
    "2025-26 extra test": ("**2025-26 extra test.** Declared before the 2024 run: the same frozen settings, run "
                           "once on January 2025 to 13 November 2026 (the latest data available)."),
}


def p_text(p):
    return "p < 0.0001" if p < 0.0001 else f"p = {p:.4f}" if p < 0.01 else f"p = {p:.2f}"


def load_summary():
    import json
    path = DATA / "test_summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
