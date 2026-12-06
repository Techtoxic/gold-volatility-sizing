"""Shared pieces of the app pages: look and feel, disclaimer, trade settings, the lot-size card, time formatting,
data paths."""

import json
import sys
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from volsize.sizing import lot_decision  # noqa: E402  (needs the src path above)

DATA = ROOT / "app" / "data"
NY, NAIROBI = "America/New_York", "Africa/Nairobi"
DISCLAIMER = ("Educational tool. It does not predict direction and does not make trading profitable. "
              "Most retail CFD accounts lose money.")
MODEL_NOTE = ("Lots are sized with **HAR-X** (a linear model with the news calendar); LightGBM's forecast and lot "
              "are shown beside it. This choice was made after the 2025-26 results: LightGBM did not beat HAR-X "
              "there (p = 0.18) and was worse on news hours.")

# One colour per method, used on every page and chart, so a method looks the same everywhere.
COLOURS = {"HAR-X": "#1d9e75", "LightGBM": "#7f77dd", "HAR": "#378add", "Fixed lot": "#b4b2a9",
           "Monthly fixed lot": "#8a887f", "Your forecast": "#d4a72c", "realised": "#e8e6e1"}

CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1180px;}
.hero {padding: 1.5rem 1.7rem 1.3rem; border-radius: 16px; margin-bottom: 1rem;
       background: linear-gradient(135deg, rgba(212,167,44,.20), rgba(212,167,44,.03) 60%);
       border: 1px solid rgba(212,167,44,.35);}
.hero .eyebrow {text-transform: uppercase; letter-spacing: .09em; font-size: .75rem; color: #d4a72c;
                font-weight: 700; margin-bottom: .35rem;}
.hero .title {font-size: 2.1rem; font-weight: 700; line-height: 1.15; margin: 0 0 .45rem;}
.hero .sub {font-size: 1.05rem; opacity: .82; margin: 0; max-width: 60rem;}
.pill {display: inline-block; padding: .18rem .7rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
       margin: .55rem .35rem 0 0;}
.pill-gold {background: rgba(212,167,44,.18); color: #f0c95a;}
.pill-news {background: rgba(226,75,74,.18); color: #f4a3a2;}
.pill-ok {background: rgba(29,158,117,.20); color: #5dcaa5;}
.pill-muted {background: rgba(180,178,169,.16); color: #d3d1c7;}
.pill-bad {background: rgba(226,75,74,.22); color: #f4a3a2;}
.tile {border: 1px solid rgba(255,255,255,.09); border-radius: 14px; padding: 1rem 1.15rem;
       background: rgba(255,255,255,.03); height: 100%;}
.tile .label {font-size: .74rem; opacity: .7; text-transform: uppercase; letter-spacing: .06em;}
.tile .value {font-size: 1.95rem; font-weight: 700; margin: .15rem 0 .1rem;}
.tile .note {font-size: .86rem; opacity: .75;}
.step {border-left: 3px solid #d4a72c; padding: .2rem 0 .2rem .9rem; height: 100%;}
.step .n {font-size: .74rem; color: #d4a72c; font-weight: 700; letter-spacing: .06em;}
.step .t {font-weight: 650; font-size: 1.02rem; margin: .1rem 0;}
.step .d {font-size: .88rem; opacity: .78;}
.card-head {display: flex; align-items: center; gap: .55rem; margin-bottom: .1rem;}
.card-head .dot {width: .75rem; height: .75rem; border-radius: 50%;}
.card-head .name {font-weight: 700; font-size: 1.1rem;}
.card-head .role {font-size: .8rem; opacity: .65; margin-left: auto;}
[class*="st-key-card_"] [data-testid="stMetricValue"] {font-size: 1.55rem;}
.st-key-card_harx {border-top: 4px solid #1d9e75 !important;}
.st-key-card_lgbm {border-top: 4px solid #7f77dd !important;}
.st-key-card_fixed {border-top: 4px solid #b4b2a9 !important;}
.st-key-card_own {border-top: 4px solid #d4a72c !important;}
[data-testid="stSidebar"] .brand {font-weight: 700; font-size: 1.05rem;}
[data-testid="stSidebar"] .brand span {color: #d4a72c;}
</style>
"""


def style():
    """Page-wide look: a few CSS rules on top of the theme in .streamlit/config.toml."""
    st.markdown(CSS, unsafe_allow_html=True)


def hero(eyebrow, title, sub, pills=()):
    """The banner at the top of each page. pills: (text, kind) with kind gold/news/ok/muted/bad."""
    tags = "".join(f'<span class="pill pill-{kind}">{escape(text)}</span>' for text, kind in pills)
    st.markdown(f'<div class="hero"><div class="eyebrow">{escape(eyebrow)}</div><div class="title">'
                f'{escape(title)}</div><p class="sub">{escape(sub)}</p>{tags}</div>', unsafe_allow_html=True)


def tile(col, label, value, note):
    """A headline number with a short label and note."""
    col.markdown(f'<div class="tile"><div class="label">{escape(label)}</div><div class="value">{escape(value)}'
                 f'</div><div class="note">{escape(note)}</div></div>', unsafe_allow_html=True)


def step(col, number, title, text):
    col.markdown(f'<div class="step"><div class="n">STEP {number}</div><div class="t">{escape(title)}</div>'
                 f'<div class="d">{escape(text)}</div></div>', unsafe_allow_html=True)


def disclaimer():
    st.warning(DISCLAIMER, icon=":material/info:")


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
        st.markdown('<div class="brand">Gold <span>volatility</span> sizer</div>', unsafe_allow_html=True)
        st.subheader("Your trade settings")
        s = {"balance": field("Account balance (USD)", "balance", min_value=100.0, step=500.0, format="%.0f"),
             "risk_pct": field("Risk per trade (%)", "risk_pct", min_value=0.1, max_value=10.0, step=0.1),
             "k": field("Stop multiple k (stop = k x forecast move)", "k", min_value=0.5, step=0.5)}
        with st.expander("Broker details", expanded=False):
            s.update({"contract": field("Contract size (oz per lot)", "contract", min_value=1.0, step=1.0),
                      "lot_step": field("Lot step", "lot_step", min_value=0.001, step=0.01, format="%.3f"),
                      "min_lot": field("Minimum lot", "min_lot", min_value=0.001, step=0.01, format="%.3f")})
        st.caption("Lot sizes use only the numbers above, never a connected trading account.")
    return s


def decision(s, move):
    """lot_decision with the sidebar settings."""
    return lot_decision(s["balance"], s["risk_pct"] / 100, move, k=s["k"], contract_oz=s["contract"],
                        lot_step=s["lot_step"], min_lot=s["min_lot"])


def decision_card(key, name, role, move, s):
    """One bordered card: forecast move, stop, lots and risk for one method, plus the trade/skip message.
    Returns the decision and the card, so a page can add a line to it."""
    dec = decision(s, move)
    card = st.container(border=True, key=f"card_{key}")
    with card:
        st.markdown(f'<div class="card-head"><span class="dot" style="background:{COLOURS.get(name, "#d4a72c")}">'
                    f'</span><span class="name">{escape(name)}</span><span class="role">{escape(role)}</span></div>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.metric("Lots", "skip" if dec["skip"] else f"{dec['lots']:.2f}")
        b.metric("Risk taken", "-" if dec["skip"] else f"{dec['risk_pct_after_rounding']:.2f}%")
        a.metric("Forecast move F", f"${move:,.2f}")
        b.metric("Stop (k x F)", f"${dec['stop_usd']:,.2f}")
        (st.error if dec["skip"] else st.success)(dec["message"])
    return dec, card


def both_clocks(t):
    t = pd.Timestamp(t)
    return f"{t.tz_convert(NY):%a %d %b %Y %H:%M} New York / {t.tz_convert(NAIROBI):%H:%M} Nairobi"


def events_soon(events, t):
    return events[(events["release_utc"] >= t) & (events["release_utc"] < t + pd.Timedelta(hours=24))]


def show_events(events, t):
    """Scheduled US releases in the 24 hours from t, one line each."""
    soon = events_soon(events, t)
    if soon.empty:
        st.caption("No scheduled US release (jobs report, inflation, Fed decision) in the next 24 hours.")
    for e in soon.itertuples():
        st.markdown(f'<span class="pill pill-news">{escape(e.event_type)}</span> {both_clocks(e.release_utc)}',
                    unsafe_allow_html=True)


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
    path = DATA / "test_summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
