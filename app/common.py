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
.block-container {padding-top: 4.5rem; padding-bottom: 4rem; max-width: 1140px;}
.page-head {margin: 0 0 1.4rem;}
.page-head .title {font-size: clamp(1.55rem, 2.6vw, 2.1rem); font-weight: 700; line-height: 1.2; margin: 0 0 .45rem;}
.page-head .sub {font-size: 1rem; line-height: 1.55; color: rgba(232,230,225,.70); margin: 0; max-width: 44rem;}
.tag {display: inline-block; padding: .1rem .55rem; border-radius: 6px; font-size: .8rem; margin: .7rem .35rem 0 0;
      border: 1px solid rgba(255,255,255,.14); color: rgba(232,230,225,.78); white-space: nowrap;}
.tag-news {border-color: rgba(226,75,74,.55); color: #f4a3a2;}
.tag-ok {border-color: rgba(29,158,117,.65); color: #5dcaa5;}
.tag-bad {border-color: rgba(226,75,74,.55); color: #f4a3a2;}
.grid {display: grid; gap: .75rem; margin-bottom: .5rem;}
.grid.tiles {grid-template-columns: repeat(4, minmax(0, 1fr));}
.grid.steps {grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.5rem;}
.tile {border: 1px solid rgba(255,255,255,.08); border-radius: 10px; padding: .9rem 1rem; background: #171a21;}
.tile .label {font-size: .86rem; color: rgba(232,230,225,.62);}
.tile .value {font-size: 1.7rem; font-weight: 700; margin: .15rem 0 .2rem; font-variant-numeric: tabular-nums;}
.tile .note {font-size: .84rem; line-height: 1.45; color: rgba(232,230,225,.58);}
.step {display: flex; flex-direction: column;}
.step .n {display: inline-flex; align-items: center; justify-content: center; width: 1.6rem; height: 1.6rem;
          border-radius: 50%; border: 1px solid rgba(255,255,255,.16); font-size: .8rem; font-weight: 600;
          margin-bottom: .45rem;}
.step .t {font-weight: 600; margin-bottom: .2rem;}
.step .d {font-size: .9rem; line-height: 1.5; color: rgba(232,230,225,.68);}
.card-head {display: flex; align-items: baseline; gap: .5rem; flex-wrap: wrap; margin-bottom: .15rem;}
.card-head .dot {width: .6rem; height: .6rem; border-radius: 50%; align-self: center;}
.card-head .name {font-weight: 700; font-size: 1.05rem;}
.card-head .role {font-size: .8rem; color: rgba(232,230,225,.55);}
[class*="st-key-card_"] [data-testid="stMetricValue"] {font-size: 1.45rem;}
[class*="st-key-card_"] [data-testid="stMetricLabel"] p {font-size: .82rem; color: rgba(232,230,225,.62);}
.st-key-card_harx {border-top: 3px solid #1d9e75 !important;}
.st-key-card_lgbm {border-top: 3px solid #7f77dd !important;}
.st-key-card_fixed {border-top: 3px solid #b4b2a9 !important;}
.st-key-card_own {border-top: 3px solid #d4a72c !important;}
section[data-testid="stSidebar"] {background: #0f1115 !important; border-right: none !important;}
[data-testid="stSidebarContent"] {height: auto !important; max-height: calc(100vh - 1.5rem); margin: .75rem;
                                  width: calc(100% - 1.5rem) !important; box-sizing: border-box;
                                  background: #14171d; border: 1px solid rgba(255,255,255,.07);
                                  border-radius: 14px;}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {padding: .4rem 0 1rem;}
section[data-testid="stSidebar"] > div:not([data-testid]) {border: none !important; box-shadow: none !important;
                                                            background: transparent !important;}
[data-testid="stSidebarResizeHandle"] {background-image: none !important;}
[data-testid="stSidebar"] .side-title {font-size: .78rem; font-weight: 600; letter-spacing: .04em;
                                       color: rgba(232,230,225,.55); margin: .2rem 0 .4rem;}
[data-testid="stSidebar"] .side-note {font-size: .8rem; line-height: 1.45; color: rgba(232,230,225,.5);
                                      border-top: 1px solid rgba(255,255,255,.08); padding-top: .8rem;
                                      margin-top: .6rem;}
@media (min-width: 641px) {
  /* laptop: the sidebar card runs the full height of the window */
  [data-testid="stSidebarContent"] {height: calc(100vh - 1.5rem) !important;}
}
@media (max-width: 640px) {
  .block-container {padding: 3.6rem .85rem 2.5rem;}
  .page-head {margin-bottom: .8rem;}
  .page-head .sub {font-size: .92rem;}
  h3 {font-size: 1.15rem !important; padding-top: .6rem !important;}
  .grid.tiles {grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem;}
  .grid.steps {grid-template-columns: 1fr; gap: .7rem;}
  .step {flex-direction: row; gap: .7rem;}
  .tile {padding: .65rem .75rem;}
  .tile .value {font-size: 1.3rem;}
  .tile .note, .tile .label {font-size: .78rem;}
  [data-testid="stAlert"] p {font-size: .85rem;}
  [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {font-size: .92rem;}
  [data-testid="stVerticalBlock"] {gap: .6rem;}
  /* keep side-by-side numbers side by side inside cards and the outcome row */
  [class*="st-key-card_"] [data-testid="stHorizontalBlock"],
  .st-key-outcome [data-testid="stHorizontalBlock"] {flex-wrap: nowrap !important; gap: .5rem;}
  [class*="st-key-card_"] [data-testid="stColumn"],
  .st-key-outcome [data-testid="stColumn"] {min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;}
  [class*="st-key-card_"] [data-testid="stMetricValue"] {font-size: 1.2rem;}
  .st-key-outcome [data-testid="stMetricValue"] {font-size: 1.1rem;}
  .st-key-outcome [data-testid="stMetricLabel"] p {font-size: .75rem;}
}
</style>
"""


def style():
    """Page-wide look: a few CSS rules on top of the theme in .streamlit/config.toml."""
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, sub, tags=()):
    """Page title, one line of explanation, and optional tags: (text, kind) with kind plain/news/ok/bad."""
    chips = "".join(f'<span class="tag tag-{kind}">{escape(text)}</span>' for text, kind in tags)
    st.markdown(f'<div class="page-head"><div class="title">{escape(title)}</div><p class="sub">{escape(sub)}</p>'
                f'{chips}</div>', unsafe_allow_html=True)


def tiles(items):
    """Headline numbers in one grid (4 across on a laptop, 2 on a phone). items: (label, value, note)."""
    cells = "".join(f'<div class="tile"><div class="label">{escape(label)}</div><div class="value">'
                    f'{escape(value)}</div><div class="note">{escape(note)}</div></div>'
                    for label, value, note in items)
    st.markdown(f'<div class="grid tiles">{cells}</div>', unsafe_allow_html=True)


def steps(items):
    """Numbered steps in one grid (3 across on a laptop, stacked on a phone). items: (title, text)."""
    cells = "".join(f'<div class="step"><div class="n">{i}</div><div><div class="t">{escape(title)}</div>'
                    f'<div class="d">{escape(text)}</div></div></div>' for i, (title, text) in enumerate(items, 1))
    st.markdown(f'<div class="grid steps">{cells}</div>', unsafe_allow_html=True)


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
        st.markdown('<div class="side-title">YOUR TRADE</div>', unsafe_allow_html=True)
        s = {"balance": field("Account balance (USD)", "balance", min_value=100.0, step=500.0, format="%.0f"),
             "risk_pct": field("Risk per trade (%)", "risk_pct", min_value=0.1, max_value=10.0, step=0.1),
             "k": field("Stop multiple k (stop = k x forecast move)", "k", min_value=0.5, step=0.5)}
        with st.expander("Broker details", expanded=False):
            s.update({"contract": field("Contract size (oz per lot)", "contract", min_value=1.0, step=1.0),
                      "lot_step": field("Lot step", "lot_step", min_value=0.001, step=0.01, format="%.3f"),
                      "min_lot": field("Minimum lot", "min_lot", min_value=0.001, step=0.01, format="%.3f")})
        st.markdown('<div class="side-note">Lot sizes use only the numbers above, never a connected trading '
                    'account. Educational tool; not advice.</div>', unsafe_allow_html=True)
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
        st.markdown(f'<span class="tag tag-news">{escape(e.event_type)}</span> {both_clocks(e.release_utc)}',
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
