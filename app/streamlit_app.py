"""Safer position sizing with volatility forecasts: the Streamlit app (brief section 9).

Run:  streamlit run app/streamlit_app.py
Pages: "About the tests" (what the app does and what the 2024 and 2025-26 tests found), "Replay a past hour" (precomputed 2024 and 2025-26 test hours from app/data/) and "Live" (reads the files
that `python -m volsize --config configs/config_ext.yaml live` writes; only works on the machine running it).
"""

from pathlib import Path

import streamlit as st

from common import style

st.set_page_config(page_title="Gold volatility and lot size", layout="wide", page_icon=":material/monitoring:")
style()
st.logo(str(Path(__file__).parent / "logo.svg"), size="large")
page = st.navigation([st.Page("tests_page.py", title="About the tests", default=True),
                      st.Page("replay_page.py", title="Replay a past hour"),
                      st.Page("live_app.py", title="Live")])
page.run()
