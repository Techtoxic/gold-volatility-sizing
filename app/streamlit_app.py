"""Safer position sizing with volatility forecasts: the Streamlit app (brief section 9).

Run:  streamlit run app/streamlit_app.py
Pages: "Replay a past hour" (precomputed 2024 and 2025-26 test hours from app/data/) and "Live" (reads the files
that `python -m volsize --config configs/config_ext.yaml live` writes; only works on the machine running it).
"""

import streamlit as st

st.set_page_config(page_title="Gold volatility and lot size", layout="wide")
page = st.navigation([st.Page("replay_page.py", title="Replay a past hour", default=True),
                      st.Page("live_app.py", title="Live")])
page.run()
