"""The live page renders every state without errors (Streamlit AppTest, temporary live folder)."""

import json
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from volsize.live import FORECAST_COLUMNS, append_row

APP = str(Path(__file__).resolve().parents[1] / "app" / "live_app.py")


def _status(folder, state, now):
    (folder / "status.json").write_text(json.dumps({"now_utc": now.isoformat(), "state": state,
                                                    "message": f"state {state}"}), encoding="utf-8")


def _run(folder, monkeypatch):
    monkeypatch.setenv("VOLSIZE_LIVE_DIR", str(folder))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    return at


def test_open_market_shows_forecast_and_lot_size(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    hour = now.floor("h")
    _status(tmp_path, "open", now)
    append_row(tmp_path / "forecasts.csv", FORECAST_COLUMNS, {
        "made_utc": (hour - pd.Timedelta(seconds=55)).isoformat(), "target_hour_utc": hour.isoformat(),
        "target_hour_new_york": "x", "target_hour_nairobi": "y", "price_at_decision": 4000.0,
        "forecast_move_usd": 10.0, "news_in_target_hour": ""})
    at = _run(tmp_path, monkeypatch)
    values = {m.label: m.value for m in at.metric}
    assert values["Forecast move this hour"] == "$10.00"
    assert values["Stop distance"] == "$20.00"
    assert values["Lot size (rounded down)"] == "0.05"          # 10,000 x 1% / $20 = 5 oz = 0.05 lot


def test_closed_and_stale_states_show_no_lot_size(tmp_path, monkeypatch):
    now = pd.Timestamp.now(tz="UTC")
    for state in ("closed", "stale", "error"):
        _status(tmp_path, state, now)
        at = _run(tmp_path, monkeypatch)
        assert len(at.metric) == 0


def test_old_status_means_not_running(tmp_path, monkeypatch):
    _status(tmp_path, "open", pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=10))
    at = _run(tmp_path, monkeypatch)
    assert any("not running" in e.value for e in at.error)
    assert len(at.metric) == 0
