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
        "sizing_model": "harx", "forecast_move_usd": 10.0, "move_usd_harx": 10.0, "move_usd_lgbm": 12.0,
        "news_in_target_hour": ""})
    at = _run(tmp_path, monkeypatch)
    lots = [m.value for m in at.metric if m.label == "Lots"]
    moves = [m.value for m in at.metric if m.label == "Forecast move F"]
    assert moves == ["$10.00", "$12.00"]                      # HAR-X first (sizes the lots), LightGBM beside
    assert lots == ["0.05", "0.04"]                          # 10,000 x 1% / $20 = 5 oz; / $24 = 4.2 oz -> 0.04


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


def test_no_live_folder_explains_instead_of_error(tmp_path, monkeypatch):
    """The hosted copy has no live folder: the page explains where live mode runs, with no error and no lot size."""
    at = _run(tmp_path / "missing", monkeypatch)
    assert not at.error
    assert any("MetaTrader 5 price feed" in m.value for m in at.markdown)
    assert len(at.metric) == 0


REPLAY = str(Path(__file__).resolve().parents[1] / "app" / "replay_page.py")


def test_replay_page_reproduces_the_brief_worked_example():
    if not (Path(REPLAY).parent / "data" / "replay_hours.parquet").exists():
        import pytest
        pytest.skip("app data not built")
    at = AppTest.from_file(REPLAY, default_timeout=60)
    at.run()
    assert not at.exception
    assert any("Educational tool" in w.value for w in at.warning)          # disclaimer visible
    at.number_input(key="balance").set_value(2000.0).run()
    override = [n for n in at.number_input if n.label.startswith("Your own forecast")][0]
    override.set_value(5.0).run()
    assert [m.value for m in at.metric if m.label.startswith("Stop")] == ["$10.00"]
    assert any(x.value == "Trade 0.02 lots" for x in at.success)
    override = [n for n in at.number_input if n.label.startswith("Your own forecast")][0]
    override.set_value(15.0).run()
    assert any(x.value == "Even 0.01 lots risks 1.5%: skip, or accept the higher risk" for x in at.error)
