"""Live mode: market-closed and stale-feed handling, append-only log (no terminal needed: the feed is faked)."""

import pandas as pd

from volsize import live, mt5_feed
from volsize.config import load_config


def ts(text):
    return pd.Timestamp(text, tz="America/New_York").tz_convert("UTC")


def test_market_status_weekend_break_stale_and_open():
    fresh = lambda t: t - pd.Timedelta(minutes=1)          # noqa: E731
    state, msg = live.market_status(ts("2026-12-06 11:00"), None, 5)          # Sunday morning
    assert state == "closed" and "weekend" in msg
    state, msg = live.market_status(ts("2026-12-08 17:30"), None, 5)          # Tuesday break
    assert state == "closed" and "daily break" in msg
    state, msg = live.market_status(ts("2026-12-04 17:30"), None, 5)          # Friday after the close
    assert state == "closed" and "weekend" in msg
    now = ts("2026-12-08 10:30")
    assert live.market_status(now, fresh(now), 5)[0] == "open"
    assert live.market_status(now, now - pd.Timedelta(minutes=20), 5)[0] == "stale"   # old bar is not current
    assert live.market_status(now, None, 5)[0] == "stale"


def test_append_row_never_rewrites_earlier_rows(tmp_path):
    path = tmp_path / "log.csv"
    live.append_row(path, ["a", "b"], {"a": 1, "b": 2})
    first = path.read_text(encoding="utf-8")
    live.append_row(path, ["a", "b"], {"a": 3, "b": 4})
    assert path.read_text(encoding="utf-8").startswith(first)
    assert len(pd.read_csv(path)) == 2


def _fake_feed(monkeypatch, last_bar):
    bars = pd.DataFrame({"ts_utc": [last_bar], "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0]})
    monkeypatch.setattr(mt5_feed, "last_tick_utc", lambda *a: last_bar)
    monkeypatch.setattr(mt5_feed, "minute_bars", lambda *a: bars)


def _cfg(tmp_path):
    cfg = load_config()
    cfg["paths"] = {**cfg["paths"], "live": tmp_path}
    cfg["live"] = {"symbol": "XAUUSDc", "server_utc_offset_hours": 0, "history_days": 21, "forecast_at_second": 5,
                   "realised_delay_minutes": 2, "stale_after_minutes": 5, "poll_seconds": 15,
                   "sizing_model": "harx"}
    return cfg


def test_stale_feed_in_the_forecast_minute_writes_no_forecast(tmp_path, monkeypatch):
    now = ts("2026-12-08 10:59:10")
    _fake_feed(monkeypatch, now - pd.Timedelta(minutes=30))
    status = live.cycle(_cfg(tmp_path), None, None, now)
    assert status["state"] == "stale" and status["last_price"] is None
    assert "No forecast" in status["forecast_note"]
    assert not (tmp_path / "forecasts.csv").exists()


def test_weekend_cycle_is_closed_and_writes_nothing(tmp_path, monkeypatch):
    now = ts("2026-12-06 11:59:10")
    _fake_feed(monkeypatch, ts("2026-12-04 16:57"))
    status = live.cycle(_cfg(tmp_path), None, None, now)
    assert status["state"] == "closed"
    assert not (tmp_path / "forecasts.csv").exists()


def test_no_forecast_for_the_daily_break_hour(tmp_path, monkeypatch):
    now = ts("2026-12-08 16:59:10")                       # next hour is the 17:00-18:00 New York break
    _fake_feed(monkeypatch, now - pd.Timedelta(minutes=1))
    status = live.cycle(_cfg(tmp_path), None, None, now)
    assert status["state"] == "open" and "forecast_note" not in status
    assert not (tmp_path / "forecasts.csv").exists()
