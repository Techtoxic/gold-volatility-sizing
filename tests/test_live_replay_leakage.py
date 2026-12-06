"""Replay leakage test (lead request): a forecast made at time T must be identical when every bar after T is
removed, and when every bar after T is replaced by noise. The fake terminal returns ALL bars whatever window is
asked for (worst case), so the test checks the code's own cut-off, not the terminal's."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from volsize import live, mt5_feed
from volsize.config import load_config
from volsize.data.clock import scheduled_hours
from volsize.features.build import FEATURES
from volsize.models.har import HAR_COLUMNS, NY_HOURS

T = pd.Timestamp("2026-12-02 15:59:05", tz="UTC")       # Wednesday, forecast for 16:00-17:00 UTC


def minute_bars_around(t, seed=0):
    hours = scheduled_hours(t - pd.Timedelta(days=23), t + pd.Timedelta(hours=6))
    minutes = pd.DatetimeIndex(np.concatenate([pd.date_range(h, periods=60, freq="min") for h in hours]))
    rng = np.random.default_rng(seed)
    close = 4000 * np.exp(np.cumsum(rng.normal(0, 4e-4, len(minutes))))
    return pd.DataFrame({"ts_utc": minutes, "open": close, "high": close * 1.0002, "low": close * 0.9998,
                         "close": close})


def fake_terminal(monkeypatch, bars):
    seconds = (bars["ts_utc"] - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    rates = pd.DataFrame({"time": seconds, "open": bars["open"],
                          "high": bars["high"], "low": bars["low"], "close": bars["close"]})
    monkeypatch.setattr(mt5_feed.mt5, "copy_rates_range", lambda *a, **k: rates)


def small_models():
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(400, len(FEATURES))), columns=FEATURES)
    x["ny_hour_next"] = rng.integers(0, 24, 400)
    booster = lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 7}, lgb.Dataset(x, x["ln_rv_h"]),
                        num_boost_round=20)
    n_beta = 1 + len(HAR_COLUMNS) + len(NY_HOURS[1:]) + 3
    return {"lgbm": {"booster": booster, "meta": {"smearing_factor": 1.1, "best_iteration": 20}},
            "harx": {"fitted": {"beta": rng.normal(0, 0.3, n_beta), "smear": 1.2}, "meta": {}}}


def forecast(monkeypatch, bars):
    cfg = load_config("configs/config_ext.yaml")
    cfg["live"]["sizing_model"] = "harx"
    events = pd.DataFrame({"event_type": ["CPI"], "release_utc": pd.to_datetime(["2026-12-10 13:30"], utc=True)})
    fake_terminal(monkeypatch, bars)
    record, reason = live.make_forecast(cfg, small_models(), events, T, T.floor("h"))
    assert record is not None, reason
    return record


def test_replay_forecast_is_identical_without_bars_after_t(monkeypatch):
    bars = minute_bars_around(T)
    full = forecast(monkeypatch, bars)
    cut = forecast(monkeypatch, bars[bars["ts_utc"] < T.floor("min")])
    noisy = bars.copy()
    after = noisy["ts_utc"] >= T.floor("min")
    noisy.loc[after, ["open", "high", "low", "close"]] *= np.random.default_rng(9).uniform(0.9, 1.1, (after.sum(), 1))
    perturbed = forecast(monkeypatch, noisy)
    for col in ("ln_rv_harx", "ln_rv_lgbm", "variance_harx", "variance_lgbm", "price_at_decision"):
        assert full[col] == cut[col] == perturbed[col], col
    assert pd.Timestamp(full["bars_used_until_utc"]) < T.floor("h") + pd.Timedelta(minutes=59)
