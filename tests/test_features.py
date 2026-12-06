"""Phase 2 tests: hourly RV, target alignment, rolling windows (hand-computed), calendar and news features, and a
synthetic future-perturbation test. No real data needed."""

import numpy as np
import pandas as pd
import pytest

from volsize.config import load_config
from volsize.data.clock import scheduled_hours
from volsize.features.build import (
    FEATURES, TARGET_COLUMNS, build_feature_table, calendar_features, news_features, weekly_open_before,
    window_mean_rv2,
)
from volsize.features.leakage import future_perturbation_check
from volsize.features.targets import add_target, hourly_table


@pytest.fixture
def cfg():
    return load_config()


def _bars_for_hours(hours, seed=0, skip_minutes=()):
    """Synthetic minute bars: 60 bars per given hour (minus skipped minute numbers), random-walk closes."""
    rng = np.random.default_rng(seed)
    ts = pd.DatetimeIndex([h + pd.Timedelta(minutes=m) for h in hours for m in range(60) if m not in skip_minutes])
    close = 1800 * np.exp(np.cumsum(rng.normal(0, 3e-4, len(ts))))
    return pd.DataFrame({"ts_utc": ts, "open": close, "high": close * 1.0001, "low": close * 0.9999,
                         "close": close})


# ---------- hourly table and target ----------

def test_rv_scales_to_a_full_hour_and_needs_45_returns(cfg):
    h = pd.Timestamp("2021-03-02 10:00", tz="UTC")                        # Tuesday, scheduled
    ts = pd.date_range(h - pd.Timedelta(minutes=1), periods=51, freq="min")  # 09:59 then 10:00-10:49
    close = 100 * np.exp(np.r_[0, np.cumsum(np.full(50, 0.001))])          # every return = 0.001
    bars = pd.DataFrame({"ts_utc": ts, "open": close, "high": close, "low": close, "close": close})
    t = hourly_table(bars, cfg)
    assert t.loc[h, "n_returns"] == 50
    assert t.loc[h, "rv2"] == pytest.approx(60 / 50 * 50 * 0.001 ** 2)      # = 60 * 0.001^2
    assert np.isnan(t.loc[h, "close"])                                       # last bar 10:49: not in last 5 min
    short = bars.iloc[:45]                                                    # 44 returns in hour 10:00
    assert not hourly_table(short, cfg).loc[h, "valid"]


def test_target_is_the_next_clock_hour(cfg):
    hours = scheduled_hours("2021-03-02 08:00", "2021-03-02 12:00")
    t = hourly_table(_bars_for_hours(hours), cfg)
    target = add_target(t)
    h = pd.Timestamp("2021-03-02 09:00", tz="UTC")
    assert target.loc[h, "target_hour"] == h + pd.Timedelta(hours=1)
    assert target.loc[h, "y"] == pytest.approx(np.log(t.loc[h + pd.Timedelta(hours=1), "rv"]))
    # The hour before the daily break (16:00 NY = 21:00 UTC in March before US DST) has no target.
    assert np.isnan(add_target(t).loc[pd.Timestamp("2021-03-02 21:00", tz="UTC"), "y"])


# ---------- rolling windows, hand-computed ----------

def test_window_mean_uses_valid_hours_and_minimum_count():
    rv2 = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0])     # NaN = invalid hour
    out = window_mean_rv2(rv2, window=3, min_valid=2)
    # windows: [1], [1,2], [1,2,nan], [2,nan,4], [nan,4,5]
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(1.5)
    assert out[2] == pytest.approx(1.5)
    assert out[3] == pytest.approx(3.0)
    assert out[4] == pytest.approx(4.5)
    assert np.isnan(window_mean_rv2(rv2, window=3, min_valid=3)[3])   # only 2 valid of 3


# ---------- calendar and news ----------

def test_weekly_open_handles_daylight_saving():
    t = pd.DatetimeIndex(pd.to_datetime(["2024-03-11 14:00", "2024-03-10 21:00", "2024-03-10 23:00"], utc=True))
    out = weekly_open_before(t)
    # US DST started Sun 2024-03-10: the open at 18:00 NY that day is 22:00 UTC.
    assert out[0] == pd.Timestamp("2024-03-10 22:00", tz="UTC")
    assert out[1] == pd.Timestamp("2024-03-03 23:00", tz="UTC")   # before that open: previous Sunday (winter)
    assert out[2] == pd.Timestamp("2024-03-10 22:00", tz="UTC")


def test_calendar_features_describe_hour_h_plus_1():
    cal = calendar_features(pd.DatetimeIndex([pd.Timestamp("2024-07-05 12:00", tz="UTC")]))
    row = cal.iloc[0]
    assert row["ny_hour_next"] == 8 and row["utc_hour_next"] == 12 and row["ny_weekday_next"] == 4
    assert row["hours_since_open_next"] == pytest.approx(4 * 24 + 14)   # Sun 22:00 UTC -> Fri 12:00 UTC


def test_news_features():
    events = pd.DataFrame({"event_type": ["NFP"],
                           "release_utc": pd.to_datetime(["2024-07-05 12:30"], utc=True)})
    h = pd.DatetimeIndex(pd.to_datetime(["2024-07-05 11:00", "2024-07-05 12:00", "2024-07-02 12:00"], utc=True))
    n = news_features(h, events, cap_hours=72)
    assert n["nfp_next"].tolist() == [1, 0, 0]
    assert n["event_in_h"].tolist() == [0, 1, 0]
    # From the end of each hour: 0.5 h; no later event (capped at 72); 2 days 23.5 h = 71.5 h.
    assert n["hours_to_next_event"].tolist() == [0.5, 72.0, 71.5]


# ---------- leakage ----------

def test_no_feature_column_is_a_target_column():
    assert not set(FEATURES) & set(TARGET_COLUMNS)


def test_future_perturbation_on_synthetic_data(cfg):
    hours = scheduled_hours("2021-03-01 00:00", "2021-03-13 00:00")
    bars = _bars_for_hours(hours, seed=1)
    events = pd.DataFrame({"event_type": ["NFP"], "release_utc": pd.to_datetime(["2021-03-05 13:30"], utc=True)})
    _, feats, _ = build_feature_table(bars, events, cfg)
    assert len(feats) > 50                                # enough rows for windows to be filled
    result = future_perturbation_check(bars, events, cfg, n_times=3, seed=2)
    assert result["passed"].all()
