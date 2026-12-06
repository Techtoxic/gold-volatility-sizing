"""Phase 1 tests: reading the zips, raw problem counts, calendar parsing and the clock candidates.

All tests use tiny hand-made inputs, so they run without the real data.
"""

import zipfile
from datetime import date

import numpy as np
import pandas as pd
import pytest

from volsize.data.calendar import (
    fred_dates, make_events, month_number, parse_fomc_current_page, parse_fomc_historical_page,
)
from volsize.data.clock import clock_state, minute_returns, to_utc
from volsize.data.coverage import raw_problem_flags
from volsize.data.load_histdata import read_zip


# ---------- load ----------

def test_read_zip_parses_histdata_rows(tmp_path):
    path = tmp_path / "HISTDATA_COM_ASCII_XAUUSD_M1_2019.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("DAT_ASCII_XAUUSD_M1_2019.csv",
                    "20190101 180000;1282.295;1282.345;1281.948;1281.955;0\n"
                    "20190101 180100;1281.948;1282.248;1281.848;1281.848;0\n")
        zf.writestr("DAT_ASCII_XAUUSD_M1_2019.txt", "status")
    df = read_zip(path)
    assert list(df["ts_hd"]) == [pd.Timestamp("2019-01-01 18:00"), pd.Timestamp("2019-01-01 18:01")]
    assert df["close"].tolist() == [1281.955, 1281.848]


def test_read_zip_rejects_short_rows(tmp_path):
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("DAT_ASCII_XAUUSD_M1_2019.csv", "20190101 180000;1;1;1\n")
    with pytest.raises(ValueError):
        read_zip(path)


# ---------- raw problem counts ----------

def test_raw_problem_flags():
    ts = pd.to_datetime(["2019-01-01 18:00", "2019-01-01 18:01", "2019-01-01 18:01", "2019-01-01 18:00",
                         "2019-01-01 18:02"])
    bars = pd.DataFrame({
        "ts_hd": ts, "file_row": range(5),
        "open": [1, 1, 1, 1, 1.0], "high": [2, 2, 2, 2, 0.5], "low": [0.5, 0.5, 0.5, 0.5, 1.0],
        "close": [1, 1, 1, 0, 1.0],
    })
    f = raw_problem_flags(bars)
    assert f["duplicate"].tolist() == [False, False, True, True, False]
    assert f["out_of_order"].tolist() == [False, False, False, True, False]
    assert f["non_positive"].tolist() == [False, False, False, True, False]
    assert f["high_lt_low"].tolist() == [False, False, False, False, True]


# ---------- calendar ----------

def test_month_number_handles_two_month_meetings():
    assert month_number("January") == 1
    assert month_number("Apr/May") == 5
    assert month_number("April/May") == 5


def test_fred_dates_filters_years():
    reply = {"release_dates": [{"date": "2018-12-07"}, {"date": "2019-01-04"}, {"date": "2025-01-10"}]}
    assert fred_dates(reply, {2019}) == [date(2019, 1, 4)]


CURRENT_PAGE = """
<h4>2021 FOMC Meetings</h4>
<div class="fomc-meeting__month col-xs-5"><strong>January</strong></div>
<div class="fomc-meeting__date col-xs-4">26-27</div>
<div class="fomc-meeting__month col-xs-5"><strong>March</strong></div>
<div class="fomc-meeting__date col-xs-4">16-17*</div>
<div class="fomc-meeting__month col-xs-5"><strong>Apr/May</strong></div>
<div class="fomc-meeting__date col-xs-4">30-1</div>
<div class="fomc-meeting__month col-xs-5"><strong>August</strong></div>
<div class="fomc-meeting__date col-xs-4">22 (notation vote)</div>
<h4>2022 FOMC Meetings</h4>
<div class="fomc-meeting__month col-xs-5"><strong>January</strong></div>
<div class="fomc-meeting__date col-xs-4">25-26</div>
"""


def test_parse_current_fomc_page_keeps_only_scheduled_meetings():
    found = parse_fomc_current_page(CURRENT_PAGE)
    assert found[2021] == [date(2021, 1, 27), date(2021, 3, 17), date(2021, 5, 1)]
    assert found[2022] == [date(2022, 1, 26)]


HISTORICAL_PAGE = """
<h5>January 28-29 Meeting - 2020</h5>
<h5>March 2 (unscheduled) Meeting - 2020</h5>
<h5>March 17-18 (cancelled) Meeting - 2020</h5>
<h5>March 19 (notation vote) - 2020</h5>
<h5>April/May 30-1 Meeting - 2020</h5>
<p>Press Conference - 2020</p>
"""


def test_parse_historical_fomc_page_skips_unscheduled_cancelled_and_votes():
    assert parse_fomc_historical_page(HISTORICAL_PAGE, 2020) == [date(2020, 1, 29), date(2020, 5, 1)]


def test_make_events_converts_new_york_to_utc_with_daylight_saving():
    rows = make_events("NFP", [date(2024, 1, 5), date(2024, 7, 5)], "08:30", "src")
    assert rows[0]["release_utc"] == "2024-01-05T13:30:00+00:00"  # New York winter, UTC-5
    assert rows[1]["release_utc"] == "2024-07-05T12:30:00+00:00"  # New York summer, UTC-4


# ---------- clock ----------

def _utc(candidate, text):
    return to_utc(pd.Series(pd.to_datetime([text])), candidate).iloc[0]


def test_clock_candidates_agree_in_winter():
    for cand in ("A_fixed_utc_minus5", "B_london_minus5", "C_new_york_local"):
        assert _utc(cand, "2024-01-05 08:30") == pd.Timestamp("2024-01-05 13:30", tz="UTC")


def test_clock_candidates_in_summer_and_mismatch_weeks():
    # July: US and UK both on summer time. A stays at +5 h; B and C move to +4 h.
    assert _utc("A_fixed_utc_minus5", "2024-07-05 08:30") == pd.Timestamp("2024-07-05 13:30", tz="UTC")
    assert _utc("B_london_minus5", "2024-07-05 08:30") == pd.Timestamp("2024-07-05 12:30", tz="UTC")
    assert _utc("C_new_york_local", "2024-07-05 08:30") == pd.Timestamp("2024-07-05 12:30", tz="UTC")
    # 1 Nov 2024: UK back on winter time, US still on summer time. Only C moves.
    assert _utc("B_london_minus5", "2024-11-01 08:30") == pd.Timestamp("2024-11-01 13:30", tz="UTC")
    assert _utc("C_new_york_local", "2024-11-01 08:30") == pd.Timestamp("2024-11-01 12:30", tz="UTC")


def test_clock_state_labels():
    assert clock_state(pd.Timestamp("2024-01-05 12:00", tz="UTC")) == "US winter / UK winter"
    assert clock_state(pd.Timestamp("2024-11-01 12:00", tz="UTC")) == "US summer / UK winter"
    assert clock_state(pd.Timestamp("2024-07-05 12:00", tz="UTC")) == "US summer / UK summer"


def test_minute_returns_need_a_one_minute_gap_and_drop_exact_duplicates():
    bars = pd.DataFrame({
        "ts_hd": pd.to_datetime(["2019-01-02 10:00", "2019-01-02 10:01", "2019-01-02 10:01", "2019-01-02 10:03"]),
        "open": [1, 1, 1, 1.0], "high": [1, 1, 1, 1.0], "low": [1, 1, 1, 1.0], "close": [100, 101, 101, 102.0],
    })
    out = minute_returns(bars)
    assert len(out) == 3                                    # the exact duplicate is gone
    assert np.isnan(out["abs_ret"].iloc[0])                 # no previous bar
    assert out["abs_ret"].iloc[1] == pytest.approx(np.log(101 / 100))
    assert np.isnan(out["abs_ret"].iloc[2])                 # 10:01 -> 10:03 is a two-minute gap
