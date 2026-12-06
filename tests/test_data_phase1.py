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


# ---------- calendar: BLS confirmation ----------

from volsize.data.calendar import bls_release_dates, confirm_with_bls  # noqa: E402


def test_bls_release_dates_reads_dates_from_links():
    html = ('<a href="https://www.bls.gov/news.release/archives/empsit_01042019.htm">December 2018</a>'
            '<a href="https://www.bls.gov/news.release/archives/empsit_01042019.pdf">PDF</a>'
            '<a href="https://www.bls.gov/news.release/archives/empsit_02012019.htm">January 2019</a>')
    assert bls_release_dates(html, "empsit") == [date(2019, 1, 4), date(2019, 2, 1)]


def test_confirm_with_bls_drops_fred_extras_and_refuses_gaps():
    fred = [date(2019, 2, 11), date(2019, 2, 13)]
    confirmed, dropped = confirm_with_bls(fred, [date(2019, 2, 13)], {2019})
    assert confirmed == [date(2019, 2, 13)] and dropped == [date(2019, 2, 11)]
    with pytest.raises(ValueError):
        confirm_with_bls([date(2019, 2, 13)], [date(2019, 2, 13), date(2019, 3, 12)], {2019})


# ---------- scheduled hours ----------

from volsize.data.clock import scheduled_hours  # noqa: E402


def test_scheduled_hours_follow_new_york_timetable():
    # Week of 2024-01-07 (US winter, New York = UTC-5): opens Sunday 18:00 NY = 23:00 UTC.
    hours = scheduled_hours("2024-01-07 00:00", "2024-01-13 00:00")
    assert hours[0] == pd.Timestamp("2024-01-07 23:00", tz="UTC")
    assert pd.Timestamp("2024-01-08 22:00", tz="UTC") not in hours      # 17:00 NY daily break
    assert pd.Timestamp("2024-01-08 21:00", tz="UTC") in hours          # 16:00 NY
    assert hours[-1] == pd.Timestamp("2024-01-12 21:00", tz="UTC")      # Friday 16:00 NY is the last hour
    assert len(hours) == 5 * 23                                         # 23 hours a day, 5 sessions


def test_scheduled_hours_shift_with_us_daylight_saving():
    # 2024-07-07: New York = UTC-4, so Sunday 18:00 NY = 22:00 UTC and the break is 21:00 UTC.
    hours = scheduled_hours("2024-07-07 00:00", "2024-07-09 00:00")
    assert hours[0] == pd.Timestamp("2024-07-07 22:00", tz="UTC")
    assert pd.Timestamp("2024-07-08 21:00", tz="UTC") not in hours


# ---------- cleaning ----------

from volsize.data.clean import find_bad_prints, valid_returns  # noqa: E402
from volsize.data.coverage import hourly_counts  # noqa: E402


def _minute_bars(closes, start="2019-01-02 10:00"):
    ts = pd.date_range(start, periods=len(closes), freq="min", tz="UTC")
    return pd.DataFrame({"ts_utc": ts, "close": np.asarray(closes, dtype=float)})


def _quiet_path(n, seed=0):
    rng = np.random.default_rng(seed)
    return 1000 * np.exp(np.cumsum(rng.choice([-1e-4, 1e-4], size=n)))


def test_bad_print_spike_that_reverses_is_removed():
    closes = _quiet_path(70)
    closes[65] = closes[64] * 1.01      # +1% spike (about 100x the usual move); bar 66 is back near the old level
    flags = find_bad_prints(_minute_bars(closes))
    assert flags.tolist() == [i == 65 for i in range(70)]


def test_jump_that_does_not_reverse_is_kept():
    closes = _quiet_path(70)
    closes[65:] = closes[65:] * 1.01    # a genuine level shift: no reversal
    assert not find_bad_prints(_minute_bars(closes)).any()


def test_last_bar_of_an_hour_is_judged_with_its_own_hour_only():
    closes = _quiet_path(70)            # starts 10:00, so bar 59 is 10:59 and bar 60 is 11:00
    closes[59] = closes[58] * 1.01      # spike in the hour's last minute, reversed at 11:00
    assert not find_bad_prints(_minute_bars(closes)).any()


def test_need_sixty_previous_valid_returns():
    closes = _quiet_path(30)
    closes[20] = closes[19] * 1.01
    assert not find_bad_prints(_minute_bars(closes)).any()


def test_hourly_counts_use_returns_that_belong_to_bar_start_hour():
    bars = _minute_bars([100, 101, 102], start="2019-01-02 10:59")   # 10:59, 11:00, 11:01
    counts = hourly_counts(bars)
    assert counts.loc[pd.Timestamp("2019-01-02 10:00", tz="UTC"), "n_returns"] == 0
    assert counts.loc[pd.Timestamp("2019-01-02 11:00", tz="UTC"), "n_returns"] == 2
    assert valid_returns(bars["ts_utc"], bars["close"]).notna().sum() == 2


from volsize.data.clean import near_releases  # noqa: E402


def test_release_window_covers_two_minutes_before_to_ten_after():
    release = pd.Series(pd.to_datetime(["2024-01-05 13:30"], utc=True))
    ts = pd.Series(pd.to_datetime(["2024-01-05 13:27", "2024-01-05 13:28", "2024-01-05 13:30",
                                   "2024-01-05 13:40", "2024-01-05 13:41"], utc=True))
    assert near_releases(ts, release, 2, 10).tolist() == [False, True, True, True, False]


def test_bad_print_floor_spares_small_moves():
    closes = np.full(70, 1000.0)          # flat quotes: the past median |return| is zero
    closes[65] = 1000.1                    # a 1 bp blip that reverses at once
    bars = _minute_bars(closes)
    assert find_bad_prints(bars).iloc[65]                                   # without a floor it is "bad"
    assert not find_bad_prints(bars, min_abs_return=0.0005).any()          # 5 bp floor spares it


def test_main_pipeline_removes_no_bad_prints():
    from volsize.config import load_config
    from volsize.data.clean import clean_bars, resolve_rule

    cfg = load_config()
    assert cfg["bad_print_rule"] == "none" and resolve_rule(cfg, "none") is None
    closes = _quiet_path(70)
    closes[65] = closes[64] * 1.01
    raw = pd.DataFrame({"ts_hd": pd.date_range("2019-01-02 05:00", periods=70, freq="min"), "file_row": range(70),
                        "open": closes, "high": closes, "low": closes, "close": closes})
    clean, removed, counts = clean_bars(raw, cfg, rule=None)
    assert len(clean) == 70 and len(removed) == 0 and counts["bad_prints_removed"] == 0


from volsize.data.clean import merge_split_minutes  # noqa: E402


def test_split_minute_is_rebuilt_from_its_pieces_in_file_order():
    """HistData 2026 pattern: 10:00, 10:01, 10:00, 10:01. Each minute: first open, max high, min low, last close."""
    t = pd.to_datetime(["2026-06-29 10:00", "2026-06-29 10:01", "2026-06-29 10:00", "2026-06-29 10:01",
                        "2026-06-29 10:02"])
    bars = pd.DataFrame({"ts_hd": t, "open": [1.0, 5.0, 3.0, 6.0, 7.0], "high": [4.0, 5.0, 3.5, 9.0, 7.0],
                         "low": [0.5, 5.0, 3.0, 2.0, 7.0], "close": [2.0, 5.0, 3.2, 8.0, 7.0],
                         "volume": 0, "source_file": "f.zip", "file_row": range(5)})
    out, n = merge_split_minutes(bars)
    assert n == 2 and len(out) == 3
    m0 = out[out["ts_hd"] == t[0]].iloc[0]
    m1 = out[out["ts_hd"] == t[1]].iloc[0]
    assert (m0["open"], m0["high"], m0["low"], m0["close"]) == (1.0, 4.0, 0.5, 3.2)
    assert (m1["open"], m1["high"], m1["low"], m1["close"]) == (5.0, 9.0, 2.0, 8.0)
    assert list(out["ts_hd"]) == list(t[[0, 1, 4]])


def test_split_minute_across_two_files_stops():
    t = pd.to_datetime(["2026-06-30 23:59", "2026-06-30 23:59"])
    bars = pd.DataFrame({"ts_hd": t, "open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0],
                         "close": [1.0, 2.0], "volume": 0, "source_file": ["a.zip", "b.zip"], "file_row": [0, 1]})
    with pytest.raises(ValueError):
        merge_split_minutes(bars)
