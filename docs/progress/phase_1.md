# Phase 1: Data (in progress, stopped at the clock checkpoint, brief 4.2 step 5)

## Built so far

- `python -m volsize load` (`src/volsize/data/load_histdata.py`, `coverage.py`): reads the six zips without
  unpacking, writes `data/interim/minutes_raw.parquet` (2,079,577 minute bars) and
  `reports/tables/coverage_minutes.csv` (rows and raw problem counts per HistData month).
- `python -m volsize calendar` (`calendar.py`): NFP and CPI dates from the FRED API (release ids 50 and 10),
  FOMC from the Fed calendar pages, written to `data/processed/us_events.csv` (199 events, not final: see open
  issues).
- `python -m volsize clock-check` (`clock.py`): tests three candidate clocks on NFP and CPI days and on the market
  timetable. Writes `reports/tables/clock_check.csv` (per day and candidate), `clock_check_summary.csv`,
  `clock_check_timetable.csv`, `clock_check_timetable_days.csv` and `reports/figures/clock_check.png`.
- Tests: `tests/test_data_phase1.py` (12 tests); `pytest`: 20 passed.

## Commands to reproduce

```powershell
.venv\Scripts\python -m volsize load
.venv\Scripts\python -m volsize calendar      # needs FRED_API_KEY in the environment
.venv\Scripts\python -m volsize clock-check
.venv\Scripts\python -m pytest
```

## Key results so far

Raw data (`coverage_minutes.csv`): 360 duplicate rows (exact copies of one hour every October), 6 out-of-order
rows (same cause), no non-positive prices, no high < low. February-July 2023 has clearly fewer rows
(19,311-24,746 per month against 27,000-31,800 elsewhere), consistent with the known holes.

Clock check (`clock_check_summary.csv`, confirmed release dates with data, 133 days):

| Candidate | Share at exactly 08:30 NY | Within 0-5 min | At +60 min | UK-summer days at 08:30 | Mismatch-week days at 08:30 |
|---|---|---|---|---|---|
| A fixed UTC-5 | 0.203 | 0.278 | 0.368 | 0.000 (80 days) | 0.444 (9 days) |
| B HistData+5h = London | 0.519 | 0.692 | 0.015 | 0.525 (80 days) | 0.444 (9 days) |
| C New York local | 0.489 | 0.654 | 0.015 | 0.525 (80 days) | 0.000 (9 days) |

Market timetable (`clock_check_timetable.csv`), share of days as expected:

| Candidate | Daily break at 17:00 NY: all / UK summer / mismatch | Week open at 18:00 NY: all / UK summer / mismatch |
|---|---|---|
| A | 0.404 / 0.035 / 0.833 | 0.408 / 0.000 / 0.952 |
| B | 0.905 / 0.879 / 0.833 | 0.940 / 0.918 / 0.952 |
| C | 0.849 / 0.879 / 0.000 | 0.877 / 0.918 / 0.000 |

## Open issues

1. Lead to approve the clock rule (recommendation: B).
2. FRED lists 8 extra NFP/CPI dates; the BLS archive pages are needed to confirm (BLS blocks scripts).
3. Still to do after approval: `clean` (exact duplicates, bad prints, hours in UTC), coverage by month in UTC with
   missing hours and bad-print counts, the 2023 holes report, 10 hand-checked calendar dates.
