# Phase 1: Data

Status: built; stopped at the end-of-Phase-1 checkpoint. One open decision for the lead (bad prints near releases).

## What was built

| Command | Module | Writes |
|---|---|---|
| `load` | `data/load_histdata.py`, `data/coverage.py` | `data/interim/minutes_raw.parquet`, `reports/tables/coverage_minutes.csv` |
| `calendar` | `data/calendar.py` | `data/processed/us_events.csv`, `reports/tables/calendar_dropped_dates.csv` |
| `clock-check` | `data/clock.py` | `reports/tables/clock_check*.csv`, `reports/figures/clock_check.png` |
| `clean` | `data/clean.py`, `data/coverage.py` | `data/interim/minutes_clean.parquet`, `data/interim/bad_prints.parquet`, `reports/tables/cleaning_counts.csv`, `reports/tables/coverage_hours.csv`, `reports/figures/coverage_by_month.png` |

Tests: `tests/test_data_phase1.py` (21 tests); `pytest`: 29 passed.

## Commands to reproduce

Needs the six HistData zips in `data/raw/histdata/`, the two BLS archive pages saved by hand in `data/raw/calendar/`
(`bls_empsit_archive.htm`, `bls_cpi_archive.htm`) and `FRED_API_KEY` in the environment.

```powershell
.venv\Scripts\python -m volsize load
.venv\Scripts\python -m volsize calendar
.venv\Scripts\python -m volsize clock-check
.venv\Scripts\python -m volsize clean
.venv\Scripts\python -m pytest
```

## Key results

**Clock (approved): rule B, HistData + 5 h = London local time.** Main evidence (`clock_check_timetable.csv`):
daily break at 17:00 New York on 0.905 of days under B (A 0.404, C 0.849); Sunday open at 18:00 New York 0.940
(A 0.408, C 0.877). A fails in UK summer, C in the US-summer/UK-winter weeks. Release days (`clock_check_summary.csv`,
141 NFP/CPI days with data): biggest minute 0-5 min after 08:30 New York 0.695 under B; an hour off (+/-60) 0.021.

**Raw data** (`coverage_minutes.csv`, `cleaning_counts.csv`): 2,079,577 rows; 360 exact duplicate rows (HistData
19:00-19:59 repeated on the Sunday the UK leaves summer time, every year), dropped; no bad prices; 1,441 bad prints
removed by the brief's rule; 2,077,776 clean bars.

**Coverage** (`coverage_hours.csv`, `coverage_by_month.png`): 0 bars outside the scheduled grid. Share of scheduled
hours valid: 0.980, 0.980, 0.981, 0.988, **0.860**, 0.983 for 2019-2024. The 2023 holes are in the M1 files:
Feb-Jul 2023 share valid 0.896, 0.723, 0.688, 0.711, 0.716, 0.726, with 37-109 isolated missing hours a month.

**Calendar** (`us_events.csv`): 191 events = 72 NFP + 72 CPI (FRED dates confirmed by BLS) + 47 FOMC (8 a year,
7 in 2020). 8 FRED dates dropped (not BLS releases, `calendar_dropped_dates.csv`). 10 hand checks in DECISIONS.md.

## Open issues

1. **Bad prints near releases (needs the lead's decision).** 86 of the 1,441 removed bars lie within -2..+5 min of a
   scheduled release (about 1 expected by chance). They are real release moves. Recommended fix: do not apply the
   bad-print rule within a fixed window around scheduled release times (known in advance, so no look-ahead).
2. Release times (08:30, 14:00) come from the brief; the archive pages give dates only. The clock check supports
   08:30.

## Final state (after the lead's decisions, 2026-12-06)

- Clock rule B approved and applied. Calendar confirmed by BLS (191 events), 10 hand checks logged.
- Bad prints: release exemption (-2..+10 min, 120 bars protected under the brief's rule), then a diagnostic
  (`python -m volsize bad-print-check`) showed every rule tested cuts real moves (clusters at the opens; 1.3-4.1% of
  RV^2 under 8x). **Lead decision: no bad-print removal in the main pipeline** (departure from brief 5.1). The strict
  rule with a 5 bp floor is kept for one pre-declared Phase 3 sensitivity check on 2019-2023 baselines.
- `clean` now keeps 2,079,217 bars (raw minus the 360 duplicates). Coverage shares unchanged.
