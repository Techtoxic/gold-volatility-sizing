# Phase 2: Targets and features

Status: built; stopped at the Phase 2 checkpoint with two open questions for the lead.

## What was built

- `features/targets.py`: hourly table on the scheduled-hours grid (n_h, RV with the 60/n scaling, high, low, hourly
  close from the last 5 minutes) and the target y = ln RV of clock hour h+1.
- `features/build.py`: the 17 features of brief 5.2 with scheduled-hour windows (lead decision 2), calendar
  features of h+1, news features from the BLS/Fed calendar; drops counted per reason. CLI `features`.
- `features/leakage.py`: the future-perturbation test.
- `reporting/figures.py`: daily-pattern and news-vs-ordinary figures.
- Tests: `tests/test_features.py` (10 tests); `pytest`: 40 passed.

## Commands to reproduce

```powershell
.venv\Scripts\python -m volsize clean
.venv\Scripts\python -m volsize features
.venv\Scripts\python -m pytest
```

Outputs: `data/processed/hourly.parquet`, `data/processed/features.parquet` (all years; every later read goes
through the test-year lock), `reports/tables/leakage_future_perturbation.csv`, `feature_rows_dropped.csv`,
`feature_rows_per_year.csv`, `feature_summary_2019_2023.csv`, `rv_by_ny_hour_2019_2023.csv`,
`rv_news_vs_ordinary_2019_2023.csv`, `reports/figures/rv_by_ny_hour_2019_2023.png`,
`reports/figures/rv_news_vs_ordinary_2019_2023.png`.

## Key results

- Future-perturbation test: 20 of 20 decision times passed on real 2021 data (max feature difference 0.0; the h+1
  target changed every time).
- Rows: 30,750 kept of 36,018 scheduled hours. Per target year: 5,451 / 5,528 / 5,516 / 5,573 / 3,113 / 5,569.
- 2019-2023 (25,181 rows): mean y = -6.544 (typical hourly RV about 0.14%). Mean RV by New York hour peaks at
  08:00-10:00 (0.301%, 0.305%, 0.295%) and is lowest around 16:00 and 23:00-00:00 (about 0.10%).
- Release hours vs ordinary hours (mean RV): NFP 3.24x (53 hours), CPI 2.79x (53), FOMC 3.82x (34).

## Open issues

1. 2023 rows: the 90-of-120 week window drops almost all of Mar-Jul 2023 (holes). Needs a decision before Phase 3.
2. The 18:00 New York reopen hour (and the Sunday open) is never a target. Needs a decision.
3. Scaling/outlier "fitted on training rows only" test moves to the model code (Phases 3-4).
