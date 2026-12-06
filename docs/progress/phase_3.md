# Phase 3: Baselines and evaluation code

Status: built and tested. Stopped at the Phase 3 checkpoint.

## What was built

- `evaluation/metrics.py`: QLIKE per hour, plus RMSE and MAE of ln RV. Each is reported for all hours, ordinary
  hours and news hours (an NFP, CPI or FOMC release inside the target hour).
- `evaluation/dm_test.py`: the Diebold-Mariano test (Newey-West variance with 24 lags, the HLN correction,
  one-sided) and the Holm adjustment.
- `models/common.py`: Duan smearing, which turns a log forecast into a variance forecast (lead decision 4).
- `models/seasonal.py`: mean RV² of the same New York hour over the previous 20 scheduled days, with at least 10
  of them valid.
- `models/har.py`: HAR and HAR-X, fitted by OLS with New York-hour dummies. HAR-X adds the news dummies.
- `models/garch.py`: GARCH(1,1) with Student-t errors on returns divided by the New York-hour profile. Parameters
  are refitted monthly, and the recursion runs hour by hour with those parameters fixed.
- `evaluation/walkforward.py`: an expanding-window walk-forward over every month of 2022 and 2023. All data
  goes through the test-year lock. It is run by the CLI command `baselines`, which also takes
  `--bad-print-rule strict_sensitivity`.
- Tests:
  - `tests/test_evaluation.py` (5 tests) covers QLIKE, the hand-worked DM example and Holm.
  - `tests/test_baselines.py` (7 tests):
    - smearing;
    - HAR recovering known coefficients;
    - the seasonal forecast using only earlier days, and its minimum-valid rule;
    - GARCH recovering the parameters of a simulated GARCH, tracking the true variance, and staying unchanged
      when later prices move;
    - the walk-forward training only on rows before the month.
  - Full suite: **52 passed**.

## Commands to reproduce

```powershell
.venv\Scripts\python -m volsize baselines
.venv\Scripts\python -m volsize clean --bad-print-rule strict_sensitivity
.venv\Scripts\python -m volsize features --bad-print-rule strict_sensitivity
.venv\Scripts\python -m volsize baselines --bad-print-rule strict_sensitivity
.venv\Scripts\python -m pytest
```

Outputs:

- `reports/tables/baselines_{2022_2023,2023,2023_without_feb_jul}.csv`
- `baselines_dm_*.csv`
- `baselines_rows.csv`
- `rows_per_month_2023.csv`
- the same tables again with the `_strict_sensitivity` suffix
- `data/processed/predictions/baselines_2022_2023.parquet`

## Key results

Rows: 8,686 rows have a target hour in 2022-2023. 12 lack a seasonal forecast, so all models are scored on the
same **8,674 rows** (49 of them are news hours).

QLIKE (primary; lower is better), from `reports/tables/baselines_*.csv`:

| Model | 2022+2023 all | ordinary | news | 2023 all | 2023 w/o Feb-Jul |
|---|---|---|---|---|---|
| Seasonal | 0.3178 | 0.2776 | 7.396 | 0.2757 | 0.2734 |
| HAR | 0.2038 | 0.1507 | 9.555 | 0.1794 | 0.1766 |
| HAR-X | **0.1530** | **0.1487** | **0.920** | **0.1440** | **0.1452** |
| GARCH | 0.2588 | 0.2139 | 8.166 | 0.2336 | 0.2279 |

RMSE of ln RV, all hours, 2022+2023: seasonal 0.356, HAR 0.263, HAR-X 0.251, GARCH 0.330.

DM against HAR (secondary comparisons; one-sided p, "model better than HAR"), 2022+2023 / 2023 /
2023 without Feb-Jul:

- HAR-X: 0.0001 / 0.012 / 0.033. It beats HAR.
- GARCH: 1.000 in every set. It is worse than HAR.
- Seasonal: 1.000 / 0.9999 / 0.9997. It is worse than HAR.

Rows per month in 2023 (`rows_per_month_2023.csv`), Jan-Dec: 419, 296, 16, 33, 12, 0, 16, 497, 442, 485, 468,
417. **"2023" therefore effectively means January, February and August-December.** Only 373 of its 3,101 rows fall
in Feb-Jul, so "2023" and "2023 without Feb-Jul" tell the same story.

What this means in plain words:

- HAR beats the seasonal average and GARCH clearly. That is the benchmark ML must beat.
- HAR badly under-forecasts news hours. Its news-hour QLIKE is 9.6, against 0.15 on ordinary hours. Only 49
  hours, but they carry about a quarter of HAR's total QLIKE (49 × 9.555 / 8,674 ≈ 0.054 of 0.204).
- A simple linear news dummy (HAR-X) removes most of that: its news-hour QLIKE is 0.92. That is why HAR-X is
  reported. Any ML gain over HAR has to be compared with what HAR-X already achieves.

Sensitivity check (pre-declared; strict bad-print rule of 15×, 80% and a 5 bp floor):

- 47 bars were removed.
- On all hours, QLIKE changes by at most 0.003 for any model and set. On the few news hours it changes by at most
  0.035.
- The ranking (HAR-X < HAR < GARCH < seasonal) and every DM conclusion are unchanged.

The choice of no bad-print removal does not drive the baseline results.

Reopen figure (`reports/tables/reopen_rv_2019_2023.csv`), mean RV relative to ordinary hours:

- Mon-Thu 18:00 reopen: **0.64×** (983 hours).
- Sunday 18:00 open: **1.41×** (241 hours).

## Open issues for the lead

1. **The reopen app wording doesn't fit the weekday reopen.** The Mon-Thu 18:00 reopen hour is *quieter* than an
   average hour (0.64×), so "about X× more volatile" would be wrong for it. It fits only the Sunday open (1.41×).
   Proposed wording:
   - Weekday reopen: "No forecast for the reopen hour. Historically about 0.6× as volatile as an average hour."
   - Sunday open: "about 1.4× more volatile".
   Also, the RV of these hours leaves out the price jump across the break or the weekend itself, because RV uses
   only returns inside the hour.
2. **Which period picks the app's model?** Brief 7.3 says "the model with the best 2023 QLIKE". Under the
   validation decision, model choice uses 2022+2023. I suggest 2022+2023 for the app choice too, for consistency.
   On current numbers both periods point the same way.
3. **Can HAR-X be the app's model?** HAR-X is a baseline. If no ML model beats it on the validation QLIKE, the
   app could use HAR-X. The brief's wording ("the model with the best ... QLIKE") allows that.
4. GARCH correction after the first run (logged in DECISIONS.md): returns now span missing hours, as brief 6.2
   asks. QLIKE changed by less than 0.001.
