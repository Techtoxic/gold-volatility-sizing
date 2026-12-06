# Phase 5: Final test on 2024 and sizing simulation

Status: the final test ran once and finished. Results committed and pushed. Stopped at the Phase 5 checkpoint.

## What was built

- `evaluation/final_test.py`: the CLI command `final-test --confirm-single-run`.
  - It writes `reports/final/LOCK.json` first, builds every model from `configs/final.yaml` and runs the monthly
    walk-forward over 2024.
  - It scores all, ordinary and news hours, and runs the DM tests (vs HAR with Holm; vs HAR-X).
  - It applies the success criterion word for word.
  - It has a `--dry-run` on December 2023 and refuses to run a second time.
- `evaluation/simulate.py`: the CLI command `simulate`, covering the five sizing arms, the exceedance rate, the
  coin flip (1,000 seeds) and the rounding for $2,000 and $20,000 accounts.
- `sizing.py`: the lot-size functions, unit-tested on the brief's worked example.
- `data/access.py`: once LOCK.json exists, the simulation and the app data may read 2024 (lead decision 5).
- `tests/test_final.py`: 5 tests. Full suite: 66 passed.

## Commands

```powershell
.venv\Scripts\python -m volsize final-test --dry-run      # December 2023 code check (done before the run)
.venv\Scripts\python -m volsize final-test --confirm-single-run
.venv\Scripts\python -m volsize simulate
```

## The run (`reports/final/LOCK.json`)

- Run 1 started at 2026-12-06 13:41:45 UTC and finished at 14:22:13 UTC.
- Git commit `da52eb6`, with no uncommitted changes.
- `final.yaml` sha256 `303de0f6e5b2159e5f79757f8a7928457ce865f7d15c0bed174ca95f5757e773`.
- No failures and no re-runs.
- **5,569 hours scored, and no model lost any rows.** There are **32 news hours** (12 NFP, 12 CPI and 8 FOMC
  release hours), fewer than the "about 60" expected.

## Success criterion (brief 7.3, word for word)

> Machine learning adds value only if an ML model's 2024 QLIKE is lower than HAR's **and** its Holm-adjusted
> one-sided DM p-value is below 0.05. Otherwise the result is reported as a tie or a loss. Either answer is valid.

| Model | QLIKE 2024 | HAR | Holm p vs HAR | **Verdict** | HAR-X | p vs HAR-X (one-sided) | Holm p vs HAR-X |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.1454 | 0.2004 | p < 0.0001 | **adds value** | 0.1630 | p < 0.0001 | p < 0.0001 |
| LSTM | 0.1537 | 0.2004 | p < 0.0001 | **adds value** | 0.1630 | p < 0.0001 | p < 0.0001 |

Exact p-values are in `reports/final/dm_2024.csv` and `success_criterion_2024.csv`:

- LightGBM: 5.5e-07 vs HAR (Holm) and 1.1e-14 vs HAR-X (Holm).
- LSTM: 1.4e-05 vs HAR (Holm) and 8.8e-06 vs HAR-X (Holm).

**Both ML models also beat HAR-X**, so the gain is not only the news information that a linear model captures.

QLIKE by hour type, 2024 (`reports/final/results_2024.csv`):

| Model | All | Ordinary (5,537 h) | News (32 h) |
|---|---|---|---|
| Seasonal | 0.3193 | 0.2905 | 5.288 |
| HAR | 0.2004 | 0.1644 | 6.431 |
| HAR-X | 0.1630 | 0.1615 | 0.419 |
| GARCH | 0.2704 | 0.2436 | 4.907 |
| **LightGBM** | **0.1454** | **0.1442** | **0.356** |
| LSTM | 0.1537 | 0.1520 | 0.449 |

The headline doesn't rest on the 32 news hours. On ordinary hours alone, LightGBM scores 0.1442 against HAR's
0.1644 and HAR-X's 0.1615.

RMSE of ln RV: LightGBM 0.245, LSTM 0.250, HAR-X 0.258, HAR 0.271.

Secondary comparisons vs HAR (one-sided p): HAR-X 0.0003 (better than HAR); GARCH and seasonal 1.000 (worse).

The app model stays LightGBM, chosen by the validation rule. 2024 agrees: LightGBM also has the best 2024 QLIKE.

## Sizing simulation (2024; `reports/final/sizing_*_2024.csv`)

The 5,569 hours all have both closes.

- Fixed arm: RMS$ of 2023 = $3.17.
- Monthly arm: for January it uses December 2023's RMS$ of $3.91.

Exceedance rate (primary): the share of hours where a trader on the wrong side would have lost more than 1%.

| Arm | All | Ordinary | News (32 h) | Largest loss if wrong (% of balance) |
|---|---|---|---|---|
| Fixed lot (2023 RMS$) | 11.4% | 11.1% | 56.3% | 6.05 |
| Monthly fixed lot | 5.8% | 5.6% | 43.8% | 4.72 |
| HAR | **4.5%** | **4.3%** | 37.5% | 5.38 |
| HAR-X | 4.8% | 4.7% | 18.8% | 3.80 |
| LightGBM | 4.8% | 4.8% | **15.6%** | **3.64** |

What this means in plain words:

- Any forecast-based size halves the exceedance rate of a fixed lot (11% down to about 5%) and beats the monthly
  fixed lot.
- **On all hours, the HAR arm has the lowest exceedance (4.5%), slightly below LightGBM (4.8%)**, even though
  LightGBM forecasts better by QLIKE. Exceedance rewards forecasts that run high, and HAR's forecasts run higher:
  - mean forecast variance / mean realised variance in 2024 is 1.01 for HAR, 1.00 for HAR-X, 0.95 for LightGBM
    and 0.96 for the LSTM;
  - computed from `data/processed/predictions/final_2024.parquet`.
- **On news hours, LightGBM and HAR-X are far safer than HAR:** 15.6% and 18.8% against 37.5%. The worst loss if
  wrong is 3.6% of the balance for LightGBM against 5.4% for HAR.

Coin flip (1,000 seeds; mean, with the 5-95% band; average profit is zero by design):

| Arm | Hours losing > 1% | 99th-pct loss | Worst hour | P&L std |
|---|---|---|---|---|
| Fixed lot | 5.7% (5.3-6.1) | 1.98% | -5.79% | 0.71% |
| Monthly | 2.9% (2.6-3.2) | 1.47% | -4.53% | 0.53% |
| HAR | 2.3% (2.0-2.5) | 1.29% | -4.87% | 0.50% |
| HAR-X | 2.4% (2.1-2.6) | 1.30% | -3.52% | 0.49% |
| LightGBM | 2.4% (2.2-2.7) | 1.27% | -3.48% | 0.50% |

Rounding (0.01-lot step, 0.01 minimum, sizes rounded down):

- **$2,000 account:** the forecast arms must skip 1.2-1.6% of hours, because even 0.01 lot would risk more than
  1%. On news hours, LightGBM skips **26 of 32** and HAR-X skips 25 of 32. The fixed arms never skip, so they
  take the full news-hour risk: fixed lot 53% exceedance on news hours.
- **$20,000 account:** no skips. Exceedance after rounding: HAR 4.2%, HAR-X 4.3%, LightGBM 4.5%, monthly 5.4%,
  fixed 11.0%.
- On small accounts the lot step is coarse. In practice the model's main contribution there is saying "skip" on
  release hours.

## Open issues

1. The extra 2025-26 test is declared and waits for the HistData files. It must re-run the calendar, the clock
   check and the coverage checks first.
2. Live mode (lead's new priority) is not started yet. The brief lists it as a stretch goal (section 9); the lead
   has now made it a priority for the presentation.
3. LightGBM's forecasts ran about 5% low on average in 2024 (mean ratio 0.95). This is a result to report, not to
   tune: the settings are frozen.
