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

- **Pre-declaration timing:** the 2025-26 extra test was declared before this run, not after. It was committed in
  `dbbe1c4` at 13:35:38 UTC, six minutes before the run started (13:41:45 UTC) and before the results commit
  `396375c` (14:22:26 UTC).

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
| Fixed lot (2023 RMS$) | 11.3% | 11.1% | 56.3% | 6.05 |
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

## Future-perturbation test on the final-test code path (after the run; no model changed)

Command `python -m volsize final-test --perturbation-check`. Output: `reports/final/perturbation_check_2024.csv`.

- **Setup:** 20 decision hours h in 2024, 5 in each of July, August, September and November (months drawn at
  random, seed 7).
- **Procedure:** for each h, the hourly table and features were rebuilt from the clean minute bars twice: once as
  they are, and once with every price after the end of h replaced by noise. Hour h+1 was then forecast with HAR-X,
  LightGBM and the LSTM exactly as `final-test` does (models built from final.yaml, trained on the rows before the
  month).
- **Result: 20 of 20 passed.**
  - The forecast difference for h+1 is exactly 0 for all three models.
  - The features of h are identical, and they match the rows the final test used.
  - The LSTM's hourly sequence table up to h is identical.
  - The target of h+1 changed every time, so the test can detect leakage.

## Post-hoc description, no model changed

Command `python -m volsize posthoc`. Files are in `reports/final/posthoc_*.csv`. Nothing below changes a model, a
setting or a result above.

**QLIKE gap, HAR-X minus LightGBM, by target month (2024; positive = LightGBM better):**

| Month | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gap | 0.0129 | 0.0158 | 0.0136 | 0.0264 | 0.0236 | 0.0205 | 0.0245 | 0.0082 | 0.0120 | 0.0105 | 0.0147 | 0.0281 |

LightGBM is better than HAR-X in all 12 months, by 0.008 (August) to 0.028 (December). Each month has 2-3 news
hours.

**The same gap by New York hour of the target hour:**

| NY hour | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gap | 0.067 | -0.014 | 0.009 | 0.003 | -0.001 | 0.007 | 0.001 | 0.009 | 0.022 | 0.010 | 0.006 | 0.006 |

| NY hour | 12 | 13 | 14 | 15 | 16 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|
| Gap | -0.008 | 0.013 | 0.013 | 0.006 | 0.026 | 0.041 | 0.043 | **0.137** | 0.002 | -0.009 |

- The largest gains come in the hours after the daily reopen, when Tokyo and Shanghai are in their morning:
  19:00-21:00 NY, plus 00:00 NY. The 21:00 NY hour alone contributes 0.137. (Wording corrected 2026-12-06: these
  hours are the Tokyo/Shanghai morning, not the Asian evening.)
- The 08:00 NY hour (24 of its 256 hours are news hours) gains 0.022.
- HAR-X is slightly better at 01:00, 04:00, 12:00 and 23:00 NY.
- Each hour has 236-256 target hours.

**Optional diagnostic (lead request, post-hoc, no model changed): the evening gain split by US daylight saving.**
Asian markets do not change their clocks, so the Tokyo/Shanghai morning falls one New York hour earlier in US
winter. File: `reports/final/posthoc_asia_open_by_dst_2024.csv` (QLIKE gap HAR-X minus LightGBM, 2024).

| NY hour | US DST | UTC hour | Hours | QLIKE HAR-X | QLIKE LightGBM | Gap |
|---|---|---|---|---|---|---|
| 19 | on | 23 | 158 | 0.182 | 0.125 | 0.057 |
| 19 | off | 0 | 78 | 0.151 | 0.142 | 0.009 |
| 20 | on | 0 | 167 | 0.184 | 0.170 | 0.014 |
| 20 | off | **1** | 88 | **0.488** | 0.389 | **0.099** |
| 21 | on | **1** | 165 | **0.518** | 0.341 | **0.177** |
| 21 | off | 2 | 88 | 0.207 | 0.146 | 0.061 |
| 22 | on | 2 | 168 | 0.145 | 0.142 | 0.003 |
| 22 | off | 3 | 88 | 0.326 | 0.326 | -0.001 |
| 0 | on | 4 | 168 | 0.137 | 0.092 | 0.045 |
| 0 | off | 5 | 88 | 0.268 | 0.159 | 0.109 |

- The hard hour for HAR-X is fixed in UTC, not in New York time: 01:00-02:00 UTC (09:00 Beijing, 10:00 Tokyo).
  HAR-X's QLIKE there is about 0.5 in both seasons, against 0.15-0.21 in the neighbouring hours.
- LightGBM's biggest gain sits on that UTC hour in both seasons: 21:00 NY in US summer (0.177) and 20:00 NY in US
  winter (0.099). This fits the lead's explanation: HAR-X's New York-hour terms put that hour in the wrong place for
  part of the year, while LightGBM also sees the UTC hour. It is a description of 2024, not a test.
- Not everything follows this pattern: 00:00 NY gains 0.109 in US winter (05:00 UTC) and 19:00 NY gains 0.057 in
  US summer (23:00 UTC, the first hour after the reopen).

**Calibration, mean realised variance / mean forecast variance** (1 = right on average; above 1 = forecasts too
low):

| Model | 2022-23 (validation) | 2024 (test) |
|---|---|---|
| Seasonal | 1.023 | 1.001 |
| HAR | 0.964 | 0.988 |
| HAR-X | 0.977 | 0.999 |
| GARCH | 1.064 | 0.970 |
| LightGBM | 1.019 | **1.055** |
| LSTM | 1.020 | 1.037 |

**Wrong-side breach rate on the 32 news hours of 2024** (from the sizing simulation, unrounded):

| Arm | Breach rate | Largest loss if wrong | Mean loss if wrong |
|---|---|---|---|
| HAR | 37.5% (12 of 32) | 5.38% | 1.20% |
| HAR-X | 18.8% (6 of 32) | 1.98% | 0.47% |
| LightGBM | 15.6% (5 of 32) | 1.69% | 0.48% |

## Limitations (to carry into the report)

- **LightGBM's Duan correction uses the residuals on the early-stopping holdout.** That holdout also picked the
  number of trees, so its residuals are optimistic (too small), and the correction comes out too small. This
  probably explains why LightGBM's forecasts ran about 5% low in 2024 (ratio 1.055). The validation ratio was
  smaller (1.019). The LSTM, smeared the same way, ran about 4% low (1.037).

- LightGBM ran about 5% low in 2024 (1.055), so its lots run slightly large. This is likely why it isn't safer
  than HAR despite better QLIKE. It is not corrected, because changing the model after the test isn't allowed.

## Open issues

1. The extra 2025-26 test is declared and waits for the HistData files. It must re-run the calendar, the clock
   check and the coverage checks first.
2. Live mode (lead's new priority) is not started yet. The brief lists it as a stretch goal (section 9); the lead
   has now made it a priority for the presentation.
3. LightGBM's forecasts ran about 5% low on average in 2024 (mean ratio 0.95). This is a result to report, not to
   tune: the settings are frozen.
