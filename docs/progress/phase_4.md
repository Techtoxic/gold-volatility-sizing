# Phase 4: ML models, tuning and model choice

Status: built, run and tested. Stopped at the Phase 4 checkpoint, waiting for the lead to approve the frozen
settings in `configs/final.yaml`.

## What was built

- `models/lgbm.py`: LightGBM on y = ln RV_{h+1}, with New York hour as a categorical feature.
  - Each walk-forward month the model is fitted on the first 80% of the training window and stopped early on the
    last 20% (time order).
  - The smearing correction uses the residuals on that last 20%.
  - `random_configs` draws the 30 settings with seed 42.
- `models/lstm.py`: an LSTM in PyTorch on CPU.
  - Input: the last 48 valid hours of 7 inputs. The hour h+1 calendar and news features are joined after the LSTM
    layer.
  - Network: dropout 0.2, then a dense layer of 32 units, trained with Adam at batch size 256.
  - Training: at most 50 epochs, with early stopping (patience 5) on the last 20% of the training window.
  - Three seeds, whose forecasts are averaged.
  - Inputs and target are standardised with training statistics only, and predictions are turned back into
    ln RV before the smearing residuals are taken.
- `evaluation/tune.py`: the CLI command `tune --model lgbm | lstm --hidden N | compare`.
  - `compare` scores every model on the same rows and runs the DM tests (vs HAR with Holm, vs HAR-X).
  - It applies the tie rule, draws the figures and writes `configs/final.yaml`.
- Two new figures in `reporting/figures.py`: LightGBM gain importance and the LSTM learning curves.
- `tests/test_ml_models.py` (9 tests):
  - the early-stopping split is in time order;
  - the config sampler gives distinct settings and repeats with the same seed;
  - LightGBM learns a simple signal and takes its smearing factor from the holdout;
  - the LSTM sequence uses only hours up to h;
  - **the LSTM scaling is fitted on training rows only** (brief 5.3, moved here);
  - **the LSTM smearing is in log-RV units** (lead check);
  - rows without a full sequence are dropped;
  - the tie rule picks the right model in both cases.
- Full suite: **60 passed**.

## Commands to reproduce

```powershell
.venv\Scripts\python -m volsize tune --model lgbm
.venv\Scripts\python -m volsize tune --model lstm --hidden 32
.venv\Scripts\python -m volsize tune --model lstm --hidden 64
.venv\Scripts\python -m volsize tune --model compare
.venv\Scripts\python -m pytest
```

Run times on the lead's laptop, with the three runs in parallel: LightGBM about 23 min, LSTM-32 about 2.1 h,
LSTM-64 about 2.8 h. `compare` takes seconds. `compare` needs the Phase 3 output
`data/processed/predictions/baselines_2022_2023.parquet`.

Outputs:

- `reports/tables/tuning_lgbm.csv`, `tuning_lstm.csv`, `tuning_lstm_h{32,64}.csv`
- `validation_{2022_2023,2023,2023_without_feb_jul}.csv`, `validation_dm_*.csv`, `validation_rows.csv`
- `app_model_choice.csv`, `lgbm_importance_gain.csv`, `lgbm_fits_by_month.csv`
- `lstm_learning_curves_h{32,64}.csv`
- `reports/figures/lgbm_importance_gain.png`, `lstm_learning_curves.png`
- `configs/final.yaml`

## Key results

**Tuning (QLIKE on 2022+2023):**

- LightGBM: 30 settings scored 0.1465 to 0.1688, median 0.1507. The best is config 1: num_leaves 7,
  learning_rate 0.05, min_data_in_leaf 50, feature_fraction 0.6, bagging 0.8 (on: bagging_freq 1), lambda_l2 10. It
  used about 490 trees on average.
- Bagging check (lead request): every tuning run had `bagging_freq = 1`, so bagging_fraction was applied. The
  trained model's own parameter dump confirms it: `bagging_fraction: 0.8`, `bagging_freq: 1`.
- LSTM: hidden size 32 scored 0.1517 and hidden size 64 scored 0.1532, so hidden size 32 was chosen.

**Comparison** on the same 8,674 rows (no rows were lost to the ML models). QLIKE, lower is better:

| Model | 2022+2023 all | ordinary | news (49 h) | 2023 all | 2023 w/o Feb-Jul |
|---|---|---|---|---|---|
| Seasonal | 0.3178 | 0.2776 | 7.396 | 0.2757 | 0.2734 |
| HAR | 0.2038 | 0.1507 | 9.555 | 0.1794 | 0.1766 |
| HAR-X | 0.1530 | 0.1487 | 0.920 | 0.1440 | 0.1452 |
| GARCH | 0.2588 | 0.2139 | 8.166 | 0.2336 | 0.2279 |
| **LightGBM** | **0.1465** | **0.1433** | **0.722** | **0.1379** | **0.1393** |
| LSTM (hidden 32, chosen) | 0.1517 | 0.1463 | 1.112 | 0.1449 | 0.1450 |

**Everything that was tried**, on the same rows (`reports/tables/validation_all_tried.csv`):

| Setting | 2022+2023 all | ordinary | news | 2023 all | 2023 w/o Feb-Jul |
|---|---|---|---|---|---|
| LightGBM best of 30 (config 1, chosen) | 0.1465 | 0.1433 | 0.722 | 0.1379 | 0.1393 |
| LightGBM median (config 16, rank 15 of 30) | 0.1505 | 0.1438 | 1.333 | 0.1401 | 0.1413 |
| LightGBM worst of 30 (config 13) | 0.1688 | 0.1454 | 4.295 | 0.1548 | 0.1547 |
| LSTM hidden 32 (chosen) | 0.1517 | 0.1463 | 1.112 | 0.1449 | 0.1450 |
| LSTM hidden 64 | 0.1532 | 0.1471 | 1.232 | 0.1484 | 0.1499 |

On ordinary hours every LightGBM setting stays within 0.1433-0.1454. The spread between settings comes almost
entirely from the 49 news hours (0.72 to 4.30). The median LightGBM setting (0.1505) is still better than HAR-X
(0.1530). All 30 settings are in `reports/tables/tuning_lgbm.csv`. The median of all 30 scores is 0.1507 (the
average of ranks 15 and 16).

RMSE of ln RV, all hours, 2022+2023: LightGBM 0.245, LSTM 0.249, HAR-X 0.251, HAR 0.263.

**Diebold-Mariano tests** (one-sided p-values, "model better"), for 2022+2023 / 2023 / 2023 without Feb-Jul:

| Comparison | p (Holm-adjusted over the two ML models) |
|---|---|
| LightGBM vs HAR | p < 0.0001 / 0.0085 / 0.0295 |
| LSTM vs HAR | p < 0.0001 / 0.0166 / 0.0369 |
| LightGBM vs HAR-X (secondary) | 0.0026 / 0.0372 / 0.0712 |
| LSTM vs HAR-X (secondary) | 0.2304 / 0.6059 / 0.4702 |

**App model under the tie rule:** LightGBM beats HAR-X with a raw one-sided p of 0.0013 (below 0.10), so the app
uses **LightGBM**.

What this means in plain words:

- Both ML models beat HAR on validation. Most of that gain also comes from a linear news dummy: HAR-X takes HAR's
  0.204 down to 0.153.
- **LightGBM** is a little better than HAR-X, by 0.0065 QLIKE (about 4%). The gain shows on ordinary hours too
  (0.1433 vs 0.1487), so it isn't only the news hours.
- **The LSTM** is about as good as HAR-X: no significant difference.
- These are validation results, and LightGBM's score is the best of 30 settings tried on the same rows, so it is
  slightly optimistic. Only the 2024 test decides the success criterion.

**LightGBM feature importance** (share of gain): ln_rv_h 48%, ny_hour_next 18%, ln_range_h 13%, ln_rv_day 8%,
ln_rv_week 6%, utc_hour_next 3%, hours_to_next_event 1.9%.

- The four news dummies get **zero** gain. The three h+1 dummies mark only 18-41 rows in the fitting part of a
  training window (NFP and CPI 27-41, FOMC 18-28), fewer than min_data_in_leaf (50), so no leaf can hold only
  release hours. `event_in_h` marks 72-110 rows and could be split on, but never was.
- LightGBM sees the release timing through `hours_to_next_event` instead.

**LSTM learning curves** (`reports/figures/lstm_learning_curves.png`): training and holdout loss fall together
and flatten after about 20-30 epochs, with no sign of overfitting.

- The holdout loss sits below the training loss because dropout is on during training.
- 5 of 69 fits (month × seed) stopped at the 50-epoch cap instead of by early stopping. Their holdout loss was
  flat by then.

## Reproducibility check before the freeze (`python -m volsize tune --model check-final`)

Output: `reports/tables/final_reproducibility.csv`.

- **LightGBM:** rebuilt from `configs/final.yaml` alone and re-run on the whole 2022+2023 walk-forward. QLIKE
  0.146543, the same as the tuning run. Every forecast is bit-identical (maximum relative difference 0.0).
- **LSTM:** a smoke fit from `final.yaml` alone on one month (refit for December 2023, 417 rows, 3 seeds, 50 / 26
  / 25 epochs). Its forecasts are bit-identical to the saved tuning run (QLIKE for that month 0.159161 in both).

## Approved by the lead (`configs/final.yaml`)

- **Refit frequency:** monthly for every model, with an expanding window from 2019.
- **LightGBM:** config 1 as above; early stopping on the last 20% with 50 rounds of patience; at most 5,000 trees.
- **LSTM:** hidden size 32, dropout 0.2, learning rate 0.001, dense layer of 32 units, 48 hours of history,
  batch size 256, at most 50 epochs, patience 5, 3 seeds.
- **App model:** LightGBM, chosen by the tie rule.
- Seed 42, no bad-print removal, clock rule B.
- The file also pins:
  - LightGBM's full parameter set: seed 42, 4 threads, deterministic, bagging on;
  - the early-stopping rule, with no refit on the full window;
  - the LSTM's inputs, seeds 42/43/44 and torch threads (3);
  - the 17 features, with the four news dummies kept;
  - the smearing source of each model;
  - the HAR, HAR-X, GARCH and seasonal specifications;
  - the DM settings: 24 Newey-West lags, HLN correction, one-sided, Holm over {LightGBM, LSTM} vs HAR;
  - the success criterion of brief 7.3, word for word (the code checks it against the brief);
  - the tie-rule result;
  - the five sizing arms, with k = 2 and 1% risk.

Status: approved by the lead after the four checks above (bagging, pinned settings, reproducibility, everything
tried).

## Open issues

1. In the 2024 run, the HAR-X comparison you pre-declared matters most. On validation, the ML gain over HAR is
   mostly the news effect, which HAR-X also captures.
2. Phase 5 still needs: the lock relaxation once `LOCK.json` exists (lead decision 5), `final_test.py`, and the
   five-arm sizing simulation.
