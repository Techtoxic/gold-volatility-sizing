# Project brief: Safer Position Sizing with Volatility Forecasts

Specification for building the whole project. Read `CLAUDE.md` first for the working rules.

## 1. Goal in one paragraph

Retail traders often trade a fixed lot size, so the money at risk swings with market volatility they do not
measure. We forecast how far gold (XAUUSD) is likely to move in the **next hour** and turn that forecast into a
position size that keeps the risk per trade near a fixed share of the account. The machine learning task is
volatility forecasting (predictable), not price direction (close to unpredictable). We compare two ML models
(LightGBM, LSTM) with standard finance baselines (seasonal average, HAR, GARCH) on a year no one looks at until the
end (2024), test whether ML wins by a statistically significant margin, simulate whether forecast-based sizing makes
losses more consistent, and ship a Streamlit app.

## 2. Objectives (from the proposal; every one must be delivered)

- O1 Clean hourly dataset of gold 2019-2024 with realised-volatility target, calendar and news features.
- O2 Baselines: seasonal average, HAR, GARCH(1,1). (Also HAR-X, section 6.2, for honest attribution.)
- O3 ML models: LightGBM and an LSTM, trained and tuned on 2019-2023 only.
- O4 One evaluation run on 2024; test whether ML beats HAR (QLIKE + Diebold-Mariano).
- O5 Sizing simulation on 2024: does forecast-based sizing keep loss per trade more consistent than fixed lots?
- O6 Streamlit app: forecast -> stop distance -> lot size, with warnings and a disclaimer.

## 3. Repository layout

```
vol-sizing/
  CLAUDE.md
  README.md                  # what it is, how to install, how to reproduce every result, how to run the app
  requirements.txt           # direct dependencies
  requirements.lock          # `pip freeze` after install (exact versions)
  .gitignore                 # data/, .venv/, __pycache__/, *.parquet under data/, reports/final/LOCK.json is NOT ignored
  configs/
    config.yaml              # paths, split dates, thresholds, seeds, model settings
    final.yaml               # written at the end of Phase 4: the chosen settings, committed before Phase 5
  data/                      # git-ignored
    raw/histdata/            # the lead puts the HistData zip files here
    raw/calendar/            # official event-date sources (downloaded pages, CSVs)
    interim/                 # parsed minute bars (parquet)
    processed/               # hourly table with targets and features (parquet)
  src/volsize/
    __main__.py              # CLI: python -m volsize <command>
    config.py
    data/{load_histdata.py, clean.py, clock.py, calendar.py, coverage.py}
    features/{targets.py, build.py}
    models/{seasonal.py, har.py, garch.py, lgbm.py, lstm.py, common.py}
    evaluation/{metrics.py, dm_test.py, walkforward.py, sizing_sim.py, final_test.py}
    reporting/{figures.py, tables.py, results_md.py}
  app/streamlit_app.py
  app/data/                  # small precomputed files the app reads (committed; no raw data)
  tests/
  reports/
    figures/  tables/  final/
    RESULTS.md               # generated from result files, never typed by hand
  docs/
    PROJECT_BRIEF.md  proposal.pdf  DECISIONS.md  progress/
    explainers/              # one plain-language explainer per module, for the group members
```

Environment: Python 3.11, a virtual environment in `.venv`. Libraries: pandas, numpy, scipy, statsmodels, arch,
scikit-learn, lightgbm, torch (CPU build), pyarrow, pyyaml, matplotlib, streamlit, pytest. Pin exact versions in
`requirements.lock` after installing. Fix all random seeds (numpy, torch, lightgbm) from `config.yaml`.

CLI commands (each writes its outputs to files and logs what it did):
`setup-check`, `load`, `clean`, `calendar`, `features`, `baselines`, `tune`, `final-test`, `simulate`,
`build-app-data`, `report`.

## 4. Data

### 4.1 Gold prices: HistData M1 (main source)

- The lead downloads **XAUUSD 1-minute bars, ASCII format, years 2019-2024** from histdata.com by hand (yearly zip
  files) into `data/raw/histdata/`. Do not automate the download.
- Parse every zip without unpacking into the repo. Rows typically look like
  `20190101 180000;1281.590000;1281.590000;1281.590000;1281.590000;0` (timestamp; open; high; low; close; volume),
  but **verify the delimiter, the column order and whether the timestamp is the bar's open time** on the real files
  and record it in `docs/DECISIONS.md`. Prices are bid-based (verify on HistData's notes).
- Count rows per month, duplicates, out-of-order rows, non-positive prices and high < low. Write
  `reports/tables/coverage_minutes.csv`.

### 4.2 The clock (important; get this right before anything else)

HistData states its timestamps are Eastern Standard Time with no daylight saving (UTC = HistData + 5 h). In an
earlier analysis of HistData's 2021-2024 gold **tick** files, the clock instead behaved as **HistData time + 5 h =
London local time** (so UTC = HistData + 4 h while the UK is on summer time). Decide between the two on the data:

1. Build both candidate conversions to UTC.
2. Take every US jobs-report day (first-Friday releases at 08:30 New York, dates from section 4.4) in 2019-2024.
   For each day and each candidate, find the minute with the largest absolute one-minute return between 12:00 and
   14:59 UTC. The correct clock puts that minute at 08:30 New York time (12:30 UTC in US summer, 13:30 UTC in US
   winter) on the large majority of days.
3. Also check the daily trading break: it should start at 17:00 New York (21:00 UTC in US summer, 22:00 UTC in US
   winter).
4. Pay special attention to the weeks when the US and UK are on different daylight-saving status (mid-March to
   late March, late October to early November); that is where the two candidates differ in a way the check can see.
5. Save `reports/figures/clock_check.png` and `reports/tables/clock_check.csv`; record the chosen rule in
   `docs/DECISIONS.md`. **Checkpoint: show the lead before continuing.**

### 4.3 Known data problem

In the earlier analysis, HistData's gold ticks for **February-July 2023** had hour-long holes (about a quarter of
minutes missing). Check whether the M1 files have the same holes. Do not fill them. The hour rules in 5.1 drop
incomplete hours; report coverage by month, and report every 2023 validation result twice: all of 2023, and 2023
without February-July.

### 4.4 Event calendar (scheduled US releases)

Build `data/processed/us_events.csv` with columns `event_type` (NFP, CPI, FOMC), `release_et` (local New York
time), `release_utc`, `source_url`. Cover 2019-2024.

- NFP = BLS Employment Situation, 08:30 ET. CPI = BLS Consumer Price Index, 08:30 ET. FOMC = scheduled FOMC
  statement, 14:00 ET.
- Sources, in order of preference: (a) the FRED API release dates (free API key from the lead, read from the
  `FRED_API_KEY` environment variable; Employment Situation and CPI have their own release ids, verify them);
  (b) BLS release-schedule archive pages and the Federal Reserve's FOMC calendar pages
  (`federalreserve.gov/monetarypolicy/fomccalendars.htm` and the yearly historical pages). BLS often blocks
  scripts; if so, ask the lead to save the pages into `data/raw/calendar/`.
- Only **scheduled** events. Unscheduled emergency meetings (for example March 2020) are not "scheduled" and must
  not be in the feature, because a trader could not have known them in advance.
- Convert New York time to UTC with `zoneinfo("America/New_York")`.
- Never infer dates from rules like "first Friday": take them from the sources. Spot-check 10 dates by hand and log
  them in `docs/DECISIONS.md`.

### 4.5 Cross-check source (optional but recommended)

The lead can export XAUUSD M1 bars for a few recent months of 2024 from MT5 (IC Markets or Exness). Compare hourly
returns and the hour of the biggest NFP-day move with HistData after converting the broker's server time to UTC.
Agreement is a data-quality check for the report.

## 5. Target and features

### 5.1 Hours and the target

- Work in UTC. Hour h is the interval [h, h + 1 hour). The decision time for hour h + 1 is the end of hour h.
- One-minute log return r_m = ln(C_m / C_{m-1}), used only when the previous minute's bar exists (gap of exactly
  one minute). A return belongs to the hour containing bar m's start time.
- n_h = number of valid returns in hour h. If n_h >= 45: RV_h^2 = (60 / n_h) * sum of r_m^2 and RV_h = sqrt(RV_h^2).
  If n_h < 45, the hour has no target (dropped) and does not count as a "valid hour" for rolling windows.
- Bad prints, removed before returns: a bar whose |return| exceeds 8 times the median absolute return of the
  previous 60 valid bars **and** whose next return reverses at least half of it. Count removals per month. Also drop
  bars with non-positive prices or high < low.
- Target for a row at decision time h: y = ln(RV_{h+1}). Drop rows where RV_{h+1} is missing or zero.
- Hourly close P_h = close of the last bar in hour h, required to be within the last 5 minutes of the hour
  (needed by the sizing simulation and the app).

### 5.2 Features (all known at the end of hour h)

| Group | Features |
|---|---|
| Past volatility | ln RV_h; ln RV_day = ln sqrt(mean RV^2 over the last 24 valid hours); ln RV_week = ln sqrt(mean RV^2 over the last 120 valid hours). Require at least 18 of 24 and 90 of 120 valid hours, else the row is dropped. |
| Range and returns | ln(high/low) of hour h; ln(high/low) over the last 24 hours; abs and signed log return of hour h; signed log return over the last 24 hours. |
| Calendar | New York local hour of h + 1 (0-23); UTC hour of h + 1; day of week; hours since the weekly open (Sunday 18:00 New York). |
| Scheduled news | For hour h + 1: dummies NFP, CPI, FOMC (event time inside [h + 1, h + 2)); any event in hour h (just happened); hours until the next scheduled event (capped at 72). |

The New York local hour matters because trading sessions follow local clocks, which shift against UTC with daylight
saving. Keep both.

### 5.3 Leakage tests (must pass before Phase 3)

- **Future-perturbation test:** pick 20 random decision times. Replace all prices after each time with random
  noise, rebuild the features, and assert every feature at or before that time is unchanged.
- Rolling windows: unit tests on a tiny synthetic series with hand-computed answers.
- Assert that the feature table has no column derived from hour h + 1 prices.
- Assert that scaling and outlier limits are fitted on training rows only (section 6.4).

## 6. Models

### 6.1 Data split and walk-forward

| Period | Use |
|---|---|
| 2019-01-01 to 2022-12-31 | Training |
| 2023-01-01 to 2023-12-31 | Validation: tuning and model choice |
| 2024-01-01 to 2024-12-31 | Test: used once, in Phase 5 |

Walk-forward, expanding window: for each month M of the evaluation year, fit the model on all rows before the
first day of M (respecting the year boundaries above), then predict every hour of M. Never shuffle. For 2023
predictions the training data ends before each month of 2023; for 2024 predictions it ends before each month of
2024 (and may include 2023, which is legitimate once the settings are frozen).

### 6.2 Baselines

- **Seasonal average:** forecast RV^2 for hour h + 1 = mean RV^2 of the same New York local hour over the previous
  20 trading days.
- **HAR:** OLS of ln RV_{h+1} on ln RV_h, ln RV_day, ln RV_week and New York-hour dummies (Corsi 2009, adapted
  to hours). Refit monthly.
- **HAR-X:** HAR plus the scheduled-news dummies. Not in the proposal's success criterion, but needed to see
  whether ML adds anything beyond a linear news effect. Report it.
- **GARCH(1,1):** on hourly log returns x 100, divided by a New York-hour volatility profile estimated on training
  data (to remove the daily pattern), with Student-t errors (`arch` package). Refit the parameters monthly; inside
  a month, run the GARCH recursion hour by hour with fixed parameters, then multiply back by the hour profile.
  Treat consecutive valid hours as consecutive (weekend gaps are skipped); document it.

### 6.3 Machine learning models

- **LightGBM:** regression on y = ln RV_{h+1} (L2 loss), features from 5.2 (New York hour as categorical).
  Early stopping on the last 20% of each training window (time order). Hyperparameter search: at most 30 random
  configurations over num_leaves, learning_rate, min_data_in_leaf, feature_fraction, bagging_fraction and
  lambda_l2, scored by mean QLIKE on the 2023 walk-forward predictions.
- **LSTM (PyTorch, CPU):** input = the last 48 valid hours of [ln RV, ln range, abs return, New York hour sin/cos,
  day-of-week sin/cos]; the hour h + 1 calendar and news features are concatenated after the LSTM layer (they are
  known in advance). One LSTM layer (hidden size 32 or 64), dropout, a small dense head, output y. Adam, batch 256,
  at most 50 epochs, early stopping (patience 5) on the last 20% of the training window. Standardise inputs with
  training-window statistics only. Average 3 seeds. Refit quarterly in the walk-forward if monthly is too slow; fix
  that choice in Phase 4, before the test.

### 6.4 From a log forecast to a variance forecast

Models that predict mu = E[ln RV_{h+1}] give the variance forecast h_var = exp(2 mu + 2 s^2), where s^2 is the
residual variance of ln RV on that model's training window (lognormal correction). Seasonal and GARCH give variance
directly. Record this in an explainer; it is a typical viva question.

## 7. Evaluation

### 7.1 Metrics

- **QLIKE (primary):** L = RV^2 / h_var - ln(RV^2 / h_var) - 1 per hour, averaged (Patton 2011). Zero is perfect;
  it penalises under-forecasting more than over-forecasting.
- RMSE of ln RV; MAE of ln RV.
- Every metric overall, for ordinary hours, and for scheduled-news hours (an event inside the target hour).

### 7.2 Statistical test

- **Diebold-Mariano** on the QLIKE loss differential d_t = L_HAR,t - L_model,t: Newey-West (HAC) variance with 24
  lags, the Harvey-Leybourne-Newbold small-sample correction, one-sided (model better).
- Two ML models are compared with HAR, so adjust their two p-values with Holm's method. Report HAR-X, GARCH and
  seasonal comparisons too, labelled as secondary.
- Unit-test the DM function against a hand-worked example.

### 7.3 Success criterion (fixed now; never edit after seeing results)

Machine learning adds value only if an ML model's 2024 QLIKE is lower than HAR's **and** its Holm-adjusted
one-sided DM p-value is below 0.05. Otherwise the result is reported as a tie or a loss. Either answer is valid.
The app uses the model with the best 2023 QLIKE, whatever 2024 shows.

### 7.4 Test-year lock

- Data-access helper: any function that returns rows from 2024 must refuse unless called by `final_test.py`.
- Before Phase 5: write `configs/final.yaml` (chosen hyperparameters, refit frequency, which model the app uses)
  and commit it.
- `python -m volsize final-test --confirm-single-run` records the git commit hash, the sha256 of
  `configs/final.yaml` and the time in `reports/final/LOCK.json`, runs every model on 2024 and writes the results.
  If `LOCK.json` already exists, it refuses. Commit the results immediately.

## 8. Sizing simulation (2024 test year, after the final test)

The sizing rule:

```
F       = forecast hourly move in dollars = sqrt(h_var) * P_h
stop    = k * F                 (k = 2)
size_oz = (balance * risk%) / stop
lots    = size_oz / 100          (contract size 100 oz per lot; check the broker's specification)
```

The simulation, every valid hour of 2024: open at P_h, close at P_{h+1}, move = P_{h+1} - P_h. Compare four sizing
arms, all aiming at 1% risk:

1. Fixed lot, calibrated so that it risks 1% at the median dollar move of 2023.
2. Fixed lot recalibrated monthly on the previous month's median dollar move (a smarter trader without a model).
3. Sized from the HAR forecast.
4. Sized from the best ML forecast (by 2023 QLIKE).

Measures, overall and separately for ordinary and news hours:

- Adverse-case exceedance rate: the share of hours where size_oz x |move| > 1% of balance (the loss a trader on the
  wrong side would have taken). This is the primary sizing measure.
- Coin-flip version: direction = a fair coin (1,000 seeds); share of hours with a loss above 1%, worst hour,
  99th-percentile loss, standard deviation of hourly P&L as a % of balance (mean and 5-95% band across seeds).
- Average profit is zero by design (random direction); say so in the report. The test isolates position size.

Rounding: repeat arms 3 and 4 for a $2,000 account with a 0.01-lot step (1 oz) and minimum lot 0.01. Count hours
where the correct size rounds to zero (skip) or where the minimum lot would exceed 1% risk. Also run a $20,000
account. On small accounts the lot step is coarse; report that finding plainly.

## 9. The Streamlit app

- Replay mode: the user picks any hour of 2024. The app reads precomputed forecasts from `app/data/` (no training
  in the app).
- Inputs: balance (USD), risk per trade (%), stop multiple k (default 2), contract size (default 100 oz), lot step
  and minimum lot (default 0.01).
- Outputs: forecast move for the next hour in dollars; stop distance; lot size rounded down to the lot step; actual
  risk after rounding; a warning when even the minimum lot exceeds the chosen risk ("skip, or accept X% risk");
  scheduled US events in the next 24 hours; a chart of the last 5 days of forecast vs realised hourly volatility.
- Show the comparison with a fixed lot for the same hour.
- Every page shows: "Educational tool. It does not predict direction and does not make trading profitable. Most
  retail CFD accounts lose money."
- `app/data/` must be small (hourly 2024 rows only: time, price, forecasts, events). No raw minute data.
- Deploy on Streamlit Community Cloud from the group's GitHub repo (the lead creates the accounts).
- Stretch only, after Phase 7: live mode with the MetaTrader 5 Python package (Windows only).

## 10. Phases, acceptance checks and checkpoints

| Phase | Weeks | Work | Acceptance checks (all must pass) |
|---|---|---|---|
| 0 Setup | 1 | Repo layout, venv, requirements, config, CLI skeleton, pytest running, README stub, `.gitignore`. | `python -m volsize setup-check` reports the Python version, every library version and which raw files it finds. `pytest` passes. |
| 1 Data | 2-3 | Load, clean, clock check, coverage, event calendar. | Clock rule chosen with evidence (4.2); coverage tables; 2023 holes reported; calendar complete with sources and 10 hand checks. **Checkpoint.** |
| 2 Targets and features | 3 | Hourly table, targets, features, leakage tests. | Future-perturbation test passes; feature summary table; figures: mean RV by New York hour, RV on news hours vs ordinary hours. **Checkpoint.** |
| 3 Baselines and evaluation code | 3-4 | Seasonal, HAR, HAR-X, GARCH; QLIKE, DM, walk-forward harness; 2023 results only. | Metric and DM unit tests pass; 2023 table for all baselines (all of 2023 and 2023 without Feb-Jul). **Checkpoint.** |
| 4 ML models | 5-7 | LightGBM and LSTM, tuning on 2023, model choice, `configs/final.yaml`. | 2023 comparison table, feature importance (LightGBM gain), learning curves for the LSTM; `final.yaml` committed. **Checkpoint: the lead approves the frozen settings.** |
| 5 Final test | 8 | One run on 2024; sizing simulation. | `LOCK.json`, 2024 results table with DM p-values (Holm-adjusted), success criterion applied word for word, sizing tables. Results committed. **Checkpoint.** |
| 6 App | 6-8 | Streamlit app on precomputed data; deploy. | App runs locally with `streamlit run app/streamlit_app.py`; the worked example below reproduces; disclaimer visible. |
| 7 Report assets | 9-10 | Figures, tables, `reports/RESULTS.md`, README, explainers. | Every number in `RESULTS.md` traced to a file; README reproduces everything from a fresh clone plus the raw zips. **Checkpoint.** |

Worked example the lot-size function and the app must reproduce (unit test):

| | Quiet hour | Jobs-report hour |
|---|---|---|
| Balance, risk | $2,000, 1% = $20 | $2,000, 1% = $20 |
| Forecast move F | $5 | $15 |
| Stop (2F) | $10 | $30 |
| Loss per 1.00 lot at the stop | $1,000 | $3,000 |
| Size | 0.02 lots | 0.0067 lots: below the 0.01 minimum |
| App says | Trade 0.02 lots | Even 0.01 lots risks 1.5%: skip, or accept the higher risk |

## 11. Report material to generate (Phase 7)

Figures (PNG, 150 dpi, readable in a printed report):

1. Data coverage by month (share of valid hours), with Feb-Jul 2023 marked.
2. Clock check: NFP-day biggest-move minute under both candidate clocks.
3. Mean RV by New York hour (the daily pattern), and RV on news hours vs ordinary hours.
4. Forecast vs realised volatility for a sample month of 2024 (HAR and best ML).
5. QLIKE by model, overall and on news hours, 2023 and 2024.
6. LightGBM feature importance.
7. Sizing: exceedance rate by arm, ordinary vs news hours.
8. App screenshots.

Tables (CSV and Markdown): data summary, model comparison 2023, model comparison 2024 with DM p-values, sizing
results, rounding effect for $2,000 and $20,000 accounts.

`reports/RESULTS.md`: generated by `python -m volsize report` from result files only. Sections: data, clock check,
baselines, ML, final test against the success criterion, sizing simulation, limitations.

Limitations to state: one instrument; bid-only minute bars; hourly horizon only; HistData holes in 2023; the
simulation ignores spreads and commissions; the lognormal correction is an approximation; results on a quiet or
trending year may differ.

## 12. For the group members

- `docs/explainers/<topic>.md`, one per topic: data and clock, targets and features, baselines (HAR, GARCH),
  LightGBM, LSTM, evaluation (QLIKE, Diebold-Mariano, walk-forward), sizing simulation, app. Each: what it does,
  why, the key formula in plain words, how to run it, and 5 likely viva questions with short answers.
- Map to the proposal's roles: 1 lead and integration; 2 data (sections 4-5); 3 baselines and statistics
  (6.2, 7); 4 machine learning (6.3); 5 app and simulation (8-9). Each member should run their own part from a
  fresh clone and be able to explain it.

## 13. References for the report

Andersen and Bollerslev (1997, intraday periodicity); Andersen, Bollerslev, Diebold and Vega (2003, announcement
effects); Bollerslev (1986, GARCH); Cont (2001, stylised facts); Corsi (2009, HAR); Diebold and Mariano (1995);
Harvey, Leybourne and Newbold (1997, DM small-sample correction); Ke et al. (2017, LightGBM); Hochreiter and
Schmidhuber (1997, LSTM); Moreira and Muir (2017, volatility-managed portfolios); Patton (2011, QLIKE); ESMA (2018,
CFD restrictions). Verify every citation's details against the publisher's page before it goes in the report.
