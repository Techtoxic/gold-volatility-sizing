# Phase 6: the Streamlit app

Status: the app runs locally and its acceptance checks pass. Deployment to Streamlit Community Cloud needs the
lead's account. The 2025-26 LSTM stage is still running in the background (it does not affect the app).

## What was built

- **`python -m volsize --config configs/config_ext.yaml build-app-data`** (`src/volsize/app_data.py`) writes
  `app/data/`:
  - one row per scored hour of the 2024 test and the 2025-26 extra test (15,941 rows, 1.1 MB, no minute data);
  - in each row: the price at the decision, the realised move, and the forecast dollar move F of every sizing arm
    (fixed, monthly, HAR, HAR-X, LightGBM). These are the same numbers as the sizing simulation.
- **`streamlit run app/streamlit_app.py`** has two pages.
  - **Replay a past hour:** pick a test period, a day and an hour, in New York time.
    - HAR-X sizes the lots, with LightGBM shown beside it and the fixed lot for comparison.
    - For each it shows the forecast move, the stop, the lots rounded down, the risk taken after rounding, and the
      skip warning.
    - "What happened": the hour's real price change and the loss if on the wrong side.
    - Scheduled US events in the next 24 hours, and a 5-day chart of forecast vs realised.
    - A box to type your own forecast move, which reproduces the brief's worked example.
  - **Live:** reads the files that live mode writes.
    - The current hour's HAR-X and LightGBM forecasts and lots, the market status, events in the next 24 hours,
      and the forecast-vs-realised log.
    - Weekends, the daily break, a stale feed and a stopped process all show "no forecast" and no lot size.
- **Shared helpers:** `sizing.lot_decision` produces every number and message the app shows.
- **Disclaimer:** shown on every page.
- **App model:** lots are sized with HAR-X and LightGBM is shown beside it. This was decided after the 2025-26
  results, and the app says so (DECISIONS.md, 2026-12-06).

## Acceptance checks (brief section 10)

| Check | Result |
|---|---|
| App runs locally with `streamlit run app/streamlit_app.py` | Yes; both pages checked in a browser and by `tests/test_live_app.py` (Streamlit AppTest) |
| Worked example reproduces | $2,000, 1%: F = $5 gives stop $10 and "Trade 0.02 lots"; F = $15 gives "Even 0.01 lots risks 1.5%: skip, or accept the higher risk" (`tests/test_final.py`, `tests/test_live_app.py`) |
| Disclaimer visible | Yes, on both pages (tested) |

## Also done in this phase (lead requests)

- **HAR-X live refit, checked:** it reproduces the extra test's November 2026 forecasts exactly. Live mode now logs
  both models every hour. The loop was restarted with the new code before its first forecast.
- **Calibration on MT5 alone** (8 weeks, 900 hours, out of sample), mean realised / mean forecast variance:
  HAR-X 0.971, LightGBM 0.945.
- **Replay leakage test:** added. A forecast at T is identical when the bars after T are removed or replaced by
  noise. The test fails if the cut-off is moved past T.
- **Post-hoc news-hour diagnostic:** `reports/extra/posthoc_news_underforecast.csv`.
- **Slides:** `docs/slides_outline.md` and `docs/slides_live_note.md`.

## Commands

```powershell
.venv\Scripts\python -m volsize --config configs/config_ext.yaml live-checks
.venv\Scripts\python -m volsize --config configs/config_ext.yaml build-app-data
.venv\Scripts\streamlit run app/streamlit_app.py
.venv\Scripts\python -m volsize --config configs/config_ext.yaml live
```

## Open issues

1. **Deploy:** deploying on Streamlit Community Cloud needs the lead's account. The entry point is
   `app/streamlit_app.py`, and `MetaTrader5` is now Windows-only in the requirements. On the cloud, the Live page
   will say "not running", because live mode only runs on the lead's laptop.
2. **LSTM stage:** finished; `build-app-data` was rerun on the full 2025-26 predictions (the app's numbers did not
   change) and the 2025-26 tables were updated.
3. **Screen capture:** record the live app the day before the presentation. The lead does this, or reminds me.
