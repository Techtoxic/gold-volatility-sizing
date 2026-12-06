# Safer Position Sizing with Volatility Forecasts

University AI unit group project. We forecast how far gold (XAUUSD) is likely to move in the next hour and turn
that forecast into a position size that keeps the risk per trade near a fixed share of the account. Full
specification: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

> Educational tool. It does not predict direction and does not make trading profitable. Most retail CFD accounts
> lose money.

**Status:** Phase 1 (data) built, at the checkpoint. See [docs/progress/](docs/progress/).

## Install (Windows, macOS or Linux)

Needs Python 3.11. On Windows with the Python install manager: `py install 3.11`.

```powershell
py -V:3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m volsize setup-check
.venv\Scripts\python -m pytest
```

(macOS/Linux: `python3.11 -m venv .venv` and `.venv/bin/python` instead.)

## Data

Raw data is not in git. Put the HistData XAUUSD M1 ASCII yearly zips (2019-2024) in `data/raw/histdata/`
without unpacking or renaming them. `setup-check` lists which years it finds.

Calendar sources:
- FRED API key in the environment variable `FRED_API_KEY` (free key from fred.stlouisfed.org). On Windows, set it
  once in PowerShell without it entering your history, then restart your terminal:
  `[Environment]::SetEnvironmentVariable("FRED_API_KEY", (Read-Host "Paste your FRED API key"), "User")`
- BLS blocks scripts, so save these two pages by hand ("Webpage, HTML only") into `data/raw/calendar/`:
  https://www.bls.gov/bls/news-release/empsit.htm as `bls_empsit_archive.htm` and
  https://www.bls.gov/bls/news-release/cpi.htm as `bls_cpi_archive.htm`.
- The Federal Reserve FOMC pages are downloaded by the `calendar` command.

## Pipeline

Every step runs as `python -m volsize <command>`:
`setup-check`, `load`, `calendar`, `clock-check`, `clean`, `features`, `baselines`, `tune`, `final-test`, `simulate`,
`build-app-data`, `report`. Commands of later phases say "not built yet" until their phase is done.
