# Safer Position Sizing with Volatility Forecasts

University AI unit group project. We forecast how far gold (XAUUSD) is likely to move in the next hour and turn
that forecast into a position size that keeps the risk per trade near a fixed share of the account. Full
specification: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).

> Educational tool. It does not predict direction and does not make trading profitable. Most retail CFD accounts
> lose money.

**Status:** Phase 0 (setup) done. See [docs/progress/](docs/progress/).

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

## Pipeline

Every step runs as `python -m volsize <command>`:
`setup-check`, `load`, `clean`, `calendar`, `features`, `baselines`, `tune`, `final-test`, `simulate`,
`build-app-data`, `report`. Commands of later phases say "not built yet" until their phase is done.
