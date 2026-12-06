# Phase 0: Setup

## What was built

- Python 3.11.9 virtual environment in `.venv` (Python 3.11 was installed with `py install 3.11`; the laptop only
  had 3.14).
- `requirements.txt` (direct dependencies) and `requirements.lock` (`pip freeze`, exact versions).
- `pyproject.toml`: the `volsize` package lives in `src/volsize` and is installed in editable mode.
- `configs/config.yaml`: paths, split dates, hour and bad-print thresholds, feature windows, model settings,
  sizing settings, seed.
- `src/volsize/config.py`: loads the config, makes paths absolute, fixes seeds.
- `src/volsize/data/access.py`: the test-year lock. `select_period(df, cfg, "test")` raises `LockedYearError`
  unless called from `volsize.evaluation.final_test`.
- `src/volsize/__main__.py`: CLI with every command from the brief. `setup-check` works; the others say which
  phase builds them.
- Folder layout from brief section 3, `.gitignore` (ignores `data/` and `.venv/`), README stub,
  `docs/DECISIONS.md`.
- `tests/test_setup.py`: 8 tests (config, split dates, test-year lock, HistData zip discovery, CLI).

## Commands to reproduce

```powershell
py install 3.11
py -V:3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock
.venv\Scripts\python -m pip install -e . --no-deps
.venv\Scripts\python -m volsize setup-check
.venv\Scripts\python -m pytest
```

## Key results

- `setup-check`: Python 3.11.9; pandas 3.1.2, numpy 2.4.6, scipy 1.17.1, statsmodels 0.15.0, arch 9.0.0,
  scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.15.0 (CPU), pyarrow 26.0.1, pyyaml 6.0.4, matplotlib 3.11.2,
  streamlit 1.68.0, pytest 9.2.0. No HistData zips yet; no calendar files; `FRED_API_KEY` not set.
- `pytest`: 8 passed.

## Open issues (for the lead, before Phase 1)

See the list in the Phase 0 checkpoint message; the main ones are the 2024 data used by the clock check and
coverage, the meaning of "last 24 valid hours" with the 18-of-24 rule, the fixed-lot calibration in the sizing
simulation, and the residual variance used in the lognormal correction for LightGBM/LSTM.
