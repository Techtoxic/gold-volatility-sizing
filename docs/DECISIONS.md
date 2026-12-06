# Decisions log

Every choice the brief left open: date, decision, reason. Newest at the bottom.

| Date | Decision | Reason |
|---|---|---|
| 2026-12-06 | Project root is this folder (not a `vol-sizing/` subfolder as drawn in brief section 3). | The lead created the project here; the layout below the root follows the brief. |
| 2026-12-06 | Python 3.11.9 installed with the official Python install manager (`py install 3.11`); the venv uses it. | Brief section 3 asks for 3.11; the laptop only had 3.14. |
| 2026-12-06 | Package installed in editable mode from `src/` via `pyproject.toml`; pytest also gets `pythonpath = src`. | Makes `python -m volsize <command>` work from the project root without extra setup. |
| 2026-12-06 | torch installed from PyPI (on Windows that is the CPU build). | Brief: CPU only. No special index URL needed. |
| 2026-12-06 | Test-year lock lives in `src/volsize/data/access.py` (`select_period`). It refuses `period="test"` unless the caller module is `volsize.evaluation.final_test`. | Brief 7.4. Built in Phase 0 so the rule is enforced from the first line of data code. How `simulate` and `build-app-data` get 2024 rows after the final run is an open question for the lead. |
| 2026-12-06 | HistData zips are recognised by the CSV name inside them (`..._XAUUSD_M1_<year>.csv`), not by the zip file name. | The lead downloads by hand; the zip name does not need to be exact. |
| 2026-12-06 | HistData spec page (read 2026-12-06, histdata.com "Data files detailed specification"): M1 ASCII is `;`-delimited, columns DateTime;Open;High;Low;Close;Volume, timestamp `YYYYMMDD HHMMSS`, all prices labelled "Bid Quote", time zone stated as EST without daylight saving. The page does not say in words whether the stamp is the bar's open time. XAUUSD 2019-2024 are each offered as one yearly zip `HISTDATA_COM_ASCII_XAUUSD_M1_<year>.zip`. | Brief 4.1 asks to verify. Still to confirm on the real files in Phase 1 (the spec's example is EURUSD). |
