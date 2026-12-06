"""Precomputed data for the Streamlit app (brief section 9). CLI:

    python -m volsize --config configs/config_ext.yaml build-app-data

Writes app/data/ (small, committed, no minute data):
- replay_hours.parquet: one row per scored hour of the 2024 test and of the 2025-26 extra test, with the price at
  the decision, the realised move and realised volatility in dollars, and the forecast dollar move F of every
  sizing arm: fixed lot (RMS$ of the previous year), monthly fixed lot (RMS$ of the previous month), HAR, HAR-X and
  LightGBM. These are the same numbers the sizing simulation uses (evaluation/simulate.py).
- events.csv: scheduled NFP, CPI and FOMC releases (project calendar plus upcoming dates for live mode).
- app_data_sources.json: which prediction files and calibration values were used.

2025-26 uses the full extra-test predictions when the lstm stage has finished, otherwise the fast stage's.
"""

import json
import logging

import numpy as np
import pandas as pd

from volsize.data.access import select_period
from volsize.data.calendar import load_events
from volsize.evaluation.simulate import arm_moves, price_moves

log = logging.getLogger(__name__)

ARMS = {"fixed": "fixed", "monthly": "monthly", "har": "har", "harx": "harx", "best_ml_lgbm": "lgbm"}


def period_table(frame, hourly, calib_year, label):
    trades, dropped = price_moves(frame, hourly)
    moves, calibration = arm_moves(trades, hourly, calib_year, "lgbm")
    out = pd.DataFrame({
        "period": label,
        "decision_hour": trades.index,
        "target_hour": pd.DatetimeIndex(trades["target_hour"]),
        "price": trades["p_h"].to_numpy(),
        "price_next": trades["p_next"].to_numpy(),
        "realised_move_usd": np.sqrt(trades["rv2_target"].to_numpy()) * trades["p_h"].to_numpy(),
        "is_news": trades["is_news"].to_numpy(),
    })
    for arm, short in ARMS.items():
        out[f"F_{short}"] = moves[arm].to_numpy()
    return out.reset_index(drop=True), calibration, dropped


def run(cfg):
    processed = cfg["paths"]["processed"]
    pred = processed / "predictions"
    out_dir = cfg["paths"]["app_data"]
    out_dir.mkdir(parents=True, exist_ok=True)
    hourly_all = pd.read_parquet(processed / "hourly.parquet")
    dev = select_period(hourly_all, cfg, "development")
    test = select_period(hourly_all, cfg, "test")
    extra = select_period(hourly_all, cfg, "extra")

    f2024 = pd.read_parquet(processed.parent / "predictions" / "final_2024.parquet")
    full_extra = pred / "extra_2025_2026.parquet"
    extra_file = full_extra if full_extra.exists() else pred / "extra_fast.parquet"
    f_extra = pd.read_parquet(extra_file)

    t2024, cal2024, d2024 = period_table(f2024, pd.concat([dev, test]), 2023, "2024 test")
    t_extra, cal_extra, d_extra = period_table(f_extra, pd.concat([dev, test, extra]), 2024, "2025-26 extra test")
    table = pd.concat([t2024, t_extra], ignore_index=True)
    table.to_parquet(out_dir / "replay_hours.parquet", index=False)

    events = load_events(cfg)[["event_type", "release_utc"]]
    upcoming = cfg["paths"].get("live_events")
    if upcoming is not None and upcoming.exists():
        more = pd.read_csv(upcoming)[["event_type", "release_utc"]]
        more["release_utc"] = pd.to_datetime(more["release_utc"], utc=True)
        events = pd.concat([events, more]).drop_duplicates()
    events.sort_values("release_utc").to_csv(out_dir / "events.csv", index=False)

    sources = {"2024 test": {"predictions": "data/processed/predictions/final_2024.parquet",
                             "rows": len(t2024), "rows_without_both_closes": d2024,
                             "fixed_lot_calibration": cal2024["fixed_rms_usd_2023"]},
               "2025-26 extra test": {"predictions": str(extra_file.relative_to(processed.parents[2])).replace("\\", "/"),
                                      "rows": len(t_extra), "rows_without_both_closes": d_extra,
                                      "fixed_lot_calibration": cal_extra["fixed_rms_usd_2024"]}}
    (out_dir / "app_data_sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    log.info("app data written: %d hours (%s)", len(table), sources)
    return 0
