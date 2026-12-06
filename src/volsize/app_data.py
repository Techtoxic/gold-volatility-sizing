"""Precomputed data for the Streamlit app (brief section 9). CLI:

    python -m volsize --config configs/config_ext.yaml build-app-data

Writes app/data/ (small, committed, no minute data):
- replay_hours.parquet: one row per scored hour of the 2024 test and of the 2025-26 extra test, with the price at
  the decision, the realised move and realised volatility in dollars, and the forecast dollar move F of every
  sizing arm: fixed lot (RMS$ of the previous year), monthly fixed lot (RMS$ of the previous month), HAR, HAR-X and
  LightGBM. These are the same numbers the sizing simulation uses (evaluation/simulate.py).
- events.csv: scheduled NFP, CPI and FOMC releases (project calendar plus upcoming dates for live mode).
- app_data_sources.json: which prediction files and calibration values were used.
- test_summary.json: the headline results of both tests, copied from the result files (reports/final and
  reports/extra), so every number the app's "The tests" page shows comes from a file a script wrote.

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


def test_summary(folder, tag, label, first, last):
    """Headline numbers of one test, read from its result files."""
    q = pd.read_csv(folder / f"results_{tag}.csv")
    c = pd.read_csv(folder / f"{'success_criterion' if tag == '2024' else 'criterion_style'}_{tag}.csv")
    sz = pd.read_csv(folder / f"sizing_{tag}.csv")
    rd = pd.read_csv(folder / f"sizing_rounding_{tag}.csv")
    small = rd[(rd["balance_usd"] == rd["balance_usd"].min()) & (rd["hours_subset"] == "all")]
    return {"label": label, "first_month": first, "last_month": last,
            "hours": int(q.loc[q["hours_subset"] == "all", "hours"].iloc[0]),
            "news_hours": int(q.loc[q["hours_subset"] == "news", "hours"].iloc[0]),
            "qlike": {r.model: r.qlike for r in q[q["hours_subset"] == "all"].itertuples()},
            "qlike_news": {r.model: r.qlike for r in q[q["hours_subset"] == "news"].itertuples()},
            "criterion": {r.model: {"verdict": r.verdict, "p_holm_vs_har": r.p_holm_vs_har,
                                    "p_one_sided_vs_harx": r.p_one_sided_vs_harx} for r in c.itertuples()},
            "exceedance": {r.arm: r.exceedance_rate for r in sz[sz["hours_subset"] == "all"].itertuples()},
            "exceedance_news": {r.arm: r.exceedance_rate for r in sz[sz["hours_subset"] == "news"].itertuples()},
            "small_account_usd": int(small["balance_usd"].iloc[0]),
            "small_account_skip_share": {r.arm: r.skip_share for r in small.itertuples()},
            "source": f"{folder.parent.name}/{folder.name}/*_{tag}.csv"}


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
    summary = [test_summary(cfg["paths"]["final"], "2024", "2024 test", "2024-01", "2024-12"),
               test_summary(cfg["paths"]["extra"], "2025_2026", "2025-26 extra test", "2025-01", "2026-11")]
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "app_data_sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    log.info("app data written: %d hours (%s)", len(table), sources)
    return 0
