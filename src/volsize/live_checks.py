"""Checks and refits for live mode after the 2025-26 results (lead requests, 2026-12-06).

CLI: `python -m volsize --config configs/config_ext.yaml live-checks` (needs the MT5 terminal for part 2).

1. HAR-X live refit. The app now sizes with HAR-X (DECISIONS.md, 2026-12-06), so HAR-X is refitted exactly like
   the walk-forward refit for December 2026 (all rows with target before 2026-12-01) and saved to
   data/models/live_harx.json. Check: the same code fitted on targets before 2026-11-01 must reproduce the extra
   test's November 2026 HAR-X forecasts (reports/live/live_harx_refit_check.csv).
2. Calibration on MT5 only, one number per model: mean realised variance / mean forecast variance, both from MT5,
   over the feed-check overlap (2026-09-18 to 2026-11-13). Forecasts are out of sample: each month uses the
   walk-forward fit trained on targets before that month (frozen settings), applied through the live code path to
   MT5 bars; realised RV is MT5's own (reports/live/mt5_calibration.csv). Not stacked on the HistData figures.
3. Post-hoc diagnostic (labelled as such, no model changed): on news hours, is LightGBM's loss mostly
   under-forecasting? For 2024 and 2025-26: realised / forecast for LightGBM and HAR-X, the share of news-hour QLIKE
   that comes from under-forecast hours, and how many news hours had realised RV above the highest realised RV in
   that month's training window (reports/extra/posthoc_news_underforecast.csv).
"""

import json
import logging

import numpy as np
import pandas as pd

from volsize.data.access import select_period
from volsize.evaluation.final_test import FINAL_YAML, sha256
from volsize.evaluation.metrics import qlike_per_hour
from volsize.evaluation.tune import load_final
from volsize.evaluation.walkforward import month_start
from volsize.models.har import HAR
from volsize.models.lgbm import LGBM

log = logging.getLogger(__name__)
LIVE_REFIT_MONTH = "2026-12"


def all_rows(cfg):
    """2019-2026 feature rows (development, test and extra periods; both locks are open by now)."""
    features = pd.read_parquet(cfg["paths"]["processed"] / "features.parquet")
    rows = pd.concat([select_period(features, cfg, p, time_col="target_hour")
                      for p in ("development", "test", "extra")])
    return rows.sort_index()


def fit_harx(rows, month):
    train = rows[rows["target_hour"] < month_start(month)]
    return HAR(with_news=True).fit(train), len(train)


def save_live_harx(cfg, rows):
    fitted, n = fit_harx(rows, LIVE_REFIT_MONTH)
    meta = {"model": "harx", "settings": "configs/final.yaml (frozen HAR-X spec)",
            "final_yaml_sha256": sha256(FINAL_YAML),
            "trained_on_targets_before_utc": month_start(LIVE_REFIT_MONTH).isoformat(), "training_rows": n,
            "beta": [float(b) for b in fitted["beta"]], "smearing_factor": fitted["smear"]}
    folder = cfg["paths"]["live_model"]
    (folder / "live_harx.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # Reproduction check against the extra test's November 2026 HAR-X forecasts.
    fast = pd.read_parquet(cfg["paths"]["processed"] / "predictions" / "extra_fast.parquet")
    nov = fast[pd.DatetimeIndex(fast["target_hour"]).strftime("%Y-%m") == "2026-11"]
    fitted_nov, _ = fit_harx(rows, "2026-11")
    again = HAR(with_news=True).predict(fitted_nov, rows.loc[nov.index])["h"]
    check = pd.DataFrame([{"month": "2026-11", "hours": len(nov),
                           "max_abs_relative_diff": float((again / nov["h_harx"] - 1).abs().max())}])
    check.to_csv(cfg["paths"]["reports"] / "live" / "live_harx_refit_check.csv", index=False)
    return meta, check


def mt5_calibration(cfg, rows):
    from volsize import mt5_feed
    from volsize.data.clock import scheduled_hours
    from volsize.features.targets import hourly_table
    from volsize.live import decision_row, live_events

    live = cfg["live"]
    window = pd.read_csv(cfg["paths"]["reports"] / "live" / "feed_check_window.csv").iloc[0]
    start, end = pd.Timestamp(window["start_utc"]), pd.Timestamp(window["end_utc"])
    final = load_final()
    events = live_events(cfg)
    months = sorted(set(pd.date_range(start, end - pd.Timedelta(hours=1), freq="h").strftime("%Y-%m")))
    fits = {}
    for m in months:
        cutoff = month_start(m)
        train = rows[rows["target_hour"] < cutoff].copy()
        train.attrs["month_start"] = cutoff
        model = LGBM.from_final(final)
        fits[m] = {"lgbm": (model, model.fit(train)), "harx": fit_harx(rows, m)[0]}

    mt5_feed.connect(live["symbol"])
    try:
        bars = mt5_feed.minute_bars(live["symbol"], start - pd.Timedelta(days=live["history_days"] + 1), end,
                                    live["server_utc_offset_hours"])
    finally:
        mt5_feed.disconnect()
    realised = hourly_table(bars, cfg, grid=scheduled_hours(start, end))
    out = []
    for h in scheduled_hours(start, end - pd.Timedelta(hours=1)):
        target = h + pd.Timedelta(hours=1)
        if target not in realised.index or not bool(realised.loc[target, "valid"]):
            continue
        b = bars[(bars["ts_utc"] >= h - pd.Timedelta(days=live["history_days"]))
                 & (bars["ts_utc"] < h + pd.Timedelta(minutes=59))]
        row, _, _ = decision_row(b, events, cfg, h)
        if row is None:
            continue
        f = fits[target.strftime("%Y-%m")]
        model, fitted = f["lgbm"]
        out.append({"target_hour": target, "rv2_mt5": float(realised.loc[target, "rv2"]),
                    "h_lgbm": float(model.predict(fitted, row)["h"].iloc[0]),
                    "h_harx": float(HAR(with_news=True).predict(f["harx"], row)["h"].iloc[0])})
    per_hour = pd.DataFrame(out)
    summary = pd.DataFrame([{"model": m, "hours": len(per_hour), "start_utc": start, "end_utc": end,
                             "mean_realised_over_mean_forecast_variance":
                                 per_hour["rv2_mt5"].mean() / per_hour[f"h_{m}"].mean(),
                             "mean_realised_over_mean_forecast_vol":
                                 np.sqrt(per_hour["rv2_mt5"]).mean() / np.sqrt(per_hour[f"h_{m}"]).mean()}
                            for m in ("lgbm", "harx")])
    summary.to_csv(cfg["paths"]["reports"] / "live" / "mt5_calibration.csv", index=False, float_format="%.4f")
    return summary


def news_underforecast(cfg, rows):
    """Post-hoc: news-hour under-forecasting for LightGBM and HAR-X, 2024 and 2025-26."""
    pred = cfg["paths"]["processed"] / "predictions"
    periods = {"2024": pd.read_parquet(cfg["paths"]["processed"].parent / "predictions" / "final_2024.parquet"),
               "2025-26": pd.read_parquet(pred / "extra_fast.parquet")}
    target_all = pd.DatetimeIndex(rows["target_hour"])
    out = []
    for label, frame in periods.items():
        news = frame[frame["is_news"]]
        month = pd.DatetimeIndex(news["target_hour"]).strftime("%Y-%m")
        train_max = {m: rows["rv2_target"][target_all < month_start(m)].max() for m in sorted(set(month))}
        above = news["rv2_target"].to_numpy() > np.array([train_max[m] for m in month])
        for m in ("lgbm", "harx"):
            loss = np.asarray(qlike_per_hour(news["rv2_target"], news[f"h_{m}"]))
            under = news["rv2_target"].to_numpy() > news[f"h_{m}"].to_numpy()
            out.append({"period": label, "model": m, "news_hours": len(news),
                        "mean_realised_over_mean_forecast_variance": news["rv2_target"].mean() / news[f"h_{m}"].mean(),
                        "median_realised_over_forecast_variance": float(np.median(news["rv2_target"] / news[f"h_{m}"])),
                        "under_forecast_hours": int(under.sum()),
                        "share_of_news_qlike_from_under_forecast_hours": float(loss[under].sum() / loss.sum()),
                        "mean_qlike_news": float(loss.mean()),
                        "news_hours_realised_above_training_max": int(above.sum()),
                        "max_forecast_variance_on_news_hours": float(news[f"h_{m}"].max()),
                        "max_realised_variance_on_news_hours": float(news["rv2_target"].max())})
    table = pd.DataFrame(out)
    table.to_csv(cfg["paths"]["extra"] / "posthoc_news_underforecast.csv", index=False, float_format="%.6g")
    return table


def run(cfg):
    rows = all_rows(cfg)
    meta, check = save_live_harx(cfg, rows)
    log.info("HAR-X live refit: %d rows; November reproduction max relative diff %.2e", meta["training_rows"],
             check["max_abs_relative_diff"].iloc[0])
    log.info("news under-forecast (post-hoc): %s", news_underforecast(cfg, rows).to_dict(orient="records"))
    log.info("MT5 calibration: %s", mt5_calibration(cfg, rows).to_dict(orient="records"))
    return 0
