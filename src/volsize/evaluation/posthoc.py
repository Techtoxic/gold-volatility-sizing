"""Post-hoc description of the 2024 final test (lead request). No model is changed or re-run.

CLI `python -m volsize posthoc` reads the saved predictions and writes:
- reports/final/posthoc_qlike_gap_by_month_2024.csv: mean QLIKE of HAR-X minus LightGBM per target month;
- reports/final/posthoc_qlike_gap_by_ny_hour_2024.csv: the same per New York hour of the target hour;
- reports/final/posthoc_calibration.csv: mean realised variance / mean forecast variance per model, for the
  2022-23 validation predictions and for 2024 (1 = right on average; above 1 = forecasts too low);
- reports/final/posthoc_news_breach_2024.csv: wrong-side breach rate on the 2024 news hours for HAR, HAR-X and
  LightGBM, copied from the sizing simulation.
- reports/final/posthoc_asia_open_by_dst_2024.csv (lead's optional diagnostic): the HAR-X minus LightGBM gap for
  the New York evening hours, split by US daylight saving time on/off. Asian markets do not change their clocks, so
  the Tokyo/Shanghai morning falls one New York hour later in US winter than in US summer; New York-hour dummies
  cannot follow that shift, while LightGBM also sees the UTC hour.
"""

import logging

import pandas as pd

from volsize.data.clock import NEW_YORK
from volsize.evaluation.metrics import qlike_per_hour
from volsize.evaluation.tune import load_all_predictions

log = logging.getLogger(__name__)
MODELS = ["seasonal", "har", "harx", "garch", "lgbm", "lstm"]


def gap_table(frame, key):
    loss_harx = qlike_per_hour(frame["rv2_target"], frame["h_harx"])
    loss_lgbm = qlike_per_hour(frame["rv2_target"], frame["h_lgbm"])
    d = pd.DataFrame({key: key_values(frame, key), "qlike_harx": loss_harx, "qlike_lgbm": loss_lgbm,
                      "is_news": frame["is_news"].to_numpy()})
    out = d.groupby(key).agg(hours=("qlike_harx", "size"), news_hours=("is_news", "sum"),
                             qlike_harx=("qlike_harx", "mean"), qlike_lgbm=("qlike_lgbm", "mean"))
    out["gap_harx_minus_lgbm"] = out["qlike_harx"] - out["qlike_lgbm"]
    return out.reset_index()


def key_values(frame, key):
    target = pd.DatetimeIndex(frame["target_hour"])
    if key == "month":
        return target.strftime("%Y-%m")
    return target.tz_convert(NEW_YORK).hour


def asia_open_by_dst(frame, ny_hours=(19, 20, 21, 22, 0)):
    target = pd.DatetimeIndex(frame["target_hour"])
    ny = target.tz_convert(NEW_YORK)
    d = pd.DataFrame({"ny_hour": ny.hour, "utc_hour": target.hour,
                      "us_dst": ["on" if t.dst() != pd.Timedelta(0) else "off" for t in ny],
                      "qlike_harx": qlike_per_hour(frame["rv2_target"], frame["h_harx"]),
                      "qlike_lgbm": qlike_per_hour(frame["rv2_target"], frame["h_lgbm"])})
    d = d[d["ny_hour"].isin(ny_hours)]
    out = d.groupby(["ny_hour", "us_dst", "utc_hour"]).agg(hours=("qlike_harx", "size"),
                                                           qlike_harx=("qlike_harx", "mean"),
                                                           qlike_lgbm=("qlike_lgbm", "mean"))
    out["gap_harx_minus_lgbm"] = out["qlike_harx"] - out["qlike_lgbm"]
    return out.reset_index()


def calibration(frame, label):
    return pd.DataFrame([{"period": label, "model": m, "hours": len(frame),
                          "mean_realised_over_mean_forecast": frame["rv2_target"].mean() / frame[f"h_{m}"].mean()}
                         for m in MODELS])


def run(cfg):
    final_dir = cfg["paths"]["tables"].parent / "final"
    f2024 = pd.read_parquet(cfg["paths"]["processed"] / "predictions" / "final_2024.parquet")
    validation, *_ = load_all_predictions(cfg)

    gap_table(f2024, "month").round(5).to_csv(final_dir / "posthoc_qlike_gap_by_month_2024.csv", index=False)
    gap_table(f2024, "ny_hour").round(5).to_csv(final_dir / "posthoc_qlike_gap_by_ny_hour_2024.csv", index=False)
    pd.concat([calibration(validation, "2022-2023"), calibration(f2024, "2024")]).round(4).to_csv(
        final_dir / "posthoc_calibration.csv", index=False)
    asia_open_by_dst(f2024).round(5).to_csv(final_dir / "posthoc_asia_open_by_dst_2024.csv", index=False)
    sizing = pd.read_csv(final_dir / "sizing_2024.csv")
    news = sizing[(sizing["hours_subset"] == "news") & sizing["arm"].isin(["har", "harx", "best_ml_lgbm"])]
    news[["arm", "hours", "exceedance_rate", "max_loss_if_wrong_pct", "mean_loss_if_wrong_pct"]].to_csv(
        final_dir / "posthoc_news_breach_2024.csv", index=False)
    log.info("post-hoc tables written to %s", final_dir)
    return 0
