"""Feature table: one row per decision hour h, every feature known at the end of hour h (brief section 5.2).

Windows count *scheduled* trading hours (lead decision 2): "the last 24 hours" means hour h and the 23 scheduled
hours before it, skipping the daily break and weekends. Holiday closures inside the window count as missing hours.

| Group | Column | Meaning |
|---|---|---|
| Past volatility | ln_rv_h | ln RV of hour h |
| | ln_rv_day | ln sqrt(mean RV^2 over valid hours among the last 24 scheduled hours); needs >= 18 valid |
| | ln_rv_week | same over the last 120 scheduled hours; needs >= 90 valid |
| Range, returns | ln_range_h | ln(high / low) of hour h |
| | ln_range_24h | ln(highest high / lowest low) over the last 24 scheduled hours |
| | ret_h, abs_ret_h | signed and absolute ln(P_h / P_prev), P_prev = close of the previous scheduled hour |
| | ret_24h | ln(P_h / close 24 scheduled hours earlier) |
| Calendar (hour h+1) | ny_hour_next, utc_hour_next | New York and UTC hour of h+1 |
| | ny_weekday_next | New York day of week of h+1 (Monday = 0) |
| | hours_since_open_next | hours from the latest Sunday 18:00 New York to the start of h+1 |
| News | nfp_next, cpi_next, fomc_next | 1 if that release is scheduled inside [h+1, h+2) |
| | event_in_h | 1 if any scheduled release fell inside hour h |
| | hours_to_next_event | hours from the end of h to the next scheduled release, capped at 72 |

Rows are dropped (and counted per reason) when hour h is not valid (lead decision 7), the day/week windows lack
enough valid hours, any feature is missing (for example no hourly close), or there is no target.

Target columns, kept apart from the features: target_hour, y = ln RV_{h+1}, rv2_target = RV_{h+1}^2.
No scaling or other fitted step happens here: everything is a fixed formula of past data, so nothing can be
"fitted on test rows". Scaling belongs to the model code and is fitted on training rows only.
"""

import logging

import numpy as np
import pandas as pd

from volsize.data.calendar import load_events
from volsize.data.clock import NEW_YORK
from volsize.features.targets import add_target, hourly_table

log = logging.getLogger(__name__)

FEATURES = [
    "ln_rv_h", "ln_rv_day", "ln_rv_week",
    "ln_range_h", "ln_range_24h", "ret_h", "abs_ret_h", "ret_24h",
    "ny_hour_next", "utc_hour_next", "ny_weekday_next", "hours_since_open_next",
    "nfp_next", "cpi_next", "fomc_next", "event_in_h", "hours_to_next_event",
]
TARGET_COLUMNS = ["target_hour", "y", "rv2_target"]
EVENT_TYPES = {"NFP": "nfp_next", "CPI": "cpi_next", "FOMC": "fomc_next"}


def window_mean_rv2(rv2_valid, window, min_valid):
    """Mean RV^2 over the last `window` scheduled hours (positions in the grid, hour h included), using only valid
    hours; NaN when fewer than `min_valid` of them are valid. `rv2_valid` is NaN for invalid hours."""
    return rv2_valid.rolling(window, min_periods=min_valid).mean()


def past_features(table, cfg):
    """Volatility, range and return features for every hour of the grid (all use hour h and earlier only)."""
    f = cfg["features"]
    rv2_valid = table["rv2"].where(table["valid"])
    out = pd.DataFrame(index=table.index)
    out["ln_rv_h"] = np.log(table["rv"].where(table["valid"] & (table["rv"] > 0)))
    out["ln_rv_day"] = 0.5 * np.log(window_mean_rv2(rv2_valid, f["day_window_hours"], f["day_min_valid"]))
    out["ln_rv_week"] = 0.5 * np.log(window_mean_rv2(rv2_valid, f["week_window_hours"], f["week_min_valid"]))
    out["ln_range_h"] = np.log(table["high"] / table["low"])
    day = f["day_window_hours"]
    out["ln_range_24h"] = np.log(table["high"].rolling(day, min_periods=1).max()
                                 / table["low"].rolling(day, min_periods=1).min())
    close = table["close"]
    out["ret_h"] = np.log(close / close.shift(1))
    out["abs_ret_h"] = out["ret_h"].abs()
    out["ret_24h"] = np.log(close / close.shift(day))
    return out


def weekly_open_before(times_utc):
    """Latest Sunday 18:00 New York at or before each time (returned in UTC)."""
    ny = times_utc.tz_convert(NEW_YORK)
    local_date = ny.tz_localize(None).normalize()            # New York calendar date, no time zone
    days_back = (ny.day_of_week + 1) % 7                      # Monday -> 1 ... Sunday -> 0
    this_sunday = local_date - pd.to_timedelta(days_back, unit="D") + pd.Timedelta(hours=18)
    # Localise the naive New York times, so each date gets its own daylight-saving offset.
    open_this = this_sunday.tz_localize(NEW_YORK)
    open_prev = (this_sunday - pd.Timedelta(days=7)).tz_localize(NEW_YORK)
    return open_this.where(open_this <= ny, open_prev).tz_convert("UTC")


def calendar_features(target_hour):
    """Calendar features of hour h+1 (known in advance)."""
    t = pd.DatetimeIndex(target_hour)
    ny = t.tz_convert(NEW_YORK)
    out = pd.DataFrame(index=t)
    out["ny_hour_next"] = ny.hour
    out["utc_hour_next"] = t.hour
    out["ny_weekday_next"] = ny.day_of_week
    out["hours_since_open_next"] = (t - weekly_open_before(t)) / pd.Timedelta(hours=1)
    return out


def news_features(decision_hour, events, cap_hours):
    """Scheduled-release features. Uses only the published calendar, which is known in advance."""
    h = pd.DatetimeIndex(decision_hour)
    next_start = h + pd.Timedelta(hours=1)
    out = pd.DataFrame(index=h)
    release = events["release_utc"]
    hour_of_release = release.dt.floor("h")
    for event_type, column in EVENT_TYPES.items():
        hours_with = set(hour_of_release[events["event_type"] == event_type])
        out[column] = next_start.isin(hours_with).astype(int)
    out["event_in_h"] = h.isin(set(hour_of_release)).astype(int)

    times = np.sort(release.to_numpy(dtype="datetime64[ns]") if release.dt.tz is None
                    else release.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]"))
    starts = next_start.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(times, starts, side="left")
    has_next = idx < len(times)
    gap = np.full(len(starts), np.inf)
    gap[has_next] = (times[idx[has_next]] - starts[has_next]) / np.timedelta64(1, "h")
    out["hours_to_next_event"] = np.minimum(gap, cap_hours)
    return out


def build_feature_table(bars, events, cfg):
    """Hourly table + feature table from clean minute bars and the event calendar.

    Returns (hourly table, feature table, drop counts). The feature table has one row per kept decision hour,
    indexed by decision hour h (start of hour, UTC), with FEATURES then TARGET_COLUMNS.
    """
    table = hourly_table(bars, cfg)
    past = past_features(table, cfg)
    target = add_target(table)
    cal = calendar_features(target["target_hour"])
    cal.index = table.index
    news = news_features(table.index, events, cfg["features"]["hours_until_event_cap"])
    rows = pd.concat([past, cal, news, target], axis=1)[FEATURES + TARGET_COLUMNS]

    drops = {"scheduled_hours": len(rows)}
    keep = table["valid"].to_numpy().copy()
    drops["dropped_hour_h_not_valid"] = int((~keep).sum())
    windows_ok = rows[["ln_rv_day", "ln_rv_week"]].notna().all(axis=1).to_numpy()
    drops["dropped_short_rv_windows"] = int((keep & ~windows_ok).sum())
    keep &= windows_ok
    features_ok = rows[FEATURES].notna().all(axis=1).to_numpy() & np.isfinite(rows[FEATURES]).all(axis=1).to_numpy()
    drops["dropped_missing_feature"] = int((keep & ~features_ok).sum())
    keep &= features_ok
    target_ok = rows["y"].notna().to_numpy()
    drops["dropped_no_target"] = int((keep & ~target_ok).sum())
    keep &= target_ok
    drops["rows_kept"] = int(keep.sum())
    features = rows[keep].copy()
    features.index.name = "decision_hour"
    return table, features, drops


def run(cfg, rule_name=None):
    """CLI `features [--bad-print-rule NAME]`: build the hourly and feature tables, run the leakage test, write
    summaries (2019-2023). With a bad-print rule other than the main one (Phase 3 sensitivity check only), it reads
    minutes_clean_NAME.parquet and writes hourly_NAME / features_NAME, without summaries or figures."""
    from volsize.data.access import select_period
    from volsize.features.leakage import future_perturbation_check
    from volsize.reporting.figures import plot_reopen_rv, plot_rv_by_ny_hour, plot_rv_news_vs_ordinary

    paths = cfg["paths"]
    suffix = "" if rule_name in (None, "none", cfg["bad_print_rule"]) else f"_{rule_name}"
    bars = pd.read_parquet(paths["interim"] / f"minutes_clean{suffix}.parquet")
    events = load_events(cfg)

    # Leakage test first, on real development data (2021, first half): nothing is written if it fails.
    sample = bars[(bars["ts_utc"] >= "2021-01-01") & (bars["ts_utc"] < "2021-07-01")]
    check = future_perturbation_check(sample, events, cfg, n_times=20, seed=cfg["seed"])
    check.to_csv(paths["tables"] / f"leakage_future_perturbation{suffix}.csv", index=False)
    if not check["passed"].all():
        raise SystemExit("Future-perturbation test FAILED; see reports/tables/leakage_future_perturbation.csv")
    log.info("future-perturbation test passed at %d decision times", len(check))

    table, features, drops = build_feature_table(bars, events, cfg)
    table.to_parquet(paths["processed"] / f"hourly{suffix}.parquet")
    features.to_parquet(paths["processed"] / f"features{suffix}.parquet")
    if suffix:
        pd.Series(drops).rename("rows").to_csv(paths["tables"] / f"feature_rows_dropped{suffix}.csv",
                                               index_label="step")
        return 0
    pd.Series(drops).rename("rows").to_csv(paths["tables"] / "feature_rows_dropped.csv", index_label="step")
    per_year = features["target_hour"].dt.year.value_counts().sort_index().rename("rows").rename_axis("year")
    per_year.to_csv(paths["tables"] / "feature_rows_per_year.csv")
    for step, n in drops.items():
        log.info("%s: %d", step, n)

    # Summaries and figures: development years only, through the test-year lock.
    dev = select_period(features, cfg, "development", time_col="target_hour")
    summary = dev[FEATURES + ["y"]].describe(percentiles=[0.05, 0.5, 0.95]).T
    summary.round(4).to_csv(paths["tables"] / "feature_summary_2019_2023.csv", index_label="feature")

    dev = dev.assign(rv_next=np.exp(dev["y"]), ny_hour=dev["ny_hour_next"])
    by_hour = dev.groupby("ny_hour").agg(rows=("rv_next", "size"), mean_rv=("rv_next", "mean"),
                                         median_rv=("rv_next", "median"))
    by_hour.round(6).to_csv(paths["tables"] / "rv_by_ny_hour_2019_2023.csv")
    kind = np.select([dev["nfp_next"] == 1, dev["cpi_next"] == 1, dev["fomc_next"] == 1],
                     ["NFP", "CPI", "FOMC"], default="Ordinary")
    by_kind = dev.groupby(kind).agg(rows=("rv_next", "size"), mean_rv=("rv_next", "mean"),
                                    median_rv=("rv_next", "median"))
    by_kind["mean_rv_vs_ordinary"] = by_kind["mean_rv"] / by_kind.loc["Ordinary", "mean_rv"]
    by_kind = by_kind.reindex(["Ordinary", "NFP", "CPI", "FOMC"])
    by_kind.index.name = "target_hour_kind"
    by_kind.round(6).to_csv(paths["tables"] / "rv_news_vs_ordinary_2019_2023.csv")
    plot_rv_by_ny_hour(by_hour, paths["figures"] / "rv_by_ny_hour_2019_2023.png")
    plot_rv_news_vs_ordinary(by_kind, paths["figures"] / "rv_news_vs_ordinary_2019_2023.png")

    reopen = reopen_rv_table(select_period(table, cfg, "development"), events)
    reopen.round(6).to_csv(paths["tables"] / "reopen_rv_2019_2023.csv")
    plot_reopen_rv(reopen, paths["figures"] / "reopen_rv_2019_2023.png")
    return 0


def reopen_rv_table(hourly, events):
    """Mean RV of valid hours: Mon-Thu 18:00 NY reopen, Sunday 18:00 NY open, and ordinary hours (every other
    valid hour without a scheduled release). These hours are never forecast (lead decision); the app quotes the
    ratio instead."""
    valid = hourly[hourly["valid"]]
    ny = valid.index.tz_convert(NEW_YORK)
    release_hours = set(events["release_utc"].dt.floor("h"))
    is_release = valid.index.isin(release_hours)
    sunday_open = (ny.day_of_week == 6) & (ny.hour == 18)
    reopen = ny.day_of_week.isin([0, 1, 2, 3]) & (ny.hour == 18)
    kind = np.select([sunday_open, reopen, ~is_release], ["Sunday 18:00 open", "Mon-Thu 18:00 reopen",
                                                          "Ordinary"], default="Release hour")
    out = valid.groupby(kind)["rv"].agg(hours="size", mean_rv="mean", median_rv="median")
    out = out.reindex(["Ordinary", "Mon-Thu 18:00 reopen", "Sunday 18:00 open"])
    out["mean_rv_vs_ordinary"] = out["mean_rv"] / out.loc["Ordinary", "mean_rv"]
    out.index.name = "hour_kind"
    return out
