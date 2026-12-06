"""Clock and feed check before live mode is trusted (lead instruction, 2026-12-06).

CLI: `python -m volsize --config configs/config_ext.yaml feed-check`. Needs the running MetaTrader 5 terminal.

Also: the live code path (live.decision_row) against the pipeline's feature rows for the last two weeks, with the
live model (feed_check_live_path*.csv).

For the latest weeks that both HistData and MT5 cover, hourly RV is built from each source with the same code
(features.targets.hourly_table) and compared:
- (a) correlation of hourly RV at lags -1, 0 and +1 hour (MT5 shifted against HistData); the best must be lag 0,
  otherwise the MT5 time conversion is wrong;
- (b) ratio of mean RV, MT5 over HistData; outside 0.9-1.1 it is reported as a limitation, never rescaled.
Two more checks of the clock: the minute of the biggest one-minute move after each scheduled release in the window
(should be the release minute, in UTC), and the correlation of one-minute returns at lags -2..+2 minutes.
Each check is also split into US summer time and US winter time, because broker clocks often follow US daylight
saving. Outputs: reports/live/feed_check_*.csv.
"""

import logging

import numpy as np
import pandas as pd

from volsize.data.access import select_period
from volsize.data.calendar import load_events
from volsize.data.clean import valid_returns
from volsize.data.clock import NEW_YORK, scheduled_hours
from volsize.features.build import FEATURES
from volsize.features.targets import hourly_table
from volsize import mt5_feed

log = logging.getLogger(__name__)


def us_summer(times_utc):
    """True where New York is on daylight-saving time."""
    ny = pd.DatetimeIndex(times_utc).tz_convert(NEW_YORK)
    return np.array([t.dst() != pd.Timedelta(0) for t in ny])


def lag_correlations(hd, mt, lags=(-1, 0, 1)):
    """Correlation of HistData RV at hour t with MT5 RV at hour t + lag (valid hours of both only)."""
    out = []
    for lag in lags:
        shifted = mt.copy()
        shifted.index = shifted.index - pd.Timedelta(hours=lag)
        both = pd.concat([hd.rename("hd"), shifted.rename("mt5")], axis=1).dropna()
        out.append({"lag_hours": lag, "hours": len(both), "corr_rv": both["hd"].corr(both["mt5"]),
                    "corr_ln_rv": np.log(both["hd"]).corr(np.log(both["mt5"]))})
    return pd.DataFrame(out)


def spike_minutes(bars, events, start, end):
    """Minute of the biggest absolute one-minute return within 90 minutes after each release in [start, end)."""
    ret = valid_returns(bars["ts_utc"], bars["close"]).abs()
    rows = []
    for _, e in events[(events["release_utc"] >= start) & (events["release_utc"] < end)].iterrows():
        w = (bars["ts_utc"] >= e["release_utc"] - pd.Timedelta(minutes=90)) & \
            (bars["ts_utc"] < e["release_utc"] + pd.Timedelta(minutes=90))
        if not ret[w].notna().any():
            continue
        t = bars.loc[ret[w].idxmax(), "ts_utc"]
        rows.append({"event": e["event_type"], "release_utc": e["release_utc"], "biggest_move_utc": t,
                     "offset_min": (t - e["release_utc"]) / pd.Timedelta(minutes=1)})
    return pd.DataFrame(rows)


def minute_return_lags(hd_bars, mt_bars, lags=(-2, -1, 0, 1, 2)):
    a = pd.Series(valid_returns(hd_bars["ts_utc"], hd_bars["close"]).to_numpy(), index=hd_bars["ts_utc"])
    b = pd.Series(valid_returns(mt_bars["ts_utc"], mt_bars["close"]).to_numpy(), index=mt_bars["ts_utc"])
    out = []
    for lag in lags:
        bb = b.copy()
        bb.index = bb.index - pd.Timedelta(minutes=lag)
        both = pd.concat([a.rename("hd"), bb.rename("mt5")], axis=1).dropna()
        out.append({"lag_minutes": lag, "minutes": len(both), "corr_minute_returns": both["hd"].corr(both["mt5"])})
    return pd.DataFrame(out)


def run(cfg):
    live = cfg["live"]
    out_dir = cfg["paths"]["reports"] / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    hd_hourly = select_period(pd.read_parquet(cfg["paths"]["processed"] / "hourly.parquet"), cfg, "extra")
    hd_minutes = select_period(pd.read_parquet(cfg["paths"]["interim"] / "minutes_clean.parquet"), cfg, "extra",
                               time_col="ts_utc")
    end = hd_hourly[hd_hourly["valid"]].index.max() + pd.Timedelta(hours=1)
    start = (end - pd.Timedelta(weeks=live["feed_check_weeks"])).floor("D")
    grid = scheduled_hours(start, end)

    mt5_feed.connect(live["symbol"])
    try:
        mt_bars = mt5_feed.minute_bars(live["symbol"], start, end, live["server_utc_offset_hours"])
    finally:
        mt5_feed.disconnect()
    mt_hourly = hourly_table(mt_bars, cfg, grid=grid)
    hd = hd_hourly.reindex(grid)
    hd_rv = hd["rv"].where(hd["valid"].fillna(False).astype(bool))
    mt_rv = mt_hourly["rv"].where(mt_hourly["valid"])

    summer = us_summer(grid)
    lag_rows, ratio_rows = [], []
    for label, mask in (("all", np.ones(len(grid), bool)), ("US summer time", summer), ("US winter time", ~summer)):
        if not mask.any():
            continue
        lc = lag_correlations(hd_rv[mask], mt_rv[mask])
        lc.insert(0, "period", label)
        lag_rows.append(lc)
        both = pd.concat([hd_rv[mask].rename("hd"), mt_rv[mask].rename("mt5")], axis=1).dropna()
        ratio_rows.append({"period": label, "hours_both_valid": len(both),
                           "mean_rv_histdata": both["hd"].mean(), "mean_rv_mt5": both["mt5"].mean(),
                           "ratio_mean_rv_mt5_over_histdata": both["mt5"].mean() / both["hd"].mean(),
                           "ratio_mean_rv2_mt5_over_histdata": (both["mt5"] ** 2).mean() / (both["hd"] ** 2).mean(),
                           "median_hourly_ratio": (both["mt5"] / both["hd"]).median()})
    lags = pd.concat(lag_rows, ignore_index=True)
    ratios = pd.DataFrame(ratio_rows)

    events = load_events(cfg)
    spikes_mt = spike_minutes(mt_bars, events, start, end).assign(source="MT5")
    spikes_hd = spike_minutes(hd_minutes, events, start, end).assign(source="HistData")
    minute_lags = minute_return_lags(hd_minutes[(hd_minutes["ts_utc"] >= start) & (hd_minutes["ts_utc"] < end)],
                                     mt_bars)
    closes = pd.concat([hd["close"].rename("hd"), mt_hourly["close"].rename("mt5")], axis=1).dropna()
    price = pd.DataFrame([{"hours": len(closes), "median_close_diff_mt5_minus_hd": (closes["mt5"] - closes["hd"]).median(),
                           "mean_close_hd": closes["hd"].mean()}])

    window = pd.DataFrame([{"symbol": live["symbol"], "server_utc_offset_hours": live["server_utc_offset_hours"],
                            "start_utc": start, "end_utc": end, "mt5_minute_bars": len(mt_bars),
                            "histdata_minute_bars": int(((hd_minutes["ts_utc"] >= start) & (hd_minutes["ts_utc"] < end)).sum()),
                            "scheduled_hours": len(grid)}])
    window.to_csv(out_dir / "feed_check_window.csv", index=False)
    lags.round(4).to_csv(out_dir / "feed_check_lag_correlation.csv", index=False)
    ratios.round(4).to_csv(out_dir / "feed_check_ratio.csv", index=False)
    pd.concat([spikes_mt, spikes_hd]).to_csv(out_dir / "feed_check_release_spikes.csv", index=False)
    minute_lags.round(4).to_csv(out_dir / "feed_check_minute_lags.csv", index=False)
    price.round(4).to_csv(out_dir / "feed_check_price_level.csv", index=False)

    hd_features = select_period(pd.read_parquet(cfg["paths"]["processed"] / "features.parquet"), cfg, "extra",
                                time_col="target_hour")
    last_two_weeks = grid[grid >= end - pd.Timedelta(weeks=2)]
    per_hour, summary = live_path_check(cfg, hd_minutes, mt_bars, hd_features, last_two_weeks)
    per_hour.to_csv(out_dir / "feed_check_live_path_per_hour.csv", index=False, float_format="%.6f")
    summary.round(4).to_csv(out_dir / "feed_check_live_path.csv", index=False)

    best = lags[lags["period"] == "all"].sort_values("corr_rv").iloc[-1]["lag_hours"]
    ratio = ratios.loc[ratios["period"] == "all", "ratio_mean_rv_mt5_over_histdata"].iloc[0]
    log.info("feed check: best lag %+d h; mean RV ratio MT5/HistData %.3f", best, ratio)
    if best != 0:
        log.warning("best lag is not 0: the MT5 time conversion is wrong; do not trust live mode")
    if not 0.9 <= ratio <= 1.1:
        log.warning("mean RV ratio %.3f is outside 0.9-1.1: report as a limitation (no rescaling)", ratio)
    return 0


def live_path_check(cfg, hd_minutes, mt_bars, hd_features, hours):
    """Forecasts for the same decision hours three ways, all with the live model:
    batch = the feature rows of the pipeline (HistData, full hour h);
    live_hd = the live code path on HistData bars up to minute 58 of hour h (isolates the minute-59 shortcut);
    live_mt5 = the live code path on MT5 bars up to minute 58 (what live mode really does)."""
    from volsize.live import decision_row, load_live_models
    booster = load_live_models(cfg)["lgbm"]["booster"]
    events = load_events(cfg)
    rows = []
    for h in hours:
        if h not in hd_features.index:
            continue
        rec = {"decision_hour_utc": h,
               "ln_rv_batch": float(booster.predict(hd_features.loc[[h], FEATURES])[0])}
        cutoff = h + pd.Timedelta(minutes=59)
        for name, bars in (("live_hd", hd_minutes), ("live_mt5", mt_bars)):
            b = bars[(bars["ts_utc"] >= h - pd.Timedelta(days=cfg["live"]["history_days"])) & (bars["ts_utc"] < cutoff)]
            row, _, _ = decision_row(b, events, cfg, h)
            rec[f"ln_rv_{name}"] = float(booster.predict(row)[0]) if row is not None else np.nan
        rows.append(rec)
    per_hour = pd.DataFrame(rows)
    summary = []
    for name in ("live_hd", "live_mt5"):
        ok = per_hour[["ln_rv_batch", f"ln_rv_{name}"]].dropna()
        ratio = np.exp(2 * (ok[f"ln_rv_{name}"] - ok["ln_rv_batch"]))      # variance-forecast ratio
        summary.append({"comparison": f"{name} vs batch", "hours": len(ok),
                        "corr_ln_forecast": ok["ln_rv_batch"].corr(ok[f"ln_rv_{name}"]),
                        "mean_variance_ratio": ratio.mean(), "median_variance_ratio": ratio.median(),
                        "share_within_10pct": float((np.abs(ratio - 1) <= 0.10).mean())})
    return per_hour, pd.DataFrame(summary)
