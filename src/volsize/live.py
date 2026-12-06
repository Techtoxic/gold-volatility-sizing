"""Live mode: every trading hour, forecast the next hour's gold volatility from the read-only MT5 feed.

CLI (Windows, MetaTrader 5 terminal running):
    python -m volsize --config configs/config_ext.yaml live              # runs until stopped (Ctrl+C)
    python -m volsize --config configs/config_ext.yaml live --replay-at 2026-12-04T15:59:05Z

What happens each cycle (every `live.poll_seconds`):
1. Status. If the current or the next hour is outside trading hours (weekend, daily 17:00-18:00 New York break),
   the status says "market closed" and nothing is forecast. If the newest bar is older than
   `live.stale_after_minutes` while the market should be open, the status says "no fresh prices" and nothing is
   forecast: a stale bar is never treated as current.
2. Forecast. At hh:59:05 UTC the model forecasts hour h+1, BEFORE it starts. The features of hour h are rebuilt
   with the project's own code (hourly_table, past/calendar/news features) from the last 21 days of MT5 minute
   bars, up to minute 58 of hour h (minute 59 is still forming). One row is appended to live/forecasts.csv with
   the time it was made. Rows are never edited or rewritten.
3. Realised. Two minutes after a forecast hour ends, its realised RV is computed from MT5 bars and appended to
   live/realised.csv (a separate append-only file, so the forecast rows are never touched).
4. live/status.json is overwritten each cycle with the current state, for the app.
Any error is logged to live/live.log and the loop carries on; it never stops on an error.

Models: the walk-forward refits for December 2026 with the frozen final.yaml settings (targets before
2026-12-01), in data/models/: HAR-X (`live-checks`), which the app uses to size lots, and LightGBM
(`extra-test --stage fast`), shown beside it (DECISIONS.md, 2026-12-06). Lot sizes are NOT computed here: the app
computes them from the balance and risk the user types in.
"""

import csv
import json
import logging
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from volsize import mt5_feed
from volsize.data.calendar import load_events
from volsize.data.clock import NEW_YORK, scheduled_hours
from volsize.evaluation.final_test import FINAL_YAML, sha256
from volsize.features.build import FEATURES, calendar_features, news_features, past_features
from volsize.features.targets import hourly_table
from volsize.models.common import variance_from_log
from volsize.models.har import HAR

log = logging.getLogger(__name__)

NAIROBI = "Africa/Nairobi"
FORECAST_COLUMNS = ["made_utc", "decision_hour_utc", "target_hour_utc", "target_hour_new_york",
                    "target_hour_nairobi", "price_at_decision", "bars_used_until_utc", "n_returns_hour_h",
                    "sizing_model", "forecast_move_usd", "move_usd_harx", "move_usd_lgbm",
                    "ln_rv_harx", "ln_rv_lgbm", "variance_harx", "variance_lgbm", "news_in_target_hour",
                    "symbol", "lgbm_best_iteration"]
LIVE_MODELS = ("harx", "lgbm")
REALISED_COLUMNS = ["target_hour_utc", "realised_rv", "realised_move_usd", "n_returns", "valid", "computed_utc"]


# ---------- model and files ----------

def live_events(cfg):
    """The project calendar plus scheduled releases not yet in it (configs/live_scheduled_events.csv: upcoming
    dates that the BLS archive cannot list yet, with their source)."""
    events = load_events(cfg)
    extra_path = cfg["paths"]["live_events"]
    if extra_path.exists():
        extra = pd.read_csv(extra_path)
        extra["release_utc"] = pd.to_datetime(extra["release_utc"], utc=True)
        extra["release_et"] = extra["release_utc"].dt.tz_convert(NEW_YORK)
        events = pd.concat([events, extra], ignore_index=True)
        events = events.drop_duplicates(subset=["event_type", "release_utc"]).sort_values("release_utc")
    return events.reset_index(drop=True)


def load_live_models(cfg):
    """Both live models: HAR-X (sizes the lots, DECISIONS.md 2026-12-06) and LightGBM (shown beside it).
    Each is the walk-forward refit for December 2026 with the frozen settings."""
    folder = cfg["paths"]["live_model"]
    lgbm_meta = json.loads((folder / "live_lgbm.json").read_text(encoding="utf-8"))
    harx_meta = json.loads((folder / "live_harx.json").read_text(encoding="utf-8"))
    for meta in (lgbm_meta, harx_meta):
        if meta["final_yaml_sha256"] != sha256(FINAL_YAML):
            raise SystemExit(f"data/models/live_{meta['model']} was not trained with the current final.yaml.")
    return {"lgbm": {"booster": lgb.Booster(model_file=str(folder / "live_lgbm.txt")), "meta": lgbm_meta},
            "harx": {"fitted": {"beta": np.array(harx_meta["beta"]), "smear": harx_meta["smearing_factor"]},
                     "meta": harx_meta}}


def predict_ln_rv(models, row):
    """ln RV forecast and variance forecast of each live model for one feature row."""
    out = {}
    mu = float(models["lgbm"]["booster"].predict(row)[0])
    out["lgbm"] = (mu, float(variance_from_log([mu], models["lgbm"]["meta"]["smearing_factor"])[0]))
    h = HAR(with_news=True).predict(models["harx"]["fitted"], row)
    out["harx"] = (float(h["log"].iloc[0]), float(h["h"].iloc[0]))
    return out


def append_row(path, columns, row):
    """Append one row; write the header only when the file is new. Existing rows are never touched."""
    new = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in columns})


def read_log(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


# ---------- market status ----------

def market_status(now, last_bar, stale_minutes):
    """('open' | 'closed' | 'stale', message). Closed = the current hour is not a trading hour."""
    hour = now.floor("h")
    if len(scheduled_hours(hour, hour + pd.Timedelta(hours=1))) == 0:
        ny = now.tz_convert(NEW_YORK)
        reason = "daily break (17:00-18:00 New York)" if ny.day_of_week < 4 and ny.hour == 17 else "weekend"
        nxt = scheduled_hours(hour, hour + pd.Timedelta(days=3))[0]
        return "closed", f"Market closed ({reason}). Opens {nxt.tz_convert(NEW_YORK):%a %H:%M} New York."
    if last_bar is None or now - last_bar > pd.Timedelta(minutes=stale_minutes):
        seen = "none" if last_bar is None else f"{last_bar:%Y-%m-%d %H:%M} UTC"
        return "stale", f"No fresh prices (newest bar: {seen}). Holiday or feed problem; no forecast."
    return "open", "Market open."


# ---------- features and forecast ----------

def decision_row(bars, events, cfg, decision_hour):
    """Feature row for decision hour h, built with the project's feature code from MT5 minute bars that end
    before the forecast time. Returns (row or None, hourly table, reason)."""
    start = decision_hour - pd.Timedelta(days=cfg["live"]["history_days"])
    grid = scheduled_hours(start, decision_hour + pd.Timedelta(hours=1))
    if len(grid) == 0 or grid[-1] != decision_hour:
        return None, None, "hour h is not a trading hour (first hour after the open): no forecast"
    table = hourly_table(bars, cfg, grid=grid)
    past = past_features(table, cfg)
    cal = calendar_features(table.index + pd.Timedelta(hours=1))
    cal.index = table.index
    news = news_features(table.index, events, cfg["features"]["hours_until_event_cap"])
    rows = pd.concat([past, cal, news], axis=1)[FEATURES]
    row = rows.loc[[decision_hour]]
    if not bool(table.loc[decision_hour, "valid"]):
        return None, table, f"hour h has too few bars ({int(table.loc[decision_hour, 'n_returns'])} returns)"
    if not np.isfinite(row.to_numpy(dtype=float)).all():
        missing = [c for c in FEATURES if not np.isfinite(float(row[c].iloc[0]))]
        return None, table, f"missing features: {missing}"
    return row, table, ""


def events_in_hour(events, hour):
    hit = events[events["release_utc"].dt.floor("h") == hour]
    return "+".join(hit["event_type"]) if len(hit) else ""


def make_forecast(cfg, models, events, now, decision_hour):
    """Forecast hour h+1 from bars up to (not including) minute 59 of hour h, with both live models.
    Returns (record or None, reason)."""
    live = cfg["live"]
    cutoff = min(decision_hour + pd.Timedelta(minutes=59), now.floor("min"))   # never use a forming bar
    bars = mt5_feed.minute_bars(live["symbol"], decision_hour - pd.Timedelta(days=live["history_days"]), cutoff,
                                live["server_utc_offset_hours"])
    bars = bars[bars["ts_utc"] < cutoff]        # whatever the feed returns, nothing at or after the cutoff is used
    row, table, reason = decision_row(bars, events, cfg, decision_hour)
    if row is None:
        return None, reason
    price = float(table.loc[decision_hour, "close"])
    f = predict_ln_rv(models, row)
    move = {m: float(np.sqrt(f[m][1]) * price) for m in LIVE_MODELS}
    sizing = live["sizing_model"]
    target = decision_hour + pd.Timedelta(hours=1)
    return {"made_utc": now.isoformat(timespec="seconds"), "decision_hour_utc": decision_hour.isoformat(),
            "target_hour_utc": target.isoformat(),
            "target_hour_new_york": target.tz_convert(NEW_YORK).strftime("%Y-%m-%d %H:%M"),
            "target_hour_nairobi": target.tz_convert(NAIROBI).strftime("%Y-%m-%d %H:%M"),
            "price_at_decision": round(price, 3), "bars_used_until_utc": bars["ts_utc"].max().isoformat(),
            "n_returns_hour_h": int(table.loc[decision_hour, "n_returns"]), "sizing_model": sizing,
            "forecast_move_usd": round(move[sizing], 4),
            **{f"move_usd_{m}": round(move[m], 4) for m in LIVE_MODELS},
            **{f"ln_rv_{m}": round(f[m][0], 6) for m in LIVE_MODELS},
            **{f"variance_{m}": f[m][1] for m in LIVE_MODELS},
            "news_in_target_hour": events_in_hour(events, target), "symbol": live["symbol"],
            "lgbm_best_iteration": models["lgbm"]["meta"]["best_iteration"]}, ""


def realised_record(cfg, target_hour, now):
    live = cfg["live"]
    bars = mt5_feed.minute_bars(live["symbol"], target_hour - pd.Timedelta(minutes=5),
                                target_hour + pd.Timedelta(hours=1), live["server_utc_offset_hours"])
    table = hourly_table(bars, cfg, grid=pd.DatetimeIndex([target_hour]))
    r = table.iloc[0]
    rv = float(r["rv"]) if bool(r["valid"]) else float("nan")
    price = float(r["close"]) if pd.notna(r["close"]) else float("nan")
    return {"target_hour_utc": target_hour.isoformat(), "realised_rv": rv,
            "realised_move_usd": rv * price if np.isfinite(rv) and np.isfinite(price) else float("nan"),
            "n_returns": int(r["n_returns"]), "valid": bool(r["valid"]), "computed_utc": now.isoformat(timespec="seconds")}


# ---------- one cycle and the loop ----------

def cycle(cfg, models, events, now):
    live = cfg["live"]
    folder = cfg["paths"]["live"]
    tick = mt5_feed.last_tick_utc(live["symbol"], live["server_utc_offset_hours"])
    recent = mt5_feed.minute_bars(live["symbol"], now - pd.Timedelta(hours=6), now + pd.Timedelta(minutes=1),
                                  live["server_utc_offset_hours"])
    last_bar = recent["ts_utc"].max() if len(recent) else None
    state, message = market_status(now, last_bar, live["stale_after_minutes"])
    status = {"now_utc": now.isoformat(timespec="seconds"), "state": state, "message": message,
              "last_bar_utc": None if last_bar is None else last_bar.isoformat(),
              "last_tick_utc": None if tick is None else tick.isoformat(),
              "last_price": float(recent["close"].iloc[-1]) if len(recent) and state == "open" else None,
              "symbol": live["symbol"]}

    # Forecast for the next hour, made in the last minute of the current hour.
    hour = now.floor("h")
    target = hour + pd.Timedelta(hours=1)
    in_window = now >= hour + pd.Timedelta(minutes=59, seconds=live["forecast_at_second"])
    done = read_log(folder / "forecasts.csv")
    already = len(done) and (done["target_hour_utc"] == target.isoformat()).any()
    next_open = len(scheduled_hours(target, target + pd.Timedelta(hours=1))) == 1
    if in_window and not already and next_open:
        if state == "stale":
            status["forecast_note"] = f"No forecast for {target:%H:%M} UTC: {message}"
        else:
            record, reason = make_forecast(cfg, models, events, now, hour)
            if record is None:
                status["forecast_note"] = f"No forecast for {target:%H:%M} UTC: {reason}"
            else:
                append_row(folder / "forecasts.csv", FORECAST_COLUMNS, record)
                log.info("forecast for %s UTC: move $%.2f (HAR-X) / $%.2f (LightGBM)", target,
                         record["move_usd_harx"], record["move_usd_lgbm"])

    # Realised values for forecast hours that have ended.
    done = read_log(folder / "forecasts.csv")
    if len(done):
        have = read_log(folder / "realised.csv")
        have = set(have["target_hour_utc"]) if len(have) else set()
        for t in done["target_hour_utc"]:
            th = pd.Timestamp(t)
            if t not in have and now >= th + pd.Timedelta(hours=1, minutes=live["realised_delay_minutes"]):
                append_row(folder / "realised.csv", REALISED_COLUMNS, realised_record(cfg, th, now))
                have.add(t)
    (folder / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    return status


def setup_file_log(folder):
    folder.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(folder / "live.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("volsize").addHandler(handler)


def replay(cfg, at):
    """One forecast as if the clock read `at` (UTC), from historical MT5 bars; printed and written to
    reports/live/replay_forecasts.csv, never to the live log. Used to check the code on real bars."""
    models = load_live_models(cfg)
    events = live_events(cfg)
    at = pd.Timestamp(at).tz_convert("UTC")
    mt5_feed.connect(cfg["live"]["symbol"])
    try:
        record, reason = make_forecast(cfg, models, events, at, at.floor("h"))
    finally:
        mt5_feed.disconnect()
    if record is None:
        log.info("replay at %s: no forecast (%s)", at, reason)
        return 0
    append_row(cfg["paths"]["reports"] / "live" / "replay_forecasts.csv", FORECAST_COLUMNS, record)
    log.info("replay at %s: %s", at, record)
    return 0


def news_hours_until(cfg, until):
    """Scheduled NFP/CPI/FOMC news hours from now to `until`, in New York and Nairobi time, for choosing when to
    demo. Written to reports/live/demo_news_hours.csv."""
    now = mt5_feed.now_utc()
    events = live_events(cfg)
    end = pd.Timestamp(until, tz=NEW_YORK) + pd.Timedelta(days=1)
    soon = events[(events["release_utc"] >= now) & (events["release_utc"] < end)]
    rows = []
    for e in soon.itertuples():
        hour = e.release_utc.floor("h")
        rows.append({"event": e.event_type,
                     "release_new_york": e.release_utc.tz_convert(NEW_YORK).strftime("%a %Y-%m-%d %H:%M"),
                     "release_nairobi": e.release_utc.tz_convert(NAIROBI).strftime("%a %Y-%m-%d %H:%M"),
                     "news_hour_new_york": f"{hour.tz_convert(NEW_YORK):%H:%M}-{(hour + pd.Timedelta(hours=1)).tz_convert(NEW_YORK):%H:%M}",
                     "news_hour_nairobi": f"{hour.tz_convert(NAIROBI):%H:%M}-{(hour + pd.Timedelta(hours=1)).tz_convert(NAIROBI):%H:%M}",
                     "forecast_made_nairobi": (hour - pd.Timedelta(seconds=55)).tz_convert(NAIROBI).strftime("%H:%M:%S"),
                     "date_source": e.source_url})
    out = pd.DataFrame(rows)
    path = cfg["paths"]["reports"] / "live" / "demo_news_hours.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    log.info("news hours until %s written to %s: %s", until, path, out.drop(columns="date_source").to_dict(orient="records"))
    return 0


def run(cfg, replay_at=None, max_cycles=None, news_until=None):
    if news_until:
        return news_hours_until(cfg, news_until)
    if replay_at:
        return replay(cfg, replay_at)
    folder = cfg["paths"]["live"]
    setup_file_log(folder)
    models = load_live_models(cfg)
    events = live_events(cfg)
    log.info("live mode started: symbol %s, lots sized with %s, models trained on targets before %s",
             cfg["live"]["symbol"], cfg["live"]["sizing_model"], models["lgbm"]["meta"]["trained_on_targets_before_utc"])
    connected, n = False, 0
    try:
        while max_cycles is None or n < max_cycles:
            n += 1
            now = mt5_feed.now_utc()
            try:
                if not connected:
                    mt5_feed.connect(cfg["live"]["symbol"])
                    connected = True
                cycle(cfg, models, events, now)
            except Exception as exc:                      # never stop: log, mark the status, try again
                log.exception("live cycle failed: %s", exc)
                connected = False
                mt5_feed.disconnect()
                status = {"now_utc": now.isoformat(timespec="seconds"), "state": "error",
                          "message": f"Feed or code error: {str(exc)[:200]}. Retrying."}
                (folder / "status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
            if max_cycles is None or n < max_cycles:
                time.sleep(cfg["live"]["poll_seconds"])
    except KeyboardInterrupt:
        log.info("live mode stopped by the user")
    finally:
        mt5_feed.disconnect()
    return 0
