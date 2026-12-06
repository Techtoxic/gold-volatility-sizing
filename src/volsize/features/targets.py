"""Hourly table and the realised-volatility target (brief section 5.1).

What, for every scheduled UTC hour h (lead decision 2: Sunday 18:00 to Friday 17:00 New York, minus the daily
17:00-18:00 New York break):
- n_returns: valid one-minute log returns r_m = ln(C_m / C_{m-1}) whose bar m starts in hour h (bar m-1 exactly
  one minute earlier, so the first return of an hour may use the previous hour's last bar).
- valid: n_returns >= 45.
- rv2 = (60 / n) * sum of r_m^2 (scaled up to a full hour when a few minutes are missing); rv = sqrt(rv2).
  Only defined for valid hours.
- high, low: highest high and lowest low of the hour's bars.
- close: P_h = close of the hour's last bar, kept only if that bar starts in the last 5 minutes (minute >= 55).

Why: RV is the thing we forecast. Squared one-minute returns add up to the hour's variance; the 60/n factor keeps
hours with a few missing minutes comparable with full hours.

The target for a decision at the end of hour h is y = ln RV_{h+1}, where h+1 is the next *clock* hour. If h+1 is
not a scheduled hour (daily break, weekend) or is not valid, there is no target and the row is dropped later.
"""

import numpy as np
import pandas as pd

from volsize.data.clean import valid_returns
from volsize.data.clock import scheduled_hours


def hourly_table(bars, cfg, grid=None):
    """Build the hourly table on the scheduled-hours grid from clean minute bars (columns ts_utc, high, low,
    close). Hours with no bars stay in the table with n_returns = 0 and valid = False. `grid`: the scheduled hours
    to use; default every scheduled hour of cfg["years"] (live mode passes a short recent grid)."""
    bars = bars.sort_values("ts_utc").reset_index(drop=True)
    ret = valid_returns(bars["ts_utc"], bars["close"])
    hour = bars["ts_utc"].dt.floor("h")

    grouped = pd.DataFrame({"hour": hour, "r2": ret ** 2, "has_ret": ret.notna(), "high": bars["high"],
                            "low": bars["low"], "close": bars["close"], "minute": bars["ts_utc"].dt.minute})
    g = grouped.groupby("hour")
    stats = pd.DataFrame({
        "n_returns": g["has_ret"].sum(),
        "sum_r2": g["r2"].sum(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "last_minute": g["minute"].last(),
        "last_close": g["close"].last(),
    })

    if grid is None:
        years = cfg["years"]
        grid = scheduled_hours(f"{min(years)}-01-01", f"{max(years) + 1}-01-01")
    table = stats.reindex(grid)
    table.index.name = "hour_utc"
    table["n_returns"] = table["n_returns"].fillna(0).astype(int)

    min_n = cfg["hours"]["min_returns_per_hour"]
    table["valid"] = table["n_returns"] >= min_n
    rv2 = 60.0 / table["n_returns"].where(table["valid"]) * table["sum_r2"]
    table["rv2"] = rv2
    table["rv"] = np.sqrt(rv2)

    last_ok = table["last_minute"] >= 60 - cfg["hours"]["close_within_last_minutes"]
    table["close"] = table["last_close"].where(last_ok)
    return table[["n_returns", "valid", "rv2", "rv", "high", "low", "close"]]


def add_target(table):
    """Return (target_hour, y, rv2_target) aligned with each decision hour h.

    target_hour = h + 1 hour (clock hour). y = ln RV_{h+1}; NaN when h+1 is unscheduled, not valid or RV is 0.
    rv2_target = RV_{h+1}^2, the realised variance the forecasts are scored against (QLIKE).
    """
    target_hour = table.index + pd.Timedelta(hours=1)
    rv2_next = table["rv2"].reindex(target_hour).to_numpy()
    rv2_next = np.where(rv2_next > 0, rv2_next, np.nan)
    return pd.DataFrame({"target_hour": target_hour, "rv2_target": rv2_next,
                         "y": 0.5 * np.log(rv2_next)}, index=table.index)
