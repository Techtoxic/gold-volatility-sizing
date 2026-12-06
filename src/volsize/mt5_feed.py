"""Read-only XAUUSD price feed from a running MetaTrader 5 terminal (live mode; lead rules, 2026-12-06).

What: one-minute bars for ONE gold symbol, converted to UTC. Nothing else is read from the terminal.
Why read-only: the terminal is logged in to the lead's real account. This module only calls the package's
market-data functions (initialize with no arguments, symbol lookup, bars, last tick); tests/test_mt5_readonly.py
fails if any trading or account function appears anywhere in the code. Lot sizes in the app come from the balance
and risk the user types in, never from the terminal's account.

Symbol: found with `symbols_get(group="*XAU*")` on 2026-12-06; the terminal offers exactly one, `XAUUSDc` (the
"c" suffix marks the broker's cent-account symbol; its prices are ordinary USD-per-ounce quotes). Only that symbol
is used (configs/config_ext.yaml, live.symbol).

Clock: bar times come back in the broker's server time. `live.server_utc_offset_hours` converts them to UTC; it was
measured as 0 (server time = UTC all year) and is checked by `feed-check` (release spikes and lagged correlation
with HistData).
"""

from datetime import datetime, timezone

import pandas as pd

import MetaTrader5 as mt5


class FeedError(RuntimeError):
    """The terminal is not reachable or returned no data."""


def connect(symbol):
    """Attach to the already running terminal (no arguments: no account details are passed or stored) and make
    sure the one gold symbol is available."""
    if not mt5.initialize():
        raise FeedError(f"MetaTrader 5 terminal not reachable: {mt5.last_error()}")
    if mt5.symbol_info(symbol) is None and not mt5.symbol_select(symbol, True):
        raise FeedError(f"symbol {symbol} not available: {mt5.last_error()}")


def disconnect():
    mt5.shutdown()


def minute_bars(symbol, start_utc, end_utc, server_utc_offset_hours):
    """M1 bars with bar start in [start_utc, end_utc), as a table with ts_utc, open, high, low, close.

    The terminal's bar times are server time written as seconds since 1970; subtracting the server offset gives
    UTC. The request window is widened by the offset so that no bar at either end is lost."""
    pad = pd.Timedelta(hours=abs(server_utc_offset_hours) + 1)
    rates = mt5.copy_rates_range(symbol, mt5.TIMEFRAME_M1, (start_utc - pad).to_pydatetime(),
                                 (end_utc + pad).to_pydatetime())
    if rates is None:
        raise FeedError(f"no bars returned for {symbol}: {mt5.last_error()}")
    bars = pd.DataFrame(rates)
    if bars.empty:
        return pd.DataFrame(columns=["ts_utc", "open", "high", "low", "close"])
    server = pd.to_datetime(bars["time"], unit="s", utc=True)
    bars["ts_utc"] = server - pd.Timedelta(hours=server_utc_offset_hours)
    bars = bars[(bars["ts_utc"] >= start_utc) & (bars["ts_utc"] < end_utc)]
    return bars[["ts_utc", "open", "high", "low", "close"]].sort_values("ts_utc").reset_index(drop=True)


def last_tick_utc(symbol, server_utc_offset_hours):
    """Time of the latest quote in UTC (None if the terminal has none)."""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None
    return pd.Timestamp(tick.time, unit="s", tz="UTC") - pd.Timedelta(hours=server_utc_offset_hours)


def now_utc():
    return pd.Timestamp(datetime.now(timezone.utc))
