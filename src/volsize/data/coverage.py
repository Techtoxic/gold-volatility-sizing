"""Data-quality counts for the raw minute bars (brief section 4.1).

Only counts, never prices or returns: the lead allowed these integrity counts to include the 2024 test year
(docs/DECISIONS.md, lead decision 1).
"""

import pandas as pd


def raw_problem_flags(bars):
    """Return a DataFrame of True/False flags, one row per bar, in the file's original row order.

    - duplicate: the same timestamp appeared earlier in the file
    - out_of_order: the timestamp is earlier than the previous row's timestamp
    - non_positive: any of open/high/low/close is zero or negative
    - high_lt_low: high below low
    - ohlc_inconsistent: open or close outside [low, high] (a weaker sign of a bad bar; counted, not dropped yet)
    """
    bars = bars.sort_values("file_row")
    prices = bars[["open", "high", "low", "close"]]
    flags = pd.DataFrame(index=bars.index)
    flags["duplicate"] = bars["ts_hd"].duplicated(keep="first")
    flags["out_of_order"] = bars["ts_hd"] < bars["ts_hd"].shift(1)
    flags["non_positive"] = (prices <= 0).any(axis=1)
    flags["high_lt_low"] = bars["high"] < bars["low"]
    flags["ohlc_inconsistent"] = (
        (bars[["open", "close"]].max(axis=1) > bars["high"]) | (bars[["open", "close"]].min(axis=1) < bars["low"])
    ) & ~flags["high_lt_low"]
    return flags


def raw_coverage_by_month(bars):
    """Rows and raw problem counts per month. Months are in HistData time (the UTC month needs the clock rule)."""
    flags = raw_problem_flags(bars)
    month = bars.loc[flags.index, "ts_hd"].dt.to_period("M").astype(str)
    table = flags.groupby(month).sum()
    table.insert(0, "rows", month.value_counts().sort_index())
    table.index.name = "month_hd"
    return table.reset_index()
