"""Clean the minute bars and put them on the UTC clock (brief section 5.1, lead decisions in docs/DECISIONS.md).

Steps, in order:
1. Drop exact duplicate rows (the repeated hour every October), keeping the first copy.
2. Convert HistData time to UTC with the approved clock rule (config `clock_rule`, rule B).
3. Drop bars with a non-positive price or high < low.
4. Remove bad prints: a bar whose one-minute return is more than 8 times the median absolute return of the
   previous 60 valid returns AND whose next return reverses at least half of it (opposite sign, at least half the
   size). The next return must come from the next minute *in the same UTC hour*, so an hour's last bar is judged
   with its own hour only and nothing from hour h+1 leaks into hour h (lead decision). One pass, not repeated.

A "valid return" is ln(C_m / C_{m-1}) where bar m-1 is exactly one minute before bar m.

Output: data/interim/minutes_clean.parquet (ts_utc, open, high, low, close) and
data/interim/bad_prints.parquet (the removed bars, for the coverage counts).
"""

import logging

import numpy as np
import pandas as pd

from volsize.data.clock import to_utc

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["open", "high", "low", "close"]


def valid_returns(ts, close):
    """One-minute log returns; NaN where the previous bar is not exactly one minute earlier."""
    ret = np.log(close / close.shift(1))
    return ret.where(ts.diff() == pd.Timedelta(minutes=1))


def find_bad_prints(bars, spike_multiple=8, lookback=60, reversal_share=0.5):
    """Return a boolean Series (same index as `bars`, sorted by ts_utc): True for bad prints.

    The median of the previous `lookback` valid absolute returns uses only returns before bar m (no look-ahead).
    """
    ts, close = bars["ts_utc"], bars["close"]
    ret = valid_returns(ts, close)

    # Median |return| of the previous 60 valid returns, computed on valid returns only, then lined up with bar m.
    valid_abs = ret.abs().dropna()
    past_median = valid_abs.rolling(lookback, min_periods=lookback).median().shift(1)
    past_median = past_median.reindex(ret.index).ffill()

    spike = ret.abs() > spike_multiple * past_median
    next_ret = ret.shift(-1)
    same_hour = ts.shift(-1).dt.floor("h") == ts.dt.floor("h")
    reverses = (np.sign(next_ret) == -np.sign(ret)) & (next_ret.abs() >= reversal_share * ret.abs())
    return (spike & reverses & same_hour).fillna(False)


def clean_bars(raw, cfg):
    """Apply steps 1-4. Returns (clean bars, removed bad prints, counts dict)."""
    counts = {"raw_rows": len(raw)}
    bars = raw.sort_values("file_row")
    dup_ts = bars["ts_hd"].duplicated(keep="first")
    exact = bars.duplicated(subset=["ts_hd"] + PRICE_COLUMNS, keep="first")
    if (dup_ts & ~exact).any():
        raise ValueError("Some duplicate timestamps have different prices; decide how to handle them first.")
    bars = bars[~exact]
    counts["exact_duplicates_dropped"] = int(exact.sum())

    bars = bars.assign(ts_utc=to_utc(bars["ts_hd"], cfg["clock_rule"]))
    no_time = bars["ts_utc"].isna()
    if no_time.any():
        raise ValueError(f"{no_time.sum()} bars fall on a non-existent or ambiguous local time")
    bars = bars.sort_values("ts_utc").reset_index(drop=True)

    bad_price = (bars[PRICE_COLUMNS] <= 0).any(axis=1) | (bars["high"] < bars["low"])
    counts["bad_price_bars_dropped"] = int(bad_price.sum())
    bars = bars[~bad_price].reset_index(drop=True)

    bp = cfg["bad_prints"]
    bad = find_bad_prints(bars, bp["spike_multiple"], bp["lookback_bars"], bp["reversal_share"])
    counts["bad_prints_removed"] = int(bad.sum())
    removed = bars.loc[bad, ["ts_utc"] + PRICE_COLUMNS]
    clean = bars.loc[~bad, ["ts_utc"] + PRICE_COLUMNS].reset_index(drop=True)
    counts["clean_rows"] = len(clean)
    return clean, removed, counts


def run(cfg):
    """CLI `clean`: write the clean minute bars and the removed bad prints."""
    paths = cfg["paths"]
    raw = pd.read_parquet(paths["interim"] / "minutes_raw.parquet")
    clean, removed, counts = clean_bars(raw, cfg)
    clean.to_parquet(paths["interim"] / "minutes_clean.parquet", index=False)
    removed.to_parquet(paths["interim"] / "bad_prints.parquet", index=False)
    pd.Series(counts).rename("count").to_csv(paths["tables"] / "cleaning_counts.csv", index_label="step")
    for step, n in counts.items():
        log.info("%s: %d", step, n)

    from volsize.data.coverage import run_hourly_coverage
    run_hourly_coverage(cfg, clean, removed)
    return 0
