"""Clean the minute bars and put them on the UTC clock (brief section 5.1, lead decisions in docs/DECISIONS.md).

Steps, in order:
1. Drop exact duplicate rows (the repeated hour every October), keeping the first copy.
2. Convert HistData time to UTC with the approved clock rule (config `clock_rule`, rule B).
3. Drop bars with a non-positive price or high < low (impossible values).
4. Bad prints: SWITCHED OFF in the main pipeline (config `bad_print_rule: none`, lead decision 2026-12-06, a
   departure from brief 5.1: every rule tested removed verified real moves). The rule is kept for the diagnostic
   and for one pre-declared sensitivity check in Phase 3. When on, a bar is a bad print if its one-minute return
   is more than `spike_multiple` times the median absolute return of the previous 60 valid returns, at least
   `min_abs_return` in size, AND the next return reverses at least `reversal_share` of it. The next return must
   come from the next minute *in the same UTC hour* (an hour's last bar is judged with its own hour only). Bars
   from 2 minutes before to 10 minutes after a scheduled NFP, CPI or FOMC release are exempt. One pass.

A "valid return" is ln(C_m / C_{m-1}) where bar m-1 is exactly one minute before bar m.

Output (main pipeline): data/interim/minutes_clean.parquet (ts_utc, open, high, low, close), cleaning_counts.csv,
coverage tables. With `--bad-print-rule NAME`: data/interim/minutes_clean_NAME.parquet and
data/interim/bad_prints_NAME.parquet only.
"""

import logging

import numpy as np
import pandas as pd

from volsize.data.calendar import load_events
from volsize.data.clock import to_utc

log = logging.getLogger(__name__)

PRICE_COLUMNS = ["open", "high", "low", "close"]


def valid_returns(ts, close):
    """One-minute log returns; NaN where the previous bar is not exactly one minute earlier."""
    ret = np.log(close / close.shift(1))
    return ret.where(ts.diff() == pd.Timedelta(minutes=1))


def find_bad_prints(bars, spike_multiple=8, lookback=60, reversal_share=0.5, min_abs_return=0.0):
    """Return a boolean Series (same index as `bars`, sorted by ts_utc): True for bad prints.

    The median of the previous `lookback` valid absolute returns uses only returns before bar m (no look-ahead).
    """
    ts, close = bars["ts_utc"], bars["close"]
    ret = valid_returns(ts, close)

    # Median |return| of the previous 60 valid returns, computed on valid returns only, then lined up with bar m.
    valid_abs = ret.abs().dropna()
    past_median = valid_abs.rolling(lookback, min_periods=lookback).median().shift(1)
    past_median = past_median.reindex(ret.index).ffill()

    spike = (ret.abs() > spike_multiple * past_median) & (ret.abs() >= min_abs_return)
    next_ret = ret.shift(-1)
    same_hour = ts.shift(-1).dt.floor("h") == ts.dt.floor("h")
    reverses = (np.sign(next_ret) == -np.sign(ret)) & (next_ret.abs() >= reversal_share * ret.abs())
    return (spike & reverses & same_hour).fillna(False)


def near_releases(ts_utc, release_utc, before_min, after_min):
    """True for timestamps within [release - before_min, release + after_min] of any release time."""
    def as_utc_ns(series):
        return series.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")

    releases = np.sort(as_utc_ns(release_utc))
    t = as_utc_ns(ts_utc)
    # For each bar, the first release at or after (bar time - after_min): the bar is near it if that release is
    # no later than (bar time + before_min).
    idx = np.searchsorted(releases, t - np.timedelta64(after_min, "m"), side="left")
    nxt = releases[np.minimum(idx, len(releases) - 1)]
    near = (idx < len(releases)) & (nxt <= t + np.timedelta64(before_min, "m"))
    return pd.Series(near, index=ts_utc.index)


def merge_split_minutes(bars):
    """Merge a minute that HistData wrote as two pieces (DECISIONS.md, 2026-12-06).

    From 2026-06-28 the monthly files sometimes split a minute: rows run 10:00, 10:01, 10:00, 10:01, and in file
    order the prices continue smoothly. Each split minute is rebuilt from its pieces in file order, as a bar is
    normally built from ticks: open of the first piece, highest high, lowest low, close of the last piece.
    Pieces must come from the same file; anything else still stops the run. Up to 2025 no such minute exists, so
    those years come out unchanged. `bars` is sorted by file_row with exact duplicates already dropped."""
    dup = bars["ts_hd"].duplicated(keep=False)
    if not dup.any():
        return bars, 0
    pieces = bars[dup]
    if (pieces.groupby("ts_hd")["source_file"].nunique() > 1).any():
        raise ValueError("A duplicate timestamp spans two source files; decide how to handle it first.")
    merged = pieces.groupby("ts_hd", sort=False).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"), source_file=("source_file", "first"), file_row=("file_row", "first"))
    merged = merged.reset_index()[bars.columns]
    out = pd.concat([bars[~dup], merged]).sort_values("file_row")
    return out, len(merged)


def clean_bars(raw, cfg, rule=None, release_utc=None):
    """Apply steps 1-4. Returns (clean bars, removed bad prints, counts dict).

    `rule`: None (no bad-print removal) or a dict with spike_multiple, reversal_share, min_abs_return.
    `release_utc`: scheduled release times (UTC) for the exemption window; None means no exemption."""
    counts = {"raw_rows": len(raw)}
    bars = raw.sort_values("file_row")
    exact = bars.duplicated(subset=["ts_hd"] + PRICE_COLUMNS, keep="first")
    bars = bars[~exact]
    counts["exact_duplicates_dropped"] = int(exact.sum())
    bars, counts["split_minutes_merged"] = merge_split_minutes(bars)

    bars = bars.assign(ts_utc=to_utc(bars["ts_hd"], cfg["clock_rule"]))
    no_time = bars["ts_utc"].isna()
    if no_time.any():
        raise ValueError(f"{no_time.sum()} bars fall on a non-existent or ambiguous local time")
    bars = bars.sort_values("ts_utc").reset_index(drop=True)

    bad_price = (bars[PRICE_COLUMNS] <= 0).any(axis=1) | (bars["high"] < bars["low"])
    counts["bad_price_bars_dropped"] = int(bad_price.sum())
    bars = bars[~bad_price].reset_index(drop=True)

    bp = cfg["bad_prints"]
    if rule is None:
        bad = pd.Series(False, index=bars.index)
    else:
        bad = find_bad_prints(bars, rule["spike_multiple"], bp["lookback_bars"], rule["reversal_share"],
                              rule.get("min_abs_return", 0.0))
    if rule is not None and release_utc is not None:
        exempt = near_releases(bars["ts_utc"], release_utc, bp["release_exempt_before_min"],
                               bp["release_exempt_after_min"])
        counts["bars_protected_by_release_window"] = int((bad & exempt).sum())
        bad = bad & ~exempt
    counts["bad_prints_removed"] = int(bad.sum())
    removed = bars.loc[bad, ["ts_utc"] + PRICE_COLUMNS]
    clean = bars.loc[~bad, ["ts_utc"] + PRICE_COLUMNS].reset_index(drop=True)
    counts["clean_rows"] = len(clean)
    return clean, removed, counts


def resolve_rule(cfg, name):
    """'none' -> None; otherwise the named parameter set from config `bad_prints.rules`."""
    return None if name == "none" else cfg["bad_prints"]["rules"][name]


def run(cfg, rule_name=None):
    """CLI `clean [--bad-print-rule NAME]`. Without the option: the main pipeline (config `bad_print_rule`)."""
    paths = cfg["paths"]
    main = rule_name is None or rule_name == cfg["bad_print_rule"]
    rule_name = rule_name or cfg["bad_print_rule"]
    raw = pd.read_parquet(paths["interim"] / "minutes_raw.parquet")
    events = load_events(cfg)
    clean, removed, counts = clean_bars(raw, cfg, resolve_rule(cfg, rule_name), release_utc=events["release_utc"])
    for step, n in counts.items():
        log.info("%s (%s): %d", step, rule_name, n)
    if not main:
        clean.to_parquet(paths["interim"] / f"minutes_clean_{rule_name}.parquet", index=False)
        removed.to_parquet(paths["interim"] / f"bad_prints_{rule_name}.parquet", index=False)
        pd.Series(counts).rename("count").to_csv(paths["tables"] / f"cleaning_counts_{rule_name}.csv",
                                                 index_label="step")
        return 0
    clean.to_parquet(paths["interim"] / "minutes_clean.parquet", index=False)
    stale = paths["interim"] / "bad_prints.parquet"
    if stale.exists():
        stale.unlink()   # left over from when the rule was on in the main pipeline
    pd.Series(counts).rename("count").to_csv(paths["tables"] / "cleaning_counts.csv", index_label="step")

    from volsize.data.coverage import run_hourly_coverage
    run_hourly_coverage(cfg, clean, removed)
    return 0
