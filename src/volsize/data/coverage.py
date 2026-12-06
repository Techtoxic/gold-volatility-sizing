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


def hourly_counts(clean):
    """Per UTC hour: number of bars and number of valid one-minute returns (n_h).

    A return belongs to the hour containing bar m's start; it is valid when bar m-1 is exactly one minute earlier
    (so the first bar of an hour can use the last bar of the previous hour).
    """
    from volsize.data.clean import valid_returns

    ret = valid_returns(clean["ts_utc"], clean["close"])
    hour = clean["ts_utc"].dt.floor("h")
    return pd.DataFrame({"bars": hour.value_counts(), "n_returns": ret.notna().groupby(hour).sum()}).fillna(0)


def hourly_coverage_by_month(clean, removed, cfg):
    """Coverage per UTC month on the scheduled-hours grid. Counts only (allowed for 2024, lead decision 1)."""
    from volsize.data.clock import scheduled_hours

    years = cfg["years"]
    grid = scheduled_hours(f"{min(years)}-01-01", f"{max(years) + 1}-01-01")
    counts = hourly_counts(clean)
    min_n = cfg["hours"]["min_returns_per_hour"]

    hours = pd.DataFrame(index=grid)
    hours["bars"] = counts["bars"].reindex(grid).fillna(0)
    hours["n_returns"] = counts["n_returns"].reindex(grid).fillna(0)
    has_bars = hours["bars"] > 0
    hours["valid"] = hours["n_returns"] >= min_n
    hours["missing"] = ~has_bars
    hours["partial"] = has_bars & ~hours["valid"]
    # A missing hour whose scheduled neighbours both have bars: the signature of an hour-long hole in the data.
    hours["isolated_missing"] = hours["missing"] & has_bars.shift(1, fill_value=False) & has_bars.shift(
        -1, fill_value=False)

    month = hours.index.strftime("%Y-%m")
    table = hours.groupby(month).agg(
        scheduled_hours=("valid", "size"), valid_hours=("valid", "sum"), missing_hours=("missing", "sum"),
        isolated_missing_hours=("isolated_missing", "sum"), partial_hours=("partial", "sum"),
        minutes=("bars", "sum"))
    table["share_valid"] = (table["valid_hours"] / table["scheduled_hours"]).round(3)

    off_grid = counts.index.difference(grid)
    bars_month = counts.loc[off_grid, "bars"].groupby(off_grid.strftime("%Y-%m")).sum()
    table["bars_outside_schedule"] = bars_month.reindex(table.index).fillna(0).astype(int)
    table["bad_prints_removed"] = removed["ts_utc"].dt.strftime("%Y-%m").value_counts().reindex(
        table.index).fillna(0).astype(int)
    table.index.name = "month_utc"
    return table.reset_index(), hours


def plot_coverage(table, holes_months, path):
    """Bar chart: share of scheduled hours that are valid, per month, with the known 2023 holes shaded."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    months = pd.to_datetime(table["month_utc"])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(months, table["share_valid"], width=24, color="#257de0", zorder=3)
    start = pd.Timestamp(holes_months[0]) - pd.Timedelta(days=15)
    end = pd.Timestamp(holes_months[-1]) + pd.Timedelta(days=45)
    ax.axvspan(start, end, color="#efefef", zorder=1)
    ax.text(start + (end - start) / 2, 1.02, "Feb-Jul 2023\nknown holes", ha="center", va="bottom", fontsize=9,
            color="#666666")
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylabel("Share of scheduled hours valid\n(at least 45 one-minute returns)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title("Data coverage by month (UTC), 2019-2024", loc="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_hourly_coverage(cfg, clean, removed):
    """Write reports/tables/coverage_hours.csv and reports/figures/coverage_by_month.png."""
    paths = cfg["paths"]
    table, _ = hourly_coverage_by_month(clean, removed, cfg)
    table.to_csv(paths["tables"] / "coverage_hours.csv", index=False)
    plot_coverage(table, cfg["holes_2023_months"], paths["figures"] / "coverage_by_month.png")
