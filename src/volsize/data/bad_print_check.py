"""Diagnostic: is the bad-print rule removing real market moves? (lead request, 2026-12-06)

Three outputs, for a given rule (spike multiple, reversal share):
1. Removals by New York hour and weekday, and whether they cluster in four windows compared with how many bars
   fall there: Sunday 18:00 open, Mon-Thu 18:00 reopen after the daily break, London open (03:00 NY hour) and
   New York open (08:00-09:29 NY). A window "clusters" if its share of removals is at least 2x its share of bars
   (threshold fixed before looking at the results). Counts and shares only, so 2024 is included (lead decision 1).
2. The share of total RV^2 (sum of squared valid one-minute returns) that the removed bars would have contributed,
   per year 2019-2023, overall and in the top 5% most volatile hours of each year.
3. A figure of 12 random removed bars from 2019-2023 with the minute closes 15 minutes either side.

Usage: python -m volsize bad-print-check [--spike-multiple 15 --reversal-share 0.8]
Outputs get a tag like `m8_r0.5` so different rules do not overwrite each other.
"""

import copy
import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volsize.data.calendar import load_events
from volsize.data.clean import clean_bars, valid_returns

log = logging.getLogger(__name__)

NEW_YORK = "America/New_York"
CLUSTER_RATIO = 2.0
DEV_YEARS = [2019, 2020, 2021, 2022, 2023]


def window_masks(ny):
    """Boolean masks (New York local timestamps) for the four windows the lead asked about."""
    day, hour, minute = ny.dt.day_of_week, ny.dt.hour, ny.dt.minute
    return {
        "sunday_open_18h": (day == 6) & (hour == 18),
        "daily_reopen_18h_mon_thu": day.isin([0, 1, 2, 3]) & (hour == 18),
        "london_open_03h": hour == 3,
        "new_york_open_0800_0929": (hour == 8) | ((hour == 9) & (minute < 30)),
    }


def timing_tables(all_bars, removed):
    """Removals by NY hour and weekday, with each group's share of all bars; plus the four-window cluster table."""
    ny_all = all_bars["ts_utc"].dt.tz_convert(NEW_YORK)
    ny_rem = removed["ts_utc"].dt.tz_convert(NEW_YORK)
    n_all, n_rem = len(ny_all), len(ny_rem)

    def by(key_all, key_rem, name):
        t = pd.DataFrame({"removed": key_rem.value_counts(), "all_bars": key_all.value_counts()}).fillna(0)
        t["share_of_removals"] = t["removed"] / n_rem
        t["share_of_bars"] = t["all_bars"] / n_all
        t["ratio"] = t["share_of_removals"] / t["share_of_bars"]
        t.index.name = name
        return t.sort_index().reset_index()

    by_hour = by(ny_all.dt.hour, ny_rem.dt.hour, "ny_hour")
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    by_day = by(ny_all.dt.day_of_week, ny_rem.dt.day_of_week, "ny_weekday")
    by_day["ny_weekday"] = by_day["ny_weekday"].map(dict(enumerate(day_names)))

    rows = []
    masks_all, masks_rem = window_masks(ny_all), window_masks(ny_rem)
    for name in masks_all:
        share_rem = masks_rem[name].sum() / n_rem
        share_all = masks_all[name].sum() / n_all
        rows.append({"window": name, "removed": int(masks_rem[name].sum()), "share_of_removals": share_rem,
                     "share_of_bars": share_all, "ratio": share_rem / share_all,
                     "clusters": share_rem / share_all >= CLUSTER_RATIO})
    return by_hour, by_day, pd.DataFrame(rows)


def rv2_by_hour(bars):
    """Sum of squared valid one-minute returns per UTC hour."""
    ret = valid_returns(bars["ts_utc"], bars["close"])
    return (ret ** 2).groupby(bars["ts_utc"].dt.floor("h")).sum()


def rv2_share(all_bars, clean):
    """Per development year: share of RV^2 lost by removing the bars, overall and in the top 5% hours.

    'With' = RV^2 from the bars before removal; 'without' = after removal. Removing bar m drops its own return and
    the next one (which would now span two minutes), so the loss is everything those returns contributed.
    """
    with_rv = rv2_by_hour(all_bars)
    without_rv = rv2_by_hour(clean).reindex(with_rv.index).fillna(0)
    rows = []
    for year in DEV_YEARS:
        w = with_rv[with_rv.index.year == year]
        wo = without_rv[without_rv.index.year == year]
        top = w >= w.quantile(0.95)
        rows.append({
            "year": year,
            "share_of_rv2_removed_all_hours": 1 - wo.sum() / w.sum(),
            "share_of_rv2_removed_top5pct_hours": 1 - wo[top].sum() / w[top].sum(),
            "hours": len(w), "top5pct_hours": int(top.sum()),
        })
    return pd.DataFrame(rows)


def plot_examples(all_bars, removed, path, seed, n=12):
    """12 random removed bars from 2019-2023, minute closes 15 minutes either side (development years only)."""
    dev = removed[removed["ts_utc"].dt.year.isin(DEV_YEARS)]
    picks = dev.sample(n=min(n, len(dev)), random_state=seed).sort_values("ts_utc")
    series = all_bars.set_index("ts_utc")["close"]
    fig, axes = plt.subplots(3, 4, figsize=(13, 8))
    for ax, (_, bar) in zip(axes.ravel(), picks.iterrows()):
        t = bar["ts_utc"]
        window = series.loc[t - pd.Timedelta(minutes=15): t + pd.Timedelta(minutes=15)]
        minutes = (window.index - t) / pd.Timedelta(minutes=1)
        ax.plot(minutes, window.values, color="#257de0", linewidth=1.6, marker="o", markersize=3, zorder=2)
        ax.scatter([0], [bar["close"]], s=60, color="#f47230", edgecolors="white", linewidths=1, zorder=3)
        ax.set_title(t.tz_convert(NEW_YORK).strftime("%Y-%m-%d %H:%M NY"), fontsize=9, loc="left")
        ax.set_xlim(-16, 16)
        ax.set_xticks([-15, 0, 15])
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.grid(color="#e5e5e5", linewidth=0.6, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.ravel()[len(picks):]:
        ax.set_visible(False)
    fig.suptitle("12 random removed bars, 2019-2023 (orange = removed bar; minutes from it; closes in USD)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg, spike_multiple=None, reversal_share=None, min_abs_return=None):
    """CLI `bad-print-check`: write the three outputs for the given rule (default: the brief's 8x / 50% rule)."""
    rule = copy.deepcopy(cfg["bad_prints"]["rules"]["brief_8x"])
    if spike_multiple is not None:
        rule["spike_multiple"] = spike_multiple
    if reversal_share is not None:
        rule["reversal_share"] = reversal_share
    if min_abs_return is not None:
        rule["min_abs_return"] = min_abs_return
    tag = f"m{rule['spike_multiple']:g}_r{rule['reversal_share']:g}"
    if rule["min_abs_return"]:
        tag += f"_floor{rule['min_abs_return'] * 1e4:g}bp"

    raw = pd.read_parquet(cfg["paths"]["interim"] / "minutes_raw.parquet")
    clean, removed, counts = clean_bars(raw, cfg, rule, release_utc=load_events(cfg)["release_utc"])
    all_bars = pd.concat([clean, removed]).sort_values("ts_utc").reset_index(drop=True)

    by_hour, by_day, windows = timing_tables(all_bars, removed)
    yearly = removed["ts_utc"].dt.year.value_counts().sort_index().rename("removed").rename_axis("year")
    rv = rv2_share(all_bars, clean)

    tables, figures = cfg["paths"]["tables"], cfg["paths"]["figures"]
    by_hour.round(4).to_csv(tables / f"bad_prints_by_ny_hour_{tag}.csv", index=False)
    by_day.round(4).to_csv(tables / f"bad_prints_by_weekday_{tag}.csv", index=False)
    windows.round(4).to_csv(tables / f"bad_prints_windows_{tag}.csv", index=False)
    yearly.to_csv(tables / f"bad_prints_by_year_{tag}.csv")
    rv.round(5).to_csv(tables / f"bad_prints_rv2_share_{tag}.csv", index=False)
    plot_examples(all_bars, removed, figures / f"bad_prints_examples_{tag}.png", seed=cfg["seed"])
    log.info("rule %s: %d removed, %d protected by release window", tag, counts["bad_prints_removed"],
             counts.get("bars_protected_by_release_window", 0))
    return 0
