"""Clock check: which rule turns HistData timestamps into UTC? (brief section 4.2, lead decision 6)

Three candidate rules, each a function from HistData time (naive) to UTC:
  A  fixed_utc_minus5 : HistData is UTC-5 all year (what HistData's own notes say), so UTC = HistData + 5 h.
  B  london_minus5    : HistData + 5 h is London local time (so UTC = HistData + 4 h during UK summer time).
  C  new_york_local   : HistData is New York local time with daylight saving.

Evidence 1, release days: NFP and CPI come out at 08:30 New York. On each release day, for each candidate, take the
minute with the largest absolute one-minute return between 12:00 and 14:59 UTC. The right clock puts it at
08:30 New York on most days. We report the offset in minutes from 08:30 New York, so a wrong clock shows up as
-60 or +60, and a timestamp that marks the bar's *close* instead of its open shows up as +1.

Evidence 2, the market's own timetable: the daily break should start at 17:00 New York and the week should open
on Sunday at 18:00 New York.

The candidates only disagree when the US or UK is on summer time, so every result is split by clock state.

Outputs are minute positions and counts only (lead decision 1 allows these for 2024): no prices or returns are
written.
"""

import logging

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from volsize.data.calendar import load_events

log = logging.getLogger(__name__)

NEW_YORK = "America/New_York"
LONDON = "Europe/London"

CANDIDATES = {
    "A_fixed_utc_minus5": "A: fixed UTC-5",
    "B_london_minus5": "B: HistData+5h = London",
    "C_new_york_local": "C: New York local",
}
STATES = ["US winter / UK winter", "US summer / UK winter", "US summer / UK summer"]
STATE_COLORS = {STATES[0]: "#257de0", STATES[1]: "#f47230", STATES[2]: "#00b894"}  # dataviz default slots 1-3
STATE_MARKERS = {STATES[0]: "o", STATES[1]: "s", STATES[2]: "^"}


def to_utc(ts_hd, candidate):
    """Convert naive HistData timestamps (a Series) to UTC under one candidate rule.

    Times that do not exist or are ambiguous in the local zone (the DST switch, always on a weekend night when
    the market is closed) become NaT.
    """
    if candidate == "A_fixed_utc_minus5":
        return (ts_hd + pd.Timedelta(hours=5)).dt.tz_localize("UTC")
    if candidate == "B_london_minus5":
        local = (ts_hd + pd.Timedelta(hours=5)).dt.tz_localize(LONDON, ambiguous="NaT", nonexistent="NaT")
        return local.dt.tz_convert("UTC")
    if candidate == "C_new_york_local":
        local = ts_hd.dt.tz_localize(NEW_YORK, ambiguous="NaT", nonexistent="NaT")
        return local.dt.tz_convert("UTC")
    raise ValueError(f"Unknown candidate {candidate!r}")


def clock_state(day_utc):
    """'US summer / UK winter' etc. for a UTC timestamp (taken at noon of the day)."""
    us_summer = day_utc.tz_convert(NEW_YORK).utcoffset() == pd.Timedelta(hours=-4)
    uk_summer = day_utc.tz_convert(LONDON).utcoffset() == pd.Timedelta(hours=1)
    return f"US {'summer' if us_summer else 'winter'} / UK {'summer' if uk_summer else 'winter'}"


def minute_returns(bars):
    """Exact duplicates removed, sorted by HistData time, with one-minute log returns.

    The return of bar m is ln(C_m / C_{m-1}) and is kept only when bar m-1 is exactly one minute earlier.
    """
    bars = bars.drop_duplicates(subset=["ts_hd", "open", "high", "low", "close"]).sort_values("ts_hd")
    bars = bars.reset_index(drop=True)
    gap = bars["ts_hd"].diff()
    ret = np.log(bars["close"] / bars["close"].shift(1))
    bars["abs_ret"] = ret.abs().where(gap == pd.Timedelta(minutes=1))
    return bars[["ts_hd", "abs_ret"]]


def biggest_move_minutes(bars, events, candidate):
    """For each release day: the minute (UTC) of the largest |return| between 12:00 and 14:59 UTC, and its
    offset in minutes from 08:30 New York."""
    utc = to_utc(bars["ts_hd"], candidate)
    frame = pd.DataFrame({"utc": utc, "abs_ret": bars["abs_ret"]}).dropna()
    frame = frame.set_index("utc").sort_index()
    rows = []
    for _, ev in events.iterrows():
        day = ev["release_utc"].normalize()
        window = frame.loc[day + pd.Timedelta(hours=12): day + pd.Timedelta(hours=14, minutes=59)]
        if window.empty:
            biggest, offset = pd.NaT, np.nan
        else:
            biggest = window["abs_ret"].idxmax()
            offset = (biggest - ev["release_utc"]) / pd.Timedelta(minutes=1)
        rows.append({
            "release_date_ny": ev["release_et"].date().isoformat(),
            "event_type": ev["event_type"],
            "clock_state": clock_state(day + pd.Timedelta(hours=12)),
            "candidate": candidate,
            "biggest_move_utc": biggest,
            "biggest_move_ny": biggest.tz_convert(NEW_YORK).strftime("%H:%M") if pd.notna(biggest) else "",
            "offset_min_from_0830_ny": offset,
            "minutes_in_window": len(window),
        })
    return pd.DataFrame(rows)


def session_timetable(bars, candidate):
    """Per weekday (Mon-Thu, New York date): when the daily break starts, in New York time.
    Per week: when the first bar after the weekend arrives, in New York time.

    The daily break is the longest gap between bars whose New York time is 15:00-18:59; it 'starts' one minute after
    the last bar before the gap.
    """
    ny = to_utc(bars["ts_hd"], candidate).dt.tz_convert(NEW_YORK)
    frame = pd.DataFrame({"ny": ny}).dropna().sort_values("ny").reset_index(drop=True)
    frame["gap_after"] = frame["ny"].shift(-1) - frame["ny"]
    hour = frame["ny"].dt.hour
    afternoon = frame[(hour >= 15) & (hour < 19) & frame["ny"].dt.day_of_week.isin([0, 1, 2, 3])]
    afternoon = afternoon[afternoon["gap_after"] > pd.Timedelta(minutes=1)]
    longest = afternoon.loc[afternoon.groupby(afternoon["ny"].dt.date)["gap_after"].idxmax()]
    breaks = pd.DataFrame({
        "date_ny": longest["ny"].dt.date.astype(str).values,
        "kind": "daily_break_start",
        "time_ny": (longest["ny"] + pd.Timedelta(minutes=1)).dt.strftime("%H:%M").values,
        "gap_minutes": (longest["gap_after"] / pd.Timedelta(minutes=1)).values,
    })
    after_weekend = frame["ny"].diff() > pd.Timedelta(hours=24)
    opens = frame[after_weekend]
    opens = pd.DataFrame({
        "date_ny": opens["ny"].dt.date.astype(str).values,
        "kind": "week_open",
        "time_ny": opens["ny"].dt.strftime("%H:%M").values,
        "gap_minutes": np.nan,
    })
    out = pd.concat([breaks, opens], ignore_index=True)
    noon_utc = pd.to_datetime(out["date_ny"]).dt.tz_localize("UTC") + pd.Timedelta(hours=16)
    out["clock_state"] = [clock_state(t) for t in noon_utc]
    out["candidate"] = candidate
    return out


def unconfirmed_dates(events):
    """Release dates in months where FRED lists more than one date for the same release (not yet checked against
    BLS). They stay in the detail table but are left out of the summary shares."""
    month = events["release_et"].dt.strftime("%Y-%m")
    counts = events.groupby([events["event_type"], month])["event_type"].transform("size")
    return set(events.loc[counts > 1, "release_et"].dt.date.astype(str) + "_" + events.loc[counts > 1, "event_type"])


def summarise_releases(detail):
    """Share of release days at each offset, per candidate and clock state.

    Only confirmed dates count. Days with no bars in the window (e.g. Good Friday: data released, gold closed) are
    left out of the shares and counted in `days_no_data`. `share_0_to_5` (biggest move within 5 minutes after
    08:30) is supplementary: the price often keeps adjusting for a few minutes after the release.
    """
    confirmed = detail[detail["date_status"] == "confirmed"]
    no_data = confirmed[confirmed["minutes_in_window"] == 0]
    used = confirmed[confirmed["minutes_in_window"] > 0]
    off = used["offset_min_from_0830_ny"]
    used = used.assign(
        at_0830=off == 0, at_0831=off == 1, within_0_5=off.between(0, 5),
        at_minus60=off.between(-61, -59), at_plus60=off.between(59, 61),
    )
    tables = []
    for keys in (["candidate", "clock_state"], ["candidate"]):
        t = used.groupby(keys).agg(
            days=("at_0830", "size"), share_at_0830=("at_0830", "mean"), share_at_0831=("at_0831", "mean"),
            share_0_to_5=("within_0_5", "mean"), share_at_minus60=("at_minus60", "mean"),
            share_at_plus60=("at_plus60", "mean")).reset_index()
        t = t.merge(no_data.groupby(keys).size().rename("days_no_data").reset_index(), on=keys, how="left")
        t["days_no_data"] = t["days_no_data"].fillna(0).astype(int)
        tables.append(t)
    tables[1]["clock_state"] = "all"
    return pd.concat(tables, ignore_index=True).round(3)


def summarise_timetable(timetable):
    """Share of days where the daily break starts at 17:00 New York / the week opens at 18:00 New York."""
    expected = {"daily_break_start": "17:00", "week_open": "18:00"}
    t = timetable.assign(as_expected=timetable["time_ny"] == timetable["kind"].map(expected))
    out = []
    for keys in (["candidate", "kind", "clock_state"], ["candidate", "kind"]):
        g = t.groupby(keys).agg(n=("as_expected", "size"), share_as_expected=("as_expected", "mean"),
                                most_common_time_ny=("time_ny", lambda s: s.mode().iloc[0])).reset_index()
        out.append(g)
    out[1]["clock_state"] = "all"
    return pd.concat(out, ignore_index=True).round(3)


def plot(detail, path):
    """One panel per candidate: offset of the biggest-move minute from 08:30 New York, by date and clock state."""
    fig, axes = plt.subplots(len(CANDIDATES), 1, figsize=(10, 8), sharex=True, sharey=True)
    for ax, (cand, title) in zip(axes, CANDIDATES.items()):
        d = detail[(detail["candidate"] == cand) & (detail["date_status"] == "confirmed")
                   & (detail["minutes_in_window"] > 0)]
        dates = pd.to_datetime(d["release_date_ny"])
        offsets = d["offset_min_from_0830_ny"].clip(-100, 100)
        for state in STATES:
            m = d["clock_state"] == state
            ax.scatter(dates[m], offsets[m], s=28, c=STATE_COLORS[state], marker=STATE_MARKERS[state],
                       label=state, edgecolors="white", linewidths=0.6, zorder=3)
        hit = (d["offset_min_from_0830_ny"] == 0).mean()
        ax.set_title(f"{title}: {hit:.0%} of release days at 08:30 New York", loc="left", fontsize=11)
        ax.axhline(0, color="#999999", linewidth=1, zorder=1)
        ax.set_yticks([-60, 0, 60])
        ax.set_ylim(-110, 110)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[1].set_ylabel("Biggest-move minute minus 08:30 New York (minutes, clipped at ±100)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Clock check: NFP and CPI days, 2019-2024", x=0.01, ha="left", fontsize=13, y=0.99)
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(cfg):
    """CLI `clock-check`: write clock_check.csv, clock_check_summary.csv, clock_check_timetable.csv and the figure."""
    paths = cfg["paths"]
    raw = pd.read_parquet(paths["interim"] / "minutes_raw.parquet", columns=["ts_hd", "open", "high", "low", "close"])
    bars = minute_returns(raw)
    events = load_events(cfg)
    events = events[events["event_type"].isin(["NFP", "CPI"])].reset_index(drop=True)
    unconfirmed = unconfirmed_dates(events)

    detail = pd.concat([biggest_move_minutes(bars, events, c) for c in CANDIDATES], ignore_index=True)
    key = detail["release_date_ny"] + "_" + detail["event_type"]
    detail["date_status"] = np.where(key.isin(unconfirmed), "unconfirmed", "confirmed")
    detail["biggest_move_utc"] = detail["biggest_move_utc"].dt.strftime("%Y-%m-%d %H:%M")

    timetable = pd.concat([session_timetable(bars, c) for c in CANDIDATES], ignore_index=True)

    tables = paths["tables"]
    detail.to_csv(tables / "clock_check.csv", index=False)
    summarise_releases(detail).to_csv(tables / "clock_check_summary.csv", index=False)
    timetable.to_csv(tables / "clock_check_timetable_days.csv", index=False)
    summarise_timetable(timetable).to_csv(tables / "clock_check_timetable.csv", index=False)
    paths["figures"].mkdir(parents=True, exist_ok=True)
    plot(detail, paths["figures"] / "clock_check.png")
    log.info("clock check written: %d release-day rows, %d unconfirmed dates", len(detail) // 3, len(unconfirmed))
    return 0


def scheduled_hours(start_utc, end_utc):
    """UTC hour starts in [start_utc, end_utc) when gold is scheduled to trade (lead decision 2).

    Scheduled = Sunday 18:00 to Friday 17:00 New York time, minus the daily 17:00-18:00 New York break. New York's
    offset from UTC is a whole number of hours, so New York hours line up with UTC hours. Holidays and early closes
    are NOT removed: they count as missing hours.
    """
    hours = pd.date_range(start_utc, end_utc, freq="h", inclusive="left", tz="UTC")
    ny = hours.tz_convert(NEW_YORK)
    day, hour = ny.day_of_week, ny.hour  # Monday = 0 ... Sunday = 6
    closed = (
        (day == 5)                       # Saturday
        | ((day == 4) & (hour >= 17))    # Friday from 17:00
        | ((day == 6) & (hour < 18))     # Sunday before 18:00
        | (hour == 17)                   # daily break
    )
    return hours[~closed]
