"""Scheduled US release calendar: NFP, CPI and FOMC, 2019-2024 (brief section 4.4).

What: writes data/processed/us_events.csv with columns event_type, release_et, release_utc, source_url.
- NFP (BLS Employment Situation, 08:30 New York) and CPI (BLS Consumer Price Index, 08:30 New York): dates from the
  FRED API "release dates" (release ids 50 and 10; names checked against FRED's /fred/release endpoint), kept only
  if BLS's own release archive lists a release that day. FRED also lists data corrections and seasonal-factor
  revisions, which are not releases; those are dropped and written to reports/tables/calendar_dropped_dates.csv.
  BLS blocks scripts, so the lead saves the two archive pages by hand (see BLS_ARCHIVES).
- FOMC (statement after a scheduled meeting, 14:00 New York): dates from the Federal Reserve's calendar pages.
  Unscheduled meetings, cancelled meetings and notation votes are labelled in brackets on those pages and are
  excluded, because a trader could not have known them in advance.

Why: dates come from the sources, never from rules like "first Friday". New York time is converted to UTC with
zoneinfo, which knows the daylight-saving dates.

The FRED key is read from the FRED_API_KEY environment variable and is never written to disk or logs.
"""

import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd

log = logging.getLogger(__name__)

USER_AGENT = "vol-sizing-student-project/1.0"
NEW_YORK = ZoneInfo("America/New_York")

FRED_RELEASES = {"NFP": 50, "CPI": 10}  # FRED release ids: 50 = Employment Situation, 10 = Consumer Price Index
FRED_DATES_URL = "https://api.stlouisfed.org/fred/release/dates"
FRED_PUBLIC_URL = "https://fred.stlouisfed.org/releases/calendar?rid={rid}"

# BLS archive pages saved by hand into data/raw/calendar/ (BLS blocks scripts).
# Source pages: https://www.bls.gov/bls/news-release/empsit.htm and .../cpi.htm
BLS_ARCHIVES = {"NFP": ("bls_empsit_archive.htm", "empsit"), "CPI": ("bls_cpi_archive.htm", "cpi")}
BLS_RELEASE_URL = "https://www.bls.gov/news.release/archives/{prefix}_{mmddyyyy}.htm"

FED_BASE = "https://www.federalreserve.gov/monetarypolicy/"
FED_CURRENT_PAGE = "fomccalendars.htm"           # covers 2021 onward (checked 2026-12-06)
FED_HISTORICAL_PAGE = "fomchistorical{year}.htm"  # one page per older year (2019, 2020)

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
     "november", "december"], start=1)}


def month_number(name):
    """'March' -> 3, 'Apr' -> 4, 'Apr/May' -> 5 (a meeting spanning two months ends in the second)."""
    last = name.split("/")[-1].strip().lower()
    for full, number in MONTHS.items():
        if full.startswith(last[:3]):
            return number
    raise ValueError(f"Unknown month name {name!r}")


def fetch(url, wait_seconds=3):
    """GET a URL with a plain User-Agent (TLS verification on), after a polite pause. Returns bytes."""
    time.sleep(wait_seconds)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


# ---------- NFP and CPI from FRED ----------

def fetch_fred_release_dates(release_id, api_key):
    """Return the raw FRED JSON listing every date the release was published."""
    query = urllib.parse.urlencode({
        "release_id": release_id, "api_key": api_key, "file_type": "json",
        "realtime_start": "1776-07-04", "realtime_end": "9999-12-31",
        "include_release_dates_with_no_data": "false", "sort_order": "asc", "limit": 10000,
    })
    return json.loads(fetch(f"{FRED_DATES_URL}?{query}"))


def fred_dates(fred_json, years):
    """Pick the release dates that fall in `years` from a FRED release/dates JSON reply."""
    days = [date.fromisoformat(d["date"]) for d in fred_json["release_dates"]]
    return sorted(d for d in days if d.year in years)


def bls_release_dates(html, prefix):
    """Release dates listed on a BLS archive page. Each release links to e.g. archives/empsit_01102025.htm,
    where 01102025 is the release date (MMDDYYYY)."""
    stamps = re.findall(rf"news\.release/archives/{prefix}_(\d{{8}})\.htm", html)
    return sorted({date(int(s[4:]), int(s[:2]), int(s[2:4])) for s in stamps})


def confirm_with_bls(fred_days, bls_days, years):
    """Split FRED dates into (confirmed, dropped). Raise if BLS lists a release in `years` that FRED lacks,
    because then the calendar would be incomplete."""
    bls_in_years = {d for d in bls_days if d.year in years}
    missing = sorted(bls_in_years - set(fred_days))
    if missing:
        raise ValueError(f"BLS lists releases that FRED does not: {missing}")
    confirmed = [d for d in fred_days if d in bls_in_years]
    dropped = [d for d in fred_days if d not in bls_in_years]
    return confirmed, dropped


# ---------- FOMC from the Federal Reserve pages ----------

def parse_fomc_current_page(html):
    """Return {year: [statement dates]} for scheduled meetings on fomccalendars.htm.

    Each year section has pairs of `fomc-meeting__month` ("January", "Apr/May") and `fomc-meeting__date`
    ("26-27", "16-17*", "22 (notation vote)"). Only plain day ranges count; anything with a bracketed label
    (unscheduled, cancelled, notation vote) is skipped. The statement comes on the last day of the meeting.
    """
    out = {}
    sections = re.split(r"(\d{4}) FOMC Meetings", html)
    for i in range(1, len(sections) - 1, 2):
        year, body = int(sections[i]), sections[i + 1]
        months = re.findall(r'fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>', body)
        days = re.findall(r'fomc-meeting__date[^>]*>([^<]+)<', body)
        if len(months) != len(days):
            raise ValueError(f"{year}: {len(months)} month cells but {len(days)} date cells")
        out[year] = _scheduled_dates(year, zip(months, days))
    return out


def parse_fomc_historical_page(html, year):
    """Return scheduled statement dates from a fomchistorical<year>.htm page.

    Meetings appear as headings like "January 29-30 Meeting - 2019", "April/May 30-1 Meeting - 2019",
    "March 15 (unscheduled) Meeting - 2020" or "March 19 (notation vote) - 2020".
    """
    text = re.sub(r"<[^>]+>", "\n", html)
    pattern = rf"^\s*([A-Z][a-z]+(?:/[A-Z][a-z]+)?) (\d[^\n]*?)(?: Meeting)? - {year}\s*$"
    pairs = re.findall(pattern, text, flags=re.M)
    return _scheduled_dates(year, pairs)


def _scheduled_dates(year, month_day_pairs):
    """Keep pairs whose day text is a plain range like '29-30' or '16-17*'; return the last day as a date."""
    dates = []
    for month, days in month_day_pairs:
        days = days.strip()
        if not re.fullmatch(r"\d{1,2}(-\d{1,2})?\*?", days):
            log.info("FOMC %s %s %s: not a scheduled meeting, skipped", year, month.strip(), days)
            continue
        last_day = int(days.rstrip("*").split("-")[-1])
        dates.append(date(year, month_number(month), last_day))
    return sorted(dates)


# ---------- putting it together ----------

def make_events(event_type, days, time_et, source_url):
    """Build event rows: New York local release time and its UTC equivalent.

    `source_url` is either one URL for all rows or a function date -> URL."""
    hour, minute = (int(x) for x in time_et.split(":"))
    rows = []
    for d in days:
        local = datetime(d.year, d.month, d.day, hour, minute, tzinfo=NEW_YORK)
        rows.append({
            "event_type": event_type,
            "release_et": local.isoformat(),
            "release_utc": pd.Timestamp(local).tz_convert("UTC").isoformat(),
            "source_url": source_url(d) if callable(source_url) else source_url,
        })
    return rows


def run(cfg):
    """CLI `calendar`: fetch/parse the sources and write data/processed/us_events.csv."""
    paths = cfg["paths"]
    years = set(cfg["years"])
    times = cfg["events"]["types"]
    raw_dir = paths["raw_calendar"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    api_key = os.environ.get(cfg["events"]["fred_api_key_env"])
    if not api_key:
        raise SystemExit(f"Set the {cfg['events']['fred_api_key_env']} environment variable (see README).")
    dropped_rows = []
    for event_type, release_id in FRED_RELEASES.items():
        reply = fetch_fred_release_dates(release_id, api_key)
        (raw_dir / f"fred_release_dates_{release_id}.json").write_text(json.dumps(reply, indent=1), encoding="utf-8")
        fred_days = fred_dates(reply, years)
        page, prefix = BLS_ARCHIVES[event_type]
        if not (raw_dir / page).exists():
            raise SystemExit(f"Missing {raw_dir / page}: save the BLS archive page there by hand (see README).")
        bls_days = bls_release_dates((raw_dir / page).read_text(encoding="utf-8", errors="replace"), prefix)
        days, dropped = confirm_with_bls(fred_days, bls_days, years)
        log.info("%s: %d FRED dates, %d confirmed by BLS, %d dropped", event_type, len(fred_days), len(days),
                 len(dropped))
        dropped_rows += [{"event_type": event_type, "fred_date": d.isoformat(),
                          "reason": "listed by FRED, not a release on the BLS archive page " + page,
                          "fred_source": FRED_PUBLIC_URL.format(rid=release_id)} for d in dropped]
        url = lambda d, prefix=prefix: BLS_RELEASE_URL.format(prefix=prefix, mmddyyyy=d.strftime("%m%d%Y"))
        rows += make_events(event_type, days, times[event_type], url)
    paths["tables"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dropped_rows, columns=["event_type", "fred_date", "reason", "fred_source"]).to_csv(
        paths["tables"] / "calendar_dropped_dates.csv", index=False)

    pages = {FED_CURRENT_PAGE: None}
    pages.update({FED_HISTORICAL_PAGE.format(year=y): y for y in (2019, 2020)})
    fomc = {}
    for page, year in pages.items():
        local_copy = raw_dir / page
        if not local_copy.exists():
            local_copy.write_bytes(fetch(FED_BASE + page))
        html = local_copy.read_text(encoding="utf-8")
        found = parse_fomc_current_page(html) if year is None else {year: parse_fomc_historical_page(html, year)}
        for y, days in found.items():
            if y in years:
                fomc[y] = (days, FED_BASE + page)
    missing = years - set(fomc)
    if missing:
        raise SystemExit(f"No FOMC dates found for {sorted(missing)}")
    for y in sorted(fomc):
        days, url = fomc[y]
        log.info("FOMC %d: %d scheduled statements", y, len(days))
        rows += make_events("FOMC", days, times["FOMC"], url)

    events = pd.DataFrame(rows).sort_values(["release_utc", "event_type"]).reset_index(drop=True)
    paths["processed"].mkdir(parents=True, exist_ok=True)
    events.to_csv(paths["processed"] / "us_events.csv", index=False)
    log.info("wrote us_events.csv (%d events)", len(events))
    return 0


def load_events(cfg):
    """Read us_events.csv back with proper UTC / New York timestamps."""
    events = pd.read_csv(cfg["paths"]["processed"] / "us_events.csv")
    events["release_utc"] = pd.to_datetime(events["release_utc"], utc=True)
    events["release_et"] = events["release_utc"].dt.tz_convert(NEW_YORK)
    return events
