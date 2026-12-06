"""Read the HistData XAUUSD M1 zips into one table of minute bars (brief section 4.1).

What: each yearly zip holds one CSV like `DAT_ASCII_XAUUSD_M1_2019.csv` with rows
`20190101 180000;1282.295;1282.345;1281.948;1281.955;0` = timestamp; open; high; low; close; volume
(checked on the real files, see docs/DECISIONS.md). Timestamps are HistData's own clock ("HistData time"); turning
them into UTC is decided by the clock check (clock.py), so here they stay as naive timestamps in column `ts_hd`.

Why: one parquet file is much faster to read than six zips, and nothing is changed or dropped here, so the raw
problems (duplicates, out-of-order rows, bad prices) can be counted afterwards in coverage.py.
"""

import logging
import zipfile

import pandas as pd

log = logging.getLogger(__name__)

COLUMNS = ["ts_hd", "open", "high", "low", "close", "volume"]


def read_zip(path):
    """Read the single M1 CSV inside one HistData zip, without unpacking it to disk. Keeps the file's row order."""
    with zipfile.ZipFile(path) as zf:
        csvs = [n for n in zf.namelist() if n.upper().endswith(".CSV")]
        if len(csvs) != 1:
            raise ValueError(f"{path.name}: expected one CSV inside, found {csvs}")
        with zf.open(csvs[0]) as f:
            df = pd.read_csv(f, sep=";", header=None, names=COLUMNS, dtype={"ts_hd": str})
    if df.isna().any().any():
        raise ValueError(f"{path.name}: empty fields or rows that do not have 6 ';'-separated columns")
    df["ts_hd"] = pd.to_datetime(df["ts_hd"], format="%Y%m%d %H%M%S")
    df["source_file"] = path.name
    return df


def load_all(raw_dir, years):
    """Read every year's zip and stack them in year order. Raises if a year is missing."""
    frames = []
    for year in years:
        matches = sorted(raw_dir.glob(f"*XAUUSD_M1*{year}*.zip"))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected one zip for {year} in {raw_dir}, found {[m.name for m in matches]}")
        df = read_zip(matches[0])
        log.info("%s: %d rows", matches[0].name, len(df))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["file_row"] = range(len(out))  # original order, so out-of-order rows can still be found later
    return out


def run(cfg):
    """CLI `load`: write data/interim/minutes_raw.parquet and reports/tables/coverage_minutes.csv."""
    from volsize.data.coverage import raw_coverage_by_month

    paths = cfg["paths"]
    bars = load_all(paths["raw_histdata"], cfg["years"])
    paths["interim"].mkdir(parents=True, exist_ok=True)
    out_path = paths["interim"] / "minutes_raw.parquet"
    bars.to_parquet(out_path, index=False)
    log.info("wrote %s (%d rows)", out_path, len(bars))

    table = raw_coverage_by_month(bars)
    paths["tables"].mkdir(parents=True, exist_ok=True)
    table.to_csv(paths["tables"] / "coverage_minutes.csv", index=False)
    log.info("wrote coverage_minutes.csv (%d months)", len(table))
    return 0
