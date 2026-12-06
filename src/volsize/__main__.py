"""Command-line entry point: `python -m volsize <command>`.

Each command is one step of the pipeline (brief section 3). Commands that belong to later phases are listed so the
whole pipeline is visible, but they stop with a clear message until their phase is built.
"""

import argparse
import importlib
import importlib.metadata
import logging
import os
import platform
import sys
import zipfile

from volsize.config import load_config

log = logging.getLogger("volsize")

LIBRARIES = [
    "pandas", "numpy", "scipy", "statsmodels", "arch", "scikit-learn", "lightgbm", "torch",
    "pyarrow", "pyyaml", "matplotlib", "streamlit", "pytest",
]

# command name -> module whose run(cfg) does the work
BUILT_COMMANDS = {
    "load": "volsize.data.load_histdata",
    "calendar": "volsize.data.calendar",
    "clock-check": "volsize.data.clock",   # extra step, not in the brief's list (brief 4.2; see DECISIONS.md)
    "clean": "volsize.data.clean",
    "bad-print-check": "volsize.data.bad_print_check",   # extra diagnostic requested by the lead
    "features": "volsize.features.build",
    "baselines": "volsize.evaluation.walkforward",
    "tune": "volsize.evaluation.tune",
    "final-test": "volsize.evaluation.final_test",
    "simulate": "volsize.evaluation.simulate",
    "posthoc": "volsize.evaluation.posthoc",   # post-hoc description of the 2024 test (lead request)
    "extra-test": "volsize.evaluation.extra_test",   # pre-declared 2025-26 test (DECISIONS.md, 2026-12-06)
    "feed-check": "volsize.feed_check",   # MT5 clock and feed check before live mode (lead request)
    "live": "volsize.live",   # live mode: hourly forecasts from the read-only MT5 feed (lead request)
    "live-checks": "volsize.live_checks",
    "build-app-data": "volsize.app_data",   # Phase 6: precomputed data for the Streamlit app   # HAR-X live refit, MT5 calibration, news-hour diagnostic
}

# command name -> phase that builds it (brief section 10)
LATER_COMMANDS = {
    "report": 7,
}


def find_histdata_zips(raw_dir):
    """Return {year: zip path} for every HistData XAUUSD M1 zip in `raw_dir`.

    The year is read from the CSV name inside the zip (e.g. DAT_ASCII_XAUUSD_M1_2019.csv), so the zip's own file
    name does not matter. Zips that do not contain one XAUUSD M1 CSV are reported under the key 'unrecognised'.
    """
    found = {}
    unrecognised = []
    for path in sorted(raw_dir.glob("*.zip")):
        try:
            with zipfile.ZipFile(path) as zf:
                csvs = [n for n in zf.namelist() if n.upper().endswith(".CSV") and "XAUUSD_M1" in n.upper()]
        except zipfile.BadZipFile:
            csvs = []
        if len(csvs) == 1:
            year_part = csvs[0].rsplit("_", 1)[-1].split(".")[0]  # "2019" or "201901" for monthly files
            found.setdefault(year_part, []).append(path)
        else:
            unrecognised.append(path)
    if unrecognised:
        found["unrecognised"] = unrecognised
    return found


def setup_check(cfg):
    """Print the Python version, every library version and which raw data files exist. Returns 0 if all is well."""
    ok = True
    print(f"Python {platform.python_version()} ({sys.executable})")
    if sys.version_info[:2] != (3, 11):
        print("  WARNING: the brief asks for Python 3.11")

    print("\nLibraries:")
    for name in LIBRARIES:
        try:
            print(f"  {name:<13} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            print(f"  {name:<13} MISSING")
            ok = False

    paths = cfg["paths"]
    print(f"\nHistData zips in {paths['raw_histdata']}:")
    paths["raw_histdata"].mkdir(parents=True, exist_ok=True)
    zips = find_histdata_zips(paths["raw_histdata"])
    for year in cfg["years"]:
        files = zips.get(str(year), [])
        status = ", ".join(p.name for p in files) if files else "not found"
        print(f"  {year}: {status}")
    for key, files in zips.items():
        if key not in {str(y) for y in cfg["years"]}:
            print(f"  other ({key}): {', '.join(p.name for p in files)}")

    print(f"\nCalendar files in {paths['raw_calendar']}:")
    paths["raw_calendar"].mkdir(parents=True, exist_ok=True)
    cal_files = sorted(p.name for p in paths["raw_calendar"].iterdir() if p.is_file())
    print("  " + (", ".join(cal_files) if cal_files else "none yet"))

    key_env = cfg["events"]["fred_api_key_env"]
    print(f"\nFRED API key ({key_env}): {'set' if os.environ.get(key_env) else 'not set'}")

    print("\nsetup-check:", "OK" if ok else "PROBLEMS FOUND (see above)")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m volsize", description=__doc__)
    parser.add_argument("--config", default=None,
                        help="settings file (default configs/config.yaml; configs/config_ext.yaml = 2019-2026 "
                             "pipeline for the 2025-26 extra test, written to separate folders)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup-check", help="report Python, library versions and raw data files found")
    for name, module in BUILT_COMMANDS.items():
        p = sub.add_parser(name, help=f"run {module}")
        if name == "bad-print-check":
            p.add_argument("--spike-multiple", type=float, default=None)
            p.add_argument("--reversal-share", type=float, default=None)
            p.add_argument("--min-abs-return", type=float, default=None)
        if name in ("clean", "features", "baselines"):
            p.add_argument("--bad-print-rule", default=None, help="none | brief_8x | strict_sensitivity")
        if name == "final-test":
            p.add_argument("--confirm-single-run", action="store_true")
            p.add_argument("--rerun-after-failure", default=None, metavar="REASON")
            p.add_argument("--perturbation-check", action="store_true",
                           help="future-perturbation test on the 2024 final-test path (reads, never re-scores)")
        if name == "extra-test":
            p.add_argument("--confirm-single-run", action="store_true")
            p.add_argument("--stage", choices=["fast", "lstm"], default=None)
            p.add_argument("--preliminary-tables", action="store_true",
                           help="write DM and sizing tables from the finished fast stage (no model runs)")
        if name == "live":
            p.add_argument("--replay-at", default=None,
                           help="one forecast as if the clock read this UTC time (historical MT5 bars)")
            p.add_argument("--cycles", type=int, default=None, help="stop after this many cycles (testing)")
            p.add_argument("--news-until", default=None, help="list scheduled news hours up to this date (demo)")
        if name in ("final-test", "simulate"):
            p.add_argument("--dry-run", action="store_true", help="run on December 2023 to check the code")
        if name == "tune":
            p.add_argument("--model", default="compare", help="lgbm | lstm | compare | check-final")
            p.add_argument("--hidden", type=int, default=None, help="LSTM hidden size (32 or 64)")
    for name, phase in LATER_COMMANDS.items():
        sub.add_parser(name, help=f"(built in phase {phase})")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config) if args.config else load_config()

    if args.command == "setup-check":
        return setup_check(cfg)
    if args.command in BUILT_COMMANDS:
        module = importlib.import_module(BUILT_COMMANDS[args.command])
        if args.command == "bad-print-check":
            return module.run(cfg, args.spike_multiple, args.reversal_share, args.min_abs_return)
        if args.command in ("clean", "features", "baselines"):
            return module.run(cfg, args.bad_print_rule)
        if args.command == "tune":
            return module.run(cfg, args.model, args.hidden)
        if args.command == "final-test":
            return module.run(cfg, args.confirm_single_run, args.rerun_after_failure, args.dry_run,
                              args.perturbation_check)
        if args.command == "extra-test":
            return module.run(cfg, args.confirm_single_run, args.stage, args.preliminary_tables)
        if args.command == "simulate":
            return module.run(cfg, args.dry_run)
        if args.command == "live":
            return module.run(cfg, args.replay_at, args.cycles, args.news_until)
        return module.run(cfg)
    print(f"'{args.command}' is not built yet (phase {LATER_COMMANDS[args.command]}).")
    return 2


if __name__ == "__main__":
    sys.exit(main())
