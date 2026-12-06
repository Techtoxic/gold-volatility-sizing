"""Test-year lock (brief section 7.4): the only way scripts should pick rows by period.

Why: the 2024 test year must stay unseen until the single final run in Phase 5. Instead of trusting everyone to
remember, every period selection goes through `select_period`, which refuses to hand out test-year rows unless it
is called from the final-test module.

Rows are matched on a UTC timestamp column (or the index). Pass the column that says *when the row's target
happens*, so a row is only "in 2023" if what it predicts is in 2023.
"""

import inspect

import pandas as pd

from volsize.config import PROJECT_ROOT

# Modules allowed to read test-year rows. Only the final test, as the brief says.
ALLOWED_TEST_CALLERS = ("volsize.evaluation.final_test",)
# Lead decision 5: once the final run has written LOCK.json, these may read 2024 too (sizing simulation, app data,
# the 2025-26 extra test, which trains on 2024).
ALLOWED_AFTER_LOCK = ("volsize.evaluation.simulate", "volsize.app_data", "volsize.evaluation.extra_test",
                      "volsize.live_checks")
LOCK_PATH = PROJECT_ROOT / "reports" / "final" / "LOCK.json"

# The pre-declared 2025-26 extra test (DECISIONS.md, 2026-12-06): locked the same way until its own run.
ALLOWED_EXTRA_CALLERS = ("volsize.evaluation.extra_test",)
ALLOWED_AFTER_EXTRA_LOCK = ("volsize.evaluation.simulate", "volsize.app_data", "volsize.live", "volsize.feed_check",
                            "volsize.live_checks")
EXTRA_LOCK_PATH = PROJECT_ROOT / "reports" / "extra" / "LOCK.json"


class LockedYearError(RuntimeError):
    """Raised when code outside the final test asks for test-year rows."""


def period_bounds(cfg, period):
    """Return (start, end_exclusive) UTC timestamps for 'train', 'validation', 'development' or 'test'.

    'development' = train + validation (2019-2023), everything we may use before Phase 5.
    """
    split = cfg["split"]
    if period == "extra":
        if "extra_start" not in split:
            raise ValueError("period 'extra' needs configs/config_ext.yaml")
        return (pd.Timestamp(split["extra_start"], tz="UTC"),
                pd.Timestamp(split["extra_end"], tz="UTC") + pd.Timedelta(days=1))
    starts = {
        "train": split["train_start"],
        "validation": split["validation_start"],
        "development": split["train_start"],
        "test": split["test_start"],
    }
    ends = {
        "train": split["train_end"],
        "validation": split["validation_end"],
        "development": split["validation_end"],
        "test": split["test_end"],
    }
    if period not in starts:
        raise ValueError(f"Unknown period {period!r}; use train, validation, development or test")
    start = pd.Timestamp(starts[period], tz="UTC")
    end_exclusive = pd.Timestamp(ends[period], tz="UTC") + pd.Timedelta(days=1)
    return start, end_exclusive


def _calling_module():
    """Name of the module that called select_period (two frames up: caller -> select_period -> here)."""
    frame = inspect.stack()[2].frame
    return frame.f_globals.get("__name__", "")


def may_read_test_year(module, lock_path=None):
    """True if `module` may read the test year now."""
    lock_path = LOCK_PATH if lock_path is None else lock_path
    if module in ALLOWED_TEST_CALLERS:
        return True
    return module in ALLOWED_AFTER_LOCK and lock_path.exists()


def may_read_extra_period(module, lock_path=None):
    """True if `module` may read the 2025-26 extra-test period now."""
    lock_path = EXTRA_LOCK_PATH if lock_path is None else lock_path
    if module in ALLOWED_EXTRA_CALLERS:
        return True
    return module in ALLOWED_AFTER_EXTRA_LOCK and lock_path.exists()


def select_period(df, cfg, period, time_col=None):
    """Return the rows of `df` whose time falls in `period`. Refuses 'test' outside the final test and 'extra'
    outside the extra test (until their LOCK.json files exist)."""
    if period == "extra" and not may_read_extra_period(_calling_module()):
        raise LockedYearError("The 2025-26 extra-test period is locked until `extra-test` runs (DECISIONS.md).")
    if period == "test" and not may_read_test_year(_calling_module()):
        raise LockedYearError(
            "The 2024 test year is locked. Only volsize.evaluation.final_test may read it (brief 7.4); after "
            "the final run (LOCK.json exists) also the sizing simulation and the app data (lead decision 5)."
        )
    times = df.index if time_col is None else df[time_col]
    start, end_exclusive = period_bounds(cfg, period)
    mask = (times >= start) & (times < end_exclusive)
    return df[mask]
