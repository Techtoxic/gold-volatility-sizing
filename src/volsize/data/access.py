"""Test-year lock (brief section 7.4): the only way scripts should pick rows by period.

Why: the 2024 test year must stay unseen until the single final run in Phase 5. Instead of trusting everyone to
remember, every period selection goes through `select_period`, which refuses to hand out test-year rows unless it
is called from the final-test module.

Rows are matched on a UTC timestamp column (or the index). Pass the column that says *when the row's target
happens*, so a row is only "in 2023" if what it predicts is in 2023.
"""

import inspect

import pandas as pd

# Modules allowed to read test-year rows. Only the final test, as the brief says.
ALLOWED_TEST_CALLERS = ("volsize.evaluation.final_test",)


class LockedYearError(RuntimeError):
    """Raised when code outside the final test asks for test-year rows."""


def period_bounds(cfg, period):
    """Return (start, end_exclusive) UTC timestamps for 'train', 'validation', 'development' or 'test'.

    'development' = train + validation (2019-2023), everything we may use before Phase 5.
    """
    split = cfg["split"]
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


def select_period(df, cfg, period, time_col=None):
    """Return the rows of `df` whose time falls in `period`. Refuses 'test' outside the final test."""
    if period == "test" and _calling_module() not in ALLOWED_TEST_CALLERS:
        raise LockedYearError(
            "The 2024 test year is locked. Only volsize.evaluation.final_test may read it (brief 7.4)."
        )
    times = df.index if time_col is None else df[time_col]
    start, end_exclusive = period_bounds(cfg, period)
    mask = (times >= start) & (times < end_exclusive)
    return df[mask]
