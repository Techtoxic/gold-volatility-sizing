"""Future-perturbation test (brief section 5.3): proof that no feature looks into the future.

How: pick random decision times T (the end of a decision hour h). Replace every price at or after T with random
noise, rebuild all features, and check that every feature of every row with decision hour <= h is exactly the
same. If any feature used data from after T, it would change.

The test also checks it has teeth: the target of row h (RV of hour h+1, which lies after T) must change.
"""

import numpy as np
import pandas as pd

from volsize.features.build import FEATURES, build_feature_table


def perturb_after(bars, t_utc, rng):
    """Copy of `bars` with all prices from time `t_utc` on replaced by a random walk (timestamps unchanged)."""
    out = bars.copy()
    after = out["ts_utc"] >= t_utc
    n = int(after.sum())
    start = out.loc[~after, "close"].iloc[-1] if (~after).any() else 1000.0
    close = start * np.exp(np.cumsum(rng.normal(0, 0.002, n)))
    open_ = np.concatenate([[start], close[:-1]])
    wiggle = np.abs(rng.normal(0, 0.001, n))
    out.loc[after, "open"] = open_
    out.loc[after, "close"] = close
    out.loc[after, "high"] = np.maximum(open_, close) * (1 + wiggle)
    out.loc[after, "low"] = np.minimum(open_, close) * (1 - wiggle)
    return out


def future_perturbation_check(bars, events, cfg, n_times=20, seed=0):
    """Run the test on `bars` (clean minute bars). Returns one result row per decision time."""
    rng = np.random.default_rng(seed)
    _, base, _ = build_feature_table(bars, events, cfg)
    picks = np.sort(rng.choice(base.index[:-1], size=n_times, replace=False))
    results = []
    for h in picks:
        t_end = h + pd.Timedelta(hours=1)
        _, new, _ = build_feature_table(perturb_after(bars, t_end, rng), events, cfg)
        old_rows = base.loc[:h]
        new_rows = new.loc[:h]
        same_rows = old_rows.index.equals(new_rows.index)
        diff = (old_rows[FEATURES] - new_rows.reindex(old_rows.index)[FEATURES]).abs().to_numpy()
        max_diff = float(np.nanmax(diff)) if diff.size else 0.0
        target_changed = not np.isclose(base.loc[h, "y"], new.loc[h, "y"]) if h in new.index else True
        results.append({
            "decision_hour_utc": h, "perturbed_from_utc": t_end, "rows_compared": len(old_rows),
            "same_rows": same_rows, "max_abs_feature_diff": max_diff, "target_h_plus_1_changed": target_changed,
            "passed": bool(same_rows and max_diff == 0.0 and target_changed),
        })
    return pd.DataFrame(results)
