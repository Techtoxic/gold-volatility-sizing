"""Forecast accuracy measures (brief section 7.1).

QLIKE (primary, Patton 2011): L = RV^2 / h - ln(RV^2 / h) - 1 for each hour, averaged. Zero for a perfect
forecast; it punishes forecasting too little volatility more than forecasting too much, which suits a risk tool.
It is robust to the noise in RV as a measure of true variance, which is why it is the main metric.

RMSE and MAE of ln RV compare a log forecast with y = ln RV_{h+1}. For models that forecast ln RV directly (HAR,
HAR-X, later the ML models) the log forecast is their mean mu; for models that forecast variance (seasonal, GARCH)
it is 0.5 * ln(h). These are secondary measures.
"""

import numpy as np
import pandas as pd


def qlike_per_hour(rv2, h_var):
    """QLIKE loss for each hour (arrays of realised variance and forecast variance, both > 0)."""
    ratio = np.asarray(rv2, dtype=float) / np.asarray(h_var, dtype=float)
    return ratio - np.log(ratio) - 1.0


def score(y, rv2, h_var, log_forecast):
    """Mean QLIKE, RMSE and MAE of ln RV, and the number of hours."""
    err = np.asarray(log_forecast, dtype=float) - np.asarray(y, dtype=float)
    return {
        "hours": int(len(err)),
        "qlike": float(np.mean(qlike_per_hour(rv2, h_var))),
        "rmse_ln_rv": float(np.sqrt(np.mean(err ** 2))),
        "mae_ln_rv": float(np.mean(np.abs(err))),
    }


def score_by_subset(frame, model):
    """Scores overall, on ordinary hours and on news hours (a scheduled release inside the target hour).

    `frame` has columns y, rv2_target, is_news, and for the model: h_<model>, log_<model>.
    """
    rows = []
    subsets = {"all": np.ones(len(frame), dtype=bool), "ordinary": ~frame["is_news"].to_numpy(),
               "news": frame["is_news"].to_numpy()}
    for name, mask in subsets.items():
        sub = frame[mask]
        if len(sub) == 0:
            continue
        s = score(sub["y"], sub["rv2_target"], sub[f"h_{model}"], sub[f"log_{model}"])
        rows.append({"model": model, "hours_subset": name, **s})
    return pd.DataFrame(rows)
