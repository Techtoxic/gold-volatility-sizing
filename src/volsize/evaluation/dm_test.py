"""Diebold-Mariano test with the Harvey-Leybourne-Newbold correction, and Holm's p-value adjustment (brief 7.2).

Question answered: is a model's QLIKE loss lower than HAR's on average, by more than chance would explain?

Steps, for loss differentials d_t = L_HAR,t - L_model,t (positive when the model did better at hour t):
1. d_bar = mean of d_t.
2. Long-run variance of d_t with Newey-West (Bartlett weights 1 - l/(L+1), L = 24 lags), because hourly losses
   are correlated over time: gamma_0 + 2 * sum_{l=1..L} w_l * gamma_l, with gamma_l = (1/T) sum (d_t - d_bar)(d_{t-l} - d_bar).
3. DM = d_bar / sqrt(long-run variance / T).
4. HLN small-sample correction for a 1-step-ahead forecast (h = 1): DM* = DM * sqrt((T + 1 - 2h + h(h-1)/T) / T).
5. One-sided p-value (H1: the model is better) from Student's t with T - 1 degrees of freedom: p = 1 - F(DM*).
"""

import numpy as np
from scipy import stats


def newey_west_variance(d, lags):
    """Newey-West (Bartlett) long-run variance of the series d."""
    d = np.asarray(d, dtype=float)
    t = len(d)
    dev = d - d.mean()
    lrv = np.dot(dev, dev) / t
    for lag in range(1, min(lags, t - 1) + 1):
        gamma = np.dot(dev[lag:], dev[:-lag]) / t
        lrv += 2 * (1 - lag / (lags + 1)) * gamma
    return lrv


def diebold_mariano(loss_benchmark, loss_model, lags=24, horizon=1):
    """One-sided DM test that the model's loss is lower than the benchmark's. Returns a dict."""
    d = np.asarray(loss_benchmark, dtype=float) - np.asarray(loss_model, dtype=float)
    t = len(d)
    lrv = newey_west_variance(d, lags)
    dm = d.mean() / np.sqrt(lrv / t)
    hln = np.sqrt((t + 1 - 2 * horizon + horizon * (horizon - 1) / t) / t)
    dm_star = dm * hln
    p = 1 - stats.t.cdf(dm_star, df=t - 1)
    return {"hours": t, "mean_loss_diff": float(d.mean()), "dm_stat": float(dm_star), "p_one_sided": float(p)}


def holm(p_values):
    """Holm's step-down adjustment. Returns adjusted p-values in the original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted
