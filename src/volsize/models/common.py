"""Shared helpers for models.

From a log forecast to a variance forecast (brief 6.4, replaced by lead decision 4): a model that predicts
mu = E[ln RV_{h+1}] cannot just use exp(2 mu) as the variance, because exp of an average log is smaller than the
average of exp (Jensen's inequality): the forecast would be too low on average. Duan's smearing estimate fixes it
without assuming normal residuals:

    h_var = exp(2 mu) * mean(exp(2 e)),   e = residuals ln RV - mu

HAR and HAR-X use their in-sample OLS residuals; LightGBM and the LSTM (Phase 4) use residuals on their
early-stopping holdout.
"""

import numpy as np


def smearing_factor(residuals):
    """Duan's smearing factor mean(exp(2 e)) for log-RV residuals e."""
    return float(np.mean(np.exp(2 * np.asarray(residuals, dtype=float))))


def variance_from_log(mu, factor):
    """Variance forecast exp(2 mu) * smearing factor."""
    return np.exp(2 * np.asarray(mu, dtype=float)) * factor
