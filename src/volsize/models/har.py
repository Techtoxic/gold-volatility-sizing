"""HAR and HAR-X baselines (brief 6.2; Corsi 2009, adapted to hours).

HAR: ordinary least squares of y = ln RV_{h+1} on ln RV_h, ln RV_day, ln RV_week and dummies for the New York
hour of h+1 (the daily pattern). HAR-X adds the scheduled-news dummies for hour h+1 (NFP, CPI, FOMC), to see how
much a simple linear news effect explains. Refitted every month in the walk-forward. The variance forecast uses
Duan's smearing factor from the in-sample residuals (models/common.py).
"""

import numpy as np
import pandas as pd

from volsize.models.common import smearing_factor, variance_from_log

# New York hours that can be a target hour: every hour except 17:00 (daily break) and 18:00 (never a target,
# lead decision). Hour 0 is the baseline, so it has no dummy.
NY_HOURS = [h for h in range(24) if h not in (17, 18)]
HAR_COLUMNS = ["ln_rv_h", "ln_rv_day", "ln_rv_week"]
NEWS_COLUMNS = ["nfp_next", "cpi_next", "fomc_next"]


def design_matrix(rows, with_news):
    """Constant, HAR terms, New York hour dummies (hour 0 left out) and optionally the news dummies."""
    parts = [np.ones((len(rows), 1)), rows[HAR_COLUMNS].to_numpy()]
    hours = rows["ny_hour_next"].to_numpy()
    parts.append(np.column_stack([(hours == h).astype(float) for h in NY_HOURS[1:]]))
    if with_news:
        parts.append(rows[NEWS_COLUMNS].to_numpy(dtype=float))
    return np.hstack(parts)


class HAR:
    def __init__(self, with_news=False):
        self.with_news = with_news
        self.name = "harx" if with_news else "har"

    def fit(self, train):
        x = design_matrix(train, self.with_news)
        beta, *_ = np.linalg.lstsq(x, train["y"].to_numpy(), rcond=None)
        residuals = train["y"].to_numpy() - x @ beta
        return {"beta": beta, "smear": smearing_factor(residuals)}

    def predict(self, fitted, rows):
        mu = design_matrix(rows, self.with_news) @ fitted["beta"]
        return pd.DataFrame({"h": variance_from_log(mu, fitted["smear"]), "log": mu}, index=rows.index)
