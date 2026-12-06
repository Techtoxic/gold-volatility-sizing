"""Seasonal-average baseline (brief 6.2).

Forecast of RV^2 for hour h+1 = mean RV^2 of the same New York local hour over the previous 20 trading days.
"Trading days" = the previous 20 days on which that New York hour was a scheduled hour; holidays count as missing
(lead decision 2). At least 10 of the 20 must be valid, else no forecast (the row then drops out of the common
evaluation set). Nothing is fitted, so the walk-forward "fit" step does nothing.
"""

import numpy as np
import pandas as pd

from volsize.data.clock import NEW_YORK

LOOKBACK_MIN_VALID = 10


def seasonal_forecasts(hourly, lookback_days=20, min_valid=LOOKBACK_MIN_VALID):
    """Variance forecast for every scheduled hour t, from the same New York hour on earlier days only."""
    rv2_valid = hourly["rv2"].where(hourly["valid"])
    ny_hour = hourly.index.tz_convert(NEW_YORK).hour
    out = pd.Series(np.nan, index=hourly.index)
    for _, s in rv2_valid.groupby(ny_hour):
        out.loc[s.index] = s.shift(1).rolling(lookback_days, min_periods=min_valid).mean()
    return out


class Seasonal:
    name = "seasonal"

    def __init__(self, hourly, cfg):
        self.forecasts = seasonal_forecasts(hourly, cfg["models"]["seasonal"]["lookback_trading_days"])

    def fit(self, train):
        return None

    def predict(self, fitted, rows):
        h = self.forecasts.reindex(rows["target_hour"]).to_numpy()
        return pd.DataFrame({"h": h, "log": 0.5 * np.log(h)}, index=rows.index)
