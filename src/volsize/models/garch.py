"""GARCH(1,1) baseline with Student-t errors (brief 6.2; Bollerslev 1986), using the `arch` package.

Steps for each walk-forward month M:
1. Hourly log returns x 100: r_t = 100 * ln(P_t / P_prev), P_prev = close of the previous scheduled hour.
   Consecutive valid hours are treated as consecutive; the daily break and weekends are skipped (documented
   choice from the brief), so the first hour after a break carries the gap.
2. Remove the daily pattern: divide each return by the New York-hour volatility profile, the root-mean-square
   return of that New York hour on the training data (returns before M).
3. Fit GARCH(1,1), zero mean, Student-t errors, on the training returns.
4. Keep the parameters fixed and run the recursion sigma2_{t+1} = omega + alpha * x_t^2 + beta * sigma2_t hour by
   hour through month M (each step uses only returns up to t).
5. Forecast variance for hour h+1 = sigma2 for the next return x profile(New York hour of h+1)^2 / 100^2.
"""

import numpy as np
import pandas as pd
from arch import arch_model

from volsize.data.clock import NEW_YORK


def hourly_returns(hourly):
    """Percent log returns between consecutive hours that have a close, with each return's New York hour.

    Brief 6.2: consecutive valid hours are treated as consecutive, so a missing hour, the daily break or a weekend
    is skipped and the next return spans the gap."""
    close = hourly["close"].dropna()
    ret = 100 * np.log(close / close.shift(1))
    ret = ret.dropna()
    return pd.DataFrame({"ret": ret, "ny_hour": ret.index.tz_convert(NEW_YORK).hour})


class GARCH:
    name = "garch"

    def __init__(self, hourly, cfg):
        self.returns = hourly_returns(hourly)
        self.dist = cfg["models"]["garch"]["distribution"]

    def fit(self, train):
        """Fit on returns strictly before the first target hour of the month being predicted."""
        cutoff = train.attrs["month_start"]
        r = self.returns[self.returns.index < cutoff]
        profile = np.sqrt((r["ret"] ** 2).groupby(r["ny_hour"]).mean())
        x = r["ret"] / r["ny_hour"].map(profile)
        model = arch_model(x.to_numpy(), mean="Zero", vol="GARCH", p=1, q=1, dist=self.dist, rescale=False)
        res = model.fit(disp="off")
        p = res.params
        return {"omega": p["omega"], "alpha": p["alpha[1]"], "beta": p["beta[1]"], "profile": profile,
                "init_var": float(np.var(x)), "cutoff": cutoff}

    def predict(self, fitted, rows):
        """Run the recursion over all returns up to the month's end with fixed parameters."""
        month_end = rows["target_hour"].max()
        r = self.returns[self.returns.index < month_end]
        x = (r["ret"] / r["ny_hour"].map(fitted["profile"])).to_numpy()
        sigma2_next = np.empty(len(x))   # sigma2_next[i] = variance forecast for the return after return i
        s2 = fitted["init_var"]
        for i in range(len(x)):
            s2 = fitted["omega"] + fitted["alpha"] * x[i] ** 2 + fitted["beta"] * s2
            sigma2_next[i] = s2
        forecast_after = pd.Series(sigma2_next, index=r.index)

        # For decision hour h: the forecast made after the last return at or before h.
        pos = forecast_after.index.searchsorted(rows.index, side="right") - 1
        valid = pos >= 0
        s2_for_row = np.full(len(rows), np.nan)
        s2_for_row[valid] = forecast_after.to_numpy()[pos[valid]]
        target_ny_hour = pd.DatetimeIndex(rows["target_hour"]).tz_convert(NEW_YORK).hour
        prof = pd.Series(target_ny_hour).map(fitted["profile"]).to_numpy()
        h = s2_for_row * prof ** 2 / 100 ** 2
        return pd.DataFrame({"h": h, "log": 0.5 * np.log(h)}, index=rows.index)
