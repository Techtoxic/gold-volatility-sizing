"""Phase 3 tests for the baselines and the walk-forward loop, on small synthetic data."""

import numpy as np
import pandas as pd
import pytest

from volsize.evaluation.walkforward import walk_forward
from volsize.models.common import smearing_factor, variance_from_log
from volsize.models.garch import GARCH
from volsize.models.har import HAR, NY_HOURS
from volsize.models.seasonal import seasonal_forecasts

CFG = {"models": {"garch": {"distribution": "t"}, "seasonal": {"lookback_trading_days": 20}}}


def test_smearing_factor_corrects_jensen_bias():
    # Normal residuals with sd s: mean(exp(2e)) -> exp(2 s^2).
    e = np.random.default_rng(1).normal(0, 0.5, 200_000)
    assert smearing_factor(e) == pytest.approx(np.exp(2 * 0.25), rel=0.01)
    assert variance_from_log([0.0], 1.5)[0] == pytest.approx(1.5)
    assert smearing_factor([0.0, 0.0]) == pytest.approx(1.0)   # no residual spread, no correction


def synthetic_har_rows(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    ny = np.array([NY_HOURS[i % len(NY_HOURS)] for i in range(n)])
    rows = pd.DataFrame({"ln_rv_h": rng.normal(-6.5, 0.3, n), "ln_rv_day": rng.normal(-6.5, 0.2, n),
                         "ln_rv_week": rng.normal(-6.5, 0.1, n), "ny_hour_next": ny,
                         "nfp_next": (rng.random(n) < 0.02).astype(int), "cpi_next": 0, "fomc_next": 0})
    rows["y"] = (-1.0 + 0.4 * rows["ln_rv_h"] + 0.3 * rows["ln_rv_day"] + 0.15 * rows["ln_rv_week"]
                 + 0.1 * (ny == 8) + 1.0 * rows["nfp_next"] + rng.normal(0, 0.2, n))
    return rows


def test_har_recovers_known_coefficients_and_harx_finds_news():
    rows = synthetic_har_rows()
    har = HAR(with_news=False).fit(rows)
    assert har["beta"][1:4] == pytest.approx([0.4, 0.3, 0.15], abs=0.05)
    assert har["smear"] > 1                                       # residual spread from omitted news dummy and noise
    harx = HAR(with_news=True).fit(rows)
    assert harx["beta"][-3] == pytest.approx(1.0, abs=0.1)        # NFP effect
    pred = HAR(with_news=True).predict(harx, rows.iloc[:5])
    assert np.allclose(pred["h"], np.exp(2 * pred["log"]) * harx["smear"])


def test_seasonal_uses_only_earlier_days_of_the_same_new_york_hour():
    idx = pd.date_range("2021-01-04 00:00", periods=24 * 40, freq="h", tz="UTC")
    hourly = pd.DataFrame({"rv2": np.arange(len(idx), dtype=float) + 1, "valid": True}, index=idx)
    base = seasonal_forecasts(hourly, lookback_days=20, min_valid=10)
    t = idx[24 * 30 + 5]
    changed = hourly.copy()
    changed.loc[changed.index >= t, "rv2"] *= 100                 # change hour t and everything after it
    after = seasonal_forecasts(changed, lookback_days=20, min_valid=10)
    assert base.loc[t] == after.loc[t]                             # forecast for t uses only hours before t
    same_hour_before = hourly["rv2"][(idx < t) & (idx.hour == t.hour)].iloc[-20:]
    assert base.loc[t] == pytest.approx(same_hour_before.mean())
    assert np.isnan(base.iloc[24 * 9])                             # only 9 earlier days: fewer than 10 valid


def test_seasonal_skips_invalid_days_and_needs_min_valid():
    idx = pd.date_range("2021-01-04 00:00", periods=24 * 25, freq="h", tz="UTC")
    valid = np.ones(len(idx), bool)
    valid[idx.hour == 3] = False                                   # one NY hour never valid
    hourly = pd.DataFrame({"rv2": 1.0, "valid": valid}, index=idx)
    out = seasonal_forecasts(hourly)
    assert out[idx.hour == 3].isna().all()


def synthetic_garch_prices(n=24 * 250, seed=3, omega=0.05, alpha=0.10, beta=0.85):
    """Hourly closes whose percent returns follow a known GARCH(1,1); also returns the true variances."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04 00:00", periods=n, freq="h", tz="UTC")
    s2 = np.empty(n)
    r = np.empty(n)
    s2[0] = omega / (1 - alpha - beta)
    for t in range(n):
        if t > 0:
            s2[t] = omega + alpha * r[t - 1] ** 2 + beta * s2[t - 1]
        r[t] = np.sqrt(s2[t]) * rng.standard_normal()
    close = 1800 * np.exp(np.cumsum(r) / 100)
    return pd.DataFrame({"close": close}, index=idx), pd.Series(s2, index=idx)


def test_garch_recovers_parameters_and_tracks_true_variance():
    hourly, true_s2 = synthetic_garch_prices()
    model = GARCH(hourly, CFG)
    idx = hourly.index
    rows = pd.DataFrame({"target_hour": idx[1:]}, index=idx[:-1])
    cut = int(len(idx) * 0.7)
    train = rows.iloc[:0].copy()
    train.attrs["month_start"] = idx[cut]
    fitted = model.fit(train)
    assert 0.03 < fitted["alpha"] < 0.2 and 0.7 < fitted["beta"] < 0.95
    later = rows.iloc[cut:]
    pred = model.predict(fitted, later)["h"] * 100 ** 2        # back to percent^2
    corr = np.corrcoef(pred, true_s2.reindex(later["target_hour"]).to_numpy())[0, 1]
    assert corr > 0.7                                          # out-of-sample forecasts follow the true variance


def test_garch_uses_no_returns_after_the_decision_hour():
    hourly, _ = synthetic_garch_prices(n=24 * 120)
    idx = hourly.index
    rows = pd.DataFrame({"target_hour": idx[1:]}, index=idx[:-1])
    train = rows.iloc[:0].copy()
    train.attrs["month_start"] = idx[24 * 90]
    model = GARCH(hourly, CFG)
    fitted = model.fit(train)
    wide = rows.iloc[24 * 90: 24 * 119]
    h = wide.index[100]
    shocked = hourly.copy()
    shocked.loc[shocked.index > h, "close"] *= 1.05            # a 5% jump right after the decision hour
    a = model.predict(fitted, wide)
    b = GARCH(shocked, CFG).predict(fitted, wide)              # same fitted parameters, changed future
    assert (a.loc[:h, "h"] == b.loc[:h, "h"]).all()           # nothing up to h changes
    assert b.loc[wide.index[101], "h"] > a.loc[wide.index[101], "h"]   # the next forecast sees the jump


class RecordingModel:
    """Fake model that records the latest target hour it was trained on."""
    name = "rec"

    def __init__(self):
        self.seen = []

    def fit(self, train):
        self.seen.append((train.attrs["month_start"], train["target_hour"].max()))
        return None

    def predict(self, fitted, rows):
        return pd.DataFrame({"h": 1.0, "log": 0.0}, index=rows.index)


def test_walk_forward_trains_only_on_rows_before_the_month():
    target = pd.date_range("2021-11-01", "2022-03-31 23:00", freq="h", tz="UTC")
    rows = pd.DataFrame({"target_hour": target}, index=target - pd.Timedelta(hours=1))
    model = RecordingModel()
    pred = walk_forward(model, rows, ["2022-01", "2022-02", "2022-03"])
    for start, last_train in model.seen:
        assert last_train < start
        assert last_train == start - pd.Timedelta(hours=1)        # expanding: everything up to the month
    assert len(pred) == int((rows["target_hour"] >= pd.Timestamp("2022-01-01", tz="UTC")).sum())
    assert list(pred.columns) == ["h_rec", "log_rec"]
