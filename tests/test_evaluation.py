"""Phase 3 tests: QLIKE, Diebold-Mariano (against a hand-worked example) and Holm."""

import numpy as np
import pytest
from scipy import stats

from volsize.evaluation.dm_test import diebold_mariano, holm, newey_west_variance
from volsize.evaluation.metrics import qlike_per_hour, score


def test_qlike_is_zero_for_a_perfect_forecast_and_asymmetric():
    assert qlike_per_hour([2.0], [2.0])[0] == pytest.approx(0.0)
    under = qlike_per_hour([2.0], [1.0])[0]     # forecast half the truth: 2 - ln 2 - 1 = 0.3069
    over = qlike_per_hour([2.0], [4.0])[0]      # forecast double the truth: 0.5 - ln 0.5 - 1 = 0.1931
    assert under == pytest.approx(2 - np.log(2) - 1)
    assert over == pytest.approx(0.5 + np.log(2) - 1)
    assert under > over                          # under-forecasting is punished more


def test_score_rmse_and_mae():
    s = score(y=[0.0, 0.0], rv2=[1.0, 1.0], h_var=[1.0, 1.0], log_forecast=[1.0, -3.0])
    assert s["rmse_ln_rv"] == pytest.approx(np.sqrt(5.0)) and s["mae_ln_rv"] == pytest.approx(2.0)


def test_diebold_mariano_hand_worked_example():
    # Hand-worked with 1 lag: d = [1, -1, 2, 0, 3], T = 5, mean 1, deviations [0, -2, 1, -1, 2].
    # gamma_0 = (0 + 4 + 1 + 1 + 4) / 5 = 2; gamma_1 = (-2*0 + 1*-2 + -1*1 + 2*-1) / 5 = -1.
    # NW variance = 2 + 2 * (1 - 1/2) * (-1) = 1; DM = 1 / sqrt(1 / 5) = 2.2361.
    # HLN (h = 1): sqrt((5 + 1 - 2) / 5) = 0.8944, so DM* = 2.0; p = 1 - t_4.cdf(2.0) = 0.0581.
    loss_model = np.zeros(5)
    loss_benchmark = np.array([1.0, -1.0, 2.0, 0.0, 3.0])
    assert newey_west_variance(loss_benchmark, lags=1) == pytest.approx(1.0)
    out = diebold_mariano(loss_benchmark, loss_model, lags=1)
    assert out["dm_stat"] == pytest.approx(2.0)
    assert out["p_one_sided"] == pytest.approx(1 - stats.t.cdf(2.0, df=4))
    assert out["p_one_sided"] == pytest.approx(0.0581, abs=1e-4)


def test_diebold_mariano_direction():
    rng = np.random.default_rng(0)
    worse = rng.normal(1.0, 0.1, 500)
    better = worse - 0.2
    assert diebold_mariano(worse, better)["p_one_sided"] < 0.01    # model better than benchmark
    assert diebold_mariano(better, worse)["p_one_sided"] > 0.99    # model worse


def test_holm():
    adjusted = holm([0.01, 0.04])
    assert adjusted.tolist() == pytest.approx([0.02, 0.04])        # 2 x 0.01; then max(0.02, 1 x 0.04)
    assert holm([0.03, 0.02]).tolist() == pytest.approx([0.04, 0.04])
