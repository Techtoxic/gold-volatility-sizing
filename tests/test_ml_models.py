"""Phase 4 tests: LightGBM split and search, LSTM inputs and scaling fitted on training rows only (brief 5.3)."""

import numpy as np
import pandas as pd
import pytest

from volsize.features.build import FEATURES
from volsize.models.lgbm import LGBM, random_configs, split_for_early_stopping
from volsize.models.lstm import LSTMModel, sequence_table

CFG = {"seed": 42, "models": {
    "lgbm": {"early_stopping_share": 0.2},
    "lstm": {"sequence_hours": 6, "batch_size": 32, "max_epochs": 2, "patience": 1, "early_stopping_share": 0.2,
             "n_seeds": 1}}}


def synthetic(n=600, seed=0):
    """Small hourly table and matching feature rows (decision hour h, target h+1)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2021-01-04 00:00", periods=n, freq="h", tz="UTC")
    rv = np.exp(rng.normal(-6.5, 0.4, n))
    close = 1800 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    hourly = pd.DataFrame({"rv": rv, "rv2": rv ** 2, "high": close * (1 + rv), "low": close * (1 - rv),
                           "close": close, "valid": True}, index=idx)
    rows = pd.DataFrame(rng.normal(size=(n - 1, len(FEATURES))), columns=FEATURES, index=idx[:-1])
    rows["ny_hour_next"] = idx[1:].tz_convert("America/New_York").hour
    rows["utc_hour_next"] = idx[1:].hour
    rows["ny_weekday_next"] = idx[1:].tz_convert("America/New_York").day_of_week
    for c in ["nfp_next", "cpi_next", "fomc_next", "event_in_h"]:
        rows[c] = 0
    rows["target_hour"] = idx[1:]
    rows["y"] = np.log(rv[1:])
    rows["rv2_target"] = rv[1:] ** 2
    return hourly, rows


def test_early_stopping_split_is_time_ordered():
    _, rows = synthetic()
    shuffled = rows.sample(frac=1, random_state=0)
    fit, hold = split_for_early_stopping(shuffled, 0.2)
    assert len(hold) == round(0.2 * len(rows))
    assert fit["target_hour"].max() < hold["target_hour"].min()        # holdout is the latest 20%


def test_random_configs_are_distinct_and_repeatable():
    space = {"a": [1, 2, 3], "b": [0.1, 0.2], "c": [5, 6]}
    one, two = random_configs(space, 10, 42), random_configs(space, 10, 42)
    assert one == two
    assert len({tuple(c.values()) for c in one}) == 10


def test_lgbm_learns_a_simple_signal_and_smears_from_the_holdout():
    _, rows = synthetic(n=2000)
    rows["y"] = -6.5 + 0.5 * rows["ln_rv_h"] + np.random.default_rng(1).normal(0, 0.1, len(rows))
    model = LGBM({"num_leaves": 7, "learning_rate": 0.1, "min_data_in_leaf": 20, "feature_fraction": 1.0,
                  "bagging_fraction": 1.0, "lambda_l2": 0.0}, CFG, n_threads=1)
    train = rows.iloc[:1500].copy()
    fitted = model.fit(train)
    pred = model.predict(fitted, rows.iloc[1500:])
    assert np.corrcoef(pred["log"], rows["y"].iloc[1500:])[0, 1] > 0.9
    assert fitted["smear"] == pytest.approx(np.exp(2 * 0.1 ** 2), rel=0.1)     # residual sd about 0.1
    assert np.allclose(pred["h"], np.exp(2 * pred["log"]) * fitted["smear"])


def test_lstm_sequence_uses_only_hours_up_to_h():
    hourly, rows = synthetic()
    model = LSTMModel(hourly, CFG, hidden=4)
    seq_scaler, head_scaler, _ = model.scalers(rows.iloc[:300])
    xs, _, ok = model.arrays(rows.iloc[300:301], seq_scaler, head_scaler)
    h = rows.index[300]
    expected = (np.log(hourly["rv"]).loc[:h].iloc[-6:] - seq_scaler["mean"]["ln_rv"]) / seq_scaler["std"]["ln_rv"]
    assert ok.all() and np.allclose(xs[0, :, 0], expected.to_numpy(), atol=1e-5)   # last 6 hours ending at h


def test_lstm_scaling_is_fitted_on_training_rows_only():
    hourly, rows = synthetic()
    train = rows.iloc[:400].copy()
    train.attrs["month_start"] = rows["target_hour"].iloc[400]
    fitted = LSTMModel(hourly, CFG, hidden=4).fit(train)

    # Make every hour after the fitting part enormous: holdout, test and later hours.
    fit_end = train.index[int(round(len(train) * 0.8)) - 1]
    changed_hourly = hourly.copy()
    changed_hourly.loc[changed_hourly.index > fit_end, ["rv", "rv2"]] *= 1000
    changed_rows = rows.copy()
    changed_rows.loc[changed_rows.index > fit_end, ["y", "hours_since_open_next", "hours_to_next_event"]] *= 1000
    train2 = changed_rows.iloc[:400].copy()
    train2.attrs["month_start"] = train.attrs["month_start"]
    refitted = LSTMModel(changed_hourly, CFG, hidden=4).fit(train2)

    for a, b in zip(fitted["scalers"], refitted["scalers"]):
        pd.testing.assert_series_equal(a["mean"], b["mean"])
        pd.testing.assert_series_equal(a["std"], b["std"])
    assert fitted["y_scaler"] == refitted["y_scaler"]


def test_lstm_drops_hours_without_a_full_sequence():
    hourly, rows = synthetic()
    hourly.loc[hourly.index[:3], "valid"] = False
    model = LSTMModel(hourly, CFG, hidden=4)
    assert len(sequence_table(hourly)) == len(hourly) - 3
    pos = model.positions(rows.iloc[:10])
    assert (pos[:8] == -1).all() and (pos[8:] >= 0).all()      # needs 6 valid hours ending at h


def test_lstm_smearing_is_in_log_rv_units():
    """Shifting the training target by a constant c must shift the log forecast by c, leave the smearing factor
    unchanged and multiply the variance forecast by exp(2c). This holds only if the standardised predictions are
    turned back into ln RV before the holdout residuals are taken."""
    hourly, rows = synthetic()
    train = rows.iloc[:400].copy()
    train.attrs["month_start"] = rows["target_hour"].iloc[400]
    test = rows.iloc[400:450]
    model = LSTMModel(hourly, CFG, hidden=4)
    fitted = model.fit(train)
    base = model.predict(fitted, test)

    c = 3.0
    shifted = train.copy()
    shifted["y"] += c
    model2 = LSTMModel(hourly, CFG, hidden=4)
    fitted2 = model2.fit(shifted)
    moved = model2.predict(fitted2, test)

    assert fitted2["smear"] == pytest.approx(fitted["smear"], rel=1e-5)
    assert fitted["smear"] > 1                                    # residuals in ln RV units give a real correction
    assert np.allclose(moved["log"], base["log"] + c, atol=1e-4)
    assert np.allclose(moved["h"], base["h"] * np.exp(2 * c), rtol=1e-3)


def test_app_model_tie_rule():
    from volsize.evaluation.tune import choose_app_model

    qlike = pd.Series({"har": 0.20, "harx": 0.15, "lgbm": 0.14, "lstm": 0.16})
    dm = pd.DataFrame({"model": ["lgbm", "lstm"], "benchmark": ["harx", "harx"], "p_one_sided": [0.20, 0.01]})
    assert choose_app_model(qlike, dm)["app_model"] == "harx"        # best ML (lgbm) not clearly better
    dm.loc[0, "p_one_sided"] = 0.05
    out = choose_app_model(qlike, dm)
    assert out["app_model"] == "lgbm" and out["best_ml_model"] == "lgbm"


def test_final_yaml_builds_the_frozen_models():
    """configs/final.yaml must rebuild the models with the code's feature and input lists."""
    from volsize.config import PROJECT_ROOT
    from volsize.evaluation.tune import load_final

    if not (PROJECT_ROOT / "configs" / "final.yaml").exists():
        pytest.skip("final.yaml not written yet")
    final = load_final()
    model = LGBM.from_final(final)
    assert model.params["bagging_freq"] == 1 and model.params["deterministic"] is True
    assert final["lgbm"]["refit_on_full_window_at_best_iteration"] is False
    hourly, _ = synthetic()
    lstm = LSTMModel.from_final(hourly, final)
    assert lstm.seq_len == 48 and lstm.n_seeds == 3 and lstm.hidden == final["lstm"]["hidden_size"]
    broken = {**final, "features": final["features"][:-4]}
    with pytest.raises(ValueError):
        LGBM.from_final(broken)
