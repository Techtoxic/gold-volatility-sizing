"""LightGBM model (brief 6.3).

Regression on y = ln RV_{h+1} (L2 loss) with the 17 features of brief 5.2; the New York hour of h+1 is a
categorical feature. In each walk-forward month the training rows (target hour before the month) are split in time
order: the first 80% fit the trees, the last 20% decide when to stop adding trees (early stopping). The model used
for the month is the one fitted on the first 80%, so the last 20% stay out-of-sample for it: Duan's smearing factor
is taken from the residuals on those rows (lead decision 4).

No scaling and no outlier limits: trees do not need them, so nothing here can be fitted on test rows.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd

from volsize.features.build import FEATURES
from volsize.models.common import smearing_factor, variance_from_log

CATEGORICAL = ["ny_hour_next"]
MAX_ROUNDS = 5000
EARLY_STOPPING_ROUNDS = 50


def split_for_early_stopping(train, share):
    """Time-ordered split: first (1 - share) of rows to fit, last `share` to stop early and to smear."""
    train = train.sort_values("target_hour")
    n_hold = int(round(len(train) * share))
    return train.iloc[:-n_hold], train.iloc[-n_hold:]


def full_params(search_params, seed, n_threads):
    """Every parameter passed to LightGBM: fixed settings plus one configuration from the search space.
    bagging_freq = 1 switches bagging on (LightGBM ignores bagging_fraction while bagging_freq is 0)."""
    return {"objective": "regression", "verbosity": -1, "seed": seed, "deterministic": True,
            "num_threads": n_threads, "bagging_freq": 1, **search_params}


class LGBM:
    name = "lgbm"

    def __init__(self, params, cfg, n_threads=4):
        """`params`: one configuration from the search space (num_leaves, learning_rate, ...)."""
        self.params = full_params(params, cfg["seed"], n_threads)
        self.share = cfg["models"]["lgbm"]["early_stopping_share"]
        self.max_rounds, self.stopping_rounds = MAX_ROUNDS, EARLY_STOPPING_ROUNDS
        self.fits = []          # one record per walk-forward month: best iteration and gain importance

    @classmethod
    def from_final(cls, final):
        """Build the model from configs/final.yaml alone (Phase 5 and the reproducibility check)."""
        f = final["lgbm"]
        if list(final["features"]) != FEATURES or list(f["categorical"]) != CATEGORICAL:
            raise ValueError("final.yaml feature list differs from the code's feature list")
        if f["refit_on_full_window_at_best_iteration"]:
            raise ValueError("this code fits on the first part of the window only")
        model = cls.__new__(cls)
        model.params = dict(f["lightgbm_params"])
        model.share = f["early_stopping_share"]
        model.max_rounds, model.stopping_rounds = f["max_rounds"], f["early_stopping_rounds"]
        model.fits = []
        return model

    def fit(self, train):
        fit_rows, hold_rows = split_for_early_stopping(train, self.share)
        d_fit = lgb.Dataset(fit_rows[FEATURES], fit_rows["y"], categorical_feature=CATEGORICAL,
                            free_raw_data=False)
        d_hold = lgb.Dataset(hold_rows[FEATURES], hold_rows["y"], reference=d_fit)
        booster = lgb.train(self.params, d_fit, num_boost_round=self.max_rounds, valid_sets=[d_hold],
                            callbacks=[lgb.early_stopping(self.stopping_rounds, verbose=False)])
        best = booster.best_iteration
        residuals = hold_rows["y"].to_numpy() - booster.predict(hold_rows[FEATURES], num_iteration=best)
        gain = booster.feature_importance(importance_type="gain", iteration=best)
        self.fits.append({"month_start": train.attrs.get("month_start"), "best_iteration": best,
                          **dict(zip(FEATURES, gain))})
        return {"booster": booster, "best": best, "smear": smearing_factor(residuals)}

    def predict(self, fitted, rows):
        mu = fitted["booster"].predict(rows[FEATURES], num_iteration=fitted["best"])
        return pd.DataFrame({"h": variance_from_log(mu, fitted["smear"]), "log": mu}, index=rows.index)


def random_configs(search_space, n, seed):
    """`n` different configurations drawn at random from the grid in config.yaml (fixed seed)."""
    rng = np.random.default_rng(seed)
    names = list(search_space)
    seen, configs = set(), []
    while len(configs) < n:
        cfg = {k: search_space[k][rng.integers(len(search_space[k]))] for k in names}
        key = tuple(cfg[k] for k in names)
        if key not in seen:
            seen.add(key)
            configs.append(cfg)
    return configs
