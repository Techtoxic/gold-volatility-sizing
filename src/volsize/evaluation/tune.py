"""Phase 4: tune LightGBM and the LSTM, compare every model, choose the app's model, write configs/final.yaml.

CLI `tune --model lgbm | lstm | compare` (lstm also takes --hidden 32 or 64). The pieces are separate so they can
run one after the other or in parallel; `compare` reads what the others saved.

Validation (lead decision): walk-forward over every month of 2022 and 2023, expanding window from 2019, refitted
monthly. Every model is scored on the same rows: the baselines' common rows (Phase 3) intersected with the rows
where the ML models have a forecast. All data goes through the test-year lock, so 2024 cannot enter.

- LightGBM: 30 random configurations from the grid in config.yaml (seed 42); the one with the lowest QLIKE on
  2022+2023 is chosen.
- LSTM: hidden size 32 or 64; the one with the lower QLIKE on 2022+2023 is chosen. Dropout 0.2, learning rate
  0.001 and the dense layer (32) are fixed, not tuned.
- App model (lead decisions; replaces brief 7.3's "best 2023 QLIKE"): take the ML model with the lower 2022+2023
  QLIKE. The app uses it only if it beats HAR-X on 2022+2023 in a one-sided Diebold-Mariano test with p < 0.10
  (tie rule: LightGBM's score is the best of 30 settings on the same data, so it is slightly optimistic).
  Otherwise the app uses HAR-X, the simpler model. This affects only the app; every model still runs on 2024.
"""

import logging

import numpy as np
import pandas as pd
import yaml

from volsize.config import PROJECT_ROOT
from volsize.evaluation.dm_test import diebold_mariano, holm
from volsize.evaluation.metrics import qlike_per_hour, score_by_subset
from volsize.evaluation.walkforward import EVAL_MONTHS, evaluation_sets, load_development, walk_forward
from volsize.features.build import FEATURES
from volsize.models.lgbm import EARLY_STOPPING_ROUNDS, LGBM, MAX_ROUNDS, random_configs
from volsize.models.lstm import LSTMModel

log = logging.getLogger(__name__)

BASELINES = ["seasonal", "har", "harx", "garch"]
ML_MODELS = ["lgbm", "lstm"]
LSTM_FIXED = {"dropout": 0.2, "learning_rate": 0.001, "dense_units": 32}
APP_TIE_P = 0.10                 # tie rule for the app model (lead decision)


def pred_dir(cfg):
    d = cfg["paths"]["processed"] / "predictions"
    d.mkdir(parents=True, exist_ok=True)
    return d


def common_index(cfg):
    """Decision hours of the Phase 3 common rows (all four baselines have a forecast)."""
    return pd.read_parquet(pred_dir(cfg) / "baselines_2022_2023.parquet").index


def mean_qlike(pred, rows, model, index):
    j = pred.loc[pred.index.intersection(index)].join(rows[["rv2_target"]])
    return float(np.mean(qlike_per_hour(j["rv2_target"], j[f"h_{model}"])))


# --- LightGBM ---------------------------------------------------------------------------------------------------
def run_lgbm(cfg, n_threads=4):
    rows, _ = load_development(cfg)
    common = common_index(cfg)
    c = cfg["models"]["lgbm"]
    configs = random_configs(c["search_space"], c["n_random_configs"], cfg["seed"])
    results, preds, fits = [], [], []
    for i, params in enumerate(configs):
        model = LGBM(params, cfg, n_threads=n_threads)
        pred = walk_forward(model, rows, EVAL_MONTHS)
        q = mean_qlike(pred, rows, "lgbm", common)
        best_iters = [f["best_iteration"] for f in model.fits]
        results.append({"config_id": i, **params, "qlike_2022_2023": q,
                        "mean_best_iteration": float(np.mean(best_iters)),
                        "max_best_iteration": int(np.max(best_iters))})
        preds.append(pred.add_suffix(f"_{i}"))
        fits.append(pd.DataFrame(model.fits).assign(config_id=i))
        log.info("lgbm config %d/%d: QLIKE %.5f %s", i + 1, len(configs), q, params)
    table = pd.DataFrame(results)
    table.round(6).to_csv(cfg["paths"]["tables"] / "tuning_lgbm.csv", index=False)
    pd.concat(preds, axis=1).to_parquet(pred_dir(cfg) / "lgbm_all_configs.parquet")
    pd.concat(fits, ignore_index=True).to_csv(cfg["paths"]["tables"] / "lgbm_fits_by_month.csv", index=False)
    return 0


# --- LSTM -------------------------------------------------------------------------------------------------------
def run_lstm(cfg, hidden, n_threads=3):
    import torch

    torch.set_num_threads(n_threads)
    rows, hourly = load_development(cfg)
    model = LSTMModel(hourly, cfg, hidden=hidden, dropout=LSTM_FIXED["dropout"],
                      learning_rate=LSTM_FIXED["learning_rate"])
    pred = walk_forward(model, rows, EVAL_MONTHS)
    pred.to_parquet(pred_dir(cfg) / f"lstm_h{hidden}.parquet")
    curves = pd.DataFrame(model.curves)
    curves.to_csv(cfg["paths"]["tables"] / f"lstm_learning_curves_h{hidden}.csv", index=False)
    q = mean_qlike(pred, rows, "lstm", common_index(cfg))
    stopped = curves.groupby(["month_start", "seed"])["epoch"].max()
    pd.DataFrame([{"hidden_size": hidden, **LSTM_FIXED, "qlike_2022_2023": q,
                   "missing_forecasts": int(pred["h_lstm"].isna().sum()),
                   "mean_epochs_run": float(stopped.mean()), "max_epochs_run": int(stopped.max())}]
                 ).round(6).to_csv(cfg["paths"]["tables"] / f"tuning_lstm_h{hidden}.csv", index=False)
    log.info("lstm hidden %d: QLIKE %.5f", hidden, q)
    return 0


# --- comparison and model choice --------------------------------------------------------------------------------
def load_all_predictions(cfg):
    """Baselines + chosen LightGBM + chosen LSTM, joined; plus the choices made."""
    d = pred_dir(cfg)
    tables = cfg["paths"]["tables"]
    frame = pd.read_parquet(d / "baselines_2022_2023.parquet")

    lgbm_table = pd.read_csv(tables / "tuning_lgbm.csv")
    best_lgbm = lgbm_table.loc[lgbm_table["qlike_2022_2023"].idxmin()]
    i = int(best_lgbm["config_id"])
    lgbm_pred = pd.read_parquet(d / "lgbm_all_configs.parquet")[[f"h_lgbm_{i}", f"log_lgbm_{i}"]]
    frame = frame.join(lgbm_pred.rename(columns={f"h_lgbm_{i}": "h_lgbm", f"log_lgbm_{i}": "log_lgbm"}))

    lstm_table = pd.concat([pd.read_csv(p) for p in sorted(tables.glob("tuning_lstm_h*.csv"))], ignore_index=True)
    best_lstm = lstm_table.loc[lstm_table["qlike_2022_2023"].idxmin()]
    hidden = int(best_lstm["hidden_size"])
    frame = frame.join(pd.read_parquet(d / f"lstm_h{hidden}.parquet"))

    names = BASELINES + ML_MODELS
    h_cols = [f"h_{m}" for m in names]
    ok = np.isfinite(frame[h_cols]).all(axis=1) & (frame[h_cols] > 0).all(axis=1)
    counts = {"baseline_common_rows": len(frame), "rows_without_ml_forecast": int((~ok).sum()),
              "rows_scored": int(ok.sum())}
    return frame[ok], names, best_lgbm, best_lstm, lstm_table, counts


def dm_rows(sub, models, benchmark, lags, role):
    loss_b = qlike_per_hour(sub["rv2_target"], sub[f"h_{benchmark}"])
    out = [{"model": m, "benchmark": benchmark, "role": role,
            **diebold_mariano(loss_b, qlike_per_hour(sub["rv2_target"], sub[f"h_{m}"]), lags=lags)}
           for m in models]
    return pd.DataFrame(out)


def comparison_tables(frame, names, cfg):
    """Metric table and DM tables for each evaluation set.

    DM against HAR: the two ML models with Holm-adjusted p-values (as the success criterion will use on 2024),
    and the other baselines as secondary. DM against HAR-X for the two ML models (secondary, lead decision).
    """
    lags = cfg["evaluation"]["dm_newey_west_lags"]
    metrics, dms = {}, {}
    for set_name, sub in evaluation_sets(frame, cfg).items():
        metrics[set_name] = pd.concat([score_by_subset(sub, m) for m in names], ignore_index=True)
        vs_har = dm_rows(sub, ML_MODELS, "har", lags, "criterion_style")
        vs_har["p_holm"] = holm(vs_har["p_one_sided"].to_numpy())
        others = dm_rows(sub, ["harx", "garch", "seasonal"], "har", lags, "secondary")
        vs_harx = dm_rows(sub, ML_MODELS, "harx", lags, "secondary")
        vs_harx["p_holm"] = holm(vs_harx["p_one_sided"].to_numpy())
        dms[set_name] = pd.concat([vs_har, vs_harx, others], ignore_index=True)
    return metrics, dms


def lgbm_importance(cfg, config_id):
    """Mean gain importance of the chosen LightGBM configuration over its 24 monthly models, as shares."""
    fits = pd.read_csv(cfg["paths"]["tables"] / "lgbm_fits_by_month.csv")
    gain = fits[fits["config_id"] == config_id][FEATURES].mean()
    share = (gain / gain.sum()).sort_values(ascending=False)
    return pd.DataFrame({"feature": share.index, "mean_gain": gain[share.index].to_numpy(),
                         "gain_share": share.to_numpy()})


def choose_app_model(overall_qlike, dm_table, tie_p=APP_TIE_P):
    """Tie rule (lead decision): the better ML model (lower 2022+2023 QLIKE) is the app's model only if its
    one-sided DM p-value against HAR-X is below `tie_p`; otherwise HAR-X."""
    best_ml = overall_qlike[ML_MODELS].idxmin()
    row = dm_table[(dm_table["model"] == best_ml) & (dm_table["benchmark"] == "harx")].iloc[0]
    p = float(row["p_one_sided"])
    return {"best_ml_model": best_ml, "best_ml_qlike": float(overall_qlike[best_ml]),
            "harx_qlike": float(overall_qlike["harx"]), "dm_p_best_ml_vs_harx": p, "tie_p": tie_p,
            "app_model": best_ml if p < tie_p else "harx"}


SUCCESS_CRITERION_BRIEF_7_3 = (
    "Machine learning adds value only if an ML model's 2024 QLIKE is lower than HAR's **and** its Holm-adjusted "
    "one-sided DM p-value is below 0.05. Otherwise the result is reported as a tie or a loss. Either answer is "
    "valid. The app uses the model with the best 2023 QLIKE, whatever 2024 shows.")


def brief_success_criterion():
    """Section 7.3 of the brief, copied word for word from docs/PROJECT_BRIEF.md (checked, not retyped)."""
    text = " ".join((PROJECT_ROOT / "docs" / "PROJECT_BRIEF.md").read_text(encoding="utf-8").split())
    if SUCCESS_CRITERION_BRIEF_7_3 not in text:
        raise ValueError("success criterion text no longer matches brief section 7.3")
    return SUCCESS_CRITERION_BRIEF_7_3


def final_settings(cfg, best_lgbm, best_lstm, app_choice, lstm_threads=3, lgbm_threads=4):
    """Everything that affects the 2024 numbers, as one dict for configs/final.yaml (brief 7.4)."""
    from volsize.models.har import HAR_COLUMNS, NEWS_COLUMNS, NY_HOURS
    from volsize.models.lgbm import CATEGORICAL, full_params
    from volsize.models.lstm import HEAD_BINARY, HEAD_CYCLIC, HEAD_SCALED, SEQ_CYCLIC, SEQ_SCALED
    from volsize.models.seasonal import LOOKBACK_MIN_VALID

    space = cfg["models"]["lgbm"]["search_space"]
    search = {k: (float(best_lgbm[k]) if isinstance(space[k][0], float) else int(best_lgbm[k])) for k in space}
    lstm_cfg = cfg["models"]["lstm"]
    ev = cfg["evaluation"]
    return {
        "frozen_after_phase": 4,
        "seed": cfg["seed"],
        "clock_rule": cfg["clock_rule"],
        "bad_print_rule": cfg["bad_print_rule"],
        "features": list(FEATURES),
        "feature_note": "all 17 features kept, including the four news dummies LightGBM gives zero gain; "
                        "no feature changes after seeing importances",
        "walk_forward": {
            "window": "expanding, from 2019-01-01",
            "refit": "monthly for every model; a row belongs to the month of its target hour",
            "validation_months": "2022-01..2023-12 (lead decision)",
            "test_months": "2024-01..2024-12",
            "scored_rows": "intersection of rows where every model has a forecast (lead decision 7)",
        },
        "seasonal": {"forecast": "mean RV^2 of the same New York hour over the previous 20 scheduled days",
                     "lookback_days": cfg["models"]["seasonal"]["lookback_trading_days"],
                     "min_valid_days": LOOKBACK_MIN_VALID, "smearing": "none (forecasts variance directly)"},
        "har": {"regression": "OLS of y = ln RV_{h+1} on constant + " + " + ".join(HAR_COLUMNS)
                              + " + New York-hour dummies of h+1",
                "ny_hour_dummies": NY_HOURS[1:], "baseline_hour": NY_HOURS[0],
                "smearing": "Duan, in-sample OLS residuals"},
        "harx": {"regression": "HAR + " + " + ".join(NEWS_COLUMNS),
                 "smearing": "Duan, in-sample OLS residuals"},
        "garch": {"returns": "100 x ln(close / previous available hourly close); gaps spanned",
                  "deseasonalise": "divide by New York-hour RMS return of the training data",
                  "model": "GARCH(1,1), zero mean, arch package, rescale False",
                  "distribution": cfg["models"]["garch"]["distribution"],
                  "recursion": "parameters fixed within the month; starts from the training variance of x",
                  "forecast": "sigma2 after the last return <= h, times profile(New York hour of h+1)^2 / 100^2",
                  "smearing": "none (forecasts variance directly)"},
        "lgbm": {
            "lightgbm_params": full_params(search, cfg["seed"], lgbm_threads),
            "categorical": list(CATEGORICAL),
            "bagging": f"on (bagging_freq 1, bagging_fraction {search['bagging_fraction']})",
            "max_rounds": MAX_ROUNDS,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
            "early_stopping_share": cfg["models"]["lgbm"]["early_stopping_share"],
            "early_stopping_rule": "fit on the first 80% of each training window (time order), stop on the last 20%",
            "refit_on_full_window_at_best_iteration": False,
            "smearing": "Duan, residuals on the last-20% early-stopping holdout",
            "config_id": int(best_lgbm["config_id"]),
            "validation_qlike_2022_2023": round(float(best_lgbm["qlike_2022_2023"]), 6),
        },
        "lstm": {
            "hidden_size": int(best_lstm["hidden_size"]), **LSTM_FIXED,
            "sequence_hours": lstm_cfg["sequence_hours"], "batch_size": lstm_cfg["batch_size"],
            "max_epochs": lstm_cfg["max_epochs"], "patience": lstm_cfg["patience"],
            "n_seeds": lstm_cfg["n_seeds"], "seeds": [cfg["seed"] + k for k in range(lstm_cfg["n_seeds"])],
            "early_stopping_share": lstm_cfg["early_stopping_share"],
            "sequence_inputs": SEQ_SCALED + SEQ_CYCLIC, "head_inputs": HEAD_SCALED + HEAD_BINARY + HEAD_CYCLIC,
            "standardisation": "inputs and target, statistics from the first 80% of each training window only",
            "loss": "MSE on standardised y; Adam; best-epoch weights kept",
            "torch_num_threads": lstm_threads,
            "smearing": "Duan, residuals of the seed-averaged forecast (in ln RV units) on the last-20% holdout",
            "validation_qlike_2022_2023": round(float(best_lstm["qlike_2022_2023"]), 6),
        },
        "evaluation": {
            "metric": "QLIKE (primary); RMSE and MAE of ln RV; all, ordinary and news hours shown separately",
            "dm": {"loss": "QLIKE", "differential": "L_benchmark - L_model", "hac": "Newey-West (Bartlett)",
                   "lags": ev["dm_newey_west_lags"], "hln_correction": True, "sided": "one-sided, model better",
                   "distribution": "t with T-1 degrees of freedom"},
            "holm_family": ["lgbm vs har", "lstm vs har"],
            "secondary": ["lgbm vs harx", "lstm vs harx (equal prominence, lead decision)",
                          "harx, garch, seasonal vs har"],
            "alpha": ev["alpha"],
        },
        "success_criterion_brief_7_3": brief_success_criterion(),
        "success_criterion_note": "unchanged; the last sentence (app model) is replaced by the app rule below",
        "app_model_rule": ("better ML model by 2022+2023 QLIKE is the app model only if it beats HAR-X in a "
                           "one-sided DM test with p < 0.10, else HAR-X (lead decisions)"),
        "app_model_choice": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in app_choice.items()},
        "app_model": app_choice["app_model"],
        "sizing": {
            "arms": ["fixed lot (RMS$ of 2023)", "monthly fixed lot (RMS$ of previous month)", "har", "harx",
                     f"best ML ({app_choice['best_ml_model']})"],
            **cfg["sizing"],
        },
    }


def write_final_yaml(final):
    path = PROJECT_ROOT / "configs" / "final.yaml"
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Frozen settings for the Phase 5 final test (brief 7.4). Written by `python -m volsize tune "
                "--model compare`.\n# Do not edit after the lead approves them.\n")
        yaml.safe_dump(final, f, sort_keys=False, width=110, allow_unicode=True)
    return path


def load_final():
    with open(PROJECT_ROOT / "configs" / "final.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_compare(cfg):
    from volsize.reporting.figures import plot_lgbm_importance, plot_lstm_learning_curves

    tables, figures = cfg["paths"]["tables"], cfg["paths"]["figures"]
    frame, names, best_lgbm, best_lstm, lstm_table, counts = load_all_predictions(cfg)
    metrics, dms = comparison_tables(frame, names, cfg)
    for set_name in metrics:
        metrics[set_name].round(5).to_csv(tables / f"validation_{set_name}.csv", index=False)
        dms[set_name].round(5).to_csv(tables / f"validation_dm_{set_name}.csv", index=False)
    pd.Series(counts).rename("rows").to_csv(tables / "validation_rows.csv", index_label="item")
    lstm_table.round(6).to_csv(tables / "tuning_lstm.csv", index=False)
    all_tried_table(cfg, frame).round(5).to_csv(tables / "validation_all_tried.csv", index=False)

    main = metrics["2022_2023"]
    overall = main[main["hours_subset"] == "all"].set_index("model")["qlike"]
    app_choice = choose_app_model(overall, dms["2022_2023"])
    pd.Series(app_choice).to_csv(tables / "app_model_choice.csv", index_label="item", header=["value"])
    app_model = app_choice["app_model"]

    importance = lgbm_importance(cfg, int(best_lgbm["config_id"]))
    importance.round(6).to_csv(tables / "lgbm_importance_gain.csv", index=False)
    plot_lgbm_importance(importance, figures / "lgbm_importance_gain.png")
    hidden = int(best_lstm["hidden_size"])
    curves = pd.read_csv(tables / f"lstm_learning_curves_h{hidden}.csv")
    plot_lstm_learning_curves(curves, hidden, figures / "lstm_learning_curves.png")

    path = write_final_yaml(final_settings(cfg, best_lgbm, best_lstm, app_choice))
    log.info("rows scored: %d; app model: %s (QLIKE %.5f); final settings in %s",
             counts["rows_scored"], app_model, overall[app_model], path)
    return 0


def all_tried_table(cfg, frame):
    """Validation scores of everything tried, on the same rows: LightGBM best, median (rank 15 of 30) and worst
    settings, and both LSTM hidden sizes."""
    d, tables = pred_dir(cfg), cfg["paths"]["tables"]
    ranked = pd.read_csv(tables / "tuning_lgbm.csv").sort_values("qlike_2022_2023").reset_index(drop=True)
    picks = {"lgbm_best": int(ranked.loc[0, "config_id"]), "lgbm_median": int(ranked.loc[14, "config_id"]),
             "lgbm_worst": int(ranked.loc[len(ranked) - 1, "config_id"])}
    all_lgbm = pd.read_parquet(d / "lgbm_all_configs.parquet")
    tried = frame[["target_hour", "y", "rv2_target", "is_news"]].copy()
    for label, i in picks.items():
        tried[f"h_{label}"] = all_lgbm[f"h_lgbm_{i}"]
        tried[f"log_{label}"] = all_lgbm[f"log_lgbm_{i}"]
    for hidden in (32, 64):
        p = pd.read_parquet(d / f"lstm_h{hidden}.parquet")
        tried[f"h_lstm_h{hidden}"], tried[f"log_lstm_h{hidden}"] = p["h_lstm"], p["log_lstm"]
    names = list(picks) + ["lstm_h32", "lstm_h64"]
    out = []
    for set_name, sub in evaluation_sets(tried, cfg).items():
        t = pd.concat([score_by_subset(sub, m) for m in names], ignore_index=True)
        out.append(t.assign(evaluation_set=set_name))
    table = pd.concat(out, ignore_index=True)
    table["config_id"] = table["model"].map(picks)
    return table


def run_check_final(cfg):
    """Reproducibility check before the freeze (lead request): rebuild LightGBM from configs/final.yaml alone and
    re-run the 2022+2023 walk-forward; smoke-fit the LSTM from final.yaml on one month and compare with the
    saved tuning run."""
    import torch

    final = load_final()
    rows, hourly = load_development(cfg)
    common = common_index(cfg)
    out = []

    lgbm = LGBM.from_final(final)
    pred = walk_forward(lgbm, rows, EVAL_MONTHS)
    q = mean_qlike(pred, rows, "lgbm", common)
    saved = final["lgbm"]["validation_qlike_2022_2023"]
    i = final["lgbm"]["config_id"]
    tuned = pd.read_parquet(pred_dir(cfg) / "lgbm_all_configs.parquet")[f"h_lgbm_{i}"]
    max_rel = float((pred["h_lgbm"] / tuned.reindex(pred.index) - 1).abs().max())
    out.append({"check": "lgbm_rerun_2022_2023", "qlike_rerun": q, "qlike_saved": saved,
                "same_to_4_decimals": round(q, 4) == round(saved, 4),
                "max_relative_diff_in_forecast": max_rel})

    torch.set_num_threads(final["lstm"]["torch_num_threads"])
    month = "2023-12"
    lstm = LSTMModel.from_final(hourly, final)
    smoke = walk_forward(lstm, rows, [month])
    saved_lstm = pd.read_parquet(pred_dir(cfg) / f"lstm_h{final['lstm']['hidden_size']}.parquet")
    saved_lstm = saved_lstm.reindex(smoke.index)
    out.append({"check": f"lstm_smoke_fit_{month}", "qlike_rerun": mean_qlike(smoke, rows, "lstm", common),
                "qlike_saved": mean_qlike(saved_lstm, rows, "lstm", common),
                "same_to_4_decimals": None,
                "max_relative_diff_in_forecast": float((smoke["h_lstm"] / saved_lstm["h_lstm"] - 1).abs().max()),
                "rows": len(smoke), "missing": int(smoke["h_lstm"].isna().sum()),
                "epochs_run": [int(e) for e in pd.DataFrame(lstm.curves).groupby("seed")["epoch"].max()]})
    table = pd.DataFrame(out)
    table.to_csv(cfg["paths"]["tables"] / "final_reproducibility.csv", index=False)
    log.info("reproducibility check: %s", table.to_dict(orient="records"))
    return 0


def run(cfg, model="compare", hidden=None):
    """CLI `tune --model lgbm | lstm --hidden N | compare | check-final`."""
    if model == "lgbm":
        return run_lgbm(cfg)
    if model == "lstm":
        if hidden is None:
            raise SystemExit("tune --model lstm needs --hidden 32 or 64")
        return run_lstm(cfg, hidden)
    if model == "compare":
        return run_compare(cfg)
    if model == "check-final":
        return run_check_final(cfg)
    raise SystemExit(f"unknown --model {model}")
