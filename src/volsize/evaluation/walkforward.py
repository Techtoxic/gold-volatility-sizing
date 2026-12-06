"""Walk-forward evaluation (brief 6.1, lead decision on the validation period) and the `baselines` command.

Expanding window: for each month M being predicted, a model is fitted on every row whose target hour is before
the first day of M (from 2019 on), then predicts every row whose target hour is in M. Never shuffled.

Evaluation months before Phase 5: every month of 2022 and 2023 (lead decision: tuning and model choice use 2022
and 2023 together, because the 2023 holes leave too few 2023 rows). All data is read through the test-year lock,
so 2024 cannot enter.

All models are scored on the same rows: the intersection of rows where every model has a forecast (lead
decision 7). The number of rows this drops is reported.
"""

import logging

import numpy as np
import pandas as pd

from volsize.data.access import select_period
from volsize.evaluation.dm_test import diebold_mariano
from volsize.evaluation.metrics import qlike_per_hour, score_by_subset
from volsize.models.garch import GARCH
from volsize.models.har import HAR
from volsize.models.seasonal import Seasonal

log = logging.getLogger(__name__)

EVAL_MONTHS = [f"{y}-{m:02d}" for y in (2022, 2023) for m in range(1, 13)]
BENCHMARK = "har"


def month_start(month):
    return pd.Timestamp(f"{month}-01", tz="UTC")


def walk_forward(model, rows, months):
    """Predictions of one model for every row whose target hour is in `months`. Returns h_<name>, log_<name>."""
    target_month = rows["target_hour"].dt.strftime("%Y-%m")
    parts = []
    for month in months:
        test = rows[target_month == month]
        if test.empty:
            continue
        train = rows[rows["target_hour"] < month_start(month)].copy()
        train.attrs["month_start"] = month_start(month)
        fitted = model.fit(train)
        parts.append(model.predict(fitted, test))
    pred = pd.concat(parts)
    return pred.rename(columns={"h": f"h_{model.name}", "log": f"log_{model.name}"})


def load_development(cfg, suffix=""):
    """Feature rows and hourly table for 2019-2023, through the test-year lock."""
    processed = cfg["paths"]["processed"]
    features = pd.read_parquet(processed / f"features{suffix}.parquet")
    hourly = pd.read_parquet(processed / f"hourly{suffix}.parquet")
    return (select_period(features, cfg, "development", time_col="target_hour"),
            select_period(hourly, cfg, "development"))


def baseline_models(hourly, cfg):
    return [Seasonal(hourly, cfg), HAR(with_news=False), HAR(with_news=True), GARCH(hourly, cfg)]


def evaluation_sets(frame, cfg):
    """The three evaluation sets: 2022+2023 (model choice), 2023 alone, 2023 without Feb-Jul."""
    month = frame["target_hour"].dt.strftime("%Y-%m")
    in_2023 = month.str.startswith("2023")
    return {
        "2022_2023": frame,
        "2023": frame[in_2023],
        "2023_without_feb_jul": frame[in_2023 & ~month.isin(cfg["holes_2023_months"])],
    }


def run_models(models, rows, months):
    """Walk-forward predictions of several models, joined, plus the intersection bookkeeping."""
    in_months = rows[rows["target_hour"].dt.strftime("%Y-%m").isin(months)]
    frame = in_months[["target_hour", "y", "rv2_target", "nfp_next", "cpi_next", "fomc_next"]].copy()
    frame["is_news"] = frame[["nfp_next", "cpi_next", "fomc_next"]].sum(axis=1) > 0
    for model in models:
        log.info("walk-forward: %s", model.name)
        frame = frame.join(walk_forward(model, rows, months))
    h_cols = [f"h_{m.name}" for m in models]
    ok = np.isfinite(frame[h_cols]).all(axis=1) & (frame[h_cols] > 0).all(axis=1)
    counts = {"rows_in_eval_months": len(frame), "rows_without_all_forecasts": int((~ok).sum()),
              "rows_scored": int(ok.sum())}
    for model in models:
        counts[f"missing_{model.name}"] = int((~np.isfinite(frame[f"h_{model.name}"])).sum())
    return frame[ok], counts


def score_tables(frame, model_names, cfg):
    """Metric table and DM-vs-HAR table for each evaluation set."""
    metric_tables, dm_tables = {}, {}
    for set_name, sub in evaluation_sets(frame, cfg).items():
        metric_tables[set_name] = pd.concat([score_by_subset(sub, m) for m in model_names], ignore_index=True)
        lags = cfg["evaluation"]["dm_newey_west_lags"]
        loss_bench = qlike_per_hour(sub["rv2_target"], sub[f"h_{BENCHMARK}"])
        rows = []
        for m in model_names:
            if m == BENCHMARK:
                continue
            loss_m = qlike_per_hour(sub["rv2_target"], sub[f"h_{m}"])
            rows.append({"model": m, "benchmark": BENCHMARK, "role": "secondary",
                         **diebold_mariano(loss_bench, loss_m, lags=lags)})
        dm_tables[set_name] = pd.DataFrame(rows)
    return metric_tables, dm_tables


def run(cfg, rule_name=None):
    """CLI `baselines [--bad-print-rule strict_sensitivity]`: walk-forward 2022-2023 for the four baselines."""
    suffix = "" if rule_name in (None, "none") else f"_{rule_name}"
    rows, hourly = load_development(cfg, suffix)
    models = baseline_models(hourly, cfg)
    frame, counts = run_models(models, rows, EVAL_MONTHS)
    names = [m.name for m in models]
    metric_tables, dm_tables = score_tables(frame, names, cfg)

    tables, preds = cfg["paths"]["tables"], cfg["paths"]["processed"] / "predictions"
    preds.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(preds / f"baselines_2022_2023{suffix}.parquet")
    pd.Series(counts).rename("rows").to_csv(tables / f"baselines_rows{suffix}.csv", index_label="item")
    for set_name in metric_tables:
        metric_tables[set_name].round(5).to_csv(tables / f"baselines_{set_name}{suffix}.csv", index=False)
        dm_tables[set_name].round(5).to_csv(tables / f"baselines_dm_{set_name}{suffix}.csv", index=False)
    per_month = frame[frame["target_hour"].dt.year == 2023]["target_hour"].dt.strftime("%Y-%m").value_counts()
    per_month = per_month.reindex([f"2023-{m:02d}" for m in range(1, 13)], fill_value=0)
    per_month.rename("rows_scored").rename_axis("month").to_csv(tables / f"rows_per_month_2023{suffix}.csv")
    for item, n in counts.items():
        log.info("%s: %d", item, n)
    return 0
