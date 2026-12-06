"""Phase 5: the single final test on 2024 (brief 7.3-7.4).

`python -m volsize final-test --confirm-single-run`
1. Refuses if reports/final/LOCK.json exists (the test runs once) or the flag is missing.
2. Writes LOCK.json first: git commit hash, whether the working tree had uncommitted changes, sha256 of
   configs/final.yaml, the start time.
3. Builds every model from configs/final.yaml and runs the same monthly walk-forward as in validation over the
   12 months of 2024 (expanding window from 2019; each month's model sees only rows whose target hour is earlier).
4. Scores all models on the same rows (lead decision 7): all, ordinary and news hours separately (lead decision).
5. DM tests: LightGBM and LSTM vs HAR with Holm (the success criterion); LightGBM and LSTM vs HAR-X with the same
   test (secondary, equal prominence, lead decision); HAR-X, GARCH and seasonal vs HAR (secondary).
6. Applies the success criterion of brief 7.3 word for word and writes the verdict.

If a run fails after LOCK.json is written, fix the code and re-run with `--rerun-after-failure "<reason>"`: the
new run is appended to LOCK.json and both runs are reported (CLAUDE.md rule 1). It refuses if a run already
finished.

`--dry-run` runs the same code on December 2023 (development data, nothing locked, nothing in reports/final), to
check the code before the one real run.
"""

import hashlib
import json
import logging
import subprocess
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from volsize.config import PROJECT_ROOT
from volsize.data.access import LOCK_PATH, select_period
from volsize.evaluation.dm_test import diebold_mariano, holm
from volsize.evaluation.metrics import qlike_per_hour, score_by_subset
from volsize.evaluation.tune import load_final
from volsize.evaluation.walkforward import run_models
from volsize.models.garch import GARCH
from volsize.models.har import HAR
from volsize.models.lgbm import LGBM
from volsize.models.lstm import LSTMModel
from volsize.models.seasonal import Seasonal

log = logging.getLogger(__name__)

TEST_MONTHS = [f"2024-{m:02d}" for m in range(1, 13)]
DRY_RUN_MONTHS = ["2023-12"]
ML_MODELS = ["lgbm", "lstm"]
FINAL_DIR = PROJECT_ROOT / "reports" / "final"
FINAL_YAML = PROJECT_ROOT / "configs" / "final.yaml"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state():
    """Commit hash and whether tracked files have uncommitted changes."""
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=PROJECT_ROOT)
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True,
                           text=True, cwd=PROJECT_ROOT)
    return commit.stdout.strip(), bool(dirty.stdout.strip())


def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_final_matches_config(cfg, final):
    """The baselines are built from config.yaml; make sure it still says what final.yaml froze."""
    problems = []
    if cfg["models"]["seasonal"]["lookback_trading_days"] != final["seasonal"]["lookback_days"]:
        problems.append("seasonal lookback")
    if cfg["models"]["garch"]["distribution"] != final["garch"]["distribution"]:
        problems.append("garch distribution")
    if cfg["evaluation"]["dm_newey_west_lags"] != final["evaluation"]["dm"]["lags"]:
        problems.append("DM lags")
    if cfg["seed"] != final["seed"] or cfg["bad_print_rule"] != final["bad_print_rule"]:
        problems.append("seed or bad-print rule")
    if problems:
        raise ValueError(f"config.yaml differs from final.yaml: {problems}")


def models_from_final(hourly, cfg, final):
    import torch

    torch.set_num_threads(final["lstm"]["torch_num_threads"])
    return [Seasonal(hourly, cfg), HAR(with_news=False), HAR(with_news=True), GARCH(hourly, cfg),
            LGBM.from_final(final), LSTMModel.from_final(hourly, final)]


def dm_table(frame, cfg, ml_models=ML_MODELS):
    """DM tests: each ML model vs HAR (Holm over `ml_models`), vs HAR-X (Holm), and HAR-X/GARCH/seasonal vs HAR."""
    lags = cfg["evaluation"]["dm_newey_west_lags"]
    rv2 = frame["rv2_target"]

    def rows(models, bench, role):
        loss_b = qlike_per_hour(rv2, frame[f"h_{bench}"])
        return [{"model": m, "benchmark": bench, "role": role,
                 **diebold_mariano(loss_b, qlike_per_hour(rv2, frame[f"h_{m}"]), lags=lags)} for m in models]

    vs_har = pd.DataFrame(rows(ml_models, "har", "success_criterion"))
    vs_har["p_holm"] = holm(vs_har["p_one_sided"].to_numpy())
    vs_harx = pd.DataFrame(rows(ml_models, "harx", "secondary_equal_prominence"))
    vs_harx["p_holm"] = holm(vs_harx["p_one_sided"].to_numpy())
    others = pd.DataFrame(rows(["harx", "garch", "seasonal"], "har", "secondary"))
    return pd.concat([vs_har, vs_harx, others], ignore_index=True)


def apply_success_criterion(metrics, dm, alpha, ml_models=ML_MODELS):
    """Brief 7.3, word for word: an ML model adds value only if its QLIKE is lower than HAR's AND its
    Holm-adjusted one-sided DM p-value is below 0.05. Judged on all hours."""
    q = metrics[metrics["hours_subset"] == "all"].set_index("model")["qlike"]
    out = []
    for m in ml_models:
        row = dm[(dm["model"] == m) & (dm["benchmark"] == "har")].iloc[0]
        lower = bool(q[m] < q["har"])
        significant = bool(row["p_holm"] < alpha)
        x = dm[(dm["model"] == m) & (dm["benchmark"] == "harx")].iloc[0]
        out.append({"model": m, "qlike": q[m], "qlike_har": q["har"], "qlike_lower_than_har": lower,
                    "p_holm_vs_har": row["p_holm"], "p_holm_below_alpha": significant,
                    "adds_value": lower and significant,
                    # Brief: "Otherwise the result is reported as a tie or a loss." Not lower than HAR = loss;
                    # lower but not significant = tie.
                    "verdict": "adds value" if lower and significant else ("tie" if lower else "loss"),
                    "qlike_harx": q["harx"], "qlike_lower_than_harx": bool(q[m] < q["harx"]),
                    "p_one_sided_vs_harx": x["p_one_sided"], "p_holm_vs_harx": x["p_holm"]})
    table = pd.DataFrame(out)
    return table


def load_rows(cfg, months):
    """Feature rows and hourly table for 2019 up to the end of `months`. Reads 2024 only in the real run."""
    processed = cfg["paths"]["processed"]
    features = pd.read_parquet(processed / "features.parquet")
    hourly = pd.read_parquet(processed / "hourly.parquet")
    rows = select_period(features, cfg, "development", time_col="target_hour")
    hours = select_period(hourly, cfg, "development")
    if months == TEST_MONTHS:
        rows = pd.concat([rows, select_period(features, cfg, "test", time_col="target_hour")])
        hours = pd.concat([hours, select_period(hourly, cfg, "test")])
    return rows.sort_index(), hours.sort_index()


def evaluate(cfg, final, months):
    rows, hourly = load_rows(cfg, months)
    models = models_from_final(hourly, cfg, final)
    frame, counts = run_models(models, rows, months)
    names = [m.name for m in models]
    metrics = pd.concat([score_by_subset(frame, m) for m in names], ignore_index=True)
    dm = dm_table(frame, cfg)
    verdict = apply_success_criterion(metrics, dm, final["evaluation"]["alpha"])
    counts["news_hours_scored"] = int(frame["is_news"].sum())
    return frame, metrics, dm, verdict, counts


def write_outputs(out_dir, pred_path, frame, metrics, dm, verdict, counts, final):
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(pred_path)
    metrics.round(5).to_csv(out_dir / "results_2024.csv", index=False)
    dm.round(5).to_csv(out_dir / "dm_2024.csv", index=False)
    verdict.round(6).to_csv(out_dir / "success_criterion_2024.csv", index=False)
    pd.Series(counts).rename("rows").to_csv(out_dir / "rows_2024.csv", index_label="item")
    lines = ["# Success criterion (brief 7.3, word for word)", "", "> " + final["success_criterion_brief_7_3"], "",
             "(The last sentence, the app model, is replaced by the lead's app rule; see final.yaml.)", "",
             "| Model | QLIKE 2024 | HAR QLIKE | Lower? | Holm p vs HAR | < 0.05? | Verdict | HAR-X QLIKE | "
             "Lower than HAR-X? | p vs HAR-X (one-sided) | Holm p vs HAR-X |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in verdict.iterrows():
        lines.append(f"| {r['model']} | {r['qlike']:.4f} | {r['qlike_har']:.4f} | {r['qlike_lower_than_har']} | "
                     f"{r['p_holm_vs_har']:.4g} | {r['p_holm_below_alpha']} | **{r['verdict']}** | "
                     f"{r['qlike_harx']:.4f} | {r['qlike_lower_than_harx']} | {r['p_one_sided_vs_harx']:.4g} | "
                     f"{r['p_holm_vs_harx']:.4g} |")
    (out_dir / "success_criterion_2024.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def perturbation_check_2024(cfg, n_months=4, per_month=5, seed=7):
    """Future-perturbation test on the final-test code path (lead request, after the run; no model changed).

    For decision hours h in 2024: rebuild the hourly table and features from clean minute bars, once as they are
    and once with every price after the end of h replaced by noise, then forecast hour h+1 with HAR-X, LightGBM
    and the LSTM exactly as the final test does (models from final.yaml, trained on rows whose target is before
    the month). The forecast for h+1 must be identical; the target of h+1 must change (the test has teeth).
    Training is not refitted on the perturbed data: its rows end before the month starts, so they lie before h;
    for the LSTM the check also confirms that the sequence table up to h is identical in both versions.
    """
    from volsize.data.calendar import load_events
    from volsize.evaluation.walkforward import month_start
    from volsize.features.build import FEATURES, build_feature_table
    from volsize.features.leakage import perturb_after
    from volsize.models.lstm import sequence_table

    final = load_final()
    rows_all, hourly_all = load_rows(cfg, TEST_MONTHS)
    bars = pd.read_parquet(cfg["paths"]["interim"] / "minutes_clean.parquet")
    events = load_events(cfg)
    rng = np.random.default_rng(seed)
    months = sorted(rng.choice(TEST_MONTHS, size=n_months, replace=False))
    target_month = rows_all["target_hour"].dt.strftime("%Y-%m")
    results = []
    for month in months:
        start = month_start(month)
        end = start + pd.offsets.MonthBegin(1)
        train = rows_all[rows_all["target_hour"] < start].copy()
        train.attrs["month_start"] = start
        harx = HAR(with_news=True)
        f_harx = harx.fit(train)
        lgbm = LGBM.from_final(final)
        f_lgbm = lgbm.fit(train)
        lstm = LSTMModel.from_final(hourly_all, final)
        f_lstm = lstm.fit(train)
        candidates = rows_all.index[(target_month == month).to_numpy()][:-1]
        picks = np.sort(rng.choice(candidates, size=per_month, replace=False))
        window = bars[(bars["ts_utc"] >= start - pd.Timedelta(days=40)) & (bars["ts_utc"] < end + pd.Timedelta(days=2))]
        hourly0, feats0, _ = build_feature_table(window, events, cfg)
        for h in picks:
            t_end = h + pd.Timedelta(hours=1)
            hourly1, feats1, _ = build_feature_table(perturb_after(window, t_end, rng), events, cfg)
            forecasts = []
            for hourly_v, feats_v in ((hourly0, feats0), (hourly1, feats1)):
                full_hourly = pd.concat([hourly_all[hourly_all.index < hourly_v.index.min()], hourly_v])
                row = feats_v.loc[[h]]
                lstm_v = LSTMModel.from_final(full_hourly, final)
                forecasts.append({"harx": harx.predict(f_harx, row)["h"].iloc[0],
                                  "lgbm": lgbm.predict(f_lgbm, row)["h"].iloc[0],
                                  "lstm": lstm_v.predict(f_lstm, row)["h"].iloc[0],
                                  "seq": sequence_table(full_hourly).loc[:h], "y": row["y"].iloc[0],
                                  "features": row[FEATURES]})
            a, b = forecasts
            r = {"decision_hour_utc": h, "month": month,
                 "features_identical": bool(a["features"].equals(b["features"])),
                 "features_match_final_test_rows": bool(np.allclose(
                     a["features"].to_numpy(dtype=float), rows_all.loc[[h], FEATURES].to_numpy(dtype=float))),
                 "lstm_sequence_table_up_to_h_identical": bool(a["seq"].equals(b["seq"])),
                 "target_h_plus_1_changed": bool(not np.isclose(a["y"], b["y"]))}
            for m in ("harx", "lgbm", "lstm"):
                r[f"{m}_forecast_diff"] = float(abs(a[m] - b[m]))
            r["passed"] = bool(r["features_identical"] and r["lstm_sequence_table_up_to_h_identical"]
                               and r["target_h_plus_1_changed"]
                               and all(r[f"{m}_forecast_diff"] == 0.0 for m in ("harx", "lgbm", "lstm")))
            results.append(r)
            log.info("perturbation check %s: %s", h, r["passed"])
    table = pd.DataFrame(results)
    table.to_csv(FINAL_DIR / "perturbation_check_2024.csv", index=False)
    log.info("perturbation check: %d of %d passed", int(table["passed"].sum()), len(table))
    return 0


def read_lock():
    return json.loads(LOCK_PATH.read_text(encoding="utf-8")) if LOCK_PATH.exists() else None


def write_lock(lock):
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


def run(cfg, confirm=False, rerun_reason=None, dry_run=False, perturbation_check=False):
    if perturbation_check:
        return perturbation_check_2024(cfg)
    final = load_final()
    check_final_matches_config(cfg, final)

    if dry_run:
        frame, metrics, dm, verdict, counts = evaluate(cfg, final, DRY_RUN_MONTHS)
        out = cfg["paths"]["tables"] / "dry_run_final_test"
        write_outputs(out, cfg["paths"]["processed"] / "predictions" / "dry_run_2023_12.parquet",
                      frame, metrics, dm, verdict, counts, final)
        log.info("dry run on %s done: %s", DRY_RUN_MONTHS, counts)
        return 0

    if not confirm:
        raise SystemExit("final-test runs once. Add --confirm-single-run to run it.")
    lock = read_lock()
    if lock is not None:
        if any(r["status"] == "finished" for r in lock["runs"]):
            raise SystemExit(f"{LOCK_PATH} exists and a run finished: the final test has already run.")
        if not rerun_reason:
            raise SystemExit(f"{LOCK_PATH} exists from a failed run. Re-run only with --rerun-after-failure.")
    else:
        if rerun_reason:
            raise SystemExit("--rerun-after-failure is only for a run that failed after LOCK.json was written.")
        lock = {"runs": []}

    commit, dirty = git_state()
    entry = {"run": len(lock["runs"]) + 1, "status": "started", "started_utc": now_utc(), "git_commit": commit,
             "uncommitted_changes_to_tracked_files": dirty, "final_yaml_sha256": sha256(FINAL_YAML),
             "months": f"{TEST_MONTHS[0]}..{TEST_MONTHS[-1]}", "reason_for_rerun": rerun_reason}
    lock["runs"].append(entry)
    write_lock(lock)
    log.info("LOCK.json written: %s", entry)

    try:
        frame, metrics, dm, verdict, counts = evaluate(cfg, final, TEST_MONTHS)
        write_outputs(FINAL_DIR, cfg["paths"]["processed"] / "predictions" / "final_2024.parquet",
                      frame, metrics, dm, verdict, counts, final)
    except Exception as exc:
        entry.update(status="failed", failed_utc=now_utc(), error=repr(exc)[:500])
        write_lock(lock)
        raise
    entry.update(status="finished", finished_utc=now_utc())
    write_lock(lock)
    log.info("final test finished: %s", counts)
    log.info("\n%s", verdict.to_string(index=False))
    return 0
