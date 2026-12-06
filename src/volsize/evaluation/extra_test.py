"""Pre-declared extra test on January 2025 - November 2026 (DECISIONS.md, 2026-12-06, declared before the 2024 run).

The frozen final.yaml settings run unchanged: same monthly walk-forward refits, models, metrics (all, ordinary and
news hours), DM tests against HAR (Holm over LightGBM and LSTM) and HAR-X, and the five sizing arms. No tuning.
Not part of the success criterion (2024 decides); reported whatever it shows.

Run with the 2019-2026 settings file, in two stages (the LSTM is slow, so it runs overnight):

    python -m volsize --config configs/config_ext.yaml extra-test --confirm-single-run --stage fast
    python -m volsize --config configs/config_ext.yaml extra-test --confirm-single-run --stage lstm

- `fast`: seasonal, HAR, HAR-X, GARCH and LightGBM; preliminary tables; and the **final refit**: LightGBM trained
  with the frozen settings on every row whose target hour is before 2026-12-01 (the walk-forward refit for
  December 2026), saved to data/models/ for live mode.
- `lstm`: the LSTM, then the full tables (all six models on the same rows) and the sizing simulation.

reports/extra/LOCK.json records each stage (commit, final.yaml sha256, times). A finished stage never runs again.
"""

import json
import logging

import numpy as np
import pandas as pd

from volsize.config import PROJECT_ROOT
from volsize.data.access import EXTRA_LOCK_PATH, select_period
from volsize.evaluation.final_test import (FINAL_YAML, apply_success_criterion, check_final_matches_config,
                                           dm_table, git_state, models_from_final, now_utc, sha256)
from volsize.evaluation.metrics import score_by_subset
from volsize.evaluation.simulate import simulate, write as write_sizing
from volsize.evaluation.tune import load_final
from volsize.evaluation.walkforward import month_start, run_models
from volsize.models.lgbm import LGBM

log = logging.getLogger(__name__)

EXTRA_MONTHS = [f"2025-{m:02d}" for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]
LIVE_REFIT_MONTH = "2026-12"


def load_rows(cfg):
    """2019-2026 feature rows and hourly table (needs configs/config_ext.yaml)."""
    processed = cfg["paths"]["processed"]
    features = pd.read_parquet(processed / "features.parquet")
    hourly = pd.read_parquet(processed / "hourly.parquet")
    rows = pd.concat([select_period(features, cfg, p, time_col="target_hour")
                      for p in ("development", "test", "extra")])
    hours = pd.concat([select_period(hourly, cfg, p) for p in ("development", "test", "extra")])
    return rows.sort_index(), hours.sort_index()


def read_lock():
    return json.loads(EXTRA_LOCK_PATH.read_text(encoding="utf-8")) if EXTRA_LOCK_PATH.exists() else {"runs": []}


def write_lock(lock):
    EXTRA_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXTRA_LOCK_PATH.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


def save_live_refit(cfg, final, rows, out_dir):
    """LightGBM with the frozen settings, trained on all rows with target before 2026-12-01: the model live mode
    uses. Saved as LightGBM's text format plus a small JSON with the smearing factor and what it was trained on."""
    cutoff = month_start(LIVE_REFIT_MONTH)
    train = rows[rows["target_hour"] < cutoff].copy()
    train.attrs["month_start"] = cutoff
    model = LGBM.from_final(final)
    fitted = model.fit(train)
    out_dir.mkdir(parents=True, exist_ok=True)
    fitted["booster"].save_model(str(out_dir / "live_lgbm.txt"), num_iteration=fitted["best"])
    meta = {"model": "lgbm", "settings": "configs/final.yaml (frozen)", "final_yaml_sha256": sha256(FINAL_YAML),
            "trained_on_targets_before_utc": cutoff.isoformat(), "training_rows": len(train),
            "best_iteration": int(fitted["best"]), "smearing_factor": fitted["smear"], "created_utc": now_utc()}
    (out_dir / "live_lgbm.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def score_and_write(cfg, final, frame, names, out_dir, tag):
    metrics = pd.concat([score_by_subset(frame, m) for m in names], ignore_index=True)
    metrics.round(5).to_csv(out_dir / f"results_{tag}.csv", index=False)
    if {"lgbm", "lstm"} <= set(names):
        dm = dm_table(frame, cfg)
        dm.round(6).to_csv(out_dir / f"dm_{tag}.csv", index=False)
        apply_success_criterion(metrics, dm, final["evaluation"]["alpha"]).round(6).to_csv(
            out_dir / f"criterion_style_{tag}.csv", index=False)
    return metrics


def preliminary_tables(cfg):
    """From the finished fast stage only (no model runs): DM tests for LightGBM, the brief 7.3 rule applied
    descriptively, and the five sizing arms (the app arm is LightGBM, so no LSTM is needed). Labelled
    `preliminary`; the lstm stage later writes the full tables with Holm over both ML models. With only LightGBM,
    the Holm adjustment over one test leaves its p-value unchanged."""
    lock = read_lock()
    if not any(r["stage"] == "fast" and r["status"] == "finished" for r in lock["runs"]):
        raise SystemExit("preliminary tables need a finished fast stage.")
    final = load_final()
    out_dir = cfg["paths"]["extra"]
    frame = pd.read_parquet(cfg["paths"]["processed"] / "predictions" / "extra_fast.parquet")
    _, hourly = load_rows(cfg)
    metrics = pd.read_csv(out_dir / "results_2025_2026_preliminary.csv")
    dm = dm_table(frame, cfg, ml_models=["lgbm"])
    dm.round(6).to_csv(out_dir / "dm_2025_2026_preliminary.csv", index=False)
    apply_success_criterion(metrics, dm, final["evaluation"]["alpha"], ml_models=["lgbm"]).round(6).to_csv(
        out_dir / "criterion_style_2025_2026_preliminary.csv", index=False)
    main, rounding, calibration, counts = simulate(frame, hourly, cfg, final, calib_year=2024)
    write_sizing(out_dir, "_2025_2026_preliminary", main, rounding, calibration, counts)
    log.info("preliminary 2025-26 tables written: %s", counts)
    return 0


def run(cfg, confirm=False, stage=None, preliminary=False):
    if preliminary:
        return preliminary_tables(cfg)
    if "extra_start" not in cfg["split"]:
        raise SystemExit("extra-test needs the 2019-2026 settings: python -m volsize --config "
                         "configs/config_ext.yaml extra-test ...")
    if not confirm or stage not in ("fast", "lstm"):
        raise SystemExit("extra-test runs once per stage: add --confirm-single-run and --stage fast|lstm.")
    final = load_final()
    check_final_matches_config(cfg, final)
    lock = read_lock()
    done = {r["stage"] for r in lock["runs"] if r["status"] == "finished"}
    if stage in done:
        raise SystemExit(f"stage {stage} already finished ({EXTRA_LOCK_PATH}).")
    if stage == "lstm" and "fast" not in done:
        raise SystemExit("run --stage fast first.")

    commit, dirty = git_state()
    entry = {"stage": stage, "status": "started", "started_utc": now_utc(), "git_commit": commit,
             "uncommitted_changes_to_tracked_files": dirty, "final_yaml_sha256": sha256(FINAL_YAML),
             "months": f"{EXTRA_MONTHS[0]}..{EXTRA_MONTHS[-1]}"}
    lock["runs"].append(entry)
    write_lock(lock)

    out_dir = cfg["paths"]["extra"]
    pred_dir = cfg["paths"]["processed"] / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    try:
        rows, hourly = load_rows(cfg)
        models = models_from_final(hourly, cfg, final)
        if stage == "fast":
            fast = [m for m in models if m.name != "lstm"]
            frame, counts = run_models(fast, rows, EXTRA_MONTHS)
            frame.to_parquet(pred_dir / "extra_fast.parquet")
            score_and_write(cfg, final, frame, [m.name for m in fast], out_dir, "2025_2026_preliminary")
            counts["news_hours_scored"] = int(frame["is_news"].sum())
            pd.Series(counts).rename("rows").to_csv(out_dir / "rows_2025_2026_preliminary.csv", index_label="item")
            entry["live_refit"] = save_live_refit(cfg, final, rows, PROJECT_ROOT / "data" / "models")
        else:
            lstm = [m for m in models if m.name == "lstm"]
            from volsize.evaluation.walkforward import walk_forward
            fast = pd.read_parquet(pred_dir / "extra_fast.parquet")
            frame = fast.join(walk_forward(lstm[0], rows, EXTRA_MONTHS))
            names = [m.name for m in models]
            h_cols = [f"h_{n}" for n in names]
            ok = np.isfinite(frame[h_cols]).all(axis=1) & (frame[h_cols] > 0).all(axis=1)
            counts = {"rows_after_fast_stage": len(frame), "rows_without_lstm_forecast": int((~ok).sum()),
                      "rows_scored": int(ok.sum())}
            frame = frame[ok]
            frame.to_parquet(pred_dir / "extra_2025_2026.parquet")
            score_and_write(cfg, final, frame, names, out_dir, "2025_2026")
            counts["news_hours_scored"] = int(frame["is_news"].sum())
            pd.Series(counts).rename("rows").to_csv(out_dir / "rows_2025_2026.csv", index_label="item")
            main, rounding, calibration, sizing_counts = simulate(frame, hourly, cfg, final, calib_year=2024)
            write_sizing(out_dir, "_2025_2026", main, rounding, calibration, sizing_counts)
    except Exception as exc:
        entry.update(status="failed", failed_utc=now_utc(), error=repr(exc)[:500])
        write_lock(lock)
        raise
    entry.update(status="finished", finished_utc=now_utc())
    write_lock(lock)
    log.info("extra test stage %s finished: %s", stage, counts)
    return 0
