"""Sizing simulation on 2024 (brief section 8; lead decisions 3 and the five-arm pre-declaration).

Every scored hour of 2024: open at P_h (close of decision hour h), close at P_{h+1} (close of the target hour),
move = P_{h+1} - P_h. Five arms, all aiming at 1% risk with a stop k = 2 forecast moves away:
1. fixed lot: F = RMS$ of 2023 (root-mean-square hourly dollar move, lead decision 3), the same all year;
2. monthly fixed lot: F = RMS$ of the previous calendar month;
3. HAR, 4. HAR-X, 5. best ML model (from final.yaml): F = sqrt(h_var) x P_h.

Measures, for all hours, ordinary hours and news hours:
- adverse-case exceedance rate (primary): share of hours where size_oz x |move| > 1% of the balance;
- coin flip (1,000 seeds): direction from a fair coin; share of hours losing more than 1%, worst hour, 99th
  percentile loss, standard deviation of hourly P&L (all in % of balance), mean and 5-95% band across seeds.
  Average profit is zero by design: the test isolates position size, not direction.
- rounding: $2,000 and $20,000 accounts, 0.01-lot step (1 oz), minimum 0.01 lot, sizes rounded down; hours where
  the exact size is below the minimum lot (skip, because even the minimum lot risks more than 1%), and the
  exceedance rate after rounding (skipped hours do not trade).

`python -m volsize simulate` needs a finished final run (LOCK.json); `--dry-run` uses the December 2023 dry-run
predictions to check the code.
"""

import json
import logging

import numpy as np
import pandas as pd

from volsize.data.access import LOCK_PATH, select_period
from volsize.evaluation.tune import load_final
from volsize.sizing import forecast_move_usd, rms_dollar_move, round_lots, size_oz

log = logging.getLogger(__name__)

SUBSETS = ("all", "ordinary", "news")


def price_moves(frame, hourly):
    """P_h, P_{h+1} and the move for each scored row; rows without both closes are dropped (counted)."""
    out = frame.copy()
    out["p_h"] = hourly["close"].reindex(out.index).to_numpy()
    out["p_next"] = hourly["close"].reindex(pd.DatetimeIndex(out["target_hour"])).to_numpy()
    ok = np.isfinite(out["p_h"]) & np.isfinite(out["p_next"])
    out = out[ok].copy()
    out["move"] = out["p_next"] - out["p_h"]
    return out, int((~ok).sum())


def monthly_rms(hourly):
    """RMS$ per calendar month (UTC) of valid hours with a close."""
    h = hourly[hourly["valid"] & hourly["close"].notna()]
    month = h.index.strftime("%Y-%m")
    return {m: rms_dollar_move(g["rv"], g["close"]) for m, g in h.groupby(month)}


def previous_month(month):
    return (pd.Period(month, freq="M") - 1).strftime("%Y-%m")


def arm_moves(trades, hourly, calib_year, best_ml):
    """Forecast dollar move F for each arm and hour, plus the calibration values used."""
    by_month = monthly_rms(hourly)
    calib = hourly[(hourly.index.year == calib_year) & hourly["valid"] & hourly["close"].notna()]
    rms_year = rms_dollar_move(calib["rv"], calib["close"])
    trade_month = trades["target_hour"].dt.strftime("%Y-%m")
    moves = pd.DataFrame(index=trades.index)
    moves["fixed"] = rms_year
    moves["monthly"] = trade_month.map(lambda m: by_month[previous_month(m)]).to_numpy()
    for name, col in (("har", "har"), ("harx", "harx"), (f"best_ml_{best_ml}", best_ml)):
        moves[name] = forecast_move_usd(trades[f"h_{col}"], trades["p_h"])
    calibration = {"fixed_rms_usd_" + str(calib_year): rms_year,
                   **{f"monthly_rms_usd_{previous_month(m)}": by_month[previous_month(m)]
                      for m in sorted(trade_month.unique())}}
    return moves, calibration


def subset_masks(trades):
    news = trades["is_news"].to_numpy()
    return {"all": np.ones(len(trades), bool), "ordinary": ~news, "news": news}


def exceedance_and_coin_flip(trades, moves, risk, k, n_seeds, seed):
    """Unrounded sizes (the balance cancels out, so a nominal $10,000 is used)."""
    balance = 10_000.0
    abs_move = trades["move"].abs().to_numpy()
    rows = []
    masks = subset_masks(trades)
    rngs = [np.random.default_rng(seed + s) for s in range(n_seeds)]
    directions = np.stack([r.choice([-1.0, 1.0], size=len(trades)) for r in rngs])   # n_seeds x hours
    for arm in moves.columns:
        oz = size_oz(balance, risk, moves[arm].to_numpy(), k)
        loss_pct = oz * abs_move / balance * 100                       # loss if on the wrong side, % balance
        pnl_pct = directions * (oz * trades["move"].to_numpy() / balance * 100)
        for subset, m in masks.items():
            if not m.any():
                continue
            p = pnl_pct[:, m]
            per_seed = {
                "share_loss_over_1pct": (p < -risk * 100).mean(axis=1),
                "worst_hour_pct": p.min(axis=1),
                "loss_p99_pct": np.percentile(-p, 99, axis=1),
                "pnl_std_pct": p.std(axis=1),
            }
            row = {"arm": arm, "hours_subset": subset, "hours": int(m.sum()),
                   "exceedance_rate": float((loss_pct[m] > risk * 100).mean()),
                   "mean_loss_if_wrong_pct": float(loss_pct[m].mean()),
                   "max_loss_if_wrong_pct": float(loss_pct[m].max())}
            for name, v in per_seed.items():
                row[f"coin_{name}_mean"] = float(v.mean())
                row[f"coin_{name}_p05"] = float(np.percentile(v, 5))
                row[f"coin_{name}_p95"] = float(np.percentile(v, 95))
            rows.append(row)
    return pd.DataFrame(rows)


def rounding_table(trades, moves, sizing):
    abs_move = trades["move"].abs().to_numpy()
    risk, k = sizing["risk_share"], sizing["stop_multiple_k"]
    masks = subset_masks(trades)
    rows = []
    for balance in (sizing["small_account_usd"], sizing["medium_account_usd"]):
        for arm in moves.columns:
            exact = size_oz(balance, risk, moves[arm].to_numpy(), k)
            lots, below = round_lots(exact, sizing["contract_oz_per_lot"], sizing["lot_step"], sizing["min_lot"])
            loss = lots * sizing["contract_oz_per_lot"] * abs_move
            for subset, m in masks.items():
                if not m.any():
                    continue
                rows.append({"balance_usd": balance, "arm": arm, "hours_subset": subset, "hours": int(m.sum()),
                             "skip_hours_below_min_lot": int(below[m].sum()),
                             "skip_share": float(below[m].mean()),
                             "exceedance_rate_after_rounding": float((loss[m] > risk * balance).mean()),
                             "mean_lots_when_trading": float(lots[m][~below[m]].mean()) if (~below[m]).any()
                             else float("nan")})
    return pd.DataFrame(rows)


def simulate(frame, hourly, cfg, final, calib_year):
    sizing = final["sizing"]
    trades, dropped = price_moves(frame, hourly)
    moves, calibration = arm_moves(trades, hourly, calib_year, final["app_model_choice"]["best_ml_model"])
    main = exceedance_and_coin_flip(trades, moves, sizing["risk_share"], sizing["stop_multiple_k"],
                                    sizing["coin_flip_seeds"], final["seed"])
    rounding = rounding_table(trades, moves, sizing)
    counts = {"scored_rows": len(frame), "rows_without_both_closes": dropped, "hours_simulated": len(trades),
              "news_hours_simulated": int(trades["is_news"].sum())}
    return main, rounding, calibration, counts


def write(out_dir, suffix, main, rounding, calibration, counts):
    out_dir.mkdir(parents=True, exist_ok=True)
    main.round(6).to_csv(out_dir / f"sizing{suffix}.csv", index=False)
    rounding.round(6).to_csv(out_dir / f"sizing_rounding{suffix}.csv", index=False)
    pd.Series(calibration).rename("usd").round(4).to_csv(out_dir / f"sizing_calibration{suffix}.csv",
                                                         index_label="item")
    pd.Series(counts).rename("rows").to_csv(out_dir / f"sizing_rows{suffix}.csv", index_label="item")


def run(cfg, dry_run=False):
    final = load_final()
    processed = cfg["paths"]["processed"]
    hourly_all = pd.read_parquet(processed / "hourly.parquet")
    if dry_run:
        frame = pd.read_parquet(processed / "predictions" / "dry_run_2023_12.parquet")
        hourly = select_period(hourly_all, cfg, "development")
        main, rounding, calibration, counts = simulate(frame, hourly, cfg, final, calib_year=2022)
        write(cfg["paths"]["tables"] / "dry_run_final_test", "_dry_run", main, rounding, calibration, counts)
        log.info("sizing dry run: %s", counts)
        return 0

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8")) if LOCK_PATH.exists() else None
    if lock is None or not any(r["status"] == "finished" for r in lock["runs"]):
        raise SystemExit("simulate needs a finished final test (reports/final/LOCK.json).")
    frame = pd.read_parquet(processed / "predictions" / "final_2024.parquet")
    hourly = pd.concat([select_period(hourly_all, cfg, "development"), select_period(hourly_all, cfg, "test")])
    main, rounding, calibration, counts = simulate(frame, hourly, cfg, final, calib_year=2023)
    write(LOCK_PATH.parent, "_2024", main, rounding, calibration, counts)
    log.info("sizing simulation 2024: %s", counts)
    return 0
