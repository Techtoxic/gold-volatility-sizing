"""Phase 5 tests: lot sizing (brief worked example), lock after the final run, success criterion, simulation."""

import numpy as np
import pandas as pd
import pytest

from volsize.data.access import may_read_test_year
from volsize.evaluation.final_test import apply_success_criterion
from volsize.evaluation.simulate import exceedance_and_coin_flip, previous_month, rounding_table
from volsize.sizing import forecast_move_usd, risk_at_min_lot, rms_dollar_move, round_lots, size_oz


def test_brief_worked_example():
    # Quiet hour: $2,000, 1%, F = $5, stop $10 -> 2 oz = 0.02 lots.
    oz = size_oz(2000, 0.01, 5.0, 2)
    lots, below = round_lots(oz)
    assert oz == pytest.approx(2.0) and lots == pytest.approx(0.02) and not below
    # Jobs-report hour: F = $15, stop $30 -> 0.667 oz = 0.0067 lots, below the 0.01 minimum.
    oz = size_oz(2000, 0.01, 15.0, 2)
    lots, below = round_lots(oz)
    assert oz / 100 == pytest.approx(0.0067, abs=1e-4) and below and lots == 0
    assert risk_at_min_lot(2000, 15.0, 2) == pytest.approx(0.015)     # "Even 0.01 lots risks 1.5%"


def test_lots_round_down_and_dollar_move():
    lots, below = round_lots(np.array([2.999, 3.0, 150.7]))
    assert lots.tolist() == pytest.approx([0.02, 0.03, 1.50]) and not below.any()
    assert forecast_move_usd(0.001 ** 2, 2000.0) == pytest.approx(2.0)
    assert rms_dollar_move([0.001, 0.002], [1000.0, 1000.0]) == pytest.approx(np.sqrt((1 + 4) / 2))


def test_test_year_opens_only_after_lock(tmp_path):
    lock = tmp_path / "LOCK.json"
    assert may_read_test_year("volsize.evaluation.final_test", lock)
    assert not may_read_test_year("volsize.evaluation.simulate", lock)          # no LOCK.json yet
    assert not may_read_test_year("volsize.evaluation.tune", lock)
    lock.write_text("{}")
    assert may_read_test_year("volsize.evaluation.simulate", lock)
    assert may_read_test_year("volsize.app_data", lock)
    assert not may_read_test_year("volsize.evaluation.tune", lock)              # tuning never


def test_success_criterion_word_for_word():
    metrics = pd.DataFrame({"model": ["har", "harx", "lgbm", "lstm"], "hours_subset": "all",
                            "qlike": [0.20, 0.15, 0.14, 0.21]})
    dm = pd.DataFrame({"model": ["lgbm", "lstm", "lgbm", "lstm"], "benchmark": ["har", "har", "harx", "harx"],
                       "p_one_sided": [0.01, 0.5, 0.2, 0.9], "p_holm": [0.02, 0.5, 0.4, 0.9]})
    v = apply_success_criterion(metrics, dm, 0.05).set_index("model")
    assert v.loc["lgbm", "verdict"] == "adds value"            # lower than HAR and Holm p < 0.05
    assert v.loc["lstm", "verdict"] == "loss"                  # QLIKE not lower than HAR
    dm.loc[0, "p_holm"] = 0.06
    assert apply_success_criterion(metrics, dm, 0.05).set_index("model").loc["lgbm", "verdict"] == "tie"


def test_simulation_measures():
    idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    trades = pd.DataFrame({"move": [10.0, -30.0, 5.0, 0.0], "is_news": [False, True, False, False],
                           "target_hour": idx + pd.Timedelta(hours=1)}, index=idx)
    moves = pd.DataFrame({"fixed": 10.0}, index=idx)          # stop $20: exceeds 1% when |move| > $20
    out = exceedance_and_coin_flip(trades, moves, 0.01, 2, n_seeds=50, seed=0).set_index("hours_subset")
    assert out.loc["all", "exceedance_rate"] == pytest.approx(0.25)
    assert out.loc["news", "exceedance_rate"] == 1.0 and out.loc["ordinary", "exceedance_rate"] == 0.0
    assert out.loc["all", "max_loss_if_wrong_pct"] == pytest.approx(1.5)
    sizing = {"risk_share": 0.01, "stop_multiple_k": 2, "contract_oz_per_lot": 100, "lot_step": 0.01,
              "min_lot": 0.01, "small_account_usd": 2000, "medium_account_usd": 20000}
    r = rounding_table(trades, pd.DataFrame({"fixed": 15.0}, index=idx), sizing).set_index(["balance_usd",
                                                                                              "hours_subset"])
    assert r.loc[(2000, "all"), "skip_hours_below_min_lot"] == 4      # $20 / $30 stop = 0.67 oz < 1 oz
    assert r.loc[(20000, "all"), "skip_hours_below_min_lot"] == 0
    assert previous_month("2024-01") == "2023-12"


def test_extra_period_locked_until_its_run(tmp_path):
    from volsize.data.access import may_read_extra_period

    lock = tmp_path / "LOCK.json"
    assert may_read_extra_period("volsize.evaluation.extra_test", lock)
    assert not may_read_extra_period("volsize.live", lock)
    assert not may_read_extra_period("volsize.evaluation.tune", lock)
    lock.write_text("{}")
    assert may_read_extra_period("volsize.live", lock)
    assert not may_read_extra_period("volsize.evaluation.tune", lock)


def test_monthly_zips_are_read_in_order(tmp_path):
    from volsize.data.load_histdata import zips_for_year

    for m in (1, 2, 3):
        (tmp_path / f"HISTDATA_COM_ASCII_XAUUSD_M1_2026{m:02d}.zip").write_bytes(b"")
    (tmp_path / "HISTDATA_COM_ASCII_XAUUSD_M1_2025.zip").write_bytes(b"")
    assert [p.name[-10:] for p in zips_for_year(tmp_path, 2026)] == ["202601.zip", "202602.zip", "202603.zip"]
    assert [p.name for p in zips_for_year(tmp_path, 2025)] == ["HISTDATA_COM_ASCII_XAUUSD_M1_2025.zip"]
    (tmp_path / "HISTDATA_COM_ASCII_XAUUSD_M1_202603.zip").unlink()
    (tmp_path / "HISTDATA_COM_ASCII_XAUUSD_M1_202605.zip").write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        zips_for_year(tmp_path, 2026)


def test_lot_decision_messages_match_the_brief_worked_example():
    from volsize.sizing import lot_decision
    quiet = lot_decision(2000, 0.01, 5.0)
    assert quiet["stop_usd"] == 10 and quiet["lots"] == 0.02 and not quiet["skip"]
    assert quiet["message"] == "Trade 0.02 lots"
    jobs = lot_decision(2000, 0.01, 15.0)
    assert jobs["stop_usd"] == 30 and jobs["skip"] and round(jobs["exact_lots"], 4) == 0.0067
    assert jobs["message"] == "Even 0.01 lots risks 1.5%: skip, or accept the higher risk"
