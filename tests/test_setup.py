"""Phase 0 tests: the config loads, the CLI runs, raw-file discovery works and the test-year lock holds."""

import zipfile

import pandas as pd
import pytest

from volsize.__main__ import find_histdata_zips, main
from volsize.config import PROJECT_ROOT, load_config
from volsize.data.access import LockedYearError, period_bounds, select_period


@pytest.fixture
def cfg():
    return load_config()


def test_config_loads_with_absolute_paths(cfg):
    assert cfg["instrument"] == "XAUUSD"
    assert all(p.is_absolute() for p in cfg["paths"].values())
    assert cfg["paths"]["raw_histdata"] == PROJECT_ROOT / "data" / "raw" / "histdata"


def test_split_dates_match_brief(cfg):
    assert period_bounds(cfg, "train") == (pd.Timestamp("2019-01-01", tz="UTC"), pd.Timestamp("2023-01-01", tz="UTC"))
    assert period_bounds(cfg, "validation") == (pd.Timestamp("2023-01-01", tz="UTC"), pd.Timestamp("2024-01-01", tz="UTC"))
    assert period_bounds(cfg, "test") == (pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-01-01", tz="UTC"))


def _hourly_frame():
    idx = pd.date_range("2022-12-31 22:00", "2024-01-01 02:00", freq="h", tz="UTC")
    return pd.DataFrame({"x": range(len(idx))}, index=idx)


def test_development_rows_never_include_2024(cfg):
    dev = select_period(_hourly_frame(), cfg, "development")
    assert dev.index.max() < pd.Timestamp("2024-01-01", tz="UTC")
    val = select_period(_hourly_frame(), cfg, "validation")
    assert val.index.min() == pd.Timestamp("2023-01-01", tz="UTC")
    assert val.index.max() == pd.Timestamp("2023-12-31 23:00", tz="UTC")


def test_test_year_is_locked_outside_final_test(cfg):
    with pytest.raises(LockedYearError):
        select_period(_hourly_frame(), cfg, "test")


def test_select_period_works_on_a_column(cfg):
    df = _hourly_frame().reset_index(names="target_hour")
    out = select_period(df, cfg, "train", time_col="target_hour")
    assert len(out) == 2  # 2022-12-31 22:00 and 23:00


def test_find_histdata_zips_reads_year_from_inner_csv(tmp_path):
    with zipfile.ZipFile(tmp_path / "anything.zip", "w") as zf:
        zf.writestr("DAT_ASCII_XAUUSD_M1_2019.csv", "20190101 180000;1;1;1;1;0\n")
        zf.writestr("DAT_ASCII_XAUUSD_M1_2019.txt", "status report")
    with zipfile.ZipFile(tmp_path / "other.zip", "w") as zf:
        zf.writestr("readme.txt", "not a price file")
    found = find_histdata_zips(tmp_path)
    assert [p.name for p in found["2019"]] == ["anything.zip"]
    assert [p.name for p in found["unrecognised"]] == ["other.zip"]


def test_setup_check_runs(capsys):
    main(["setup-check"])
    out = capsys.readouterr().out
    assert "Python" in out and "HistData zips" in out


def test_unbuilt_command_says_so(capsys):
    assert main(["baselines"]) == 2
    assert "not built yet" in capsys.readouterr().out
