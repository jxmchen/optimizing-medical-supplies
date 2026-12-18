from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from medsupply import config


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "c.toml"
    path.write_text(text)
    return path


def _replaced(old: str, new: str) -> str:
    text = config.CONFIG_FILE.read_text()
    assert text.count(old) == 1, old
    return text.replace(old, new)


def test_the_default_config_loads() -> None:
    cfg = config.load()
    assert cfg.allocate.primary_k_share in cfg.allocate.k_shares
    assert cfg.as_dict()["allocate"]["k_shares"] == [0.05, 0.10, 0.20]


def test_windows_are_named_in_order() -> None:
    windows = config.load().periods.windows()
    assert list(windows) == ["primary", "secondary-1", "secondary-2"]
    assert windows["primary"] == (date(2020, 11, 2), date(2021, 2, 22))


def test_a_missing_key_is_named(tmp_path: Path) -> None:
    text = _replaced("hold_days = 7\n", "")
    with pytest.raises(config.ConfigError, match=r"missing \['hold_days'\]"):
        config.load(_write(tmp_path, text))


def test_an_unknown_key_is_named(tmp_path: Path) -> None:
    text = _replaced("hold_days = 7\n", "hold_days = 7\nhodl_days = 3\n")
    with pytest.raises(config.ConfigError, match="hodl_days"):
        config.load(_write(tmp_path, text))


def test_an_unknown_section_is_refused(tmp_path: Path) -> None:
    text = config.CONFIG_FILE.read_text() + "\n[extra]\nx = 1\n"
    with pytest.raises(config.ConfigError, match="unknown sections"):
        config.load(_write(tmp_path, text))


def test_a_wrong_type_is_refused(tmp_path: Path) -> None:
    text = _replaced("hold_days = 7\n", 'hold_days = "7"\n')
    with pytest.raises(config.ConfigError, match="wrong type"):
        config.load(_write(tmp_path, text))


def test_a_bool_is_not_an_int(tmp_path: Path) -> None:
    text = _replaced("seed = 2020", "seed = true")
    with pytest.raises(config.ConfigError, match="wrong type"):
        config.load(_write(tmp_path, text))


def test_a_float_in_an_int_list_is_refused() -> None:
    with pytest.raises(config.ConfigError, match="wrong type"):
        config.load().with_overrides("allocate", lead_days_alt=[14.5])


def test_bad_toml_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError, match="isn't valid TOML"):
        config.load(_write(tmp_path, "[run\nseed = 1"))


def test_a_value_where_a_section_belongs_is_refused(tmp_path: Path) -> None:
    text = _replaced("[run]\nseed = 2020", "run = 5")
    with pytest.raises(config.ConfigError, match="must be a section"):
        config.load(_write(tmp_path, text))


def test_overrides_are_checked() -> None:
    cfg = config.load()
    assert cfg.with_overrides("allocate", hold_days=14).allocate.hold_days == 14
    with pytest.raises(config.ConfigError, match="unknown"):
        cfg.with_overrides("allocate", weeks=2)
    with pytest.raises(config.ConfigError, match="unknown section"):
        cfg.with_overrides("nope", x=1)


@pytest.mark.parametrize(
    ("section", "values", "message"),
    [
        ("periods", {"dev_end": "2020-13-01"}, "YYYY-MM-DD"),
        ("periods", {"primary_start": "2020-11-03"}, "Monday"),
        ("periods", {"primary_start": "2021-03-01"}, "starts after it ends"),
        ("periods", {"secondary_starts": ["2020-06-15", "2021-12-13"]}, "overlaps"),
        ("periods", {"secondary_ends": ["2022-02-14"]}, "same length"),
        ("periods", {"dev_end": "2020-11-30"}, "dev_end < primary_start"),
        ("capacity", {"baseline_days": 3}, "baseline_days"),
        ("forecast", {"scenarios": 10}, "scenarios"),
        ("allocate", {"primary_k_share": 0.15}, "one of k_shares"),
        ("allocate", {"k_shares": [0.0, 0.1]}, "k_shares"),
        ("allocate", {"lead_days_alt": [7]}, "repeats"),
        ("allocate", {"equity_lambdas": [0.5, 1.0]}, "equity_lambdas"),
        ("allocate", {"cap_ratio": 0}, "cap_ratio"),
        ("backtest", {"bootstrap": 10}, "bootstrap"),
        ("backtest", {"confidence": 1.0}, "confidence"),
        ("periods", {"primary_end": "2021-02-23"}, "Monday"),
        ("periods", {"secondary_starts": ["2021-02-15", "2021-12-13"]}, "must start after"),
        (
            "periods",
            {
                "secondary_starts": ["2021-12-13", "2021-07-12"],
                "secondary_ends": ["2022-02-14", "2021-09-27"],
            },
            "must start after",
        ),
        ("periods", {"dev_start": "2020-03-01"}, "before the data starts"),
        ("periods", {"dev_score_start": "2020-11-30"}, "dev_score_start <= dev_end"),
        ("capacity", {"baseline_days": 250}, "baseline starts before the data"),
        ("forecast", {"history_days": 2}, "history_days"),
        ("forecast", {"report_lag_days": 15}, "report_lag_days"),
        ("forecast", {"shrink_n0": -1}, "shrink_n0"),
        ("allocate", {"hold_days": 0}, "hold_days"),
        ("allocate", {"lead_days": 29}, "lead days"),
        ("allocate", {"equity_lambdas": [0.0, -1.0]}, "equity_lambdas"),
        ("allocate", {"equity_lambdas": [0.0, 1.0, 1.0]}, "repeat"),
        ("allocate", {"k_shares": [0.1, 0.1]}, "repeat"),
        ("allocate", {"ventilated_share_2020": 0.0}, "ventilated_share_2020"),
        ("allocate", {"stay_days_2020": 0}, "stay_days_2020"),
        ("backtest", {"block_weeks": 0}, "block_weeks"),
    ],
)
def test_impossible_settings_are_refused(
    section: str, values: dict[str, object], message: str
) -> None:
    with pytest.raises(config.ConfigError, match=message):
        config.load().with_overrides(section, **values)
