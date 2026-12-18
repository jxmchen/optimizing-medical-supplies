from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from medsupply import capacity, config


def _window(first: date = date(2020, 11, 2), last: date = date(2020, 11, 16)) -> capacity.Window:
    return capacity.Window("w", first, last, lead_days=7, hold_days=7, report_lag_days=1)


def test_a_window_s_decisions_and_held_days() -> None:
    w = _window()
    assert w.decisions == [date(2020, 11, 2), date(2020, 11, 9), date(2020, 11, 16)]
    assert w.held_start == date(2020, 11, 9)
    assert w.held_end == date(2020, 11, 29)


def test_the_baseline_ends_on_the_first_last_observed_day() -> None:
    assert _window().baseline(3) == (date(2020, 10, 30), date(2020, 11, 1))


def test_windows_follow_the_config() -> None:
    cfg = config.load()
    ws = capacity.windows(cfg)
    assert [w.name for w in ws] == ["primary", "secondary-1", "secondary-2"]
    assert len(ws[0].decisions) == 17
    assert capacity.windows(cfg, lead_days=14)[0].held_start == date(2020, 11, 16)


def _daily(rows: list[tuple[str, int, int | None, int | None]]) -> pl.DataFrame:
    """rows: (county, day offset before 2020-11-02, demand, available)."""
    return pl.DataFrame(
        {
            "county": [r[0] for r in rows],
            "date": [date(2020, 11, 2) - timedelta(days=r[1]) for r in rows],
            "demand": [r[2] for r in rows],
            "icu_available": [r[3] for r in rows],
        },
        schema_overrides={"demand": pl.Int64, "icu_available": pl.Int64},
    )


def test_capacity_is_the_median_of_demand_plus_available() -> None:
    d = _daily(
        [
            ("A", 1, 10, 5),  # 15
            ("A", 2, 12, 8),  # 20
            ("A", 3, 3, 4),  # 7
            ("A", 4, 100, 100),  # outside a 3-day baseline
            ("B", 1, 2, -1),  # over capacity: 1
            ("B", 2, 2, None),  # not counted
            ("B", 3, None, 9),  # not counted
        ]
    )
    c = capacity.normal_capacity(d, _window(), days=3)
    got = dict(zip(c["county"], c["capacity"], strict=True))
    assert got == {"A": 15.0, "B": 1.0}
    assert dict(zip(c["county"], c["baseline_days_used"], strict=True)) == {"A": 3, "B": 1}


def test_a_county_with_no_usable_baseline_day_gets_zero() -> None:
    c = capacity.normal_capacity(_daily([("C", 1, None, None)]), _window(), days=3)
    assert c["capacity"].to_list() == [0.0]


def test_the_confirmed_only_definition_can_be_chosen() -> None:
    d = _daily([("A", 1, 10, 5)]).with_columns(pl.lit(4).alias("demand_confirmed"))
    c = capacity.normal_capacity(d, _window(), days=3, demand="demand_confirmed")
    assert c["capacity"].to_list() == [9.0]


def test_k_and_caps_round_down() -> None:
    c = pl.DataFrame({"county": ["A", "B"], "capacity": [15.5, 4.0]})
    assert capacity.surge_units(c, 0.1) == 1  # 1.95
    caps = capacity.unit_caps(c, 1.0)
    assert caps["cap"].to_list() == [15, 4]


@pytest.mark.parametrize(
    ("demand", "cap", "units", "expected"),
    [(10, 8, 0, 2), (10, 8, 1, 1), (10, 8, 5, 0), (5, 8, 0, 0)],
)
def test_unmet_demand(demand: int, cap: int, units: int, expected: int) -> None:
    df = pl.DataFrame({"d": [demand], "c": [cap], "x": [units]})
    assert df.select(capacity.unmet(pl.col("d"), pl.col("c"), pl.col("x"))).item() == expected
    assert df.select(capacity.unmet(pl.col("d"), pl.col("c"), units)).item() == expected
