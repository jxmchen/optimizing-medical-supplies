"""Normal ICU capacity, surge units K, and unmet demand (analysis plan, section 3).

Shared by the describe, allocate and backtest stages so every stage uses the
same definitions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from . import config


@dataclass(frozen=True)
class Window:
    """A test window: its decision dates and the days their units are held."""

    name: str
    first_decision: date
    last_decision: date
    lead_days: int
    hold_days: int
    report_lag_days: int

    @property
    def decisions(self) -> list[date]:
        days = (self.last_decision - self.first_decision).days
        return [self.first_decision + timedelta(days=d) for d in range(0, days + 1, 7)]

    @property
    def held_start(self) -> date:
        return self.first_decision + timedelta(days=self.lead_days)

    @property
    def held_end(self) -> date:
        return self.last_decision + timedelta(days=self.lead_days + self.hold_days - 1)

    def baseline(self, days: int) -> tuple[date, date]:
        """The capacity baseline: `days` days ending on the first last-observed date."""
        last = self.first_decision - timedelta(days=self.report_lag_days)
        return last - timedelta(days=days - 1), last


def windows(cfg: config.Config, lead_days: int | None = None) -> list[Window]:
    a = cfg.allocate
    return [
        Window(
            name,
            start,
            end,
            a.lead_days if lead_days is None else lead_days,
            a.hold_days,
            cfg.forecast.report_lag_days,
        )
        for name, (start, end) in cfg.periods.windows().items()
    ]


def normal_capacity(
    daily: pl.DataFrame, window: Window, days: int, demand: str = "demand"
) -> pl.DataFrame:
    """C_i for every county in `daily`: the median of demand + available ICU beds over
    the baseline days on which both were reported. It is kept as the median, so it can
    end in .5. A county with no such day gets 0, with baseline_days_used = 0."""
    lo, hi = window.baseline(days)
    base = daily.filter(pl.col("date").is_between(lo, hi))
    room = (pl.col(demand) + pl.col("icu_available")).filter(
        pl.col(demand).is_not_null() & pl.col("icu_available").is_not_null()
    )
    found = base.group_by("county").agg(
        room.median().alias("capacity"), room.len().alias("baseline_days_used")
    )
    every = daily.select("county").unique()
    return (
        every.join(found, on="county", how="left")
        .with_columns(
            pl.col("capacity").fill_null(0.0).clip(lower_bound=0.0),
            pl.col("baseline_days_used").fill_null(0),
            pl.lit(window.name).alias("window"),
        )
        .sort("county")
    )


def surge_units(capacity: pl.DataFrame, k_share: float) -> int:
    """K: a share of statewide normal capacity, rounded down."""
    return math.floor(k_share * float(capacity["capacity"].sum()))


def unit_caps(capacity: pl.DataFrame, cap_ratio: float) -> pl.DataFrame:
    """The most units each county can staff: floor(cap_ratio x C_i)."""
    return capacity.select(
        "county", (pl.col("capacity") * cap_ratio).floor().cast(pl.Int64).alias("cap")
    )


def unmet(demand: pl.Expr, capacity: pl.Expr, units: pl.Expr | int = 0) -> pl.Expr:
    """Unmet ICU demand on a day: max(0, D - C - x), in patients."""
    extra = units if isinstance(units, pl.Expr) else pl.lit(units)
    return (demand - capacity - extra).clip(lower_bound=0)
