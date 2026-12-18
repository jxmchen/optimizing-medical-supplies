"""What happened: ICU demand against normal capacity, statewide and by county.

Descriptive only: nothing here feeds a decision. Every policy, setting and test
was fixed in docs/analysis_plan.md before these tables were first computed.

`demand` names the demand column: "demand" (confirmed + suspected, the plan's
definition) or "demand_confirmed" (the sensitivity analysis). Capacity, strain
and unmet demand all use the same one, so the two definitions never mix.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from . import capacity, config


def capacity_table(
    daily: pl.DataFrame, counties: pl.DataFrame, cfg: config.Config, demand: str = "demand"
) -> pl.DataFrame:
    """C_i for every window (primary baseline) next to licensed ICU beds."""
    frames = [
        capacity.normal_capacity(daily, w, cfg.capacity.baseline_days, demand)
        for w in capacity.windows(cfg)
    ]
    return pl.concat(frames).join(
        counties.select("county", "icu_licensed", "population"), on="county", how="left"
    )


def statewide(daily: pl.DataFrame, caps: pl.DataFrame, cfg: config.Config) -> pl.DataFrame:
    """Daily statewide COVID ICU patients and available beds, with each window's
    total normal capacity over the days its units are held. A total is left
    missing on days when not every county reported it."""
    n = daily["county"].n_unique()
    complete = pl.col("counties_reporting") == n
    state = (
        daily.filter(pl.col("date") >= pl.lit(cfg.periods.dev_start).str.to_date())
        .group_by("date")
        .agg(
            pl.col("demand").sum(),
            pl.col("icu_available").sum().alias("available"),
            pl.col("demand").is_not_null().sum().alias("counties_reporting"),
            pl.col("icu_available").is_not_null().sum().alias("counties_reporting_available"),
            pl.col("cases").sum(),
        )
        .sort("date")
        .with_columns(
            pl.when(complete).then(pl.col("demand")).alias("demand"),
            pl.when(pl.col("counties_reporting_available") == n)
            .then(pl.col("available"))
            .alias("available"),
            (pl.col("cases") - pl.col("cases").shift(7)).clip(lower_bound=0).alias("cases_7d"),
        )
    )
    spans = pl.concat(
        [
            pl.DataFrame(
                {
                    "date": pl.date_range(w.held_start, w.held_end, eager=True),
                    "window": w.name,
                    "normal_capacity": float(
                        caps.filter(pl.col("window") == w.name)["capacity"].sum()
                    ),
                }
            )
            for w in capacity.windows(cfg)
        ]
    )
    return state.join(spans, on="date", how="left").select(
        "date",
        "demand",
        "available",
        "counties_reporting",
        "counties_reporting_available",
        "cases_7d",
        "window",
        "normal_capacity",
    )


def held_days(
    daily: pl.DataFrame, caps: pl.DataFrame, cfg: config.Config, demand: str = "demand"
) -> pl.DataFrame:
    """County-days within each window's held span, with C_i, strain D/C and unmet
    demand if no surge units were placed. Every county in `caps` is kept."""
    frames = []
    for w in capacity.windows(cfg):
        c = caps.filter(pl.col("window") == w.name).select("county", "capacity")
        days = daily.filter(pl.col("date").is_between(w.held_start, w.held_end))
        joined = days.join(c, on="county", how="left")
        if joined["capacity"].null_count():
            missing = sorted(set(joined.filter(pl.col("capacity").is_null())["county"]))
            raise ValueError(f"no normal capacity for {missing} in {w.name}")
        frames.append(joined.with_columns(pl.lit(w.name).alias("window")))
    return (
        pl.concat(frames)
        .with_columns(pl.col(demand).alias("demand"))
        .with_columns(
            pl.when(pl.col("capacity") > 0)
            .then(pl.col("demand") / pl.col("capacity"))
            .otherwise(None)
            .alias("strain"),
            capacity.unmet(pl.col("demand"), pl.col("capacity")).alias("unmet_no_units"),
        )
        .select("window", "county", "date", "demand", "capacity", "strain", "unmet_no_units")
    )


def by_county(held: pl.DataFrame) -> pl.DataFrame:
    """Per window and county: peak strain, days over capacity, unmet patient-days."""
    return (
        held.group_by("window", "county")
        .agg(
            pl.col("capacity").first(),
            pl.col("demand").max().alias("peak_demand"),
            pl.col("strain").max().alias("peak_strain"),
            (pl.col("demand") > pl.col("capacity")).sum().alias("days_over"),
            pl.col("unmet_no_units").sum().alias("unmet_patient_days"),
        )
        .with_columns(
            (pl.col("unmet_patient_days") / pl.col("unmet_patient_days").sum().over("window"))
            .fill_nan(0.0)
            .alias("unmet_share")
        )
        .sort(["window", "unmet_patient_days", "county"], descending=[False, True, False])
    )


def _num(value: Any) -> float:
    return 0.0 if value is None else float(value)


def window_facts(
    held: pl.DataFrame, caps: pl.DataFrame, cfg: config.Config
) -> dict[str, dict[str, Any]]:
    """The scale of each window against K: how much excess there was, and the most
    that K units could absorb even if they could move every day to wherever the
    excess was (within each county's cap). No weekly policy can do better."""
    out: dict[str, dict[str, Any]] = {}
    for w in capacity.windows(cfg):
        h = held.filter(pl.col("window") == w.name)
        c = caps.filter(pl.col("window") == w.name)
        k = capacity.surge_units(c, cfg.allocate.primary_k_share)
        caps_i = capacity.unit_caps(c, cfg.allocate.cap_ratio)
        per_day = (
            h.join(caps_i, on="county")
            .group_by("date")
            .agg(
                pl.col("unmet_no_units").sum().alias("excess"),
                pl.min_horizontal("unmet_no_units", "cap").sum().alias("reachable"),
            )
            .with_columns(pl.min_horizontal("reachable", pl.lit(float(k))).alias("absorbable"))
        )
        out[w.name] = {
            "decisions": len(w.decisions),
            "held_start": w.held_start.isoformat(),
            "held_end": w.held_end.isoformat(),
            "held_days": (w.held_end - w.held_start).days + 1,
            "normal_capacity": _num(c["capacity"].sum()),
            "k_primary": k,
            "counties_over_capacity": int(
                h.filter(pl.col("demand") > pl.col("capacity"))["county"].n_unique()
            ),
            "unmet_patient_days_no_units": _num(h["unmet_no_units"].sum()),
            "k_absorbable_bound": _num(per_day["absorbable"].sum()),
            "peak_daily_excess": _num(per_day["excess"].max()),
            "days_excess_above_k": int((per_day["excess"] > k).sum()),
            "zero_capacity_counties": sorted(c.filter(pl.col("capacity") == 0)["county"]),
        }
    return out
