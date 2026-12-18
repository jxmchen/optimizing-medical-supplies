"""Checks on the tidy tables: hard failures stop the pipeline, the rest are reported.

Every check is a row in the `checks` table the data stage saves, so the report
shows what was found and how it was handled, not just that nothing failed.
Checks look at structure (coverage, gaps, duplicates, parsing), never at how
large demand was in the test windows.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import polars as pl

from .. import config
from . import DataError
from .tidy import Tidy

CA_COUNTIES = 58
# Counties without a hospital (and so without hospital data).
NO_HOSPITAL = {"Alpine", "Sierra"}
# Negative patient counts (set to missing) tolerated before the data is distrusted.
MAX_NEGATIVE_ROWS = 10
# A day-to-day change in demand larger than both of these is flagged (not changed).
JUMP_PATIENTS = 10
JUMP_SHARE = 0.5


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    fatal: bool
    detail: str


def baseline_days(cfg: config.Config, days: int) -> dict[str, tuple[date, date]]:
    """Each test window's capacity baseline: `days` days ending on its first last-observed date."""
    lag = cfg.forecast.report_lag_days
    out = {}
    for name, (start, _) in cfg.periods.windows().items():
        last = start - timedelta(days=lag)
        out[name] = (last - timedelta(days=days - 1), last)
    return out


def _in(d: pl.DataFrame, lo: date, hi: date) -> pl.DataFrame:
    return d.filter(pl.col("date").is_between(lo, hi))


def suspected_by_month(daily: pl.DataFrame) -> pl.DataFrame:
    """How suspected-patient reporting faded: share of reported days without it."""
    return (
        daily.filter(pl.col("icu_confirmed").is_not_null())
        .group_by(pl.col("date").dt.truncate("1mo").alias("month"))
        .agg(pl.col("icu_suspected").is_null().mean().alias("suspected_missing_share"))
        .sort("month")
    )


def run(t: Tidy, cfg: config.Config, end: date) -> list[Check]:
    n, d, c = t.notes, t.daily, t.counties
    needed = date.fromisoformat(cfg.periods.dev_start)
    analysed = _in(d, needed, end)
    gaps = analysed.filter(pl.col("icu_confirmed").is_null())
    gap_counties = sorted(set(gaps["county"]))
    last_day = (
        d.filter(pl.col("icu_confirmed").is_not_null()).group_by("county").agg(pl.col("date").max())
    )
    short = sorted(last_day.filter(pl.col("date") < end)["county"])
    absent = set(c["county"]) - set(d["county"])
    unknown = (
        n["unknown_hospital_counties"] + n["unknown_case_counties"] + n["unknown_bed_counties"]
    )
    baseline_gaps = {
        name: _in(d, lo, hi)
        .filter(pl.col("icu_confirmed").is_null() | pl.col("icu_available").is_null())
        .height
        for name, (lo, hi) in baseline_days(cfg, cfg.capacity.baseline_days).items()
    }
    no_available = analysed.filter(
        pl.col("icu_confirmed").is_not_null() & pl.col("icu_available").is_null()
    )
    no_suspected = {
        name: _in(d, lo, hi)
        .filter(pl.col("icu_confirmed").is_not_null() & pl.col("icu_suspected").is_null())
        .height
        for name, (lo, hi) in cfg.periods.windows().items()
    }
    previous = pl.col("demand").shift().over("county")
    jumps = analysed.filter(
        ((pl.col("demand") - previous).abs() > JUMP_PATIENTS)
        & ((pl.col("demand") - previous).abs() > JUMP_SHARE * previous)
    )
    dev = _in(d, needed, date.fromisoformat(cfg.periods.dev_end))
    no_icu = set(c.filter(pl.col("icu_licensed") == 0)["county"])
    no_icu_with_patients = sorted(
        set(dev.filter(pl.col("county").is_in(sorted(no_icu)) & (pl.col("demand") > 0))["county"])
    )
    case_gaps = analysed["cases"].null_count()
    return [
        Check(
            "58 California counties, each with a FIPS code and a population",
            c.height == CA_COUNTIES
            and c["fips"].null_count() == 0
            and c["population"].null_count() == 0
            and bool((c["population"] > 0).all()),
            True,
            f"{c.height} counties",
        ),
        Check(
            "every county has an SVI percentile in [0, 1]",
            c["svi"].null_count() == 0 and bool(c["svi"].is_between(0, 1).all()),
            True,
            f"{c['svi'].null_count()} missing",
        ),
        Check(
            "hospital data covers every county with a hospital",
            absent == NO_HOSPITAL,
            True,
            f"no hospital data: {sorted(absent)}",
        ),
        Check(
            "county names in every source match the Census list",
            not unknown,
            True,
            f"unmatched: {unknown}",
        ),
        Check(
            "no duplicate county-days",
            n["hospital_duplicates"] == 0 and n["case_duplicates"] == 0,
            True,
            f"hospital {n['hospital_duplicates']}, cases {n['case_duplicates']}",
        ),
        Check(
            "dates and counts parse",
            n["hospital_bad_dates"] == 0 and not any(n["hospital_unparsable"].values()),
            True,
            f"bad dates {n['hospital_bad_dates']}, unparsable {n['hospital_unparsable']}",
        ),
        Check(
            "negative patient counts (set to missing)",
            n["negative_patient_rows"] <= MAX_NEGATIVE_ROWS,
            True,
            f"{n['negative_patient_rows']} rows (at most {MAX_NEGATIVE_ROWS} allowed)",
        ),
        Check(
            "hospital data reaches the end of the study for every county",
            not short,
            True,
            f"ends early: {short}" if short else f"through {end}",
        ),
        Check(
            "no missing ICU patient counts from the development start",
            gaps.height == 0,
            True,
            f"{gaps.height} county-days from {needed} ({', '.join(gap_counties) or 'none'}); "
            f"{d.filter(pl.col('date') < needed)['icu_confirmed'].null_count()} earlier "
            "county-days missing, never read",
        ),
        Check(
            "no missing cases after a county's first case",
            case_gaps == 0,
            True,
            f"{case_gaps} county-days",
        ),
        Check(
            "every capacity baseline day has ICU patients and available beds",
            not any(baseline_gaps.values()),
            True,
            ", ".join(f"{k}: {v} gaps" for k, v in baseline_gaps.items()),
        ),
        Check(
            "available ICU beds missing where patients are reported",
            True,
            False,
            f"{no_available.height} county-days from {needed}, in "
            f"{no_available['county'].n_unique()} counties; outside every capacity baseline",
        ),
        Check(
            "suspected patients missing where confirmed are reported (demand = confirmed)",
            True,
            False,
            ", ".join(f"{k}: {v} county-days" for k, v in no_suspected.items())
            + "; monthly shares in the suspected_by_month table",
        ),
        Check(
            "negative available ICU beds (a county over its staffed capacity)",
            True,
            False,
            f"{n['negative_available_rows']} rows; kept: demand + available is still "
            "the staffed room for COVID patients",
        ),
        Check(
            f"day-to-day demand jumps over {JUMP_PATIENTS} patients and {JUMP_SHARE:.0%}",
            True,
            False,
            f"{jumps.height} county-days from {needed}; kept as reported",
        ),
        Check(
            "counties with no licensed ICU beds that had ICU patients in development",
            True,
            False,
            ", ".join(no_icu_with_patients) or "none",
        ),
        Check(
            "cumulative case counts that fall (reporting corrections)",
            True,
            False,
            f"{n['case_drops_clipped']} county-days; new cases set to 0 on those days",
        ),
        Check(
            "HCAI bed snapshot date",
            True,
            False,
            f"{n['beds_snapshot']} (a live register: present-day licensing, a reference only); "
            f"not in the register: {', '.join(n['counties_without_beds_rows']) or 'none'}",
        ),
    ]


def table(checks: list[Check]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "check": [k.name for k in checks],
            "ok": [k.ok for k in checks],
            "fatal": [k.fatal for k in checks],
            "detail": [k.detail for k in checks],
        }
    )


def failed(checks: list[Check]) -> list[Check]:
    return [k for k in checks if k.fatal and not k.ok]


def enforce(checks: list[Check]) -> None:
    bad = failed(checks)
    if bad:
        raise DataError("data checks failed: " + "; ".join(f"{k.name} ({k.detail})" for k in bad))
