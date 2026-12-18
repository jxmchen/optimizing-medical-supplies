"""Raw files -> two tidy tables.

`counties`: one row per California county (58): FIPS, 2020 population, SVI
percentile, licensed ICU beds, and whether it reports hospital data.

`daily`: one row per hospital-reporting county (56) and day, from the first
day of hospital data to the end of the study: COVID ICU patients (confirmed,
suspected), available ICU beds, demand as the analysis plan defines it, and
cumulative and new cases and deaths. Days a county didn't report stay in the
grid with nulls; nothing is filled in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from .. import config
from . import DataError

# HCAI bed types counted as licensed adult intensive care. Pediatric, neonatal and
# burn units are left out: the analysis is about adult COVID ICU patients.
ICU_BED_TYPES = ("INTENSIVE CARE", "CORONARY CARE")
SVI_MISSING = -999.0
READ_ERRORS = (
    pl.exceptions.ComputeError,
    pl.exceptions.SchemaError,
    pl.exceptions.ColumnNotFoundError,
    pl.exceptions.InvalidOperationError,
)


def study_end(cfg: config.Config) -> date:
    """The last day any decision's held days reach, over all windows and leads."""
    a = cfg.allocate
    last = max(end for _, end in cfg.periods.windows().values())
    return last + timedelta(days=max(a.lead_days, *a.lead_days_alt) + a.hold_days - 1)


@dataclass
class Tidy:
    daily: pl.DataFrame
    counties: pl.DataFrame
    # raw-data facts for the checks (row counts, oddities found and how they were handled)
    notes: dict[str, Any] = field(default_factory=dict)


def _read_csv(path: Path, columns: tuple[str, ...], **kwargs: Any) -> pl.DataFrame:
    """Reads a raw file as text columns; a missing file or column is a DataError."""
    if not path.exists():
        raise DataError(f"{path.name} is missing: run `uv run medsupply download`")
    try:
        df = pl.read_csv(path, infer_schema_length=0, **kwargs)
    except READ_ERRORS as e:
        raise DataError(f"{path.name} can't be read: {e}") from e
    df = df.rename({c: c.lstrip("\ufeff") for c in df.columns})
    missing = sorted(set(columns) - set(df.columns))
    if missing:
        raise DataError(f"{path.name} lacks columns {missing}")
    return df


def _count(name: str) -> pl.Expr:
    return pl.col(name).str.strip_chars().cast(pl.Int64, strict=False)


def _unparsable(raw: pl.DataFrame, parsed: pl.DataFrame, pairs: dict[str, str]) -> dict[str, int]:
    """Values present in the raw text that didn't parse."""
    return {
        new: int((parsed[new].is_null() & (raw[old].str.strip_chars() != "")).sum())
        for old, new in pairs.items()
    }


HOSPITAL_COLUMNS = {
    "icu_covid_confirmed_patients": "icu_confirmed",
    "icu_suspected_covid_patients": "icu_suspected",
    "icu_available_beds": "icu_available",
}


def read_hospital(path: Path, end: date) -> tuple[pl.DataFrame, dict[str, Any]]:
    raw = _read_csv(path, ("county", "todays_date", *HOSPITAL_COLUMNS))
    df = raw.select(
        pl.col("county").str.strip_chars(),
        pl.col("todays_date").str.to_date("%m/%d/%Y", strict=False).alias("date"),
        *[_count(k).alias(v) for k, v in HOSPITAL_COLUMNS.items()],
    )
    notes: dict[str, Any] = {
        "hospital_bad_dates": int(df["date"].null_count()),
        "hospital_unparsable": _unparsable(raw, df, HOSPITAL_COLUMNS),
    }
    df = df.filter(
        pl.col("date").is_not_null()
        & (pl.col("date") >= config.DATA_START)
        & (pl.col("date") <= end)
    )
    negative = (pl.col("icu_confirmed") < 0) | (pl.col("icu_suspected") < 0)
    notes |= {
        "hospital_rows": df.height,
        "hospital_duplicates": df.height - df.unique(["county", "date"]).height,
        "negative_available_rows": int((df["icu_available"] < 0).sum()),
        "negative_patient_rows": int(df.select(negative.sum()).item()),
    }
    # a negative patient count is a reporting error: treat it as not reported
    df = df.with_columns(
        pl.when(pl.col(c) < 0).then(None).otherwise(pl.col(c)).alias(c)
        for c in ("icu_confirmed", "icu_suspected")
    )
    return df, notes


def read_cases(paths: list[Path]) -> tuple[pl.DataFrame, dict[str, Any]]:
    if not paths:
        raise DataError("no cases-*.csv files: run `uv run medsupply download`")
    columns = ("date", "county", "state", "cases", "deaths")
    raw = pl.concat([_read_csv(p, columns).select(columns) for p in paths]).filter(
        (pl.col("state") == "California") & (pl.col("county") != "Unknown")
    )
    df = raw.select(
        "county",
        pl.col("date").str.to_date("%Y-%m-%d", strict=False),
        _count("cases").alias("cases"),
        _count("deaths").alias("deaths"),
    ).sort("county", "date")
    if df.select(pl.all().null_count()).sum_horizontal().item():
        raise DataError("the cases files have unparsable dates or counts for California")
    dups = df.height - df.unique(["county", "date"]).height
    raw_new = pl.col("cases").diff().over("county").fill_null(pl.col("cases"))
    df = df.with_columns(raw_new.alias("cases_new_raw"))
    drops = int((df["cases_new_raw"] < 0).sum())
    df = df.with_columns(pl.col("cases_new_raw").clip(lower_bound=0).alias("cases_new"))
    notes = {"case_rows": df.height, "case_duplicates": dups, "case_drops_clipped": drops}
    return df.drop("cases_new_raw"), notes


def read_population(path: Path) -> pl.DataFrame:
    columns = ("STATE", "COUNTY", "CTYNAME", "POPESTIMATE2020")
    df = _read_csv(path, columns, encoding="latin1")
    return (
        df.filter((pl.col("STATE").str.zfill(2) == "06") & (pl.col("COUNTY").str.zfill(3) != "000"))
        .select(
            pl.col("CTYNAME").str.strip_suffix(" County").alias("county"),
            ("06" + pl.col("COUNTY").str.zfill(3)).alias("fips"),
            _count("POPESTIMATE2020").alias("population"),
        )
        .sort("county")
    )


def read_svi(path: Path) -> pl.DataFrame:
    df = _read_csv(path, ("FIPS", "RPL_THEMES"))
    rpl = pl.col("RPL_THEMES").str.strip_chars().cast(pl.Float64, strict=False)
    return df.select(
        pl.col("FIPS").str.strip_chars().str.zfill(5).alias("fips"),
        pl.when(rpl == SVI_MISSING).then(None).otherwise(rpl).alias("svi"),
    )


def read_beds(path: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Licensed adult ICU beds by county (upper-case names); every county in the file
    is listed, with 0 where it has no ICU beds, so every name can be checked."""
    columns = ("BED_CAPACITY_TYPE", "BED_CAPACITY", "COUNTY_NAME", "DATA_DATE")
    df = _read_csv(path, columns).with_columns(
        pl.col("COUNTY_NAME").str.strip_chars().alias("county_upper"),
        _count("BED_CAPACITY").alias("beds"),
    )
    if df["beds"].null_count():
        raise DataError(f"{path.name} has unparsable bed counts")
    icu = pl.col("BED_CAPACITY_TYPE").str.strip_chars().is_in(ICU_BED_TYPES)
    out = df.group_by("county_upper").agg(pl.col("beds").filter(icu).sum().alias("icu_licensed"))
    return out, {"beds_snapshot": df["DATA_DATE"].max()}


def build(raw: Path, end: date) -> Tidy:
    hospital, notes = read_hospital(raw / "hospital.csv", end)
    if hospital.height == 0:
        raise DataError("hospital.csv has no rows in the study period")
    cases, case_notes = read_cases(sorted(raw.glob("cases-*.csv")))
    beds, bed_notes = read_beds(raw / "beds.csv")
    notes |= case_notes | bed_notes
    population = read_population(raw / "population.csv")
    reporting = set(hospital["county"].unique())
    counties = (
        population.join(read_svi(raw / "svi.csv"), on="fips", how="left")
        .with_columns(pl.col("county").str.to_uppercase().alias("county_upper"))
        .join(beds, on="county_upper", how="left")
        .drop("county_upper")
        .with_columns(pl.col("county").is_in(sorted(reporting)).alias("reports_hospital"))
    )
    known = set(counties["county"])
    notes["unknown_hospital_counties"] = sorted(reporting - known)
    notes["unknown_case_counties"] = sorted(set(cases["county"]) - known)
    notes["unknown_bed_counties"] = sorted(set(beds["county_upper"]) - {c.upper() for c in known})
    notes["counties_without_beds_rows"] = sorted(
        counties.filter(pl.col("icu_licensed").is_null())["county"]
    )
    counties = counties.with_columns(pl.col("icu_licensed").fill_null(0))
    grid = pl.DataFrame({"county": sorted(reporting)}).join(
        pl.DataFrame({"date": pl.date_range(config.DATA_START, end, eager=True)}), how="cross"
    )
    first_case = cases.group_by("county").agg(pl.col("date").min().alias("first_case"))
    before_first = pl.col("first_case").is_null() | (pl.col("date") < pl.col("first_case"))
    once = hospital.unique(["county", "date"], keep="none")
    daily = (
        grid.join(once, on=["county", "date"], how="left")
        .join(cases, on=["county", "date"], how="left")
        .join(first_case, on="county", how="left")
        .with_columns(
            pl.when(before_first).then(0).otherwise(pl.col(c)).alias(c)
            for c in ("cases", "deaths", "cases_new")
        )
        .with_columns(
            (pl.col("icu_confirmed") + pl.col("icu_suspected").fill_null(0)).alias("demand"),
            pl.col("icu_confirmed").alias("demand_confirmed"),
        )
        .drop("first_case")
        .sort("county", "date")
    )
    return Tidy(daily, counties, notes)
