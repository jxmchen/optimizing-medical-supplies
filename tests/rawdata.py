"""A small synthetic copy of the raw files, in the publishers' formats.

Tests write it into the temporary data/raw/ and pin its checksums, so the
download, tidy and check code runs end to end without the network. Counts are
made up; only the shapes, names and quirks of the real files are kept.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest

from medsupply import config
from medsupply.data import sources, tidy

COUNTIES = [
    "Alameda", "Alpine", "Amador", "Butte", "Calaveras", "Colusa", "Contra Costa",
    "Del Norte", "El Dorado", "Fresno", "Glenn", "Humboldt", "Imperial", "Inyo", "Kern",
    "Kings", "Lake", "Lassen", "Los Angeles", "Madera", "Marin", "Mariposa", "Mendocino",
    "Merced", "Modoc", "Mono", "Monterey", "Napa", "Nevada", "Orange", "Placer", "Plumas",
    "Riverside", "Sacramento", "San Benito", "San Bernardino", "San Diego", "San Francisco",
    "San Joaquin", "San Luis Obispo", "San Mateo", "Santa Barbara", "Santa Clara",
    "Santa Cruz", "Shasta", "Sierra", "Siskiyou", "Solano", "Sonoma", "Stanislaus", "Sutter",
    "Tehama", "Trinity", "Tulare", "Tuolumne", "Ventura", "Yolo", "Yuba",
]  # fmt: skip
NO_HOSPITAL = {"Alpine", "Sierra"}
HOSPITAL_COUNTIES = [c for c in COUNTIES if c not in NO_HOSPITAL]
FIRST_CASE = date(2020, 3, 1)

Rows = list[list[str]]
Edit = Callable[[str, Rows], Rows]


def _fips(county: str) -> str:
    return f"06{2 * COUNTIES.index(county) + 1:03d}"


def _write(path: Path, header: list[str], rows: Rows, encoding: str = "utf-8") -> None:
    with path.open("w", newline="", encoding=encoding) as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def tables(end: date) -> dict[str, tuple[list[str], Rows]]:
    days = (end - config.DATA_START).days + 1
    hospital: Rows = []
    for i, county in enumerate(HOSPITAL_COUNTIES):
        for k in range(days):
            d = config.DATA_START + timedelta(days=k)
            hospital.append(
                [county, f"{d.month}/{d.day}/{d.year}", "", "", "", "",
                 str((i + k) % 7), str(k % 2), str(10 + i % 5)]
            )  # fmt: skip
    cases: Rows = []
    for k in range((date(2022, 12, 31) - FIRST_CASE).days + 1):
        d = FIRST_CASE + timedelta(days=k)
        for county in COUNTIES:
            cases.append([d.isoformat(), county, "California", _fips(county), str(k), "0"])
        cases.append([d.isoformat(), "Orange", "Florida", "12095", "100000", "0"])
        cases.append([d.isoformat(), "Unknown", "California", "", "5", "0"])
    population = [
        ["40", "4", "9", "06", "000", "California", "California", "1", "39000000"],
        # another state's county with a non-ASCII name: the file is latin-1
        ["50", "4", "8", "35", "013", "New Mexico", "Do\u00f1a Ana County", "1", "219000"],
    ]
    population += [
        ["50", "4", "9", "06", _fips(c)[2:], "California", f"{c} County", "1", str(1000 * (i + 1))]
        for i, c in enumerate(COUNTIES)
    ]
    svi = [
        ["06", "CALIFORNIA", "CA", c, _fips(c), f'"{c} County, California"', f"{i / 57:.4f}"]
        for i, c in enumerate(COUNTIES)
    ]
    beds = [
        [
            f"{i:09d}",
            f"HOSPITAL {i}",
            "GENERAL ACUTE CARE HOSPITAL",
            kind,
            n,
            c.upper(),
            "2026-12-17",
        ]
        for i, c in enumerate(HOSPITAL_COUNTIES)
        for kind, n in [("INTENSIVE CARE", "8"), ("CORONARY CARE", "2"), ("PERINATAL", "5")]
    ]
    return {
        "hospital.csv": (
            [
                "county",
                "todays_date",
                "hospitalized_covid_confirmed_patients",
                "hospitalized_suspected_covid_patients",
                "hospitalized_covid_patients",
                "all_hospital_beds",
                "icu_covid_confirmed_patients",
                "icu_suspected_covid_patients",
                "icu_available_beds",
            ],
            hospital,
        ),
        "cases": (["date", "county", "state", "fips", "cases", "deaths"], cases),
        "population.csv": (
            [
                "SUMLEV",
                "REGION",
                "DIVISION",
                "STATE",
                "COUNTY",
                "STNAME",
                "CTYNAME",
                "ESTIMATESBASE2020",
                "POPESTIMATE2020",
            ],
            population,
        ),
        "svi.csv": (
            ["\ufeffST", "STATE", "ST_ABBR", "COUNTY", "FIPS", "LOCATION", "RPL_THEMES"],
            svi,
        ),
        "beds.csv": (
            [
                "FACID",
                "FACNAME",
                "FAC_FDR",
                "BED_CAPACITY_TYPE",
                "BED_CAPACITY",
                "COUNTY_NAME",
                "DATA_DATE",
            ],
            beds,
        ),
    }


def write(raw: Path, cfg: config.Config, edit: Edit | None = None) -> None:
    """Writes the raw files; `edit(name, rows)` can change a table's rows first."""
    raw.mkdir(parents=True, exist_ok=True)
    for name, (header, rows) in tables(tidy.study_end(cfg)).items():
        rows = edit(name, rows) if edit else rows
        if name == "cases":
            for year in (2020, 2021, 2022):
                part = [r for r in rows if r[0].startswith(str(year))]
                _write(raw / f"cases-{year}.csv", header, part)
        else:
            _write(raw / name, header, rows, "latin1" if name == "population.csv" else "utf-8")


def pin(monkeypatch: pytest.MonkeyPatch, raw: Path) -> None:
    """Pins every source to the checksums of the files now in `raw`."""
    for name, source in sources.SOURCES.items():
        files = tuple(
            replace(f, sha256=hashlib.sha256((raw / f.name).read_bytes()).hexdigest())
            for f in source.files
        )
        monkeypatch.setitem(sources.SOURCES, name, replace(source, files=files))
