"""Where each dataset comes from, pinned by URL and SHA-256.

`frozen` sources are archives that no longer change: a different checksum
means the download is damaged or the publisher changed history, and it is
refused. The HCAI bed list is a live register (a dated snapshot); a new
checksum there is accepted and recorded, and marks results made from the old
file stale.
"""

from __future__ import annotations

from dataclasses import dataclass

CHHS = "https://data.chhs.ca.gov/dataset"
# the repository was frozen on 2023-03-24; pinned to that commit, not to a branch
NYT = "https://raw.githubusercontent.com/nytimes/covid-19-data/62ef34cfcb60214be873a38d73619da9ea57d50b"


@dataclass(frozen=True)
class File:
    name: str  # file name under data/raw/
    url: str
    sha256: str
    # a download must have these header columns and at least this many data rows,
    # so an error page or a truncated file is refused even where the checksum may change
    columns: tuple[str, ...] = ()
    min_rows: int = 1


@dataclass(frozen=True)
class Source:
    name: str
    description: str
    files: tuple[File, ...]
    frozen: bool = True


SOURCES: dict[str, Source] = {
    s.name: s
    for s in [
        Source(
            "hospital",
            "CDPH Statewide COVID-19 Hospital County Data (archived)",
            (
                File(
                    "hospital.csv",
                    f"{CHHS}/2df3e19e-9ee4-42a6-a087-9761f82033f6/resource/"
                    "47af979d-8685-4981-bced-96a6b79d3ed5/download/covid19hospitalbycounty.csv",
                    "4e3812ec8514a9561d974750d93b6b7eb0085cbf196d73b50e8ee8de42bcc993",
                    (
                        "county",
                        "todays_date",
                        "icu_covid_confirmed_patients",
                        "icu_suspected_covid_patients",
                        "icu_available_beds",
                    ),
                    30000,
                ),
            ),
        ),
        Source(
            "cases",
            "New York Times COVID-19 county data (frozen March 2023)",
            (
                File(
                    "cases-2020.csv",
                    f"{NYT}/us-counties-2020.csv",
                    "fd98d6c3a062c9e7f0ed10bc7d249601e0b2ee570f76e89d41101ec3aede3f25",
                    ("date", "county", "state", "fips", "cases", "deaths"),
                    100000,
                ),
                File(
                    "cases-2021.csv",
                    f"{NYT}/us-counties-2021.csv",
                    "0241a7b280c2c8d0c748acf61407c93f5299fb24248232c8c82f203cd81b7793",
                    ("date", "county", "state", "fips", "cases", "deaths"),
                    100000,
                ),
                File(
                    "cases-2022.csv",
                    f"{NYT}/us-counties-2022.csv",
                    "aca2381564bc370f71002d8c92efccb67ff5eee2083ada7ed3b8b0466240ac59",
                    ("date", "county", "state", "fips", "cases", "deaths"),
                    100000,
                ),
            ),
        ),
        Source(
            "population",
            "Census Bureau county population estimates, vintage 2023 (2020 base)",
            (
                File(
                    "population.csv",
                    "https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/"
                    "counties/totals/co-est2023-alldata.csv",
                    "38dd59c70ef8067a3d476b6f5039e60f288e2d492015525ba9711faffd12c418",
                    ("STATE", "COUNTY", "CTYNAME", "POPESTIMATE2020"),
                    3000,
                ),
            ),
        ),
        Source(
            "svi",
            "CDC/ATSDR Social Vulnerability Index 2018, California counties",
            (
                File(
                    "svi.csv",
                    "https://svi.cdc.gov/Documents/Data/2018/csv/states_counties/"
                    "California_COUNTY.csv",
                    "0d34b9c6d4ee10a1109fa7119651ea277bc166b368215cc5a1dc404768400080",
                    ("FIPS", "COUNTY", "RPL_THEMES"),
                    58,
                ),
            ),
        ),
        Source(
            "beds",
            "HCAI licensed and certified healthcare facility bed types and counts (live)",
            (
                File(
                    "beds.csv",
                    f"{CHHS}/09b8ad0e-aca6-4147-b78d-bdaad872f30b/resource/"
                    "3ce26934-6cd0-4fb9-8092-4fd96ef4dcbe/download/healthcare_facility_beds.csv",
                    "4150c0bb007c6c10d6262bf9336fce8b8d9dda7a6600ebc7f31bc45bfad44bea",
                    ("BED_CAPACITY_TYPE", "BED_CAPACITY", "COUNTY_NAME", "DATA_DATE"),
                    1000,
                ),
            ),
            frozen=False,
        ),
    ]
}
