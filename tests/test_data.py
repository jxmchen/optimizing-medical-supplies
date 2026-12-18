from __future__ import annotations

import email.message
import hashlib
import io
import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from medsupply import cli, config, store
from medsupply.data import DataError, checks, download, sources, tidy

from . import rawdata


@pytest.fixture
def raw(monkeypatch: pytest.MonkeyPatch) -> Path:
    path = download.raw_dir()
    rawdata.write(path, config.load())
    rawdata.pin(monkeypatch, path)
    return path


def _built(raw: Path) -> tidy.Tidy:
    return tidy.build(raw, tidy.study_end(config.load()))


def _failed(t: tidy.Tidy) -> list[str]:
    cfg = config.load()
    return [k.name for k in checks.failed(checks.run(t, cfg, tidy.study_end(cfg)))]


def _rewrite(raw: Path, edit: rawdata.Edit) -> None:
    rawdata.write(raw, config.load(), edit)


# --- study period -------------------------------------------------------------------


def test_the_study_ends_when_the_last_held_day_does() -> None:
    cfg = config.load()
    # last window ends 2022-02-14; longest lead 14 days, then 7 days held
    assert tidy.study_end(cfg) == date(2022, 3, 6)
    shorter = cfg.with_overrides("allocate", lead_days_alt=[10])
    assert tidy.study_end(shorter) == date(2022, 3, 2)


# --- tidy -----------------------------------------------------------------------------


def test_the_synthetic_raw_files_pass_every_check(raw: Path) -> None:
    t = _built(raw)
    assert _failed(t) == []
    assert t.daily["county"].n_unique() == 56
    assert t.counties.height == 58
    assert t.counties.filter(~pl.col("reports_hospital"))["county"].to_list() == [
        "Alpine",
        "Sierra",
    ]


def test_demand_is_confirmed_plus_suspected_with_missing_suspected_as_zero(raw: Path) -> None:
    def blank_suspected(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            for r in rows[:100]:
                r[7] = ""
        return rows

    _rewrite(raw, blank_suspected)
    d = _built(raw).daily
    assert (d["demand"] == d["icu_confirmed"] + d["icu_suspected"].fill_null(0)).all()
    assert d["icu_suspected"].null_count() == 100
    assert (d["demand_confirmed"] == d["icu_confirmed"]).all()


def test_a_negative_patient_count_becomes_missing_and_is_counted(raw: Path) -> None:
    def negative(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            rows[50][7] = "-2"
        return rows

    _rewrite(raw, negative)
    t = _built(raw)
    assert t.notes["negative_patient_rows"] == 1
    assert t.daily["icu_suspected"].null_count() == 1
    assert _failed(t) == []


def test_too_many_negative_counts_fail(raw: Path) -> None:
    def negative(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            for r in rows[: checks.MAX_NEGATIVE_ROWS + 1]:
                r[6] = "-1"
        return rows

    _rewrite(raw, negative)
    assert _failed(_built(raw)) == ["negative patient counts (set to missing)"]


def test_negative_available_beds_are_kept(raw: Path) -> None:
    def over(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            rows[10][8] = "-3"
        return rows

    _rewrite(raw, over)
    t = _built(raw)
    assert t.notes["negative_available_rows"] == 1
    assert t.daily["icu_available"].min() == -3
    assert _failed(t) == []


def test_cases_are_california_only_and_falls_are_clipped(raw: Path) -> None:
    def correction(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "cases":
            for r in rows:
                if r[1] == "Orange" and r[2] == "California" and r[0] == "2020-12-01":
                    r[4] = "3"  # a correction: the running total falls
        return rows

    _rewrite(raw, correction)
    t = _built(raw)
    orange = t.daily.filter(pl.col("county") == "Orange")
    # the Florida Orange County (100,000 cases a day) never leaks in
    assert (orange["cases"] < 100_000).all()
    day = orange.filter(pl.col("date") == date(2020, 12, 1)).row(0, named=True)
    assert day["cases"] == 3
    assert day["cases_new"] == 0
    assert t.notes["case_drops_clipped"] == 1
    assert (t.daily["cases_new"] >= 0).all()


def test_new_cases_count_from_the_running_total(raw: Path) -> None:
    d = _built(raw).daily.filter(pl.col("county") == "Alameda").sort("date")
    # the synthetic running total rises by one a day from 2020-03-01
    assert set(d["cases_new"].to_list()) == {1}
    assert d.row(0, named=True)["cases"] == (config.DATA_START - rawdata.FIRST_CASE).days


def test_days_before_a_county_s_first_case_have_zero_cases(raw: Path) -> None:
    def late(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "cases":
            return [r for r in rows if not (r[1] == "Modoc" and r[0] < "2020-06-01")]
        return rows

    _rewrite(raw, late)
    modoc = _built(raw).daily.filter(pl.col("county") == "Modoc")
    early = modoc.filter(pl.col("date") < date(2020, 6, 1))
    assert early["cases"].unique().to_list() == [0]
    assert early["cases_new"].unique().to_list() == [0]
    assert modoc["cases"].null_count() == 0


def test_licensed_icu_beds_count_intensive_and_coronary_care(raw: Path) -> None:
    c = _built(raw).counties
    assert c.filter(pl.col("county") == "Alameda")["icu_licensed"].item() == 10
    assert c.filter(pl.col("county") == "Alpine")["icu_licensed"].item() == 0


def test_population_and_svi_join_by_fips(raw: Path) -> None:
    c = _built(raw).counties
    assert c.filter(pl.col("county") == "Yuba").row(0, named=True)["svi"] == 1.0
    assert c["population"].min() == 1000


# --- checks that must stop the pipeline --------------------------------------------------


def test_duplicate_days_fail(raw: Path) -> None:
    def dup(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        return [*rows, rows[5]] if name == "hospital.csv" else rows

    _rewrite(raw, dup)
    assert _failed(_built(raw)) == ["no duplicate county-days"]


def test_a_gap_in_the_analysis_period_fails(raw: Path) -> None:
    def gap(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        return [r for r in rows if r[1] != "8/1/2020"] if name == "hospital.csv" else rows

    _rewrite(raw, gap)
    assert _failed(_built(raw)) == ["no missing ICU patient counts from the development start"]


def test_a_gap_before_the_analysis_period_is_only_reported(raw: Path) -> None:
    def early_gap(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        return [r for r in rows if r[1] != "4/10/2020"] if name == "hospital.csv" else rows

    _rewrite(raw, early_gap)
    t = _built(raw)
    assert _failed(t) == []
    cfg = config.load()
    gap = next(
        k for k in checks.run(t, cfg, tidy.study_end(cfg)) if k.name.startswith("no missing ICU")
    )
    assert "56 earlier county-days missing, never read" in gap.detail


def test_a_county_that_starts_reporting_late_is_a_gap(raw: Path) -> None:
    def late(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name != "hospital.csv":
            return rows
        # Sutter's first report is 2020-05-08, a week after the analysis needs it
        return [r for r in rows if not (r[0] == "Sutter" and _before(r[1], date(2020, 5, 8)))]

    _rewrite(raw, late)
    assert _failed(_built(raw)) == ["no missing ICU patient counts from the development start"]


def _before(text: str, day: date) -> bool:
    month, dd, year = (int(x) for x in text.split("/"))
    return date(year, month, dd) < day


def test_data_ending_early_fails(raw: Path) -> None:
    def short(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name != "hospital.csv":
            return rows
        return [
            r for r in rows if not (r[0] == "Yuba" and r[1].startswith("3/") and "2022" in r[1])
        ]

    _rewrite(raw, short)
    failed = _failed(_built(raw))
    assert "hospital data reaches the end of the study for every county" in failed


def test_an_unknown_county_name_fails(raw: Path) -> None:
    def typo(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "beds.csv":
            rows[0][5] = "ALAMEDDA"
        return rows

    _rewrite(raw, typo)
    assert _failed(_built(raw)) == ["county names in every source match the Census list"]


def test_a_missing_svi_fails(raw: Path) -> None:
    def missing(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "svi.csv":
            rows[3][6] = "-999"
        return rows

    _rewrite(raw, missing)
    assert _failed(_built(raw)) == ["every county has an SVI percentile in [0, 1]"]


def test_unparsable_counts_fail(raw: Path) -> None:
    def junk(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            rows[3][6] = "n/a"
        return rows

    _rewrite(raw, junk)
    assert _failed(_built(raw)) == ["dates and counts parse"]


def test_enforce_names_every_failure() -> None:
    found = [
        checks.Check("a", False, True, "x"),
        checks.Check("b", False, False, "y"),
        checks.Check("c", True, True, "z"),
    ]
    with pytest.raises(DataError, match=r"a \(x\)") as e:
        checks.enforce(found)
    assert "b (y)" not in str(e.value)


def test_a_missing_raw_file_is_a_clean_error(raw: Path) -> None:
    (raw / "svi.csv").unlink()
    with pytest.raises(DataError, match="medsupply download"):
        _built(raw)


# --- download -------------------------------------------------------------------------

BODY = b"a,b\n1,2\n3,4\n"


def _fake(files: dict[str, bytes]) -> download.Fetch:
    def fetch(url: str) -> Iterator[bytes]:
        body = files[url]
        yield body[:3]
        yield body[3:]

    return fetch


def _one_source(monkeypatch: pytest.MonkeyPatch, body: bytes, *, frozen: bool) -> sources.File:
    f = sources.File(
        "x.csv", "https://example.org/x.csv", hashlib.sha256(body).hexdigest(), ("a", "b"), 2
    )
    monkeypatch.setattr(sources, "SOURCES", {"x": sources.Source("x", "test", (f,), frozen=frozen)})
    monkeypatch.setattr(download, "SOURCES", sources.SOURCES)
    return f


def test_a_download_is_checked_and_recorded(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _one_source(monkeypatch, BODY, frozen=True)
    got = download.download(fetcher=_fake({f.url: BODY}))
    assert got == {"x.csv": f.sha256}
    assert (download.raw_dir() / "x.csv").read_bytes() == BODY
    assert json.loads((download.raw_dir() / "checksums.json").read_text()) == got
    assert download.checksums() == got
    assert sorted(p.name for p in download.raw_dir().iterdir()) == ["checksums.json", "x.csv"]


def test_a_changed_frozen_file_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _one_source(monkeypatch, BODY, frozen=True)
    with pytest.raises(DataError, match="pinned"):
        download.download(fetcher=_fake({f.url: b"a,b\n9,9\n9,9\n"}))
    assert list(download.raw_dir().iterdir()) == []  # no file, no .part left behind


def test_a_changed_live_file_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _one_source(monkeypatch, BODY, frozen=False)
    new = b"a,b\n5,6\n7,8\n"
    got = download.download(fetcher=_fake({f.url: new}))
    assert got["x.csv"] == hashlib.sha256(new).hexdigest()


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"<html>Service unavailable</html>\n", "not the expected file"),
        (b"a,b\n1,2\n", "only 1 rows"),
    ],
)
def test_a_live_file_that_isnt_data_is_refused(
    monkeypatch: pytest.MonkeyPatch, body: bytes, message: str
) -> None:
    f = _one_source(monkeypatch, BODY, frozen=False)
    with pytest.raises(DataError, match=message):
        download.download(fetcher=_fake({f.url: body}))
    assert list(download.raw_dir().iterdir()) == []


def test_an_interrupted_download_leaves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _one_source(monkeypatch, BODY, frozen=True)

    def broken(url: str) -> Iterator[bytes]:
        yield BODY[:4]
        raise DataError("connection reset")

    with pytest.raises(DataError, match="connection reset"):
        download.download(fetcher=broken)
    assert not (download.raw_dir() / f.name).exists()
    assert list(download.raw_dir().iterdir()) == []


def test_a_good_file_on_disk_is_not_fetched_again(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _one_source(monkeypatch, BODY, frozen=True)
    download.download(fetcher=_fake({f.url: BODY}))

    def no_network(url: str) -> Iterator[bytes]:
        raise AssertionError("fetched again")

    download.download(fetcher=no_network)
    with pytest.raises(AssertionError, match="fetched again"):
        download.download(fetcher=no_network, force=True)


def test_a_damaged_file_on_disk_is_fetched_again(monkeypatch: pytest.MonkeyPatch) -> None:
    f = _one_source(monkeypatch, BODY, frozen=True)
    download.raw_dir().mkdir(parents=True, exist_ok=True)
    (download.raw_dir() / "x.csv").write_bytes(b"truncated")
    with pytest.raises(DataError, match="pinned checksum"):
        download.checksums()
    download.download(fetcher=_fake({f.url: BODY}))
    assert download.checksums() == {"x.csv": f.sha256}


def test_checksums_name_a_missing_file(monkeypatch: pytest.MonkeyPatch) -> None:
    _one_source(monkeypatch, BODY, frozen=True)
    with pytest.raises(DataError, match="medsupply download"):
        download.checksums()


def test_unknown_sources_are_refused() -> None:
    with pytest.raises(DataError, match="unknown sources"):
        download.download(["nope"])


def test_an_explicit_default_port_is_dropped() -> None:
    assert download._normalized("https://s3.amazonaws.com:443/b/k?x=1") == (
        "https://s3.amazonaws.com/b/k?x=1"
    )
    assert download._normalized("https://h.org:8443/a") == "https://h.org:8443/a"
    assert download._normalized("https://[::1]:443/a") == "https://[::1]/a"


class _Response(io.BytesIO):
    pass


def _redirect(url: str, location: str, code: int = 302) -> urllib.error.HTTPError:
    headers = email.message.Message()
    headers["Location"] = location
    return urllib.error.HTTPError(url, code, "redirect", headers, None)


def test_redirects_are_followed_and_normalized() -> None:
    seen: list[str] = []

    def open_url(request: urllib.request.Request) -> _Response:
        seen.append(request.full_url)
        if len(seen) == 1:
            raise _redirect(request.full_url, "https://s3.example.com:443/signed?sig=1")
        if len(seen) == 2:
            raise _redirect(request.full_url, "/relative?sig=2", 307)
        assert request.get_header("User-agent") == download.USER_AGENT
        return _Response(b"data")

    body = b"".join(download.fetch("https://data.example.gov/f.csv", open_url))
    assert body == b"data"
    assert seen == [
        "https://data.example.gov/f.csv",
        "https://s3.example.com/signed?sig=1",
        "https://s3.example.com/relative?sig=2",
    ]


def test_a_redirect_to_plain_http_is_refused() -> None:
    def open_url(request: urllib.request.Request) -> _Response:
        raise _redirect(request.full_url, "http://evil.example.com/f.csv")

    with pytest.raises(DataError, match="non-https"):
        b"".join(download.fetch("https://data.example.gov/f.csv", open_url))


def test_endless_redirects_stop() -> None:
    def open_url(request: urllib.request.Request) -> _Response:
        raise _redirect(request.full_url, request.full_url)

    with pytest.raises(DataError, match="too many redirects"):
        b"".join(download.fetch("https://data.example.gov/f.csv", open_url))


def test_an_http_error_is_a_clean_error() -> None:
    def open_url(request: urllib.request.Request) -> _Response:
        raise urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", email.message.Message(), None
        )

    with pytest.raises(DataError, match=r"download failed \(403\)"):
        b"".join(download.fetch("https://data.example.gov/f.csv", open_url))


def test_plain_http_is_refused() -> None:
    with pytest.raises(DataError, match="non-https"):
        b"".join(download.fetch("http://example.org/x.csv"))


def test_every_pinned_source_is_https_with_a_full_checksum_and_content_rules() -> None:
    for source in sources.SOURCES.values():
        for f in source.files:
            assert f.url.startswith("https://")
            assert "/master/" not in f.url  # pinned to a commit, not a branch
            assert len(f.sha256) == 64
            int(f.sha256, 16)
            assert f.columns
            assert f.min_rows >= 58


# --- the data stage ------------------------------------------------------------------------


def test_the_data_stage_saves_tables_and_checks(
    raw: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["data"]) == 0
    out = capsys.readouterr().out
    cfg = config.load()
    r = store.load("data", cfg, inputs=download.checksums())
    n = r.tables["checks"].height
    assert f"{n} of {n} checks passed" in out
    assert set(r.tables) == {"daily", "counties", "checks", "suspected_by_month"}
    assert r.facts["study_end"] == "2022-03-06"
    assert r.tables["checks"]["ok"].all()


def test_the_data_stage_stops_on_a_failed_check(
    raw: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def dup(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        return [*rows, rows[5]] if name == "hospital.csv" else rows

    _rewrite(raw, dup)
    rawdata.pin(monkeypatch, raw)
    assert cli.main(["data"]) == 1
    assert "no duplicate county-days" in capsys.readouterr().err
    # nothing a later stage could load
    with pytest.raises(store.StaleResultsError, match="no saved results"):
        store.load("data", config.load(), inputs=download.checksums())


def test_saved_data_goes_stale_when_a_file_changes(
    raw: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert cli.main(["data"]) == 0
    before = download.checksums()

    def more_beds(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "beds.csv":
            rows[0][4] = "9"
        return rows

    _rewrite(raw, more_beds)  # the live register changed; its pin is not enforced
    after = download.checksums()
    assert after["beds.csv"] != before["beds.csv"]
    with pytest.raises(store.StaleResultsError, match=r"other data \(beds.csv\)"):
        store.load("data", config.load(), inputs=after)


# --- the real files' quirks ---------------------------------------------------------------


def test_blank_fields_inside_a_county_s_run_count_as_missing(raw: Path) -> None:
    def blank(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":  # the Sutter pattern: rows present, ICU fields empty
            for r in rows:
                if r[0] == "Sutter" and r[1] in {"6/2/2020", "6/3/2020"}:
                    r[6] = r[7] = r[8] = ""
        return rows

    _rewrite(raw, blank)
    t = _built(raw)
    assert _failed(t) == ["no missing ICU patient counts from the development start"]
    assert t.daily["demand"].null_count() == 2


def test_missing_available_beds_outside_baselines_is_only_reported(raw: Path) -> None:
    def no_available(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            for r in rows:
                if r[0] == "Modoc" and r[1].startswith("6/") and r[1].endswith("2020"):
                    r[8] = ""
        return rows

    _rewrite(raw, no_available)
    t = _built(raw)
    assert _failed(t) == []
    cfg = config.load()
    found = checks.run(t, cfg, tidy.study_end(cfg))
    note = next(k for k in found if k.name.startswith("available ICU beds missing"))
    assert note.detail.startswith("30 county-days")


def test_missing_available_beds_in_a_capacity_baseline_fails(raw: Path) -> None:
    def no_available(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":
            for r in rows:
                if r[0] == "Modoc" and r[1] == "10/15/2020":
                    r[8] = ""
        return rows

    _rewrite(raw, no_available)
    assert _failed(_built(raw)) == [
        "every capacity baseline day has ICU patients and available beds"
    ]


def test_capacity_baselines_end_on_the_last_observed_day() -> None:
    windows = checks.baseline_days(config.load(), 56)
    assert windows["primary"] == (date(2020, 9, 7), date(2020, 11, 1))


def test_rows_after_the_study_are_ignored(raw: Path) -> None:
    def later(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "hospital.csv":  # the real file runs to 2024, with duplicates there
            return [*rows, ["Yuba", "5/1/2024", "", "", "", "", "1", "", "12"]] * 1 + [
                ["Yuba", "5/1/2024", "", "", "", "", "2", "", "12"]
            ]
        return rows

    _rewrite(raw, later)
    t = _built(raw)
    assert t.daily["date"].max() == tidy.study_end(config.load())
    assert _failed(t) == []


def test_unpadded_fips_still_join(raw: Path) -> None:
    def unpadded(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "svi.csv":
            for r in rows:
                r[4] = r[4].lstrip("0")
        return rows

    _rewrite(raw, unpadded)
    t = _built(raw)
    assert t.counties["svi"].null_count() == 0
    assert _failed(t) == []


def test_a_cases_file_with_junk_is_a_clean_error(raw: Path) -> None:
    def junk(name: str, rows: rawdata.Rows) -> rawdata.Rows:
        if name == "cases":
            rows[10][4] = "lots"
        return rows

    _rewrite(raw, junk)
    with pytest.raises(DataError, match="unparsable"):
        _built(raw)


def test_a_beds_file_without_its_columns_is_a_clean_error(raw: Path) -> None:
    (raw / "beds.csv").write_text("<html>error</html>\n")
    with pytest.raises(DataError, match="lacks columns"):
        _built(raw)
