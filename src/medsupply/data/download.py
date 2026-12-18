"""Downloads the sources into data/raw/, checking each file.

A download streams to a temporary file while it is hashed, then must have the
expected header columns and enough rows, and (for frozen sources) the pinned
SHA-256. Only then is it renamed into place, so an interrupted or bad download
never leaves a half or wrong file behind. A file already on disk that passes
is not downloaded again.
"""

from __future__ import annotations

import csv
import hashlib
import json
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .. import config
from . import DataError
from .sources import SOURCES, File, Source

USER_AGENT = "medsupply-data/0.2"
CHUNK = 1 << 20
MAX_REDIRECTS = 5
REDIRECTS = {301, 302, 303, 307, 308}
Fetch = Callable[[str], Iterator[bytes]]


# sends one request without following redirects; returns a readable response
Open = Callable[[urllib.request.Request], Any]


def raw_dir() -> Path:
    return config.DATA_DIR / "raw"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


def _normalized(url: str) -> str:
    """Drops an explicit default port: data.chhs.ca.gov redirects to S3 links signed
    for the bare host, which refuse a request whose Host header carries ':443'."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme == "https" and parts.netloc.endswith(":443"):
        parts = parts._replace(netloc=parts.netloc.removesuffix(":443"))
    return urllib.parse.urlunsplit(parts)


def fetch(url: str, open_url: Open | None = None) -> Iterator[bytes]:
    """The body at url in chunks, following redirects by hand (see _normalized).

    Every hop must be https.
    """
    if open_url is None:
        opener = urllib.request.build_opener(_NoRedirect)

        def open_url(request: urllib.request.Request) -> Any:
            return opener.open(request, timeout=300)

    for _ in range(MAX_REDIRECTS + 1):
        if urllib.parse.urlsplit(url).scheme != "https":
            raise DataError(f"refusing a non-https URL: {url}")
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310 - https only, checked above
        try:
            response = open_url(request)
        except urllib.error.HTTPError as e:
            location = e.headers.get("Location") if e.headers else None
            e.close()
            if e.code in REDIRECTS and location:
                url = _normalized(urllib.parse.urljoin(url, location))
                continue
            raise DataError(f"download failed ({e.code}): {url}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            raise DataError(f"download failed ({e}): {url}") from e
        with response:
            while block := response.read(CHUNK):
                yield block
        return
    raise DataError(f"too many redirects: {url}")


def check_content(path: Path, file: File) -> None:
    """The file has the expected header columns and at least `min_rows` data rows."""
    with path.open("rb") as f:
        header = f.readline().decode("latin1").lstrip("\ufeff\u00ef\u00bb\u00bf")
        rows = sum(1 for line in f if line.strip())
    columns = next(csv.reader([header]), [])
    missing = [c for c in file.columns if c not in columns]
    if missing:
        raise DataError(f"{file.name}: not the expected file (no columns {missing})")
    if rows < file.min_rows:
        raise DataError(f"{file.name}: only {rows} rows, expected at least {file.min_rows}")


def _get(source: Source, file: File, fetcher: Fetch, *, force: bool) -> str:
    path = raw_dir() / file.name
    if path.exists() and not force:
        digest = sha256(path)
        if digest == file.sha256 or not source.frozen:
            check_content(path, file)
            return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    h = hashlib.sha256()
    try:
        with tmp.open("wb") as out:
            for block in fetcher(file.url):
                h.update(block)
                out.write(block)
        digest = h.hexdigest()
        if source.frozen and digest != file.sha256:
            raise DataError(
                f"{file.name}: checksum {digest[:12]}... is not the pinned "
                f"{file.sha256[:12]}...; the download is damaged or the archive changed"
            )
        check_content(tmp, file)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


def _write_json(path: Path, data: dict[str, str]) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def download(
    names: list[str] | None = None, *, fetcher: Fetch = fetch, force: bool = False
) -> dict[str, str]:
    """Makes sure every file is on disk; returns name -> checksum (also saved)."""
    unknown = set(names or []) - set(SOURCES)
    if unknown:
        raise DataError(f"unknown sources: {sorted(unknown)}")
    out: dict[str, str] = {}
    for name in names or list(SOURCES):
        source = SOURCES[name]
        for file in source.files:
            out[file.name] = _get(source, file, fetcher, force=force)
    record = raw_dir() / "checksums.json"
    saved = json.loads(record.read_text()) if record.exists() else {}
    _write_json(record, saved | out)
    return out


def checksums() -> dict[str, str]:
    """Checksums of the raw files on disk, checked against the pins.

    Refuses missing files and changed frozen files, so a stage never reads data
    other than what `medsupply download` fetched and checked.
    """
    out: dict[str, str] = {}
    for source in SOURCES.values():
        for file in source.files:
            path = raw_dir() / file.name
            if not path.exists():
                raise DataError(f"{file.name} is missing: run `uv run medsupply download`")
            digest = sha256(path)
            if source.frozen and digest != file.sha256:
                raise DataError(f"{file.name} doesn't match its pinned checksum: download again")
            out[file.name] = digest
    return out
