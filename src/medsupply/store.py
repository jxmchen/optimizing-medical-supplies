"""Saved results: tables (parquet) and facts (JSON) per stage, with a fingerprint.

A stage's results live in data/results/<stage>/: one parquet file per table,
facts.json and meta.json. The fingerprint covers the config, the package
source and the versions of the libraries that compute results, so the report
and the notebook can tell whether saved results still match the code and
settings that would produce them.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from . import config
from .tracking import check_stage, jsonable, versions

SOURCE_DIR = Path(__file__).resolve().parent

# Code that only presents saved results; changing it can't change them. (cli.py is
# not here: its stage commands decide part of what each stage saves.)
PRESENTATION_ONLY = {"report"}
NOT_COMPUTING = {"matplotlib"}  # matplotlib only draws the report


class StaleResultsError(RuntimeError):
    """Saved results are missing or were made with other code, data or settings."""


def fingerprint(cfg: config.Config) -> str:
    h = hashlib.sha256()
    h.update(json.dumps(cfg.as_dict(), sort_keys=True).encode())
    for path in sorted(SOURCE_DIR.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".toml"}:
            continue
        rel = path.relative_to(SOURCE_DIR)
        if rel.parts[0] in PRESENTATION_ONLY or rel.stem in PRESENTATION_ONLY:
            continue
        h.update(rel.as_posix().encode())
        h.update(path.read_bytes())
    # versions of the libraries that compute results (not of dev tools)
    computing = {k: v for k, v in versions().items() if k not in NOT_COMPUTING}
    h.update(json.dumps(computing, sort_keys=True).encode())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class Results:
    stage: str
    tables: dict[str, pl.DataFrame]
    facts: dict[str, Any]
    fingerprint: str
    inputs: dict[str, str]


def results_dir(stage: str) -> Path:
    return config.DATA_DIR / "results" / check_stage(stage)


def _recover(final: Path) -> None:
    """Undoes a swap a crash interrupted: puts back old results, drops half-written ones."""
    for stray in final.parent.glob(f"{final.name}.old-*"):
        if final.exists():
            shutil.rmtree(stray, ignore_errors=True)
        else:
            stray.rename(final)
    for stray in final.parent.glob(f"{final.name}.part-*"):
        shutil.rmtree(stray, ignore_errors=True)


def save(
    stage: str,
    cfg: config.Config,
    tables: dict[str, pl.DataFrame],
    facts: dict[str, Any],
    *,
    inputs: dict[str, str] | None = None,
) -> Path:
    """Writes a stage's results; the old results stay until the new ones are complete.

    `inputs` records what the stage read (e.g. a dataset's checksum) in meta.json.
    """
    for name in tables:
        check_stage(name)
    final = results_dir(stage)
    final.parent.mkdir(parents=True, exist_ok=True)
    _recover(final)
    tag = uuid.uuid4().hex[:8]
    tmp = final.with_name(f"{final.name}.part-{tag}")
    try:
        tmp.mkdir()
        for name, table in tables.items():
            table.write_parquet(tmp / f"{name}.parquet")
        meta = {
            "stage": stage,
            "fingerprint": fingerprint(cfg),
            "tables": sorted(tables),
            "inputs": inputs or {},
        }
        (tmp / "facts.json").write_text(
            json.dumps(jsonable(facts), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (tmp / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    old = final.with_name(f"{final.name}.old-{tag}")
    if final.exists():
        final.rename(old)
    tmp.rename(final)
    shutil.rmtree(old, ignore_errors=True)
    return final


def load(
    stage: str,
    cfg: config.Config,
    *,
    inputs: dict[str, str] | None,
    check: bool = True,
) -> Results:
    """Saved results, refused if stale.

    `inputs` (name -> checksum of the data as it is now, from
    `data.download.checksums()`) is required, so no caller can forget it: results
    made from other data are refused, so a re-download marks them stale. Pass
    None only for a stage that reads no data files.
    """
    path = results_dir(stage)
    _recover(path)
    meta_path = path / "meta.json"
    if not meta_path.exists():
        raise StaleResultsError(f"no saved results for {stage}: run `uv run medsupply all`")
    try:
        meta = json.loads(meta_path.read_text())
        if not {"fingerprint", "tables"} <= set(meta):
            raise KeyError("fingerprint or tables")
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise StaleResultsError(
            f"saved {stage} results are damaged: run `uv run medsupply all`"
        ) from e
    if check and meta["fingerprint"] != fingerprint(cfg):
        raise StaleResultsError(
            f"saved {stage} results are out of date: run `uv run medsupply all` again"
        )
    if check and inputs:
        saved = meta.get("inputs", {})
        changed = sorted(k for k, v in inputs.items() if saved.get(k) != v)
        if changed:
            raise StaleResultsError(
                f"saved {stage} results were made from other data ({', '.join(changed)}): "
                "run `uv run medsupply all` again"
            )
    tables = {name: pl.read_parquet(path / f"{name}.parquet") for name in meta["tables"]}
    facts = json.loads((path / "facts.json").read_text())
    return Results(stage, tables, facts, meta["fingerprint"], meta.get("inputs", {}))
