"""Run records: what ran, on what, with which settings, and what came out.

Every CLI stage writes data/runs/<run id>/manifest.json with the resolved
config, the checksums of the data read, the git commit (and whether the tree was dirty),
Python and package versions, metrics, output files, timing and status.
This is experiment tracking without a server; an MLflow logger could read
the same fields.
"""

from __future__ import annotations

import json
import math
import platform
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import config
from .config import PROJECT_ROOT, Config

PACKAGES = [
    "numpy",
    "polars",
    "duckdb",
    "pyarrow",
    "scipy",
    "statsmodels",
    "matplotlib",
]


@dataclass
class Run:
    stage: str
    run_id: str
    path: Path
    metrics: dict[str, Any] = field(default_factory=dict)
    outputs: list[str] = field(default_factory=list)
    # checksums of the data files actually read, by name (empty if the stage read none)
    inputs: dict[str, str] = field(default_factory=dict)

    def log(self, **metrics: Any) -> None:
        self.metrics.update(metrics)

    def output(self, path: Path) -> None:
        try:
            self.outputs.append(str(path.resolve().relative_to(PROJECT_ROOT)))
        except ValueError:
            self.outputs.append(str(path))


def git_state(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout.strip()

    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return {"commit": None, "dirty": None}


def versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


STAGE_NAME = re.compile(r"^[a-z][a-z0-9_-]*$")


def check_stage(stage: str) -> str:
    if not STAGE_NAME.match(stage):
        raise ValueError(f"bad stage name {stage!r}")
    return stage


def jsonable(value: Any) -> Any:
    """Plain JSON values: numpy and Polars values to Python, NaN and infinities to null."""
    if isinstance(value, pl.Series):
        value = value.to_list()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, str | int | float | bool) or value is None:
        return value
    return str(value)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(text)
    tmp.replace(path)


@contextmanager
def track(stage: str, cfg: Config, runs_dir: Path | None = None) -> Iterator[Run]:
    """Records one stage; the manifest is written even if the stage fails."""
    check_stage(stage)
    runs_dir = runs_dir or config.RUNS_DIR
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%S%fZ}-{uuid.uuid4().hex[:6]}-{stage}"
    run = Run(stage, run_id, runs_dir / run_id)
    run.path.mkdir(parents=True, exist_ok=False)
    t0 = time.perf_counter()
    status = "failed"
    try:
        yield run
        status = "ok"
    finally:
        # never let a problem writing the record hide the stage's own error
        try:
            manifest = {
                "run_id": run_id,
                "stage": stage,
                "status": status,
                "started_at": started.isoformat(timespec="seconds"),
                "seconds": round(time.perf_counter() - t0, 3),
                "inputs": run.inputs,
                "config": cfg.as_dict(),
                "git": git_state(),
                "versions": versions(),
                "metrics": run.metrics,
                "outputs": run.outputs,
            }
            _write_atomic(
                run.path / "manifest.json",
                json.dumps(jsonable(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n",
            )
        except Exception as e:
            print(f"warning: couldn't write the run record for {stage}: {e}", file=sys.stderr)


def latest(stage: str, runs_dir: Path | None = None) -> dict[str, Any] | None:
    """The newest successful manifest for a stage, if any."""
    check_stage(stage)
    runs_dir = runs_dir or config.RUNS_DIR
    found = []
    for path in runs_dir.glob(f"*-{stage}/manifest.json"):
        try:
            manifest: dict[str, Any] = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("stage") == stage and manifest.get("status") == "ok":
            found.append(manifest)
    return max(found, key=lambda m: m["run_id"]) if found else None
