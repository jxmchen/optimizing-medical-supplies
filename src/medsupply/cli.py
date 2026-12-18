"""Command line: `medsupply <stage>`.

Each stage reads the typed config (configs/default.toml), so every run uses
the same settings unless a flag overrides them. `medsupply all` runs every
stage in order. Stages are added step by step; see docs/analysis_plan.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from . import config, describe, store, tracking
from .data import DataError, checks, download, tidy
from .data.sources import SOURCES

Command = Callable[[config.Config, argparse.Namespace], int]


def _cmd_config(cfg: config.Config, _: argparse.Namespace) -> int:
    print(json.dumps(cfg.as_dict(), indent=2))
    return 0


def _cmd_download(cfg: config.Config, args: argparse.Namespace) -> int:
    with tracking.track("download", cfg) as run:
        got = download.download(args.source, force=args.force)
        run.inputs = got
        run.log(files=len(got))
    for name, digest in got.items():
        print(f"{name}: sha256 {digest[:12]}...")
    return 0


def _cmd_data(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("data", cfg) as run:
        run.inputs = download.checksums()
        end = tidy.study_end(cfg)
        t = tidy.build(download.raw_dir(), end)
        found = checks.run(t, cfg, end)
        run.log(checks=[k.name for k in found], failed=[k.name for k in checks.failed(found)])
        # results are saved only if no fatal check failed: a later stage can never
        # read data that failed its checks
        checks.enforce(found)
        path = store.save(
            "data",
            cfg,
            {
                "daily": t.daily,
                "counties": t.counties,
                "checks": checks.table(found),
                "suspected_by_month": checks.suspected_by_month(t.daily),
            },
            {"study_end": end.isoformat(), **t.notes},
            inputs=run.inputs,
        )
        run.output(path)
    passed = sum(k.ok for k in found)
    print(
        f"{t.daily['county'].n_unique()} counties, {t.daily.height:,} county-days "
        f"through {end}; {passed} of {len(found)} checks passed"
    )
    for k in found:
        if not k.fatal:
            print(f"  note: {k.name}: {k.detail}")
    return 0


def _data(cfg: config.Config, run: tracking.Run) -> store.Results:
    """The tidy tables, refused if the raw files changed since they were built."""
    run.inputs = download.checksums()
    return store.load("data", cfg, inputs=run.inputs)


def _cmd_describe(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("describe", cfg) as run:
        data = _data(cfg, run)
        daily, counties = data.tables["daily"], data.tables["counties"]
        caps = describe.capacity_table(daily, counties, cfg)
        held = describe.held_days(daily, caps, cfg)
        facts = describe.window_facts(held, caps, cfg)
        path = store.save(
            "describe",
            cfg,
            {
                "capacity": caps,
                "statewide": describe.statewide(daily, caps, cfg),
                "held": held,
                "by_county": describe.by_county(held),
                "suspected_by_month": data.tables["suspected_by_month"],
            },
            facts,
            inputs=run.inputs,
        )
        run.output(path)
        run.log(**{f"{k}_unmet": v["unmet_patient_days_no_units"] for k, v in facts.items()})
    for name, f in facts.items():
        print(
            f"{name}: K = {f['k_primary']} units, {f['counties_over_capacity']} counties over "
            f"normal capacity, {f['unmet_patient_days_no_units']:,.0f} unmet ICU patient-days "
            f"with no surge units, at most {f['k_absorbable_bound']:,.0f} absorbable by K"
        )
    return 0


def _cmd_report(cfg: config.Config, args: argparse.Namespace) -> int:
    from .report import figures

    out = args.out if getattr(args, "out", None) else config.DOCS_DIR
    inputs = download.checksums()
    saved = {name: store.load(name, cfg, inputs=inputs) for name in figures.CHARTS}
    paths = figures.draw_all(saved, out / "figures")
    print(f"{len(paths)} figures -> {out / 'figures'}")
    return 0


# Stages run by `medsupply all`, in order. (`download` is separate: it needs the network.)
PIPELINE: tuple[str, ...] = ("data", "describe", "report")


def _cmd_all(cfg: config.Config, args: argparse.Namespace) -> int:
    for name in PIPELINE:
        print(f"== {name}")
        code = STAGES[name][0](cfg, args)
        if code:
            return code
    return 0


STAGES: dict[str, tuple[Command, str]] = {
    "config": (_cmd_config, "print the resolved settings"),
    "download": (_cmd_download, "fetch the public data into data/raw/ and check checksums"),
    "data": (_cmd_data, "tidy daily county tables and check them"),
    "describe": (_cmd_describe, "ICU demand against normal capacity, statewide and by county"),
    "report": (_cmd_report, "figures (light and dark) under docs/"),
    "all": (_cmd_all, "run every stage in order"),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="medsupply", description="Surge ICU capacity allocation for California counties"
    )
    p.add_argument("--config", type=Path, default=config.CONFIG_FILE, help="settings file")
    sub = p.add_subparsers(dest="stage", required=True, metavar="stage")
    for name, (_, help_text) in STAGES.items():
        stage = sub.add_parser(name, help=help_text)
        if name == "download":
            stage.add_argument("--source", action="append", choices=sorted(SOURCES))
            stage.add_argument("--force", action="store_true", help="download again")
        if name in {"report", "all"}:
            stage.add_argument(
                "--out", type=Path, help="write the report here instead of docs/ (CI uses data/)"
            )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        cfg = config.load(args.config)
        return STAGES[args.stage][0](cfg, args)
    except (config.ConfigError, DataError, store.StaleResultsError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
