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
from typing import Any

import polars as pl

from . import allocate, capacity, config, describe, forecast, store, tracking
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


def _forecast_totals(scored: pl.DataFrame, lead: int) -> pl.DataFrame:
    return (
        scored.filter(pl.col("lead_days") == lead)
        .group_by("period", "model")
        .agg(
            pl.col("crps").sum(),
            pl.col("cover50").mean(),
            pl.col("cover90").mean(),
            pl.col("cover90_patients").mean(),
        )
        .sort("period", "crps")
    )


def _cmd_forecast(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("forecast", cfg) as run:
        data = _data(cfg, run)
        p = forecast.panel(data.tables["daily"], data.tables["counties"])
        lead = cfg.allocate.lead_days
        first_dev = forecast.dev_decisions(cfg)[0]
        first_test = capacity.windows(cfg)[0].decisions[0]
        tables, scores, fans = [], [], []
        facts: dict[str, Any] = {}
        for days in (lead, *cfg.allocate.lead_days_alt):
            fc = forecast.make(p, cfg, days)
            tables.append(forecast.table(fc))
            scores.append(forecast.score(fc, cfg))
            if days == lead:
                primary = capacity.windows(cfg)[0].decisions
                fans = [forecast.fan(fc, cfg, m, primary) for m in forecast.MODELS]
            facts[f"lead_{days}"] = {
                "origins": len(fc.origins),
                "capped_forecasts": fc.capped,
                "unconverged_glm_fits": fc.unconverged,
                "pool": {
                    m: [len(forecast.pool(fc, cfg, m, d)) for d in (first_dev, first_test)]
                    for m in forecast.MODELS
                },
            }
        scored = pl.concat(scores)
        chosen = forecast.choose(scored, lead)
        totals = _forecast_totals(scored, lead)
        # Sensitivity, added after scoring and not used for the choice: development
        # dates on which every model had at least 35 past origins (deviation 1's bar).
        full = scored.filter(pl.col("period") == "development").group_by("lead_days", "decision")
        dates = full.agg(pl.col("pool").min().alias("smallest")).filter(pl.col("smallest") >= 35)
        common = _forecast_totals(
            scored.join(dates.select("lead_days", "decision"), on=["lead_days", "decision"]),
            lead,
        )
        facts["chosen"] = chosen
        facts["totals"] = totals.to_dicts()
        facts["development_common_pool"] = {
            "dates": dates.filter(pl.col("lead_days") == lead).height,
            "totals": common.to_dicts(),
            "would_choose": forecast.choose(scored.join(dates.select("lead_days", "decision"),
                                                        on=["lead_days", "decision"]), lead),
        }  # fmt: skip
        path = store.save(
            "forecast",
            cfg,
            {
                "forecasts": pl.concat(tables),
                "scores": scored,
                "totals": totals,
                "fan": pl.concat(fans),
            },
            facts,
            inputs=run.inputs,
        )
        run.output(path)
        run.log(chosen=chosen)
    print(f"model chosen on development CRPS (lead {lead}): {chosen}")
    for row in totals.iter_rows(named=True):
        print(
            f"  {row['period']:<12} {row['model']:<12} CRPS {row['crps']:>10,.0f}   "
            f"cover 50% {row['cover50']:.2f}  90% {row['cover90']:.2f}  "
            f"90% by patients {row['cover90_patients']:.2f}"
        )
    sens = facts["development_common_pool"]
    print(
        f"  sensitivity: on the {sens['dates']} development dates where every model had 35+ "
        f"past origins, the lowest CRPS is {sens['would_choose']} (not used for the choice)"
    )
    for days in (lead, *cfg.allocate.lead_days_alt):
        f = facts[f"lead_{days}"]
        print(
            f"  lead {days}: pools at {first_dev} / {first_test}: {f['pool']}; "
            f"capped forecasts {f['capped_forecasts']}; unconverged GLM fits "
            f"{f['unconverged_glm_fits']}"
        )
    return 0


def _context(
    cfg: config.Config, data: store.Results, fc: store.Results, lead: int
) -> tuple[allocate.Context, Any]:
    """Panel, forecasts at one lead and the inputs every policy needs; SVI in panel order."""
    p = forecast.panel(data.tables["daily"], data.tables["counties"])
    by_name = data.tables["counties"].select("county", "svi")
    ordered = pl.DataFrame({"county": p.counties}).join(by_name, on="county", how="left")
    ctx = allocate.Context(
        p,
        cfg,
        forecast.from_table(fc.tables["forecasts"], lead),
        fc.facts["chosen"],
        allocate.calibrated_share(p, cfg),
    )
    return ctx, ordered["svi"].to_numpy()


def _cmd_allocate(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("allocate", cfg) as run:
        data = _data(cfg, run)
        fc = store.load("forecast", cfg, inputs=run.inputs)
        lead = cfg.allocate.lead_days
        ctx, svi = _context(cfg, data, fc, lead)
        frames: list[pl.DataFrame] = []
        facts: dict[str, Any] = {"chosen": ctx.chosen, "d_cal_share": ctx.d_cal_share}
        for w in capacity.windows(cfg, lead_days=lead):
            s = allocate.setting(
                ctx.panel,
                data.tables["daily"],
                w,
                cfg,
                k_share=cfg.allocate.primary_k_share,
                svi=svi,
            )
            placed = allocate.place_window(s, ctx)
            frames.append(placed)
            # the oracle's idle units would hint at the outcome: left out until step 6
            per = (
                placed.filter(pl.col("policy") != "oracle")
                .group_by("policy", "decision")
                .agg(pl.col("unplaced").first(), (pl.col("units") > 0).sum().alias("counties"))
            )
            facts[w.name] = {
                "k": s.k,
                "unplaced": dict(per.group_by("policy").agg(pl.col("unplaced").sum()).iter_rows()),
                "counties_used": dict(
                    per.group_by("policy").agg(pl.col("counties").mean()).iter_rows()
                ),
            }
        placements = pl.concat(frames)
        path = store.save("allocate", cfg, {"placements": placements}, facts, inputs=run.inputs)
        run.output(path)
    print(
        f"policy (f) uses {ctx.chosen} scenarios; (d-cal) ICU share of 14-day cases "
        f"{ctx.d_cal_share:.4f} (d-lit uses {cfg.allocate.ventilated_share_2020})"
    )
    for w in capacity.windows(cfg):
        f = facts[w.name]
        print(f"{w.name}: K = {f['k']}; counties used per week / units left unplaced")
        for policy in (*allocate.POLICIES, *allocate.POST_HOC):
            if policy == "oracle":
                continue
            print(
                f"  {allocate.LABELS[policy]:<46} {f['counties_used'][policy]:>5.1f}"
                f"   {f['unplaced'][policy]:>6,}"
            )
    return 0


# Stages run by `medsupply all`, in order. (`download` is separate: it needs the network.)
PIPELINE: tuple[str, ...] = ("data", "describe", "forecast", "allocate", "report")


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
    "forecast": (_cmd_forecast, "forecasts, scenarios from past errors, CRPS, model choice"),
    "allocate": (_cmd_allocate, "weekly placements of K units under every policy"),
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
