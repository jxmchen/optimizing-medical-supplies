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

from . import allocate, backtest, capacity, config, describe, forecast, store, tracking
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
    from .report import figures, results

    out = args.out if getattr(args, "out", None) else config.DOCS_DIR
    inputs = download.checksums()
    saved = {name: store.load(name, cfg, inputs=inputs) for name in figures.CHARTS}
    paths = figures.draw_all(saved, out / "figures")
    (out / "results.md").write_text(results.render(saved, cfg), encoding="utf-8")
    print(f"{len(paths)} figures -> {out / 'figures'}; results -> {out / 'results.md'}")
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


def _backtest_contexts(
    cfg: config.Config, data: store.Results, fc: store.Results, run: backtest.Run,
    cache: dict[tuple[int, str], allocate.Context],
) -> allocate.Context:  # fmt: skip
    """The policies' inputs for a run's lead and demand; confirmed-only forecasts are made here."""
    key = (run.lead_days, run.demand)
    if key not in cache:
        if run.demand == "demand":
            cache[key], _ = _context(cfg, data, fc, run.lead_days)
        else:
            p = forecast.panel(data.tables["daily"], data.tables["counties"], run.demand)
            cache[key] = allocate.Context(
                p,
                cfg,
                forecast.make(p, cfg, run.lead_days),
                fc.facts["chosen"],  # the model stays the one chosen in development
                allocate.calibrated_share(p, cfg),
            )
    return cache[key]


def _cmd_backtest(cfg: config.Config, _: argparse.Namespace) -> int:
    with tracking.track("backtest", cfg) as run:
        data = _data(cfg, run)
        fc = store.load("forecast", cfg, inputs=run.inputs)
        saved = store.load("allocate", cfg, inputs=run.inputs).tables["placements"]
        daily, counties = data.tables["daily"], data.tables["counties"]
        svi = _context(cfg, data, fc, cfg.allocate.lead_days)[1]
        cache: dict[tuple[int, str], allocate.Context] = {}
        outs, comps, settings = [], [], []
        facts: dict[str, Any] = {}
        for r in backtest.runs(cfg):
            ctx = _backtest_contexts(cfg, data, fc, r, cache)
            facts[r.name] = {}
            for w in capacity.windows(cfg, lead_days=r.lead_days):
                normal = (
                    backtest.licensed_capacity(daily, counties, w, cfg, ctx.panel.counties)
                    if r.licensed
                    else None
                )
                s = allocate.setting(
                    ctx.panel, daily, w, cfg, k_share=r.k_share, svi=svi,
                    equity_lambda=r.equity_lambda, baseline_days=r.baseline_days, normal=normal,
                )  # fmt: skip
                if r.name == "primary":  # score exactly what the allocate stage saved
                    placed = saved.filter(pl.col("window") == w.name)
                else:
                    placed = allocate.place_window(s, ctx)
                out = backtest.outcomes(backtest.with_references(placed, s, ctx), s, ctx, svi)
                rows, summary = backtest.compare(out, cfg)
                outs.append(out.with_columns(pl.lit(r.name).alias("run")))
                comps.append(
                    pl.DataFrame(rows).with_columns(
                        pl.lit(r.name).alias("run"), pl.lit(w.name).alias("window")
                    )
                )
                settings.append(
                    {"run": r.name, "window": w.name, "k": s.k, "capacity": float(s.normal.sum())}
                )
                facts[r.name][w.name] = {"k": s.k, **summary}
        h1 = facts["primary"]["primary"]
        facts["h1"] = {
            "holds": h1["interval_below_zero"],
            **{k: h1[k] for k in ("best_simple", "estimate", "lo", "hi")},
        }
        path = store.save(
            "backtest",
            cfg,
            {
                "outcomes": pl.concat(outs),
                "comparisons": pl.concat(comps),
                "settings": pl.DataFrame(settings),
            },
            facts,
            inputs=run.inputs,
        )
        run.output(path)
        run.log(h1_holds=h1["interval_below_zero"], h1_estimate=h1["estimate"])
    _print_backtest(cfg, facts)
    return 0


def _print_backtest(cfg: config.Config, facts: dict[str, Any]) -> None:
    h = facts["primary"]["primary"]
    verdict = "HOLDS" if h["interval_below_zero"] else "is NOT supported"
    print(
        f"H1 {verdict}: (f) minus the best simple rule ({allocate.LABELS[h['best_simple']]}) "
        f"= {h['estimate']:+,.0f} unmet ICU patient-days, 95% interval "
        f"[{h['lo']:+,.0f}, {h['hi']:+,.0f}]; of {h['weeks']} weeks (f) was lower in "
        f"{h['weeks_scenarios_lower']}, tied in {h['weeks_tied']} and higher in "
        f"{h['weeks_scenarios_higher']}; sign-flip p = {h['sign_flip_p_one_sided']:.3f} "
        f"one-sided, {h['sign_flip_p_two_sided']:.3f} two-sided"
    )
    if all(f["d_lit_equals_d_cal"] for f in facts["primary"].values()):
        print(
            "note: (d-lit) and (d-cal) placed units identically: both projections exceed every "
            "cap, so the tie rule (largest projected shortfall) alone decides where (d) goes"
        )
    for name, by_window in facts.items():
        if name == "h1":
            continue
        print(f"{name}:")
        for w in capacity.windows(cfg):
            f = by_window[w.name]
            t = f["totals"]
            gap = "n/a" if f["gap_closed"] is None else f"{f['gap_closed']:.0%}"
            print(
                f"  {w.name:<12} K {f['k']:>4}  none {t['none']:>8,.0f}  best simple "
                f"{t[f['best_simple']]:>8,.0f} ({f['best_simple']})  (f) {t['scenarios']:>8,.0f}"
                f"  (e) {t['point']:>8,.0f}  oracle {t['oracle']:>8,.0f}  "
                f"(f)-best {f['estimate']:>+8,.0f} [{f['lo']:+,.0f}, {f['hi']:+,.0f}]  "
                f"gap closed {gap}"
            )


# Stages run by `medsupply all`, in order. (`download` is separate: it needs the network.)
PIPELINE: tuple[str, ...] = ("data", "describe", "forecast", "allocate", "backtest", "report")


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
    "backtest": (_cmd_backtest, "realized unmet demand, the H1 test and sensitivity runs"),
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
