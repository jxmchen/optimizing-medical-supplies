# Optimizing medical supplies: surge ICU capacity for California counties

*A 2026 rebuild of a 2020 team entry to the MSBA COVID-19 Analytics Challenge. The rebuild is in progress; the 2020 notebooks, Tableau workbook and write-up are kept unchanged in [`original-2020/`](original-2020/).*

**The question.** In a surge, the state holds a fixed number of surge ICU units (staffed, ventilator-equipped ICU beds) to place across counties a week ahead, before it knows where demand will land. Which placement leaves the fewest ICU patient-days above normal capacity, and does it beat the simple rules a state would actually use?

The plan, written before any results, is in [`docs/analysis_plan.md`](docs/analysis_plan.md).

## Setup

```bash
uv sync
uv run medsupply download   # about 140 MB of public data into data/raw/, checksums verified
uv run medsupply data       # tidy daily county tables and the data checks
```

Nothing under `data/` is committed. Every file is fetched from its publisher and checked against a pinned SHA-256 (see `src/medsupply/data/sources.py`).
