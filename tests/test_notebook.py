"""The committed notebook is a clean, complete run of the cells in scripts/build_notebook.py."""

from __future__ import annotations

import re

import nbformat
import pytest

from medsupply import config

NOTEBOOK = config.PROJECT_ROOT / "notebooks" / "medsupply_report.ipynb"


@pytest.fixture(scope="module")
def nb() -> nbformat.NotebookNode:
    node: nbformat.NotebookNode = nbformat.read(NOTEBOOK, as_version=4)  # type: ignore[no-untyped-call]
    return node


def test_executed_top_to_bottom_in_one_run(nb: nbformat.NotebookNode) -> None:
    counts = [c.execution_count for c in nb.cells if c.cell_type == "code"]
    assert counts == list(range(1, len(counts) + 1))


def test_no_errors_or_warnings(nb: nbformat.NotebookNode) -> None:
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.outputs:
            assert out.output_type != "error", cell.source[:80]
            assert not (out.output_type == "stream" and out.name == "stderr"), cell.source[:80]


def test_every_code_cell_has_output(nb: nbformat.NotebookNode) -> None:
    silent = [c.source[:60] for c in nb.cells if c.cell_type == "code" and not c.outputs]
    assert silent == []


def test_loads_saved_results_by_default(nb: nbformat.NotebookNode) -> None:
    assert "RECOMPUTE = False" in nb.cells[1].source


def test_no_local_paths() -> None:
    text = NOTEBOOK.read_text()
    assert not re.search(r"/Users/|/home/|[A-Z]:\\\\|/private/|/tmp/", text)


def test_matches_its_builder(nb: nbformat.NotebookNode) -> None:
    """Same cells, kinds and markdown as scripts/build_notebook.py (code is reformatted)."""
    import importlib.util

    path = config.PROJECT_ROOT / "scripts" / "build_notebook.py"
    spec = importlib.util.spec_from_file_location("build_notebook", path)
    assert spec is not None and spec.loader is not None
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    kinds = ["markdown" if k == "md" else "code" for k, _ in builder.CELLS]
    assert [c.cell_type for c in nb.cells] == kinds
    for cell, (kind, source) in zip(nb.cells, builder.CELLS, strict=True):
        if kind == "md":
            assert cell.source == source
