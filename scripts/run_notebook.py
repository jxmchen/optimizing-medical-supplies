"""Execute the report notebook from scratch into a copy; exit non-zero if any cell fails.

    uv run python scripts/run_notebook.py [OUTPUT]   # default: overwrite the notebook

Pass an output path to execute into a copy and leave the committed notebook unchanged.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NOTEBOOK = Path(__file__).resolve().parent.parent / "notebooks" / "medsupply_report.ipynb"


def main() -> None:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else NOTEBOOK
    nb = nbformat.read(NOTEBOOK, as_version=4)  # type: ignore[no-untyped-call]
    client = NotebookClient(
        nb,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK.parent)}},
    )
    client.execute()
    for cell in nb.cells:  # run timestamps would change the file on every run
        cell.metadata.pop("execution", None)
    nbformat.write(nb, output)  # type: ignore[no-untyped-call]
    print(f"executed {NOTEBOOK.name} -> {output}")


if __name__ == "__main__":
    main()
