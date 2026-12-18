"""Public data: download with pinned checksums, tidy into daily county tables, check."""

from __future__ import annotations


class DataError(RuntimeError):
    """A data file is missing, damaged, changed, or fails a check."""
