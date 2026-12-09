"""Small JSON helpers shared by the API routes."""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from typing import Any

import pandas as pd


def jsonable(value: Any) -> Any:
    """Convert pandas/numpy/datetime values into plain JSON types."""
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp, datetime)):
        if pd.isna(value):
            return None
        return iso(value)
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float):
        return None if math.isnan(value) or math.isinf(value) else value
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return jsonable(value.item())
        except (ValueError, TypeError):
            pass
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def records(df: pd.DataFrame, columns: list[str] | None = None) -> list[dict]:
    """DataFrame -> list of JSON-safe dicts."""
    if df is None or df.empty:
        return []
    if columns:
        df = df[[c for c in columns if c in df.columns]]
    return [
        {k: jsonable(v) for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]


def iso(dt: datetime | None) -> str | None:
    """ISO-8601 with an explicit offset. SQLite returns naive datetimes that
    were written as UTC, so naive values are tagged as UTC rather than being
    misread as local time by the browser."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.isoformat()
