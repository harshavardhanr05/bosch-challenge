"""Shared helpers for the service tools. Every tool returns {"ok", "error", "data"} and never raises to the caller."""
from __future__ import annotations

import functools
from datetime import datetime, timezone
from typing import Any

import duckdb
import pandas as pd

from logpulse.config import load_config, proc

SEV = {"low": 0, "medium": 1, "high": 2}
MAX_ROWS = 1000


@functools.lru_cache(maxsize=1)
def default_cfg() -> dict:
    return load_config()


def ok(data: Any) -> dict:
    return {"ok": True, "error": None, "data": data}


def fail(e: Exception | str) -> dict:
    return {"ok": False, "error": e if isinstance(e, str) else f"{type(e).__name__}: {e}", "data": None}


def to_window(cfg: dict, t) -> int | None:
    """Accept a window_id (int), a datetime or an ISO string; return a 5-minute window_id."""
    if t is None:
        return None
    if isinstance(t, (int,)) and not isinstance(t, bool):
        return int(t)
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize(timezone.utc)
    return int(ts.timestamp()) // cfg["windows"]["primary_s"]


def parquet(cfg: dict, name: str) -> str:
    return str(proc(cfg) / name).replace("\\", "/")


def con() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect()
    c.execute("SET threads TO 4")
    c.execute("SET TimeZone = 'UTC'")
    return c


def py(v):
    """numpy/pandas scalar -> plain Python (numpy ints break JSON encoding: a real bug from the test project)."""
    if v is None:
        return None
    if isinstance(v, float) and pd.isna(v):
        return None
    if hasattr(v, "item"):
        v = v.item()
    if isinstance(v, pd.Timestamp):
        return v.to_pydatetime()
    if isinstance(v, float) and v != v:
        return None
    return v


def now() -> datetime:
    return datetime.now(timezone.utc)
