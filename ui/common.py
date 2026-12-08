"""Shared UI helpers. The UI holds no business logic: it reads the Day 1 Parquet files (cached) and calls services/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from logpulse.config import load_config, proc  # noqa: E402

SEV_COLOR = {"low": "#2e9e5b", "medium": "#e0a100", "high": "#d43c3c"}      # UI-01: green, amber, red + text label
SEV_ICON = {"low": "🟢 low", "medium": "🟠 medium", "high": "🔴 high"}
METRIC_HELP = {   # UI-03: hover definitions, proxies marked as proxies
    "n_lines": "Lines logged in the window.",
    "error_rate": "Error pressure: share of lines at ERROR, SEVERE, FATAL or FAILURE level.",
    "n_corrected": "PROXY for memory/cache pressure: count of corrected ECC/parity error messages (BGL has no memory metric).",
    "n_retry_timeout": "PROXY for response time / slow requests: count of timeout and retry messages (BGL has no latency).",
    "n_new_templates": "Novelty: templates appearing for the first time in the whole log.",
    "n_distinct_nodes": "PROXY for resource spread: distinct hardware locations logging in the window.",
    "n_restart": "Restart, shutdown and start-up messages.",
    "n_warning": "Lines at WARNING level.",
}
CAP_TEXT = {"passed": "Persistent, at least two detectors agree, not a volume-only spike.",
            "not persistent": "Capped at low: no signal in either of the previous two active windows (a one-off blip).",
            "one signal": "Capped at low: only one detector fired; LogPulse needs two to agree.",
            "volume only": "Capped at low: more lines than usual, but error rate, corrected errors, timeouts and new templates stayed flat (a normal spike)."}


@st.cache_resource
def cfg() -> dict:
    return load_config()


@st.cache_data(show_spinner=False)
def read(name: str, columns: tuple | None = None) -> pd.DataFrame:
    p = proc(cfg()) / name
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p, columns=list(columns) if columns else None)


@st.cache_data(show_spinner=False)
def read_json(name: str, folder: str = "processed") -> dict:
    p = (proc(cfg()) / name) if folder == "processed" else (ROOT / folder / name)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def header(title: str):
    st.set_page_config(page_title=f"LogPulse-BGL | {title}", page_icon="📈", layout="wide")
    st.info("**Recommend-only:** LogPulse analyses historical BGL logs and recommends; it never executes actions on any system.", icon="🛡️")  # UI-05
    prof = read_json("profile.json")
    if prof:
        st.caption(f"Data period (UTC): {prof['t_min'][:16]} → {prof['t_max'][:16]} · {replay_label()} · config `{cfg()['config_hash']}`")   # UI-04
    st.title(title)


def replay_label() -> str:
    p = proc(cfg()) / "replay_state.json"
    if not p.exists():
        return "replay off"
    from logpulse.day2 import replay
    s = replay.status()
    return f"replay {'▶ running' if s['running'] else '⏸ paused'} · sim clock {s['sim_now'][:16]} UTC"


def json_col(v):
    if isinstance(v, str) and v[:1] in "[{":
        try:
            return json.loads(v)
        except ValueError:
            return v
    return v


def need(df: pd.DataFrame, what: str) -> bool:
    if df is None or df.empty:
        st.warning(f"No data: {what}. Run `python -m logpulse.run day1` first.")                           # UI-07
        return False
    return True
