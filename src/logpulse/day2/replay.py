"""Replay clock (FR-D2-35): play the BGL history forward at `sim_hour_seconds` real seconds per simulated hour.

State lives in data/processed/replay_state.json so the API and the Streamlit UI (separate processes) share one clock.
Nothing is precomputed per tick: every consumer filters the pipeline outputs to `<= sim_now`, so the UI never shows the future.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from logpulse.day2.common import d2cfg, out_dir

DEFAULT_START = "2005-12-17T23:30:00+00:00"      # start of the fresh holdout


def _path():
    return out_dir() / "replay_state.json"


def _load() -> dict:
    p = _path()
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"running": False, "sim_start": DEFAULT_START, "real_start": None, "elapsed_sim_s": 0.0, "speed": 3600 / d2cfg()["replay"]["sim_hour_seconds"]}


def _save(s: dict) -> dict:
    _path().write_text(json.dumps(s), encoding="utf-8")
    return status()


def sim_now(s: dict | None = None) -> pd.Timestamp:
    s = s or _load()
    el = s["elapsed_sim_s"] + ((time.time() - s["real_start"]) * s["speed"] if s["running"] and s["real_start"] else 0)
    return pd.Timestamp(s["sim_start"]) + pd.Timedelta(seconds=el)


def start(sim_start: str | None = None, speed: float | None = None) -> dict:
    s = _load()
    if sim_start:                                      # (re)start from a new point
        s.update(sim_start=pd.Timestamp(sim_start, tz="UTC").isoformat() if pd.Timestamp(sim_start).tzinfo is None else pd.Timestamp(sim_start).isoformat(),
                 elapsed_sim_s=0.0)
    if speed:
        s["elapsed_sim_s"] = (sim_now(s) - pd.Timestamp(s["sim_start"])).total_seconds()
        s["speed"] = float(speed)
    s.update(running=True, real_start=time.time())
    return _save(s)


def pause() -> dict:
    s = _load()
    if s["running"]:
        s["elapsed_sim_s"] = (sim_now(s) - pd.Timestamp(s["sim_start"])).total_seconds()
    s.update(running=False, real_start=None)
    return _save(s)


def seek(t: str) -> dict:
    s = _load()
    s.update(sim_start=pd.Timestamp(t, tz="UTC").isoformat() if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t).isoformat(),
             elapsed_sim_s=0.0, real_start=time.time() if s["running"] else None)
    return _save(s)


def status() -> dict:
    s = _load()
    return {"running": s["running"], "sim_now": sim_now(s).isoformat(), "sim_start": s["sim_start"], "speed_x": s["speed"],
            "sim_hour_seconds": round(3600 / s["speed"], 1)}
