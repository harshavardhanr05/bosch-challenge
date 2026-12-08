"""Day 2 service tools (FR-D2-33): incidents, predictions, explanations, recommendations. Same rules as Day 1 tools:
every tool returns {"ok", "error", "data"}, never raises, caps its rows, and reads only files the pipeline wrote."""
from __future__ import annotations

import functools
import json

import pandas as pd

from logpulse.config import proc
from logpulse.services.common import MAX_ROWS, SEV, default_cfg, fail, ok, py, to_window

TIER = {"low": 0, "medium": 1, "high": 2}


@functools.lru_cache(maxsize=8)
def _read(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def table(name: str, cfg: dict | None = None) -> pd.DataFrame:
    p = proc(cfg or default_cfg()) / name
    if not p.exists():
        raise FileNotFoundError(f"{name} not built yet: run `python -m logpulse.day2.run`")
    return _read(str(p), p.stat().st_mtime)


def _row(r: dict) -> dict:
    out = {}
    for k, v in r.items():
        if isinstance(v, str) and v[:1] in "[{":
            try:
                v = json.loads(v)
            except ValueError:
                pass
        elif hasattr(v, "tolist"):
            v = v.tolist()
        out[k] = py(v) if not isinstance(v, (list, dict)) else v
    return out


# ------------------------------------------------------------------ incidents
def list_incidents(start=None, end=None, min_severity: str = "medium", entity_id: str | None = None, limit: int = 50,
                   cfg: dict | None = None) -> dict:
    try:
        cfg = cfg or default_cfg()
        if min_severity not in SEV:
            return fail(f"min_severity must be one of {list(SEV)}")
        df = table("incidents.parquet", cfg)
        df = df[df.peak_severity.map(SEV) >= SEV[min_severity]]
        w0, w1 = to_window(cfg, start), to_window(cfg, end)
        if w0 is not None:
            df = df[df.end_window >= w0]
        if w1 is not None:
            df = df[df.start_window <= w1]
        if entity_id:
            e = str(entity_id)
            df = df[df.racks.map(lambda v: e in list(v)) | df.components.map(lambda v: e in list(v)) | df.midplanes.map(lambda v: e in list(v))]
        cols = ["incident_id", "title", "start_ts", "end_ts", "peak_severity", "max_score", "n_anomalies", "racks", "components", "n_edges", "split"]
        df = df.sort_values(["max_score"], ascending=False).head(max(1, min(int(limit), MAX_ROWS)))
        return ok([_row(r) for r in df[cols].to_dict("records")])
    except Exception as e:
        return fail(e)


def get_incident(incident_id: str, cfg: dict | None = None) -> dict:
    try:
        df = table("incidents.parquet", cfg)
        r = df[df.incident_id == str(incident_id)]
        if r.empty:
            return fail(f"no incident {incident_id!r}")
        d = _row(r.iloc[0].to_dict())
        d["timeline"] = d.get("timeline", [])[:50]
        return ok(d)
    except Exception as e:
        return fail(e)


def incident_graph(incident_id: str, cfg: dict | None = None) -> dict:
    try:
        p = proc(cfg or default_cfg()) / "incident_graphs.json"
        g = json.loads(p.read_text(encoding="utf-8")).get(str(incident_id))
        return ok(g or {"nodes": [], "edges": []})
    except Exception as e:
        return fail(e)


# ------------------------------------------------------------------ predictions
def get_predictions(start=None, end=None, entity_type: str = "global", entity_id: str | None = None, min_tier: str = "low",
                    limit: int = 500, cfg: dict | None = None) -> dict:
    try:
        cfg = cfg or default_cfg()
        if min_tier not in TIER or entity_type not in ("global", "rack"):
            return fail("min_tier must be low/medium/high and entity_type global/rack")
        df = table("predictions.parquet", cfg)
        df = df[(df.entity_type == entity_type) & (df.risk_tier.map(TIER) >= TIER[min_tier])]
        w0, w1 = to_window(cfg, start), to_window(cfg, end)
        if w0 is not None:
            df = df[df.window_id >= w0]
        if w1 is not None:
            df = df[df.window_id <= w1]
        if entity_id:
            df = df[df.entity_id == str(entity_id)]
        df = df.sort_values("window_id").tail(max(1, min(int(limit), MAX_ROWS * 5)))
        cols = ["window_id", "entity_type", "entity_id", "prob", "risk_tier", "risk_pattern", "eta_minutes", "eta_lo", "eta_hi", "split2", "model_version"]
        out = df[cols].copy()
        out["ts"] = pd.to_datetime(out.window_id * cfg["windows"]["primary_s"], unit="s", utc=True)
        return ok([_row(r) for r in out.to_dict("records")])
    except Exception as e:
        return fail(e)


def explain_prediction(t=None, entity_type: str = "global", entity_id: str | None = None, cfg: dict | None = None) -> dict:
    """The prediction at (or just before) time/window `t` for one entity, with its plain-language reasons. t=None: the highest-risk row."""
    try:
        cfg = cfg or default_cfg()
        df = table("predictions.parquet", cfg)
        df = df[df.entity_type == entity_type]
        if entity_id:
            df = df[df.entity_id == str(entity_id)]
        if df.empty:
            return fail("no prediction for that entity")
        w = to_window(cfg, t)
        r = df.sort_values("prob").iloc[-1] if w is None else (df[df.window_id <= w].sort_values("window_id").iloc[-1] if (df.window_id <= w).any() else None)
        if r is None:
            return fail("no prediction at or before that time")
        d = _row(r.to_dict())
        d["ts"] = pd.Timestamp(int(d["window_id"]) * cfg["windows"]["primary_s"], unit="s", tz="UTC").isoformat()
        d["meaning"] = (f"Calibrated probability {d['prob']:.1%} that a {entity_type} alert onset starts within the next "
                        f"30 minutes. Tier {d['risk_tier']}.")
        return ok(d)
    except Exception as e:
        return fail(e)


# ------------------------------------------------------------------ recommendations
def get_recommendation(incident_id: str, cfg: dict | None = None) -> dict:
    try:
        df = table("recommendations.parquet", cfg)
        r = df[df.incident_id == str(incident_id)]
        if r.empty:
            return fail(f"no recommendation for {incident_id!r}")
        d = _row(r.iloc[0].to_dict())
        d["notice"] = "Recommendation only: LogPulse never executes actions."
        return ok(d)
    except Exception as e:
        return fail(e)
