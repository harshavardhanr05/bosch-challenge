"""get_anomalies tool: anomalies as contracts models, filtered by time, severity and entity."""
from __future__ import annotations

import functools
import json

import pandas as pd

from logpulse.config import proc
from logpulse.contracts import Anomaly, EvidenceTemplate
from logpulse.services.common import MAX_ROWS, SEV, default_cfg, fail, ok, to_window
from logpulse.services.templates import template_names

_f = lambda v: None if v is None or pd.isna(v) else float(v)  # noqa: E731


@functools.lru_cache(maxsize=2)
def _table(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_parquet(path)


def anomaly_table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or default_cfg()
    p = proc(cfg) / "anomalies.parquet"
    return _table(str(p), p.stat().st_mtime)


def to_anomaly(r, names: dict[int, str]) -> Anomaly:
    """Cast numpy/pandas scalars to plain Python first: numpy ints break JSON encoding."""
    tts = [EvidenceTemplate(name=names.get(int(t["event_id"])), **t) for t in json.loads(r.top_templates or "[]")]
    return Anomaly(anomaly_id=r.anomaly_id, window_id=int(r.window_id), window_start=pd.Timestamp(r.window_start).to_pydatetime(),
                   entity_type=r.entity_type, entity_id=str(r.entity_id), score_fused=float(r.score_fused),
                   scores={"stat": _f(r.score_stat), "iforest": _f(r.score_iforest), "novelty": _f(r.score_novelty), "seq": _f(r.score_seq)},
                   n_signals=int(r.n_signals), persistent=bool(r.persistent), severity=r.severity,
                   top_templates=tts, evidence_line_ids=[int(i) for i in r.evidence_line_ids])


def get_anomalies(start=None, end=None, min_severity: str = "medium", entity_type: str | None = None, entity_id: str | None = None,
                  limit: int = 100, cfg: dict | None = None) -> dict:
    try:
        cfg = cfg or default_cfg()
        if min_severity not in SEV:
            return fail(f"min_severity must be one of {list(SEV)}")
        df = anomaly_table(cfg)
        df = df[df.severity.map(SEV) >= SEV[min_severity]]
        w0, w1 = to_window(cfg, start), to_window(cfg, end)
        if w0 is not None:
            df = df[df.window_id >= w0]
        if w1 is not None:
            df = df[df.window_id <= w1]
        if entity_type:
            df = df[df.entity_type == entity_type]
        if entity_id:
            df = df[df.entity_id == str(entity_id)]
        rows = df.sort_values(["score_fused", "window_id"], ascending=[False, True]).head(max(1, min(int(limit), MAX_ROWS)))
        names = template_names(cfg)
        return ok([to_anomaly(r, names) for r in rows.itertuples()])
    except Exception as e:
        return fail(e)


def get_anomaly(anomaly_id: str, cfg: dict | None = None) -> dict:
    try:
        cfg = cfg or default_cfg()
        df = anomaly_table(cfg)
        r = df[df.anomaly_id == anomaly_id]
        if r.empty:
            return fail(f"no anomaly {anomaly_id!r}")
        return ok(to_anomaly(next(r.itertuples()), template_names(cfg)))
    except Exception as e:
        return fail(e)
