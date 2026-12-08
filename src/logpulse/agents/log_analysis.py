"""Log Analysis Agent (FR-D1-22, SRS 7.3). Agent 1 of 5.

Deterministic core, no LLM: it reads the Day 1 outputs ONLY through the services/ tools, so the Day 2 supervisor,
the API and the UI see exactly the same answers. Every tool call is appended to the trace as an AgentStep.

    agent = LogAnalysisAgent()
    state = agent.run({"time_range": (start, end)})       # PulseState in, PulseState out (writes `anomalies`, `trace`)
    result = agent.analyse((start, end))                 # typed AnalysisResult with a step trace
"""
from __future__ import annotations

import time
from collections import Counter
from datetime import datetime
from typing import Optional

from pydantic import BaseModel

from logpulse.contracts import AgentStep, Anomaly, PulseState
from logpulse.services import get_anomalies, get_anomaly, get_evidence, query_metrics, search_templates
from logpulse.services.common import now


class EntitySummary(BaseModel):
    entity_type: str
    entity_id: str
    n_anomalies: int
    max_score: float


class AnalysisResult(BaseModel):
    time_range: tuple[datetime, datetime]
    n_anomalies: int
    by_severity: dict[str, int]
    top_entities: list[EntitySummary]
    anomalies: list[Anomaly]
    early_signals: list[str]                  # plain-language signal statements, each citing a line_id
    trace: list[AgentStep]


class LogAnalysisAgent:
    name = "log_analysis"
    tools = ["get_anomalies", "get_anomaly", "get_evidence", "query_metrics", "search_templates"]

    def __init__(self, cfg: dict | None = None, min_severity: str = "medium", limit: int = 200):
        self.cfg, self.min_severity, self.limit = cfg, min_severity, limit
        self.trace: list[AgentStep] = []

    # ---- tool wrapper: every call is traced ----
    def _call(self, tool: str, fn, **args):
        t = time.perf_counter()
        res = fn(**args, cfg=self.cfg) if self.cfg is not None else fn(**args)
        n = len(res["data"]) if res["ok"] and isinstance(res["data"], list) else (1 if res["ok"] else 0)
        shown = {k: (str(v) if isinstance(v, datetime) else v) for k, v in args.items() if k != "line_ids"}
        if "line_ids" in args:
            shown["line_ids"] = f"{len(args['line_ids'])} ids"
        self.trace.append(AgentStep(ts=now(), agent=self.name, tool=tool, args=shown,
                                    summary=(f"{n} result(s)" if res["ok"] else f"error: {res['error']}"),
                                    duration_ms=int((time.perf_counter() - t) * 1000)))
        return res

    # ---- agent functions ----
    def detect(self, start=None, end=None, min_severity: Optional[str] = None) -> list[Anomaly]:
        r = self._call("get_anomalies", get_anomalies, start=start, end=end, min_severity=min_severity or self.min_severity, limit=self.limit)
        return r["data"] if r["ok"] else []

    def explain(self, anomaly_id: str) -> dict:
        """Anomaly + its raw evidence lines + the metric around it, for the evidence panel and the advisor."""
        a = self._call("get_anomaly", get_anomaly, anomaly_id=anomaly_id)
        if not a["ok"]:
            return {"ok": False, "error": a["error"]}
        an: Anomaly = a["data"]
        ev = self._call("get_evidence", get_evidence, line_ids=an.evidence_line_ids)
        m = self._call("query_metrics", query_metrics, entity_type=an.entity_type, entity_id=an.entity_id, metric="error_rate",
                       start=an.window_id - 12, end=an.window_id + 2)
        return {"ok": True, "anomaly": an, "evidence": ev["data"] or [], "metric": m["data"]}

    def summarise_templates(self, query: str = "error", top_n: int = 10) -> list[dict]:
        r = self._call("search_templates", search_templates, query=query, k=top_n)
        return r["data"] or []

    def analyse(self, time_range: tuple) -> AnalysisResult:
        self.trace = []
        start, end = time_range
        anomalies = self.detect(start, end)
        sev = Counter(a.severity.value for a in anomalies)
        ent: dict[tuple, list[float]] = {}
        for a in anomalies:
            ent.setdefault((a.entity_type, a.entity_id), []).append(a.score_fused)
        top = sorted((EntitySummary(entity_type=k[0], entity_id=k[1], n_anomalies=len(v), max_score=round(max(v), 3))
                      for k, v in ent.items()), key=lambda e: (-e.n_anomalies, -e.max_score))[:10]
        signals = []
        for a in anomalies[:5]:                              # highest fused score first
            tt = a.top_templates[0] if a.top_templates else None
            fired = ", ".join(k for k, v in a.scores.items() if v)
            if tt:
                signals.append(f"{a.window_start:%Y-%m-%d %H:%M} UTC {a.entity_type} {a.entity_id}: '{tt.name}' x{tt.count} "
                               f"(usual {tt.baseline:.2f} per window), signals {fired}, severity {a.severity.value} [line {a.evidence_line_ids[0]}]")
        return AnalysisResult(time_range=(_dt(start), _dt(end)), n_anomalies=len(anomalies), by_severity=dict(sev),
                              top_entities=top, anomalies=anomalies, early_signals=signals, trace=list(self.trace))

    # ---- supervisor interface (SRS 7.3): reads time_range, writes anomalies and trace ----
    def run(self, state: PulseState) -> PulseState:
        res = self.analyse(state["time_range"])
        state = dict(state)  # type: ignore[assignment]
        state["anomalies"] = res.anomalies
        state["trace"] = list(state.get("trace", [])) + res.trace + [
            AgentStep(ts=now(), agent=self.name, summary=f"{res.n_anomalies} anomalies {res.by_severity}", duration_ms=sum(s.duration_ms for s in res.trace))]
        return state  # type: ignore[return-value]


def _dt(t) -> datetime:
    import pandas as pd

    from logpulse.services.common import default_cfg
    if isinstance(t, int):
        return pd.Timestamp(t * default_cfg()["windows"]["primary_s"], unit="s", tz="UTC").to_pydatetime()
    ts = pd.Timestamp(t)
    return (ts.tz_localize("UTC") if ts.tzinfo is None else ts).to_pydatetime()
