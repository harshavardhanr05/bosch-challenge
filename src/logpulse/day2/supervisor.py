"""LangGraph supervisor (FR-D2-34): Log Analysis -> Correlation -> Prediction -> Recommendation over one time range.

The agents read the files the batch pipeline wrote (through the same service tools the API, UI and advisor use), so a
supervisor pass is cheap and can run every replay tick. Conditional edges:
  * no medium/high anomaly in the range         -> skip Correlation; go straight to Prediction (risk can rise before any alarm)
  * no incident and no medium/high risk         -> stop before Recommendation (nothing to recommend)
Every node appends AgentStep records; each pass is saved to data/processed/traces/<run_id>.json (Agent Activity page).

  python -m logpulse.day2.supervisor --start 2005-12-20T00:00 --end 2005-12-20T06:00
  python -m logpulse.day2.supervisor --build          # run the batch pipeline: correlate -> predict -> recommend
"""
from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

import pandas as pd

from logpulse.contracts import AgentStep
from logpulse.day2.common import apply_alarm_rule, out_dir
from logpulse.services.common import default_cfg, to_window
from logpulse.services.day2 import get_predictions, list_incidents, table

TIER = {"low": 0, "medium": 1, "high": 2}


class GraphState(TypedDict, total=False):
    run_id: str
    start: str
    end: str
    anomalies: list[dict]
    incidents: list[dict]
    predictions: list[dict]
    recommendations: list[dict]
    route: list[str]
    trace: list[dict]


def _step(agent: str, summary: str, t0: float, tool: str | None = None, args: dict | None = None) -> dict:
    return AgentStep(ts=datetime.now(timezone.utc), agent=agent, tool=tool, args=args or {}, summary=summary,
                     duration_ms=int((time.time() - t0) * 1000)).model_dump(mode="json")


# ------------------------------------------------------------------ nodes
def detect(s: GraphState) -> GraphState:
    t0, cfg = time.time(), default_cfg()
    w0, w1 = to_window(cfg, s["start"]), to_window(cfg, s["end"])
    an = pd.read_parquet(out_dir() / "anomalies.parquet", columns=["anomaly_id", "window_id", "entity_type", "entity_id", "score_fused",
                                                                    "severity", "cap_reason", "evidence_line_ids"])
    an = an[(an.window_id >= w0) & (an.window_id <= w1)]
    an = apply_alarm_rule(an)                                       # Day 2 default: adaptive threshold
    al = an[an.severity != "low"].sort_values("score_fused", ascending=False)
    rows = [{"anomaly_id": r.anomaly_id, "window_id": int(r.window_id), "entity": f"{r.entity_type}:{r.entity_id}",
             "score": round(float(r.score_fused), 3), "severity": r.severity} for r in al.head(200).itertuples()]
    by = al.severity.value_counts().to_dict()
    return {"anomalies": rows, "route": s.get("route", []) + ["log_analysis"],
            "trace": s.get("trace", []) + [_step("log_analysis", f"{len(al)} alarms {by} (adaptive rule)", t0, "get_anomalies",
                                                 {"start": s["start"], "end": s["end"]})]}


def correlate(s: GraphState) -> GraphState:
    t0 = time.time()
    r = list_incidents(start=s["start"], end=s["end"], min_severity="medium", limit=50)
    inc = r["data"] if r["ok"] else []
    return {"incidents": inc, "route": s["route"] + ["correlation"],
            "trace": s["trace"] + [_step("correlation", f"{len(inc)} incidents; top: {inc[0]['title'] if inc else '-'}", t0, "list_incidents")]}


def predict(s: GraphState) -> GraphState:
    t0 = time.time()
    g = get_predictions(start=s["start"], end=s["end"], entity_type="global", min_tier="low", limit=500)
    rk = get_predictions(start=s["start"], end=s["end"], entity_type="rack", min_tier="medium", limit=200)
    gp = g["data"] if g["ok"] else []
    rp = rk["data"] if rk["ok"] else []
    hot = [p for p in gp if TIER[p["risk_tier"]] >= 1] + rp
    peak = max(gp, key=lambda p: p["prob"]) if gp else None
    summ = (f"peak global risk {peak['prob']:.1%} ({peak['risk_tier']}) at {peak['ts']}" if peak else "no predictions in range") + \
           f"; {len(hot)} medium/high risk rows ({len(rp)} rack)"
    return {"predictions": hot[:200], "route": s["route"] + ["prediction"],
            "trace": s["trace"] + [_step("prediction", summ, t0, "get_predictions")]}


def recommend(s: GraphState) -> GraphState:
    t0 = time.time()
    try:
        rec = table("recommendations.parquet")
    except FileNotFoundError:
        rec = pd.DataFrame(columns=["incident_id"])
    ids = [i["incident_id"] for i in s.get("incidents", [])][:10]
    r = rec[rec.incident_id.isin(ids)]
    out = [{"incident_id": x.incident_id, "issue": x.issue, "confidence": float(x.confidence), "novel": bool(x.novel),
            "generated_by": x.generated_by, "runbook_ids": list(x.runbook_ids)} for x in r.itertuples()]
    return {"recommendations": out, "route": s["route"] + ["recommendation"],
            "trace": s["trace"] + [_step("recommendation", f"{len(out)} recommendations (recommend-only)", t0, "get_recommendation")]}


# ------------------------------------------------------------------ routing
def after_detect(s: GraphState) -> str:
    return "correlate" if s.get("anomalies") else "predict"


def after_predict(s: GraphState) -> str:
    return "recommend" if (s.get("incidents") or any(TIER[p["risk_tier"]] >= 2 for p in s.get("predictions", []))) else "end"


def build_graph():
    from langgraph.graph import END, StateGraph
    g = StateGraph(GraphState)
    g.add_node("detect", detect)
    g.add_node("correlate", correlate)
    g.add_node("predict", predict)
    g.add_node("recommend", recommend)
    g.set_entry_point("detect")
    g.add_conditional_edges("detect", after_detect, {"correlate": "correlate", "predict": "predict"})
    g.add_edge("correlate", "predict")
    g.add_conditional_edges("predict", after_predict, {"recommend": "recommend", "end": END})
    g.add_edge("recommend", END)
    return g.compile()


_GRAPH = None


def run_range(start, end, save: bool = True) -> dict[str, Any]:
    """One supervisor pass over [start, end]."""
    global _GRAPH
    _GRAPH = _GRAPH or build_graph()
    rid = f"run-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    s0: GraphState = {"run_id": rid, "start": pd.Timestamp(start, tz="UTC").isoformat() if pd.Timestamp(start).tzinfo is None else pd.Timestamp(start).isoformat(),
                      "end": pd.Timestamp(end, tz="UTC").isoformat() if pd.Timestamp(end).tzinfo is None else pd.Timestamp(end).isoformat(),
                      "route": [], "trace": [_step("supervisor", f"start {rid}", time.time())]}
    out = dict(_GRAPH.invoke(s0))
    out["trace"] = out["trace"] + [_step("supervisor", f"done: route {' -> '.join(out['route'])}", time.time())]
    if save:
        d = out_dir() / "traces"
        d.mkdir(exist_ok=True)
        (d / f"{rid}.json").write_text(json.dumps(out, default=str, indent=1), encoding="utf-8")
    return out


def build_all(extras: bool = True) -> None:
    """Batch pipeline in agent order. Each stage is idempotent and reads only earlier stages' files."""
    from logpulse.day2 import correlate as c, predict as p, recommend as r
    for name, fn in [("correlate", c.run), ("predict", lambda: p.run(extras)), ("recommend", r.run)]:
        t0 = time.time()
        print(f"== {name}")
        fn()
        print(f"   {name} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start")
    ap.add_argument("--end")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.build:
        build_all()
    else:
        o = run_range(a.start or "2005-12-20T00:00", a.end or "2005-12-20T06:00")
        print(" -> ".join(o["route"]))
        for t in o["trace"]:
            print(f"  [{t['agent']}] {t['summary']}")
