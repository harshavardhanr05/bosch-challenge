"""LogPulse REST API (FR-D2-36). Read-only over the pipeline outputs, plus the advisor and the replay clock.

    uvicorn logpulse.api:app --port 8000          (docs at /docs)
There is deliberately no endpoint that changes the monitored system: LogPulse recommends, people act.
"""
from __future__ import annotations

import json
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel

from logpulse.services import get_anomalies, get_evidence, query_metrics, search_templates
from logpulse.services.common import default_cfg
from logpulse.services.day2 import (explain_prediction, get_incident, get_predictions, get_recommendation, incident_graph,
                                    list_incidents)

app = FastAPI(title="LogPulse-BGL", version="2.0", description="Anomaly detection, correlation, prediction and recommend-only advice on BGL logs.")


def _r(res: dict):
    if not res["ok"]:
        raise HTTPException(status_code=404 if "no " in str(res["error"]) else 400, detail=res["error"])
    return jsonable_encoder(res["data"])


@app.get("/health")
def health():
    from logpulse import llm
    from logpulse.config import proc
    cfg = default_cfg()
    files = ["anomalies.parquet", "incidents.parquet", "predictions.parquet", "recommendations.parquet"]
    return {"status": "ok", "files": {f: (proc(cfg) / f).exists() for f in files}, "llm": llm.status(cfg), "recommend_only": True}


@app.get("/anomalies")
def anomalies(start: Optional[str] = None, end: Optional[str] = None, min_severity: str = "medium", entity_type: Optional[str] = None,
              entity_id: Optional[str] = None, limit: int = Query(100, le=1000)):
    return _r(get_anomalies(start, end, min_severity, entity_type, entity_id, limit))


@app.get("/incidents")
def incidents(start: Optional[str] = None, end: Optional[str] = None, min_severity: str = "medium", entity_id: Optional[str] = None,
              limit: int = Query(50, le=1000)):
    return _r(list_incidents(start, end, min_severity, entity_id, limit))


@app.get("/incidents/{incident_id}")
def incident(incident_id: str):
    return _r(get_incident(incident_id))


@app.get("/incidents/{incident_id}/graph")
def incident_graph_(incident_id: str):
    return _r(incident_graph(incident_id))


@app.get("/incidents/{incident_id}/recommendation")
def recommendation(incident_id: str):
    return _r(get_recommendation(incident_id))


@app.get("/predictions")
def predictions(start: Optional[str] = None, end: Optional[str] = None, entity_type: str = "global", entity_id: Optional[str] = None,
                min_tier: str = "low", limit: int = Query(500, le=5000)):
    return _r(get_predictions(start, end, entity_type, entity_id, min_tier, limit))


@app.get("/predictions/explain")
def predictions_explain(t: Optional[str] = None, entity_type: str = "global", entity_id: Optional[str] = None):
    return _r(explain_prediction(t, entity_type, entity_id))


@app.get("/metrics")
def metrics(entity_type: str, entity_id: str, metric: str, start: Optional[str] = None, end: Optional[str] = None):
    return _r(query_metrics(entity_type, entity_id, metric, start, end))


@app.get("/templates/search")
def templates(q: str, k: int = Query(10, le=100)):
    return _r(search_templates(q, k))


class EvidenceReq(BaseModel):
    line_ids: list[int]


@app.post("/evidence")
def evidence(req: EvidenceReq):
    return _r(get_evidence(req.line_ids))


class AskReq(BaseModel):
    question: str
    use_llm: bool = True
    as_of: Optional[str] = None


@app.post("/advisor/ask")
def advisor_ask(req: AskReq):
    from logpulse.agents.advisor import ask
    return jsonable_encoder(ask(req.question, use_llm=req.use_llm, as_of=req.as_of))


class RangeReq(BaseModel):
    start: str
    end: str


@app.post("/supervisor/run")
def supervisor_run(req: RangeReq):
    from logpulse.day2.supervisor import run_range
    return jsonable_encoder(run_range(req.start, req.end))


@app.post("/replay/start")
def replay_start(sim_start: Optional[str] = None, speed: Optional[float] = None):
    from logpulse.day2 import replay
    return replay.start(sim_start, speed)


@app.post("/replay/pause")
def replay_pause():
    from logpulse.day2 import replay
    return replay.pause()


@app.post("/replay/seek")
def replay_seek(t: str):
    from logpulse.day2 import replay
    return replay.seek(t)


@app.get("/replay/status")
def replay_status(tick: bool = False):
    """tick=true also runs one supervisor pass over the last simulated hour (what the Overview page shows)."""
    import pandas as pd

    from logpulse.day2 import replay
    st = replay.status()
    if tick:
        from logpulse.day2.supervisor import run_range
        now = pd.Timestamp(st["sim_now"])
        o = run_range(now - pd.Timedelta(hours=1), now, save=False)
        st["supervisor"] = {"route": o["route"], "n_alarms": len(o.get("anomalies", [])), "n_incidents": len(o.get("incidents", [])),
                            "hot_predictions": len(o.get("predictions", [])), "trace": o["trace"]}
    return jsonable_encoder(st)


@app.get("/eval")
def evaluation():
    from logpulse.day2.common import out_dir, rep_dir
    out = {}
    for f in ["eval_day2.json", "eval_recommend.json", "eval_advisor.json", "leakage.json", "eval_improved.json", "llm_only_check.json"]:
        for d in (out_dir(), rep_dir()):
            if (d / f).exists():
                out[f.removesuffix(".json")] = json.loads((d / f).read_text(encoding="utf-8"))
                break
    return out
