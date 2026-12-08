"""Typed contracts shared by every agent, service, the API and the UI (SRS 7.1). FROZEN: change only by team agreement."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional, TypedDict

from pydantic import BaseModel, Field

EntityType = Literal["global", "component", "rack", "midplane"]


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class EvidenceTemplate(BaseModel):
    event_id: int
    name: Optional[str] = None
    count: int
    baseline: float
    lift: float


class Anomaly(BaseModel):
    anomaly_id: str
    window_id: int
    window_start: datetime
    entity_type: EntityType
    entity_id: str
    score_fused: float = Field(ge=0, le=1)
    scores: dict[str, Optional[float]]        # stat, iforest, novelty, seq
    n_signals: int
    persistent: bool
    severity: Severity
    top_templates: list[EvidenceTemplate]
    evidence_line_ids: list[int]


class TimelineEvent(BaseModel):
    ts: datetime
    event_id: int
    name: Optional[str] = None
    node: str
    count: int
    line_id: int


class RootCause(BaseModel):
    entity_type: EntityType
    entity_id: str
    score: float
    reasons: list[str]
    evidence_line_ids: list[int]


class Incident(BaseModel):
    incident_id: str
    start_ts: datetime
    end_ts: datetime
    racks: list[str]
    midplanes: list[str]
    components: list[str]
    anomaly_ids: list[str]
    peak_severity: Severity
    timeline: list[TimelineEvent]
    root_cause_candidates: list[RootCause]


class FeatureReason(BaseModel):
    feature: str
    value: float
    baseline: Optional[float] = None
    direction: Literal["up", "down"]
    text: str                                  # plain-language reason


class Prediction(BaseModel):
    window_id: int
    entity_type: EntityType
    entity_id: str
    prob: float = Field(ge=0, le=1)
    risk_tier: Literal["low", "medium", "high"]
    top_features: list[FeatureReason]
    eta_minutes: Optional[float] = None
    eta_interval: Optional[tuple[float, float]] = None
    model_version: str
    risk_pattern: Optional[str] = None         # Day 2: slide risk pattern from the dominant feature


class Action(BaseModel):
    order: int
    text: str
    runbook_id: Optional[str] = None


class Recommendation(BaseModel):
    incident_id: str
    issue: str
    actions: list[Action]
    match_score: float
    confidence: float                          # match_score * calibrated prob, set by code
    novel: bool
    expected_recovery: Optional[str] = None
    evidence_line_ids: list[int]
    runbook_ids: list[str]
    generated_by: Literal["llm", "template"]
    # Day 2 optional additions (backward compatible)
    impact: Optional[str] = None
    risk_notes: Optional[str] = None
    p_real: Optional[float] = None             # calibrated probability the incident is a real alert
    why: Optional[str] = None


class AgentStep(BaseModel):
    ts: datetime
    agent: str
    tool: Optional[str] = None
    args: dict = {}
    summary: str
    duration_ms: int


class PulseState(TypedDict, total=False):
    run_id: str
    time_range: tuple[datetime, datetime]
    anomalies: list[Anomaly]
    incidents: list[Incident]
    predictions: list[Prediction]
    recommendations: list[Recommendation]
    trace: list[AgentStep]
