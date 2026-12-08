"""OpenStack Log Analysis Agent (milestone 2). Calls only read-only tools over the pipeline outputs, records a step trace,
and returns findings that each cite raw log line ids. An LLM (logpulse.llm, optional) only rewrites the summary; the
detection and the evidence come from the tools, and without an LLM a template summary is used."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from logpulse.openstack.pipeline import ROOT, load_config


@lru_cache(maxsize=1)
def _tables():
    p = ROOT / load_config()["paths"]["processed"]
    return (pd.read_parquet(p / "os_sessions.parquet"), pd.read_parquet(p / "os_structured.parquet"),
            pd.read_parquet(p / "os_windows_1m.parquet"), pd.read_parquet(p / "os_templates.parquet"))


# ---------------- tools (read-only, {ok, data | error})
def get_session_anomalies(split: str = "test", min_severity: str = "medium", limit: int = 20) -> dict:
    s = _tables()[0]
    if split not in ("train", "val", "test"):
        return {"ok": False, "error": "split must be train, val or test"}
    order = {"normal": 0, "medium": 1, "high": 2}
    r = s[(s.split == split) & (s.severity.map(order) >= order.get(min_severity, 1))].sort_values("score_fused", ascending=False).head(limit)
    cols = ["instance_id", "severity", "score_fused", "timing_z_max", "timing_worst_step", "seq_misses", "n_signals", "explanation",
            "evidence_line_ids", "t_first", "ew_warned", "ew_warn_ts", "ew_lead_to_spawn_s"]
    return {"ok": True, "data": r[cols].to_dict("records")}


def get_evidence(line_ids: list) -> dict:
    try:
        ids = [int(x) for x in line_ids][:50]
    except (TypeError, ValueError):
        return {"ok": False, "error": "line ids must be integers"}
    d = _tables()[1]
    r = d[d.line_id.isin(ids)][["line_id", "ts", "service", "level", "component", "content"]]
    return {"ok": True, "data": r.to_dict("records")}


def get_session_trail(instance_id: str) -> dict:
    d = _tables()[1]
    r = d[d.instance_id == str(instance_id)][["line_id", "ts", "service", "level", "event_id", "content"]]
    return {"ok": bool(len(r)), "data": r.to_dict("records")} if len(r) else {"ok": False, "error": "unknown instance"}


def query_window_metrics(split: str, start, end) -> dict:
    w = _tables()[2]
    r = w[(w.split == split) & (w.win >= pd.Timestamp(start)) & (w.win <= pd.Timestamp(end))]
    return {"ok": True, "data": r.drop(columns=["split"]).to_dict("records")}


def search_templates(query: str, k: int = 5) -> dict:
    t = _tables()[3]
    r = t[t.template.str.contains(str(query), case=False, regex=False)].head(k)
    return {"ok": True, "data": r[["event_id", "template", "n_lines", "top_service"]].to_dict("records")}


# ---------------- agent
@dataclass
class Step:
    tool: str
    args: dict
    ok: bool
    n: int
    ms: float


@dataclass
class Result:
    findings: list = field(default_factory=list)
    summary: str = ""
    trace: list = field(default_factory=list)


class OpenStackLogAgent:
    name = "Log Analysis Agent (OpenStack)"

    def _call(self, res: Result, fn, **kw):
        t = time.time()
        out = fn(**kw)
        res.trace.append(Step(fn.__name__, {k: (v if not isinstance(v, list) else f"[{len(v)} ids]") for k, v in kw.items()},
                              out["ok"], len(out.get("data", []) or []), round((time.time() - t) * 1000, 1)))
        return out

    def analyse(self, split: str = "test", limit: int = 5, use_llm: bool = False) -> Result:
        res = Result()
        an = self._call(res, get_session_anomalies, split=split, min_severity="medium", limit=limit)
        for a in an.get("data", []):
            ev = self._call(res, get_evidence, line_ids=list(a["evidence_line_ids"]))
            t0 = pd.Timestamp(a["t_first"])
            win = self._call(res, query_window_metrics, split=split, start=t0 - pd.Timedelta(minutes=2), end=t0 + pd.Timedelta(minutes=3))
            spikes = [w for w in win["data"] if w.get("spike")]
            res.findings.append({"instance_id": a["instance_id"], "severity": a["severity"], "score": round(float(a["score_fused"]), 3),
                                 "why": a["explanation"], "early_warning": bool(a["ew_warned"]),
                                 "lead_s": None if pd.isna(a["ew_lead_to_spawn_s"]) else round(float(a["ew_lead_to_spawn_s"]), 1),
                                 "system_spikes_nearby": len(spikes), "evidence": ev["data"]})
        self._call(res, search_templates, query="spawn")
        n = len(res.findings)
        res.summary = (f"{n} VM lifecycle(s) flagged in {split}. " + " ".join(
            f"VM {f['instance_id'][:8]} ({f['severity']}): {f['why']}" + (f"; warned {f['lead_s']} s before the boot completed." if f["early_warning"] else ".")
            for f in res.findings) + (" No system-wide error spike accompanied them: the problem is visible only inside each VM's lifecycle."
                                      if n and not any(f["system_spikes_nearby"] for f in res.findings) else ""))
        if use_llm and n:
            try:
                from logpulse import llm
                from logpulse.config import load_config as bgl_cfg
                txt = llm.complete(bgl_cfg(), "Rewrite these findings as 3 short bullet points for an on-call engineer. Keep every number. "
                                   'Reply as JSON {"bullets": ["..."]}.\n<log>' + res.summary[:2500] + "</log>")
                d = llm.parse_json(txt)
                if d and d.get("bullets"):
                    res.summary += "\n\nLLM summary:\n" + "\n".join(f"- {b}" for b in d["bullets"])
            except Exception:
                pass
        return res
