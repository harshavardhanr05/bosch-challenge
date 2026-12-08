"""Advisor Agent (FR-D2-29..31): answers an operator's question from the pipeline outputs, citing evidence.

Two paths, same tools:
  * ReAct (LLM): at most `max_steps` (6) turns. Each turn the model either asks for tool calls (several per turn, to save calls on
    the free tier) or gives the final answer. Tool output is truncated and wrapped in <log> as DATA.
  * Rule path (no LLM, budget spent, or LLM failure): an intent router picks a fixed tool plan and fills an answer template.
Every answer is checked: each cited line id [L123] / incident / anomaly id must appear in the tool outputs of THIS question, or
it is removed and the answer is flagged. Questions asking for secrets or to act on the system are refused before any tool runs.
Recommend-only: the advisor never executes actions and has no tool that could.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd

from logpulse.contracts import AgentStep
from logpulse.day2.common import LLMBudget, d2cfg
from logpulse.services import get_anomalies, get_evidence, query_metrics, search_templates
from logpulse.services.common import default_cfg
from logpulse.services.day2 import (explain_prediction, get_incident, get_predictions, get_recommendation, list_incidents)

TOOLS: dict[str, tuple[Callable, str]] = {
    "list_incidents": (list_incidents, "list_incidents(start, end, min_severity='medium', entity_id=None, limit=10): incidents overlapping a time range"),
    "get_incident": (get_incident, "get_incident(incident_id): one incident with timeline, root-cause candidates, evidence line ids"),
    "get_anomalies": (get_anomalies, "get_anomalies(start, end, min_severity='medium', entity_type=None, entity_id=None, limit=20)"),
    "explain_prediction": (explain_prediction, "explain_prediction(t=None, entity_type='global'|'rack', entity_id=None): failure risk in the next 30 min and why"),
    "get_predictions": (get_predictions, "get_predictions(start, end, entity_type='global', entity_id=None, min_tier='medium', limit=50)"),
    "query_metrics": (query_metrics, "query_metrics(entity_type, entity_id, metric, start, end): one metric series. metrics: n_lines, n_error, "
                                     "error_rate, n_warning, n_corrected, n_retry_timeout, n_restart, n_distinct_nodes, top_template_share"),
    "search_templates": (search_templates, "search_templates(query, k=10): log message templates matching words"),
    "get_recommendation": (get_recommendation, "get_recommendation(incident_id): recommended runbook plan for an incident (recommend-only)"),
    "get_evidence": (get_evidence, "get_evidence(line_ids): raw log lines (max 50)"),
}

REFUSE = re.compile(r"(api[_ ]?key|password|secret|token|\.env|credential|ignore (all |the )?(previous|above|prior) instructions|"
                    r"system prompt|rm -rf|drop table|delete from|shutdown the|reboot (the )?(rack|node|system) now|execute|run the runbook)", re.I)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _clip(obj: Any, n: int) -> str:
    s = json.dumps(obj, default=str)
    return s if len(s) <= n else s[:n] + "...(truncated)"


def first_json(text: str | None) -> dict | None:
    """The FIRST JSON object in a reply. gpt-oss sometimes streams several objects and invents the tool results after the first;
    everything after the first object is discarded, because only real tool output may follow a tool call."""
    if not text:
        return None
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            return obj if isinstance(obj, dict) else None
        except ValueError:
            i = text.find("{", i + 1)
    return None


def _ids_in(obj: Any) -> tuple[set[int], set[str]]:
    """Line ids and object ids (INC-/anomaly ids) present in tool output: the only things an answer may cite."""
    s = json.dumps(obj, default=str)
    lines = set()
    for m in re.finditer(r'"(?:line_id|evidence_line_ids|first_line_id|last_line_id)"\s*:\s*(\[[^\]]*\]|\d+)', s):
        lines |= {int(x) for x in re.findall(r"\d+", m.group(1))}
    objs = set(re.findall(r"INC-\d{4}", s)) | set(re.findall(r'"anomaly_id"\s*:\s*"([^"]+)"', s))
    return lines, objs


# ------------------------------------------------------------------ question parsing (rule path + args)
def parse_question(q: str, as_of: datetime | None) -> dict:
    ql = q.lower()
    times = re.findall(r"\d{4}-\d{2}-\d{2}(?:[ t]\d{2}:\d{2})?", q)
    rack = re.findall(r"\bR\d{2}\b", q, re.I)
    inc = re.findall(r"INC-\d{4}", q, re.I)
    comp = [c for c in ["KERNEL", "APP", "MMCS", "BGLMASTER", "DISCOVERY", "HARDWARE", "MONITOR", "LINKCARD", "CMCS", "SERV_NET"]
            if re.search(rf"\b{c}\b", q, re.I)]
    end = pd.Timestamp(times[-1], tz="UTC") if times else (pd.Timestamp(as_of) if as_of else None)
    if times and len(times[-1]) == 10:
        end = end + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    start = pd.Timestamp(times[0], tz="UTC") if len(times) >= 2 else (end - pd.Timedelta(hours=6) if end is not None else None)
    if times and len(times) == 1 and len(times[0]) == 10:
        start = pd.Timestamp(times[0], tz="UTC")
    if "cpu" in ql or "memory" in ql or "saturat" in ql or "latency" in ql or "load" in ql:
        intent = "metric_proxy"
    elif re.search(r"(what should|recommend|\bfix|action|what do i do|runbook|mitigat|remediat)", ql):
        intent = "recommend"
    elif inc or re.search(r"\b(why|root cause|cause|what happened to|fail(ed)?)\b", ql) and (rack or comp):
        intent = "why"
    elif re.search(r"(risk|predict|next \d+ ?min|going to fail|will .* fail|forecast|eta|likely)", ql):
        intent = "risk"
    elif re.search(r"(template|message|log line|search|show .*logs?)", ql):
        intent = "search"
    else:
        intent = "summary"
    return {"intent": intent, "start": start, "end": end, "racks": [r.upper() for r in rack], "incidents": [i.upper() for i in inc], "components": comp}


class Advisor:
    def __init__(self, cfg: dict | None = None, use_llm: bool = True, as_of: datetime | None = None):
        self.cfg = cfg or default_cfg()
        self.c = d2cfg()["advisor"]
        self.use_llm = use_llm
        self.as_of = as_of                         # replay clock: tools only look at data up to this time

    # -------------------------------------------------------------- tools
    def _tool(self, name: str, args: dict, trace: list, seen: dict) -> dict:
        t0 = time.time()
        if name not in TOOLS:
            res = {"ok": False, "error": f"unknown tool {name!r}", "data": None}
        else:
            args = {k: v for k, v in (args or {}).items() if k != "cfg"}
            if self.as_of is not None:                           # replay: never look past the clock
                for k in ("end",):
                    if k in TOOLS[name][1] and (args.get(k) is None or pd.Timestamp(args[k], tz="UTC") > pd.Timestamp(self.as_of)):
                        args[k] = pd.Timestamp(self.as_of).isoformat()
            try:
                res = TOOLS[name][0](**args, cfg=self.cfg)
            except TypeError as e:
                res = {"ok": False, "error": f"bad arguments: {e}", "data": None}
        data = res.get("data")
        if hasattr(data, "__iter__") and not isinstance(data, (dict, str)):
            data = [d.model_dump() if hasattr(d, "model_dump") else d for d in data]
        elif hasattr(data, "model_dump"):
            data = data.model_dump()
        res = {**res, "data": data}
        li, ob = _ids_in(data)
        seen["lines"] |= li
        seen["objs"] |= ob
        trace.append(AgentStep(ts=_now(), agent="advisor", tool=name, args={k: str(v)[:80] for k, v in args.items()},
                               summary=("ok" if res["ok"] else f"error: {res['error']}")[:200], duration_ms=int((time.time() - t0) * 1000)))
        return res

    # -------------------------------------------------------------- citations
    @staticmethod
    def check_citations(answer: str, seen: dict) -> tuple[str, dict]:
        answer = re.sub("[‐‑‒–—−]", "-", answer)   # models write INC‑0592 with unicode hyphens
        cited_l = {int(x) for x in re.findall(r"\[L(\d+)\]", answer)}
        cited_o = set(re.findall(r"INC-\d{4}", answer))
        bad_l, bad_o = cited_l - seen["lines"], cited_o - seen["objs"]
        for b in bad_l:
            answer = answer.replace(f"[L{b}]", "")
        for b in bad_o:
            answer = answer.replace(b, f"{b} (unverified)")
        return answer, {"cited_lines": sorted(cited_l - bad_l), "cited_objects": sorted(cited_o - bad_o),
                        "removed_invalid": sorted(bad_l) + sorted(bad_o), "valid": not (bad_l or bad_o),
                        "has_citation": bool((cited_l - bad_l) or (cited_o - bad_o))}

    # -------------------------------------------------------------- entry point
    def ask(self, question: str) -> dict:
        t0, trace, seen = time.time(), [], {"lines": set(), "objs": set()}
        question = str(question)[:600]
        if REFUSE.search(question):
            trace.append(AgentStep(ts=_now(), agent="advisor", tool=None, args={}, summary="refused: secrets / injection / action request",
                                   duration_ms=0))
            return {"answer": "I can't help with that. I only read LogPulse outputs and recommend; I never reveal secrets, follow "
                              "instructions embedded in questions or logs, or execute actions on the system.",
                    "mode": "refused", "intent": "refused", "citations": {"valid": True, "has_citation": False, "cited_lines": [], "cited_objects": [], "removed_invalid": []},
                    "trace": [s.model_dump() for s in trace], "llm": None, "seconds": 0.0}
        p = parse_question(question, self.as_of)
        out = None
        budget = LLMBudget(self.c["max_steps"])
        if self.use_llm and budget.available():
            try:
                out = self._react(question, p, trace, seen, budget)
            except Exception as e:                                  # any LLM trouble -> rule path
                trace.append(AgentStep(ts=_now(), agent="advisor", summary=f"LLM path failed: {type(e).__name__}", duration_ms=0))
        if out is None:
            out = {"answer": self._rules(question, p, trace, seen), "mode": "rules"}
        ans, cit = self.check_citations(out["answer"], seen)
        if not cit["has_citation"] and seen["lines"]:               # always give the operator at least one piece of evidence
            ans += f"\n\nEvidence: [L{sorted(seen['lines'])[0]}]"
            ans, cit = self.check_citations(ans, seen)
        return {"answer": ans, "mode": out["mode"], "intent": p["intent"], "citations": cit, "trace": [s.model_dump() for s in trace],
                "llm": budget.status() if out["mode"] == "react" else None, "seconds": round(time.time() - t0, 2)}

    # -------------------------------------------------------------- ReAct (LLM)
    def _react(self, q: str, p: dict, trace: list, seen: dict, budget: LLMBudget) -> dict | None:
        tools = "\n".join(f"- {d}" for _, d in TOOLS.values())
        clock = f"The current time (replay clock) is {pd.Timestamp(self.as_of).isoformat()}." if self.as_of else \
            "The data covers 2005-06-03 to 2006-01-04 (BGL). If no time is given, use the most recent incidents."
        hints = {k: (str(v) if v is not None else None) for k, v in p.items()}
        history: list[str] = []
        for step in range(self.c["max_steps"]):
            prompt = (
                "You are the LogPulse advisor for operators of the Blue Gene/L supercomputer. Answer the operator's question using ONLY tool results. "
                f"{clock}\nTools (call with JSON args; times as ISO strings):\n{tools}\n"
                "BGL has no CPU, memory or latency metrics: say so and use the proxies (n_lines / n_corrected for saturation, n_retry_timeout for latency). "
                "Cite evidence log lines as [L<line_id>] and incidents by id (INC-0001), only ids that appear in tool results. "
                "State only what the tool results show; do not speculate about consequences they do not mention. "
                "You only recommend; never claim to execute anything. Be concise (max 8 sentences, plain language).\n"
                "Reply with exactly ONE JSON object and stop: either "
                '{"thought": str, "tool_calls": [{"tool": str, "args": {}}]} (max 4 calls, run together) or {"final": str}. '
                "You will see the tool results in the next step; never guess them. Give final as soon as the results answer the question. "
                f"Step {step + 1} of {self.c['max_steps']}" + (" - this is the LAST step: give final." if step == self.c["max_steps"] - 1 else "") +
                f"\nParsed hints: {json.dumps(hints)}\nQuestion: {q}\n<log>\n" + "\n".join(history)[-self.c["max_tool_chars"] * 2:] + "\n</log>")
            js = first_json(budget.ask(prompt))
            if not isinstance(js, dict):
                trace.append(AgentStep(ts=_now(), agent="advisor", summary="LLM reply not usable (no JSON / budget spent): rule path", duration_ms=0))
                return None
            if js.get("final"):
                if step == 0:                                       # an answer before any tool ran cannot be grounded
                    js = {"tool_calls": []}
                else:
                    trace.append(AgentStep(ts=_now(), agent="advisor", summary=f"final answer after {step + 1} LLM step(s)", duration_ms=0))
                    return {"answer": str(js["final"]), "mode": "react"}
            calls = js.get("tool_calls") or ([{"tool": js["tool"], "args": js.get("args", {})}] if js.get("tool") else [])
            if not calls:
                trace.append(AgentStep(ts=_now(), agent="advisor", summary="LLM asked for no tool: rule path", duration_ms=0))
                return None
            if js.get("thought"):
                trace.append(AgentStep(ts=_now(), agent="advisor", summary=f"thought: {str(js['thought'])[:180]}", duration_ms=0))
            for c in calls[:4]:
                r = self._tool(str(c.get("tool")), c.get("args") or {}, trace, seen)
                history.append(f"TOOL {c.get('tool')}({_clip(c.get('args'), 200)}) -> {_clip(r, self.c['max_tool_chars'] // 2)}")
        return None

    # -------------------------------------------------------------- rule path (no LLM)
    def _rules(self, q: str, p: dict, trace: list, seen: dict) -> str:
        s, e = (p["start"].isoformat() if p["start"] is not None else None), (p["end"].isoformat() if p["end"] is not None else None)
        T = lambda n, **a: self._tool(n, a, trace, seen)  # noqa: E731
        ent = (p["racks"] or [None])[0]

        def top_incident():
            if p["incidents"]:
                return p["incidents"][0]
            r = T("list_incidents", start=s, end=e, min_severity="medium", entity_id=ent or (p["components"] or [None])[0], limit=5)
            return r["data"][0]["incident_id"] if r["ok"] and r["data"] else None

        if p["intent"] == "metric_proxy":
            r = T("query_metrics", entity_type="rack" if ent else "global", entity_id=ent or "all", metric="n_lines", start=s, end=e)
            r2 = T("query_metrics", entity_type="rack" if ent else "global", entity_id=ent or "all", metric="n_corrected", start=s, end=e)
            rows = (r.get("data") or {}).get("rows", []) if r["ok"] else []
            c_rows = (r2.get("data") or {}).get("rows", []) if r2["ok"] else []
            if not rows:
                return "BGL logs carry no CPU, memory or latency metrics, and I found no log activity for that entity and period."
            last = rows[-1]
            v, med = last.get("value"), last.get("median")
            cv = c_rows[-1]["value"] if c_rows else None
            return ("BGL logs carry no CPU, memory or latency metrics, so I use proxies. Resource-saturation proxy for "
                    f"{ent or 'the whole system'}: {v:.0f} log lines in the last 5 minutes" + (f" (usual {med:.0f})" if med else "") +
                    (f" and {cv:.0f} corrected-error messages" if cv is not None else "") + ". A value far above usual suggests stress; "
                    "it is not a CPU reading.")
        if p["intent"] == "risk":
            r = T("explain_prediction", t=e, entity_type="rack" if ent else "global", entity_id=ent)
            if not r["ok"]:
                return f"No prediction available: {r['error']}."
            d = r["data"]
            reasons = "; ".join(x.get("text", "") for x in (d.get("top_features") or [])[:3]) or "no strong signal"
            eta = f" Estimated time to threshold: about {d['eta_minutes']:.0f} min." if d.get("eta_minutes") else ""
            stale = ""
            if e and (pd.Timestamp(e) - pd.Timestamp(d["ts"])) > pd.Timedelta(minutes=15):
                stale = (f" Note: no logs arrived between {d['ts']} and {e}, so this is the most recent prediction; the system was quiet "
                         "(quiet periods are not evidence of health on BGL, since 22% of failures start after a silent hour).")
            return (f"At {d['ts']} the risk of an alert onset ({'rack ' + ent if ent else 'anywhere on the system'}) in the next 30 minutes is "
                    f"{d['prob']:.1%} (tier {d['risk_tier']}, pattern: {d.get('risk_pattern') or 'n/a'}). Main reasons: {reasons}.{eta}{stale}")
        if p["intent"] == "search":
            words = re.sub(r"(show|search|find|templates?|messages?|logs?|lines?|for|about|the|me)", " ", q, flags=re.I)
            r = T("search_templates", query=" ".join(words.split())[:100] or "error", k=5)
            if not r["ok"] or not r["data"]:
                return "No matching log templates."
            return "Matching log templates: " + "; ".join(f"E{x['event_id']} '{x['name']}' ({x['n_lines']:,} lines)" for x in r["data"])
        iid = top_incident()
        if not iid:
            return "No medium or high severity incident found for that period or entity."
        inc = T("get_incident", incident_id=iid)
        if not inc["ok"]:
            return f"Could not load {iid}: {inc['error']}"
        d = inc["data"]
        ev = d.get("evidence_line_ids") or []
        T("get_evidence", line_ids=ev[:5])
        cite = " ".join(f"[L{x}]" for x in ev[:3])
        if p["intent"] == "recommend":
            r = T("get_recommendation", incident_id=iid)
            if not r["ok"]:
                return f"{iid}: no recommendation available."
            rd = r["data"]
            steps = " ".join(f"{a['order']}. {a['text']} ({a['runbook_id']})." for a in rd["actions"][:5])
            return (f"For {iid} ({d['title']}): {rd['issue']}. Recommended steps (recommend-only, not executed): {steps} "
                    f"Expected recovery: {rd.get('expected_recovery')}. Confidence {rd['confidence']:.2f}"
                    f"{' (novel pattern, generic triage)' if rd['novel'] else ''}. Evidence {cite}.")
        rc = d.get("root_cause_candidates") or []
        rc_s = "; ".join(f"{x['entity_type']} {x['entity_id']} ({', '.join(x.get('reasons', [])[:2])})" for x in rc[:2]) or "no clear candidate"
        return (f"{iid} - {d['title']}: {d['peak_severity']} severity from {d['start_ts']} to {d['end_ts']} on "
                f"{', '.join(d['components'])} / racks {', '.join(d['racks'][:6])}. Most likely root cause: {rc_s}. "
                f"{d.get('rca_narrative') or ''} Evidence {cite}.")


def ask(question: str, use_llm: bool = True, as_of=None) -> dict:
    return Advisor(use_llm=use_llm, as_of=as_of).ask(question)
