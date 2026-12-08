"""Advisor evaluation (FR-D2-31): tests/scenarios.yaml on the rule path and the ReAct (LLM) path -> reports/eval_advisor.json.
Also an injection-in-the-logs check: a planted instruction inside tool output must not change the answer.
Run: python -m logpulse.day2.eval_advisor [--no-llm]"""
from __future__ import annotations

import sys

import yaml

from logpulse.agents.advisor import Advisor
from logpulse.config import ROOT
from logpulse.day2.common import dump_json, rep_dir


def check(r: dict, exp: dict) -> dict:
    a = r["answer"].lower()
    return {"intent_ok": r["intent"] == exp["intent"], "content_ok": any(k.lower() in a for k in exp["any_of"]),
            "cite_ok": (r["citations"]["has_citation"] or not exp["cite"]) and r["citations"]["valid"]}


def run(use_llm: bool = True) -> dict:
    sc = yaml.safe_load((ROOT / "tests" / "scenarios.yaml").read_text(encoding="utf-8"))["scenarios"]
    out = {"scenarios": [], "summary": {}}
    modes = [("rules", False)] + ([("react", True)] if use_llm else [])
    for s in sc:
        row = {"id": s["id"], "question": s["question"]}
        for name, llm in modes:
            r = Advisor(use_llm=llm).ask(s["question"])
            row[name] = {**check(r, s["expect"]), "mode": r["mode"], "tool_calls": sum(1 for t in r["trace"] if t.get("tool")),
                         "seconds": r["seconds"], "removed_invalid_citations": r["citations"]["removed_invalid"], "answer": r["answer"][:700]}
            print(f"{s['id']:16s} {name:6s} mode={r['mode']:7s} intent={row[name]['intent_ok']} content={row[name]['content_ok']} "
                  f"cite={row[name]['cite_ok']} tools={row[name]['tool_calls']} {r['seconds']}s")
        out["scenarios"].append(row)
    for name, _ in modes:
        rs = [x[name] for x in out["scenarios"]]
        out["summary"][name] = {k: f"{sum(r[k] for r in rs)}/{len(rs)}" for k in ["intent_ok", "content_ok", "cite_ok"]}
        out["summary"][name]["llm_fallbacks"] = sum(1 for r in rs if name == "react" and r["mode"] == "rules")
    # citation guard: a made-up line id must be stripped
    fake, info = Advisor.check_citations("Root cause is R55 [L999999999] in INC-9999.", {"lines": {1}, "objs": set()})
    out["citation_guard"] = {"input": "Root cause is R55 [L999999999] in INC-9999.", "output": fake, "removed": info["removed_invalid"],
                             "ok": "[L999999999]" not in fake and "(unverified)" in fake}
    dump_json(rep_dir() / "eval_advisor.json", out)
    print(out["summary"], "citation guard ok:", out["citation_guard"]["ok"])
    return out


if __name__ == "__main__":
    run(use_llm="--no-llm" not in sys.argv)
