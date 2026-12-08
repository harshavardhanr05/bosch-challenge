"""Context-aware feature plan: decide WHAT to measure in an unknown log, from the log itself.

The parsed data is profiled (fields, value counts, templates with their level mix). The LLM (cached, at most ~6 calls) reads the
anonymised profile and proposes:
  * which field is a ground-truth label (and its normal value) -> used ONLY for evaluation, never as a feature
  * how raw levels map to info / warning / error / fatal
  * entity fields to aggregate by, with hierarchy regexes (e.g. node R02-M1-N0 -> rack R02)
  * numeric values hidden inside messages worth extracting as metrics (latency "time: 0.19", sizes, status codes, temperatures)
  * a category for every frequent template (error, corrected_error, timeout_latency, restart_lifecycle, resource_pressure,
    security, failure, normal) and whether the message itself reports a failure
Every proposal is VERIFIED on the data (field exists, regex compiles and matches, numbers parse, label split is plausible);
rejected proposals are logged with the reason. No LLM -> keyword / cardinality heuristics produce the same plan structure.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from logpulse.dynparse import anonymise

CATS = ["normal", "error", "warning", "corrected_error", "timeout_latency", "restart_lifecycle", "resource_pressure", "security", "failure"]
SEVS = ["info", "warning", "error", "fatal"]
SKIP = {"message", "timestamp", "ts", "line_id", "event_id", "level_norm"}

KW = [  # heuristic template categories (fallback, and the 'no-LLM' ablation)
    ("failure", r"\b(fatal|panic|crash|died|killed|abort|segfault|core dump|unrecoverable|uncorrectable|failure|failed to start|terminated)\b"),
    ("corrected_error", r"\b(corrected|correctable|ecc|parity|retried successfully)\b"),
    ("timeout_latency", r"\b(timeout|timed out|time out|retry|retrying|slow|latency|took \d)"),
    ("restart_lifecycle", r"\b(restart|reboot|start(ed|ing)?|stop(ped|ping)?|shutdown|boot|spawn|terminat|launch)"),
    ("resource_pressure", r"\b(memory|disk|space|quota|cpu|load|full|exhaust|oom|out of|capacity|temperature|overheat|power)"),
    ("security", r"\b(auth|denied|permission|login|password|unauthori[sz]ed|forbidden|invalid user|ssl|certificate)"),
    ("error", r"\b(error|err|exception|fail|failed|failing|bad|invalid|cannot|can't|unable|refused|lost|missing|not found)\b"),
    ("warning", r"\b(warn|warning|deprecated|degraded)"),
]
SEV_KW = [("fatal", r"fatal|crit|emerg|panic|failure|alert"), ("error", r"err|severe"), ("warning", r"warn"), ("info", r"info|notice|debug|trace")]


# ------------------------------------------------------------------ profiling
def profile(df: pd.DataFrame, tpl: pd.DataFrame, spec: dict) -> dict:
    fields = {}
    n = len(df)
    for c in df.columns:
        if c in SKIP or df[c].dtype.kind in "M":
            continue
        s = df[c]
        vc = s.value_counts(dropna=True)
        fields[c] = {"role": spec.get("roles", {}).get(c, "other"), "n_distinct": int(vc.size), "null_share": round(float(s.isna().mean()), 3),
                     "top_values": {anonymise(str(k))[:40]: int(v) for k, v in vc.head(6).items()},
                     "examples": [anonymise(str(x))[:60] for x in vc.index[:: max(1, vc.size // 5)][:5]]}
    lev = next((c for c, r in spec.get("roles", {}).items() if r == "level" and c in df), None)
    mix = {}
    if lev:
        g = df.groupby("event_id")[lev].agg(lambda s: s.value_counts().head(2).to_dict())
        mix = g.to_dict()
    return {"n_lines": n, "fields": fields, "level_field": lev, "level_mix": mix,
            "span": [str(df.ts.min()), str(df.ts.max())] if "ts" in df else None, "system_guess": spec.get("notes")}


def template_batches(tpl: pd.DataFrame, mix: dict, max_templates: int = 240) -> list[pd.DataFrame]:
    """The templates worth an LLM opinion: those covering 99.5% of lines, every template whose lines carry a non-info level,
    and a few rare ones (rare messages are often the failures). Batches of 60."""
    t = tpl.sort_values("n_lines", ascending=False).reset_index(drop=True)
    cov = t.n_lines.cumsum() / max(t.n_lines.sum(), 1)
    head = t[cov.shift(fill_value=0) < 0.995]
    def nonin(e):
        m = mix.get(e) or {}
        return any(not re.search(r"info|notice|debug", str(k), re.I) for k in m)
    lev = t[t.event_id.map(nonin)]
    rare = t[t.n_lines <= 3].head(30)
    pick = pd.concat([head, lev, rare]).drop_duplicates("event_id").head(max_templates)
    return [pick.iloc[i:i + 60] for i in range(0, len(pick), 60)]


# ------------------------------------------------------------------ LLM proposals
def ask_fields(prof: dict, tpl: pd.DataFrame, budget) -> dict | None:
    top = tpl.sort_values("n_lines", ascending=False)
    num_t = top[top.template.str.contains(r"<NUM>|\d", regex=True)].head(25)
    listing = "\n".join(f"E{int(r.event_id)} ({int(r.n_lines)} lines): {anonymise(r.template)[:160]}" for r in pd.concat([top.head(15), num_t])
                        .drop_duplicates("event_id").itertuples())
    prompt = ("You are designing monitoring features for an UNKNOWN log, using its profile below (values anonymised, shape kept).\n"
              f"Fields: {json.dumps(prof['fields'])[:5000]}\nLevel field: {prof['level_field']}\nSystem guess: {prof.get('system_guess')}\n"
              f"Templates (<NUM> = a number in the original):\n{listing}\n"
              "Return JSON:\n"
              '{"system": str (one line),\n'
              ' "label": {"field": str, "normal_values": [str]} or null  (ONLY if a field is clearly a ground-truth anomaly/alert annotation; '
              'it will be used for evaluation only),\n'
              f' "severity": {{raw level value: one of {SEVS}}},\n'
              ' "entities": [{"field": str, "kind": str (node/host/service/component/instance/request/...), '
              '"hierarchy": [{"name": str, "regex": str with ONE capturing group applied to the field value}]}] (max 3; entities an operator '
              'would monitor separately; hierarchy derives coarser units such as rack from a node name),\n'
              ' "numeric": [{"name": str, "template_ids": [int], "regex": str with ONE capturing group for the number, applied to the ORIGINAL '
              'message text (numbers are real digits there), "meaning": "latency|size|status_code|count|temperature|percent|other", '
              '"bad_direction": "high|low"}] (values worth tracking as metrics; max 5),\n'
              ' "window_seconds": int (aggregation window an operator would watch for this system)}\n')
    return budget.ask_json(prompt)


def ask_categories(batch: pd.DataFrame, mix: dict, system: str, budget) -> dict | None:
    listing = "\n".join(f"E{int(r.event_id)} [{','.join(map(str, (mix.get(r.event_id) or {}).keys()))}] {anonymise(r.template)[:170]}"
                        for r in batch.itertuples())
    prompt = (f"Log templates from: {system}. [..] shows the log levels seen on the template.\n"
              f"For each template give category (one of {CATS}) and failure (true only if the message itself reports a fault "
              "that breaks a job, a service or hardware, not a routine or corrected event).\n"
              'Reply as JSON {"t": [{"id": int, "c": str, "f": bool}]}, one entry per template.\n<log>\n' + listing + "\n</log>")
    txt = budget.ask(prompt) or ""
    # long replies get cut at the output-token limit mid-JSON: keep every complete entry instead of losing the whole batch
    items = [{"id": int(i), "c": c, "f": f == "true"} for i, c, f in
             re.findall(r'\{\s*"id"\s*:\s*"?E?(\d+)"?\s*,\s*"c"\s*:\s*"(\w+)"\s*,\s*"f"\s*:\s*(true|false)\s*\}', txt)]
    return {"t": items} if items else None


# ------------------------------------------------------------------ verification
def _rx(p: str) -> re.Pattern | None:
    try:
        r = re.compile(p)
        return r if r.groups == 1 else None
    except (re.error, TypeError):
        return None


def verify_plan(raw: dict, df: pd.DataFrame, tpl: pd.DataFrame) -> tuple[dict, list[str]]:
    plan, rej = {"system": str(raw.get("system") or "")[:200]}, []
    # label
    lab = raw.get("label") if isinstance(raw.get("label"), dict) else None
    plan["label"] = None
    if lab and lab.get("field") in df:
        s = df[lab["field"]].astype("string")
        normal = {str(v) for v in lab.get("normal_values") or []}
        is_norm = s.isna() | s.isin(normal) | s.isin(["", "-", "None"]) if normal else s.isna()
        share = 1 - float(is_norm.mean())
        if 0 < share < 0.5:
            plan["label"] = {"field": lab["field"], "normal_values": sorted(normal), "anomalous_share": round(share, 5)}
        else:
            rej.append(f"label {lab['field']!r}: anomalous share {share:.3f} is implausible")
    elif lab:
        rej.append(f"label field {lab.get('field')!r} not in data")
    # severity
    lev = next((c for c in ["level"] if c in df), None)
    sev = {}
    if lev:
        vals = set(df[lev].dropna().astype(str).unique())
        for k, v in (raw.get("severity") or {}).items():
            if k in vals and v in SEVS:
                sev[k] = v
            else:
                rej.append(f"severity {k!r}->{v!r}: unknown level or class")
        for v in vals - set(sev):                                    # unmapped levels: keyword rule
            sev[v] = next((c for c, p in SEV_KW if re.search(p, v, re.I)), "info")
    plan["level_field"], plan["severity"] = lev, sev
    # entities
    ents = []
    for e in (raw.get("entities") or [])[:3]:
        f = e.get("field") if isinstance(e, dict) else None
        if f not in df or f == (plan["label"] or {}).get("field"):
            rej.append(f"entity {f!r}: not a usable field")
            continue
        s = df[f].dropna().astype(str)
        nd = s.nunique()
        sess = str(e.get("kind", "")).lower() in ("instance", "request", "session", "job", "block", "transaction", "task", "vm", "container")
        if len(s) < (0.01 if sess else 0.3) * len(df) or not 2 <= nd <= 200_000:   # session ids appear on a subset of lines by nature
            rej.append(f"entity {f!r}: coverage {len(s) / len(df):.2f}, {nd} distinct")
            continue
        hier = []
        vc = s.value_counts().head(20000)                         # coverage weighted by LINES: junk values (NULL, UNKNOWN) are many
        u, wts = pd.Series(vc.index.astype(str)), vc.to_numpy()   # distinct strings but few lines
        for h in e.get("hierarchy") or []:
            r = _rx(h.get("regex", "")) if isinstance(h, dict) else None
            if r is None:
                rej.append(f"hierarchy {h}: regex needs exactly one group")
                continue
            d = u.str.extract(r, expand=False)
            cov = float((d.notna().to_numpy() * wts).sum() / max(wts.sum(), 1))
            if cov >= 0.8 and 2 <= d.nunique() < nd:
                hier.append({"name": re.sub(r"\W+", "_", str(h.get("name", "level")))[:20], "regex": h["regex"], "n_distinct": int(d.nunique())})
            else:
                rej.append(f"hierarchy {h.get('name')}: matches {cov:.2f} of lines, {d.nunique()} distinct")
        ents.append({"field": f, "kind": str(e.get("kind", ""))[:20], "n_distinct": int(nd), "hierarchy": hier})
    plan["entities"] = ents
    # numeric extractors (tested on the real messages of the named templates)
    nums = []
    ids_all = set(tpl.event_id.astype(int))
    for x in (raw.get("numeric") or [])[:5]:
        r = _rx(x.get("regex", "")) if isinstance(x, dict) else None
        ids = [int(i) for i in (x.get("template_ids") or []) if str(i).lstrip("E").isdigit() and int(str(i).lstrip("E")) in ids_all] if r else []
        if r is None or not ids:
            rej.append(f"numeric {x.get('name') if isinstance(x, dict) else x}: bad regex or template ids")
            continue
        m = df.loc[df.event_id.isin(ids), "message"].head(3000).astype(str)
        got = pd.to_numeric(m.str.extract(r, expand=False), errors="coerce")
        if len(m) and got.notna().mean() >= 0.8 and got.nunique() > 1:
            nums.append({"name": re.sub(r"\W+", "_", str(x.get("name", "value")))[:24], "regex": x["regex"], "template_ids": ids,
                         "meaning": x.get("meaning", "other"), "bad_direction": "low" if x.get("bad_direction") == "low" else "high",
                         "match_rate": round(float(got.notna().mean()), 3)})
        else:
            rej.append(f"numeric {x.get('name')}: parsed {got.notna().mean() if len(m) else 0:.2f} of {len(m)} messages or constant")
    plan["numeric"] = nums
    w = raw.get("window_seconds")
    plan["window_hint_s"] = int(min(max(int(w), 5), 3600)) if isinstance(w, (int, float)) and w else None
    return plan, rej


def heuristic_plan(df: pd.DataFrame, tpl: pd.DataFrame, prof: dict) -> dict:
    """Same structure as the LLM plan, from cardinality and keywords only (no LLM, or the ablation)."""
    raw = {"system": prof.get("system_guess") or "", "severity": {}, "entities": [], "numeric": []}
    for f, p in prof["fields"].items():
        tv = list(p["top_values"].items())
        if p["role"] == "label" or (p["n_distinct"] <= 200 and (p["null_share"] > 0.5 or (tv and tv[0][1] / prof["n_lines"] > 0.8 and tv[0][0] in ("-", "", "normal")))):
            if raw.get("label") is None and f not in (prof.get("level_field"),):
                raw["label"] = {"field": f, "normal_values": [tv[0][0]] if tv and p["null_share"] <= 0.5 else []}
        timeish = p["role"] in ("epoch", "timestamp") or re.search(r"date|time|epoch", f, re.I)
        if not timeish and (p["role"] in ("node", "component", "source", "request_id") or
                            (p["role"] == "other" and 2 <= p["n_distinct"] <= 5000 and p["null_share"] < 0.5)):
            raw["entities"].append({"field": f, "kind": p["role"], "hierarchy": []})
    raw["entities"] = sorted(raw["entities"], key=lambda e: prof["fields"][e["field"]]["n_distinct"])[:3]
    for r in tpl.head(80).itertuples():                               # "key: <NUM>" / "key=<NUM>" slots
        for k in re.findall(r"(\w+)\s*[:=]\s*<NUM>", r.template)[:2]:
            if k.lower() in ("pid", "port", "id") or any(n["name"] == k for n in raw["numeric"]):
                continue
            raw["numeric"].append({"name": k, "template_ids": [int(r.event_id)], "regex": rf"\b{re.escape(k)}\s*[:=]\s*(-?\d+(?:\.\d+)?)",
                                   "meaning": "latency" if k.lower() in ("time", "latency", "elapsed", "duration") else "other", "bad_direction": "high"})
    raw["numeric"] = raw["numeric"][:5]
    return raw


def heuristic_categories(tpl: pd.DataFrame) -> dict[int, dict]:
    out = {}
    for r in tpl.itertuples():
        t = str(r.template).lower()
        c = next((c for c, p in KW if re.search(p, t)), "normal")
        out[int(r.event_id)] = {"category": c, "failure": c == "failure", "by": "keyword"}
    return out


# ------------------------------------------------------------------ main
def build_plan(df: pd.DataFrame, tpl: pd.DataFrame, spec: dict, out: Path, use_llm: bool = True) -> dict:
    prof = profile(df, tpl, spec)
    key = hashlib.sha256(json.dumps({k: prof["fields"][k]["n_distinct"] for k in prof["fields"]}, sort_keys=True).encode()
                         + str(len(tpl)).encode() + str(use_llm).encode()).hexdigest()[:12]
    cache = out / "feature_plan.json"
    if cache.exists():
        p = json.loads(cache.read_text(encoding="utf-8"))
        if p.get("key") == key:
            return p
    from logpulse.day2.common import LLMBudget
    budget = LLMBudget(6)
    llm_ok = use_llm and budget.available()
    raw = ask_fields(prof, tpl, budget) if llm_ok else None
    source = "llm" if isinstance(raw, dict) else "heuristic"
    plan, rej = verify_plan(raw if isinstance(raw, dict) else heuristic_plan(df, tpl, prof), df, tpl)
    if source == "llm":                                               # fill gaps the LLM left with verified heuristics
        h, _ = verify_plan(heuristic_plan(df, tpl, prof), df, tpl)
        if not plan["entities"]:
            plan["entities"] = h["entities"]
        if not plan["numeric"]:
            plan["numeric"] = h["numeric"]
    cats = heuristic_categories(tpl)
    n_llm_cat = 0
    if llm_ok:
        for b in template_batches(tpl, prof["level_mix"]):
            js = ask_categories(b, prof["level_mix"], plan["system"] or str(spec.get("notes")), budget)
            for it in (js or {}).get("t", []) if isinstance(js, dict) else []:
                try:
                    e = int(str(it["id"]).lstrip("E"))
                except (KeyError, ValueError, TypeError):
                    continue
                if e in cats and it.get("c") in CATS:
                    cats[e] = {"category": it["c"], "failure": bool(it.get("f")), "by": "llm"}
                    n_llm_cat += 1
    plan.update(key=key, source=source, rejected=rej, categories={str(k): v for k, v in cats.items()}, llm=budget.status(),
                n_templates_llm=n_llm_cat, n_templates=len(tpl))
    out.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(plan, indent=1, default=str), encoding="utf-8")
    return plan
