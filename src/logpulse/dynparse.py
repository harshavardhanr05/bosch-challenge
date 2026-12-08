"""Dynamic, context-aware log parser (optional Day 2 extra). Point it at an unknown log file; it decides how to parse it.

  1. sample 300 lines at random byte offsets (fast on multi-GB files)
  2. collapse them to distinct "shapes" (digits -> 0) and anonymise identifiers while keeping their shape (hex/IP/UUID/e-mail:
     digits -> 7, a-f -> c), so no real id, host or address leaves the machine; the LLM sees at most ~60 shapes
  3. the LLM (Cerebras, cached) returns a parser SPEC: a Python regex with named groups, the role of each group (timestamp, level,
     component, node, message, label, ...), the timestamp format, variable-masking regexes and a level map
  4. the spec is VERIFIED locally on all 300 real lines (regex match + timestamp parse). Below 99% -> repair loop: the failing lines
     (anonymised) go back to the LLM, at most 3 rounds. No LLM / budget spent -> built-in candidate specs are tried instead
  5. the accepted spec is cached in config/parsers/<fingerprint>.json (re-runs cost 0 calls) and the full file is converted to
     Parquet (+ CSV) and mined with Drain3 into templates, ready for the LogPulse pipeline

  python -m logpulse.dynparse data/OpenStack/openstack_abnormal.log --name openstack --csv
  python -m logpulse.dynparse data/BGL.log --name bgl --max-lines 200000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import pandas as pd

from logpulse.config import ROOT

ROLES = ["timestamp", "epoch", "level", "component", "node", "pid", "request_id", "source", "label", "message", "other"]
SPEC_DIR = ROOT / "config" / "parsers"

# built-in fallbacks (no LLM): tried in order, best match rate wins
BUILTIN = [
    {"format_name": "bgl-like (label epoch date node time node type component level message)",
     "regex": r"^(?P<label>\S+) (?P<epoch>\d+) (?P<date>\S+) (?P<node>\S+) (?P<timestamp>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+) (?P<node2>\S+) (?P<type>\S+) (?P<component>\S+) (?P<level>\S+) (?P<message>.*)$",
     "roles": {"label": "label", "epoch": "epoch", "date": "other", "node": "node", "timestamp": "timestamp", "node2": "other", "type": "other",
               "component": "component", "level": "level", "message": "message"}, "timestamp_format": "%Y-%m-%d-%H.%M.%S.%f"},
    {"format_name": "openstack-like (file date time pid level component [req] message)",
     "regex": r"^(?P<source>\S+) (?P<timestamp>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+) (?P<pid>\d+) (?P<level>[A-Z]+) (?P<component>\S+) (?:\[(?P<request_id>[^\]]*)\] )?(?P<message>.*)$",
     "roles": {"source": "source", "timestamp": "timestamp", "pid": "pid", "level": "level", "component": "component", "request_id": "request_id", "message": "message"},
     "timestamp_format": "%Y-%m-%d %H:%M:%S.%f"},
    {"format_name": "syslog-like",
     "regex": r"^(?P<timestamp>[A-Z][a-z]{2} +\d+ \d{2}:\d{2}:\d{2}) (?P<node>\S+) (?P<component>[^:\[]+)(?:\[(?P<pid>\d+)\])?: (?P<message>.*)$",
     "roles": {"timestamp": "timestamp", "node": "node", "component": "component", "pid": "pid", "message": "message"}, "timestamp_format": "%b %d %H:%M:%S"},
    {"format_name": "iso timestamp + level + message",
     "regex": r"^(?P<timestamp>\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\s+(?P<level>[A-Z]+)\s+(?P<message>.*)$",
     "roles": {"timestamp": "timestamp", "level": "level", "message": "message"}, "timestamp_format": None},
]


# ------------------------------------------------------------------ sampling + anonymising
def sample_lines(path: Path, n: int = 300, seed: int = 42) -> list[str]:
    size = path.stat().st_size
    rng = random.Random(seed)
    out: list[str] = []
    with open(path, "rb") as f:
        if size < 2_000_000:                                   # small file: sample from all lines
            lines = [l.decode("utf-8", "replace").rstrip("\r\n") for l in f if l.strip()]
            return rng.sample(lines, min(n, len(lines)))
        for _ in range(n * 3):
            if len(out) >= n:
                break
            f.seek(rng.randrange(0, size))
            f.readline()                                       # skip the partial line
            line = f.readline().decode("utf-8", "replace").rstrip("\r\n")
            if line.strip():
                out.append(line)
    return out


_ID = re.compile(r"\b(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|[0-9a-fA-F]{12,}|(?:\d{1,3}\.){3}\d{1,3})\b")
_MAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_TSLIKE = re.compile(r"\d{4}[-./]\d{2}[-./]\d{2}|\d{2}:\d{2}:\d{2}|\b1\d{9}\b")


_PERM = str.maketrans("0123456789abcdefABCDEF", "3870152946fdbeacFDBEAC")   # fixed substitution: digits stay digits, hex stays hex


def anonymise(line: str) -> str:
    """Hide identifiers but keep their SHAPE and character class (a fixed digit / hex-letter substitution), so the values are not the
    real ones but still look natural: an earlier version wrote 7/c and the model put [7c] into its regex."""
    line = _MAIL.sub("user@example.com", line)
    return _ID.sub(lambda m: m.group(0).translate(_PERM), line)


def shapes(lines: list[str], k: int = 40, width: int = 260) -> list[str]:
    """Diverse examples: one per punctuation skeleton (letters -> a, digit runs -> 0), then random others up to k."""
    seen, out, rest = set(), [], []
    for l in lines:
        s = re.sub(r"[A-Za-z]+", "a", re.sub(r"\d+", "0", l))[:120]
        (rest if s in seen else out).append(l)
        seen.add(s)
    out = (out + rest)[:k]
    return [anonymise(l)[:width] + (" …" if len(l) > width else "") for l in out]


# ------------------------------------------------------------------ verification
def compile_spec(spec: dict) -> re.Pattern | None:
    try:
        return re.compile(spec["regex"])
    except (re.error, KeyError, TypeError):
        return None


def parse_ts(s: pd.Series, fmt: str | None) -> pd.Series:
    if fmt:
        out = pd.to_datetime(s, format=fmt, errors="coerce")
        if out.notna().mean() > 0.5:
            return out
    return pd.to_datetime(s, errors="coerce", format="mixed")


def verify(spec: dict, lines: list[str]) -> dict:
    rx = compile_spec(spec)
    if rx is None:
        return {"ok": False, "match_rate": 0.0, "ts_rate": 0.0, "error": "regex does not compile", "failing": lines[:5]}
    roles = spec.get("roles", {})
    if "message" not in roles.values() or not set(roles) <= set(rx.groupindex):
        return {"ok": False, "match_rate": 0.0, "ts_rate": 0.0, "error": "roles must name regex groups and include a message", "failing": lines[:5]}
    ms = [rx.match(l) for l in lines]
    rate = sum(m is not None for m in ms) / max(len(lines), 1)
    ts_g = next((g for g, r in roles.items() if r == "timestamp"), None)
    ts_rate = 1.0
    if ts_g:
        vals = pd.Series([m.group(ts_g) if m else None for m in ms])
        ts_rate = float(parse_ts(vals, spec.get("timestamp_format")).notna().mean())
    failing = [l for l, m in zip(lines, ms) if m is None][:8]
    sem = semantic_problems(roles, [m.groupdict() for m in ms if m])
    if sem:                                                    # fields that match but MEAN the wrong thing: show the LLM examples
        failing = [l for l, m in zip(lines, ms) if m][:6]
    return {"ok": rate >= 0.99 and ts_rate >= 0.99 and not sem, "match_rate": round(rate, 4), "ts_rate": round(ts_rate, 4),
            "error": ("; ".join(sem) if sem else None), "failing": failing}


def semantic_problems(roles: dict, rows: list[dict]) -> list[str]:
    """A regex can match every line and still put fields in the wrong groups (an optional group shifting everything by one).
    Check each role behaves like that role should on the sample: a level has few distinct values, a message is the longest,
    most varied field, an epoch is all digits, a component is not as varied as the message."""
    if len(rows) < 20:
        return []
    df = pd.DataFrame(rows)
    out = []
    by_role = {}
    for g, r in roles.items():
        if g in df:
            by_role.setdefault(r, []).append(g)
    msg = by_role.get("message", [None])[0]
    if msg is None:
        return out
    m_len = df[msg].fillna("").str.len().mean()
    m_nu = df[msg].nunique()
    for g in by_role.get("level", []):
        nu = df[g].nunique()
        if nu > 12:
            out.append(f"group '{g}' has role level but {nu} distinct values in {len(df)} lines (levels are few, e.g. INFO/ERROR); "
                       f"examples: {df[g].dropna().unique()[:6].tolist()}")
        elif df[g].dropna().str.contains(r"^[a-z]+$").mean() > 0.5 and not df[g].dropna().str.isupper().any():
            out.append(f"group '{g}' (level) holds lowercase words like {df[g].dropna().unique()[:4].tolist()}: probably message words")
    for g in by_role.get("component", []):
        if df[g].nunique() > max(50, 0.5 * m_nu):
            out.append(f"group '{g}' has role component but is nearly as varied as the message")
    for g in by_role.get("epoch", []):
        if not df[g].dropna().astype(str).str.fullmatch(r"\d+(\.\d+)?").all():
            out.append(f"group '{g}' has role epoch but is not numeric")
    for g, r in roles.items():
        if g in df and g != msg and r not in ("other", "request_id", "source") and df[g].fillna("").str.len().mean() > 1.5 * m_len and m_len < 15:
            out.append(f"group '{g}' is much longer than the message group '{msg}': the message is probably in the wrong group")
    return out


# ------------------------------------------------------------------ LLM
def _llm():
    from logpulse.day2.common import LLMBudget
    return LLMBudget(4)


def ask_spec(sh: list[str], budget, prev: dict | None = None, fail: dict | None = None) -> dict | None:
    base = ("You are given anonymised sample lines from an UNKNOWN log file. Infer how to parse every line. Return a JSON parser spec:\n"
            '{"format_name": str, "regex": str (Python re, anchored ^...$, NAMED groups, must match EVERY line; make optional parts optional), '
            f'"roles": {{group_name: one of {ROLES}}} (exactly one "message" group; use "timestamp" for the main time), '
            '"timestamp_format": str (Python strptime for the timestamp group) or null, '
            '"level_map": {raw_level: one of INFO/WARNING/ERROR/FATAL} (for the levels you see), '
            '"masking": [{"pattern": str, "repl": str}] (regexes that replace VARIABLE parts of the message, e.g. ids, numbers, paths, with <ID>/<NUM>/<PATH>), '
            '"notes": str (one sentence: what system this log looks like)}\n'
            "Identifiers were anonymised (values changed, character classes kept), so write GENERAL patterns such as [0-9a-f]+ or \\S+, "
            "never literal id values. A line ending in ' …' was cut for length: the real line continues, so the message group must take "
            "the rest of the line (.*).\n")
    if prev and fail:
        base += (f"Your previous regex matched {fail['match_rate']:.0%} of lines (timestamps parsed {fail['ts_rate']:.0%}). "
                 f"Problems: {fail.get('error') or 'lines did not match'}\nPrevious spec: {json.dumps(prev)[:1500]}\n"
                 "Lines it FAILED on (or parsed into the wrong groups):\n" +
                 "\n".join(anonymise(l)[:260] for l in fail["failing"][:8]) + "\nFix the spec.\n")
    prompt = base + "<log>\n" + "\n".join(sh) + "\n</log>"
    js = budget.ask_json(prompt)
    return js if isinstance(js, dict) and js.get("regex") else None


def infer_spec(path: Path, use_llm: bool = True, n: int = 300) -> tuple[dict, dict]:
    lines = sample_lines(path, n)
    sh = shapes(lines)
    fp = hashlib.sha256("\n".join(sorted({re.sub(r"\d", "0", l)[:40] for l in lines}))[:20000].encode()).hexdigest()[:16]
    SPEC_DIR.mkdir(parents=True, exist_ok=True)
    cached = SPEC_DIR / f"{fp}.json"
    if cached.exists():
        spec = json.loads(cached.read_text(encoding="utf-8"))
        v = verify(spec, lines)
        if v["ok"]:
            return spec, {"source": "cache", "fingerprint": fp, "verify": v, "llm_calls": 0, "samples": len(lines), "shapes_sent": 0}
    log = {"fingerprint": fp, "samples": len(lines), "shapes_sent": len(sh), "rounds": []}
    spec = None
    if use_llm:
        budget = _llm()
        if budget.available():
            prev, fail = None, None
            for rnd in range(4):                                  # first attempt + up to 3 repairs
                cand = ask_spec(sh, budget, prev, fail)
                if cand is None:
                    log["rounds"].append({"round": rnd, "result": "no usable reply"})
                    break
                v = verify(cand, lines)
                log["rounds"].append({"round": rnd, "match_rate": v["match_rate"], "ts_rate": v["ts_rate"], "error": v["error"]})
                if v["ok"]:
                    if spec is None or v["match_rate"] > verify(spec, lines)["match_rate"]:
                        spec = cand
                    if v["match_rate"] >= 0.999 or rnd == 3:
                        break
                    # passes the 99% gate, but the missed lines are often the rare, important ones (BGL: SEVERE / FAILURE levels):
                    # one polishing round, kept only if it is better
                    fail = {**v, "error": f"{len(v['failing'])} sample lines still do not match; rare lines matter most (e.g. "
                                          "unusual severity levels); widen the pattern so they match"}
                    prev = cand
                    continue
                if spec is not None:                              # a polishing round failed the gate: keep the passing spec
                    break
                prev, fail = cand, v
            log["llm"] = budget.status()
    if spec is None:                                              # built-in candidates
        scored = [(verify(b, lines), b) for b in BUILTIN]
        v, best = max(scored, key=lambda x: (x[0]["match_rate"] * x[0]["ts_rate"]))
        if prev_ok := v["match_rate"] > 0.5:
            spec = {**best, "masking": [], "level_map": {}, "notes": "built-in fallback spec"}
        log["fallback"] = {"format": best["format_name"], "match_rate": v["match_rate"], "used": bool(prev_ok)}
    if spec is None:
        spec = {"format_name": "raw lines", "regex": r"^(?P<message>.*)$", "roles": {"message": "message"}, "timestamp_format": None,
                "masking": [], "level_map": {}, "notes": "no structure found; every line kept as a message"}
    spec["verified"] = verify(spec, lines) | {"failing": None}
    spec["fingerprint"] = fp
    cached.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    log["source"] = "llm" if log.get("rounds") and spec.get("notes") != "built-in fallback spec" and log["rounds"][-1].get("match_rate") else \
        ("builtin" if "fallback" in log else "raw")
    log["verify"] = spec["verified"]
    return spec, log


# ------------------------------------------------------------------ conversion
def convert(path: Path, spec: dict, out: Path, max_lines: int | None = None, csv: bool = False) -> dict:
    from drain3 import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig
    rx = compile_spec(spec)
    roles = spec["roles"]
    msg_g = next(g for g, r in roles.items() if r == "message")
    masks = []
    for m in spec.get("masking") or []:
        try:
            masks.append((re.compile(m["pattern"]), m.get("repl", "<*>")))
        except (re.error, KeyError, TypeError):
            continue
    masks += [(re.compile(r"\b\d+\b"), "<NUM>")]
    tc = TemplateMinerConfig()
    tc.drain_sim_th, tc.drain_depth, tc.profiling_enabled = 0.45, 5, False
    tm = TemplateMiner(config=tc)
    import pyarrow as pa
    import pyarrow.parquet as pq
    groups = list(rx.groupindex)
    ren = {g: (r if r not in ("other",) else g) for g, r in roles.items()}
    seen_r = set()
    for g in list(ren):                                         # two groups with the same role: keep the first under the role name
        if ren[g] in seen_r:
            ren[g] = g
        seen_r.add(ren[g])
    out.mkdir(parents=True, exist_ok=True)
    memo: dict[str, int] = {}                                   # repeated messages skip Drain3 (BGL: 4.7M lines, far fewer distinct)
    writer, n_rec, bad, ts_ok, t0, i = None, 0, 0, 0, time.time(), -1
    CHUNK = 500_000
    csv_path = out / "structured.csv"
    if csv and csv_path.exists():
        csv_path.unlink()

    def flush(cols: dict, line_ids: list):
        nonlocal writer, n_rec, ts_ok
        if not line_ids:
            return
        df = pd.DataFrame({ren.get(g, g): cols[g] for g in groups})
        df["line_id"] = line_ids
        if "timestamp" in df:
            df["ts"] = parse_ts(df["timestamp"], spec.get("timestamp_format"))
            ts_ok += int(df["ts"].notna().sum())
        if "level" in df and spec.get("level_map"):
            df["level_norm"] = df["level"].map(spec["level_map"]).fillna(df["level"])
        ids = []
        for msg in df["message"].fillna("").tolist():
            e = memo.get(msg)
            if e is None:
                mm = msg
                for p, r in masks:
                    mm = p.sub(r, mm)
                e = tm.add_log_message(mm)["cluster_id"]
                if len(memo) < 2_000_000:
                    memo[msg] = e
            ids.append(e)
        df["event_id"] = ids
        for c in df.columns:                                    # one schema for every chunk
            if c not in ("line_id", "ts", "event_id"):
                df[c] = df[c].astype("string")
        t = pa.Table.from_pandas(df, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(out / "structured.parquet", t.schema)
        writer.write_table(t.cast(writer.schema))
        if csv:
            df.drop(columns=["timestamp"], errors="ignore").to_csv(csv_path, index=False, mode="a", header=not csv_path.exists())
        n_rec += len(df)

    cols = {g: [] for g in groups}
    line_ids: list[int] = []
    errs: list[dict] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            line = line.rstrip("\r\n")
            m = rx.match(line)
            if m is None:
                # a real continuation (stack trace etc.) is indented or carries no timestamp; anything else is a record the regex
                # missed and must NOT be glued onto the previous one (it may be the FAILURE line itself)
                if line_ids and line.strip() and (line[:1].isspace() or not _TSLIKE.search(line)):
                    cols[msg_g][-1] = (cols[msg_g][-1] or "") + " " + line.strip()
                elif line.strip():
                    bad += 1
                    if len(errs) < 10_000:
                        errs.append({"line_id": i, "line": line[:500]})
                continue
            for g, v in m.groupdict().items():
                cols[g].append(v)
            line_ids.append(i)
            if len(line_ids) >= CHUNK:
                flush(cols, line_ids)
                cols, line_ids = {g: [] for g in groups}, []
    flush(cols, line_ids)
    if writer is not None:
        writer.close()
    pd.DataFrame(errs, columns=["line_id", "line"]).to_parquet(out / "parse_errors.parquet", index=False)
    tpl = pd.DataFrame([{"event_id": c.cluster_id, "template": c.get_template(), "n_lines": c.size} for c in tm.drain.clusters]) \
        .sort_values("n_lines", ascending=False)
    # Drain3 sizes count only the messages that reached it (memo hits skipped it): recount from the data
    cnt = pq.read_table(out / "structured.parquet", columns=["event_id"]).to_pandas().event_id.value_counts()
    tpl["n_lines"] = tpl.event_id.map(cnt).fillna(0).astype(int)
    tpl = tpl.sort_values("n_lines", ascending=False)
    tpl.to_parquet(out / "templates.parquet", index=False)
    if csv:
        tpl.to_csv(out / "templates.csv", index=False)
    rep = {"lines_read": i + 1, "records": n_rec, "unparsed": bad, "templates": len(tpl),
           "columns": [ren.get(g, g) for g in groups] + ["line_id", "ts", "event_id"], "ts_parsed": ts_ok / max(n_rec, 1),
           "seconds": round(time.time() - t0, 1)}
    (out / "parse_report.json").write_text(json.dumps({"spec": spec, "report": rep}, indent=1, default=str), encoding="utf-8")
    return rep


def relaxations(spec: dict) -> list[dict]:
    """Safe widenings of an accepted regex, each verified before use: an optional trailing message (records with an empty
    message), and a fixed level alternation widened to any upper-case word. Applied alone and together."""
    rx = spec["regex"]
    msg = next((g for g, r in spec["roles"].items() if r == "message"), "message")
    lev = next((g for g, r in spec["roles"].items() if r == "level"), None)
    a = re.sub(rf"\\s\+\(\?P<{msg}>\.\*\)\$$", rf"(?:\\s+(?P<{msg}>.*))?\\s*$", rx)
    b = re.sub(rf"\(\?P<{lev}>[A-Z|]+\)", rf"(?P<{lev}>[A-Z]+)", rx) if lev else rx
    ab = re.sub(rf"\(\?P<{lev}>[A-Z|]+\)", rf"(?P<{lev}>[A-Z]+)", a) if lev else a
    return [{**spec, "regex": r} for r in dict.fromkeys([a, b, ab]) if r != rx and compile_spec({"regex": r})]


def run(path: str, name: str | None = None, max_lines: int | None = None, csv: bool = False, use_llm: bool = True) -> dict:
    p = Path(path)
    spec, log = infer_spec(p, use_llm)
    out = ROOT / "data" / "dynparse" / (name or p.stem)
    rep = convert(p, spec, out, max_lines, csv)
    # whole-file repair: the 300-line sample rarely holds the rare line shapes, and rare lines are often the failures
    # (BGL: SEVERE / FAILURE levels were 1.2% of the file and 0% of the sample). Show the LLM real unparsed lines, keep the widened
    # spec only if it parses the sample at least as well AND parses most of those lines; then convert again.
    if rep["unparsed"] > 0:                                          # free, mechanical relaxations first (no LLM)
        errs = pd.read_parquet(out / "parse_errors.parquet").line.tolist()
        lines = sample_lines(p)
        base_m = verify(spec, errs[:2000])["match_rate"]
        best, best_m = None, base_m + 0.01                           # must fix at least 1% of the missed lines
        for cand in relaxations(spec):
            v, vm = verify(cand, lines), verify(cand, errs[:2000])
            if v["ok"] and v["match_rate"] >= spec.get("verified", {}).get("match_rate", 0) and vm["match_rate"] >= best_m:
                best, best_m = cand, vm["match_rate"]
        if best is not None:
            spec = {**best, "verified": verify(best, lines) | {"failing": None}, "fingerprint": spec.get("fingerprint")}
            (SPEC_DIR / f"{spec['fingerprint']}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
            rep = convert(p, spec, out, max_lines, csv)
            log["relaxed"] = {"missed_lines_now_match": best_m, "regex": spec["regex"]}
    for attempt in range(2):
        if not use_llm or rep["unparsed"] <= 0.001 * max(rep["lines_read"], 1):
            break
        errs = pd.read_parquet(out / "parse_errors.parquet").line.tolist()
        rng = random.Random(attempt)
        miss = rng.sample(errs, min(40, len(errs)))
        budget = _llm()
        cand = ask_spec(shapes(sample_lines(p)), budget, spec,
                        {"match_rate": 1 - rep["unparsed"] / rep["lines_read"], "ts_rate": 1.0, "failing": miss,
                         "error": f"{rep['unparsed']:,} lines of the full file did not match; examples below"})
        if cand is None:
            break
        lines = sample_lines(p)
        v_old, v_new, v_miss = verify(spec, lines), verify(cand, lines), verify(cand, miss)
        log.setdefault("file_repair", []).append({"attempt": attempt, "sample_match": v_new["match_rate"], "missed_lines_now_match": v_miss["match_rate"],
                                                   "semantic_error": v_new["error"]})
        if v_new["ok"] and v_new["match_rate"] >= v_old["match_rate"] and v_miss["match_rate"] >= 0.8:
            spec = {**cand, "verified": v_new | {"failing": None}, "fingerprint": spec.get("fingerprint")}
            (SPEC_DIR / f"{spec['fingerprint']}.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
            rep = convert(p, spec, out, max_lines, csv)
            log["source"] = "llm (file-repaired)"
    res = {"file": str(p), "spec_source": log.get("source"), "format": spec.get("format_name"), "notes": spec.get("notes"),
           "regex": spec["regex"], "roles": spec["roles"], "inference": log, "conversion": rep, "out": str(out)}
    print(json.dumps(res, indent=1, default=str))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--name")
    ap.add_argument("--max-lines", type=int)
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    run(a.file, a.name, a.max_lines, a.csv, not a.no_llm)
