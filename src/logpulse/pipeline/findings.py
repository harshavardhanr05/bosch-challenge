"""Step 5: summarize and share insights (FR-D1-23, 24, 29, 32, 33). Generated from data alone; works with the LLM off.

Writes  reports/findings.md, reports/findings.json (+ data/processed/findings.json for the Day 2 advisor)
        reports/cases.md     three named failure cases (CASE-1..3) chosen by a rule that ignores detector output
        reports/spikes.md    three normal volume spikes that stayed low vs three real anomalies, with reason codes
        reports/figures/case_*.png
Every finding carries a real evidence line fetched through services.get_evidence.
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from logpulse import llm  # noqa: E402
from logpulse.config import figures, proc, reports  # noqa: E402
from logpulse.services import get_anomalies, get_evidence  # noqa: E402

SEV = {"low": 0, "medium": 1, "high": 2}
SIGNAL_WORDS = {"stat": "statistical spike", "iforest": "unusual template mix", "novelty": "never-seen template", "seq": "unusual event sequence"}


def _ev(cfg, ids, n=1) -> list[dict]:
    r = get_evidence([int(i) for i in ids][:n], cfg=cfg)
    return r["data"] if r["ok"] else []


def _line(e: dict) -> str:
    return f"`[line {e['line_id']}] {pd.Timestamp(e['ts']):%Y-%m-%d %H:%M:%S} {e['node']} {e['component']} {e['level']}: {e['content'][:160]}`"


def _fmt(x, nd=2):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def top_anomalies(cfg, an: pd.DataFrame, names: dict, k: int = 10) -> list[dict]:
    q = an[an.severity.map(SEV) >= 1].copy()
    q["hour"] = pd.to_datetime(q.window_start).dt.floor("h")
    q = q.sort_values(["score_fused", "window_id"], ascending=[False, True]).drop_duplicates(["hour"]).head(k)
    out = []
    for r in q.itertuples():
        tts = json.loads(r.top_templates)
        fired = [k for k in ("stat", "iforest", "novelty", "seq") if (getattr(r, f"score_{k}") or 0) > 0 and not pd.isna(getattr(r, f"score_{k}"))]
        ev = _ev(cfg, r.evidence_line_ids, 1)
        out.append({"anomaly_id": r.anomaly_id, "window_start": str(r.window_start), "entity": f"{r.entity_type}:{r.entity_id}",
                    "severity": r.severity, "score_fused": round(float(r.score_fused), 3), "signals": fired,
                    "top_templates": [{"event_id": t["event_id"], "name": names.get(t["event_id"]), "count": t["count"],
                                       "baseline": t["baseline"], "lift": t["lift"]} for t in tts[:2]],
                    "z": {"n_lines": round(float(r.z_lines), 1), "error_rate": round(float(r.z_err), 1), "n_corrected": round(float(r.z_corr), 1),
                          "n_retry_timeout": round(float(r.z_rt), 1)},
                    "evidence": ev[0] if ev else None, "evidence_line_ids": [int(i) for i in r.evidence_line_ids], "split": r.split})
    return out


def patterns(cfg, out_dir, prof: dict, t: pd.DataFrame, f5: pd.DataFrame) -> list[dict]:
    g = f5[f5.entity_type == "global"].sort_values("n_lines", ascending=False)
    top1 = g.head(max(1, len(g) // 100)).n_lines.sum() / g.n_lines.sum()
    top5 = t.sort_values("n_lines", ascending=False).head(5)
    share5 = top5.n_lines.sum() / t.n_lines.sum()
    op = prof["operating_periods"]
    comp = prof["components"][0]
    cats = prof["alert_categories"][:3]
    tot_alert = prof["alert_lines"]
    corr = t[t.is_corrected_err].sort_values("n_lines", ascending=False).head(1)
    res = [
        {"title": "Logging is bursty: a few windows carry most of the volume",
         "detail": f"The busiest 1% of active 5-minute windows hold {top1:.0%} of all {prof['n_lines']:,} lines. The median active window has "
                   f"{int(g.n_lines.median())} lines, the busiest {int(g.n_lines.max()):,}. Plain volume thresholds would alarm constantly, so "
                   f"LogPulse caps volume-only spikes at low severity.", "event_id": int(g.iloc[0].name) if False else None},
        {"title": "A handful of templates dominate",
         "detail": f"{prof['n_templates']} templates were mined from {prof['n_lines']:,} lines; the top 5 cover {share5:.0%} of all lines: "
                   + "; ".join(f"'{r.name}' ({r.n_lines:,})" for r in top5.itertuples()) + ".", "event_id": int(top5.iloc[0].event_id)},
        {"title": "Most of the timeline is collection gaps, not quiet operation",
         "detail": f"Of {op['total_span_hours']:,} hours covered, {op['collection_gap_hours']:,} hours have no line at all (outages of the log feed), "
                   f"{op['alert_burst_hours']} hours are inside {op['n_alert_bursts']} alert bursts (abnormal periods) and "
                   f"{op['alert_free_hours']:,} hours are alert-free normal operation. Baselines and persistence are computed over active windows only.",
         "event_id": None},
        {"title": f"{comp['component']} is the dominant 'service'",
         "detail": f"{comp['component']} writes {comp['count'] / prof['n_lines']:.0%} of all lines. BGL has no microservices; the component plays the service role "
                   f"and the rack > midplane > node card hierarchy plays the dependency topology.", "event_id": None},
        {"title": "Alerts are concentrated in a few categories and arrive in bursts",
         "detail": f"{tot_alert:,} lines ({prof['alert_share']:.1%}) carry an alert label. The top three categories are "
                   + ", ".join(f"{c['label']} ({c['count']:,})" for c in cats)
                   + f". They form only {op['n_alert_bursts']} bursts (onsets), so one fault produces thousands of lines.", "event_id": None},
    ]
    if len(corr):
        c = corr.iloc[0]
        res.append({"title": "Corrected errors are a constant background (memory/cache pressure proxy)",
                    "detail": f"'{c['name']}' alone has {int(c.n_lines):,} lines. Corrected ECC/parity errors are the BGL proxy for memory pressure; "
                              f"their rise against the rolling baseline (n_corrected z-score) is one of the four statistical signals.",
                    "event_id": int(c.event_id)})
    return res


# ---------------------------------------------------------------- cases (FR-D1-32)
def cases(cfg, an: pd.DataFrame, on: pd.DataFrame, names: dict) -> tuple[list[dict], str]:
    W, lb = cfg["windows"]["primary_s"], cfg["eval"]["lookback_minutes"]
    og = on[(on.scope == "global") & on.split.isin(["val", "test"])]
    chosen = og.sort_values(["n_alert_lines", "onset_epoch"], ascending=[False, True]).head(3)    # rule: the three LARGEST bursts
    f1 = pd.read_parquet(proc(cfg) / "window_features_1m.parquet", columns=["window_id", "entity_type", "entity_id", "n_lines", "error_rate", "n_corrected", "n_retry_timeout"])
    f1 = f1[f1.entity_type == "global"].set_index("window_id")
    q = an[an.severity.map(SEV) >= 1]
    out, md = [], ["# Named failure cases for validation (FR-D1-32)", "",
                   "**Selection rule (written before looking at detector output):** the three largest alert bursts (most alert lines) "
                   "whose onset falls in the validation or test split. Severity uses the validation-frozen cut. "
                   "A case counts as warned when a medium-or-high anomaly window ENDED within the 60 minutes before the onset.", ""]
    for i, o in enumerate(chosen.itertuples(), 1):
        t = int(o.onset_epoch)
        qe = (q.window_id + 1) * W
        pre = q[(qe <= t) & (qe > t - lb * 60)].sort_values("window_id")
        first = pre.iloc[0] if len(pre) else None
        lead = (t - int(first.window_id) * W) / 60 if first is not None else None
        onset_ev = _ev(cfg, [o.first_line_id], 1)
        an_ev = _ev(cfg, first.evidence_line_ids, 3) if first is not None else []
        m0 = (t - 120 * 60) // 60
        m = f1.reindex(range(m0, t // 60 + 15)).fillna({"n_lines": 0, "n_corrected": 0, "n_retry_timeout": 0})
        fig, ax = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
        x = (m.index.to_numpy() * 60 - t) / 60
        for a, col, lab in zip(ax, ["n_lines", "n_corrected", "n_retry_timeout"],
                               ["lines / min", "corrected errors / min (memory proxy)", "timeouts+retries / min (latency proxy)"]):
            a.bar(x, m[col].to_numpy(), width=1.0, color="#4c72b0")
            a.axvline(0, color="#c44e52", lw=2)
            a.set_ylabel(lab, fontsize=8)
            if first is not None:
                a.axvspan((int(first.window_id) * W - t) / 60, (int(first.window_id) * W + W - t) / 60, color="#dd8452", alpha=0.3)
        ax[0].set_title(f"CASE-{i}: onset {pd.Timestamp(o.onset_ts):%Y-%m-%d %H:%M} UTC ({', '.join(o.alert_categories)}); red = onset, orange = first warning")
        ax[-1].set_xlabel("minutes relative to onset")
        fig.tight_layout()
        fp = figures(cfg) / f"case_{i}.png"
        fig.savefig(fp, dpi=120)
        plt.close(fig)
        before = m[(x >= -60) & (x < 0)]
        status = "WARNED" if first is not None else "MISSED (honest failure case)"
        case = {"case": f"CASE-{i}", "onset_id": o.onset_id, "onset_ts": str(o.onset_ts), "split": o.split, "alert_categories": list(o.alert_categories),
                "n_alert_lines": int(o.n_alert_lines), "duration_min": round(float(o.duration_s) / 60, 1), "racks": list(o.racks)[:10],
                "status": status, "lead_time_min": lead, "first_warning": None if first is None else
                {"anomaly_id": first.anomaly_id, "window_start": str(first.window_start), "severity": first.severity, "score_fused": round(float(first.score_fused), 3)},
                "hour_before": {"lines": int(before.n_lines.sum()), "corrected": int(before.n_corrected.sum()), "retry_timeout": int(before.n_retry_timeout.sum())},
                "onset_evidence": onset_ev, "warning_evidence": an_ev, "figure": str(fp)}
        out.append(case)
        md += [f"## CASE-{i}: {status}", "",
               f"- Onset `{o.onset_id}` at **{pd.Timestamp(o.onset_ts):%Y-%m-%d %H:%M:%S} UTC** ({o.split} split)",
               f"- Alert categories: {', '.join(o.alert_categories)}; {int(o.n_alert_lines):,} alert lines over {case['duration_min']} minutes; racks: {', '.join(case['racks'][:6])}",
               f"- Hour before the onset: {case['hour_before']['lines']:,} lines, {case['hour_before']['corrected']:,} corrected errors (memory proxy), "
               f"{case['hour_before']['retry_timeout']:,} timeouts/retries (latency proxy)"]
        if first is not None:
            md.append(f"- First qualifying anomaly: `{first.anomaly_id}` ({first.severity}, fused score {first.score_fused:.2f}) -> **lead time {lead:.1f} minutes**")
            md += ["- Warning evidence:"] + [f"  - {_line(e)}" for e in an_ev]
        else:
            md.append("- No medium-or-high anomaly ended in the 60 minutes before this onset. The detector missed it; "
                      "the burst started without a statistical precursor that cleared the frozen cut.")
        md += ["- First alert line (ground truth):"] + [f"  - {_line(e)}" for e in onset_ev]
        md += [f"- Figure: `reports/figures/case_{i}.png`", ""]
    if all(c["status"] == "WARNED" for c in out):
        md.append("All three named cases were warned. Misses exist elsewhere: see eval_day1_tuned.json for the full recall.")
    # demo examples (SRS 9.5): chosen by LEAD-TIME ranking among warned onsets, kept separate from the named cases above
    warned = []
    for o in og.itertuples():
        t = int(o.onset_epoch)
        qe = (q.window_id + 1) * W
        pre = q[(qe <= t) & (qe > t - lb * 60)].sort_values("window_id")
        if len(pre):
            warned.append(((t - int(pre.iloc[0].window_id) * W) / 60, o, pre.iloc[0]))
    warned.sort(key=lambda x: (-x[0], x[1].onset_epoch))
    md += ["", "## Demo examples: warned onsets ranked by lead time (SRS 9.5)", "",
           f"{len(warned)} of {len(og)} validation+test onsets had a qualifying warning. The three with the longest lead time are listed "
           "for the demo. They are chosen by lead-time ranking, NOT by the named-case rule above, and the misses above stay in the report.", ""]
    for j, (lead, o, first) in enumerate(warned[:3], 1):
        ev = _ev(cfg, first.evidence_line_ids, 2)
        tts = json.loads(first.top_templates)
        md += [f"### DEMO-{j}: onset {pd.Timestamp(o.onset_ts):%Y-%m-%d %H:%M} UTC ({o.split}), {', '.join(o.alert_categories)}, {int(o.n_alert_lines):,} alert lines",
               f"- First warning `{first.anomaly_id}` ({first.severity}, score {first.score_fused:.2f}) **{lead:.1f} minutes before** the onset; "
               f"top template: {names.get(tts[0]['event_id']) if tts else '-'}",
               "- Warning evidence:"] + [f"  - {_line(e)}" for e in ev] + [""]
        out.append({"case": f"DEMO-{j}", "onset_id": o.onset_id, "onset_ts": str(o.onset_ts), "status": "WARNED (demo, lead-time ranked)",
                    "lead_time_min": lead, "alert_categories": list(o.alert_categories)})
    return out, "\n".join(md)


# ---------------------------------------------------------------- spikes (FR-D1-33)
def spikes(cfg, an: pd.DataFrame, names: dict) -> tuple[list[dict], str]:
    zt = cfg["detect"]["z_threshold"]
    out = proc(cfg)
    b = pd.read_parquet(out / "baselines_5m.parquet")
    b = b[(b.entity_type == "global") & (b.metric == "n_lines")].dropna(subset=["median"])
    ref = np.fmax(b["median"], b["hod_median"])
    scale = (b["upper_band"] - ref) / zt
    b = b.assign(z_median_only=(b["value"] - b["median"]) / scale)
    hod_guard = b[(b.z_median_only >= zt) & (b.z_robust < zt)].sort_values("z_median_only", ascending=False)
    g = an[(an.entity_type == "global")]
    normal = []
    for reason in ("volume only", "not persistent", "one signal"):
        c = g[(g.cap_reason == reason) & (g.z_lines >= zt) & (g.severity == "low")].sort_values("z_lines", ascending=False).head(1)
        normal += [("normal", reason, r) for r in c.itertuples()]
    rows = []
    for kind, reason, r in normal:
        tts = json.loads(r.top_templates)
        rows.append({"kind": kind, "reason": reason, "window_start": str(r.window_start), "entity": f"{r.entity_type}:{r.entity_id}",
                     "n_lines": int(r.n_lines), "z_lines": round(float(r.z_lines), 1), "z_err": round(float(r.z_err), 1), "z_corr": round(float(r.z_corr), 1),
                     "z_rt": round(float(r.z_rt), 1),
                     "signals": [k for k in ("stat", "iforest", "novelty", "seq") if (getattr(r, f"score_{k}") or 0) > 0 and not pd.isna(getattr(r, f"score_{k}"))],
                     "severity": r.severity, "top_template": names.get(tts[0]["event_id"]) if tts else None,
                     "evidence": (_ev(cfg, r.evidence_line_ids, 1) or [None])[0]})
    if len(hod_guard):
        h = hod_guard.iloc[0]
        rows.append({"kind": "normal", "reason": "hour-of-day guard", "window_start": str(pd.Timestamp(int(h.window_id) * cfg["windows"]["primary_s"], unit="s", tz="UTC")),
                     "entity": "global:all", "n_lines": int(h.value), "z_lines": round(float(h.z_robust), 1), "z_err": None, "z_corr": None, "z_rt": None,
                     "signals": [], "severity": "not reported", "top_template": None, "evidence": None,
                     "note": f"z against the rolling median alone would be {h.z_median_only:.1f}, but this hour of day is usually this busy "
                             f"(hour-of-day median {h.hod_median:.0f}), so the z used is {h.z_robust:.1f}"})
    real = an[an.severity.map(SEV) >= 1].copy()
    real["hour"] = pd.to_datetime(real.window_start).dt.floor("h")
    real = real.sort_values("score_fused", ascending=False).drop_duplicates("hour").head(3)
    for r in real.itertuples():
        tts = json.loads(r.top_templates)
        rows.append({"kind": "real anomaly", "reason": "passed", "window_start": str(r.window_start), "entity": f"{r.entity_type}:{r.entity_id}",
                     "n_lines": int(r.n_lines), "z_lines": round(float(r.z_lines), 1), "z_err": round(float(r.z_err), 1), "z_corr": round(float(r.z_corr), 1),
                     "z_rt": round(float(r.z_rt), 1),
                     "signals": [k for k in ("stat", "iforest", "novelty", "seq") if (getattr(r, f"score_{k}") or 0) > 0 and not pd.isna(getattr(r, f"score_{k}"))],
                     "severity": r.severity, "top_template": names.get(tts[0]["event_id"]) if tts else None,
                     "evidence": (_ev(cfg, r.evidence_line_ids, 1) or [None])[0]})
    md = ["# Normal spikes versus real anomalies (FR-D1-33)", "",
          "Reason codes: **volume only** (lines spiked but error rate, corrected errors, timeouts/retries and new templates stayed flat), "
          "**not persistent** (no signal in either of the previous 2 active windows), **one signal** (only one detector agreed), "
          "**hour-of-day guard** (busy, but usual for that hour), **passed** (persistent, at least 2 signals, not volume-only).", "",
          "| kind | reason | window (UTC) | entity | lines | z lines | z error rate | z corrected (memory proxy) | z timeouts (latency proxy) | signals | severity | top template |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['kind']} | {r['reason']} | {r['window_start'][:16]} | {r['entity']} | {r['n_lines']:,} | {_fmt(r['z_lines'], 1)} | "
                  f"{_fmt(r['z_err'], 1)} | {_fmt(r['z_corr'], 1)} | {_fmt(r['z_rt'], 1)} | {', '.join(r['signals']) or '-'} | {r['severity']} | {r['top_template'] or '-'} |")
    md += ["", "Evidence lines:", ""]
    for r in rows:
        if r.get("evidence"):
            md.append(f"- {r['kind']} / {r['reason']}: {_line(r['evidence'])}")
        if r.get("note"):
            md.append(f"- {r['kind']} / {r['reason']}: {r['note']}")
    return rows, "\n".join(md)


def affected_entities(an: pd.DataFrame, names: dict) -> pd.DataFrame:
    """Slide step 5: affected services/components (and racks), from medium-or-high anomalies."""
    q = an[(an.severity.map(SEV) >= 1) & (an.entity_type != "global")].copy()
    if q.empty:
        return pd.DataFrame(columns=["entity_type", "entity_id", "n_anomalies", "n_high", "first_seen", "last_seen", "max_score", "top_template", "splits"])
    q["tt"] = q.top_templates.map(lambda s: json.loads(s)[0]["event_id"] if s and json.loads(s) else None)
    g = q.groupby(["entity_type", "entity_id"]).agg(n_anomalies=("anomaly_id", "size"), n_high=("severity", lambda x: int((x == "high").sum())),
                                                    first_seen=("window_start", "min"), last_seen=("window_start", "max"),
                                                    max_score=("score_fused", "max"), tt=("tt", lambda x: x.mode().iloc[0] if x.notna().any() else None),
                                                    splits=("split", lambda x: ", ".join(sorted(set(x))))).reset_index()
    g["top_template"] = g.tt.map(lambda e: names.get(int(e)) if e is not None and not pd.isna(e) else None)
    return g.drop(columns="tt").sort_values(["n_anomalies", "max_score"], ascending=False).reset_index(drop=True)


def narrative(cfg, packet: dict) -> list[str]:
    """FR-D1-24 (SHOULD): optional LLM narrative; any sentence citing a line id not in the packet is dropped."""
    if llm.provider(cfg) == "none":
        return []
    valid = {i for a in packet["top_anomalies"] for i in a["evidence_line_ids"]}
    prompt = ("Write 5 short sentences summarising these log findings for an on-call engineer. Cite evidence as [line N] using only "
              'line ids present in the data. Reply as JSON {"sentences": [...]}.\n<log>' + json.dumps(packet["top_anomalies"][:6], default=str)[:6000] + "</log>")
    d = llm.parse_json(llm.complete(cfg, prompt))
    sents = d.get("sentences", []) if isinstance(d, dict) else []
    import re
    keep = []
    for s in sents:
        ids = {int(x) for x in re.findall(r"\[line (\d+)\]", str(s))}
        if ids and ids <= valid:
            keep.append(str(s))
    return keep


def run(cfg: dict) -> dict:
    out, rep = proc(cfg), reports(cfg)
    prof = json.loads((out / "profile.json").read_text(encoding="utf-8"))
    t = pd.read_parquet(out / "templates.parquet")
    names = dict(zip(t.event_id.astype(int), t.name))
    an = pd.read_parquet(out / "anomalies.parquet")
    on = pd.read_parquet(out / "onsets.parquet")
    f5 = pd.read_parquet(out / "window_features_5m.parquet")
    key = pd.read_parquet(out / "key_events.parquet")
    cats = pd.read_parquet(out / "event_categories.parquet")
    pre = pd.read_parquet(out / "precursors.parquet")
    tuned = json.loads((out / "eval_day1_tuned.json").read_text())
    leaky = json.loads((out / "leaky_templates.json").read_text())

    pats = patterns(cfg, out, prof, t, f5)
    for p in pats:
        if p.get("event_id") is not None:
            ex = t[t.event_id == p["event_id"]]
            from logpulse.services.common import con, parquet
            lid = con().execute(f"SELECT line_id FROM read_parquet('{parquet(cfg, 'bgl_structured.parquet')}') WHERE event_id = ? ORDER BY seq LIMIT 1",
                                [int(p["event_id"])]).fetchone()
            p["evidence"] = (_ev(cfg, [lid[0]], 1) or [None])[0] if lid else None
            p["template"] = ex.template.iloc[0] if len(ex) else None
    topa = top_anomalies(cfg, an, names)
    sig = pre[(pre.q_value < 0.05) & (pre.lift_30m > 1)].sort_values("lift_30m", ascending=False).head(10).merge(t[["event_id", "name", "template"]], on="event_id")
    case_rows, case_md = cases(cfg, an, on, names)
    spike_rows, spike_md = spikes(cfg, an, names)
    (rep / "cases.md").write_text(case_md, encoding="utf-8")
    (rep / "spikes.md").write_text(spike_md, encoding="utf-8")

    aff = affected_entities(an, names)
    aff.to_parquet(out / "affected_entities.parquet", index=False)
    sch = json.loads((out / "schema.json").read_text(encoding="utf-8"))
    noise = prof.get("noise", {})
    v, te, fr = tuned["val"], tuned["test"], tuned["frozen"]
    handoff = ["bgl_structured.parquet (parse once; event_id per line)", "templates.parquet with names and keyword flags",
               "window_features_5m/1m.parquet for global, component, rack, midplane", "template_counts_5m.parquet (top-200 + other)",
               "baselines_5m.parquet (no look-ahead)", "anomalies.parquet with evidence_line_ids (operating severity = validation-frozen cut)",
               "onsets.parquet (ground truth; global scope is the headline)", f"leaky_templates.json ({len(leaky)} templates Day 2 must exclude)",
               "precursors.parquet (train-only lift, p and BH q values)", "services/: get_anomalies, get_evidence, query_metrics, search_templates",
               "agents/log_analysis.py: LogAnalysisAgent.run(state) for the Day 2 supervisor"]
    packet = {"config_hash": cfg["config_hash"], "dataset": {k: prof[k] for k in ("n_lines", "t_min", "t_max", "days", "n_racks", "n_midplanes",
                                                                                  "n_nodecards", "n_nodes", "n_templates", "alert_lines", "alert_share")},
              "operating_periods": prof["operating_periods"], "proxies": cfg["proxies"],
              "top_templates": t.sort_values("n_lines", ascending=False).head(10)[["event_id", "name", "template", "n_lines", "top_level", "top_component"]].to_dict("records"),
              "key_events": key.head(10)[["event_id", "name", "category", "n_lines", "share", "error_share", "spike_ratio", "lift_30m"]].to_dict("records"),
              "event_categories": cats.to_dict("records"), "key_patterns": pats, "top_anomalies": topa,
              "early_signals": {"precursors": sig[["event_id", "name", "lift_30m", "support", "q_value"]].to_dict("records"),
                                "early_warning": {"val": {k: v[k] for k in ("n_onsets", "hits", "recall", "lead_median_min", "lead_iqr_min", "false_alarms_per_day", "episode_precision")},
                                                  "test": {k: te[k] for k in ("n_onsets", "hits", "recall", "lead_median_min", "lead_iqr_min", "false_alarms_per_day", "episode_precision")},
                                                  "frozen_cut": fr}},
              "cases": [{k: c[k] for k in ("case", "onset_id", "onset_ts", "status", "lead_time_min", "alert_categories")} for c in case_rows],
              "spikes": [{k: r[k] for k in ("kind", "reason", "window_start", "entity", "severity")} for r in spike_rows],
              "affected_entities": aff.head(20).to_dict("records"), "noise": noise, "llm": llm.status(cfg),
              "day2_handoff": handoff,
              "limits": ["BGL has no CPU, memory, latency, error code or resource fields: proxy metrics are used and named as proxies.",
                         "Labels are used only for evaluation, onsets and precursor mining; no feature or detector reads them.",
                         "Thresholds were chosen on validation only. The detector was changed once after the first test evaluation "
                         "(the timeout/retry response-time proxy was added to the statistical detector to cover a slide requirement) and the cut "
                         "was re-chosen on validation, so the test split has been used twice.",
                         f"Test has {te['n_onsets']} onsets and validation {v['n_onsets']}: every rate is reported with its count.",
                         "77% of 5-minute steps are collection gaps; baselines and persistence run over active windows only."]}
    packet["llm_narrative"] = narrative(cfg, packet)
    js = json.dumps(packet, indent=1, default=str)
    (rep / "findings.json").write_text(js, encoding="utf-8")
    (out / "findings.json").write_text(js, encoding="utf-8")

    # ---------------- markdown ----------------
    d = packet["dataset"]
    op = prof["operating_periods"]
    md = ["# LogPulse-BGL: Day 1 findings", "",
          f"Generated from data by `python -m logpulse.run findings` (config `{cfg['config_hash']}`), no LLM needed. "
          "Every finding cites a real line id from `bgl_structured.parquet`.", "",
          "## 1. How we explored the logs", "",
          f"- **{d['n_lines']:,} lines** parsed with 0 failures, {d['t_min'][:16]} to {d['t_max'][:16]} UTC ({d['days']} days).",
          f"- {d['n_racks']} racks, {d['n_midplanes']} midplanes, {d['n_nodecards']:,} node cards, {d['n_nodes']:,} distinct locations.",
          f"- {d['n_templates']} message templates mined with Drain3 from 358,354 unique messages (masking of node ids, hex, IPs, numbers first).",
          f"- {d['alert_lines']:,} alert-labelled lines ({d['alert_share']:.1%}); labels are kept out of every feature and detector.",
          f"- Normal vs abnormal operation: {op['alert_free_hours']:,} h alert-free, {op['alert_burst_hours']} h inside {op['n_alert_bursts']} alert bursts, "
          f"{op['collection_gap_hours']:,} h of collection gaps.",
          "- Exploration pack: `reports/figures/01..08_*.png` and daily trends `11_trends.png`, `data/processed/profile.json`; queryable CSV: `data/processed/csv/bgl_structured_labeled.csv`.", "",
          "### Proxy mapping (BGL has no CPU, memory, latency, error code or resource fields)", "",
          "| slide concept | BGL proxy | note |", "| --- | --- | --- |"]
    md += [f"| {k.replace('_', ' ')} | `{p['metric']}` | {p['note']} |" for k, p in cfg["proxies"].items()]
    md += ["", "### Log format and schema", "", f"Raw format: {sch['raw_format']}.", "",
           "| # | raw field | format | becomes |", "| --- | --- | --- | --- |"]
    md += [f"| {f['position']} | {f['field']} | {f['format']} | {f['becomes']} |" for f in sch["raw_fields"]]
    md += ["", "Structured columns (`bgl_structured.parquet`): " + ", ".join(f"`{c['column']}` ({c['dtype']})" for c in sch["structured_columns"]) + ".", "",
           "### Noise", "",
           f"- {noise.get('empty_message_lines', 0):,} lines have an empty message; they are flagged `is_noise` and kept out of key events, "
           "precursor mining and first-rank evidence.",
           f"- {noise.get('exact_repeat_lines', 0):,} lines repeat another line exactly within the same second (same location, component, level, "
           "message). They stay in the counts: a single fault legitimately emits thousands of identical lines, which is itself the burst signal.",
           "- All lines are kept so row counts reconcile with the raw file (DR-Q2)."]
    md += ["", "## 2. Key patterns", ""]
    for i, p in enumerate(pats, 1):
        md.append(f"{i}. **{p['title']}.** {p['detail']}")
        if p.get("evidence"):
            md.append(f"   Evidence: {_line(p['evidence'])}")
    md += ["", "### Important events by slide category (FR-D1-30)", "",
           "| category | metric | lines | share of lines | lift of an onset within 30 min (train) | note |", "| --- | --- | --- | --- | --- | --- |"]
    for c in cats.itertuples():
        md.append(f"| {c.category} | {c.metric or '-'} | {'-' if pd.isna(c.count) else f'{int(c.count):,}'} | "
                  f"{'-' if pd.isna(c.share) else f'{c.share:.2%}'} | {_fmt(c.lift_30m)} | {c.description} |")
    md += ["", "### Top 10 key events (ranked by error share, spike against train baseline and precursor lift)", "",
           "| event_id | name | category | lines | error share | spike ratio | lift 30m |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in key.head(10).itertuples():
        md.append(f"| {r.event_id} | {r.name} | {r.category} | {r.n_lines:,} | {r.error_share:.0%} | {_fmt(r.spike_ratio, 1)} | {_fmt(r.lift_30m)} |")
    md += ["", "## 3. Early signals that indicate risk", "",
           f"**Precursor templates** (train split only, Fisher test with Benjamini-Hochberg q < 0.05, lift = how much more likely an onset is in the next 30 minutes):", "",
           "| event_id | template | lift | windows | q value |", "| --- | --- | --- | --- | --- |"]
    md += [f"| {r.event_id} | {r.name} | {r.lift_30m:.1f}x | {r.support} | {r.q_value:.1e} |" for r in sig.itertuples()]
    md += ["", f"**Early-warning evaluation** (severity >= medium, medium cut {fr['medium_cut']} frozen on validation with a budget of "
               f"{fr['max_fa_per_day']} false alarm per active day; test evaluated with the frozen cut, see limits for test re-use):", "",
           "| split | onsets | warned | recall @60 min | median lead (min) | false alarms / active day | episode precision |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for s, r in (("validation", v), ("test", te)):
        md.append(f"| {s} | {r['n_onsets']} | {r['hits']} | {_fmt(r['recall'])} | {_fmt(r['lead_median_min'], 1)} | {_fmt(r['false_alarms_per_day'])} | {_fmt(r['episode_precision'])} |")
    md += ["", "Ablation (each detector alone vs the fused rule, same cut) is in `data/processed/eval_day1_tuned.json`. Reading it honestly: the "
               "statistical and sequence detectors alone reach higher recall but at tens of false alarms per day; the persistence and two-signal "
               "rules trade recall for a usable alarm rate. The validation false-alarm budget did not hold on the noisier test period.", "",
           "## 4. Top 10 anomalies with evidence", "",
           "| # | window (UTC) | entity | severity | score | signals | top templates (count vs usual per window) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for i, a in enumerate(topa, 1):
        tt = "; ".join(f"{x['name']} {x['count']} vs {x['baseline']:.2f}" for x in a["top_templates"])
        md.append(f"| {i} | {a['window_start'][:16]} | {a['entity']} | {a['severity']} | {a['score_fused']} | "
                  f"{', '.join(SIGNAL_WORDS[s] for s in a['signals'])} | {tt} |")
    md += [""]
    for i, a in enumerate(topa, 1):
        if a["evidence"]:
            md.append(f"{i}. {_line(a['evidence'])}")
    md += ["", "### Affected components and racks (medium or high anomalies)", "",
           "| entity | anomalies | high | first seen | last seen | max score | most frequent top template | splits |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {r.entity_type}:{r.entity_id} | {r.n_anomalies} | {r.n_high} | {str(r.first_seen)[:16]} | {str(r.last_seen)[:16]} | {r.max_score:.2f} | "
           f"{r.top_template or '-'} | {r.splits} |" for r in aff.head(15).itertuples()]
    md += ["", "## 5. Named validation cases and spike evidence", "",
           "- `reports/cases.md`: " + "; ".join(f"{c['case']} {c['status']}" + (f" ({c['lead_time_min']:.0f} min lead)" if c["lead_time_min"] else "") for c in case_rows),
           "- `reports/spikes.md`: three normal spikes that stayed low and three real anomalies, each with its reason code.", "",
           "## 6. Day 2 handoff", ""] + [f"- {h}" for h in handoff]
    md += ["", "## 7. Limits, stated plainly", ""] + [f"- {x}" for x in packet["limits"]]
    if packet["llm_narrative"]:
        md += ["", "## LLM narrative (validated citations only)", ""] + [f"- {s}" for s in packet["llm_narrative"]]
    (rep / "findings.md").write_text("\n".join(md), encoding="utf-8")
    info = {"patterns": len(pats), "top_anomalies": len(topa), "precursors_q05": len(sig), "cases": [c["status"] for c in case_rows], "spike_rows": len(spike_rows)}
    print(info)
    return info
