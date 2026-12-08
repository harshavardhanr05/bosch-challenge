"""Contract gate between Day 1 and Day 2 (FR-D1-27, SRS 12.9). Checks every shared file against section 4.3 (+16.4):
exists, key columns present, no duplicate keys, no label columns outside bgl_labels (leakage guard), every evidence id
exists, leaky_templates.json exists, and the DR-Q row-count reconciliations.

    python -m logpulse.validate_contracts        -> "ALL CONTRACTS OK" and exit 0, or the list of failures and exit 1
"""
from __future__ import annotations

import json
import sys

import polars as pl

from logpulse.config import _dir, load_config, proc, reports

REQUIRED = {   # file -> (key columns, required columns)
    "bgl_structured.parquet": (["line_id"], "line_id seq epoch ts node rack midplane nodecard type component level is_error event_id content".split()),
    "bgl_labels.parquet": (["line_id"], "line_id label is_alert".split()),
    "templates.parquet": (["event_id"], "event_id template n_lines first_seen last_seen n_nodes top_component error_share is_corrected_err "
                                        "is_retry_timeout is_restart is_noise name severity_class".split()),
    "timeline_5m.parquet": (["window_id"], "window_id window_start is_gap split".split()),
    "window_features_5m.parquet": (["window_id", "entity_type", "entity_id"], "n_lines n_error error_rate n_warning n_distinct_nodes n_distinct_templates "
                                   "n_new_templates template_entropy top_template_share n_corrected n_retry_timeout n_restart".split()),
    "window_features_1m.parquet": (["window_id", "entity_type", "entity_id"], "n_lines n_error error_rate n_corrected n_retry_timeout n_restart".split()),
    "template_counts_5m.parquet": (["window_id", "entity_type", "entity_id", "event_id"], ["count"]),
    "baselines_5m.parquet": (["window_id", "entity_type", "entity_id", "metric"], "value median mad hod_median z_robust upper_band lower_band".split()),
    "anomalies.parquet": (["anomaly_id"], "window_id window_start entity_type entity_id score_fused score_stat score_iforest score_novelty score_seq "
                                          "n_signals persistent severity top_templates evidence_line_ids config_hash".split()),
    "onsets.parquet": (["onset_id"], "scope entity_id onset_ts first_line_id last_line_id n_alert_lines alert_categories racks duration_s split".split()),
    "precursors.parquet": (["event_id"], "event_id lift_30m support p_value".split()),
}
LABELS = {"label", "is_alert"}


def validate(cfg: dict) -> list[str]:
    out, errs = proc(cfg), []
    frames: dict[str, pl.DataFrame] = {}
    for f, (key, cols) in REQUIRED.items():
        p = out / f
        if not p.exists():
            errs.append(f"{f}: missing")
            continue
        df = pl.read_parquet(p)
        frames[f] = df
        miss = [c for c in key + cols if c not in df.columns]
        if miss:
            errs.append(f"{f}: missing columns {miss}")
        elif df.select(key).is_duplicated().any():
            errs.append(f"{f}: duplicate keys {key}")
        if f != "bgl_labels.parquet" and LABELS & set(df.columns):
            errs.append(f"{f}: LABEL COLUMNS LEAKED {LABELS & set(df.columns)}")
    st, lab = frames.get("bgl_structured.parquet"), frames.get("bgl_labels.parquet")
    if st is not None:
        if st["event_id"].null_count():
            errs.append("DR-Q4: null event_id")
        if not st.sort("seq")["epoch"].is_sorted() or not (st["seq"].sort() == pl.int_range(st.height, eager=True)).all():
            errs.append("DR-Q3: seq not gap-free or epoch not sorted by seq")
        bad = pl.read_parquet(out / "parse_errors.parquet").height if (out / "parse_errors.parquet").exists() else 0
        mf = json.loads(next((p for p in (out.parent.parent / "runs" / cfg["config_hash"]).glob("manifest.json")), None).read_text()) \
            if (out.parent.parent / "runs" / cfg["config_hash"] / "manifest.json").exists() else {}
        n_raw = mf.get("ingest", {}).get("info", {}).get("n_raw_lines")
        if n_raw is not None and st.height + bad != n_raw:
            errs.append(f"DR-Q2: {st.height} parsed + {bad} errors != {n_raw} raw lines")
        if bad / max(st.height + bad, 1) >= 1e-4:
            errs.append("DR-Q1: parse failure rate >= 0.01%")
        if lab is not None and (lab.height != st.height or st.join(lab, on="line_id", how="anti").height):
            errs.append("DR-Q5: structured and labels do not join one-to-one")
        f5 = frames.get("window_features_5m.parquet")
        if f5 is not None and int(f5.filter(pl.col("entity_type") == "global")["n_lines"].sum()) != st.height:
            errs.append("FR-D1-09: global n_lines does not sum to the line count")
    if st is not None and "anomalies.parquet" in frames:
        an = frames["anomalies.parquet"]
        ev = an.select(pl.col("evidence_line_ids").explode().alias("line_id")).drop_nulls()      # anti-join: a Python set of 4.7M ids ran out of memory
        n_bad = ev.join(st.select(pl.col("line_id").cast(ev["line_id"].dtype)), on="line_id", how="anti").height
        if n_bad:
            errs.append(f"anomalies.parquet: {n_bad} evidence ids not in bgl_structured")
        if an.height and an["evidence_line_ids"].list.len().min() == 0:
            errs.append("anomalies.parquet: empty evidence")
        if an["score_fused"].null_count():
            errs.append("anomalies.parquet: null score_fused")
    if "timeline_5m.parquet" in frames and not frames["timeline_5m.parquet"]["window_id"].diff().drop_nulls().eq(1).all():
        errs.append("timeline_5m.parquet: window_id has holes")
    if not (out / "leaky_templates.json").exists():
        errs.append("leaky_templates.json: missing")
    elif not json.loads((out / "leaky_templates.json").read_text()):
        errs.append("leaky_templates.json: empty")
    if "baselines_5m.parquet" in frames and "n_retry_timeout" not in set(frames["baselines_5m.parquet"]["metric"].unique().to_list()):
        errs.append("baselines_5m.parquet: response-time proxy n_retry_timeout missing")
    for f in ("findings.json", "affected_entities.parquet", "schema.json"):
        if not (out / f).exists():
            errs.append(f"{f}: missing")
    for f in ("findings.md", "cases.md", "spikes.md"):
        if not (reports(cfg) / f).exists():
            errs.append(f"reports/{f}: missing")
    if "proxies" not in cfg:
        errs.append("config: proxies key missing (FR-D1-29)")
    return errs


REQUIRED_D2 = {
    "incidents.parquet": (["incident_id"], "start_ts end_ts racks midplanes components anomaly_ids peak_severity timeline root_cause_candidates "
                                           "evidence_line_ids title".split()),
    "predictions.parquet": (["window_id", "entity_type", "entity_id"], "prob risk_tier top_features risk_pattern eta_minutes split2 model_version".split()),
    "recommendations.parquet": (["incident_id"], "issue actions match_score confidence novel evidence_line_ids runbook_ids generated_by".split()),
}


def validate_day2(cfg: dict) -> list[str]:
    """Day 2 outputs against the contracts models (sampled rows are cast to the pydantic types)."""
    from logpulse.contracts import Action, Recommendation
    out, errs = proc(cfg), []
    for f, (key, cols) in REQUIRED_D2.items():
        p = out / f
        if not p.exists():
            errs.append(f"{f}: missing (python -m logpulse.day2.run)")
            continue
        df = pl.read_parquet(p)
        miss = [c for c in key + cols if c not in df.columns]
        if miss:
            errs.append(f"{f}: missing columns {miss}")
        elif df.select(key).is_duplicated().any():
            errs.append(f"{f}: duplicate keys {key}")
        if LABELS & set(df.columns):
            errs.append(f"{f}: LABEL COLUMNS LEAKED {LABELS & set(df.columns)}")
    if (out / "predictions.parquet").exists():
        pr = pl.read_parquet(out / "predictions.parquet", columns=["prob", "risk_tier"])
        if pr["prob"].min() < 0 or pr["prob"].max() > 1:
            errs.append("predictions.parquet: prob outside [0, 1]")
        if not set(pr["risk_tier"].unique().to_list()) <= {"low", "medium", "high"}:
            errs.append("predictions.parquet: bad risk_tier")
    if (out / "recommendations.parquet").exists() and (out / "incidents.parquet").exists():
        rec = pl.read_parquet(out / "recommendations.parquet")
        inc_ids = set(pl.read_parquet(out / "incidents.parquet", columns=["incident_id"])["incident_id"].to_list())
        if set(rec["incident_id"].to_list()) - inc_ids:
            errs.append("recommendations.parquet: incident ids not in incidents.parquet")
        for r in rec.head(50).to_dicts():
            try:
                Recommendation(incident_id=r["incident_id"], issue=r["issue"], actions=[Action(**a) for a in json.loads(r["actions"])],
                               match_score=r["match_score"], confidence=r["confidence"], novel=r["novel"], expected_recovery=r["expected_recovery"],
                               evidence_line_ids=r["evidence_line_ids"], runbook_ids=r["runbook_ids"], generated_by=r["generated_by"])
            except Exception as e:
                errs.append(f"recommendations.parquet: {r['incident_id']} violates the contract: {e}")
                break
        if (rec["confidence"] - rec["match_score"] * rec["p_real"]).abs().max() > 1e-3:
            errs.append("recommendations.parquet: confidence != match_score * p_real")
    return errs


def main() -> int:
    for s_ in (sys.stdout, sys.stderr):
        try:
            s_.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    cfg = load_config()
    e = validate(cfg)
    if "--day2" in sys.argv or (proc(cfg) / "recommendations.parquet").exists():
        e += validate_day2(cfg)
    print("\n".join(e) or "ALL CONTRACTS OK")
    return 1 if e else 0


if __name__ == "__main__":
    sys.exit(main())
