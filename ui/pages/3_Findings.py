"""Page 3: Day 1 findings, named failure cases, normal-spike evidence and early-warning results (slide step 5, checkpoint).
Renders the generated reports; nothing here is typed by hand. (Day 2 pages can take the numbers 4 and up.)"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from common import ROOT, header, need, read, read_json  # noqa: E402

header("3 · Findings & evidence")
REP, FIG = ROOT / "reports", ROOT / "reports" / "figures"


def md_file(name: str) -> str | None:
    p = REP / name
    return p.read_text(encoding="utf-8") if p.exists() else None


fnd = read_json("findings.json")
if not fnd:
    need(None, "findings.json")
    st.stop()

# ---------------- default alarm rule: adaptive threshold (recomputed live; the frozen reports describe the fixed cut) -------------
from common import cfg  # noqa: E402

imp = read_json("eval_improved.json") or {}
ada = read("alarms_adaptive.parquet")
ADAPTIVE = bool(imp.get("adaptive")) and not ada.empty
W = cfg()["windows"]["primary_s"]
an = read("anomalies.parquet", ("anomaly_id", "window_id", "window_start", "entity_type", "entity_id", "score_fused", "severity", "cap_reason",
                                "n_signals", "top_templates", "evidence_line_ids", "split"))
if ADAPTIVE:
    an = an.merge(ada, on="window_id", how="left")
    alarm = (an.cap_reason == "passed") & (an.score_fused >= an[["adaptive_thr", "floor"]].max(axis=1).fillna(1.0))
    an["severity"] = pd.Series("low", index=an.index).mask(alarm, "medium").mask(alarm & (an.score_fused >= cfg()["detect"]["severity_cuts"]["high"]), "high")
    st.info(f"**Default alarm rule: adaptive threshold** (top {1 - imp['adaptive']['quantile']:.0%} of the previous 7 days' scores, floor "
            f"{imp['adaptive']['floor']}). Early-warning results, affected components, top anomalies and case status below use it; the "
            "fixed-cut versions are kept for comparison. The 'Full report' tab is the frozen fixed-cut report.")
alarms = an[an.severity.isin(["medium", "high"])]


def warned(onset_epoch: int, q: pd.Series, lookback_min: int = 60):
    """Earliest qualifying window KNOWN (ended) within lookback before the onset -> lead minutes, else None."""
    qe = (q + 1) * W
    m = q[(qe <= onset_epoch) & (qe > onset_epoch - lookback_min * 60)]
    return None if m.empty else round((onset_epoch - m.min() * W) / 60, 1)

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Checkpoint answer", "Affected components", "Named cases", "Normal vs real spikes", "Full report"])
with tab1:
    st.markdown("### How we explored the logs")
    d = fnd["dataset"]
    st.markdown(f"- {d['n_lines']:,} lines over {d['days']} days, {d['n_racks']} racks, {d['n_nodes']:,} locations, {d['n_templates']} templates.\n"
                f"- {d['alert_lines']:,} alert-labelled lines ({d['alert_share']:.1%}), used only for evaluation.\n"
                f"- Noise: {fnd['noise'].get('empty_message_lines', 0):,} empty-message lines flagged; "
                f"{fnd['noise'].get('exact_repeat_lines', 0):,} same-second repeats kept as burst volume.")
    st.markdown("### Key patterns")
    for p in fnd["key_patterns"]:
        with st.expander(p["title"], expanded=True):
            st.write(p["detail"])
            if p.get("evidence"):
                e = p["evidence"]
                st.code(f"[line {e['line_id']}] {e['ts']} {e['node']} {e['component']} {e['level']}: {e['content']}", language=None)
    st.markdown("### Early signals that indicate risk")
    st.dataframe(pd.DataFrame(fnd["early_signals"]["precursors"]), hide_index=True, width="stretch",
                 column_config={"lift_30m": st.column_config.NumberColumn("lift (onset in 30 min)", format="%.1fx"),
                                "q_value": st.column_config.NumberColumn("BH q value", format="%.1e")})
    ew = fnd["early_signals"]["early_warning"]
    if ADAPTIVE:
        st.markdown("**Early-warning results (default: adaptive threshold)**")
        rows = [r for r in imp["rows"] if r["variant"].startswith(("4. adaptive", "Day 1 frozen"))]
        t = pd.DataFrame(rows)[["variant", "split", "early_hits", "n_onsets", "early_recall", "lead_median_min", "detected_30m", "false_alarms_per_day", "episode_precision"]]
        t["variant"] = t.variant.str.replace("4. ", "", regex=False).str.replace(r"Day 1 frozen.*", "fixed cut (comparison)", regex=True)
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("early_recall", "detected_30m", "false_alarms_per_day", "episode_precision")})
    else:
        st.dataframe(pd.DataFrame([{"split": s, **ew[s]} for s in ("val", "test")]), hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    for c, f in ((c1, "10_early_warning_tuned.png"), (c2, "11_trends.png")):
        if (FIG / f).exists():
            c.image(str(FIG / f))
    st.caption(" ".join(fnd["limits"]))
with tab2:
    import json as _json
    names = read("templates.parquet", ("event_id", "name")).set_index("event_id")["name"].to_dict()
    st.markdown("Components play the **service** role in BGL; racks are the hardware **resource**. Counts are alarms (medium or high) under the "
                + ("**adaptive threshold**." if ADAPTIVE else "fixed cut."))
    et = st.radio("Entity type", ["component", "rack"], horizontal=True)
    al = alarms[alarms.entity_type == et]
    top_t = al.top_templates.map(lambda s: names.get(_json.loads(s)[0]["event_id"]) if s and _json.loads(s) else None)
    a = (al.assign(top_template=top_t).groupby("entity_id")
         .agg(n_anomalies=("anomaly_id", "size"), n_high=("severity", lambda x: int((x == "high").sum())),
              first=("window_start", "min"), last=("window_start", "max"), top_template=("top_template", lambda x: x.mode().iat[0] if x.notna().any() else None))
         .reset_index().sort_values(["n_anomalies", "n_high"], ascending=False))
    if not a.empty:
        st.bar_chart(a.head(20).set_index("entity_id")[["n_anomalies", "n_high"]])
        st.dataframe(a, hide_index=True, width="stretch")
    st.markdown("**Top 10 alarms** (highest fused score, one per hour and entity)")
    top = (alarms.assign(hour=alarms.window_start.dt.floor("h")).sort_values("score_fused", ascending=False)
           .drop_duplicates(["hour", "entity_type", "entity_id"]).head(10))
    from logpulse.services import get_evidence  # noqa: E402
    rows = []
    for r in top.itertuples():
        ev = get_evidence([int(r.evidence_line_ids[0])]) if len(r.evidence_line_ids) else {"ok": False}
        e = ev["data"][0] if ev.get("ok") and ev["data"] else None
        rows.append({"window_start": r.window_start, "entity": f"{r.entity_type}:{r.entity_id}", "severity": r.severity, "score_fused": round(r.score_fused, 3),
                     "signals": r.n_signals, "top template": names.get(_json.loads(r.top_templates)[0]["event_id"]) if r.top_templates and _json.loads(r.top_templates) else None,
                     "evidence": f"[line {e['line_id']}] {str(e.get('content', ''))[:120]}" if e else None})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
with tab3:
    txt = md_file("cases.md")
    if ADAPTIVE and txt:
        on = read("onsets.parquet")
        on = on[on.scope == "global"]
        q = pd.Series(sorted(alarms.window_id.unique()))
        qf = pd.Series(sorted(an.loc[an.cap_reason.eq("passed") & an.score_fused.ge(read_json("eval_day1_tuned.json")["frozen"]["medium_cut"]), "window_id"].unique()))
        st.markdown("**Case status under the adaptive threshold** (same selection rule as the report below; 'warned' = an alarm known in the 60 minutes before the onset)")
        ids = re.findall(r"Onset `(global-\d+)`", txt)
        dem = re.findall(r"### (DEMO-\d): onset (\d{4}-\d\d-\d\d \d\d:\d\d)", txt)
        rows = []
        for i, oid in enumerate(ids, 1):
            o = on[on.onset_id == oid]
            if len(o):
                o = o.iloc[0]
                la, lf = warned(int(o.onset_epoch), q), warned(int(o.onset_epoch), qf)
                rows.append({"case": f"CASE-{i}", "onset (UTC)": o.onset_ts, "split": o.split, "alert lines": int(o.n_alert_lines),
                             "adaptive": f"WARNED {la} min ahead" if la else "missed", "fixed cut": f"WARNED {lf} min ahead" if lf else "missed"})
        for name, ts in dem:
            o = on[on.onset_ts.dt.strftime("%Y-%m-%d %H:%M") == ts]
            if len(o):
                o = o.iloc[0]
                la, lf = warned(int(o.onset_epoch), q), warned(int(o.onset_epoch), qf)
                rows.append({"case": name, "onset (UTC)": o.onset_ts, "split": o.split, "alert lines": int(o.n_alert_lines),
                             "adaptive": f"WARNED {la} min ahead" if la else "missed", "fixed cut": f"WARNED {lf} min ahead" if lf else "missed"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        vt = on[on.split.isin(["val", "test"])]
        lead = vt.assign(lead=vt.onset_epoch.map(lambda e: warned(int(e), q))).dropna(subset=["lead"]).sort_values("lead", ascending=False)
        st.markdown(f"**{len(lead)} of {len(vt)} validation + test onsets warned under the adaptive threshold.** Longest leads:")
        st.dataframe(lead.head(5)[["onset_id", "onset_ts", "split", "lead", "n_alert_lines", "alert_categories", "racks"]], hide_index=True, width="stretch",
                     column_config={"lead": st.column_config.NumberColumn("lead (min)", format="%.1f")})
        st.divider()
        st.caption("Frozen case report (fixed cut):")
    if txt:
        parts = re.split(r"(?=^## )", txt, flags=re.M)
        st.markdown(parts[0])
        for part in parts[1:]:
            st.markdown(part)
            m = re.search(r"case_(\d)\.png", part)
            if m and (FIG / f"case_{m.group(1)}.png").exists():
                st.image(str(FIG / f"case_{m.group(1)}.png"))
    else:
        st.warning("reports/cases.md not found")
with tab4:
    txt = md_file("spikes.md")
    st.markdown(txt) if txt else st.warning("reports/spikes.md not found")
with tab5:
    txt = md_file("findings.md")
    if txt:
        st.download_button("Download findings.md", txt, "findings.md")
        st.markdown(txt)
