"""Page 2: anomalies on a timeline, baseline bands, detector scores and the evidence panel (FR-D1-20, 25; UI-01..08)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from common import CAP_TEXT, METRIC_HELP, SEV_COLOR, SEV_ICON, cfg, header, need, read  # noqa: E402

from logpulse.agents.log_analysis import LogAnalysisAgent  # noqa: E402
from logpulse.services import get_evidence, query_metrics  # noqa: E402

header("2 · Anomalies with evidence")
COLS = ("anomaly_id", "window_id", "window_start", "entity_type", "entity_id", "score_fused", "score_stat", "score_iforest", "score_novelty",
        "score_seq", "n_signals", "persistent", "severity", "cap_reason", "z_lines", "z_err", "z_new", "z_corr", "z_rt", "n_lines", "error_rate",
        "n_corrected", "top_templates", "evidence_line_ids", "split")
an = read("anomalies.parquet", COLS)
if not need(an, "anomalies.parquet"):
    st.stop()
names = read("templates.parquet", ("event_id", "name")).set_index("event_id")["name"].to_dict()
W = cfg()["windows"]["primary_s"]
ada = read("alarms_adaptive.parquet")

# ---------------- filters ----------------
with st.sidebar:
    st.header("Alarm rule")
    rules = (["Adaptive threshold (default)"] if not ada.empty else []) + ["Fixed cut (Day 1 frozen)"]
    rule = st.radio("Alarm rule", rules, index=0, label_visibility="collapsed",
                    help="Adaptive: alarm when a capped-and-passed score is in the top 5% of the previous 7 days (and >= floor); adjusts to noisier periods. "
                         "Fixed: the medium cut frozen on validation.")
    st.header("Filters")
    sev = st.multiselect("Severity", ["high", "medium", "low"], default=["high", "medium"], help="Medium/high = raises an alarm under the selected rule")

an["severity_fixed"] = an.severity
if rule.startswith("Adaptive"):
    an = an.merge(ada, on="window_id", how="left")
    alarm = (an.cap_reason == "passed") & (an.score_fused >= an[["adaptive_thr", "floor"]].max(axis=1).fillna(1.0))
    an["severity"] = pd.Series("low", index=an.index).mask(alarm, "medium").mask(alarm & (an.score_fused >= cfg()["detect"]["severity_cuts"]["high"]), "high")
    an["cap_reason"] = an.cap_reason.mask((an.cap_reason == "passed") & ~alarm, "below adaptive threshold")
with st.sidebar:
    et = st.selectbox("Entity type", ["any", "global", "component", "rack"])
    ids = sorted(an.loc[an.entity_type == et, "entity_id"].unique()) if et != "any" else []
    eid = st.selectbox("Entity", ["any"] + ids) if ids else "any"
    split = st.multiselect("Split", ["train", "val", "test"], default=["train", "val", "test"])
    t0, t1 = an.window_start.min().date(), an.window_start.max().date()
    rng = st.date_input("Date range (UTC)", (t0, t1), min_value=t0, max_value=t1)

m = an.severity.isin(sev) & an.split.isin(split)
if et != "any":
    m &= an.entity_type == et
if eid != "any":
    m &= an.entity_id == eid
if isinstance(rng, tuple) and len(rng) == 2:
    m &= (an.window_start.dt.date >= rng[0]) & (an.window_start.dt.date <= rng[1])
f = an[m]
c = st.columns(4)
c[0].metric("Anomalies shown", f"{len(f):,}")
for i, s in enumerate(["high", "medium", "low"], 1):
    c[i].metric(SEV_ICON[s], f"{int((f.severity == s).sum()):,}")
if f.empty:
    st.info("No anomalies match these filters. Widen the severity or date range.")
    st.stop()

# ---------------- timeline ----------------
plot = f.sort_values("score_fused", ascending=False).head(5000)          # never more than 5,000 points per chart
fig = px.scatter(plot, x="window_start", y="score_fused", color="severity", color_discrete_map=SEV_COLOR, symbol="entity_type",
                 hover_data={"anomaly_id": True, "n_signals": True, "cap_reason": True}, title="Anomalies over time (fused score 0..1)")
for s, r in read("timeline_5m.parquet").query("~is_gap").groupby("split").window_start.agg(["min", "max"]).iterrows():
    if s != "purge":
        fig.add_vrect(x0=r["min"], x1=r["max"], fillcolor={"train": "rgba(76,114,176,.06)", "val": "rgba(221,132,82,.1)", "test": "rgba(196,78,82,.08)"}[s],
                      line_width=0, annotation_text=s, annotation_position="top left")
st.plotly_chart(fig, width="stretch")

# ---------------- table + selection ----------------
st.subheader("Ranked anomalies")
tbl = (f.assign(_sev=f.severity.map({"high": 2, "medium": 1, "low": 0}))          # severity first: a capped low window never tops the list
       .sort_values(["_sev", "score_fused", "window_id"], ascending=[False, False, True]).head(500).copy())
tbl["severity"] = tbl.severity.map(SEV_ICON)
tbl["top template"] = tbl.top_templates.map(lambda s: (names.get(json.loads(s)[0]["event_id"]) if s and json.loads(s) else None))
ev_sel = st.dataframe(tbl[["anomaly_id", "window_start", "entity_type", "entity_id", "severity", "score_fused", "n_signals", "cap_reason", "top template", "split"]],
                      hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row",
                      column_config={"score_fused": st.column_config.ProgressColumn("fused score", min_value=0, max_value=1, format="%.2f")})
rows = ev_sel.selection.rows if ev_sel and ev_sel.selection else []
sel = tbl.iloc[rows[0]] if rows else tbl.iloc[0]
a = an[an.anomaly_id == sel.anomaly_id].iloc[0]

# ---------------- detail ----------------
st.subheader(f"Detail: {a.anomaly_id}")
st.markdown(f"**{SEV_ICON[a.severity]}** · window {a.window_start:%Y-%m-%d %H:%M} UTC · {a.entity_type} `{a.entity_id}` · "
            f"fused score **{a.score_fused:.2f}** · {CAP_TEXT.get(a.cap_reason, '')}")
left, right = st.columns([2, 1])
with left:
    metric = st.selectbox("Metric", ["n_lines", "error_rate", "n_corrected", "n_retry_timeout", "n_new_templates"], help="; ".join(f"{k}: {v}" for k, v in METRIC_HELP.items()))
    st.caption(METRIC_HELP[metric])
    r = query_metrics(a.entity_type, a.entity_id, metric, start=int(a.window_id) - 288, end=int(a.window_id) + 72)
    if r["ok"] and r["data"]["rows"]:
        s = pd.DataFrame(r["data"]["rows"])
        g = go.Figure()
        if "upper_band" in s:
            g.add_trace(go.Scatter(x=s.ts, y=s.upper_band, line=dict(width=0), showlegend=False, hoverinfo="skip"))
            g.add_trace(go.Scatter(x=s.ts, y=s.lower_band, fill="tonexty", fillcolor="rgba(46,158,91,.15)", line=dict(width=0), name="normal band"))
            g.add_trace(go.Scatter(x=s.ts, y=s["median"], line=dict(dash="dot", color="#2e9e5b"), name="rolling median"))
        g.add_trace(go.Scatter(x=s.ts, y=s.value, mode="lines+markers", marker=dict(size=4), line=dict(color="#4c72b0"), name=metric))
        nearby = an[(an.entity_type == a.entity_type) & (an.entity_id == a.entity_id) & an.window_id.between(a.window_id - 288, a.window_id + 72)
                    & (an.severity != "low")]
        for sv in ("medium", "high"):
            nn = nearby[nearby.severity == sv]
            g.add_trace(go.Scatter(x=nn.window_start, y=[s.value.max()] * len(nn), mode="markers", marker=dict(symbol="triangle-down", size=10, color=SEV_COLOR[sv]),
                                   name=f"{sv} anomaly"))
        g.add_vline(x=a.window_start, line_dash="dash", line_color=SEV_COLOR[a.severity])
        g.update_layout(title=f"{metric} for {a.entity_type} {a.entity_id}: active windows around the anomaly" + (" (proxy metric)" if "PROXY" in METRIC_HELP[metric] else ""),
                        height=360, margin=dict(t=40))
        st.plotly_chart(g, width="stretch")
    else:
        st.info("No metric rows for this entity and range.")
with right:
    sc = pd.DataFrame({"detector": ["statistical spike", "template mix (Isolation Forest)", "never-seen template", "event sequence (n-gram)"],
                       "score": [a.score_stat, a.score_iforest, a.score_novelty, a.score_seq]})
    sc["score"] = sc.score.fillna(0)
    st.plotly_chart(px.bar(sc, x="score", y="detector", orientation="h", range_x=[0, 1], title="Detector scores (0 = normal)", height=260), width="stretch")
    z = {"lines": a.z_lines, "error rate": a.z_err, "new templates": a.z_new, "corrected errors (memory proxy)": a.z_corr,
         "timeouts/retries (response-time proxy)": a.z_rt}
    st.markdown("**How unusual (robust z, threshold 3.5)**")
    for k, v in z.items():
        st.markdown(f"- {k}: {'**' if v >= 3.5 else ''}{v:.1f}{'**' if v >= 3.5 else ''}", help="robust z = (value - usual level) / robust spread")

st.markdown("**Top contributing templates** (count in this window vs usual count per train window)")
tt = pd.DataFrame(json.loads(a.top_templates))
if not tt.empty:
    tt.insert(1, "name", tt.event_id.map(names))
    tt["reads as"] = tt.apply(lambda r: f"{r['count']} lines vs usually {r['baseline']:.2f} per window ({r['lift']:.0f}x)", axis=1)
    st.dataframe(tt, hide_index=True, width="stretch")

st.markdown("**Evidence: raw log lines** (first line of each top template in this window)")
ev = get_evidence(list(a.evidence_line_ids))
if ev["ok"] and ev["data"]:
    st.dataframe(pd.DataFrame(ev["data"]), hide_index=True, width="stretch")
else:
    st.warning(f"Evidence unavailable: {ev['error']}")

# ---------------- trail leading to the flag ----------------
st.markdown("**Log trail leading to the flag** (same entity, the minutes before the flagged window and the window itself; "
            "the detector only ever sees the past, so this is exactly what it had to go on)")
tc1, tc2 = st.columns([1, 3])
mins = tc1.selectbox("Look back", [15, 30, 60], index=1, format_func=lambda m: f"{m} min")
hide_rep = tc2.checkbox("Collapse repeated templates (show first line + count)", value=True)
import duckdb  # noqa: E402
import numpy as np  # noqa: E402
from logpulse.config import load_config as _lc, proc as _proc  # noqa: E402
_out = _proc(_lc())
t_end = int(a.window_start.timestamp()) + 300
t_beg = t_end - 300 - mins * 60
col = {"rack": "rack", "component": "component"}.get(a.entity_type)
where = f"AND s.{col} = ?" if col else ""
params = [t_beg, t_end] + ([a.entity_id] if col else [])
q = (f"SELECT s.line_id, to_timestamp(s.epoch) AS ts, s.node, s.component, s.level, s.event_id, t.name AS template_name, s.content "
     f"FROM read_parquet('{(_out / 'bgl_structured.parquet').as_posix()}') s JOIN read_parquet('{(_out / 'templates.parquet').as_posix()}') t USING (event_id) "
     f"WHERE s.epoch >= ? AND s.epoch < ? {where} AND NOT t.is_noise ORDER BY s.epoch, s.line_id LIMIT 5000")
trail = duckdb.connect().execute("SET TimeZone='UTC'").execute(q, params).df()
if trail.empty:
    st.info("No lines on this entity in the look-back period (collection gap): the flag came without a visible lead-up.")
else:
    trail["phase"] = np.where(trail.ts >= a.window_start, "flagged window", "before")
    if hide_rep:
        g = trail.groupby(["phase", "event_id"], sort=False)
        trail = g.first().reset_index().assign(n_lines=g.size().values).sort_values("ts")
    ids = set(a.evidence_line_ids)
    show_cols = ["phase", "ts", "node", "component", "level", "template_name"] + (["n_lines"] if hide_rep else []) + ["content", "line_id"]
    st.caption(f"{len(trail):,} rows · evidence lines highlighted")
    st.dataframe(trail[show_cols].style.apply(lambda r: ["background-color: rgba(196,78,82,.22)" if r.line_id in ids else
                                                          ("background-color: rgba(76,114,176,.08)" if r.phase == "before" else "") for _ in r], axis=1),
                 hide_index=True, width="stretch", height=380)

# ---------------- agent run ----------------
with st.expander("Run the Log Analysis Agent on the selected date range (agent trace)"):
    if st.button("Run agent"):
        res = LogAnalysisAgent().analyse((pd.Timestamp(rng[0], tz="UTC"), pd.Timestamp(rng[1], tz="UTC") + pd.Timedelta(days=1)))
        st.write(f"{res.n_anomalies} anomalies (medium or high): {res.by_severity}")
        for s in res.early_signals:
            st.markdown(f"- {s}")
        st.dataframe(pd.DataFrame([t.model_dump() for t in res.trace]), hide_index=True, width="stretch")
