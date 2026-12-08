"""Incidents (FR-D2-39): grouped anomalies with timeline, root-cause ranking, evidence graph (click an edge for its log lines)
and the recommended plan."""
from common import SEV_ICON, header, json_col, need, read, read_json
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.services import get_evidence

header("Incidents · correlation, root cause, recommended actions")
inc = read("incidents.parquet")
if not need(inc, "incidents.parquet (python -m logpulse.day2.correlate)"):
    st.stop()
rec = read("recommendations.parquet")
graphs = read_json("incident_graphs.json")
SPLIT_NAME = {"train": "train", "val": "val", "test": "test"}

with st.sidebar:
    st.header("Filters")
    ent = st.text_input("Rack / component / midplane", value=st.session_state.pop("inc_entity", ""))
    sev = st.multiselect("Peak severity", ["high", "medium"], default=["high", "medium"])
    sp = st.multiselect("Split", ["train", "val", "test"], default=["test"])
    multi = st.checkbox("Only multi-component incidents", False)
f = inc[inc.peak_severity.isin(sev) & inc.split.isin(sp)]
if ent:
    e = ent.strip().upper()
    f = f[f.racks.map(lambda v: e in list(v)) | f.components.map(lambda v: e in list(v)) | f.midplanes.map(lambda v: e in list(v))]
if multi:
    f = f[f.components.map(len) > 1]

c = st.columns(4)
c[0].metric("Incidents shown", len(f))
c[1].metric("Anomalies grouped", int(f.n_anomalies.sum()), help="medium/high anomalies (adaptive rule) merged into these incidents")
c[2].metric("Alert-load reduction", f"{f.n_anomalies.sum() / max(len(f), 1):.2f}x")
c[3].metric("With lead-lag edges", int((f.n_edges > 0).sum()), help="Significant lagged correlation between entities (BH-adjusted)")

tbl = f.sort_values("start_ts", ascending=False)[["incident_id", "title", "start_ts", "end_ts", "peak_severity", "n_anomalies", "components", "racks", "n_edges"]].copy()
tbl["peak_severity"] = tbl.peak_severity.map(SEV_ICON)
tbl["components"] = tbl.components.map(lambda v: ", ".join(v))
tbl["racks"] = tbl.racks.map(lambda v: ", ".join(list(v)[:6]) + (" …" if len(v) > 6 else ""))
sel = st.dataframe(tbl, hide_index=True, use_container_width=True, height=280, on_select="rerun", selection_mode="single-row",
                   column_config={"start_ts": st.column_config.DatetimeColumn("start (UTC)", format="YYYY-MM-DD HH:mm"),
                                  "end_ts": st.column_config.DatetimeColumn("end (UTC)", format="YYYY-MM-DD HH:mm"),
                                  "n_edges": st.column_config.NumberColumn("lead-lag edges")})
pick = st.session_state.pop("inc_id", None)
if sel.selection.rows:
    pick = tbl.iloc[sel.selection.rows[0]].incident_id
if pick is None and len(tbl):
    pick = tbl.iloc[0].incident_id
if pick is None:
    st.info("No incident matches the filters.")
    st.stop()
r = inc[inc.incident_id == pick].iloc[0]

st.divider()
st.subheader(f"{r.incident_id} · {r.title}")
st.caption(f"{SEV_ICON[r.peak_severity]} · {r.start_ts:%Y-%m-%d %H:%M} → {r.end_ts:%H:%M} UTC · components {', '.join(r.components)} · "
           f"racks {', '.join(list(r.racks)[:10])} · {r.n_anomalies} anomalies · topology {' → '.join(list(r.topology_path)[:6])}")
if r.rca_narrative:
    st.info(r.rca_narrative, icon="🧭")

left, right = st.columns([3, 2])
with left:
    st.markdown("**Timeline** (first occurrence of each template per node, 15 min lead-in)")
    tl = pd.DataFrame(json_col(r.timeline) or [])
    if len(tl):
        tl["ts"] = pd.to_datetime(tl.ts)
        fig = go.Figure(go.Scatter(x=tl.ts, y=tl["name"].fillna(tl.event_id.astype(str)), mode="markers",
                                   marker=dict(size=(tl["count"].clip(1, 400) ** 0.5) + 6, color="#3b6fb6", line=dict(width=2, color="white")),
                                   customdata=tl[["node", "count", "line_id"]], hovertemplate="%{x|%H:%M:%S}<br>%{y}<br>node %{customdata[0]} · "
                                   "%{customdata[1]} lines · L%{customdata[2]}<extra></extra>"))
        fig.add_vline(x=r.start_ts, line_dash="dot", line_color="#888")
        fig.update_layout(height=max(260, 26 * tl["name"].nunique()), margin=dict(l=10, r=10, t=10, b=10), yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
with right:
    st.markdown("**Root-cause candidates** (earliness, peak score, lead-lag out-degree, PageRank)")
    rc = json_col(r.root_cause_candidates) or []
    for i, x in enumerate(rc[:3]):
        st.markdown(f"{i + 1}. **{x['entity_type']} {x['entity_id']}** · score {x['score']:.2f}  \n<small>{'; '.join(x['reasons'])}</small>",
                    unsafe_allow_html=True)

# ------------------------------------------------------------------ evidence graph
st.markdown("**Evidence graph** — arrow = the source's errors lead the target's (lagged correlation). Click an edge's midpoint for its evidence.")
g = graphs.get(r.incident_id) or {"nodes": [], "edges": []}
nodes = g.get("nodes", [])
if nodes:
    pos = {n: (math.cos(2 * math.pi * i / len(nodes)), math.sin(2 * math.pi * i / len(nodes))) for i, n in enumerate(nodes)}
    fig = go.Figure()
    mids = []
    for e in g.get("edges", []):
        (x0, y0), (x1, y1) = pos[e["source"]], pos[e["target"]]
        fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.4,
                           arrowwidth=2, arrowcolor="#7a7a7a", standoff=14, startstandoff=14)
        mids.append(((x0 + x1) / 2, (y0 + y1) / 2, f"{e['source']}->{e['target']}", e))
    fig.add_trace(go.Scatter(x=[p[0] for p in pos.values()], y=[p[1] for p in pos.values()], mode="markers+text", text=nodes,
                             textposition="top center", marker=dict(size=22, color=["#d43c3c" if n.startswith("component") else "#3b6fb6" for n in nodes],
                                                                     line=dict(width=2, color="white")), hoverinfo="text", name="entities"))
    if mids:
        fig.add_trace(go.Scatter(x=[m[0] for m in mids], y=[m[1] for m in mids], mode="markers", marker=dict(size=14, color="#e0a100", symbol="diamond"),
                                 customdata=[m[2] for m in mids], name="edges",
                                 hovertext=[f"{m[2]}<br>lag {m[3]['lag_windows'] * 5} min · r={m[3]['corr']:.2f} · q={m[3]['q']:.3g}" for m in mids],
                                 hoverinfo="text"))
    fig.update_layout(height=360, showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False, range=[-1.5, 1.5]), yaxis=dict(visible=False, range=[-1.4, 1.4], scaleanchor="x"))
    ev = st.plotly_chart(fig, use_container_width=True, on_select="rerun", selection_mode="points", key=f"g_{r.incident_id}")
    picked = [p.get("customdata") for p in (ev.selection.points if ev and ev.selection else []) if p.get("customdata")]
    if picked:
        key = picked[0]
        ids = [i for x in g.get("edge_evidence", {}).get(key, []) for i in x.get("evidence_line_ids", [])][:20]
        st.markdown(f"Evidence for edge **{key}**")
        res = get_evidence(ids or list(r.evidence_line_ids)[:10])
        if res["ok"]:
            st.dataframe(pd.DataFrame(res["data"])[["line_id", "ts", "node", "level", "template_name", "content"]], hide_index=True, use_container_width=True)
    elif not g.get("edges"):
        st.caption("No significant lead-lag edge for this incident (too short, or entities moved together).")
else:
    st.caption("Single-entity incident: no graph.")

# ------------------------------------------------------------------ recommendation
st.subheader("Recommended actions · recommend-only")
rr = rec[rec.incident_id == r.incident_id] if len(rec) else rec
if len(rr):
    x = rr.iloc[0]
    c = st.columns(4)
    c[0].metric("Confidence", f"{x.confidence:.2f}", help="match score × p_real (calibrated probability the incident is a real alert)")
    c[1].metric("Runbook match", f"{x.match_score:.2f}")
    c[2].metric("p_real", f"{x.p_real:.2f}")
    c[3].metric("Plan by", x.generated_by + (" · NOVEL" if x.novel else ""))
    st.markdown(f"**{x.issue}**" + (f" — {x.why}" if isinstance(x.why, str) and x.why else ""))
    for a in json_col(x.actions):
        st.markdown(f"{a['order']}. {a['text']}  `{a['runbook_id']}`")
    st.caption(f"Expected recovery: {x.expected_recovery} · Impact if ignored: {x.impact} · Risk: {x.risk_notes}")
    with st.expander("Candidate runbooks"):
        st.dataframe(pd.DataFrame(json_col(x.candidates)), hide_index=True, use_container_width=True)
with st.expander("Evidence lines"):
    res = get_evidence(list(r.evidence_line_ids)[:20])
    if res["ok"] and res["data"]:
        st.dataframe(pd.DataFrame(res["data"])[["line_id", "ts", "node", "component", "level", "template_name", "content"]], hide_index=True,
                     use_container_width=True)
