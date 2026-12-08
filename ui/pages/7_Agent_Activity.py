"""Agent Activity (FR-D2-42): the LangGraph supervisor's route and every agent step, for a chosen time range or saved runs."""
import json

from common import cfg, header
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.config import proc
from logpulse.day2 import replay
from logpulse.day2.supervisor import run_range

header("Agent Activity · supervisor trace")
st.markdown("The supervisor runs **Log Analysis → Correlation → Prediction → Recommendation** with conditional edges: no alarm → skip "
            "Correlation; no incident and no high risk → stop before Recommendation.")

c = st.columns([2, 2, 1, 1])
now = pd.Timestamp(replay.status()["sim_now"])
start = c[0].text_input("From (UTC)", value=f"{now - pd.Timedelta(hours=1):%Y-%m-%d %H:%M}")
end = c[1].text_input("To (UTC)", value=f"{now:%Y-%m-%d %H:%M}")
if c[2].button("▶ Run supervisor", use_container_width=True):
    st.session_state["sup"] = run_range(start, end)
d = proc(cfg()) / "traces"
saved = sorted(d.glob("run-*.json"), reverse=True)[:30] if d.exists() else []
pick = c[3].selectbox("Saved runs", ["-"] + [p.stem for p in saved])
if pick != "-":
    st.session_state["sup"] = json.loads((d / f"{pick}.json").read_text(encoding="utf-8"))

o = st.session_state.get("sup")
if not o:
    st.info("Run the supervisor for a time range, or open a saved run.")
    st.stop()

route = o["route"]
allnodes = ["log_analysis", "correlation", "prediction", "recommendation"]
fig = go.Figure()
for i, n in enumerate(allnodes):
    on = n in route
    fig.add_trace(go.Scatter(x=[i], y=[0], mode="markers+text", text=[n.replace("_", " ")], textposition="bottom center",
                             marker=dict(size=46, color="#3b6fb6" if on else "#e3e3e3", line=dict(width=2, color="white")), hoverinfo="text",
                             hovertext=["ran" if on else "skipped by the supervisor"]))
    if i:
        fig.add_annotation(x=i - 0.18, y=0, ax=i - 0.82, ay=0, xref="x", yref="y", axref="x", ayref="y", arrowhead=3, arrowwidth=2,
                           arrowcolor="#3b6fb6" if (allnodes[i - 1] in route and on) else "#cfcfcf", showarrow=True)
fig.update_layout(height=170, showlegend=False, margin=dict(l=10, r=10, t=10, b=30), xaxis=dict(visible=False, range=[-0.5, 3.5]),
                  yaxis=dict(visible=False, range=[-0.6, 0.4]))
st.plotly_chart(fig, use_container_width=True)

c = st.columns(4)
c[0].metric("Alarms", len(o.get("anomalies", [])))
c[1].metric("Incidents", len(o.get("incidents", [])))
c[2].metric("Medium/high risk rows", len(o.get("predictions", [])))
c[3].metric("Recommendations", len(o.get("recommendations", [])))
tr = pd.DataFrame(o["trace"])
st.dataframe(tr[["ts", "agent", "tool", "summary", "duration_ms"]], hide_index=True, use_container_width=True)
if o.get("recommendations"):
    st.markdown("**Recommendations (recommend-only)**")
    st.dataframe(pd.DataFrame(o["recommendations"]), hide_index=True, use_container_width=True)
