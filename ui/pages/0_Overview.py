"""Day 2 Overview (FR-D2-38): service health tiles, risk gauge, active incidents + recommendations, replay controls.
Everything is filtered to the replay clock: the page never shows the future."""
from common import SEV_ICON, cfg, header, json_col, read, read_json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.day2 import replay
from logpulse.day2.common import apply_alarm_rule

header("Overview · live operations (replay)")
W = cfg()["windows"]["primary_s"]

# ------------------------------------------------------------------ replay controls (FR-D2-35)
with st.container(border=True):
    st.markdown("**Replay** — plays the BGL history forward; 1 simulated hour per minute by default. Starts at the fresh holdout.")
    c = st.columns([2, 1, 1, 1, 2])
    t0 = c[0].text_input("Start / seek to (UTC)", value=replay.DEFAULT_START[:16].replace("T", " "))
    speed = c[4].select_slider("Speed (sim seconds per real second)", options=[60, 300, 900, 3600], value=int(replay.status()["speed_x"]))
    if c[1].button("▶ Start", use_container_width=True):
        replay.start(t0, speed)
    if c[2].button("⏸ Pause", use_container_width=True):
        replay.pause()
    if c[3].button("⏩ Seek", use_container_width=True):
        replay.seek(t0)


@st.fragment(run_every=5)
def live():
    s = replay.status()
    now = pd.Timestamp(s["sim_now"])
    w_now = int(now.timestamp()) // W
    st.markdown(f"### 🕒 {now:%Y-%m-%d %H:%M} UTC  ·  {'▶ running' if s['running'] else '⏸ paused'}")

    # ---------------- panel 1: service health tiles (last hour, adaptive alarm rule)
    an = read("anomalies.parquet", ("anomaly_id", "window_id", "entity_type", "entity_id", "score_fused", "severity", "cap_reason"))
    an = apply_alarm_rule(an[(an.window_id > w_now - 12) & (an.window_id <= w_now)])
    st.subheader("Service health · last hour")
    comps = ["KERNEL", "APP", "MMCS", "BGLMASTER", "DISCOVERY", "HARDWARE", "MONITOR", "LINKCARD"]
    cols = st.columns(len(comps))
    for i, comp in enumerate(comps):
        a = an[(an.entity_type == "component") & (an.entity_id == comp)]
        sev = "high" if (a.severity == "high").any() else "medium" if (a.severity == "medium").any() else "low"
        with cols[i]:
            st.markdown(f"**{comp}**  \n{SEV_ICON[sev].replace('low', 'healthy')}",
                        help=f"{(a.severity != 'low').sum()} alarms in the last hour (adaptive rule)")
            if sev != "low" and st.button("Incidents →", key=f"c_{comp}"):
                st.session_state["inc_entity"] = comp
                st.switch_page("pages/4_Incidents.py")
    rk = an[(an.entity_type == "rack") & (an.severity != "low")].groupby("entity_id").severity.agg(lambda x: "high" if (x == "high").any() else "medium")
    if len(rk):
        st.caption("Racks with alarms in the last hour (click to open their incidents):")
        rc = st.columns(min(len(rk), 10))
        for i, (r, sv) in enumerate(list(rk.items())[:10]):
            if rc[i].button(f"{r} {SEV_ICON[sv].split()[0]}", key=f"r_{r}"):
                st.session_state["inc_entity"] = r
                st.switch_page("pages/4_Incidents.py")
    else:
        st.caption("No rack has a medium/high alarm in the last hour.")

    left, right = st.columns([1, 1])
    # ---------------- panel 2: risk gauge + last 6 h risk curve
    with left:
        st.subheader("Failure risk · next 30 min")
        pr = read("predictions.parquet", ("window_id", "entity_type", "entity_id", "prob", "risk_tier", "risk_pattern", "top_features"))
        g = pr[(pr.entity_type == "global") & (pr.window_id <= w_now)]
        if g.empty:
            st.info("No prediction yet at this time.")
        else:
            last = g.iloc[g.window_id.argmax()]
            age = (w_now - int(last.window_id)) * 5
            tiers = read_json("eval_day2.json").get("global", {}).get("tiers", {"medium": 0.108, "high": 0.149})
            tm, th = tiers["medium"] * 100, tiers["high"] * 100
            fig = go.Figure(go.Indicator(mode="gauge+number", value=float(last.prob) * 100, number={"suffix": "%"},
                                         title={"text": f"System risk · tier {last.risk_tier}" + (f" · last logs {age} min ago" if age > 10 else "")},
                                         gauge={"axis": {"range": [0, 40]}, "bar": {"color": "#444"},
                                                "steps": [{"range": [0, tm], "color": "#d7f0e0"}, {"range": [tm, th], "color": "#fbe7b0"},
                                                          {"range": [th, 40], "color": "#f6c6c6"}]}))
            fig.update_layout(height=230, margin=dict(l=20, r=20, t=50, b=0))
            st.plotly_chart(fig, use_container_width=True)
            reasons = json_col(last.top_features) or []
            if isinstance(reasons, list) and reasons:
                st.caption(f"Pattern: **{last.risk_pattern}** · " + " · ".join(r["text"] for r in reasons[:2]))
            h = g[g.window_id > w_now - 72]
            if len(h):
                f2 = go.Figure(go.Scatter(x=pd.to_datetime(h.window_id * W, unit="s"), y=h.prob * 100, mode="lines+markers",
                                          line=dict(width=2, color="#3b6fb6"), marker=dict(size=4), hovertemplate="%{x|%H:%M}  %{y:.1f}%<extra></extra>"))
                f2.update_layout(height=180, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="risk %", showlegend=False)
                st.plotly_chart(f2, use_container_width=True)
    # ---------------- panel 3: active incidents + recommended actions
    with right:
        st.subheader("Active incidents · last 6 h")
        inc = read("incidents.parquet", ("incident_id", "title", "start_window", "end_window", "peak_severity", "racks", "components"))
        rec = read("recommendations.parquet", ("incident_id", "issue", "actions", "confidence", "novel", "generated_by"))
        a = inc[(inc.end_window > w_now - 72) & (inc.start_window <= w_now)].sort_values("start_window", ascending=False).head(5)
        if a.empty:
            st.success("No incident in the last 6 simulated hours.")
        for r in a.itertuples():
            with st.container(border=True):
                st.markdown(f"**{r.incident_id}** {SEV_ICON[r.peak_severity]} · {r.title}")
                rr = rec[rec.incident_id == r.incident_id]
                if len(rr):
                    x = rr.iloc[0]
                    acts = json_col(x.actions)
                    st.caption(f"Recommended ({x.generated_by}, confidence {x.confidence:.2f}{', novel' if x.novel else ''}): "
                               + " → ".join(a_["text"] for a_ in acts[:2]))
                if st.button("Open", key=f"o_{r.incident_id}"):
                    st.session_state["inc_id"] = r.incident_id
                    st.switch_page("pages/4_Incidents.py")


live()
