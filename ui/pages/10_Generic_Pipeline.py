"""Generic pipeline: any log the dynamic parser converted -> context-aware feature plan -> detection / prediction, with the
baseline vs heuristic vs LLM-plan ablation."""
import json

from common import ROOT, header
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

header("Generic pipeline · context-aware features for any log")
st.markdown("Parse a log on **9 Dynamic Parser** first. Here the LLM reads an anonymised profile of the parsed data and proposes "
            "*what to measure* (severity map, entities and their hierarchy, session ids, numbers hidden in messages, a category for every "
            "template). Every proposal is checked on the data; rejected ones are listed. Three feature variants are compared, so the "
            "value of the context is **measured**: baseline (counts only), heuristic (keywords, no LLM), LLM plan.")
names = sorted(p.name for p in (ROOT / "data" / "dynparse").glob("*") if (p / "structured.parquet").exists())
if not names:
    st.warning("No parsed log yet: use the Dynamic Parser page.")
    st.stop()
c = st.columns([2, 3, 1])
name = c[0].selectbox("Parsed log", names)
lab = c[1].text_input("Optional file of anomalous entity ids (evaluation only)",
                      value="data/OpenStack/anomaly_labels.txt" if "openstack" in name else "")
if c[2].button("Run", type="primary", use_container_width=True):
    from logpulse.generic.pipeline import run
    with st.spinner("Planning features, building windows and sessions, detecting, predicting…"):
        run(name, str(ROOT / lab) if lab else None)
rp = ROOT / "data" / "generic" / name / "report.json"
if not rp.exists():
    st.info("Not run yet for this log.")
    st.stop()
r = json.loads(rp.read_text(encoding="utf-8"))
p = r["plan"].get("llm") or r["plan"]["heuristic"]

k = st.columns(5)
k[0].metric("Lines", f"{r['lines']:,}")
k[1].metric("Templates", r["templates"])
k[2].metric("Window", f"{r['window_s']} s", help=f"LLM hint {r['window_hint_s']} s; chosen so windows hold >= 10 lines and >= 300 windows exist")
k[3].metric("Plan from", p.get("source"))
k[4].metric("LLM calls (new / cached)", f"{(p.get('llm') or {}).get('new_calls', 0)} / {(p.get('llm') or {}).get('cached_hits', 0)}")

st.subheader("What the plan decided to measure")
l, rr = st.columns(2)
with l:
    st.markdown(f"**System:** {p.get('system')}")
    st.markdown(f"**Label (evaluation only):** `{p.get('label')}`")
    st.markdown("**Severity map:** " + ", ".join(f"`{a}`→{b}" for a, b in (p.get("severity") or {}).items()))
    st.markdown("**Entities:**")
    for e in p.get("entities") or []:
        st.markdown(f"- `{e['field']}` ({e['kind']}, {e['n_distinct']:,} distinct)" + (" → " + ", ".join(f"{h['name']} ({h['n_distinct']})" for h in e["hierarchy"]) if e["hierarchy"] else ""))
with rr:
    st.markdown("**Numbers extracted from messages:**")
    for n in p.get("numeric") or []:
        st.markdown(f"- `{n['name']}` ({n['meaning']}, bad when {n['bad_direction']}) · regex `{n['regex']}` · parses {n['match_rate']:.0%}")
    with st.expander(f"Rejected proposals ({len(p.get('rejected') or [])})"):
        for x in p.get("rejected") or []:
            st.markdown(f"- {x}")

st.subheader("Results by feature variant")
md = (ROOT / "data" / "generic" / name / "report.md").read_text(encoding="utf-8")
st.markdown(md[md.find("## "):])

sg = ROOT / "data" / "generic" / name / "scores_global.parquet"
if sg.exists():
    D = pd.read_parquet(sg)
    t = pd.to_datetime(D.wid * r["window_s"], unit="s")
    fig = go.Figure(go.Scatter(x=t, y=D.score, mode="lines", line=dict(width=1.5, color="#3b6fb6"), name="anomaly score"))
    if "y" in D:
        yy = D[D.y == 1]
        fig.add_trace(go.Scatter(x=pd.to_datetime(yy.wid * r["window_s"], unit="s"), y=[1.02] * len(yy), mode="markers",
                                 marker=dict(size=4, color="#d43c3c", symbol="line-ns-open"), name="labelled anomaly (evaluation)"))
    aa = D[D.alarm]
    fig.add_trace(go.Scatter(x=pd.to_datetime(aa.wid * r["window_s"], unit="s"), y=aa.score, mode="markers", marker=dict(size=7, color="#e0a100"), name="alarm"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="score", legend=dict(orientation="h"))
    st.plotly_chart(fig, use_container_width=True)
for f in sorted((ROOT / "data" / "generic" / name).glob("sessions_*.parquet")):
    S = pd.read_parquet(f).sort_values("score", ascending=False)
    st.markdown(f"**Most anomalous sessions ({f.stem.removeprefix('sessions_')})** — timing = slowest step vs the same step in other sessions")
    st.dataframe(S.head(15), hide_index=True, use_container_width=True)
