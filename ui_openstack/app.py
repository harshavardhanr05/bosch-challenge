"""LogPulse - OpenStack milestone 2 dashboard. Run: streamlit run ui_openstack/app.py --server.port 8502"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

st.set_page_config(page_title="LogPulse · OpenStack", layout="wide")
P, R = ROOT / "data" / "processed_openstack", ROOT / "reports" / "openstack"
if not (R / "metrics.json").exists():
    st.error("Run `python -m logpulse.openstack.pipeline` first.")
    st.stop()


@st.cache_data
def load():
    return (json.loads((R / "metrics.json").read_text(encoding="utf-8")), pd.read_parquet(P / "os_sessions.parquet"),
            pd.read_parquet(P / "os_windows_1m.parquet"), pd.read_parquet(P / "os_templates.parquet"),
            pd.read_parquet(P / "os_structured.parquet", columns=["line_id", "ts", "split", "service", "level", "component", "instance_id", "event_id", "content"]))


M, S, W, T, D = load()
ev, prof = M["evaluation"], M["profile"]
st.title("LogPulse · OpenStack: anomaly detection and early warning (Day 1, milestone 2)")
st.caption("Train = openstack_normal1 (fit) · Val = openstack_normal2 (thresholds frozen at ≤1% normal VMs flagged) · "
           "Test = openstack_abnormal (scored once; 4 VMs with injected anomalies). Labels are read only by evaluation.")

fin = ev["session_detection"]["LogPulse (final rule)"]
ew = ev["early_warning"]
c = st.columns(6)
c[0].metric("Log lines", f"{prof['lines']:,}")
c[1].metric("VM lifecycles (test)", ev["n_sessions"]["test"], help=f"train {ev['n_sessions']['train']}, val {ev['n_sessions']['val']}")
c[2].metric("Anomalies caught", f"{fin['tp']}/{fin['tp'] + fin['fn']}", help="recall on test at the val-frozen threshold")
c[3].metric("Precision / F1", f"{fin['precision']:.2f} / {fin['f1']:.2f}", help=f"{fin['fp']} false positives among {fin['fp'] + fin['tn']} normal test VMs")
c[4].metric("ROC-AUC", f"{fin['roc_auc']:.3f}")
c[5].metric("Early warning", f"{ew['tp']}/{ew['tp'] + ew['fn']}", help=f"median {ew['median_lead_to_spawn_s']:.0f} s before the slow boot completes")

t1, t2, t3, t4, t5, t6 = st.tabs(["Performance", "Anomalous VMs + evidence", "Early warning", "Error spikes & latency", "Log Analysis Agent", "Data & templates"])

with t1:
    st.subheader("Session-level detection on test (thresholds frozen on val)")
    rows = [{"detector": k, **{m: r.get(m) for m in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "val_false_alarm_rate")}}
            for k, r in ev["session_detection"].items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={m: st.column_config.NumberColumn(format="%.3f") for m in ("precision", "recall", "f1", "fpr", "roc_auc", "pr_auc", "val_false_alarm_rate")})
    a, b = st.columns([1, 2])
    cm = pd.DataFrame([[fin["tp"], fin["fn"]], [fin["fp"], fin["tn"]]], index=["truth: anomaly", "truth: normal"], columns=["flagged", "not flagged"])
    a.markdown("**Confusion matrix (LogPulse final rule)**")
    a.dataframe(cm, width="stretch")
    te = S[S.split == "test"].copy()
    te["truth"] = te.get("is_anomaly", False).map({True: "injected anomaly", False: "normal"})
    fig = px.strip(te, x="score_fused", y="truth", color="truth", color_discrete_map={"injected anomaly": "#c44e52", "normal": "#4c72b0"},
                   hover_data=["instance_id", "explanation"], title="Fused score per test VM")
    fig.add_vline(x=M["model"]["thresholds"]["fused"], line_dash="dash", annotation_text="val-frozen threshold")
    b.plotly_chart(fig, width="stretch")
    st.markdown("**Reading it:** the injected anomalies write **no WARNING or ERROR line** (baseline row: 0 caught). They are caught by "
                "the **timing** detector: the VM boot step takes far longer than in any normal lifecycle. The sequence detector finds nothing "
                "because the event order is unchanged. Only 4 labelled anomalies exist, so treat these as a demonstration on this run, not a general rate.")

with t2:
    st.subheader("Flagged and labelled test VMs")
    te = S[(S.split == "test") & (S.flagged | S.get("is_anomaly", False))].sort_values("score_fused", ascending=False)
    show = te[["instance_id", "is_anomaly", "severity", "score_fused", "timing_z_max", "timing_worst_step", "seq_misses", "n_signals", "explanation"]]
    sel = st.dataframe(show, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row")
    rows_ = sel.selection.rows if sel and sel.selection else []
    r = te.iloc[rows_[0]] if rows_ else te.iloc[0]
    st.markdown(f"**VM `{r.instance_id}`** · {r.severity} · {r.explanation}")
    steps = [c for c in S.columns if c.startswith("d_") or c.startswith("took_")]
    tr = S[S.split == "train"]
    comp = pd.DataFrame({"step": steps, "this VM (s)": [r[c] for c in steps], "normal median (s)": [tr[c].median() for c in steps],
                         "normal max (s)": [tr[c].max() for c in steps]})
    fig = go.Figure([go.Bar(name="this VM", x=comp.step, y=comp["this VM (s)"], marker_color="#c44e52"),
                     go.Bar(name="normal median", x=comp.step, y=comp["normal median (s)"], marker_color="#4c72b0"),
                     go.Scatter(name="normal max", x=comp.step, y=comp["normal max (s)"], mode="markers", marker=dict(symbol="line-ew-open", size=28, color="black"))])
    fig.update_layout(barmode="group", height=320, title="Lifecycle step durations vs normal (train)")
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Evidence: the VM's full log trail** (highlighted rows are the cited evidence lines)")
    trail = D[D.instance_id == r.instance_id][["line_id", "ts", "service", "level", "content"]]
    ids = set(r.evidence_line_ids)
    st.dataframe(trail.style.apply(lambda x: ["background-color: rgba(196,78,82,.25)" if x.line_id in ids else "" for _ in x], axis=1),
                 hide_index=True, width="stretch")

with t3:
    st.subheader("Early warning: watch each VM's creation path live")
    lim = M["model"]["early_warning"]
    st.markdown("After each milestone (claim → claimed → image → started → spawned) the agent starts a timer. If the next milestone has not "
                f"appeared within the frozen limit (train maximum × {lim['multiplier']}), it warns **while the boot is still in progress**.")
    st.dataframe(pd.DataFrame({"step": list(lim["limits_s"]), "train max (s)": [lim["train_max_s"][k] for k in lim["limits_s"]],
                               "warning limit (s)": list(lim["limits_s"].values())}), hide_index=True)
    c = st.columns(4)
    c[0].metric("Anomalous VMs warned", f"{ew['tp']}/{ew['tp'] + ew['fn']}")
    c[1].metric("False warnings (test normal)", f"{ew['fp']}/{ew['fp'] + ew['tn']}")
    c[2].metric("Median lead before boot completes", f"{ew['median_lead_to_spawn_s']:.0f} s")
    c[3].metric("Median lead before lifecycle ends", f"{ew['median_lead_to_end_s']:.0f} s")
    a = S[(S.split == "test") & S.get("is_anomaly", False)]
    pts = []
    for x in a.itertuples():
        t0 = x.t_claim if pd.notna(x.t_claim) else x.t_first
        for k in ("claim", "image", "started", "spawned", "stopped"):
            v = getattr(x, f"t_{k}")
            if pd.notna(v):
                pts.append({"VM": x.instance_id[:8], "event": k, "seconds": (v - t0).total_seconds()})
        if pd.notna(x.ew_warn_ts):
            pts.append({"VM": x.instance_id[:8], "event": "⚠ early warning", "seconds": (x.ew_warn_ts - t0).total_seconds()})
    fig = px.scatter(pd.DataFrame(pts), x="seconds", y="VM", color="event", symbol="event", height=320,
                     title="Anomalous VM timelines: the warning fires before 'spawned'", symbol_map={"⚠ early warning": "x"})
    fig.update_traces(marker_size=13)
    st.plotly_chart(fig, width="stretch")

with t4:
    st.subheader("1-minute windows: error spikes and API response time")
    sp = st.radio("Run", ["test", "val", "train"], horizontal=True)
    w = W[W.split == sp]
    for m, title in (("n_lines", "lines / min"), ("api_p95_s", "API p95 response time (s), real latency field"), ("n_error", "ERROR/CRITICAL lines / min"),
                     ("n_warning", "WARNING lines / min")):
        fig = px.line(w, x="win", y=m, title=title, height=220)
        fig.add_scatter(x=w.loc[w.spike, "win"], y=w.loc[w.spike, m], mode="markers", marker=dict(color="#c44e52", size=8), name="spike")
        if sp == "test":
            for x in S[(S.split == "test") & S.get("is_anomaly", False)].itertuples():
                fig.add_vrect(x0=x.t_image, x1=x.t_spawned, fillcolor="rgba(196,78,82,.18)", line_width=0)
        fig.update_layout(margin=dict(t=40, b=10), showlegend=False)
        st.plotly_chart(fig, width="stretch")
    ws = ev["window_spikes"]
    st.markdown(f"Spike = robust z > 3.5 on errors, warnings, API p95 latency or 5xx against the train baseline (volume alone never counts). "
                f"Val: {ws['spike_windows_per_hour_val']:.1f} spike windows/hour (these are the periodic-task ERROR tracebacks in the normal run). "
                f"Test: {ws['spike_windows_per_hour_test']:.1f}/hour, recall on anomalous-boot windows {ws['recall']:.2f}. **System-wide metrics do not see "
                "these anomalies; the per-VM lifecycle view does.**")
    if sp != "test":
        st.dataframe(w[w.spike][["win", "spike_metrics", "n_lines", "n_error", "n_warning", "api_p95_s", "n_5xx"]], hide_index=True, width="stretch")

with t5:
    st.subheader("Log Analysis Agent")
    st.markdown("The agent calls read-only tools (`get_session_anomalies`, `get_evidence`, `query_window_metrics`, `search_templates`) and every finding cites raw log lines.")
    use_llm = st.checkbox("Rewrite the summary with the LLM (optional, cached)", value=False)
    if st.button("Run agent on the test run"):
        from logpulse.openstack.agent import OpenStackLogAgent
        res = OpenStackLogAgent().analyse("test", limit=6, use_llm=use_llm)
        st.markdown("**Trace**")
        st.dataframe(pd.DataFrame([s.__dict__ for s in res.trace]), hide_index=True, width="stretch")
        st.markdown("**Summary**")
        st.write(res.summary)
        for f in res.findings:
            with st.expander(f"{f['severity']} · VM {f['instance_id'][:8]} · score {f['score']}"):
                st.write(f["why"])
                st.dataframe(pd.DataFrame(f["evidence"]), hide_index=True, width="stretch")

with t6:
    st.subheader("Data")
    c = st.columns(3)
    c[0].plotly_chart(px.bar(x=list(prof["services"]), y=list(prof["services"].values()), title="Lines per service", labels={"x": "", "y": "lines"}), width="stretch")
    c[1].plotly_chart(px.bar(x=list(prof["levels"]), y=list(prof["levels"].values()), log_y=True, title="Levels (log)", labels={"x": "", "y": "lines"}), width="stretch")
    c[2].plotly_chart(px.bar(x=list(prof["by_split"]), y=list(prof["by_split"].values()), title="Lines per split", labels={"x": "", "y": "lines"}), width="stretch")
    st.json(prof["time_range"], expanded=False)
    st.markdown(f"**{len(T)} templates** (Drain3 after masking UUIDs, request ids, IPs, paths, numbers)")
    st.dataframe(T, hide_index=True, width="stretch")
