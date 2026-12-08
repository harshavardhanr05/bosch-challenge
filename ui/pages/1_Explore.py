"""Page 1: exploration pack, key events, event categories, precursors (FR-D1-03, 12, 25, 29, 30, 31)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from common import cfg, header, need, read, read_json  # noqa: E402

header("1 · Explore the logs")
prof = read_json("profile.json")
if not need(pd.DataFrame([prof]) if prof else None, "profile.json"):
    st.stop()

op = prof["operating_periods"]
c = st.columns(5)
c[0].metric("Lines", f"{prof['n_lines']:,}")
c[1].metric("Components ('services')", len(prof["components"]))
c[2].metric("Alert-free operation", f"{op['alert_free_hours']:,.0f} h", help="Covered time outside alert bursts and collection gaps (normal periods)")
c[3].metric("Inside alert bursts", f"{op['alert_burst_hours']:,.0f} h", help=f"{op['n_alert_bursts']} bursts (abnormal periods)")
c[4].metric("Collection gaps", f"{op['collection_gap_hours']:,.0f} h", help="No line at all: outages of the log feed, not quiet operation")

with st.expander("Proxy mapping: BGL has no CPU, memory, latency, error code or resource field", expanded=False):
    st.dataframe(pd.DataFrame([{"slide concept": k.replace("_", " "), "BGL proxy": v["metric"], "note": v["note"]} for k, v in cfg()["proxies"].items()]),
                 hide_index=True, width="stretch")

E = "explore/"
tl = read("timeline_5m.parquet")
splits = tl[~tl.is_gap].groupby("split").window_start.agg(["min", "max"]) if not tl.empty else pd.DataFrame()
SPLIT_FILL = {"train": "rgba(76,114,176,0.08)", "val": "rgba(221,132,82,0.12)", "test": "rgba(196,78,82,0.10)"}


def bands(fig):
    for s, r in splits.iterrows():
        if s in SPLIT_FILL:
            fig.add_vrect(x0=r["min"], x1=r["max"], fillcolor=SPLIT_FILL[s], line_width=0, annotation_text=s, annotation_position="top left")
    return fig


tab1, tab_tr, tab2, tab3, tab_sc = st.tabs(["Exploration charts", "Trends", "Key events", "Early signals", "Schema & noise"])
with tab_tr:
    tr = read(E + "trends_daily.parquet")
    if need(tr, "trends_daily.parquet"):
        from common import METRIC_HELP
        opts = {"error_rate": "error rate", "n_corrected": "corrected errors (PROXY: memory)", "n_retry_timeout": "timeouts + retries (PROXY: response time)",
                "n_restart": "restarts", "n_warning": "warnings", "n_new_templates": "new templates (novelty)", "n_lines": "lines"}
        pick = st.multiselect("Metrics (daily, global)", list(opts), default=["error_rate", "n_corrected", "n_retry_timeout", "n_restart"], format_func=opts.get)
        for m in pick:
            fig = bands(px.line(tr, x="day", y=m, title=opts[m], log_y=(m not in ("error_rate",)), markers=True))
            fig.update_layout(height=260, margin=dict(t=40, b=10))
            st.plotly_chart(fig, width="stretch")
            st.caption(METRIC_HELP.get(m, ""))
with tab_sc:
    sch = read_json("schema.json")
    if sch:
        st.markdown(f"**Raw format:** {sch['raw_format']}. BGL has no error-code or resource field: the template id plays the error code, the hardware location the resource.")
        st.dataframe(pd.DataFrame(sch["raw_fields"]), hide_index=True, width="stretch")
        st.markdown("**Structured columns** (`bgl_structured.parquet`, also exported as CSV)")
        st.dataframe(pd.DataFrame(sch["structured_columns"]), hide_index=True, width="stretch")
    nz = prof.get("noise", {})
    if nz:
        st.markdown(f"**Noise:** {nz['empty_message_lines']:,} empty-message lines (flagged), {nz['exact_repeat_lines']:,} same-second repeats. {nz['handling']}.")
with tab1:
    a, b = st.columns(2)
    d = read(E + "lines_per_day.parquet")
    if need(d, "lines per day"):
        fig = bands(px.bar(d, x="day", y="len", log_y=True, title="1. Lines per day (log) with train / val / test bands", labels={"len": "lines"}))
        a.plotly_chart(fig, width="stretch")
    d = read(E + "levels.parquet")
    b.plotly_chart(px.bar(d, x="level", y="len", log_y=True, title="2. Level distribution (log)", labels={"len": "lines"}), width="stretch")
    a, b = st.columns(2)
    d = read(E + "components.parquet")
    a.plotly_chart(px.bar(d, x="component", y="len", log_y=True, title="3. Lines per component (the 'service' role, log)", labels={"len": "lines"}), width="stretch")
    d = read(E + "top_nodes.parquet")
    b.plotly_chart(px.bar(d.iloc[::-1], x="len", y="node", orientation="h", title="4. Top 20 locations by volume", labels={"len": "lines"}), width="stretch")
    a, b = st.columns(2)
    d = read(E + "top_racks.parquet")
    a.plotly_chart(px.bar(d, x="rack", y="len", title="5. Top 20 racks by volume", labels={"len": "lines"}), width="stretch")
    d = read(E + "alert_categories.parquet")
    b.plotly_chart(px.bar(d.head(25), x="label", y="len", log_y=True, title="6. Alert categories (ground truth, log)", labels={"len": "lines"}), width="stretch")
    d = read(E + "alerts_per_hour.parquet")
    bu = read(E + "bursts.parquet")
    fig = go.Figure(go.Scatter(x=d["hour"], y=d["len"], mode="lines", line=dict(width=1, color="#c44e52"), name="alert lines / hour"))
    shapes = [dict(type="rect", xref="x", yref="paper", y0=0, y1=1, x0=r.onset_ts, x1=r.onset_ts + pd.Timedelta(seconds=max(r.duration_s, 1800)),
                   fillcolor="rgba(196,78,82,0.15)", line_width=0, layer="below") for r in bu.itertuples()]
    fig.update_layout(shapes=shapes, title=f"7. Alert lines per hour; shaded = {len(bu)} alert bursts (abnormal), unshaded = normal", yaxis_type="log")
    st.plotly_chart(fig, width="stretch")
    d = read(E + "gaps.parquet")
    d = d[d.minutes >= 30]
    st.plotly_chart(px.scatter(d, x="from", y="minutes", log_y=True, size="minutes", size_max=18,
                               title=f"8. Collection gaps of 30 minutes or more ({len(d)}): outages, not quiet periods"), width="stretch")

with tab2:
    st.markdown("**Important events by slide category** (count, share of all lines, and lift: how much more likely an alert onset is in the next 30 minutes "
                "when the category appears in a 5-minute window, measured on the train split).")
    cats = read("event_categories.parquet")
    if need(cats, "event_categories.parquet"):
        show = cats.assign(count=cats["count"].map(lambda x: "not present in BGL" if pd.isna(x) else f"{int(x):,}"),
                           share=cats["share"].map(lambda x: "-" if pd.isna(x) else f"{x:.2%}"),
                           lift_30m=cats["lift_30m"].map(lambda x: "-" if pd.isna(x) else f"{x:.2f}x"))
        st.dataframe(show[["category", "metric", "count", "share", "lift_30m", "description"]], hide_index=True, width="stretch")
    st.markdown("**Ranked key events** (top 30 by error-level share, spike against the train baseline and precursor lift, plus the best restart, "
                "timeout, corrected-error and warning templates).")
    k = read("key_events.parquet")
    if need(k, "key_events.parquet"):
        f1, f2 = st.columns(2)
        comp = f1.multiselect("Component", sorted(k.top_component.dropna().unique()))
        lev = f2.multiselect("Level", sorted(k.top_level.dropna().unique()))
        mask = pd.Series(True, index=k.index)
        if comp:
            mask &= k.top_component.isin(comp)
        if lev:
            mask &= k.top_level.isin(lev)
        kk = k[mask]
        st.dataframe(kk[["event_id", "name", "category", "top_component", "top_level", "n_lines", "share", "error_share", "spike_ratio", "lift_30m", "template"]],
                     hide_index=True, width="stretch",
                     column_config={"share": st.column_config.NumberColumn(help="share of all log lines", format="percent"), "error_share": st.column_config.ProgressColumn(min_value=0, max_value=1),
                                    "spike_ratio": st.column_config.NumberColumn(help="peak 5-min count / mean train-window count", format="%.1f"),
                                    "lift_30m": st.column_config.NumberColumn(help="train-only lift of an onset in the next 30 minutes", format="%.2f")})
    t = read("templates.parquet", ("event_id", "name", "template", "n_lines", "top_component", "top_level", "severity_class", "is_corrected_err", "is_retry_timeout", "is_restart"))
    with st.expander(f"All {len(t)} templates"):
        st.dataframe(t, hide_index=True, width="stretch")

with tab3:
    pre = read("precursors.parquet")
    t = read("templates.parquet", ("event_id", "name", "template"))
    if need(pre, "precursors.parquet"):
        p = pre.merge(t, on="event_id").sort_values("lift_30m", ascending=False)
        st.markdown("**Precursor templates** mined on the train split only. q value = Benjamini-Hochberg corrected Fisher p value; "
                    "treat only q < 0.05 as a precursor.")
        st.dataframe(p[["event_id", "name", "lift_30m", "support", "hits", "p_value", "q_value", "template"]], hide_index=True, width="stretch",
                     column_config={"lift_30m": st.column_config.NumberColumn(format="%.2f"), "p_value": st.column_config.NumberColumn(format="%.1e"),
                                    "q_value": st.column_config.NumberColumn(format="%.1e")})
    ev = read_json("eval_day1_tuned.json")
    if ev:
        st.markdown("**Validation sweep of the medium cut** (the chosen cut is frozen before the single test run)")
        g = pd.DataFrame(ev["grid_val"])
        fig = px.line(g, x="cut", y=["recall", "episode_precision"], markers=True)
        fig.add_bar(x=g["cut"], y=g["false_alarms_per_day"], name="false alarms / active day", yaxis="y2", opacity=0.3)
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", title="false alarms / day"), title="Validation trade-off")
        fig.add_vline(x=ev["frozen"]["medium_cut"], line_dash="dash")
        st.plotly_chart(fig, width="stretch")
        st.markdown("**Detector ablation** (each detector alone vs the fused LogPulse rule)")
        st.dataframe(pd.DataFrame(ev["ablation"]), hide_index=True, width="stretch")
