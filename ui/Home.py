"""LogPulse-BGL dashboard home. Run:  streamlit run ui/Home.py"""
from common import header, need, read, read_json
import streamlit as st

header("LogPulse-BGL · Predictive Incident Intelligence")
prof, fnd, ev = read_json("profile.json"), read_json("findings.json"), read_json("eval_day1_tuned.json")
if not prof:
    need(None, "profile.json")
    st.stop()

st.markdown("Day 1 builds the **system's eyes**: ingest and parse the Blue Gene/L log, discover key events and proxy metrics, "
            "detect early anomalies with evidence, and summarise findings for Day 2 correlation and prediction.")
c = st.columns(6)
c[0].metric("Log lines", f"{prof['n_lines']:,}", help="Every line of BGL.log, parsed with 0 failures")
c[1].metric("Days", prof["days"])
c[2].metric("Templates", prof["n_templates"], help="Message patterns mined with Drain3 (the BGL stand-in for error codes)")
c[3].metric("Racks / locations", f"{prof['n_racks']} / {prof['n_nodes']:,}")
c[4].metric("Alert share", f"{prof['alert_share']:.1%}", help="Lines with a ground-truth alert label (evaluation only)")
c[5].metric("Alert onsets", fnd.get("early_signals", {}).get("early_warning", {}).get("test", {}).get("n_onsets", "-"),
            help="Onsets in the test split (first alert after 30 alert-free minutes)")

imp0 = read_json("eval_improved.json")
ada_rows = [r for r in (imp0 or {}).get("rows", []) if r["variant"].startswith("4. adaptive")]
if ada_rows:
    t = next(r for r in ada_rows if r["split"] == "test")
    v = next(r for r in ada_rows if r["split"] == "val")
    fx = next(r for r in imp0["rows"] if r["variant"].startswith("Day 1 frozen") and r["split"] == "test")
    st.subheader("Early-warning result · default rule: adaptive threshold")
    cols = st.columns(5)
    cols[0].metric("Test onsets warned", f"{t['early_hits']} / {t['n_onsets']}", help="Onsets with an alarm known in the 60 minutes before")
    cols[1].metric("Median lead time", f"{t['lead_median_min']:.0f} min")
    cols[2].metric("Detected ≤30 min after onset", f"{t['detected_30m']:.0%}")
    cols[3].metric("False alarms / active day", f"{t['false_alarms_per_day']:.1f}", delta=f"{t['false_alarms_per_day'] - fx['false_alarms_per_day']:+.1f} vs fixed cut",
                   delta_color="inverse")
    cols[4].metric("Episode precision", f"{t['episode_precision']:.2f}", delta=f"{t['episode_precision'] - fx['episode_precision']:+.2f} vs fixed cut")
    a_ = imp0["adaptive"]
    st.caption(f"Alarm when a score that passed the caps is in the top {1 - a_['quantile']:.0%} of the previous 7 days (and >= {a_['floor']}): "
               f"no labels, adapts to noisier periods. Chosen on validation ({v['early_hits']}/{v['n_onsets']} warned, {v['false_alarms_per_day']:.2f} false alarms/day). "
               f"Fixed-cut rule on test for comparison: {fx['early_hits']}/{fx['n_onsets']} warned, {fx['false_alarms_per_day']:.1f} false alarms/day, "
               f"precision {fx['episode_precision']:.2f}. Test set has been evaluated more than once; see the improvements table.")
elif ev:
    st.subheader("Early-warning result (validation-tuned, test evaluated once)")
    v, t = ev["val"], ev["test"]
    cols = st.columns(4)
    cols[0].metric("Test onsets warned", f"{t['hits']} / {t['n_onsets']}", help="Onsets with a medium+ anomaly known in the 60 minutes before")
    cols[1].metric("Median lead time", f"{t['lead_median_min']:.0f} min" if t["lead_median_min"] else "-")
    cols[2].metric("False alarms / active day", f"{t['false_alarms_per_day']:.1f}", help=f"Validation: {v['false_alarms_per_day']:.2f}")
    cols[3].metric("Episode precision", f"{t['episode_precision']:.2f}" if t["episode_precision"] is not None else "-")
    st.caption(f"Medium cut {ev['frozen']['medium_cut']} chosen on validation ({v['hits']}/{v['n_onsets']} onsets warned, "
               f"{v['false_alarms_per_day']:.2f} false alarms per active day). Counts are shown next to every rate.")

imp = read_json("eval_improved.json")
if imp:
    import pandas as pd
    st.subheader("Improvements: wider objective and learned fusion (chosen on validation, test evaluated once)")
    df = pd.DataFrame(imp["rows"])
    df = df[df.split == "test"][["variant", "early_hits", "n_onsets", "early_recall", "lead_median_min", "detected_30m", "false_alarms_per_day", "episode_precision"]]
    st.dataframe(df, hide_index=True, width="stretch",
                 column_config={"early_recall": st.column_config.NumberColumn("early-warning recall", format="%.2f"),
                                "detected_30m": st.column_config.NumberColumn("detected ≤30 min after onset", format="%.2f"),
                                "false_alarms_per_day": st.column_config.NumberColumn("false alarms / day", format="%.1f"),
                                "episode_precision": st.column_config.NumberColumn("precision", format="%.2f"),
                                "lead_median_min": st.column_config.NumberColumn("median lead (min)", format="%.0f")})
    pa = imp["pr_auc"]["test"]
    st.caption("Reading it: a wider objective (early warning + detection) roughly doubles test recall and detection but also doubles false alarms, "
               "because the test period is noisier than validation (drift). Learned fusion (logistic regression on train) at the strict budget "
               "gives the lowest false-alarm rate and best precision on test; at looser budgets it reaches the highest recall. "
               f"Test PR-AUC: learned {pa['learned']:.3f} vs Day 1 fused {pa['day1_fused']:.3f} (base rate {pa['base_rate']:.3f}). "
               "Pick the operating point by how many alarms an operator can handle.")

st.subheader("Day 1 checkpoint: how we explored, what we found, what signals risk")
if fnd:
    for p in fnd["key_patterns"][:5]:
        st.markdown(f"- **{p['title']}.** {p['detail']}")
    st.markdown("**Early signals (train-only precursor lift for an onset within 30 minutes):** " +
                ", ".join(f"{p['name']} ({p['lift_30m']:.1f}x)" for p in fnd["early_signals"]["precursors"][:5]))
aff = read("affected_entities.parquet")
if not aff.empty:
    st.subheader("Most affected components and racks")
    a, b = st.columns(2)
    for col, et in ((a, "component"), (b, "rack")):
        col.dataframe(aff[aff.entity_type == et].head(5)[["entity_id", "n_anomalies", "n_high", "top_template"]], hide_index=True, width="stretch")
st.page_link("pages/1_Explore.py", label="Explore the logs →", icon="🔎")
st.page_link("pages/2_Anomalies.py", label="Anomalies with evidence →", icon="🚨")
st.page_link("pages/3_Findings.py", label="Findings, cases and spike evidence →", icon="📋")

llm_s = fnd.get("llm", {})
st.caption(f"LLM: {llm_s.get('provider', 'none')}" + (f" ({llm_s.get('model')})" if llm_s.get("model") else " — detection and findings are fully deterministic; "
           "template names come from rules"))
with st.expander("Agents in this build"):
    st.markdown("- **Log Analysis Agent** (Day 1, deterministic: statistics, Isolation Forest, novelty, n-gram sequence model, fusion)\n"
                "- Correlation, Prediction, Recommendation and Advisor agents plus the LangGraph supervisor arrive on Day 2 "
                "and call the same `services/` tools.")
