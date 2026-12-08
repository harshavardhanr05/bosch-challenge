"""Predictions (FR-D2-40): calibrated risk of an alert onset in the next 30 min, tiers, reasons (SHAP), ETA, risk pattern,
honest evaluation, leakage demonstration and horizon sweep."""
from common import cfg, header, json_col, need, read, read_json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from logpulse.day2.common import onsets

header("Predictions · risk of failure in the next 30 minutes")
W = cfg()["windows"]["primary_s"]
pr = read("predictions.parquet")
ev = read_json("eval_day2.json")
if not need(pr, "predictions.parquet (python -m logpulse.day2.predict)"):
    st.stop()

with st.sidebar:
    scope = st.radio("Scope", ["global", "rack"], horizontal=True)
    sub = pr[pr.entity_type == scope]
    ent = None
    if scope == "rack":
        top = sub[sub.risk_tier != "low"].entity_id.value_counts().index.tolist() or sorted(sub.entity_id.unique())
        ent = st.selectbox("Rack", top + [x for x in sorted(sub.entity_id.unique()) if x not in top])
        sub = sub[sub.entity_id == ent]
    split = st.selectbox("Period", ["holdout", "test_dev", "val", "train"])
    sub = sub[sub.split2 == split]
    show_on = st.checkbox("Show actual alert onsets (evaluation only)", True)

tiers = ev.get(scope, {}).get("tiers", {})
st.caption(f"Model `{sub.model_version.iloc[0] if len(sub) else '-'}` · tiers: medium ≥ {tiers.get('medium', 0):.3f} ({tiers.get('medium_rule', '')}), "
           f"high ≥ {tiers.get('high', 0):.3f} ({tiers.get('high_rule', '')}). Probabilities are calibrated on validation.")
if sub.empty:
    st.info("No predictions for this selection.")
    st.stop()

c = st.columns(4)
c[0].metric("Windows", f"{len(sub):,}")
c[1].metric("🔴 High", int((sub.risk_tier == "high").sum()))
c[2].metric("🟠 Medium", int((sub.risk_tier == "medium").sum()))
c[3].metric("Peak risk", f"{sub.prob.max():.1%}")

ts = pd.to_datetime(sub.window_id * W, unit="s", utc=True)
fig = go.Figure()
fig.add_hrect(y0=tiers.get("high", 1), y1=max(sub.prob.max(), tiers.get("high", 1)) * 1.05, fillcolor="#f6c6c6", opacity=0.35, line_width=0,
              annotation_text="high", annotation_position="top left")
fig.add_hrect(y0=tiers.get("medium", 1), y1=tiers.get("high", 1), fillcolor="#fbe7b0", opacity=0.35, line_width=0,
              annotation_text="medium", annotation_position="top left")
fig.add_trace(go.Scatter(x=ts, y=sub.prob, mode="lines", line=dict(width=2, color="#3b6fb6"), name="risk",
                         customdata=sub[["risk_tier", "risk_pattern"]].fillna("-"),
                         hovertemplate="%{x|%Y-%m-%d %H:%M}<br>risk %{y:.1%} · %{customdata[0]}<br>%{customdata[1]}<extra></extra>"))
if show_on:
    on = onsets(scope)
    on = on[on.split2 == split] if scope == "global" else on[(on.split2 == split) & (on.entity_id == ent)]
    for t in on.onset_ts.head(300):
        fig.add_vline(x=t, line_width=1, line_dash="dot", line_color="#d43c3c")
fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="P(onset in next 30 min)", yaxis_tickformat=".0%", showlegend=False)
st.plotly_chart(fig, use_container_width=True)
if show_on:
    st.caption("Red dotted lines: actual alert onsets (ground truth, shown for evaluation; the model never sees them).")

# ------------------------------------------------------------------ explain one window
st.subheader("Why is the risk what it is?")
hot = sub[sub.risk_tier != "low"].sort_values("prob", ascending=False)
choices = (hot if len(hot) else sub.sort_values("prob", ascending=False)).head(50)
lab = {int(r.window_id): f"{pd.Timestamp(r.window_id * W, unit='s'):%Y-%m-%d %H:%M} · {r.prob:.1%} · {r.risk_tier}" for r in choices.itertuples()}
w = st.selectbox("Window (highest risk first)", list(lab), format_func=lab.get)
x = sub[sub.window_id == w].iloc[0]
reasons = json_col(x.top_features) or []
c = st.columns(3)
c[0].metric("Risk", f"{x.prob:.1%}", help="Calibrated probability that an alert onset starts in the next 30 minutes")
c[1].metric("Risk pattern", x.risk_pattern or "-", help="From the dominant feature (slide pattern table). 'proxy' = BGL has no direct metric.")
c[2].metric("ETA to threshold", f"{x.eta_minutes:.0f} min" if pd.notna(x.eta_minutes) else "no rising trend",
            help="Poisson trend of the error count, extrapolated to its train 99th percentile" +
                 (f" (95% interval {x.eta_lo:.0f}–{x.eta_hi:.0f} min)" if pd.notna(x.eta_lo) else ""))
if isinstance(reasons, list) and reasons:
    rf = pd.DataFrame(reasons)
    if "shap" in rf:                                       # older prediction files carry only the direction: no fake bar lengths
        val = rf.shap
        f2 = go.Figure(go.Bar(x=val[::-1], y=rf.feature[::-1], orientation="h", marker_color=["#d43c3c" if v > 0 else "#2e9e5b" for v in val[::-1]],
                              hovertext=rf.text[::-1], hoverinfo="text"))
        f2.update_layout(height=60 + 40 * len(rf), margin=dict(l=10, r=10, t=10, b=10), xaxis_title="SHAP contribution, log-odds (red pushes risk up)")
        st.plotly_chart(f2, use_container_width=True)
    for r in reasons:
        st.markdown(f"- {r['text']}")
else:
    st.caption("Reasons are computed for medium/high windows only.")

# ------------------------------------------------------------------ honest evaluation
st.subheader("How good is it? (honest evaluation)")
g = ev.get(scope, {})
rows = []
for s in ["val", "test_dev", "holdout"]:
    e = g.get("evaluation", {}).get(s)
    if e:
        wv, ew = e["window"], e["early_warning"]
        ci = wv.get("pr_auc_95ci_days") or [None, None]
        rows.append({"split": s, "base rate": wv["base_rate"], "PR-AUC": wv["pr_auc"], "95% CI": f"{ci[0]:.3f}–{ci[1]:.3f}" if ci[0] is not None else "-",
                     "lift": wv["pr_auc"] / wv["base_rate"] if wv["base_rate"] else None, "ROC-AUC": wv["roc_auc"],
                     "onsets warned": f"{ew['hits']}/{ew['n_onsets']}", "false alarms/day": ew["false_alarms_per_day"]})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
             column_config={k: st.column_config.NumberColumn(format="%.3f") for k in ["base rate", "PR-AUC", "lift", "ROC-AUC"]} |
                           {"false alarms/day": st.column_config.NumberColumn(format="%.1f")})
st.caption("Choices were made on val. holdout = the last 20% of the test period, never used before and evaluated once. "
           "Lift = PR-AUC ÷ base rate (1.0 = no skill).")

l, r = st.columns(2)
with l:
    lk = ev.get("leakage", {})
    if lk:
        f3 = go.Figure(go.Bar(x=["honest (leaky templates excluded)", "leaky templates included", "base rate"],
                              y=[lk.get("honest"), lk.get("leaky_templates_included"), lk.get("base_rate_val")],
                              marker_color=["#3b6fb6", "#9aa5b1", "#d0d0d0"], text=[f"{v:.3f}" for v in [lk.get("honest"), lk.get("leaky_templates_included"), lk.get("base_rate_val")]],
                              textposition="outside"))
        f3.update_layout(height=300, title="Leakage demonstration (val PR-AUC)", margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(f3, use_container_width=True)
        st.caption(lk.get("explanation", ""))
with r:
    hs = ev.get("horizon_sweep_val", {})
    if hs:
        hh = pd.DataFrame([{"horizon": f"{k} min", "PR-AUC": v["val_pr_auc"], "base rate": v["base_rate"]} for k, v in hs.items()])
        f4 = go.Figure([go.Bar(x=hh.horizon, y=hh["PR-AUC"], name="model PR-AUC", marker_color="#3b6fb6"),
                        go.Bar(x=hh.horizon, y=hh["base rate"], name="base rate", marker_color="#d0d0d0")])
        f4.update_layout(height=300, title="Horizon sweep (val)", barmode="group", margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"))
        st.plotly_chart(f4, use_container_width=True)
