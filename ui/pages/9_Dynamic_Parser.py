"""Dynamic parser (optional): point LogPulse at an unknown log; the LLM proposes a parser spec, verified locally on 300 sampled lines."""
import json

from common import ROOT, header
import pandas as pd
import streamlit as st

from logpulse import dynparse

header("Dynamic parser · onboard an unknown log")
st.markdown("300 random lines are sampled; only ≤40 **anonymised** examples (ids, IPs, e-mails changed, shape kept) go to the LLM. "
            "The returned regex is **verified on all 300 real lines** (≥99% must parse, up to 3 repair rounds) and cached, then the "
            "whole file is converted to Parquet/CSV and mined into templates with Drain3. Without an LLM, built-in specs are tried.")
logs = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "data").rglob("*.log"))
c = st.columns([3, 1, 1, 1])
path = c[0].selectbox("Log file", logs)
mx = c[1].number_input("Max lines to convert", 1000, 5_000_000, 200_000, step=50_000)
use_llm = c[2].toggle("Use LLM", True)
csv = c[3].toggle("Also CSV", False)
if st.button("Infer parser and convert", type="primary"):
    with st.spinner("Sampling, asking the LLM, verifying, converting…"):
        st.session_state["dp"] = dynparse.run(str(ROOT / path), None, int(mx), csv, use_llm)
r = st.session_state.get("dp")
if r:
    inf, conv = r["inference"], r["conversion"]
    k = st.columns(5)
    k[0].metric("Spec from", r["spec_source"])
    k[1].metric("Sample parse rate", f"{inf['verify']['match_rate']:.1%}")
    k[2].metric("Records", f"{conv['records']:,}")
    k[3].metric("Templates", conv["templates"])
    k[4].metric("LLM calls", (inf.get("llm") or {}).get("new_calls", 0))
    st.markdown(f"**{r['format']}** — {r.get('notes') or ''}")
    st.code(r["regex"], language="regex")
    st.dataframe(pd.DataFrame([{"group": g, "role": ro} for g, ro in r["roles"].items()]), hide_index=True)
    if inf.get("rounds"):
        st.markdown("Repair loop")
        st.dataframe(pd.DataFrame(inf["rounds"]), hide_index=True)
    out = ROOT / r["out"] if not r["out"].startswith(str(ROOT)) else r["out"]
    st.markdown("Preview")
    st.dataframe(pd.read_parquet(f"{out}/structured.parquet").head(50), use_container_width=True)
    st.markdown("Top templates")
    st.dataframe(pd.read_parquet(f"{out}/templates.parquet").head(30), hide_index=True, use_container_width=True)
    with st.expander("Raw inference log"):
        st.code(json.dumps(inf, indent=1, default=str))
