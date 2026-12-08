"""Evaluation (FR-D2-43): the full Day 2 report (reports/eval_report.md), built from the evaluation files."""
from common import ROOT, header
import streamlit as st

header("Evaluation · honest numbers")
p = ROOT / "reports" / "eval_report.md"
if st.button("Rebuild report from the evaluation files"):
    from logpulse.day2.report import build
    build()
if not p.exists():
    st.warning("No report yet: run `python -m logpulse.day2.report`.")
    st.stop()
st.markdown(p.read_text(encoding="utf-8"))
