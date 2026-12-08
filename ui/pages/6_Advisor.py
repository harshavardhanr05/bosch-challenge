"""Advisor chat (FR-D2-41): questions answered from the pipeline outputs with checked citations. Recommend-only."""
from common import header
import pandas as pd
import streamlit as st

from logpulse.agents.advisor import ask
from logpulse.day2 import replay
from logpulse.services import get_evidence

header("Advisor · ask about the system")
with st.sidebar:
    use_llm = st.toggle("Use LLM (ReAct, ≤6 steps)", value=True, help="Off = rule path: same tools, template answers, no API calls")
    at_clock = st.toggle("Answer as of the replay clock", value=False, help="Tools never look past the simulated time")
    st.markdown("**Try:**")
    examples = ["What happened on 2005-12-20?", "Why did rack R55 fail on 2005-12-20?",
                "What is the risk of failure in the next 30 minutes at 2005-12-21 03:00?", "What should I do about INC-0584?",
                "Is CPU high on R55 on 2005-12-20?", "Show me log messages about lustre mount failures"]
    for q in examples:
        if st.button(q, use_container_width=True):
            st.session_state["adv_q"] = q

st.session_state.setdefault("adv_hist", [])
for h in st.session_state["adv_hist"]:
    with st.chat_message("user"):
        st.write(h["q"])
    with st.chat_message("assistant"):
        st.markdown(h["r"]["answer"])
        st.caption(f"{h['r']['mode']} · intent {h['r']['intent']} · {len(h['r']['citations']['cited_lines'])} cited lines · "
                   f"citations valid: {h['r']['citations']['valid']} · {h['r']['seconds']} s")

q = st.chat_input("Ask about incidents, risk, root cause, actions…") or st.session_state.pop("adv_q", None)
if q:
    with st.chat_message("user"):
        st.write(q)
    with st.chat_message("assistant"):
        with st.spinner("Thinking with the tools…"):
            r = ask(q, use_llm=use_llm, as_of=replay.status()["sim_now"] if at_clock else None)
        st.markdown(r["answer"])
        cit = r["citations"]
        st.caption(f"{r['mode']} · intent {r['intent']} · citations valid: {cit['valid']}" +
                   (f" · removed {cit['removed_invalid']}" if cit["removed_invalid"] else "") + f" · {r['seconds']} s"
                   + (f" · LLM calls {r['llm']['new_calls']} new / {r['llm']['cached_hits']} cached" if r.get("llm") else ""))
        if cit["cited_lines"]:
            with st.expander("Cited log lines"):
                ev = get_evidence(cit["cited_lines"])
                if ev["ok"]:
                    st.dataframe(pd.DataFrame(ev["data"])[["line_id", "ts", "node", "level", "template_name", "content"]], hide_index=True,
                                 use_container_width=True)
        with st.expander("Agent trace (tool calls)"):
            st.dataframe(pd.DataFrame(r["trace"])[["agent", "tool", "args", "summary", "duration_ms"]], hide_index=True, use_container_width=True)
    st.session_state["adv_hist"].append({"q": q, "r": r})
