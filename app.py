"""Minimal Streamlit UI that handles the agent's human-in-the-loop pauses."""

from __future__ import annotations

import json
import uuid

import streamlit as st
from langgraph.types import Command

from talent_scout.analysis import render_markdown
from talent_scout.config import load_settings
from talent_scout.graph import build_graph
from talent_scout.runner import initial_state

st.set_page_config(page_title="Talent Market Scout", page_icon="🧭", layout="wide")

st.title("Talent Market Scout")
st.caption(
    "A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed market brief."
)


def _new_session(
    role: str, location: str, details: str, provider: str, plan_approval: bool
) -> None:
    settings = load_settings(jobs_provider=provider, enable_plan_approval=plan_approval)
    st.session_state.settings = settings
    st.session_state.app = build_graph(settings)
    st.session_state.thread = f"ui-{uuid.uuid4().hex[:10]}"
    st.session_state.config = {"configurable": {"thread_id": st.session_state.thread}}
    with st.spinner("Scouting the market..."):
        st.session_state.state = st.session_state.app.invoke(
            initial_state(role, location, details, user_id="ui"),
            st.session_state.config,
        )


def _resume(value) -> None:
    with st.spinner("Resuming..."):
        st.session_state.state = st.session_state.app.invoke(
            Command(resume=value), st.session_state.config
        )


_initial_settings = load_settings()
_default_provider_index = (
    1
    if _initial_settings.jobs_provider == "adzuna" and _initial_settings.adzuna_enabled
    else 0
)

with st.sidebar:
    st.header("Hiring request")
    role = st.text_input("Role", "Data Analyst")
    location = st.text_input("Location", "Bangalore")
    details = st.text_input("Details (optional)", "")
    provider = st.selectbox(
        "Jobs provider", ["fixture", "adzuna"], index=_default_provider_index
    )
    plan_approval = st.checkbox("Pause to approve the search plan", value=False)
    st.caption(
        "fixture = bundled synthetic data, no key needed. adzuna = live data; set "
        "ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
    )
    if (
        provider == "adzuna"
        and not load_settings(jobs_provider="adzuna").adzuna_enabled
    ):
        st.warning(
            "Adzuna credentials not configured. Add ADZUNA_APP_ID and ADZUNA_APP_KEY "
            "in .env or Fly secrets, or use fixture mode."
        )
    started = st.button("Run agent", type="primary", use_container_width=True)
    if st.button("Reset", use_container_width=True):
        for key in ("app", "state", "thread", "config", "settings"):
            st.session_state.pop(key, None)
        st.rerun()

if started:
    _new_session(role, location, details, provider, plan_approval)
    st.rerun()

state = st.session_state.get("state")
if not state:
    st.info("Set a role and location, then run the agent.")
    st.stop()

interrupts = state.get("__interrupt__") or []
if interrupts:
    payload = interrupts[0].value
    kind = payload.get("type")

    if kind == "clarify":
        st.warning("The agent needs a little more information before it can search.")
        answers: list[str] = []
        for index, question in enumerate(payload.get("questions", [])):
            st.markdown(f"**{question['question']}**")
            st.caption(question.get("why", ""))
            answers.append(st.text_input("Your answer", key=f"answer-{index}"))
        if st.button("Resume with these answers", type="primary"):
            _resume(answers)
            st.rerun()

    elif kind == "plan_approval":
        st.info(
            "The agent wants to run this search. Approve it or edit the plan below."
        )
        edited = st.text_area(
            "Search plan (JSON)",
            value=json.dumps(payload.get("plan", {}), indent=2),
            height=260,
        )
        col1, col2 = st.columns(2)
        if col1.button("Approve as proposed", type="primary"):
            _resume({"approved": True})
            st.rerun()
        if col2.button("Use edited plan"):
            try:
                _resume({"plan": json.loads(edited)})
                st.rerun()
            except json.JSONDecodeError:
                st.error(
                    "That is not valid JSON. Fix it or approve the plan as proposed."
                )
    st.stop()

brief = state.get("brief")
if brief:
    st.success(f"Hiring outlook: {brief.hiring_outlook}")
    st.markdown(render_markdown(brief))
    col1, col2 = st.columns(2)
    col1.download_button(
        "Download brief.json",
        data=brief.model_dump_json(indent=2),
        file_name="brief.json",
        mime="application/json",
        use_container_width=True,
    )
    col2.download_button(
        "Download brief.md",
        data=render_markdown(brief),
        file_name="brief.md",
        mime="text/markdown",
        use_container_width=True,
    )
else:
    st.error("The run ended without a brief. Check the warnings in the console output.")
