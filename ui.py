"""Minimal Streamlit UI that handles every interrupt type (spec §17).

Run locally:  streamlit run ui.py          (settings come from .env)
Streamlit Community Cloud: put the same keys in the app's Secrets (see .streamlit/secrets.toml.example).
Set APP_PASSWORD to require a password before anything that spends API credit can run.
The compiled graph lives in st.cache_resource, so MemorySaver keeps paused threads across reruns.
"""
from __future__ import annotations

import hmac
import json
import os
import uuid

import streamlit as st


def _export_secrets() -> None:
    """Copy top-level Streamlit secrets into the environment BEFORE scout.config is imported.

    scout.config reads os.environ at import time; real environment variables still win.
    Locally there is usually no secrets file, and .env is used instead.
    """
    try:
        items = dict(st.secrets)
    except Exception:  # no secrets.toml: local run with .env
        return
    for key, value in items.items():
        if isinstance(value, (str, int, float, bool)):
            os.environ.setdefault(key, str(value))


_export_secrets()

from langgraph.types import Command  # noqa: E402

from scout.graph import build_graph, run_config  # noqa: E402
from scout.redact import redact  # noqa: E402
from scout.render import to_json, to_markdown  # noqa: E402


@st.cache_resource
def get_graph():
    return build_graph()


def advance(value) -> None:
    graph = get_graph()
    cfg = run_config(st.session_state.thread_id, st.session_state.user_id)
    with st.spinner("Working... (a full run takes about a minute)"):
        try:
            st.session_state.out = graph.invoke(value, cfg)
        except Exception as exc:  # show a readable, redacted error instead of a stack trace
            st.session_state.out = None
            st.error(f"The run failed: {redact(exc)}")


def require_password() -> None:
    """Stop rendering until the visitor enters APP_PASSWORD (no-op when it is not set)."""
    expected = os.getenv("APP_PASSWORD", "")
    if not expected or st.session_state.get("authed"):
        return
    with st.form("login"):
        pwd = st.text_input("Password", type="password")
        if st.form_submit_button("Enter"):
            if hmac.compare_digest(pwd.encode(), expected.encode()):
                st.session_state.authed = True
                st.rerun()
            st.error("Wrong password.")
    st.stop()


st.set_page_config(page_title="Talent Market Scout", layout="wide")
st.title("Talent Market Scout")
require_password()
st.session_state.setdefault("user_id", f"ui-{uuid.uuid4().hex[:12]}")  # per browser session

with st.form("request"):
    text = st.text_input("Hiring request", placeholder="Data Analyst, Bangalore")
    if st.form_submit_button("Run") and text.strip():
        st.session_state.thread_id = uuid.uuid4().hex
        advance({"raw_request": text.strip()})

out = st.session_state.get("out")
if out and "__interrupt__" in out:
    payload = out["__interrupt__"][0].value
    with st.form("interrupt"):
        if payload["type"] == "clarify":
            st.subheader("A few questions")
            answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(payload["questions"])]
            resume = answers
        elif payload["type"] == "confirm":
            st.subheader("Please confirm")
            resume = st.text_input(payload["message"], key="confirm")
        else:
            st.subheader("Approve or edit the search plan")
            st.json(payload["plan"])
            titles = st.text_input("Title variants (comma-separated)", ", ".join(payload["plan"]["title_variants"]))
            resume = {"title_variants": [t.strip() for t in titles.split(",") if t.strip()]}
        if st.form_submit_button("Continue"):
            advance(Command(resume=resume))
            st.rerun()
elif out and out.get("result") is not None:
    result = out["result"]
    st.markdown(to_markdown(result))
    st.download_button("Download brief.json", to_json(result), file_name="brief.json", mime="application/json")
    st.download_button("Download questions.json",
                       json.dumps([q.model_dump() for q in out.get("qa_log") or []], indent=2),
                       file_name="questions.json", mime="application/json")
