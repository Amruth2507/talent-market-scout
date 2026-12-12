"""Human-in-the-loop pauses (spec §7.2, §7.2b).

Both nodes are side-effect free: no LLM calls, no API calls, no file writes. On resume LangGraph
re-runs the node from the top and ``interrupt`` returns the resume value.
"""
from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.schemas import QA


def pair(questions: list[str], answers: Any) -> list[tuple[str, str]]:
    """Align answers to questions. A single string answers the first question; missing -> ''."""
    if isinstance(answers, str) or answers is None:
        answers = [answers or ""]
    answers = [str(a if a is not None else "").strip() for a in answers]
    answers += [""] * (len(questions) - len(answers))
    return list(zip(questions, answers))


def clarify(state: dict) -> dict:
    questions = state.get("pending_questions") or []
    answers = interrupt({"type": "clarify", "questions": questions})
    r = state.get("clarification_count", 0) + 1
    qa = [QA(question=q, answer=a, round=r) for q, a in pair(questions, answers)]
    return {"qa_log": qa, "clarification_count": r, "pending_questions": []}


def confirm_interpretation(state: dict) -> dict:
    message = state.get("confirm_prompt") or ""
    reply = interrupt({"type": "confirm", "message": message})
    reply = reply[0] if isinstance(reply, list) and reply else reply
    return {"qa_log": [QA(question=message, answer=str(reply or "").strip(),
                          round=state.get("clarification_count", 0), kind="confirm")]}
