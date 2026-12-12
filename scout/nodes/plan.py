"""plan_search and approve_plan (spec §7.3, §7.4).

The model chooses ``search_jobs`` arguments via ``bind_tools``; SearchPlan is built in code from
those arguments. Round-0 rules are enforced later by validation in execute_tools.
"""
from __future__ import annotations

import uuid
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from scout import config
from scout.jobs import search_jobs
from scout.llm import LLMError, get_client, load_prompt
from scout.nodes.common import base_window, dedupe, max_window, request_json
from scout.schemas import QA, HiringRequest, SearchPlan
from langgraph.types import interrupt

_APPROVALS = {"", "y", "yes", "ok", "okay", "approve", "approved", "go", "proceed", "true"}


def default_where(req: HiringRequest) -> str:
    if req.location_scope in ("country", "remote", "unknown"):
        return ""                      # the country is in the API path; no 'where' = whole country
    return req.location or ""


def search_rules(req: HiringRequest, round_index: int) -> str:
    if round_index == 0:
        return (f"Round 0. Use search_mode='title_only', sort_by='date', max_days_old={base_window(req)}, "
                f"country='{req.country_code}', where='{default_where(req)}'.")
    return (f"Broadening round {round_index}. Window limit: max_days_old <= {max_window(req, round_index)}. "
            + ("search_mode 'keywords' is allowed." if round_index >= 2 else "search_mode must be 'title_only'.")
            + f" country='{req.country_code}', where='{default_where(req)}'.")


def normalise_ai(msg: AIMessage, max_calls: int) -> AIMessage:
    """Text-only content + at most ``max_calls`` tool calls, each with an id.

    Rebuilding the message keeps tool_use blocks and tool_calls in sync, so a repair pass that
    replays history never references a call without a ToolMessage.
    """
    text = msg.content if isinstance(msg.content, str) else " ".join(
        b.get("text", "") for b in msg.content if isinstance(b, dict) and b.get("type") == "text")
    calls = [{"name": tc["name"], "args": dict(tc.get("args") or {}),
              "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}", "type": "tool_call"}
             for tc in (msg.tool_calls or [])[:max_calls]]
    return AIMessage(content=text.strip(), tool_calls=calls, id=msg.id or f"ai_{uuid.uuid4().hex}",
                     usage_metadata=msg.usage_metadata)


def plan_from_calls(req: HiringRequest, ai: AIMessage) -> SearchPlan:
    calls = [tc for tc in ai.tool_calls if tc["name"] == "search_jobs"]
    titles = dedupe(str(tc["args"].get("what", "")).strip() for tc in calls)[:5] or [req.role or ""]
    window = next((int(tc["args"]["max_days_old"]) for tc in calls
                   if str(tc["args"].get("max_days_old", "")).isdigit()), base_window(req))
    return SearchPlan(title_variants=titles, location=req.location or default_where(req),
                      country_code=req.country_code or "", date_window_days=window,
                      target_postings=config.TARGET_POSTINGS,
                      rationale=(ai.content if isinstance(ai.content, str) else "") or "Model-chosen title variants.")


def default_call(req: HiringRequest, what: str, max_days_old: int, search_mode: str = "title_only") -> dict:
    return {"name": "search_jobs", "id": f"call_default_{uuid.uuid4().hex[:10]}", "type": "tool_call",
            "args": {"what": what, "where": default_where(req), "country": req.country_code,
                     "max_days_old": max_days_old, "search_mode": search_mode, "sort_by": "date"}}


def current_round_messages(history: list[BaseMessage]) -> list[BaseMessage]:
    """The last AIMessage with tool calls plus its ToolMessages: a valid, minimal replay for repair."""
    idx = next((i for i in range(len(history) - 1, -1, -1)
                if isinstance(history[i], AIMessage) and history[i].tool_calls), None)
    return list(history[idx:]) if idx is not None else []


def plan_search(state: dict) -> dict:
    req: HiringRequest = state["request"]
    round_index = state.get("round_index", 0)
    invalid = state.get("invalid_tool_calls") or []
    repair = bool(invalid)
    prompt = "plan" if round_index == 0 else "broaden"
    messages: list[BaseMessage] = [
        SystemMessage(load_prompt(prompt)),
        HumanMessage(f"Hiring request:\n{request_json(req)}\n\n{search_rules(req, round_index)}"),
    ]
    if repair:
        messages += current_round_messages(state.get("messages") or [])
        messages.append(HumanMessage("These search_jobs calls were rejected:\n- " + "\n- ".join(invalid)
                                     + f"\nRe-issue only valid calls. {search_rules(req, round_index)}"))
    update: dict[str, Any] = {"invalid_tool_calls": []}
    if repair:
        update["tool_repair_count"] = state.get("tool_repair_count", 0) + 1
    try:
        raw, usage = get_client().with_tools("plan_search", [search_jobs], messages)
        update["usage"] = [usage]
    except LLMError as exc:
        if repair:   # keep going with the calls that were valid
            update["warnings"] = [f"Tool-call repair failed: {exc}"]
            update["messages"] = [AIMessage(content="", id=f"ai_{uuid.uuid4().hex}")]
            return update
        return {"fatal_error": f"Search planning failed: {exc}", "errors": [str(exc)]}

    cap = config.MAX_PLAN_CALLS if round_index == 0 else config.MAX_BROADEN_CALLS
    ai = normalise_ai(raw, cap)
    if not ai.tool_calls and not repair and round_index == 0:
        ai = AIMessage(content=ai.content, id=ai.id,
                       tool_calls=[default_call(req, req.role or "", base_window(req))])
        update["warnings"] = ["Planner made no tool call; ran the default round-0 search for the requested title."]
    update["messages"] = [ai]
    if round_index == 0 and ai.tool_calls:
        new_plan = plan_from_calls(req, ai)
        old: SearchPlan | None = state.get("plan")
        if repair and old is not None:   # keep the titles of calls that were already valid
            new_plan = old.model_copy(update={"title_variants": dedupe(old.title_variants + new_plan.title_variants)[:5]})
        update["plan"] = new_plan
        update["round_index"] = 0
    return update


# ---------------------------------------------------------------- approve_plan (HITL #2)
def _parse_edit(edit: Any) -> dict:
    if edit is None or edit is True:
        return {}
    if isinstance(edit, str):
        s = edit.strip()
        if s.lower() in _APPROVALS:
            return {}
        return {"title_variants": [t.strip() for t in s.split(",") if t.strip()]}
    if isinstance(edit, dict):
        return edit
    return {}


def approve_plan(state: dict) -> dict:
    plan: SearchPlan = state["plan"]
    req: HiringRequest = state["request"]
    edit = interrupt({"type": "approve_plan", "plan": plan.model_dump()})
    changes = _parse_edit(edit)
    warnings: list[str] = []

    titles = changes.get("title_variants", plan.title_variants)
    if isinstance(titles, str):
        titles = [t.strip() for t in titles.split(",")]
    titles = dedupe(str(t).strip() for t in titles)[:5] or plan.title_variants
    window = plan.date_window_days
    if "date_window_days" in changes:
        try:
            window = max(1, min(int(changes["date_window_days"]), config.WIDE_WINDOW_DAYS))
            req = req.model_copy(update={"date_window_days": window})   # the user fixed the window
        except (TypeError, ValueError):
            warnings.append("Ignored invalid date_window_days edit.")
    for key in ("location", "country_code"):
        if key in changes and str(changes[key]).strip().lower() != str(getattr(plan, key)).strip().lower():
            warnings.append(f"Plan edit to '{key}' ignored: geography must match the request "
                            f"({plan.location}, {plan.country_code}). Restate the request to change it.")
    new_plan = plan.model_copy(update={"title_variants": titles, "date_window_days": window})

    # Rewrite the pending tool calls (same message id -> add_messages replaces it).
    last_ai = next((m for m in reversed(state.get("messages") or []) if isinstance(m, AIMessage)), None)
    where = default_where(req)
    calls = [{"name": "search_jobs", "id": f"call_plan_{i}_{uuid.uuid4().hex[:8]}", "type": "tool_call",
              "args": {"what": t, "where": where, "country": req.country_code, "max_days_old": window,
                       "search_mode": "title_only", "sort_by": "date"}} for i, t in enumerate(titles)]
    ai = AIMessage(content="Plan approved by user." if not changes else "Plan edited by user.",
                   tool_calls=calls, id=last_ai.id if last_ai else f"ai_{uuid.uuid4().hex}")
    answer = "approved" if not changes else f"edited: {changes}"
    return {"plan": new_plan, "plan_approved": True, "request": req, "messages": [ai],
            "qa_log": [QA(question="Approve or edit the search plan", answer=answer,
                          round=state.get("clarification_count", 0), kind="plan_edit")],
            "warnings": warnings}
