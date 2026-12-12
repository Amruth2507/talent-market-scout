"""intake node (spec §7.1): interpret the request and decide clear / clarify / confirm / needs_input.

The LLM interprets; this module applies the deterministic backstop, the clarification budget,
country/currency rules and the neutral confirmation template. It never invents a discipline.
"""
from __future__ import annotations

import re
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_config, get_store

from scout import config
from scout.llm import LLMError, get_client, load_prompt
from scout.memory import get_currency_pref
from scout.nodes.common import user_id
from scout.schemas import QA, HiringRequest, IntakeResult

_ALL_REPLIES = {"all", "all disciplines", "all of them", "any", "any discipline", "everything", "include all"}
_REFUSALS = {"", "no", "n", "none", "nope", "cancel", "stop", "skip", "n/a", "na", "-"}


# ---------------------------------------------------------------- deterministic backstop
def core_title(role: Optional[str]) -> str:
    """Role with seniority/modifier words removed: 'Senior Engineer' -> 'engineer'."""
    s = re.sub(r"[^\w\s/+#.-]", " ", (role or "").lower())
    s = re.sub(r"\bhead of\b", " ", s)
    singles = {w for w in config.MODIFIER_WORDS if " " not in w}
    return " ".join(t for t in s.split() if t not in singles)


def generic_base(role: Optional[str]) -> Optional[str]:
    """The generic title if the role is just one (e.g. 'engineer'), else None."""
    core = core_title(role)
    return core if core in config.GENERIC_TITLES else None


def discipline_examples(base: Optional[str]) -> list[str]:
    return sorted(config.DISCIPLINE_EXAMPLES.get(base or "", ()), key=str.lower)


def role_question(base: Optional[str]) -> str:
    examples = discipline_examples(base)
    noun = f"{base} discipline" if base else "role or discipline"
    return (f"Which {noun} do you mean? For example: {', '.join(examples)}." if examples
            else f"Which {noun} do you mean?")


def location_question(req: HiringRequest) -> str:
    if req.location and req.country_code:
        return f"Should I focus on a specific city in {req.location}, or search the whole of {req.location}?"
    return "Which city (or country) should I search?"


def where_phrase(req: HiringRequest) -> str:
    if req.location_scope == "region":
        return f"statewide {req.location}" if req.country_code == "us" else f"all of {req.location}"
    if req.location_scope in ("country", "remote"):
        return f"across {config.COUNTRY_NAMES.get(req.country_code or '', req.location or 'the country')}"
    return req.location or "the stated location"


def confirm_prompt(req: HiringRequest, base: Optional[str]) -> str:
    examples = ", ".join(discipline_examples(base))
    noun = base or "role"
    eg = f" (for example {examples})" if examples else ""
    return (f"I'll search {where_phrase(req)}. Please name the {noun} discipline{eg}, "
            f"or reply 'all' to include all {noun} roles.")


def _finalise(req: HiringRequest, pref: Optional[str]) -> tuple[HiringRequest, Optional[str], list[str]]:
    """Enforce country/currency/window rules. Returns (request, stated_currency, warnings)."""
    warnings: list[str] = []
    cc = (req.country_code or "").strip().lower() or None
    if cc and cc not in config.COUNTRY_CURRENCY:
        warnings.append(f"Country code '{cc}' is not supported by Adzuna.")
        cc = None
    stated = (req.currency or "").strip().upper() or None
    if stated and not re.fullmatch(r"[A-Z]{3}", stated):
        stated = None
    currency = stated or pref or (config.COUNTRY_CURRENCY.get(cc) if cc else None)
    window = req.date_window_days
    if window is not None and window <= 0:
        window = None
    if window and window > config.WIDE_WINDOW_DAYS:
        warnings.append(f"Requested window of {window} days capped at {config.WIDE_WINDOW_DAYS} days.")
        window = config.WIDE_WINDOW_DAYS
    return req.model_copy(update={"country_code": cc, "currency": currency, "date_window_days": window,
                                  "discipline_scope": "specific"}), stated, warnings


def default_assumptions(req: HiringRequest, pref: Optional[str], stated: Optional[str]) -> list[str]:
    out = []
    if req.seniority == "any":
        out.append("Seniority not specified: all levels included.")
    if req.work_mode == "any":
        out.append("Work mode not specified: onsite, hybrid and remote included.")
    local = config.COUNTRY_CURRENCY.get(req.country_code or "")
    src = "stated by the user" if stated else "stored preference" if pref and req.currency == pref else "local currency"
    out.append(f"Currency: {req.currency} ({src}).")
    if local and req.currency and req.currency != local:
        out.append(f"Postings are in {local}; no currency conversion is applied, so salaries in {local} "
                   f"cannot be used for a {req.currency} band.")
    if not req.date_window_days:
        out.append(f"Date window not specified: last {config.BASE_WINDOW_DAYS} days "
                   f"(widened to {config.WIDE_WINDOW_DAYS} only if too few postings).")
    return out


def _qa_block(qa: list[QA]) -> str:
    if not qa:
        return "(none)"
    return "\n".join(f"- [{q.kind}, round {q.round}] Q: {q.question}\n  A: {q.answer}" for q in qa)


# ---------------------------------------------------------------- node
def intake(state: dict) -> dict:
    qa: list[QA] = state.get("qa_log") or []
    count = state.get("clarification_count", 0)
    try:                       # outside a graph run (e.g. evals) there is no store/config
        store, uid = get_store(), user_id(get_config())
    except RuntimeError:
        store, uid = None, None
    pref = get_currency_pref(store, uid)
    last = qa[-1] if qa else None
    confirm_reply = last.answer.strip() if last and last.kind == "confirm" else None

    # --- Confirmation reply (spec §7.2b) ---
    if confirm_reply is not None:
        low = confirm_reply.lower().strip(" .!'\"")
        prev: HiringRequest = state["request"]
        if low in _REFUSALS:
            return {"intake_decision": "needs_input", "status": "needs_input"}
        if low in _ALL_REPLIES:
            req = prev.model_copy(update={"discipline_scope": "all"})
            return {"request": req, "intake_decision": "clear", "confirm_prompt": None,
                    "assumptions": ["User confirmed all disciplines."]
                                   + default_assumptions(req, pref, state.get("stated_currency"))}

    # --- LLM interpretation ---
    messages = [SystemMessage(load_prompt("intake")),
                HumanMessage(f"Request: {state['raw_request']}\n\nPrior questions and answers:\n{_qa_block(qa)}")]
    try:
        result, usage = get_client().structured("intake", IntakeResult, messages)
    except LLMError as exc:
        return {"intake_decision": "needs_input", "fatal_error": f"Intake failed: {exc}",
                "errors": [str(exc)], "status": "failed"}

    req, stated, warns = _finalise(result.request, pref)
    base = generic_base(req.role)
    forced = base is not None and not result.role_ambiguous
    role_amb = result.role_ambiguous or base is not None or not req.role
    loc_amb = result.location_ambiguous or not req.location or not req.country_code

    # A discipline given at the confirmation pause is the user's own answer: never loop on it.
    if confirm_reply is not None and role_amb:
        base_title = base or core_title(req.role) or "role"
        req = req.model_copy(update={"role": f"{confirm_reply.strip().title()} {base_title.title()}"})
        role_amb = False

    update: dict = {"request": req, "stated_currency": stated, "usage": [usage], "warnings": warns}

    if not role_amb and not loc_amb:
        update.update(intake_decision="clear", confirm_prompt=None,
                      assumptions=default_assumptions(req, pref, stated))
        return update

    if count < config.MAX_CLARIFY_ROUNDS:
        questions = [q for q in result.questions if q.strip()]
        if forced or (role_amb and not questions):
            questions.insert(0, role_question(base))
        if loc_amb and not questions:
            questions.append(location_question(req))
        update.update(intake_decision="clarify", pending_questions=questions[:3])
        return update

    # --- Clarification budget spent (spec §7.1) ---
    assumptions: list[str] = []
    if loc_amb:
        if not req.location or not req.country_code:
            update.update(intake_decision="needs_input", status="needs_input",
                          errors=["No searchable location (city/region with a known country) was given."])
            return update
        assumptions.append(f"Location: searching {where_phrase(req)} (no narrower location was given "
                           f"after {config.MAX_CLARIFY_ROUNDS} clarification rounds).")
        update["defaults_applied"] = True
    if role_amb:
        update.update(intake_decision="confirm", confirm_prompt=confirm_prompt(req, base),
                      assumptions=assumptions)
        return update
    update.update(intake_decision="clear", confirm_prompt=None,
                  assumptions=assumptions + default_assumptions(req, pref, stated))
    return update
