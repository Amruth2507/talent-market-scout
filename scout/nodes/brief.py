"""write_brief, validate_brief, insufficient_data, render (spec §7.11-§7.14)."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_config, get_store

from scout import config, facts
from scout.llm import LLMError, get_client, load_prompt
from scout.memory import put_currency_pref
from scout.metrics import relevant_ids, support_n, usable_salary_count
from scout.nodes.common import dedupe, request_json, user_id
from scout.nodes.compute import below_target, failed_relevant
from scout.schemas import (BriefDraft, HiringRequest, Insight, InsightDraft, InsufficientDataResult,
                           MarketBrief, Metric, OutlookResult, Recommendations, RunNotes)

_IMPLICATION_TEMPLATES = {
    "demand": "Plan sourcing effort around this level of observed demand.",
    "employer": "Expect to compete with these employers for the same candidates.",
    "salary": "Use this to sanity-check the offer range before posting.",
    "skill": "Use this to prioritise requirements in the job description.",
    "coverage": "Treat the related figures with caution.",
}


def _metrics_table(metrics: dict[str, Metric]) -> str:
    rows = ["metric_id | kind | subject | value | unit | n | confidence"]
    rows += [f"{m.metric_id} | {m.kind} | {m.subject} | {m.value} | {m.unit} | {support_n(m)} | {m.confidence}"
             for m in metrics.values()]
    return "\n".join(rows)


# ---------------------------------------------------------------- write_brief
def write_brief(state: dict) -> dict:
    req: HiringRequest = state["request"]
    outlook: OutlookResult = state["outlook"]
    warnings = dedupe(state.get("warnings") or [])
    content = (f"Hiring request:\n{request_json(req)}\n\nMetrics:\n{_metrics_table(state['metrics'])}\n\n"
               f"Hiring outlook: label={outlook.label} rule={outlook.rule_id}\n"
               f"signals={json.dumps(outlook.signals)}\n\nWarnings:\n- " + ("\n- ".join(warnings) or "(none)"))
    try:
        draft, usage = get_client().structured("write_brief", BriefDraft,
                                               [SystemMessage(load_prompt("brief")), HumanMessage(content)])
    except LLMError as exc:
        return {"brief_draft": None, "warnings": [f"Brief writer failed; code templates used ({exc})."]}
    return {"brief_draft": draft, "usage": [usage]}


# ---------------------------------------------------------------- validate_brief
def _draft_texts(draft: BriefDraft) -> dict[str, str]:
    texts = {"summary": draft.summary, "outlook_reason": draft.outlook_reason,
             "recommended_title": draft.recommended_title}
    texts.update({f"insight:{i}": d.implication for i, d in enumerate(draft.insights)})
    return texts


def _violations(draft: BriefDraft, mids: set[str], allowed: set[str]) -> dict[str, list[str]]:
    out = {}
    for key, text in _draft_texts(draft).items():
        bad = facts.find_violations(text, mids, allowed)
        if bad:
            out[key] = bad
    return out


def _repair(draft: BriefDraft, violations: dict[str, list[str]], metrics: dict[str, Metric]) -> tuple[Optional[BriefDraft], list]:
    listing = "\n".join(f"- {k}: {', '.join(v)}" for k, v in violations.items())
    msg = (f"Your previous draft broke the writing rules. Offending words per field:\n{listing}\n\n"
           f"Rewrite the draft without digits, number words or quantity words; cite figures only as "
           f"{{metric_id}} placeholders from this list: {', '.join(metrics)}.\n\nPrevious draft:\n"
           f"{draft.model_dump_json(indent=2)}")
    try:
        fixed, usage = get_client().structured("validate_brief", BriefDraft,
                                               [SystemMessage(load_prompt("brief")), HumanMessage(msg)])
        return fixed, [usage]
    except LLMError:
        return None, []


def template_summary(req: HiringRequest, metrics: dict[str, Metric], outlook: OutlookResult) -> str:
    parts = [f"Observed demand for {req.role} in {req.location}: "
             f"{facts.render_inline(metrics['demand.relevant_count'])} across "
             f"{facts.render_inline(metrics['demand.distinct_employers'])}."]
    if "pay.median" in metrics:
        parts.append(f"Pay: {facts.render_inline(metrics['pay.median'])}.")
    parts.append(f"Hiring outlook: {outlook.label} ({outlook.confidence} confidence).")
    return " ".join(parts)


def _default_insights(metrics: dict[str, Metric], taken: set[str]) -> list[InsightDraft]:
    skills = sorted((m for k, m in metrics.items() if k.startswith("skill.")), key=lambda m: -(m.value or 0))
    order = [("demand.relevant_count", "demand"), ("demand.top_employers", "employer"),
             ("pay.median" if "pay.median" in metrics else "pay.disclosure_rate", "salary")]
    if skills:
        order.append((skills[0].metric_id, "skill"))
    return [InsightDraft(metric_ids=[mid], insight_type=t, implication=_IMPLICATION_TEMPLATES[t])
            for mid, t in order if mid in metrics and mid not in taken]


def salary_recommendation(metrics: dict[str, Metric]) -> tuple[Optional[str], str]:
    usable = usable_salary_count(metrics)
    disc = metrics.get("pay.disclosure_rate")
    disc_txt = facts.render_inline(disc) if disc else "disclosure unknown"
    pred = metrics.get("pay.predicted_median")
    pred_txt = f" {facts.render_inline(pred)} is context only and never used for the band." if pred else ""
    if usable >= config.MIN_USABLE_SALARIES and "pay.p25" in metrics and "pay.p75" in metrics:
        p25, p75 = metrics["pay.p25"], metrics["pay.p75"]
        ccy, _, per = p25.unit.partition("/")
        band = f"{ccy} {facts.fmt_int(p25.value)} - {facts.fmt_int(p75.value)} per {per or 'year'}"
        return band, (f"25th-75th percentile of {usable} usable employer-disclosed salaries; "
                      f"Adzuna-predicted salaries excluded. Disclosure: {disc_txt}.{pred_txt}")
    return None, (f"Withheld: {usable} usable employer-disclosed salaries (minimum "
                  f"{config.MIN_USABLE_SALARIES}). Disclosure: {disc_txt}.{pred_txt}")


def run_notes(state: dict) -> RunNotes:
    postings = state.get("postings") or {}
    rel = relevant_ids(postings, state.get("relevance") or {}, state.get("excluded") or {})
    failed = set(state.get("failed_extraction_ids") or [])
    extracted = [i for i in rel if i in (state.get("extractions") or {}) and i not in failed]
    return RunNotes(questions_and_answers=state.get("qa_log") or [], postings_fetched=len(postings),
                    postings_relevant=len(rel), postings_analysed=len(extracted),
                    search_rounds=state.get("query_history") or [],
                    assumptions=dedupe(state.get("assumptions") or []),
                    warnings=dedupe(state.get("warnings") or []),
                    prompt_versions=dict(config.PROMPT_VERSIONS))


def validate_brief(state: dict) -> dict:
    req: HiringRequest = state["request"]
    metrics: dict[str, Metric] = state["metrics"]
    outlook: OutlookResult = state["outlook"]
    mids = set(metrics)
    allowed = facts.allowed_digit_tokens(state.get("raw_request", ""))
    draft: Optional[BriefDraft] = state.get("brief_draft")
    warnings, usage = [], []

    # Step 1: drop insights citing unknown metrics (repeated after any repair).
    def keep_known(d: BriefDraft) -> BriefDraft:
        kept = [i for i in d.insights if all(m in mids for m in i.metric_ids)]
        if len(kept) < len(d.insights):
            warnings.append(f"Dropped {len(d.insights) - len(kept)} draft insights citing unknown metrics.")
        return d.model_copy(update={"insights": kept})

    bad: dict[str, list[str]] = {}
    if draft is not None:
        draft = keep_known(draft)
        bad = _violations(draft, mids, allowed)                # Step 2: grounding check
        if bad:
            fixed, usage = _repair(draft, bad, metrics)
            if fixed is not None:
                draft = keep_known(fixed)
                bad = _violations(draft, mids, allowed)
            if bad:
                warnings.append(f"Grounding check replaced {len(bad)} LLM text fields with code templates.")

    # Steps 3-4: resolve placeholders; facts rendered by code.
    if draft is not None:
        summary = template_summary(req, metrics, outlook) if "summary" in bad else facts.resolve(draft.summary, metrics)
        reason = outlook.reason if "outlook_reason" in bad else facts.resolve(draft.outlook_reason, metrics)
        title = (req.role or "") if "recommended_title" in bad else (draft.recommended_title.strip() or req.role or "")
        drafts = [d.model_copy(update={"implication": _IMPLICATION_TEMPLATES[d.insight_type]})
                  if f"insight:{i}" in bad else d for i, d in enumerate(draft.insights)]
        lead_ids = [m for m in draft.lead_skill_metric_ids if m in mids and m.startswith("skill.")]
    else:
        summary, reason, title, drafts, lead_ids = template_summary(req, metrics, outlook), outlook.reason, req.role or "", [], []

    if len(drafts) < 3:
        drafts += _default_insights(metrics, {d.metric_ids[0] for d in drafts})[:3 - len(drafts)]
    if not lead_ids:
        lead_ids = [m.metric_id for m in sorted((m for k, m in metrics.items() if k.startswith("skill.")),
                                                key=lambda m: -(m.value or 0))[:3]]
    insights = []
    for d in drafts:
        primary = metrics[d.metric_ids[0]]
        insights.append(Insight(fact=facts.render_fact(primary), implication=facts.resolve(d.implication, metrics),
                                metric_ids=d.metric_ids, posting_count=support_n(primary),
                                confidence=primary.confidence))

    band, band_note = salary_recommendation(metrics)                            # Step 5
    failed, n_rel = failed_relevant(state)
    partial = below_target(state) or (n_rel > 0 and failed / n_rel > config.MAX_FAILED_EXTRACTION_RATE)
    scope_note = ("Covers all disciplines for this role; pay and skill figures are blended."
                  if req.discipline_scope == "all" else None)                     # Step 6
    hiring_outlook = outlook.model_copy(update={"reason": f"{reason.strip()} {config.OUTLOOK_NOTE}".strip()})
    notes = run_notes(state)
    notes.warnings = dedupe(notes.warnings + warnings)
    brief = MarketBrief(                                                         # Step 7
        role=req.role or "", location=req.location or config.COUNTRY_NAMES.get(req.country_code or "", ""),
        currency=req.currency or "", generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        status="partial" if partial else "ok", summary=summary, insights=insights,
        recommendations=Recommendations(job_title=title, salary_band=band, salary_band_note=band_note,
                                        lead_skills=[metrics[m].subject for m in lead_ids]),
        hiring_outlook=hiring_outlook, run_notes=notes, metrics=metrics, scope_note=scope_note,
        attribution=config.ATTRIBUTION)
    return {"result": brief, "warnings": warnings, "usage": usage}


# ---------------------------------------------------------------- insufficient_data
def insufficient_data(state: dict) -> dict:
    req: Optional[HiringRequest] = state.get("request")
    role = (req.role if req else None) or state.get("raw_request", "")
    location = (req.location if req else None) or ""
    fatal = state.get("fatal_error")
    if fatal:
        status, explanation = "failed", f"The run could not complete: {fatal}"
        suggestion = ("Check ADZUNA_APP_ID / ADZUNA_APP_KEY and the model credentials, then retry."
                      if "credential" in fatal.lower() else "Retry the request.")
    elif state.get("intake_decision") == "needs_input":
        status = "needs_input"
        missing = "the role's discipline" if req and req.location else "a searchable location"
        explanation = (f"The request is missing {missing}, so no search was run. No figures were produced.")
        suggestion = "Restate the request naming the discipline and location, e.g. '<discipline> <role>, <city or region>'."
    else:
        status = "insufficient_data"
        tried = [q for q in state.get("query_history") or [] if q.outcome in ("ok", "empty", "failed")]
        fetched = len(state.get("postings") or {})
        explanation = (f"{len(tried)} searches returned {fetched} postings, but none were verified as relevant "
                       f"to '{role}' in '{location}'. No pay, employer or outlook figures are reported.")
        suggestion = (f"Try a more common title for '{role}', or a wider area than '{location}' "
                      "(e.g. the surrounding region or the whole country).")
    result = InsufficientDataResult(role=role, location=location, status=status, explanation=explanation,
                                    searches_tried=state.get("query_history") or [],
                                    suggested_revision=suggestion, run_notes=run_notes(state))
    return {"result": result}


# ---------------------------------------------------------------- render
def render(state: dict) -> dict:
    """Finalise the run: status + persist a stated currency preference.

    File writing (brief.json / brief.md / questions.json / evidence.json) is done by
    ``scout.render.write_artifacts`` in the CLI/UI, from this same validated result object.
    """
    stated = state.get("stated_currency")
    if stated:
        try:
            put_currency_pref(get_store(), user_id(get_config()), stated)
        except RuntimeError:
            pass
    result = state.get("result")
    return {"status": result.status if result is not None else "failed"}
