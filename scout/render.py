"""Result -> brief.json / brief.md / questions.json / evidence.json (spec §7.14, R8).

Every artifact is derived from the same validated Pydantic object.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional

from scout import config, facts
from scout.nodes.common import dedupe
from scout.redact import redact
from scout.schemas import QA, InsufficientDataResult, MarketBrief, QueryRecord, UsageRecord

Result = MarketBrief | InsufficientDataResult


def to_json(result: Result) -> str:
    return result.model_dump_json(indent=2)


def evidence(result: Result) -> dict:
    """Everything needed to recompute each number, record by record."""
    if isinstance(result, InsufficientDataResult):
        return {"status": result.status, "metrics": {}, "searches": [q.model_dump() for q in result.searches_tried],
                "attribution": config.ATTRIBUTION}
    return {
        "role": result.role, "location": result.location, "currency": result.currency,
        "generated_at": result.generated_at, "attribution": result.attribution,
        "metrics": {mid: {"subject": m.subject, "kind": m.kind, "value": m.value, "unit": m.unit,
                          "numerator": m.numerator, "denominator": m.denominator, "method": m.method,
                          "confidence": m.confidence, "excluded": m.excluded,
                          "supporting": [r.model_dump() for r in m.supporting]}
                    for mid, m in result.metrics.items()},
        "outlook": result.hiring_outlook.model_dump(),
        "searches": [q.model_dump() for q in result.run_notes.search_rounds],
    }


def _searches_table(rounds: Iterable[QueryRecord]) -> list[str]:
    rows = ["| Round | Title / keywords | Where | Mode | Days | Returned | Adzuna count | Outcome |",
            "|---|---|---|---|---|---|---|---|"]
    rows += [f"| {q.round} | {q.what} | {q.where} | {q.search_mode} | {q.max_days_old} | {q.results_returned} "
             f"| {q.provider_total} | {q.outcome}{' (' + q.error + ')' if q.error else ''} |" for q in rounds]
    return rows


def _notes_md(notes) -> list[str]:
    out = ["## Run notes", "",
           f"- Postings fetched: {notes.postings_fetched}; relevant: {notes.postings_relevant}; "
           f"analysed for skills: {notes.postings_analysed}"]
    if notes.questions_and_answers:
        out += ["", "**Questions and answers**", ""]
        out += [f"- ({q.kind}, round {q.round}) {q.question} -> *{q.answer or '(no answer)'}*"
                for q in notes.questions_and_answers]
    if notes.assumptions:
        out += ["", "**Assumptions**", ""] + [f"- {a}" for a in dedupe(notes.assumptions)]
    if notes.warnings:
        out += ["", "**Warnings**", ""] + [f"- {w}" for w in dedupe(notes.warnings)]
    out += ["", "**Searches**", ""] + _searches_table(notes.search_rounds)
    out += ["", "Prompt versions: " + ", ".join(f"{k}={v}" for k, v in notes.prompt_versions.items())]
    return out


def to_markdown(result: Result) -> str:
    if isinstance(result, InsufficientDataResult):
        lines = [f"# Talent market brief: {result.role} - {result.location}", "",
                 f"**Status:** {result.status}", "", result.explanation, ""]
        if result.suggested_revision:
            lines += [f"**Suggested revision:** {result.suggested_revision}", ""]
        lines += _notes_md(result.run_notes) + ["", f"_{config.ATTRIBUTION}_", ""]
        return "\n".join(lines)

    b = result
    lines = []
    if b.scope_note:
        lines += [f"> **Scope:** {b.scope_note}", ""]
    lines += [f"# Talent market brief: {b.role} - {b.location}", "",
              f"*Generated {b.generated_at}; status: {b.status}; currency: {b.currency}*", "",
              "## Summary", "", b.summary, "", "## Key insights", ""]
    for i, ins in enumerate(b.insights, 1):
        lines += [f"{i}. **{ins.fact}**  ", f"   {ins.implication}  ",
                  f"   _Confidence: {ins.confidence}; based on {ins.posting_count} postings; "
                  f"metrics: {', '.join(ins.metric_ids)}_", ""]
    r = b.recommendations
    lines += ["## Recommendations", "", f"- **Job title:** {r.job_title}",
              f"- **Salary band:** {r.salary_band or 'withheld'} - {r.salary_band_note}",
              f"- **Lead skills:** {', '.join(r.lead_skills) or 'none identified'}", "",
              "## Hiring outlook", "", f"**{b.hiring_outlook.label}** "
              f"(rule {b.hiring_outlook.rule_id}, confidence {b.hiring_outlook.confidence})", "",
              b.hiring_outlook.reason, "", "## Metrics", "",
              "| Metric | Value | Basis | Confidence |", "|---|---|---|---|"]
    for mid, m in b.metrics.items():
        lines.append(f"| `{mid}` | {facts.render_inline(m)} | {m.method} | {m.confidence} |")
    lines += [""] + _notes_md(b.run_notes) + ["", f"_{b.attribution}_", ""]
    return "\n".join(lines)


def write_artifacts(result: Result, out_dir: str | Path, qa_log: Optional[list[QA]] = None,
                    usage: Optional[list[UsageRecord]] = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    qa = qa_log if qa_log is not None else result.run_notes.questions_and_answers
    files = {"brief.json": to_json(result), "brief.md": to_markdown(result),
             "questions.json": json.dumps([q.model_dump() for q in qa], indent=2),
             "evidence.json": json.dumps(evidence(result), indent=2, default=str)}
    if usage is not None:
        files["usage.json"] = json.dumps(usage_summary(usage), indent=2)
    for name, text in files.items():   # artifacts get published: never let a credential through
        (out / name).write_text(redact(text), encoding="utf-8")
    return out


def usage_summary(usage: list[UsageRecord]) -> dict:
    llm = [u for u in usage if u.kind == "llm"]
    api = [u for u in usage if u.kind == "api"]
    costs = [u.est_cost_usd for u in llm if u.est_cost_usd is not None]
    by_node: dict[str, dict] = {}
    for u in usage:
        n = by_node.setdefault(u.node, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0})
        n["calls"] += u.calls
        n["input_tokens"] += u.input_tokens
        n["output_tokens"] += u.output_tokens
        n["seconds"] = round(n["seconds"] + u.seconds, 3)
    return {"llm_calls": sum(u.calls for u in llm), "llm_input_tokens": sum(u.input_tokens for u in llm),
            "llm_output_tokens": sum(u.output_tokens for u in llm),
            "est_cost_usd": round(sum(costs), 4) if costs else None,
            "api_network_calls": sum(u.calls for u in api), "by_node": by_node,
            "records": [u.model_dump() for u in usage]}
