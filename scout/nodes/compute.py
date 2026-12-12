"""compute_metrics and score_outlook nodes (spec §7.10 -> §8, §9)."""
from __future__ import annotations

from datetime import datetime, timezone

from scout import config, metrics as M
from scout.nodes.search import broaden_possible
from scout.outlook import OutlookInputs, score
from scout.schemas import HiringRequest, QueryRecord


def confirm_used(state: dict) -> bool:
    return any(q.kind == "confirm" for q in state.get("qa_log") or [])


def failed_relevant(state: dict) -> tuple[int, int]:
    rel = M.relevant_ids(state.get("postings") or {}, state.get("relevance") or {}, state.get("excluded") or {})
    failed = set(state.get("failed_extraction_ids") or [])
    return sum(1 for i in rel if i in failed), len(rel)


def below_target(state: dict) -> bool:
    _, n = failed_relevant(state)
    return n < config.TARGET_POSTINGS


def confidence_context(state: dict) -> M.ConfidenceContext:
    req: HiringRequest = state["request"]
    failed, n = failed_relevant(state)
    return M.ConfidenceContext(
        defaults_or_confirm=bool(state.get("defaults_applied")) or confirm_used(state),
        below_target=n < config.TARGET_POSTINGS,
        failed_extraction_high=bool(n) and failed / n > config.MAX_FAILED_EXTRACTION_RATE,
        relevance_uncertain=M.is_relevance_uncertain(state.get("postings") or {}, state.get("relevance") or {},
                                                     state.get("excluded") or {}),
        scope_all=req.discipline_scope == "all")


def compute_metrics(state: dict) -> dict:
    req: HiringRequest = state["request"]
    ctx = confidence_context(state)
    metrics = M.compute_all(state.get("postings") or {}, state.get("relevance") or {},
                            state.get("extractions") or {}, req, state.get("query_history") or [],
                            datetime.now(timezone.utc), excluded=state.get("excluded") or {},
                            failed_extraction_ids=state.get("failed_extraction_ids") or [], ctx=ctx)
    warnings = []
    if ctx.relevance_uncertain:
        warnings.append("Under half of screened postings matched the role; demand figures are uncertain.")
    if ctx.below_target:
        n = int(metrics["demand.relevant_count"].value or 0)
        warnings.append(f"Only {n} relevant postings found (target {config.TARGET_POSTINGS}) after all "
                        "allowed broadening; consider widening the geography (e.g. the wider region or country).")
    if ctx.failed_extraction_high:
        warnings.append("More than 10% of relevant postings failed skill extraction; skill figures are incomplete.")
    if ctx.scope_all:
        warnings.append("All disciplines included: pay and skill figures blend different disciplines.")
    if (req.country_code or "") not in config.SALARY_BOUNDS:
        warnings.append(f"No plausible-salary bounds configured for '{req.country_code}'; implausible values "
                        "are not filtered.")
    pay = metrics.get("pay.usable_rate")
    if pay and any(r.values.get("excerpt_period_flag") for r in pay.supporting):
        warnings.append("Some usable salaries come from ads whose text mentions hourly/daily/monthly pay; "
                        "Adzuna figures are annual and were kept without conversion (flagged in evidence).")
    if "currency_mismatch" in (pay.excluded.values() if pay else []):
        warnings.append(f"Requested currency {req.currency} differs from the posting currency; salaries "
                        "were excluded rather than converted.")
    return {"metrics": metrics, "warnings": warnings}


def coverage_adequate(state: dict, relevant: int, screened: int) -> bool:
    history: list[QueryRecord] = state.get("query_history") or []
    executed = [q for q in history if q.outcome in ("ok", "empty", "failed")]
    round0_ok = any(q.round == 0 and q.outcome in ("ok", "empty") for q in history)
    no_api_failures = not state.get("fatal_error") and all(q.error is None for q in executed)
    all_available = bool(executed) and all(q.results_returned >= q.provider_total
                                           for q in executed if q.outcome in ("ok", "empty"))
    enough_screened = screened >= config.MIN_CLASSIFIED_FOR_COVERAGE or all_available
    broadened = relevant >= config.TARGET_POSTINGS or not broaden_possible(state)
    return round0_ok and no_api_failures and enough_screened and broadened


def score_outlook(state: dict) -> dict:
    req: HiringRequest = state["request"]
    metrics = state["metrics"]
    relevant = int(metrics["demand.relevant_count"].value or 0)
    screened = int(metrics["demand.screened"].value or 0)
    distinct = int(metrics["demand.distinct_employers"].value or 0)
    share_m = metrics.get("demand.top_employer_share")
    top_share = (share_m.numerator / share_m.denominator) if share_m and share_m.denominator else None

    rel_ids = set(M.relevant_ids(state.get("postings") or {}, state.get("relevance") or {}, state.get("excluded") or {}))
    failed = set(state.get("failed_extraction_ids") or [])
    analysed = [e for pid, e in (state.get("extractions") or {}).items() if pid in rel_ids and pid not in failed]
    senior_share = (sum(1 for e in analysed if e.seniority_signal in ("senior", "lead")) / len(analysed)
                    if analysed else 0.0)
    inp = OutlookInputs(
        relevant=relevant, distinct_employers=distinct, top_employer_share=top_share,
        role_specificity=req.role_specificity, senior_signal_share=round(senior_share, 3),
        coverage_adequate=coverage_adequate(state, relevant, screened),
        relevance_ok=not M.is_relevance_uncertain(state.get("postings") or {}, state.get("relevance") or {},
                                                  state.get("excluded") or {}),
        seniority=req.seniority,
        extra_downgrade=confirm_used(state) or bool(state.get("defaults_applied")) or req.discipline_scope == "all")
    result = score(inp)
    if result is None:          # O0: unreachable when routing is correct; kept as a guard
        return {"errors": ["Outlook requested with zero relevant postings."]}
    return {"outlook": result}
