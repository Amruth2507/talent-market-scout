"""Pure metric computations (spec §8) and code-assigned confidence (spec §10).

Python computes every number here; the LLM only ever references metric IDs.
Share values are stored as percentages (0-100) with exact numerator/denominator alongside.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Optional

from scout import config
from scout.normalize import norm_company
from scout.schemas import (Extraction, HiringRequest, Metric, Posting, QueryRecord,
                           RelevanceVerdict, SupportingRecord)
from scout.skills import canonical, slug

_LEVELS = ("Low", "Medium", "High")


@dataclass(frozen=True)
class ConfidenceContext:
    """Run-level conditions that downgrade confidence (spec §10)."""
    defaults_or_confirm: bool = False      # fallback defaults applied or confirmation pause used
    below_target: bool = False             # search ended below target after all broadenings
    failed_extraction_high: bool = False   # > 10% of relevant postings failed extraction
    relevance_uncertain: bool = False      # round-0 relevance rate below MIN_RELEVANCE_RATE
    scope_all: bool = False                # discipline_scope == "all" (blended figures)


def assign_confidence(n: int, *, kind: str, ctx: ConfidenceContext, is_skill: bool = False,
                      is_pay: bool = False, usable_rate: Optional[float] = None) -> str:
    if kind == "estimate":
        return "Low"
    level = 2 if n >= config.CONF_HIGH else 1 if n >= config.CONF_MEDIUM else 0
    downgrades = sum([
        is_skill,
        is_pay and usable_rate is not None and usable_rate < config.LOW_USABLE_RATE,
        ctx.defaults_or_confirm,
        ctx.below_target,
        ctx.failed_extraction_high,
        ctx.relevance_uncertain,
        (is_skill or is_pay) and ctx.scope_all,
    ])
    return _LEVELS[max(0, level - downgrades)]


def downgrade(level: str, steps: int = 1) -> str:
    return _LEVELS[max(0, _LEVELS.index(level) - steps)]


# ---------------------------------------------------------------- helpers
def percentile(sorted_values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy 'linear' / type 7)."""
    if not sorted_values:
        raise ValueError("percentile of empty list")
    pos = (len(sorted_values) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def _pct(num: int, den: int) -> Optional[float]:
    return round(100.0 * num / den, 1) if den else None


def _parse_date(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _rec(p: Posting, **values) -> SupportingRecord:
    return SupportingRecord(posting_id=p.id, values=values, source_url=p.redirect_url,
                            retrieved_at=p.retrieved_at)


def relevant_ids(postings: dict[str, Posting], relevance: dict[str, RelevanceVerdict],
                 excluded: dict[str, str]) -> list[str]:
    return sorted(i for i, v in relevance.items() if v.relevant and i in postings and i not in excluded)


def relevance_stats(postings: dict[str, Posting], relevance: dict[str, RelevanceVerdict],
                    excluded: dict[str, str]) -> tuple[int, int, Optional[float]]:
    """(round-0 relevant, round-0 screened, rate) over postings that were classified."""
    screened = [i for i in relevance if i in postings and postings[i].query_round == 0]
    rel = [i for i in screened if relevance[i].relevant and i not in excluded]
    rate = len(rel) / len(screened) if screened else None
    return len(rel), len(screened), rate


def is_relevance_uncertain(postings, relevance, excluded) -> bool:
    rate = relevance_stats(postings, relevance, excluded)[2]
    return rate is not None and rate < config.MIN_RELEVANCE_RATE


def support_n(m: Metric) -> int:
    """Postings a metric relies on (denominator for shares/pay, value for counts)."""
    if m.denominator is not None:
        return m.denominator
    return int(m.value or 0) if m.kind == "count" else len(m.supporting)


# ---------------------------------------------------------------- main entry point
def compute_all(postings: dict[str, Posting], relevance: dict[str, RelevanceVerdict],
                extractions: dict[str, Extraction], request: HiringRequest,
                query_history: list[QueryRecord], run_date: datetime, *,
                excluded: Optional[dict[str, str]] = None,
                failed_extraction_ids: Iterable[str] = (),
                ctx: ConfidenceContext = ConfidenceContext()) -> dict[str, Metric]:
    excluded = excluded or {}
    rel = [postings[i] for i in relevant_ids(postings, relevance, excluded)]
    out: dict[str, Metric] = {}
    out.update(_demand(rel, postings, relevance, excluded, query_history, run_date, ctx))
    out.update(_pay(rel, extractions, request, ctx))
    out.update(_skills(rel, extractions, set(failed_extraction_ids), ctx))
    return out


# ---------------------------------------------------------------- demand
def _demand(rel: list[Posting], postings, relevance, excluded, query_history, run_date, ctx):
    m: dict[str, Metric] = {}
    n = len(rel)
    conf = lambda k, x: assign_confidence(x, kind=k, ctx=ctx)  # noqa: E731

    m["demand.relevant_count"] = Metric(
        metric_id="demand.relevant_count", kind="count", subject="verified relevant postings",
        value=n, unit="postings", method="count of unique postings classified relevant, all rounds",
        supporting=[_rec(p, title=p.title, company=p.company, created=p.created) for p in rel],
        confidence=conf("count", n))

    buckets: dict[str, list[Posting]] = defaultdict(list)
    for p in rel:
        dt = _parse_date(p.created)
        if dt is None:
            buckets["unknown"].append(p)
            continue
        age = (run_date - dt).total_seconds() / 86400
        buckets["recent" if age <= 30 else "older" if age <= 60 else "older60"].append(p)
    for key, mid, subject in (("recent", "demand.recent_30d", "relevant postings created in the last 30 days"),
                              ("older", "demand.older_31_60d", "relevant postings created 31-60 days ago"),
                              ("unknown", "demand.unknown_date", "relevant postings with no creation date"),
                              ("older60", "demand.older_60d_plus", "relevant postings older than 60 days")):
        if key == "older60" and not buckets[key]:
            continue
        ps = buckets[key]
        m[mid] = Metric(metric_id=mid, kind="count", subject=subject, value=len(ps), unit="postings",
                        numerator=len(ps), denominator=n,
                        method=f"age = run_date ({run_date.date().isoformat()}) - created",
                        supporting=[_rec(p, created=p.created) for p in ps], confidence=conf("count", n))

    # Employers: postings with no company are excluded from counts and rankings.
    by_emp: dict[str, list[Posting]] = defaultdict(list)
    display: dict[str, str] = {}
    for p in rel:
        key = norm_company(p.company)
        if key:
            by_emp[key].append(p)
            display.setdefault(key, p.company or key)
    known = sum(len(v) for v in by_emp.values())
    no_company = {p.id: "no_company" for p in rel if not norm_company(p.company)}
    m["demand.distinct_employers"] = Metric(
        metric_id="demand.distinct_employers", kind="count", subject="distinct employers",
        value=len(by_emp), unit="employers", numerator=len(by_emp), denominator=known,
        method="distinct normalised company names among relevant postings with a known company",
        supporting=[_rec(p, employer=display[k]) for k, ps in sorted(by_emp.items()) for p in ps],
        excluded=no_company, confidence=conf("count", known))

    ranking = sorted(by_emp.items(), key=lambda kv: (-len(kv[1]), display[kv[0]].lower()))
    if ranking:
        top = ranking[:5]
        m["demand.top_employers"] = Metric(
            metric_id="demand.top_employers", kind="employer_rank",
            subject="top employers by relevant postings", value=len(top[0][1]), unit="postings",
            numerator=len(top[0][1]), denominator=known,
            method="top 5 normalised employers by relevant posting count; ties broken by name",
            supporting=[_rec(p, employer=display[k], rank=r, employer_postings=len(ps))
                        for r, (k, ps) in enumerate(top, 1) for p in ps],
            excluded=no_company, confidence=conf("employer_rank", known))
        top_n = len(ranking[0][1])
        m["demand.top_employer_share"] = Metric(
            metric_id="demand.top_employer_share", kind="share",
            subject=f"share of postings from the largest employer ({display[ranking[0][0]]})",
            value=_pct(top_n, known), unit="%", numerator=top_n, denominator=known,
            method="postings of the largest employer / relevant postings with a known company",
            supporting=[_rec(p, employer=display[ranking[0][0]]) for p in ranking[0][1]],
            excluded=no_company, confidence=conf("share", known))

    # Provider matches: Adzuna 'count' for the first successful round-0 title-only query.
    r0 = next((q for q in query_history if q.round == 0 and q.search_mode == "title_only"
               and q.outcome in ("ok", "empty")), None)
    if r0 is not None:
        m["demand.provider_matches"] = Metric(
            metric_id="demand.provider_matches", kind="estimate",
            subject="Adzuna-reported matches (unverified)", value=r0.provider_total, unit="postings",
            method=(f"Adzuna 'count' for round-0 title-only query what='{r0.what}' where='{r0.where}' "
                    f"max_days_old={r0.max_days_old}; unfiltered, context only, never multiplied"),
            supporting=[], confidence="Low")

    screened = [i for i in relevance if i in postings]
    m["demand.screened"] = Metric(
        metric_id="demand.screened", kind="count", subject="postings screened for relevance",
        value=len(screened), unit="postings", method="postings fetched and classified, all rounds",
        supporting=[], confidence=conf("count", len(screened)))

    r0_rel, r0_screened, _ = relevance_stats(postings, relevance, excluded)
    if r0_screened:
        m["demand.relevance_rate"] = Metric(
            metric_id="demand.relevance_rate", kind="share",
            subject="relevance rate observed in the screened round-0 sample",
            value=_pct(r0_rel, r0_screened), unit="%", numerator=r0_rel, denominator=r0_screened,
            method="relevant / screened for round-0 postings; not extrapolated to unscreened pages",
            supporting=[], confidence=conf("share", r0_screened))
    return m


# ---------------------------------------------------------------- pay
def _pay(rel: list[Posting], extractions: dict[str, Extraction], request: HiringRequest,
         ctx: ConfidenceContext) -> dict[str, Metric]:
    m: dict[str, Metric] = {}
    n = len(rel)
    country = (request.country_code or "").lower()
    local_ccy = config.COUNTRY_CURRENCY.get(country)
    req_ccy = (request.currency or local_ccy or "").upper()
    unit = f"{req_ccy}/year"
    bounds = config.SALARY_BOUNDS.get(country)

    disclosed: list[Posting] = []
    usable: list[tuple[Posting, float]] = []
    predicted: list[tuple[Posting, float]] = []
    excluded: dict[str, str] = {}
    usable_recs: list[SupportingRecord] = []

    for p in rel:
        lo, hi = p.salary_min, p.salary_max
        if lo is None and hi is None:
            excluded[p.id] = "no_salary"
            continue
        if p.salary_is_predicted is True:
            excluded[p.id] = "predicted"
            if lo is not None and hi is not None:
                predicted.append((p, (lo + hi) / 2))
            continue
        if p.salary_is_predicted is None:
            excluded[p.id] = "provenance_unknown"
            continue
        disclosed.append(p)
        if local_ccy and req_ccy and local_ccy != req_ccy:
            excluded[p.id] = "currency_mismatch"
            continue
        if lo is None or hi is None:
            excluded[p.id] = "one_sided"
            continue
        mid = (lo + hi) / 2
        if bounds and not (bounds[0] <= mid <= bounds[1]):
            excluded[p.id] = "implausible_value_likely_hourly_or_monthly"
            continue
        period = extractions[p.id].pay_text_period if p.id in extractions else "none"
        flag = period if period in ("hourly", "monthly", "daily") else None
        usable.append((p, mid))
        usable_recs.append(_rec(p, salary_min=lo, salary_max=hi, midpoint=mid, is_predicted=False,
                                excerpt_period_flag=flag))

    nd, nu = len(disclosed), len(usable)
    usable_rate = nu / n if n else 0.0
    m["pay.disclosure_rate"] = Metric(
        metric_id="pay.disclosure_rate", kind="share", subject="relevant postings disclosing a salary",
        value=_pct(nd, n), unit="%", numerator=nd, denominator=n,
        method="postings with employer-disclosed salary (salary_is_predicted == False) / relevant",
        supporting=[_rec(p, salary_min=p.salary_min, salary_max=p.salary_max, is_predicted=False)
                    for p in disclosed], excluded=excluded,
        confidence=assign_confidence(n, kind="share", ctx=ctx))
    m["pay.usable_rate"] = Metric(
        metric_id="pay.usable_rate", kind="share", subject="relevant postings with a usable salary",
        value=_pct(nu, n), unit="%", numerator=nu, denominator=n,
        method="disclosed, two-sided, in request currency and within plausible annual bounds / relevant",
        supporting=usable_recs, excluded=excluded,
        confidence=assign_confidence(n, kind="share", ctx=ctx))

    mids = sorted(v for _, v in usable)
    pay_conf = assign_confidence(nu, kind="salary", ctx=ctx, is_pay=True, usable_rate=usable_rate)
    method = "percentile of usable annual midpoints ((min+max)/2), linear interpolation; no unit conversion"
    if mids:
        m["pay.median"] = Metric(metric_id="pay.median", kind="salary", subject="median disclosed salary",
                                 value=round(percentile(mids, 0.5), 2), unit=unit, denominator=nu,
                                 method=method, supporting=usable_recs, excluded=excluded,
                                 confidence=pay_conf)
    if len(mids) >= 2:
        for q, mid_id, subj in ((0.25, "pay.p25", "25th percentile disclosed salary"),
                                (0.75, "pay.p75", "75th percentile disclosed salary")):
            m[mid_id] = Metric(metric_id=mid_id, kind="salary", subject=subj,
                               value=round(percentile(mids, q), 2), unit=unit, denominator=nu,
                               method=method, supporting=usable_recs, excluded=excluded,
                               confidence=pay_conf)
        med = percentile(mids, 0.5)
        if med > 0:
            m["pay.spread_ratio"] = Metric(
                metric_id="pay.spread_ratio", kind="estimate", subject="pay spread",
                value=round((percentile(mids, 0.75) - percentile(mids, 0.25)) / med, 3), unit="ratio",
                denominator=nu, method="(p75 - p25) / median; context only, not a pay premium",
                supporting=[], confidence="Low")
    if predicted:
        pmids = sorted(v for _, v in predicted)
        m["pay.predicted_median"] = Metric(
            metric_id="pay.predicted_median", kind="estimate",
            subject="Adzuna-predicted median salary (estimate)",
            value=round(percentile(pmids, 0.5), 2), unit=unit, denominator=len(pmids),
            method="median of predicted midpoints; never used for the salary band",
            supporting=[_rec(p, salary_min=p.salary_min, salary_max=p.salary_max, midpoint=v,
                             is_predicted=True) for p, v in predicted],
            confidence="Low")
    return m


def usable_salary_count(metrics: dict[str, Metric]) -> int:
    m = metrics.get("pay.usable_rate")
    return int(m.numerator or 0) if m else 0


# ---------------------------------------------------------------- skills
def _skills(rel: list[Posting], extractions: dict[str, Extraction], failed: set[str],
            ctx: ConfidenceContext) -> dict[str, Metric]:
    m: dict[str, Metric] = {}
    ok = [p for p in rel if p.id in extractions and p.id not in failed]
    no_excerpt = [p for p in rel if not p.description.strip()]
    analysed = [p for p in ok if p.description.strip()]
    failed_rel = [p for p in rel if p.id in failed or p.id not in extractions]
    den = len(analysed)
    for mid, ps, subj in (("skills.analysed_count", analysed, "posting excerpts analysed for skills"),
                          ("skills.no_excerpt_count", no_excerpt, "relevant postings with no excerpt"),
                          ("skills.failed_count", failed_rel, "relevant postings whose extraction failed")):
        m[mid] = Metric(metric_id=mid, kind="count", subject=subj, value=len(ps), unit="postings",
                        method="count", supporting=[_rec(p) for p in ps],
                        confidence=assign_confidence(len(ps), kind="count", ctx=ctx))

    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    spans: dict[str, list[tuple[Posting, str]]] = defaultdict(list)
    for p in analysed:
        seen: set[str] = set()
        for mention in extractions[p.id].skills:
            canon = canonical(mention.skill, mention.span)
            if canon is None or canon[0] in seen:
                continue                       # count each canonical skill once per posting
            key, disp = canon
            seen.add(key)
            names.setdefault(key, disp)
            counts[key] += 1
            spans[key].append((p, mention.span))
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], names[kv[0]].lower()))[:config.MAX_SKILL_METRICS]
    for key, c in ranked:
        mid = f"skill.{slug(key)}.share"
        m[mid] = Metric(
            metric_id=mid, kind="share", subject=names[key], value=_pct(c, den), unit="%",
            numerator=c, denominator=den,
            method=("postings whose excerpt mentions the skill (span-verified, counted once per posting) "
                    "/ analysed posting excerpts; excerpts only, so a lower bound"),
            supporting=[_rec(p, skill=names[key], skill_span=s) for p, s in spans[key]],
            confidence=assign_confidence(den, kind="share", ctx=ctx, is_skill=True))
    return m
