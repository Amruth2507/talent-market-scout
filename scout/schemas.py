"""All Pydantic models (spec §5).

LLM-output models (IntakeResult, RelevanceBatch, ExtractionBatch, BriefDraft) are produced via
``with_structured_output``; everything else is assembled by code.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]


class HiringRequest(BaseModel):
    role: Optional[str]
    role_family: Optional[str]                   # "software", "civil", "mechanical", "data", ...
    location: Optional[str]
    location_scope: Literal["city", "region", "country", "remote", "unknown"]
    country_code: Optional[str]                  # Adzuna path code: "in", "us", "gb" ...
    currency: Optional[str]                      # ISO code
    seniority: Literal["intern", "junior", "mid", "senior", "lead", "any"] = "any"
    work_mode: Literal["onsite", "remote", "hybrid", "any"] = "any"
    date_window_days: Optional[int] = None       # set only if the user fixed it
    role_specificity: Literal["generic", "specialised", "niche"]
    discipline_scope: Literal["specific", "all"] = "specific"


class IntakeResult(BaseModel):
    request: HiringRequest
    role_ambiguous: bool
    location_ambiguous: bool
    ambiguities: list[str]
    questions: list[str] = Field(max_length=3)


class QA(BaseModel):
    question: str
    answer: str
    round: int
    kind: Literal["clarify", "confirm", "plan_edit"] = "clarify"


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5)
    location: str
    country_code: str
    date_window_days: int
    target_postings: int
    rationale: str


class QueryRecord(BaseModel):
    round: int
    tool_call_id: str
    what: str
    where: str
    country_code: str
    max_days_old: int
    search_mode: Literal["title_only", "keywords"]
    sort_by: str
    pages_fetched: int
    results_returned: int
    provider_total: int                          # Adzuna 'count': unfiltered, context only
    retrieved_at: str
    from_cache: bool
    outcome: Literal["ok", "empty", "skipped_duplicate", "invalid_args", "failed"]
    error: Optional[str] = None


class Posting(BaseModel):
    id: str
    title: str
    company: Optional[str]                       # None if missing/"Unknown"
    location_display: Optional[str]
    location_area: list[str] = []
    created: Optional[str]
    description: str                             # EXCERPT only; may be ""
    category: Optional[str]
    salary_min: Optional[float]
    salary_max: Optional[float]
    salary_is_predicted: Optional[bool]          # None = provenance unknown
    contract_type: Optional[str]
    contract_time: Optional[str]
    redirect_url: str
    query_round: int
    retrieved_at: str


class RelevanceVerdict(BaseModel):
    id: str
    relevant: bool
    evidence: str


class RelevanceBatch(BaseModel):
    verdicts: list[RelevanceVerdict]


class SkillMention(BaseModel):
    skill: str                                   # as written
    span: str                                    # exact supporting text, verified in code


class Extraction(BaseModel):
    id: str
    skills: list[SkillMention]
    seniority_signal: Optional[Literal["junior", "mid", "senior", "lead"]]
    pay_text_period: Literal["annual", "monthly", "daily", "hourly", "none"]  # flag only, never converts


class ExtractionBatch(BaseModel):
    extractions: list[Extraction]


class SupportingRecord(BaseModel):
    posting_id: str
    values: dict[str, float | str | bool | None]
    source_url: str
    retrieved_at: str


class Metric(BaseModel):
    metric_id: str                               # "pay.median", "skill.sql.share", ...
    kind: Literal["count", "share", "salary", "employer_rank", "estimate"]
    subject: str
    value: Optional[float]
    unit: str                                    # "postings", "%", "INR/year"
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    method: str
    supporting: list[SupportingRecord]
    excluded: dict[str, str] = {}
    confidence: Confidence                       # code-assigned (§10)


# ---------- LLM output (no digits allowed anywhere) ----------
class InsightDraft(BaseModel):
    metric_ids: list[str] = Field(min_length=1, max_length=3)
    insight_type: Literal["demand", "employer", "salary", "skill", "coverage"]
    implication: str = Field(description="One sentence on what this means for the hiring plan "
                                         "(e.g. 'Lead the job description with SQL.'). No digits, no quantity words. "
                                         "To cite a figure, write the placeholder {metric_id}.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences. No digits, no quantity words; use {metric_id} placeholders.")
    insights: list[InsightDraft] = Field(min_length=3, max_length=8)
    recommended_title: str
    lead_skill_metric_ids: list[str] = Field(max_length=6)
    outlook_reason: str = Field(description="One line. No digits, no quantity words; use placeholders.")


# ---------- Final output (assembled by code) ----------
class Insight(BaseModel):
    fact: str
    implication: str
    metric_ids: list[str]
    posting_count: int
    confidence: Confidence


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[str]
    salary_band_note: str
    lead_skills: list[str]


class OutlookResult(BaseModel):
    label: Literal["Favourable", "Competitive", "Hard to fill"]
    rule_id: str
    reason: str
    signals: dict[str, float | str | bool]
    confidence: Confidence


class UsageRecord(BaseModel):
    node: str
    kind: Literal["llm", "api"]
    model_or_endpoint: str
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 1
    retries: int = 0
    seconds: float
    est_cost_usd: Optional[float] = None


class RunNotes(BaseModel):
    questions_and_answers: list[QA]
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    search_rounds: list[QueryRecord]
    assumptions: list[str]
    warnings: list[str]
    prompt_versions: dict[str, str]


class MarketBrief(BaseModel):
    role: str
    location: str
    currency: str
    generated_at: str
    status: Literal["ok", "partial"]
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: OutlookResult
    run_notes: RunNotes
    metrics: dict[str, Metric]
    scope_note: Optional[str] = None
    attribution: str = "Jobs data by Adzuna"


class InsufficientDataResult(BaseModel):
    role: str
    location: str
    status: Literal["insufficient_data", "needs_input", "failed"]
    explanation: str
    searches_tried: list[QueryRecord]
    suggested_revision: Optional[str]
    run_notes: RunNotes


def checkpoint_allowlist() -> list[tuple[str, str]]:
    """(module, class) pairs the checkpoint serializer may deserialize (no 'unregistered type')."""
    return [(__name__, name) for name, obj in globals().items()
            if isinstance(obj, type) and issubclass(obj, BaseModel) and obj is not BaseModel]
