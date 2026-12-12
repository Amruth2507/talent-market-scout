"""Hiring outlook decision table (spec §9). Pure Python; first matching rule wins.

Inputs are observed employer competition, role specialisation, search coverage and relevance
quality. Adzuna's match count is deliberately NOT an input.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from scout import config
from scout.metrics import downgrade
from scout.schemas import OutlookResult

_SPEC_STEPS = ("generic", "specialised", "niche")


@dataclass(frozen=True)
class OutlookInputs:
    relevant: int
    distinct_employers: int
    top_employer_share: Optional[float]    # fraction 0..1 among postings with a known company
    role_specificity: str                  # generic | specialised | niche (request)
    senior_signal_share: float             # analysed postings with senior/lead signal, fraction
    coverage_adequate: bool
    relevance_ok: bool
    seniority: str                         # requested seniority
    extra_downgrade: bool = False          # confirmation pause, fallback defaults, or scope "all"


def employer_competition(distinct: int, top_share: Optional[float]) -> str:
    share = top_share if top_share is not None else 0.0
    if distinct >= config.EMPLOYERS_HIGH and share <= config.TOP_EMPLOYER_SHARE_MAX:
        return "high"
    if share > config.TOP_EMPLOYER_SHARE_MAX:
        return "concentrated"
    if distinct < config.EMPLOYERS_LOW:
        return "low"
    return "medium"


def specialisation(role_specificity: str, senior_share: float) -> str:
    idx = _SPEC_STEPS.index(role_specificity) if role_specificity in _SPEC_STEPS else 0
    if senior_share >= config.SENIOR_SIGNAL_SHARE:
        idx = min(idx + 1, len(_SPEC_STEPS) - 1)
    return _SPEC_STEPS[idx]


def score(inp: OutlookInputs) -> Optional[OutlookResult]:
    """Return the outlook, or None for rule O0 (no relevant postings -> InsufficientDataResult)."""
    if inp.relevant == 0:
        return None
    comp = employer_competition(inp.distinct_employers, inp.top_employer_share)
    spec = specialisation(inp.role_specificity, inp.senior_signal_share)
    senior = inp.seniority in ("senior", "lead")

    if not inp.coverage_adequate or not inp.relevance_ok:
        rule, label, conf = "O1", "Competitive", "Low"
        reason = ("Neutral planning assumption: search coverage or relevance quality was too weak "
                  "to judge competition.")
    elif spec == "niche":
        rule, label = "O2", "Hard to fill"
        conf = "Low" if inp.relevant < 10 else "Medium"
        reason = "Niche profile: specialised skills narrow the pool regardless of ad volume."
    elif spec == "specialised" and comp in ("high", "medium"):
        rule, label, conf = "O3", "Hard to fill", "Medium"
        reason = "Specialised profile with several employers competing for it."
    elif comp == "high":
        rule, label, conf = "O4", "Competitive", "Medium"
        reason = "Many employers are chasing the profile."
    elif comp == "concentrated":
        rule, label, conf = "O5", "Competitive", "Low"
        reason = "One or two employers drive demand."
    elif comp == "medium":
        rule, label, conf = "O6", "Competitive", "Medium"
        reason = "A moderate number of employers are hiring for the profile."
    elif comp == "low" and spec == "generic" and not senior:
        rule, label, conf = "O7", "Favourable", "Low"
        reason = "Few competing employers for a generic, non-senior profile."
    else:
        rule, label, conf = "O8", "Competitive", "Low"
        reason = "Signals are mixed; treating the market as competitive."

    if inp.extra_downgrade:
        conf = downgrade(conf)
    signals = {k: v for k, v in asdict(inp).items() if v is not None}
    signals.update(employer_competition=comp, specialisation=spec, senior_requested=senior)
    return OutlookResult(label=label, rule_id=rule, reason=reason, signals=signals, confidence=conf)
