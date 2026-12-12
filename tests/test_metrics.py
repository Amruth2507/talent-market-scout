from datetime import datetime, timezone

import pytest

from scout import metrics as M
from scout.schemas import (Extraction, HiringRequest, Posting, QueryRecord, RelevanceVerdict,
                           SkillMention)

RUN = datetime(2026, 12, 1, tzinfo=timezone.utc)


def req(country="us", currency=None, **kw):
    return HiringRequest(role="Data Analyst", role_family="data", location="Austin", location_scope="city",
                         country_code=country, currency=currency or {"us": "USD", "in": "INR"}[country],
                         role_specificity="generic", **kw)


def posting(pid, smin=None, smax=None, predicted=False, company="Acme", desc="text", created="2026-11-25T00:00:00Z", rnd=0):
    return Posting(id=pid, title="Data Analyst", company=company, location_display="Austin, TX",
                   location_area=["US", "Texas", "Austin"], created=created, description=desc, category=None,
                   salary_min=smin, salary_max=smax, salary_is_predicted=predicted, contract_type=None,
                   contract_time=None, redirect_url=f"https://x/{pid}", query_round=rnd, retrieved_at="2026-12-01")


def relevant(ps):
    return {p.id: RelevanceVerdict(id=p.id, relevant=True, evidence="t") for p in ps}


def worked_example():
    """Spec §8: 8 relevant ads, 6 disclosed; usable midpoints 60k..100k; one hourly value (40)."""
    ps = [posting("a", 55_000, 65_000), posting("b", 65_000, 75_000), posting("c", 75_000, 85_000),
          posting("d", 85_000, 95_000), posting("e", 95_000, 105_000), posting("f", 35, 45),
          posting("g"), posting("h")]
    return {p.id: p for p in ps}


def test_worked_unit_test_pay():
    ps = worked_example()
    m = M.compute_all(ps, relevant(ps.values()), {}, req(), [], RUN)
    assert (m["pay.disclosure_rate"].numerator, m["pay.disclosure_rate"].denominator) == (6, 8)
    assert m["pay.disclosure_rate"].value == 75.0
    assert (m["pay.usable_rate"].numerator, m["pay.usable_rate"].value) == (5, 62.5)
    assert m["pay.median"].value == 80_000
    assert m["pay.p25"].value == 70_000
    assert m["pay.p75"].value == 90_000
    assert m["pay.median"].excluded["f"] == "implausible_value_likely_hourly_or_monthly"


def test_worked_unit_test_skills_counted_once_and_c_distinct():
    ps = {"a": posting("a", desc="Postgres and PostgreSQL, C and C++"), "b": posting("b", desc="C++ only")}
    ex = {"a": Extraction(id="a", seniority_signal=None, pay_text_period="none", skills=[
              SkillMention(skill="Postgres", span="Postgres"), SkillMention(skill="PostgreSQL", span="PostgreSQL"),
              SkillMention(skill="C", span="C and"), SkillMention(skill="C++", span="C++")]),
          "b": Extraction(id="b", seniority_signal=None, pay_text_period="none",
                          skills=[SkillMention(skill="C++", span="C++ only")])}
    m = M.compute_all(ps, relevant(ps.values()), ex, req(), [], RUN)
    assert m["skill.postgresql.share"].numerator == 1
    assert m["skill.c.share"].numerator == 1
    assert m["skill.cplusplus.share"].numerator == 2
    assert m["skill.cplusplus.share"].denominator == 2


def test_salary_policy_exclusions():
    ps = {p.id: p for p in [posting("pred", 50_000, 70_000, predicted=True), posting("unk", 50_000, 70_000, predicted=None),
                            posting("one", 50_000, None), posting("ok", 50_000, 70_000)]}
    m = M.compute_all(ps, relevant(ps.values()), {}, req(), [], RUN)
    ex = m["pay.usable_rate"].excluded
    assert ex == {"pred": "predicted", "unk": "provenance_unknown", "one": "one_sided"}
    assert m["pay.disclosure_rate"].numerator == 2            # 'one' counts as disclosed
    assert m["pay.predicted_median"].confidence == "Low"
    assert m["pay.predicted_median"].value == 60_000
    assert "pay.p25" not in m                                 # one usable value -> median only
    assert m["pay.median"].value == 60_000


def test_currency_mismatch_excluded_not_converted():
    ps = {"a": posting("a", 50_000, 70_000)}
    m = M.compute_all(ps, relevant(ps.values()), {}, req(currency="EUR"), [], RUN)
    assert m["pay.usable_rate"].excluded == {"a": "currency_mismatch"}
    assert "pay.median" not in m


def test_hourly_text_inside_bounds_is_kept_and_flagged():
    ps = {"a": posting("a", 50_000, 70_000, desc="paid per hour")}
    ex = {"a": Extraction(id="a", skills=[], seniority_signal=None, pay_text_period="hourly")}
    m = M.compute_all(ps, relevant(ps.values()), ex, req(), [], RUN)
    assert m["pay.median"].value == 60_000
    assert m["pay.median"].supporting[0].values["excerpt_period_flag"] == "hourly"


def test_employers_exclude_unknown_company_and_rank():
    ps = {p.id: p for p in [posting("a", company="Acme Pvt Ltd"), posting("b", company="ACME"),
                            posting("c", company="Beta"), posting("d", company=None)]}
    m = M.compute_all(ps, relevant(ps.values()), {}, req(), [], RUN)
    assert m["demand.distinct_employers"].value == 2
    assert m["demand.distinct_employers"].excluded == {"d": "no_company"}
    share = m["demand.top_employer_share"]
    assert (share.numerator, share.denominator) == (2, 3)


def test_demand_reported_separately_never_multiplied():
    ps = {p.id: p for p in [posting("a"), posting("b"), posting("c", rnd=1)]}
    rel = relevant(ps.values())
    rel["b"] = RelevanceVerdict(id="b", relevant=False, evidence="x")
    qh = [QueryRecord(round=0, tool_call_id="t", what="Data Analyst", where="Austin", country_code="us",
                      max_days_old=30, search_mode="title_only", sort_by="date", pages_fetched=1,
                      results_returned=2, provider_total=900, retrieved_at="", from_cache=False, outcome="ok")]
    m = M.compute_all(ps, rel, {}, req(), qh, RUN)
    assert m["demand.provider_matches"].value == 900
    assert m["demand.provider_matches"].kind == "estimate" and m["demand.provider_matches"].confidence == "Low"
    assert m["demand.screened"].value == 3
    assert m["demand.relevant_count"].value == 2
    rr = m["demand.relevance_rate"]
    assert (rr.numerator, rr.denominator) == (1, 2)          # round-0 only
    assert not any(450 == x.value for x in m.values())       # no provider x rate estimate anywhere


def test_recency_buckets():
    ps = {p.id: p for p in [posting("a", created="2026-11-20T00:00:00Z"), posting("b", created="2026-10-15T00:00:00Z"),
                            posting("c", created=None)]}
    m = M.compute_all(ps, relevant(ps.values()), {}, req(), [], RUN)
    assert (m["demand.recent_30d"].value, m["demand.older_31_60d"].value, m["demand.unknown_date"].value) == (1, 1, 1)


def test_skill_denominator_excludes_failed_and_no_excerpt():
    ps = {p.id: p for p in [posting("a", desc="SQL"), posting("b", desc=""), posting("c", desc="SQL")]}
    ex = {pid: Extraction(id=pid, seniority_signal=None, pay_text_period="none",
                          skills=[SkillMention(skill="SQL", span="SQL")] if ps[pid].description else [])
          for pid in ("a", "b")}
    m = M.compute_all(ps, relevant(ps.values()), ex, req(), [], RUN, failed_extraction_ids=["c"])
    assert m["skill.sql.share"].denominator == 1
    assert m["skills.no_excerpt_count"].value == 1
    assert m["skills.failed_count"].value == 1


@pytest.mark.parametrize("n,expected", [(30, "High"), (29, "Medium"), (10, "Medium"), (9, "Low")])
def test_confidence_base(n, expected):
    assert M.assign_confidence(n, kind="count", ctx=M.ConfidenceContext()) == expected


def test_confidence_downgrades():
    ctx = M.ConfidenceContext(scope_all=True)
    assert M.assign_confidence(40, kind="share", ctx=ctx, is_skill=True) == "Low"     # skill + scope_all
    assert M.assign_confidence(40, kind="salary", ctx=M.ConfidenceContext(), is_pay=True, usable_rate=0.2) == "Medium"
    assert M.assign_confidence(40, kind="count", ctx=M.ConfidenceContext(relevance_uncertain=True)) == "Medium"
    assert M.assign_confidence(1000, kind="estimate", ctx=M.ConfidenceContext()) == "Low"


def test_percentile_linear():
    assert M.percentile([60, 70, 80, 90, 100], 0.25) == 70
    assert M.percentile([1, 2], 0.5) == 1.5
