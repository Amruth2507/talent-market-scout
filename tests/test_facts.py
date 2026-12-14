import pytest

from scout import facts
from scout.schemas import Metric, SupportingRecord


def skill_metric():
    return Metric(metric_id="skill.sql.share", kind="share", subject="SQL", value=25.0, unit="%",
                  numerator=25, denominator=100, method="m", supporting=[], confidence="Low")


IDS = {"skill.sql.share", "pay.median"}


def test_required_rejects_quantity_claim():
    bad = facts.find_violations("Nearly half of employers require SQL.", IDS)
    assert "nearly" in bad and "half" in bad


def test_required_placeholder_passes_and_renders_with_subject():
    text = "Lead the job description with {skill.sql.share}."
    assert facts.find_violations(text, IDS) == []
    out = facts.resolve(text, {"skill.sql.share": skill_metric()})
    assert out == "Lead the job description with SQL (25 of 100 analysed postings, 25%)."


@pytest.mark.parametrize("text,token", [("Hire 3 analysts.", "3"), ("Offer ten percent more.", "ten"),
                                        ("Most ads ask for SQL.", "most"), ("Use {unknown.metric}.", "{unknown.metric}"),
                                        ("A handful of firms.", "handful")])
def test_violations_detected(text, token):
    assert token in facts.find_violations(text, IDS)


def test_digits_from_request_are_allowed():
    allowed = facts.allowed_digit_tokens("Support Engineer Level 2, London")
    assert facts.find_violations("Advertise as Support Engineer Level 2.", IDS, allowed) == []


def test_word_boundaries_avoid_false_positives():
    assert facts.find_violations("Allocate a recruiter; small teams fall behind.", IDS) == []


@pytest.mark.parametrize("pct,label", [(0, "rarely"), (9.9, "rarely"), (10, "in a minority"), (20, "about a quarter to a third"),
                                       (35, "in a large minority"), (45, "about half"), (54.9, "about half"),
                                       (55, "in a majority"), (75, "in most"), (100, "in most")])
def test_describe_share_table(pct, label):
    assert facts.describe_share(pct) == label


def test_render_fact_skill_includes_numbers_and_descriptor():
    s = facts.render_fact(skill_metric())
    assert "SQL was mentioned in 25 of 100 analysed posting excerpts (25%)" in s
    assert "about a quarter to a third" in s


def test_render_salary_and_employer_rank():
    pay = Metric(metric_id="pay.median", kind="salary", subject="median disclosed salary", value=80000.0,
                 unit="USD/year", denominator=5, method="m", supporting=[], confidence="Medium")
    assert facts.render_inline(pay) == "median disclosed salary (USD 80,000/year, from 5 usable salaries)"
    rec = lambda pid, emp, r, c: SupportingRecord(posting_id=pid, values={"employer": emp, "rank": r, "employer_postings": c},
                                                  source_url="u", retrieved_at="t")
    top = Metric(metric_id="demand.top_employers", kind="employer_rank", subject="top employers", value=2,
                 unit="postings", denominator=3, method="m", confidence="Low",
                 supporting=[rec("a", "Acme", 1, 2), rec("b", "Acme", 1, 2), rec("c", "Beta", 2, 1)])
    assert facts.render_inline(top) == "top employers: Acme (2), Beta (1)"


def count_metric():
    return Metric(metric_id="demand.relevant_count", kind="count", subject="verified relevant postings", value=68,
                  unit="postings", method="m", supporting=[], confidence="High")


@pytest.mark.parametrize("text,expected", [
    ("Demand is healthy, with {demand.relevant_count} relevant postings across employers.",
     "Demand is healthy, with 68 verified relevant postings across employers."),
    ("With {demand.relevant_count} postings, act fast.", "With 68 verified relevant postings, act fast."),
    ("With {demand.relevant_count}, act fast.", "With 68 verified relevant postings, act fast."),
    ("With {demand.relevant_count} postingsXYZ.", "With 68 verified relevant postings postingsXYZ."),  # whole words only
])
def test_resolve_drops_echoed_noun(text, expected):
    assert facts.resolve(text, {"demand.relevant_count": count_metric()}) == expected


def test_resolve_never_trims_after_parenthesised_phrase():
    text = "Lead with {skill.sql.share} SQL skills."
    assert facts.resolve(text, {"skill.sql.share": skill_metric()}) == \
        "Lead with SQL (25 of 100 analysed postings, 25%) SQL skills."
