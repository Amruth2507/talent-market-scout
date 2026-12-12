from scout.outlook import OutlookInputs, employer_competition, score, specialisation


def inp(**kw):
    base = dict(relevant=40, distinct_employers=25, top_employer_share=0.1, role_specificity="generic",
                senior_signal_share=0.0, coverage_adequate=True, relevance_ok=True, seniority="any")
    base.update(kw)
    return OutlookInputs(**base)


def test_niche_six_postings_is_hard_to_fill_never_favourable():
    r = score(inp(relevant=6, distinct_employers=3, top_employer_share=0.2, role_specificity="niche"))
    assert (r.rule_id, r.label, r.confidence) == ("O2", "Hard to fill", "Low")


def test_generic_many_employers_is_competitive_o4():
    r = score(inp(relevant=40, distinct_employers=25, top_employer_share=0.1))
    assert (r.rule_id, r.label, r.confidence) == ("O4", "Competitive", "Medium")


def test_concentrated_is_competitive_low_o5():
    r = score(inp(distinct_employers=10, top_employer_share=0.4))
    assert (r.rule_id, r.label, r.confidence) == ("O5", "Competitive", "Low")


def test_low_relevance_goes_o1():
    r = score(inp(relevance_ok=False))
    assert (r.rule_id, r.label, r.confidence) == ("O1", "Competitive", "Low")


def test_generic_junior_three_employers_is_favourable_low_o7():
    r = score(inp(relevant=12, distinct_employers=3, top_employer_share=0.25, seniority="junior"))
    assert (r.rule_id, r.label, r.confidence) == ("O7", "Favourable", "Low")


def test_senior_low_competition_is_not_favourable():
    r = score(inp(relevant=12, distinct_employers=3, top_employer_share=0.25, seniority="senior"))
    assert r.rule_id == "O8" and r.label == "Competitive"


def test_specialised_medium_is_hard_to_fill_o3():
    r = score(inp(distinct_employers=8, top_employer_share=0.2, role_specificity="specialised"))
    assert (r.rule_id, r.label) == ("O3", "Hard to fill")


def test_zero_relevant_returns_none_o0():
    assert score(inp(relevant=0)) is None


def test_extra_downgrade_and_signals_recorded():
    r = score(inp(extra_downgrade=True))
    assert r.confidence == "Low" and r.signals["employer_competition"] == "high"


def test_competition_order_and_specialisation_raise():
    assert employer_competition(20, 0.31) == "concentrated"
    assert employer_competition(4, 0.1) == "low"
    assert employer_competition(8, None) == "medium"
    assert specialisation("generic", 0.4) == "specialised"
    assert specialisation("niche", 0.9) == "niche"
