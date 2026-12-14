from scout.normalize import (find_duplicates, location_matches, norm_company, normalize_raw,
                             same_place, work_mode_matches)
from scout.schemas import HiringRequest, Posting


def p(pid, title="Data Analyst", company="Acme", display="Bangalore, Karnataka", area=None, desc="d", rnd=0):
    return Posting(id=pid, title=title, company=company, location_display=display,
                   location_area=area if area is not None else ["India", "Karnataka", "Bangalore"], created=None,
                   description=desc, category=None, salary_min=None, salary_max=None, salary_is_predicted=None,
                   contract_type=None, contract_time=None, redirect_url="u", query_round=rnd, retrieved_at="t")


def req(location="Bangalore", scope="city", work_mode="any", country="in"):
    return HiringRequest(role="Data Analyst", role_family=None, location=location, location_scope=scope,
                         country_code=country, currency="INR", role_specificity="generic", work_mode=work_mode)


def test_normalize_raw_parses_predicted_and_unknown_company():
    raw = {"id": 7, "title": "<b>Data</b> Analyst", "company": {"display_name": "Unknown"},
           "location": {"display_name": "Bangalore", "area": ["India", "Bangalore"]},
           "salary_min": "100", "salary_max": 200, "salary_is_predicted": "1", "description": "x<br/>y"}
    out = normalize_raw(raw, "t")
    assert out["id"] == "7" and out["title"] == "Data Analyst" and out["company"] is None
    assert out["salary_is_predicted"] is True and out["salary_min"] == 100.0 and out["description"] == "x y"
    assert normalize_raw({"id": "1"}, "t")["salary_is_predicted"] is None


def test_dedupe_by_fingerprint_never_title_alone():
    ps = {x.id: x for x in [p("a"), p("b"), p("c", company="Other"), p("d", desc="different text")]}
    assert find_duplicates(ps, {}) == {"b": "duplicate_of:a"}


def test_dedupe_keeps_earliest_round_canonical():
    ps = {x.id: x for x in [p("z", rnd=0), p("a", rnd=1)]}
    assert find_duplicates(ps, {}) == {"a": "duplicate_of:z"}


def test_location_aliases_and_states():
    assert same_place("Bengaluru", "Bangalore")
    assert same_place("Austin, TX", "Austin, Texas")
    assert same_place("TX", "Texas")
    assert location_matches(p("a", area=["India", "Karnataka", "Bengaluru"], display="Bengaluru"), req())
    assert not location_matches(p("b", area=["India", "Maharashtra", "Mumbai"], display="Mumbai"), req())
    texas = req("Texas", "region", country="us")
    assert location_matches(p("c", area=["US", "Texas", "Austin"], display="Austin, TX"), texas)
    assert location_matches(p("d", area=[], display="Dallas, TX"), texas)
    assert location_matches(p("e", area=["India"]), req(scope="country"))


def test_work_mode_filters():
    assert work_mode_matches(p("a", desc="Fully remote role"), req(work_mode="remote"))
    assert not work_mode_matches(p("b", desc="Office in Bangalore"), req(work_mode="remote"))
    assert not work_mode_matches(p("c", desc="100% remote"), req(work_mode="onsite"))


def test_norm_company_strips_suffixes():
    assert norm_company("Acme Pvt. Ltd.") == norm_company("ACME") == "acme"
    assert norm_company("Unknown") is None


def test_clean_url_strips_tracking_and_credentials():
    from scout.normalize import clean_url
    url = "https://www.adzuna.in/details/123?utm_medium=api&utm_source=abc123&se=x&app_key=k"
    assert clean_url(url) == "https://www.adzuna.in/details/123?se=x"
    assert clean_url("") == ""


def test_normalised_posting_has_no_app_id():
    raw = {"id": "1", "title": "Analyst", "redirect_url": "https://www.adzuna.in/details/1?utm_source=abc123"}
    assert "abc123" not in normalize_raw(raw, "t")["redirect_url"]
