import pytest

from scout.skills import canonical, mention_supported, slug


@pytest.mark.parametrize("raw,key", [("C", "c"), ("C++", "c++"), ("c#", "c#"), (".NET", ".net"),
                                     ("Node.js", "node.js"), ("postgres", "postgresql"), ("PSQL", "postgresql"),
                                     ("MS Excel", "excel"), ("powerbi", "power bi"), ("js", "javascript"),
                                     ("golang", "go")])
def test_canonical_keys(raw, key):
    assert canonical(raw)[0] == key


def test_c_family_stays_distinct():
    keys = {canonical(s)[0] for s in ("C", "C++", "C#", ".NET")}
    assert len(keys) == 4
    assert len({slug(k) for k in keys}) == 4


def test_go_only_in_programming_context():
    assert canonical("Go", "experience with Go, Python") == ("go", "Go")
    assert canonical("go", "ready to go the extra mile") is None


def test_unknown_terms_title_cased_or_acronym():
    assert canonical("data modelling") == ("data modelling", "Data Modelling")
    assert canonical("SSIS")[1] == "SSIS"


def test_mention_supported_requires_verbatim_span_naming_skill():
    text = "Strong SQL and Postgres skills required."
    assert mention_supported("SQL", "Strong SQL", text)
    assert mention_supported("PostgreSQL", "Postgres skills", text)        # alias in span
    assert not mention_supported("Python", "Strong SQL", text)             # span does not name the skill
    assert not mention_supported("Kubernetes", "Kubernetes expert", text)  # span not in text
    assert not mention_supported("C", "C++", "Experience with C++")        # 'C' does not match inside 'C++'
