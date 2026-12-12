"""Graph routing: §15 Day-1 exit criteria plus confirmation and plan-approval pauses."""
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from fakes import run_to_end
from scout import config
from scout.graph import build_graph, route_after_tools, route_coverage, run_config
from scout.schemas import InsufficientDataResult, MarketBrief, SearchPlan


def test_clear_request_skips_clarify(fake_llm, adzuna):
    g = build_graph()
    out = g.invoke({"raw_request": "Data Analyst, Bangalore"}, run_config("clear"))
    assert "__interrupt__" not in out
    assert "clarify" not in fake_llm.calls and out["qa_log"] == []
    r = out["result"]
    assert isinstance(r, MarketBrief) and r.status == "ok"
    assert out["round_index"] == 0                     # target reached without broadening
    q0 = out["query_history"][0]
    assert (q0.search_mode, q0.sort_by, q0.max_days_old) == ("title_only", "date", 30)
    assert r.hiring_outlook.label in {"Favourable", "Competitive", "Hard to fill"}
    assert config.OUTLOOK_NOTE in r.hiring_outlook.reason


def test_ambiguous_request_pauses_before_any_api_call(fake_llm, adzuna):
    fake, client = adzuna
    g = build_graph()
    out = g.invoke({"raw_request": "Engineer, Texas"}, run_config("amb"))
    payload = out["__interrupt__"][0].value
    assert payload["type"] == "clarify" and 1 <= len(payload["questions"]) <= 3
    assert client.network_calls == 0 and fake.requests == []


def test_resume_with_answers_reaches_real_search(fake_llm, adzuna):
    fake, client = adzuna
    g = build_graph()
    cfg = run_config("amb2")
    out = run_to_end(g, cfg, {"raw_request": "Engineer, Texas"}, [["Civil", "Austin"]])
    r = out["result"]
    assert isinstance(r, MarketBrief)
    assert r.role == "Civil Engineer" and r.location.startswith("Austin")
    assert client.network_calls > 0
    assert [q.answer for q in out["qa_log"]] == ["Civil", "Austin"]
    assert r.status == "partial"                       # 15 Austin postings < target after broadening
    assert out["round_index"] == config.MAX_BROADEN_ROUNDS


def test_threads_are_isolated(fake_llm, adzuna):
    g = build_graph()
    paused = g.invoke({"raw_request": "Engineer, Texas"}, run_config("t-a"))
    assert "__interrupt__" in paused
    other = g.invoke({"raw_request": "Data Analyst, Bangalore"}, run_config("t-b"))
    assert isinstance(other["result"], MarketBrief)
    assert g.get_state(run_config("t-a")).next == ("clarify",)
    resumed = g.invoke(Command(resume=["Civil", "Austin"]), run_config("t-a"))
    assert resumed["result"].role == "Civil Engineer"


def test_two_vague_answers_lead_to_neutral_confirmation_then_all(fake_llm, adzuna):
    g = build_graph()
    cfg = run_config("vague")
    out = run_to_end(g, cfg, {"raw_request": "Engineer, Texas"}, [["not sure", "whatever"], ["idk", ""]])
    payload = out["__interrupt__"][0].value
    assert payload["type"] == "confirm"
    msg = payload["message"]
    assert "civil, electrical, mechanical, software" in msg and "'all'" in msg   # alphabetised, neutral
    assert "statewide Texas" in msg
    out = g.invoke(Command(resume="all"), cfg)
    r = out["result"]
    assert isinstance(r, MarketBrief)
    assert r.scope_note and out["request"].discipline_scope == "all"
    assert out["defaults_applied"] is True
    assert any(q.kind == "confirm" for q in out["qa_log"])
    assert r.hiring_outlook.confidence == "Low"


def test_confirmation_refusal_gives_needs_input(fake_llm, adzuna):
    fake, client = adzuna
    g = build_graph()
    out = run_to_end(g, run_config("refuse"), {"raw_request": "Engineer, Texas"},
                     [["not sure", "whatever"], ["idk", ""], "no"])
    r = out["result"]
    assert isinstance(r, InsufficientDataResult) and r.status == "needs_input"
    assert out["status"] == "needs_input" and client.network_calls == 0


def test_confirmation_with_discipline_continues(fake_llm, adzuna):
    g = build_graph()
    out = run_to_end(g, run_config("conf-d"), {"raw_request": "Engineer, Texas"},
                     [["not sure", "whatever"], ["idk", ""], "civil"])
    assert out["result"].role == "Civil Engineer"


def test_plan_approval_pause_and_edit(fake_llm, adzuna, monkeypatch):
    monkeypatch.setattr(config, "SCOUT_PLAN_APPROVAL", True)
    g = build_graph()
    cfg = run_config("approve")
    out = g.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    payload = out["__interrupt__"][0].value
    assert payload["type"] == "approve_plan" and payload["plan"]["title_variants"] == ["Data Analyst"]
    out = g.invoke(Command(resume={"title_variants": ["Data Analyst", "BI Analyst"], "country_code": "gb"}), cfg)
    assert out["plan"].title_variants == ["Data Analyst", "BI Analyst"]
    assert out["plan_approved"] is True
    assert {q.what for q in out["query_history"] if q.round == 0} == {"Data Analyst", "BI Analyst"}
    assert any("geography must match" in w for w in out["warnings"])
    assert out["qa_log"][-1].kind == "plan_edit"


def test_every_tool_call_has_a_tool_message(fake_llm, adzuna):
    out = build_graph().invoke({"raw_request": "Civil Engineer, Austin, Texas"}, run_config("tm"))
    msgs = out["messages"]
    call_ids = [tc["id"] for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    tool_ids = [m.tool_call_id for m in msgs if isinstance(m, ToolMessage)]
    assert call_ids and sorted(call_ids) == sorted(tool_ids)
    assert all(getattr(m, "artifact", None) is None for m in msgs if isinstance(m, ToolMessage))


# ---------------------------------------------------------------- pure router units
def test_route_after_tools():
    assert route_after_tools({"fatal_error": "x", "invalid_tool_calls": ["a"]}) == "fatal"
    assert route_after_tools({"invalid_tool_calls": ["a"], "tool_repair_count": 0}) == "repair"
    assert route_after_tools({"invalid_tool_calls": ["a"], "tool_repair_count": 1}) == "continue"
    assert route_after_tools({}) == "continue"


def test_route_coverage():
    plan = SearchPlan(title_variants=["x"], location="l", country_code="in", date_window_days=30,
                      target_postings=50, rationale="")
    empty = {"plan": plan, "postings": {}, "relevance": {}, "excluded": {}}
    assert route_coverage({**empty, "round_index": 0}) == "broaden"
    assert route_coverage({**empty, "round_index": 2}) == "empty"
