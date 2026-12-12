"""build_graph() and the routers (spec §6). Routers are pure functions: no LLM or API calls."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from scout import config
from scout.metrics import relevant_ids
from scout.nodes.analyse import analyse_batch, dispatch_batches, fan_out
from scout.nodes.brief import insufficient_data, render, validate_brief, write_brief
from scout.nodes.clarify import clarify, confirm_interpretation
from scout.nodes.compute import compute_metrics, score_outlook
from scout.nodes.intake import intake
from scout.nodes.plan import approve_plan, plan_search
from scout.nodes.search import broaden, broaden_possible, classify_relevance, dedupe_filter, execute_tools
from scout.schemas import checkpoint_allowlist
from scout.state import ScoutState

NODES = {
    "intake": intake, "clarify": clarify, "confirm_interpretation": confirm_interpretation,
    "plan_search": plan_search, "approve_plan": approve_plan, "execute_tools": execute_tools,
    "dedupe_filter": dedupe_filter, "classify_relevance": classify_relevance, "broaden": broaden,
    "fan_out": fan_out, "analyse_batch": analyse_batch, "compute_metrics": compute_metrics,
    "score_outlook": score_outlook, "write_brief": write_brief, "validate_brief": validate_brief,
    "insufficient_data": insufficient_data, "render": render,
}


# ---------------------------------------------------------------- routers
def route_after_intake(s: dict) -> str:
    return {"clear": "plan", "clarify": "clarify", "confirm": "confirm",
            "needs_input": "needs_input"}[s["intake_decision"]]


def route_after_plan(s: dict) -> str:
    return "approve" if config.SCOUT_PLAN_APPROVAL and not s.get("plan_approved") else "execute"


def route_after_tools(s: dict) -> str:
    if s.get("fatal_error"):
        return "fatal"
    if s.get("invalid_tool_calls") and s.get("tool_repair_count", 0) < config.MAX_TOOL_REPAIRS:
        return "repair"
    return "continue"


def route_coverage(s: dict) -> str:
    n = len(relevant_ids(s.get("postings") or {}, s.get("relevance") or {}, s.get("excluded") or {}))
    if n >= s["plan"].target_postings:
        return "analyse"
    if s.get("round_index", 0) < config.MAX_BROADEN_ROUNDS and broaden_possible(s):
        return "broaden"
    return "analyse" if n > 0 else "empty"


# ---------------------------------------------------------------- graph
def make_checkpointer() -> MemorySaver:
    serde = JsonPlusSerializer(allowed_msgpack_modules=checkpoint_allowlist())
    return MemorySaver(serde=serde)


def build_graph(checkpointer=None, store=None):
    g = StateGraph(ScoutState)
    for name, fn in NODES.items():
        g.add_node(name, fn)
    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake,
                            {"clarify": "clarify", "confirm": "confirm_interpretation",
                             "needs_input": "insufficient_data", "plan": "plan_search"})
    g.add_edge("clarify", "intake")
    g.add_edge("confirm_interpretation", "intake")
    g.add_conditional_edges("plan_search", route_after_plan,
                            {"approve": "approve_plan", "execute": "execute_tools"})
    g.add_edge("approve_plan", "execute_tools")
    g.add_conditional_edges("execute_tools", route_after_tools,
                            {"repair": "plan_search", "fatal": "insufficient_data", "continue": "dedupe_filter"})
    g.add_edge("dedupe_filter", "classify_relevance")
    g.add_conditional_edges("classify_relevance", route_coverage,
                            {"broaden": "broaden", "analyse": "fan_out", "empty": "insufficient_data"})
    g.add_edge("broaden", "execute_tools")
    g.add_conditional_edges("fan_out", dispatch_batches, ["analyse_batch"])
    g.add_edge("analyse_batch", "compute_metrics")
    g.add_edge("compute_metrics", "score_outlook")
    g.add_edge("score_outlook", "write_brief")
    g.add_edge("write_brief", "validate_brief")
    g.add_edge("validate_brief", "render")
    g.add_edge("insufficient_data", "render")
    g.add_edge("render", END)
    return g.compile(checkpointer=checkpointer or make_checkpointer(), store=store or InMemoryStore())


def run_config(thread_id: str, user_id: str = "default") -> dict:
    return {"configurable": {"thread_id": thread_id, "user_id": user_id},
            "max_concurrency": config.MAX_PARALLEL_BATCHES, "recursion_limit": 100}
