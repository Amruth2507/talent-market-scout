"""Typed graph state (spec §4) and its reducers.

Reducers:
  * ``merge_by_id``  - dicts keyed by posting ID; right wins. Parallel Send batches and
    broadening rounds therefore never double-count a posting.
  * ``append_list``  - logs that only grow (Q&A, queries, warnings, usage...). On resume LangGraph
    re-runs only the interrupted node, whose writes were never saved, so nothing duplicates.
  * ``add_messages`` - LangChain message list; a message with an existing ``id`` replaces it
    (used by approve_plan to rewrite pending tool calls).
Fields without a reducer are overwritten by the last node that writes them.
"""
from __future__ import annotations

from typing import Annotated, Literal, Optional, TypedDict

from langgraph.graph.message import add_messages

from scout.schemas import (QA, BriefDraft, Extraction, HiringRequest, InsufficientDataResult,
                           MarketBrief, Metric, OutlookResult, Posting, QueryRecord,
                           RelevanceVerdict, SearchPlan, UsageRecord)


def merge_by_id(left: Optional[dict], right: Optional[dict]) -> dict:
    """Merge dicts keyed by ID. Right wins."""
    out = dict(left or {})
    out.update(right or {})
    return out


def append_list(left: Optional[list], right: Optional[list]) -> list:
    return (left or []) + (right or [])


class ScoutState(TypedDict, total=False):
    # --- Request ---
    raw_request: str                                       # user's text, verbatim
    request: HiringRequest                                 # structured interpretation (intake)
    intake_decision: Literal["clear", "clarify", "confirm", "needs_input"]
    pending_questions: list[str]                           # generated BEFORE the clarify interrupt
    confirm_prompt: Optional[str]                          # neutral confirmation text
    qa_log: Annotated[list[QA], append_list]               # every question and answer
    clarification_count: int                               # clarify rounds completed
    assumptions: Annotated[list[str], append_list]         # defaults the agent applied
    # Implementation additions (documented in README "State fields"):
    defaults_applied: bool                                 # location widened after vague answers (§10 downgrade)
    stated_currency: Optional[str]                         # currency the user stated explicitly (saved to store)

    # --- Tool calling ---
    messages: Annotated[list, add_messages]                # AIMessages with tool calls + ToolMessages only
    tool_repair_count: int                                 # repair passes used (max MAX_TOOL_REPAIRS)
    invalid_tool_calls: list[str]                          # reasons from the last execute_tools

    # --- Plan ---
    plan: SearchPlan
    plan_approved: bool

    # --- Search ---
    round_index: int                                       # 0 = initial plan, 1..2 = broadenings
    query_history: Annotated[list[QueryRecord], append_list]
    postings: Annotated[dict[str, Posting], merge_by_id]   # normalised postings by provider ID
    relevance: Annotated[dict[str, RelevanceVerdict], merge_by_id]
    excluded: Annotated[dict[str, str], merge_by_id]       # id -> exclusion reason
    fatal_error: Optional[str]                             # e.g. credential failure

    # --- Analysis ---
    extractions: Annotated[dict[str, Extraction], merge_by_id]
    failed_extraction_ids: Annotated[list[str], append_list]

    # --- Results ---
    metrics: dict[str, Metric]
    outlook: OutlookResult
    brief_draft: Optional[BriefDraft]                      # LLM draft between write_brief and validate_brief
    result: MarketBrief | InsufficientDataResult
    usage: Annotated[list[UsageRecord], append_list]
    warnings: Annotated[list[str], append_list]
    errors: Annotated[list[str], append_list]
    status: Literal["running", "needs_input", "ok", "partial", "insufficient_data", "failed"]


class AnalyseBatchInput(TypedDict):
    """Payload of each ``Send('analyse_batch', ...)``."""
    batch_postings: list[Posting]
    request: HiringRequest
