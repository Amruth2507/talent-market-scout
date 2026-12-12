"""execute_tools, dedupe_filter, classify_relevance, broaden (spec §7.5-§7.8)."""
from __future__ import annotations

import time
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables.config import ContextThreadPoolExecutor
from pydantic import ValidationError

from scout import config
from scout.jobs import AdzunaAuthError, AdzunaError, search_jobs
from scout.llm import LLMError, get_client, load_prompt
from scout.nodes.common import (UNTRUSTED_NOTE, base_window, chunks, max_window, request_json,
                                wrap_ad)
from scout.nodes.plan import default_call, normalise_ai, search_rules
from scout.normalize import filter_reasons, find_duplicates, norm_text, same_place
from scout.schemas import (HiringRequest, Posting, QueryRecord, RelevanceBatch, RelevanceVerdict,
                           UsageRecord)


# ---------------------------------------------------------------- execute_tools
def _int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _fingerprint(args: dict) -> tuple:
    return (str(args.get("country", "")).lower(), args.get("search_mode", "title_only"),
            norm_text(str(args.get("what", ""))), norm_text(str(args.get("where", ""))),
            _int(args.get("max_days_old")), args.get("sort_by", "date"))


def _record_fp(q: QueryRecord) -> tuple:
    return (q.country_code, q.search_mode, norm_text(q.what), norm_text(q.where), q.max_days_old, q.sort_by)


def validate_call(tc: dict, req: HiringRequest, round_index: int) -> tuple[Optional[str], dict]:
    """Return (reason_if_invalid, normalised_args)."""
    if tc.get("name") != "search_jobs":
        return f"unknown tool '{tc.get('name')}'", {}
    try:
        args = search_jobs.args_schema.model_validate(tc.get("args") or {}).model_dump()
    except ValidationError as exc:
        return f"invalid arguments: {exc.errors()[0].get('msg', 'schema error')}", {}
    args["country"] = str(args["country"]).strip().lower()
    args["what"] = str(args["what"]).strip()
    args["where"] = str(args["where"]).strip()
    if not args["what"]:
        return "empty 'what'", args
    if args["country"] != (req.country_code or ""):
        return f"country '{args['country']}' does not match the request ('{req.country_code}')", args
    where = args["where"]
    if req.location_scope in ("country", "remote", "unknown"):
        country_names = {norm_text(config.COUNTRY_NAMES.get(req.country_code or "", "")), req.country_code or ""}
        ok = not where or norm_text(where) in country_names or same_place(where, req.location)
    else:
        ok = same_place(where, req.location)
    if not ok:
        return f"geography '{where}' is outside the request ('{req.location}')", args
    days = args["max_days_old"]
    limit = max_window(req, round_index)
    if days < 1 or days > limit:
        return f"max_days_old={days} exceeds the allowed window ({limit} days) for round {round_index}", args
    if round_index == 0:
        if args["search_mode"] != "title_only" or args["sort_by"] != "date":
            return "round 0 must use search_mode='title_only' and sort_by='date'", args
        if days != base_window(req):
            return f"round 0 must use max_days_old={base_window(req)}", args
    elif round_index == 1 and args["search_mode"] != "title_only":
        return "broadening round 1 must use search_mode='title_only'", args
    return None, args


def execute_tools(state: dict) -> dict:
    if state.get("fatal_error"):
        return {}
    req: HiringRequest = state["request"]
    round_index = state.get("round_index", 0)
    last_ai = next((m for m in reversed(state.get("messages") or []) if isinstance(m, AIMessage)), None)
    calls = list(last_ai.tool_calls) if last_ai else []
    executed = {_record_fp(q) for q in state.get("query_history") or [] if q.outcome in ("ok", "empty")}
    known_ids = set(state.get("postings") or {})

    messages, records, invalid, warnings, usage = [], [], [], [], []
    new_postings: dict[str, Posting] = {}
    fatal: Optional[str] = None

    def record(tc_id: str, args: dict, outcome: str, error: Optional[str] = None, **kw) -> None:
        records.append(QueryRecord(
            round=round_index, tool_call_id=tc_id, what=str(args.get("what", "")),
            where=str(args.get("where", "")), country_code=str(args.get("country", "")),
            max_days_old=_int(args.get("max_days_old")),
            search_mode=args.get("search_mode", "title_only") if args.get("search_mode") in ("title_only", "keywords") else "title_only",
            sort_by=str(args.get("sort_by", "date")), pages_fetched=kw.get("pages", 0),
            results_returned=kw.get("returned", 0), provider_total=kw.get("total", 0),
            retrieved_at=kw.get("retrieved_at", ""), from_cache=kw.get("from_cache", False),
            outcome=outcome, error=error))

    for tc in calls:
        tc_id = tc.get("id") or "missing_id"
        raw_args = dict(tc.get("args") or {})
        if fatal:
            messages.append(ToolMessage(content=f"not executed: {fatal}", tool_call_id=tc_id,
                                        name="search_jobs", status="error"))
            record(tc_id, raw_args, "failed", "not executed after credential failure")
            continue
        reason, args = validate_call(tc, req, round_index)
        if reason:
            invalid.append(f"{raw_args}: {reason}")
            messages.append(ToolMessage(content=f"error: {reason}", tool_call_id=tc_id,
                                        name=str(tc.get("name") or "search_jobs"), status="error"))
            record(tc_id, raw_args, "invalid_args", reason)
            continue
        fp = _fingerprint(args)
        if fp in executed:
            messages.append(ToolMessage(content="skipped: already searched", tool_call_id=tc_id, name="search_jobs"))
            record(tc_id, args, "skipped_duplicate")
            continue
        executed.add(fp)
        start = time.perf_counter()
        try:
            msg = search_jobs.invoke({"name": "search_jobs", "args": args, "id": tc_id, "type": "tool_call"})
        except AdzunaAuthError as exc:
            fatal = str(exc)
            messages.append(ToolMessage(content=f"credential error: {exc}", tool_call_id=tc_id,
                                        name="search_jobs", status="error"))
            record(tc_id, args, "failed", str(exc))
            continue
        except AdzunaError as exc:
            warnings.append(f"Search '{args['what']}' failed after retries: {exc}")
            messages.append(ToolMessage(content=f"failed after retries: {exc}", tool_call_id=tc_id,
                                        name="search_jobs", status="error"))
            record(tc_id, args, "failed", str(exc))
            continue
        artifact = msg.artifact or {}
        meta = artifact.get("meta") or {}
        fresh = 0
        for item in artifact.get("postings") or []:
            if item["id"] in known_ids or item["id"] in new_postings:
                continue
            new_postings[item["id"]] = Posting(**item, query_round=round_index)
            fresh += 1
        returned = len(artifact.get("postings") or [])
        if meta.get("partial_failure"):
            warnings.append(f"Search '{args['what']}' returned partial results: {meta.get('error')}")
        # ToolMessage stored WITHOUT the artifact: no raw API data in state.
        messages.append(ToolMessage(content=f"{msg.content} new_ids={fresh}", tool_call_id=tc_id, name="search_jobs"))
        record(tc_id, args, "ok" if returned else "empty", meta.get("error"), pages=meta.get("pages_fetched", 0),
               returned=returned, total=int(meta.get("total", 0) or 0),
               retrieved_at=meta.get("retrieved_at", ""), from_cache=bool(meta.get("from_cache")))
        usage.append(UsageRecord(node="execute_tools", kind="api",
                                 model_or_endpoint=f"adzuna:/jobs/{args['country']}/search",
                                 calls=0 if meta.get("from_cache") else max(1, meta.get("pages_fetched", 0)),
                                 seconds=round(time.perf_counter() - start, 3)))

    update: dict[str, Any] = {"messages": messages, "postings": new_postings, "query_history": records,
                              "invalid_tool_calls": invalid, "usage": usage, "warnings": warnings}
    if fatal:
        update.update(fatal_error=fatal, errors=[fatal])
    return update


# ---------------------------------------------------------------- dedupe_filter
def dedupe_filter(state: dict) -> dict:
    postings: dict[str, Posting] = state.get("postings") or {}
    excluded: dict[str, str] = dict(state.get("excluded") or {})
    relevance = state.get("relevance") or {}
    dupes = find_duplicates(postings, excluded)
    excluded.update(dupes)
    pending = [p for pid, p in postings.items() if pid not in excluded and pid not in relevance]
    filtered = filter_reasons(pending, state["request"])
    return {"excluded": {**dupes, **filtered}}


# ---------------------------------------------------------------- classify_relevance
def _relevance_messages(req: HiringRequest, batch: list[Posting], feedback: str = "") -> list:
    ads = "\n".join(wrap_ad(p, config.RELEVANCE_EXCERPT_CHARS) for p in batch)
    ids = ", ".join(p.id for p in batch)
    return [SystemMessage(load_prompt("relevance")),
            HumanMessage(f"Hiring request:\n{request_json(req)}\n\n{UNTRUSTED_NOTE}\n\n{ads}\n\n"
                         f"Return exactly one verdict for each of these IDs: {ids}.{feedback}")]


def reconcile(expected: list[str], returned: list[Any]) -> tuple[dict[str, Any], list[str], list[str]]:
    """Map id -> item for expected IDs. Returns (found, missing_ids, notes)."""
    exp = set(expected)
    found: dict[str, Any] = {}
    notes: list[str] = []
    for item in returned:
        if item.id not in exp:
            notes.append(f"unexpected id {item.id}")
        elif item.id in found:
            notes.append(f"duplicate id {item.id}")
        else:
            found[item.id] = item
    return found, [i for i in expected if i not in found], notes


def _classify_batch(req: HiringRequest, batch: list[Posting]) -> dict:
    client = get_client()
    ids = [p.id for p in batch]
    usage, notes, found = [], [], {}
    missing = ids
    for attempt in range(2):            # first pass + one retry for missing IDs
        sub = [p for p in batch if p.id in missing]
        fb = "" if attempt == 0 else " Earlier output skipped these IDs; classify every one of them."
        try:
            out, u = client.structured("classify_relevance", RelevanceBatch, _relevance_messages(req, sub, fb))
            usage.append(u)
        except LLMError as exc:
            notes.append(f"relevance batch error: {exc}")
            continue
        got, missing, n = reconcile([p.id for p in sub], out.verdicts)
        found.update(got)
        notes += n
        if not missing:
            break
    return {"found": found, "missing": [i for i in ids if i not in found], "usage": usage, "notes": notes}


def classify_relevance(state: dict) -> dict:
    req: HiringRequest = state["request"]
    postings: dict[str, Posting] = state.get("postings") or {}
    excluded = state.get("excluded") or {}
    relevance = state.get("relevance") or {}
    todo = sorted((p for pid, p in postings.items() if pid not in excluded and pid not in relevance),
                  key=lambda p: (p.query_round, p.id))
    if not todo:
        return {}
    batches = list(chunks(todo, config.RELEVANCE_BATCH_SIZE))
    with ContextThreadPoolExecutor(max_workers=config.MAX_PARALLEL_BATCHES) as pool:
        results = list(pool.map(lambda b: _classify_batch(req, b), batches))
    verdicts: dict[str, RelevanceVerdict] = {}
    new_excluded: dict[str, str] = {}
    usage, warnings = [], []
    for res in results:
        verdicts.update(res["found"])
        new_excluded.update({i: "relevance_unclassified" for i in res["missing"]})
        usage += res["usage"]
        if res["notes"]:
            warnings.append(f"Relevance reconciliation: {'; '.join(res['notes'][:5])}")
    if new_excluded:
        warnings.append(f"{len(new_excluded)} postings could not be classified for relevance and were excluded.")
    return {"relevance": verdicts, "excluded": new_excluded, "usage": usage, "warnings": warnings}


# ---------------------------------------------------------------- broaden
def broaden_possible(state: dict) -> bool:
    """False when no allowed expansion remains (round cap reached or the run hit a fatal error)."""
    return not state.get("fatal_error") and state.get("round_index", 0) < config.MAX_BROADEN_ROUNDS


def broaden(state: dict) -> dict:
    req: HiringRequest = state["request"]
    round_index = state.get("round_index", 0) + 1
    history = state.get("query_history") or []
    hist = "\n".join(f"- what='{q.what}' where='{q.where}' mode={q.search_mode} days={q.max_days_old} "
                     f"outcome={q.outcome} returned={q.results_returned}" for q in history) or "(none)"
    messages = [SystemMessage(load_prompt("broaden")),
                HumanMessage(f"Hiring request:\n{request_json(req)}\n\n{search_rules(req, round_index)}\n\n"
                             f"Searches already run (do not repeat):\n{hist}")]
    update: dict[str, Any] = {"round_index": round_index}
    try:
        raw, usage = get_client().with_tools("broaden", [search_jobs], messages)
        ai = normalise_ai(raw, config.MAX_BROADEN_CALLS)
        update["usage"] = [usage]
    except LLMError as exc:
        ai = normalise_ai(AIMessage(content=""), 0)
        update["warnings"] = [f"Broadening round {round_index}: model call failed ({exc})."]
    if not ai.tool_calls and round_index >= 2:
        # Deterministic fallback: widen the primary title's window (or keywords if the window is fixed).
        plan = state.get("plan")
        title = plan.title_variants[0] if plan else (req.role or "")
        call = (default_call(req, title, max_window(req, round_index), "keywords") if req.date_window_days
                else default_call(req, title, max_window(req, round_index)))
        ai = AIMessage(content=ai.content, id=ai.id, tool_calls=[call])
        update.setdefault("warnings", []).append(
            f"Broadening round {round_index}: no model proposal; widened the primary search by rule.")
    update["messages"] = [ai]
    return update
