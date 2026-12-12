"""fan_out + analyse_batch via the Send API (spec §7.9).

Relevant postings are chunked into EXTRACT_BATCH_SIZE batches; LangGraph runs them in parallel
(capped by ``max_concurrency`` in the run config) and ``merge_by_id`` merges the extractions.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from scout import config
from scout.llm import LLMError, get_client, load_prompt
from scout.metrics import relevant_ids
from scout.nodes.common import UNTRUSTED_NOTE, chunks, wrap_ad
from scout.nodes.search import reconcile
from scout.schemas import Extraction, ExtractionBatch, HiringRequest, Posting
from scout.skills import mention_supported


def fan_out(state: dict) -> dict:
    return {}


def dispatch_batches(state: dict) -> list[Send]:
    postings = state.get("postings") or {}
    ids = relevant_ids(postings, state.get("relevance") or {}, state.get("excluded") or {})
    return [Send("analyse_batch", {"batch_postings": [postings[i] for i in batch], "request": state["request"]})
            for batch in chunks(ids, config.EXTRACT_BATCH_SIZE)]


def _messages(req: HiringRequest, batch: list[Posting], feedback: str = "") -> list:
    ads = "\n".join(wrap_ad(p, with_company=False) for p in batch)
    ids = ", ".join(p.id for p in batch)
    return [SystemMessage(load_prompt("extract")),
            HumanMessage(f"Role being analysed: {req.role}\n\n{UNTRUSTED_NOTE}\n\n{ads}\n\n"
                         f"Return exactly one extraction for each of these IDs: {ids}.{feedback}")]


def verify_spans(ext: Extraction, p: Posting) -> tuple[Extraction, int]:
    """Drop skill mentions whose span is not verbatim in the title/excerpt or does not name the skill."""
    text = f"{p.title}\n{p.description}"
    kept = [s for s in ext.skills if mention_supported(s.skill, s.span, text)]
    return ext.model_copy(update={"skills": kept}), len(ext.skills) - len(kept)


def analyse_batch(payload: dict) -> dict:
    batch: list[Posting] = payload["batch_postings"]
    req: HiringRequest = payload["request"]
    by_id = {p.id: p for p in batch}
    client = get_client()
    found: dict[str, Extraction] = {}
    usage, notes = [], []
    missing = list(by_id)
    for attempt in range(2):           # first pass + one targeted retry for missing IDs
        sub = [by_id[i] for i in missing]
        fb = "" if attempt == 0 else " Earlier output skipped these IDs; return an extraction for every one."
        try:
            out, u = client.structured("analyse_batch", ExtractionBatch, _messages(req, sub, fb))
            usage.append(u)
        except LLMError as exc:
            notes.append(f"extraction error: {exc}")
            continue
        got, missing, n = reconcile([p.id for p in sub], out.extractions)
        found.update(got)
        notes += n
        if not missing:
            break

    extractions, dropped = {}, 0
    for pid, ext in found.items():
        ext, d = verify_spans(ext, by_id[pid])
        extractions[pid] = ext
        dropped += d
    failed = [i for i in by_id if i not in extractions]   # never treated as "skill absent"
    no_excerpt = sum(1 for p in batch if not p.description.strip())
    warnings = []
    if dropped:
        warnings.append(f"Dropped {dropped} skill mentions without verbatim support in the ad text.")
    if no_excerpt:
        warnings.append(f"{no_excerpt} postings had no excerpt (no_excerpt); analysed by title only.")
    if failed:
        warnings.append(f"Extraction failed for {len(failed)} postings after one retry.")
    if notes:
        warnings.append(f"Extraction reconciliation: {'; '.join(notes[:5])}")
    return {"extractions": extractions, "failed_extraction_ids": failed, "usage": usage, "warnings": warnings}
