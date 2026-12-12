"""Shared helpers for paid evals: load gold rows, run the real relevance/extraction steps, score."""
from __future__ import annotations

import json
from pathlib import Path

from scout.nodes.analyse import analyse_batch
from scout.nodes.search import _classify_batch
from scout.schemas import HiringRequest, Posting
from scout.skills import canonical

DATASETS = Path(__file__).resolve().parent / "datasets"


def load_jsonl(name: str) -> list[dict]:
    path = DATASETS / name
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def to_posting(row: dict) -> Posting:
    return Posting(id=str(row["id"]), title=row["title"], company=row.get("company"), location_display=None,
                   location_area=[], created=None, description=row.get("description") or "", category=None,
                   salary_min=None, salary_max=None, salary_is_predicted=None, contract_type=None,
                   contract_time=None, redirect_url="", query_round=0, retrieved_at="")


def request_for(role: str) -> HiringRequest:
    return HiringRequest(role=role, role_family=None, location=None, location_scope="unknown", country_code=None,
                         currency=None, role_specificity="generic")


def classify(rows: list[dict]) -> tuple[dict[str, bool], list]:
    out, usage = {}, []
    for role in sorted({r["role"] for r in rows}):
        batch = [to_posting(r) for r in rows if r["role"] == role]
        res = _classify_batch(request_for(role), batch)
        out.update({pid: v.relevant for pid, v in res["found"].items()})
        usage += res["usage"]
    return out, usage


def extract(rows: list[dict], role: str = "") -> dict:
    return analyse_batch({"batch_postings": [to_posting(r) for r in rows], "request": request_for(role)})


def skill_keys(names) -> set[str]:
    keys = set()
    for n in names:
        c = canonical(n, n)
        if c:
            keys.add(c[0])
    return keys


def micro_f1(gold: dict[str, set[str]], pred: dict[str, set[str]]) -> dict:
    """Micro-F1 over unique (posting, canonical skill) pairs: 2TP / (2TP + FP + FN)."""
    tp = fp = fn = 0
    for pid, g in gold.items():
        p = pred.get(pid, set())
        tp += len(g & p)
        fp += len(p - g)
        fn += len(g - p)
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
    return {"tp": tp, "fp": fp, "fn": fn, "micro_f1": round(f1, 4),
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None}
