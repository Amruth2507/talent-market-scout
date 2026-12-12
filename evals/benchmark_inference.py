"""Inference benchmark (spec §16). PAID: fresh model calls on cached postings, one run per config.

Configs: A = batch 20 / concurrency 1, B = batch 20 / concurrency 3, C = batch 50 / concurrency 3.
Measures wall time, tokens, estimated cost, missing IDs, retries, schema failures and skill
micro-F1 on the labelled subset (skills_gold.jsonl). Reject configs with lost IDs.

Input: evals/datasets/benchmark_postings.jsonl (up to 100 relevant postings; same row format as
to_label.jsonl - create with export_for_labelling.py --n 100).

Run: python evals/benchmark_inference.py
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.common import extract, load_jsonl, micro_f1, skill_keys  # noqa: E402

CONFIGS = {"A": (20, 1), "B": (20, 3), "C": (50, 3)}


def run_config(rows: list[dict], batch: int, workers: int) -> dict:
    chunks = [rows[i:i + batch] for i in range(0, len(rows), batch)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda c: extract(c, c[0].get("role", "")), chunks))
    wall = time.perf_counter() - start
    usage = [u for r in results for u in r["usage"]]
    exts = {pid: e for r in results for pid, e in r["extractions"].items()}
    failed = [pid for r in results for pid in r["failed_extraction_ids"]]
    costs = [u.est_cost_usd for u in usage if u.est_cost_usd is not None]
    gold = {str(r["id"]): skill_keys(r["skills"]) for r in load_jsonl("skills_gold.jsonl")}
    pred = {pid: skill_keys(m.skill for m in e.skills) for pid, e in exts.items() if pid in gold}
    return {"batch": batch, "concurrency": workers, "wall_s": round(wall, 2),
            "input_tokens": sum(u.input_tokens for u in usage), "output_tokens": sum(u.output_tokens for u in usage),
            "est_cost_usd": round(sum(costs), 4) if costs else None, "missing_ids": len(failed),
            "retries": sum(u.retries for u in usage),
            "schema_failures": sum(1 for r in results for w in r["warnings"] if "extraction error" in w),
            "skill_f1": micro_f1(gold, pred)["micro_f1"] if gold else None}


def main() -> int:
    rows = load_jsonl("benchmark_postings.jsonl")[:100]
    if not rows:
        print("Missing evals/datasets/benchmark_postings.jsonl (see module docstring).")
        return 1
    table = {name: run_config(rows, b, c) for name, (b, c) in CONFIGS.items()}
    passing = {k: v for k, v in table.items() if v["missing_ids"] == 0 and v["schema_failures"] == 0}
    choice = min(passing, key=lambda k: (table[k]["est_cost_usd"] or 0, table[k]["wall_s"])) if passing else None
    print("| Config | Batch | Concurrency | Wall s | In tok | Out tok | Cost $ | Missing | Retries | Schema fail | Skill F1 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for k, v in table.items():
        print(f"| {k} | {v['batch']} | {v['concurrency']} | {v['wall_s']} | {v['input_tokens']} | {v['output_tokens']} "
              f"| {v['est_cost_usd']} | {v['missing_ids']} | {v['retries']} | {v['schema_failures']} | {v['skill_f1']} |")
    print(f"\nCheapest passing config: {choice}")
    path = ROOT / "evals/results/evaluation_report.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing["benchmark"] = {"n_postings": len(rows), "configs": table, "chosen": choice}
    path.write_text(json.dumps(existing, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
