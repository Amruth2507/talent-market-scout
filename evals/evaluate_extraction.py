"""Relevance precision and skill micro-F1 on hand-labelled real postings (spec §14). PAID.

Inputs (create with export_for_labelling.py, then label by hand):
  evals/datasets/relevance_gold.jsonl  rows: {id, role, title, company, description, relevant}
  evals/datasets/skills_gold.jsonl     rows: {id, role, title, company, description, skills: [...]}
Gates (directional): relevance precision >= 90%, skill micro-F1 >= 85%.

Run: python evals/evaluate_extraction.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evals.common import classify, extract, load_jsonl, micro_f1, skill_keys  # noqa: E402


def main() -> int:
    rel_rows = [r for r in load_jsonl("relevance_gold.jsonl") if r.get("relevant") is not None]
    skill_rows = load_jsonl("skills_gold.jsonl")
    if not rel_rows and not skill_rows:
        print("No labelled data. Run evals/export_for_labelling.py, label the rows, and save them as "
              "evals/datasets/relevance_gold.jsonl and skills_gold.jsonl.")
        return 1
    report: dict = {}
    if rel_rows:
        pred, _ = classify(rel_rows)
        tp = sum(1 for r in rel_rows if pred.get(str(r["id"])) and r["relevant"])
        fp = sum(1 for r in rel_rows if pred.get(str(r["id"])) and not r["relevant"])
        fn = sum(1 for r in rel_rows if not pred.get(str(r["id"])) and r["relevant"])
        missing = [r["id"] for r in rel_rows if str(r["id"]) not in pred]
        report["relevance"] = {"n": len(rel_rows), "tp": tp, "fp": fp, "fn": fn, "missing_ids": missing,
                               "precision": round(tp / (tp + fp), 4) if tp + fp else None,
                               "recall": round(tp / (tp + fn), 4) if tp + fn else None, "gate_precision": 0.90}
    if skill_rows:
        out = extract(skill_rows, skill_rows[0].get("role", ""))
        gold = {str(r["id"]): skill_keys(r["skills"]) for r in skill_rows}
        pred = {pid: skill_keys(m.skill for m in e.skills) for pid, e in out["extractions"].items()}
        report["skills"] = {"n": len(skill_rows), **micro_f1(gold, pred), "failed_ids": out["failed_extraction_ids"],
                            "gate_micro_f1": 0.85}
    path = ROOT / "evals/results/evaluation_report.json"
    existing = json.loads(path.read_text()) if path.exists() else {}
    existing["extraction"] = report
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
