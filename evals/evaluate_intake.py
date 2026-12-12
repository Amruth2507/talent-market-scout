"""Intake routing eval (spec §14): no over-asking, correct pauses. PAID: calls the configured LLM.

Calls the intake node directly (no Adzuna calls). For 'vague' cases the given answers are fed as
clarification rounds and the expected route after the budget is 'confirm'.

Run: python evals/evaluate_intake.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scout.nodes.clarify import pair  # noqa: E402
from scout.nodes.intake import intake  # noqa: E402
from scout.schemas import QA  # noqa: E402


def route(case: dict) -> tuple[str, list[str]]:
    state: dict = {"raw_request": case["request"], "qa_log": [], "clarification_count": 0}
    for rnd, answers in enumerate(case.get("answers", []), 1):
        upd = intake(state)
        if upd.get("intake_decision") != "clarify":
            return upd.get("intake_decision", "?"), upd.get("pending_questions", [])
        qa = [QA(question=q, answer=a, round=rnd) for q, a in pair(upd["pending_questions"], answers)]
        state = {**state, "request": upd["request"], "qa_log": state["qa_log"] + qa, "clarification_count": rnd}
    upd = intake(state)
    return upd.get("intake_decision", "?"), upd.get("pending_questions", []) or [upd.get("confirm_prompt") or ""]


def main() -> int:
    cases = [json.loads(line) for line in (ROOT / "evals/datasets/intake_cases.jsonl").read_text().splitlines() if line]
    rows, correct = [], 0
    for case in cases:
        got, questions = route(case)
        ok = got == case["expected"]
        correct += ok
        rows.append({"id": case["id"], "request": case["request"], "expected": case["expected"], "got": got,
                     "ok": ok, "questions": questions})
        print(f"{'PASS' if ok else 'FAIL'}  {case['id']:<8} expected={case['expected']:<8} got={got}")
    report = {"intake_route_accuracy": correct / len(cases), "n": len(cases), "gate": 1.0, "cases": rows}
    out = ROOT / "evals/results/evaluation_report.json"
    existing = json.loads(out.read_text()) if out.exists() else {}
    existing["intake"] = report
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(existing, indent=2))
    print(f"\nRoute accuracy: {correct}/{len(cases)} (gate 100%) -> {out}")
    return 0 if correct == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
