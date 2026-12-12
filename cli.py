"""Command-line runner (spec §17).

Examples:
  python cli.py "Data Analyst, Bangalore" --out samples/clear
  python cli.py "Engineer, Texas" --out samples/ambiguous               # answers prompted interactively
  python cli.py "Engineer, Texas" --answers '[["Civil", "Austin"]]'       # scripted answers, one per pause
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.types import Command

from scout import config
from scout.redact import install_log_redaction, redact


def ask_plan_edit(plan: dict) -> object:
    print("\nSearch plan:", json.dumps(plan, indent=2))
    raw = input("Press Enter to approve, or type comma-separated title variants to replace them: ").strip()
    return raw or "approve"


def answer_interrupt(payload: dict, scripted: list) -> object:
    if scripted:
        value = scripted.pop(0)
        print(f"[scripted answer] {value}")
        return value
    kind = payload["type"]
    if kind == "clarify":
        return [input(q + " ") for q in payload["questions"]]
    if kind == "confirm":
        return input(payload["message"] + " ")
    if kind == "approve_plan":
        return ask_plan_edit(payload["plan"])
    raise ValueError(f"unknown interrupt type: {kind}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout: hiring request -> market brief")
    ap.add_argument("request", help='e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--out", help="output directory (default runs/<timestamp>)")
    ap.add_argument("--answers", help="JSON list of resume values, one per pause")
    ap.add_argument("--thread", default=None, help="thread id (default: random)")
    ap.add_argument("--user", default="cli-user", help="user id for stored preferences")
    ap.add_argument("--no-cache", action="store_true", help="bypass the Adzuna disk cache")
    ap.add_argument("--plan-approval", action="store_true", help="pause to approve/edit the search plan")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    install_log_redaction()
    if args.plan_approval:
        config.SCOUT_PLAN_APPROVAL = True

    from scout import jobs
    from scout.graph import build_graph, run_config
    from scout.render import usage_summary, write_artifacts

    if args.no_cache:
        jobs.set_adzuna(jobs.AdzunaClient(config.ADZUNA_APP_ID, config.ADZUNA_APP_KEY, use_cache=False))
    scripted = json.loads(args.answers) if args.answers else []
    graph = build_graph()
    cfg = run_config(args.thread or uuid.uuid4().hex, args.user)

    try:
        out = graph.invoke({"raw_request": args.request}, cfg)
        while "__interrupt__" in out:
            payload = out["__interrupt__"][0].value
            out = graph.invoke(Command(resume=answer_interrupt(payload, scripted)), cfg)
    except KeyboardInterrupt:
        print("\nAborted.")
        return 130
    except Exception as exc:  # noqa: BLE001 - last-resort report without leaking credentials
        print(f"Run failed: {redact(exc)}", file=sys.stderr)
        return 2

    result = out.get("result")
    if result is None:
        print("Run ended without a result:", out.get("errors"))
        return 1
    out_dir = Path(args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S"))
    write_artifacts(result, out_dir, out.get("qa_log") or [], out.get("usage") or [])
    usage = usage_summary(out.get("usage") or [])
    print(f"\nStatus: {result.status}  ->  {out_dir.resolve()}")
    if hasattr(result, "hiring_outlook"):
        print(f"Outlook: {result.hiring_outlook.label} ({result.hiring_outlook.confidence})")
    else:
        print(result.explanation)
    cost = f"~${usage['est_cost_usd']}" if usage["est_cost_usd"] is not None else "n/a"
    print(f"LLM calls: {usage['llm_calls']}, tokens in/out: {usage['llm_input_tokens']}/"
          f"{usage['llm_output_tokens']}, est. cost: {cost}; Adzuna network calls: {usage['api_network_calls']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
