"""Compare candidate models on this agent's own LLM tasks. Keys never printed."""
import json
import sys
import time
import traceback

ROOT = sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
from dotenv import load_dotenv  # noqa: E402

load_dotenv(f"{ROOT}/.env")

from evals.common import extract, classify  # noqa: E402
from evals.evaluate_intake import route  # noqa: E402
from scout.llm import LangChainLLM, set_client  # noqa: E402
from scout.nodes.plan import plan_search  # noqa: E402
from scout.schemas import HiringRequest  # noqa: E402

CASES = [json.loads(l) for l in open(f"{ROOT}/evals/datasets/intake_cases.jsonl") if l.strip()]
ROWS = [
    {"id": "p1", "role": "Data Analyst", "title": "Data Analyst", "company": "Acme",
     "description": "We need a Data Analyst skilled in SQL, Python and Power BI to build dashboards and "
                    "run A/B tests. Experience with Excel and stakeholder reporting required."},
    {"id": "p2", "role": "Data Analyst", "title": "Senior Data Analyst - Tableau", "company": "Beta",
     "description": "Own Tableau reporting, write complex SQL in Snowflake, model data with dbt. "
                    "Statistics background preferred."},
    {"id": "p3", "role": "Data Analyst", "title": "Delivery Driver", "company": "Gamma",
     "description": "Drive company van to deliver parcels. Valid driving licence required."},
]
GOLD = {"p1": {"sql", "python", "power bi", "excel", "a/b testing"}, "p2": {"tableau", "sql", "snowflake", "dbt", "statistics"}}


def run(model: str) -> dict:
    client = LangChainLLM(model=model, fallback="")
    set_client(client)
    out = {"model": model, "errors": []}
    t0 = time.time()
    ok = 0
    fails = []
    for c in CASES:
        try:
            got, _ = route(c)
        except Exception as e:  # noqa: BLE001
            got = f"ERR:{type(e).__name__}"
            out["errors"].append(f"intake {c['id']}: {type(e).__name__}: {str(e)[:160]}")
        ok += got == c["expected"]
        if got != c["expected"]:
            fails.append(f"{c['id']}->{got}")
    out["intake"] = f"{ok}/{len(CASES)}"
    out["intake_fails"] = fails
    out["intake_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    try:
        rel, _ = classify(ROWS)
        out["relevance"] = "ok" if rel == {"p1": True, "p2": True, "p3": False} else f"wrong {rel}"
    except Exception as e:  # noqa: BLE001
        out["relevance"] = f"ERR {type(e).__name__}"
        out["errors"].append(f"relevance: {str(e)[:200]}")
    out["relevance_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    try:
        res = extract(ROWS[:2], "Data Analyst")
        got = {}
        for a in (res.get("extractions") or {}).values():
            got[a.id] = {m.skill.lower() for m in a.skills}
        if res.get("failed_extraction_ids"):
            out["errors"].append(f"extract failed ids {res['failed_extraction_ids']}")
        out["extract_raw"] = {k: sorted(v) for k, v in got.items()}
        out["extract"] = "ok" if set(got) == {"p1", "p2"} else f"missing {set(GOLD) - set(got)}"
    except Exception as e:  # noqa: BLE001
        out["extract"] = f"ERR {type(e).__name__}"
        out["errors"].append(f"extract: {traceback.format_exc()[-300:]}")
    out["extract_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    try:
        req = HiringRequest(role="Data Analyst", role_family="data", location="Bangalore",
                            location_scope="city", country_code="in", currency="INR", role_specificity="specialised")
        upd = plan_search({"request": req, "round_index": 0, "messages": []})
        if upd.get("fatal_error"):
            out["tools"] = "ERR " + upd["fatal_error"][:150]
        else:
            ai = upd["messages"][0]
            fallback = any("default" in w for w in upd.get("warnings", []))
            out["tools"] = f"{len(ai.tool_calls)} calls" + (" (DEFAULT FALLBACK)" if fallback else "")
            out["tool_args"] = [tc["args"] for tc in ai.tool_calls][:3]
    except Exception as e:  # noqa: BLE001
        out["tools"] = f"ERR {type(e).__name__}"
        out["errors"].append(f"tools: {str(e)[:200]}")
    out["tools_s"] = round(time.time() - t0, 1)
    return out


if __name__ == "__main__":
    for m in sys.argv[2:]:
        try:
            r = run(m)
        except Exception as e:  # noqa: BLE001
            r = {"model": m, "fatal": f"{type(e).__name__}: {str(e)[:200]}"}
        print(json.dumps(r, default=str), flush=True)
