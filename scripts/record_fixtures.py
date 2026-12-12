"""Day-1 live check (spec §15 step 1): confirm Adzuna round-0 parameters and save trimmed fixtures.

Calls page 1 for in/Bangalore 'Data Analyst' and us/Texas 'Engineer' with title_only + sort_by=date,
prints count, salary-field coverage and excerpt length, and writes trimmed responses (no
credentials, at most 10 results each) to tests/fixtures/recorded_<country>.json.

Run: python scripts/record_fixtures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scout import config  # noqa: E402
from scout.jobs import AdzunaClient  # noqa: E402

CASES = [("in", "Data Analyst", "Bangalore"), ("us", "Engineer", "Texas")]
KEEP = ("id", "title", "company", "location", "created", "description", "category", "salary_min",
        "salary_max", "salary_is_predicted", "contract_type", "contract_time", "redirect_url")


def main() -> int:
    client = AdzunaClient(config.ADZUNA_APP_ID, config.ADZUNA_APP_KEY, use_cache=False)
    for country, what, where in CASES:
        data, _, retrieved = client.fetch_page(country=country, page=1, what=what, where=where,
                                               max_days_old=config.BASE_WINDOW_DAYS, search_mode="title_only",
                                               sort_by="date")
        results = data.get("results") or []
        with_salary = sum(1 for r in results if r.get("salary_min") is not None)
        predicted = sum(1 for r in results if str(r.get("salary_is_predicted")) == "1")
        lens = sorted(len(r.get("description") or "") for r in results)
        print(f"{country}/{where} '{what}': count={data.get('count')} page1={len(results)} "
              f"with_salary={with_salary} predicted={predicted} "
              f"excerpt_len_median={lens[len(lens) // 2] if lens else 0}")
        trimmed = {"count": data.get("count"), "retrieved_at": retrieved,
                   "results": [{k: r.get(k) for k in KEEP if k in r} for r in results[:10]]}
        out = ROOT / f"tests/fixtures/recorded_{country}.json"
        out.write_text(json.dumps(trimmed, indent=2), encoding="utf-8")
        print(f"  saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
