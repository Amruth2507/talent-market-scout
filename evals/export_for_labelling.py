"""Export cached real Adzuna postings for hand labelling (spec §14: 20 labelled postings).

Reads the disk cache written by real runs (no API calls) and writes
evals/datasets/to_label.jsonl. Copy it to relevance_gold.jsonl / skills_gold.jsonl and fill in:
  * "role":     the hiring request role the posting was fetched for (e.g. "Data Analyst")
  * "relevant": true/false (your judgement)
  * "skills":   list of canonical skills you see in the title/excerpt (e.g. ["SQL", "Excel"])

Run: python evals/export_for_labelling.py --n 20 [--role "Data Analyst"]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scout import config  # noqa: E402
from scout.normalize import normalize_raw  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--role", default="", help="role to record on each row (fill per row if mixed)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    cache = ROOT / config.SCOUT_CACHE_DIR
    rows: dict[str, dict] = {}
    for f in sorted(cache.glob("*.json")):
        blob = json.loads(f.read_text(encoding="utf-8"))
        for raw in blob["data"].get("results") or []:
            p = normalize_raw(raw, blob["retrieved_at"])
            rows.setdefault(p["id"], p)
    if not rows:
        print(f"No cached postings under {cache}. Run the CLI against the live API first.")
        return 1
    picked = random.Random(args.seed).sample(sorted(rows.values(), key=lambda r: r["id"]), min(args.n, len(rows)))
    out = ROOT / "evals/datasets/to_label.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for p in picked:
            fh.write(json.dumps({"id": p["id"], "role": args.role, "title": p["title"], "company": p["company"],
                                 "description": p["description"], "relevant": None, "skills": []}) + "\n")
    print(f"Wrote {len(picked)} postings to {out}; label them, then save as relevance_gold.jsonl / skills_gold.jsonl.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
