"""Synthetic Adzuna-shaped postings for deterministic tests (clearly synthetic, not recorded data).

Record real fixtures with ``python scripts/record_fixtures.py`` once credentials are available.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

SKILL_POOL = ["SQL", "Python", "Excel", "Power BI", "Tableau", "PostgreSQL", "Statistics", "R"]


def raw_posting(pid: str, title: str, company: Optional[str], area: list[str], *,
                description: str = "", salary: Optional[tuple[float, float]] = None,
                predicted: object = "0", days_old: int = 3, category: str = "IT Jobs") -> dict:
    created = (datetime.now(timezone.utc) - timedelta(days=days_old)).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw = {
        "id": pid, "title": title, "description": description, "created": created,
        "company": {"display_name": company} if company is not None else {},
        "location": {"display_name": ", ".join(reversed(area[1:])) or area[0], "area": area},
        "category": {"label": category}, "redirect_url": f"https://www.adzuna.example/details/{pid}",
        "contract_time": "full_time",
    }
    if salary is not None:
        raw["salary_min"], raw["salary_max"] = salary
        raw["salary_is_predicted"] = predicted
    return raw


def data_analyst_bangalore(n_relevant: int = 55, n_irrelevant: int = 5) -> list[dict]:
    """Relevant 'Data Analyst' ads across 20 employers plus a few off-target titles."""
    area = ["India", "Karnataka", "Bangalore"]
    out = []
    for i in range(n_relevant):
        skills = [SKILL_POOL[(i + k) % len(SKILL_POOL)] for k in range(3)]
        desc = f"Role ref {i}: we need a data analyst with {skills[0]}, {skills[1]} and {skills[2]} experience."
        if i % 7 == 0:
            desc += " Postgres and PostgreSQL knowledge is a plus."
        salary = (600_000 + 20_000 * i, 900_000 + 20_000 * i) if i % 3 != 2 else None
        predicted = "1" if i % 5 == 4 else "0"
        title = "Senior Data Analyst" if i % 4 == 0 else "Data Analyst"
        out.append(raw_posting(f"da{i:03d}", title, f"Company {i % 20:02d} Pvt Ltd", area,
                               description=desc, salary=salary, predicted=predicted, days_old=i % 40))
    for j in range(n_irrelevant):
        out.append(raw_posting(f"xx{j:03d}", "Sales Executive", f"Retail {j}", area,
                               description="Sell products door to door.", days_old=2))
    return out


def civil_engineer_texas(n: int = 30) -> list[dict]:
    out = []
    for i in range(n):
        city = "Austin" if i % 2 == 0 else "Houston"
        out.append(raw_posting(f"ce{i:03d}", "Civil Engineer", f"Build Co {i % 9}", ["US", "Texas", city],
                               description="Civil engineer with AutoCAD and Revit skills.",
                               salary=(70_000 + 1000 * i, 90_000 + 1000 * i), predicted="0", days_old=i))
    return out


def large_set(n: int = 201) -> list[dict]:
    area = ["India", "Karnataka", "Bangalore"]
    return [raw_posting(f"lg{i:04d}", "Data Analyst", f"Firm {i % 40}", area,
                        description=f"Ref {i}: data analyst using {SKILL_POOL[i % len(SKILL_POOL)]} and Excel.",
                        salary=(500_000 + 1000 * i, 700_000 + 1000 * i), predicted="0", days_old=i % 25)
            for i in range(n)]
