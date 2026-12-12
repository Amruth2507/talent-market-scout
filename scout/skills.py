"""Canonical skill names (spec §8 Skills).

Canonical *keys* are lowercase but keep ``+``, ``#`` and ``.`` so C, C++, C#, .NET and Node.js stay
distinct. Counting uses the key; the display name comes from the alias table or a title-cased form.
"""
from __future__ import annotations

import re
from typing import Optional

# alias (lowercased) -> canonical display name
_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "psql": "PostgreSQL",
    "ms excel": "Excel", "microsoft excel": "Excel", "excel": "Excel", "advanced excel": "Excel",
    "powerbi": "Power BI", "power bi": "Power BI", "microsoft power bi": "Power BI",
    "js": "JavaScript", "javascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "golang": "Go",
    "py": "Python", "python": "Python", "python3": "Python",
    "sql": "SQL", "mysql": "MySQL", "ms sql": "SQL Server", "mssql": "SQL Server",
    "sql server": "SQL Server", "t-sql": "T-SQL", "pl/sql": "PL/SQL", "nosql": "NoSQL",
    "mongodb": "MongoDB", "mongo": "MongoDB",
    "r": "R", "java": "Java", "scala": "Scala", "kotlin": "Kotlin", "rust": "Rust", "ruby": "Ruby",
    "c": "C", "c++": "C++", "cpp": "C++", "c#": "C#", "csharp": "C#",
    ".net": ".NET", "dotnet": ".NET", "asp.net": "ASP.NET",
    "node": "Node.js", "node.js": "Node.js", "nodejs": "Node.js",
    "react": "React", "react.js": "React", "reactjs": "React",
    "angular": "Angular", "vue": "Vue.js", "vue.js": "Vue.js",
    "aws": "AWS", "amazon web services": "AWS", "gcp": "GCP", "google cloud": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "tableau": "Tableau", "looker": "Looker", "qlik": "Qlik", "qlikview": "Qlik",
    "spark": "Spark", "apache spark": "Spark", "pyspark": "PySpark",
    "hadoop": "Hadoop", "kafka": "Kafka", "apache kafka": "Kafka", "airflow": "Airflow",
    "snowflake": "Snowflake", "databricks": "Databricks", "dbt": "dbt", "etl": "ETL",
    "docker": "Docker", "kubernetes": "Kubernetes", "k8s": "Kubernetes",
    "git": "Git", "linux": "Linux", "sap": "SAP", "salesforce": "Salesforce",
    "pandas": "pandas", "numpy": "NumPy", "scikit-learn": "scikit-learn", "sklearn": "scikit-learn",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch",
    "machine learning": "Machine Learning", "ml": "Machine Learning",
    "statistics": "Statistics", "data visualisation": "Data Visualization",
    "data visualization": "Data Visualization",
    "autocad": "AutoCAD", "solidworks": "SolidWorks", "matlab": "MATLAB", "revit": "Revit",
    "communication": "Communication", "communication skills": "Communication",
}
_GO_CONTEXT = re.compile(
    r"\bgolang\b|\bgo\s*(lang|programming|developer|language|code)\b|\bprogramming\b|\blanguages?\b"
    r"|\bgo\b\s*[,/|&]|[,/|&]\s*\bgo\b|\(go\)", re.I)


def _key(text: str) -> str:
    s = re.sub(r"\s+", " ", text.strip().lower())
    return s.strip(" \t,;:!?\"'()[]{}*-").rstrip(".") if not s.startswith(".") else s.rstrip(" ,;:")


def canonical(skill: str, span: str = "") -> Optional[tuple[str, str]]:
    """Return ``(key, display)`` or ``None`` when the mention should be dropped.

    'go' is only accepted as the Go language when the span is a programming context.
    """
    key = _key(skill)
    if not key:
        return None
    if key == "go":
        return ("go", "Go") if _GO_CONTEXT.search(span or "") else None
    if key in _ALIASES:
        display = _ALIASES[key]
        return display.lower(), display
    original = skill.strip()
    display = original if (original.isupper() and len(original) <= 5) else key.title()
    return key, display


def mention_supported(skill: str, span: str, text: str) -> bool:
    """Span appears verbatim (case-insensitive, whitespace-normalised) in ``text`` and names the skill."""
    norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()  # noqa: E731
    span_n, text_n = norm(span), norm(text)
    if not span_n or span_n not in text_n:
        return False
    canon = canonical(skill, span)
    if canon is None:
        return False
    key = canon[0]
    names = {norm(skill), key} | {a for a, d in _ALIASES.items() if d.lower() == key}
    return any(_contains_term(span_n, n) for n in names if n)


def _contains_term(haystack: str, term: str) -> bool:
    # Boundaries that respect symbols: 'c' must not match inside 'c++' and vice versa.
    pattern = rf"(?<![\w+#.]){re.escape(term)}(?![\w+#])"
    return re.search(pattern, haystack) is not None


def slug(key: str) -> str:
    """Metric-ID-safe slug that keeps C / C++ / C# / .NET distinct."""
    s = key.replace("+", "plus").replace("#", "sharp").replace(".", "dot")
    return re.sub(r"[^a-z0-9]+", "_", s).strip("_") or "skill"
