"""Posting normalisation, fingerprint dedupe and location/work-mode filters (spec §7.6)."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Iterable, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from scout.schemas import HiringRequest, Posting

_UNKNOWN_COMPANY = {"", "unknown", "n/a", "na", "none", "confidential", "not disclosed"}
_COMPANY_SUFFIX = re.compile(
    r"\b(private limited|pvt\.? ltd\.?|pvt|ltd\.?|limited|inc\.?|incorporated|llc|llp|plc|"
    r"corp\.?|corporation|co\.?|gmbh|s\.a\.?)$")

# Each group is a set of equivalent names (lowercase).
_LOCATION_ALIAS_GROUPS: list[set[str]] = [
    {"bangalore", "bengaluru"}, {"bombay", "mumbai"}, {"gurgaon", "gurugram"},
    {"madras", "chennai"}, {"calcutta", "kolkata"}, {"poona", "pune"},
    {"new delhi", "delhi"}, {"nyc", "new york city", "new york"},
]
US_STATES: dict[str, str] = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca",
    "colorado": "co", "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga",
    "hawaii": "hi", "idaho": "id", "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks",
    "kentucky": "ky", "louisiana": "la", "maine": "me", "maryland": "md", "massachusetts": "ma",
    "michigan": "mi", "minnesota": "mn", "mississippi": "ms", "missouri": "mo", "montana": "mt",
    "nebraska": "ne", "nevada": "nv", "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm",
    "new york": "ny", "north carolina": "nc", "north dakota": "nd", "ohio": "oh", "oklahoma": "ok",
    "oregon": "or", "pennsylvania": "pa", "rhode island": "ri", "south carolina": "sc",
    "south dakota": "sd", "tennessee": "tn", "texas": "tx", "utah": "ut", "vermont": "vt",
    "virginia": "va", "washington": "wa", "west virginia": "wv", "wisconsin": "wi", "wyoming": "wy",
    "district of columbia": "dc",
}
_REMOTE_RE = re.compile(r"\b(remote|work from home|wfh|telecommut\w*|home[- ]based)\b", re.I)
_HYBRID_RE = re.compile(r"\bhybrid\b", re.I)
_FULLY_REMOTE_RE = re.compile(r"\b(fully remote|100% remote|remote only)\b", re.I)


# ---------------------------------------------------------------- text helpers
def norm_text(s: Optional[str]) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"<[^>]+>", " ", s)                      # Adzuna excerpts may contain tags
    s = re.sub(r"[^\w\s+#.]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def clean_company(name: Optional[str]) -> Optional[str]:
    """Display company or None when missing/'Unknown'."""
    value = re.sub(r"\s+", " ", (name or "")).strip()
    return None if value.lower() in _UNKNOWN_COMPANY else value


def norm_company(name: Optional[str]) -> Optional[str]:
    """Normalised employer key used for distinct counts and rankings."""
    cleaned = clean_company(name)
    if cleaned is None:
        return None
    key = norm_text(cleaned).replace(".", "")
    prev = None
    while prev != key:
        prev, key = key, _COMPANY_SUFFIX.sub("", key).strip(" ,.")
    return key or None


def _parse_predicted(value: object) -> Optional[bool]:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(int(value))
    s = str(value).strip().lower()
    if s in {"1", "true", "yes"}:
        return True
    if s in {"0", "false", "no"}:
        return False
    return None


def _num(value: object) -> Optional[float]:
    try:
        return None if value in (None, "") else float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def normalize_raw(raw: dict, retrieved_at: str) -> dict:
    """Adzuna result -> Posting fields (without ``query_round``, which execute_tools adds)."""
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    category = raw.get("category") or {}
    return {
        "id": str(raw.get("id", "")),
        "title": re.sub(r"<[^>]+>", "", str(raw.get("title") or "")).strip(),
        "company": clean_company(company.get("display_name") if isinstance(company, dict) else None),
        "location_display": location.get("display_name") if isinstance(location, dict) else None,
        "location_area": [str(a) for a in (location.get("area") or [])] if isinstance(location, dict) else [],
        "created": raw.get("created"),
        "description": re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", str(raw.get("description") or ""))).strip(),
        "category": category.get("label") if isinstance(category, dict) else None,
        "salary_min": _num(raw.get("salary_min")),
        "salary_max": _num(raw.get("salary_max")),
        "salary_is_predicted": _parse_predicted(raw.get("salary_is_predicted")),
        "contract_type": raw.get("contract_type"),
        "contract_time": raw.get("contract_time"),
        "redirect_url": clean_url(str(raw.get("redirect_url") or "")),
        "retrieved_at": retrieved_at,
    }


def clean_url(url: str) -> str:
    """Drop tracking and credential query params: Adzuna puts the app_id in ``utm_source``."""
    if not url:
        return ""
    parts = urlsplit(url)
    keep = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
            if not k.lower().startswith("utm_") and k.lower() not in {"app_id", "app_key"}]
    return urlunsplit(parts._replace(query=urlencode(keep)))


# ---------------------------------------------------------------- dedupe
def fingerprint(p: Posting) -> tuple[str, str, str, str]:
    desc_hash = hashlib.sha1(norm_text(p.description)[:200].encode("utf-8")).hexdigest()
    return (norm_text(p.title), norm_company(p.company) or "", norm_text(p.location_display), desc_hash)


def find_duplicates(postings: dict[str, Posting], already_excluded: dict[str, str]) -> dict[str, str]:
    """Return {id: 'duplicate_of:<id>'} for content duplicates not yet excluded.

    Provider-ID duplicates are already collapsed by the dict key. The canonical copy is the
    earliest (query_round, id), so the result is stable across broadening rounds.
    Never merges on title alone: the fingerprint includes company, location and description.
    """
    seen: dict[tuple, str] = {}
    out: dict[str, str] = {}
    for p in sorted(postings.values(), key=lambda x: (x.query_round, x.id)):
        reason = already_excluded.get(p.id)
        if reason and not reason.startswith("duplicate_of:"):
            continue
        fp = fingerprint(p)
        if fp in seen:
            if p.id not in already_excluded:
                out[p.id] = f"duplicate_of:{seen[fp]}"
        else:
            seen[fp] = p.id
    return out


# ---------------------------------------------------------------- location
def location_aliases(name: str) -> set[str]:
    n = norm_text(name).replace(".", "")
    out = {n}
    for group in _LOCATION_ALIAS_GROUPS:
        if n in group:
            out |= group
    if n in US_STATES:
        out.add(US_STATES[n])
    for state, abbr in US_STATES.items():
        if n == abbr:
            out.add(state)
    return {a for a in out if a}


def primary_component(location: Optional[str]) -> str:
    """Most specific part of 'Austin, Texas' -> 'Austin'."""
    return (location or "").split(",")[0].strip()


def same_place(a: Optional[str], b: Optional[str]) -> bool:
    """True when two location strings name the same primary place (alias-aware)."""
    if not a or not b:
        return False
    return bool(location_aliases(primary_component(a)) & location_aliases(primary_component(b)))


def _has_term(haystack: str, term: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(term)}(?!\w)", haystack) is not None


def location_matches(p: Posting, request: HiringRequest) -> bool:
    """Hard location filter. Country is already fixed by the API path."""
    if request.location_scope in {"country", "remote", "unknown"} or not request.location:
        return True
    targets = location_aliases(primary_component(request.location))
    fields = [norm_text(a).replace(".", "") for a in p.location_area]
    fields += [norm_text(part).replace(".", "") for part in (p.location_display or "").split(",")]
    for field in fields:
        if any(_has_term(field, t) for t in targets if len(t) > 2):
            return True
        if any(field == t for t in targets):          # 2-letter state codes: exact component only
            return True
    return False


def work_mode_matches(p: Posting, request: HiringRequest) -> bool:
    text = f"{p.title} {p.description}"
    if request.work_mode == "remote":
        return bool(_REMOTE_RE.search(text))
    if request.work_mode == "hybrid":
        return bool(_HYBRID_RE.search(text))
    if request.work_mode == "onsite":
        return not _FULLY_REMOTE_RE.search(text)
    return True


def filter_reasons(postings: Iterable[Posting], request: HiringRequest) -> dict[str, str]:
    out: dict[str, str] = {}
    for p in postings:
        if not location_matches(p, request):
            out[p.id] = "location_mismatch"
        elif not work_mode_matches(p, request):
            out[p.id] = f"work_mode_mismatch:{request.work_mode}"
    return out
