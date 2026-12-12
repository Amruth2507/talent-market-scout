"""Environment variables and every CONFIGURABLE threshold (spec §3).

Modules read flags through this module (``config.X``) so tests can monkeypatch them.
"""
from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name)
    return default if not raw else raw.lower() in {"1", "true", "yes", "on"}


# --- Credentials / models (never logged; see redact.py) ---
ADZUNA_APP_ID = _env("ADZUNA_APP_ID")
ADZUNA_APP_KEY = _env("ADZUNA_APP_KEY")
LLM_MODEL = _env("LLM_MODEL", "anthropic:claude-opus-5-5")
LLM_FALLBACK_MODEL = _env("LLM_FALLBACK_MODEL")
# Optional sampling/effort knobs. Left unset by default: current Claude models reject
# non-default temperature, so it is sent only when explicitly configured (spec §12 "where supported").
LLM_TEMPERATURE = _env("LLM_TEMPERATURE")
LLM_EFFORT = _env("LLM_EFFORT")
LLM_MAX_TOKENS = int(_env("LLM_MAX_TOKENS", "16000"))
LLM_TIMEOUT_S = float(_env("LLM_TIMEOUT_S", "120"))

# --- Feature flags ---
SCOUT_PLAN_APPROVAL = _env_bool("SCOUT_PLAN_APPROVAL", False)
SCOUT_CACHE_DIR = _env("SCOUT_CACHE_DIR", ".cache/adzuna")
CACHE_TTL_HOURS = float(_env("SCOUT_CACHE_TTL_HOURS", "24"))

# --- Search ---
TARGET_POSTINGS = 50
MAX_BROADEN_ROUNDS = 2
MAX_CLARIFY_ROUNDS = 2
MAX_TOOL_REPAIRS = 1
BASE_WINDOW_DAYS = 30
WIDE_WINDOW_DAYS = 60
RESULTS_PER_PAGE = 50
MAX_PAGES_PER_QUERY = 5
MAX_PLAN_CALLS = 5
MAX_BROADEN_CALLS = 3

# --- Batching / concurrency ---
RELEVANCE_BATCH_SIZE = 40
RELEVANCE_EXCERPT_CHARS = 300
EXTRACT_BATCH_SIZE = 20
MAX_PARALLEL_BATCHES = 3

# --- HTTP ---
API_RETRIES = 2
API_TIMEOUT_S = 20.0
API_BACKOFF_BASE_S = 1.0
API_MAX_BACKOFF_S = 30.0
ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"

# --- Evidence thresholds ---
MIN_USABLE_SALARIES = 5
CONF_HIGH = 30
CONF_MEDIUM = 10
MIN_RELEVANCE_RATE = 0.5
EMPLOYERS_HIGH = 15
EMPLOYERS_LOW = 5
TOP_EMPLOYER_SHARE_MAX = 0.30
MIN_CLASSIFIED_FOR_COVERAGE = 20
SENIOR_SIGNAL_SHARE = 0.40
LOW_USABLE_RATE = 0.30
MAX_FAILED_EXTRACTION_RATE = 0.10
MAX_SKILL_METRICS = 25

# Plausible ANNUAL salary range in local currency. Countries absent here get no bounds check.
SALARY_BOUNDS: dict[str, tuple[float, float]] = {
    "in": (1e5, 1e8),
    "us": (15_000, 1_000_000),
    "gb": (12_000, 500_000),
}

# Adzuna country path codes -> local currency (ISO 4217) and display name.
COUNTRY_CURRENCY: dict[str, str] = {
    "at": "EUR", "au": "AUD", "be": "EUR", "br": "BRL", "ca": "CAD", "ch": "CHF",
    "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP", "in": "INR", "it": "EUR",
    "mx": "MXN", "nl": "EUR", "nz": "NZD", "pl": "PLN", "sg": "SGD", "us": "USD",
    "za": "ZAR",
}
COUNTRY_NAMES: dict[str, str] = {
    "at": "Austria", "au": "Australia", "be": "Belgium", "br": "Brazil", "ca": "Canada",
    "ch": "Switzerland", "de": "Germany", "es": "Spain", "fr": "France", "gb": "United Kingdom",
    "in": "India", "it": "Italy", "mx": "Mexico", "nl": "Netherlands", "nz": "New Zealand",
    "pl": "Poland", "sg": "Singapore", "us": "United States", "za": "South Africa",
}

# --- Intake backstop (spec §7.1) ---
MODIFIER_WORDS = ("head of", "senior", "junior", "lead", "principal", "staff", "sr", "jr",
                  "associate", "i", "ii", "iii")
GENERIC_TITLES = frozenset({
    "engineer", "manager", "consultant", "developer", "analyst", "specialist", "executive",
    "officer", "designer", "technician", "administrator", "coordinator",
})

# Neutral, alphabetised examples shown in clarify/confirm prompts (never an LLM preference).
DISCIPLINE_EXAMPLES: dict[str, tuple[str, ...]] = {
    "engineer": ("civil", "electrical", "mechanical", "software"),
    "manager": ("marketing", "operations", "product", "project"),
    "consultant": ("management", "strategy", "technology"),
    "developer": ("back-end", "front-end", "mobile", "full-stack"),
    "analyst": ("business", "data", "financial"),
    "specialist": ("marketing", "recruitment", "support"),
    "executive": ("account", "marketing", "sales"),
    "officer": ("compliance", "finance", "operations"),
    "designer": ("graphic", "product", "UX"),
    "technician": ("electrical", "laboratory", "maintenance"),
    "administrator": ("database", "office", "system"),
    "coordinator": ("logistics", "marketing", "project"),
}

# --- Prompts (name -> file stem; version logged in RunNotes.prompt_versions) ---
PROMPT_VERSIONS: dict[str, str] = {
    "intake": "intake_v1",
    "plan": "plan_v1",
    "broaden": "broaden_v1",
    "relevance": "relevance_v1",
    "extract": "extract_v1",
    "brief": "brief_v2",
}

# USD per 1M tokens (input, output) for usage cost estimates. Unknown models -> cost None.
LLM_PRICES_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
}

OUTLOOK_NOTE = ("Outlook is a demand-side proxy based on observed employer competition; "
                "job ads do not measure candidate supply.")
ATTRIBUTION = "Jobs data by Adzuna"
