"""Adzuna Jobs API client, TTL disk cache and the ``search_jobs`` LangChain tool (spec §11).

Error contract:
  * 401/403          -> ``AdzunaAuthError`` (fatal, never retried)
  * 429/5xx/timeout  -> retried ``API_RETRIES`` times (exponential backoff + jitter, honours
                        Retry-After), then ``AdzunaError``. A later page failing keeps earlier pages
                        and marks the result ``partial_failure``.
  * A failed request is never reported as a successful empty response.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Literal, Optional

import httpx
from langchain_core.tools import tool

from scout import config
from scout.normalize import normalize_raw
from scout.redact import install_log_redaction, redact

log = logging.getLogger(__name__)
install_log_redaction()

SearchMode = Literal["title_only", "keywords"]


class AdzunaError(Exception):
    """Request failed after retries (or a non-retryable client error)."""

    def __init__(self, message: str, status: Optional[int] = None):
        super().__init__(redact(message))
        self.status = status


class AdzunaAuthError(AdzunaError):
    """401/403: credentials missing or rejected. Fatal for the run."""


@dataclass
class SearchResult:
    postings: list[dict]                 # normalised Posting fields, without query_round
    total: int                           # Adzuna 'count' (unfiltered, context only)
    from_cache: bool
    meta: dict = field(default_factory=dict)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, *, cache_dir: Optional[str] = None,
                 ttl_hours: float = config.CACHE_TTL_HOURS, use_cache: bool = True,
                 http: Optional[httpx.Client] = None, sleep: Callable[[float], None] = time.sleep,
                 base_url: str = config.ADZUNA_BASE_URL):
        self._app_id, self._app_key = app_id, app_key
        self._cache = Path(cache_dir or config.SCOUT_CACHE_DIR)
        self._ttl = timedelta(hours=ttl_hours)
        self.use_cache = use_cache
        self._http = http or httpx.Client(timeout=config.API_TIMEOUT_S)
        self._sleep = sleep
        self._base = base_url.rstrip("/")
        self.network_calls = 0           # observable in tests ("zero API calls before clarify")

    # ------------------------------------------------------------ cache
    def _cache_path(self, key_parts: tuple) -> Path:
        digest = hashlib.sha1(json.dumps(key_parts, sort_keys=True).encode()).hexdigest()
        return self._cache / f"{digest}.json"

    def _cache_get(self, path: Path) -> Optional[tuple[dict, str]]:
        if not self.use_cache or not path.exists():
            return None
        try:
            blob = json.loads(path.read_text(encoding="utf-8"))
            retrieved = datetime.fromisoformat(blob["retrieved_at"])
        except (ValueError, KeyError, OSError):
            return None
        if _now() - retrieved > self._ttl:
            return None
        return blob["data"], blob["retrieved_at"]

    def _cache_put(self, path: Path, data: dict, retrieved_at: str) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"retrieved_at": retrieved_at, "data": data}), encoding="utf-8")
        except OSError as exc:  # cache is an optimisation; never fail the run on it
            log.warning("cache write failed: %s", exc)

    # ------------------------------------------------------------ HTTP
    def _get(self, url: str, params: dict) -> dict:
        if not self._app_id or not self._app_key:
            raise AdzunaAuthError("Adzuna credentials are not configured (ADZUNA_APP_ID / ADZUNA_APP_KEY).")
        full = {"app_id": self._app_id, "app_key": self._app_key, **params}
        last_error = "unknown error"
        for attempt in range(config.API_RETRIES + 1):
            retry_after: Optional[float] = None
            try:
                self.network_calls += 1
                resp = self._http.get(url, params=full)
            except httpx.TimeoutException:
                last_error = "timeout"
            except httpx.TransportError as exc:
                last_error = f"transport error: {type(exc).__name__}"
            else:
                if resp.status_code in (401, 403):
                    raise AdzunaAuthError(f"Adzuna rejected the credentials (HTTP {resp.status_code}).",
                                          resp.status_code)
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError:
                        raise AdzunaError("Adzuna returned invalid JSON.", 200) from None
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = f"HTTP {resp.status_code}"
                    retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                else:
                    raise AdzunaError(f"Adzuna request failed (HTTP {resp.status_code}).", resp.status_code)
            if attempt < config.API_RETRIES:
                delay = retry_after if retry_after is not None else (
                    config.API_BACKOFF_BASE_S * (2 ** attempt) + random.uniform(0, config.API_BACKOFF_BASE_S))
                self._sleep(min(delay, config.API_MAX_BACKOFF_S))
        raise AdzunaError(f"Adzuna request failed after {config.API_RETRIES} retries ({last_error}).")

    def fetch_page(self, *, country: str, page: int, what: str, where: str, max_days_old: int,
                   search_mode: SearchMode, sort_by: str,
                   results_per_page: int = config.RESULTS_PER_PAGE) -> tuple[dict, bool, str]:
        """Return (json, from_cache, retrieved_at) for one result page.

        No ``sort_dir``: the live API answers HTTP 400 to any value of it, and ``sort_by=date``
        alone already returns newest first (verified 2026-12-12).
        """
        key = ("adzuna", country, search_mode, what, where, max_days_old, sort_by, page, results_per_page)
        path = self._cache_path(key)
        cached = self._cache_get(path)
        if cached:
            return cached[0], True, cached[1]
        params = {
            ("title_only" if search_mode == "title_only" else "what"): what,
            "where": where, "max_days_old": max_days_old, "results_per_page": results_per_page,
            "sort_by": sort_by, "content-type": "application/json",
        }
        if not where:
            params.pop("where")
        data = self._get(f"{self._base}/{country}/search/{page}", params)
        retrieved_at = _now().isoformat(timespec="seconds")
        self._cache_put(path, data, retrieved_at)
        return data, False, retrieved_at

    def search_all_pages(self, *, what: str, where: str, country: str, max_days_old: int,
                         search_mode: SearchMode, sort_by: str) -> SearchResult:
        postings: list[dict] = []
        seen: set[str] = set()
        total, pages, all_cached, first_retrieved = 0, 0, True, ""
        partial_error: Optional[str] = None
        for page in range(1, config.MAX_PAGES_PER_QUERY + 1):
            try:
                data, cached, retrieved_at = self.fetch_page(
                    country=country, page=page, what=what, where=where, max_days_old=max_days_old,
                    search_mode=search_mode, sort_by=sort_by)
            except AdzunaAuthError:
                raise
            except AdzunaError as exc:
                if page == 1:
                    raise
                partial_error = str(exc)
                break
            pages += 1
            all_cached &= cached
            first_retrieved = first_retrieved or retrieved_at
            total = int(data.get("count") or 0) if page == 1 else total
            results = data.get("results") or []
            for raw in results:
                item = normalize_raw(raw, retrieved_at)
                if item["id"] and item["id"] not in seen:
                    seen.add(item["id"])
                    postings.append(item)
            if len(results) < config.RESULTS_PER_PAGE or page * config.RESULTS_PER_PAGE >= total:
                break
        meta = {"pages_fetched": pages, "total": total, "retrieved_at": first_retrieved,
                "from_cache": all_cached and pages > 0, "partial_failure": partial_error is not None,
                "error": partial_error}
        return SearchResult(postings=postings, total=total, from_cache=meta["from_cache"], meta=meta)


def _parse_retry_after(value: Optional[str]) -> Optional[float]:
    try:
        return max(0.0, float(value)) if value else None
    except ValueError:
        return None


# ---------------------------------------------------------------- module client (injectable)
_CLIENT: Optional[AdzunaClient] = None


def get_adzuna() -> AdzunaClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = AdzunaClient(config.ADZUNA_APP_ID, config.ADZUNA_APP_KEY)
    return _CLIENT


def set_adzuna(client: Optional[AdzunaClient]) -> None:
    """Replace the module client (tests, ``--no-cache``)."""
    global _CLIENT
    _CLIENT = client


@tool(response_format="content_and_artifact")
def search_jobs(what: str, where: str, country: str, max_days_old: int = 30,
                search_mode: Literal["title_only", "keywords"] = "title_only",
                sort_by: Literal["date", "relevance"] = "date") -> tuple[str, dict]:
    """Search live job postings on Adzuna.
    what: job title to search. where: city or region. country: Adzuna country code ('in', 'us', 'gb').
    max_days_old: posting age limit in days. search_mode: match the job title only, or any keywords.
    sort_by: 'date' returns newest first."""
    res = get_adzuna().search_all_pages(what=what, where=where, country=country,
                                        max_days_old=max_days_old, search_mode=search_mode,
                                        sort_by=sort_by)
    summary = f"returned={len(res.postings)} provider_total={res.total} from_cache={res.from_cache}"
    return summary, {"postings": res.postings, "meta": res.meta}   # model sees summary; node reads artifact
