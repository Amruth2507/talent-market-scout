"""InMemoryStore helpers: per-user currency preference (spec §7.1, §7.14)."""
from __future__ import annotations

from typing import Optional

from langgraph.store.base import BaseStore

_KEY = "currency"


def _ns(user_id: str) -> tuple[str, str]:
    return ("prefs", user_id)


def get_currency_pref(store: Optional[BaseStore], user_id: Optional[str]) -> Optional[str]:
    if store is None or not user_id:
        return None
    item = store.get(_ns(user_id), _KEY)
    value = (item.value or {}).get("value") if item else None
    return str(value).upper() if value else None


def put_currency_pref(store: Optional[BaseStore], user_id: Optional[str], currency: str) -> None:
    if store is not None and user_id and currency:
        store.put(_ns(user_id), _KEY, {"value": currency.upper()})
