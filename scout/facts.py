"""Renders every sentence that contains a number, from a Metric (spec §7.12).

The LLM never writes digits or quantity words; it writes ``{metric_id}`` placeholders, which
``render_inline`` resolves to text that always includes the metric's subject, so a number can
never be attached to the wrong skill or employer. Descriptors ("about half"...) come only from
``describe_share``.
"""
from __future__ import annotations

import re
from collections import OrderedDict
from typing import Iterable

from scout.metrics import support_n
from scout.schemas import Metric

PLACEHOLDER_RE = re.compile(r"\{([A-Za-z0-9_.\-]+)\}")
_ANY_BRACES_RE = re.compile(r"\{[^{}]*\}")
_DIGIT_TOKEN_RE = re.compile(r"\S*\d\S*")

# §7.11 list + §7.12 additions (+ adverb forms, which carry the same meaning).
QUANTITY_WORDS = frozenset({
    "half", "most", "majority", "few", "many", "several", "nearly", "almost", "double", "triple",
    "all", "none", "rare", "common", "dominant",
    "percent", "share", "proportion", "minority", "bulk", "handful", "plenty", "scarce",
    "rarely", "commonly", "mostly", "dominate", "dominates", "doubled", "tripled", "quarter",
    "percentage",
})
NUMBER_WORDS = frozenset({
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "hundreds", "thousand", "thousands", "million", "millions", "billion", "dozen",
    "dozens", "once", "twice", "thrice",
})
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# (upper bound exclusive in %, descriptor). Fixed table, unit-tested.
_SHARE_TABLE = ((10, "rarely"), (20, "in a minority"), (35, "about a quarter to a third"),
                (45, "in a large minority"), (55, "about half"), (75, "in a majority"))


def describe_share(pct: float) -> str:
    for upper, label in _SHARE_TABLE:
        if pct < upper:
            return label
    return "in most"


# ---------------------------------------------------------------- formatting
def fmt_int(v: float | int | None) -> str:
    return f"{int(round(v or 0)):,}"


def fmt_pct(v: float | None) -> str:
    s = f"{(v or 0):.1f}"
    return (s[:-2] if s.endswith(".0") else s) + "%"


def fmt_money(v: float | None, unit: str) -> str:
    ccy, _, per = unit.partition("/")
    return f"{ccy} {fmt_int(v)}" + (f"/{per}" if per else "")


def _den_label(m: Metric) -> str:
    mid = m.metric_id
    if mid.startswith("skill."):
        return "analysed postings"
    if mid == "demand.top_employer_share":
        return "relevant postings with a known employer"
    if mid == "demand.relevance_rate":
        return "screened round-0 postings"
    return "relevant postings"


def employer_ranking(m: Metric) -> list[tuple[str, int]]:
    ranks: "OrderedDict[str, tuple[int, int]]" = OrderedDict()
    for r in m.supporting:
        emp, rank, cnt = r.values.get("employer"), r.values.get("rank"), r.values.get("employer_postings")
        if emp is not None:
            ranks.setdefault(str(emp), (int(rank or 0), int(cnt or 0)))
    return [(e, c) for e, (_, c) in sorted(ranks.items(), key=lambda kv: kv[1][0])]


def render_inline(m: Metric) -> str:
    """Short phrase that always carries the subject, e.g. 'SQL (25 of 100 analysed postings, 25%)'."""
    if m.value is None:
        return f"{m.subject} (not available)"
    if m.kind == "share":
        return f"{m.subject} ({m.numerator} of {m.denominator} {_den_label(m)}, {fmt_pct(m.value)})"
    if m.kind == "salary":
        return f"{m.subject} ({fmt_money(m.value, m.unit)}, from {m.denominator} usable salaries)"
    if m.kind == "employer_rank":
        top = ", ".join(f"{e} ({c})" for e, c in employer_ranking(m))
        return f"{m.subject}: {top}"
    if m.kind == "estimate":
        if m.unit == "ratio":
            return f"{m.subject} ({m.value:.2f} x median)"
        if m.unit.endswith("/year"):
            return f"{m.subject} ({fmt_money(m.value, m.unit)}, from {m.denominator} postings)"
        return f"{m.subject}: {fmt_int(m.value)}"
    return f"{fmt_int(m.value)} {m.subject}"


def render_fact(m: Metric) -> str:
    """Full sentence for an insight's ``fact`` field."""
    if m.value is None:
        return f"{m.subject.capitalize()}: not available."
    if m.metric_id.startswith("skill."):
        return (f"{m.subject} was mentioned in {m.numerator} of {m.denominator} analysed posting "
                f"excerpts ({fmt_pct(m.value)}) - {describe_share(m.value)}. Excerpts only, so this is a lower bound.")
    if m.kind == "share":
        return (f"{m.subject.capitalize()}: {m.numerator} of {m.denominator} {_den_label(m)} "
                f"({fmt_pct(m.value)}) - {describe_share(m.value)}.")
    if m.kind == "salary":
        return (f"The {m.subject} is {fmt_money(m.value, m.unit)}, based on {m.denominator} usable "
                f"employer-disclosed salaries (no unit conversion applied).")
    if m.kind == "employer_rank":
        top = "; ".join(f"{e}: {c} postings" for e, c in employer_ranking(m))
        return f"Top employers by relevant postings - {top} (out of {m.denominator} postings with a known employer)."
    if m.kind == "estimate":
        return f"{render_inline(m)} - context only, Low confidence."
    if m.denominator:
        return f"{fmt_int(m.value)} {m.subject} (out of {m.denominator} relevant postings)."
    return f"{fmt_int(m.value)} {m.subject}."


def posting_count(m: Metric) -> int:
    return support_n(m)


# ---------------------------------------------------------------- grounding
def allowed_digit_tokens(raw_request: str) -> set[str]:
    """Digit-bearing tokens the user typed (e.g. 'Level 2' -> '2'), which the LLM may repeat."""
    return {t.strip(".,;:!?()\"'").lower() for t in _DIGIT_TOKEN_RE.findall(raw_request or "")}


def find_violations(text: str, metric_ids: Iterable[str], allowed_tokens: set[str] = frozenset()) -> list[str]:
    """Offending tokens in LLM text: digits, number words, quantity words, unknown placeholders."""
    known = set(metric_ids)
    bad: list[str] = []
    for mid in PLACEHOLDER_RE.findall(text):
        if mid not in known:
            bad.append(f"{{{mid}}}")
    stripped = _ANY_BRACES_RE.sub(" ", text)
    for tok in _DIGIT_TOKEN_RE.findall(stripped):
        clean = tok.strip(".,;:!?()\"'").lower()
        if clean not in allowed_tokens:
            bad.append(clean)
    for w in _WORD_RE.findall(stripped):
        lw = w.lower()
        if lw in QUANTITY_WORDS or lw in NUMBER_WORDS:
            bad.append(lw)
    return list(dict.fromkeys(bad))


def _echo_len(rendered: str, after: str, max_words: int = 4) -> int:
    """Length of a leading run in ``after`` that repeats the tail of ``rendered``.

    The LLM sometimes writes the noun again after a placeholder that already carries it
    ('{demand.relevant_count} relevant postings' -> '68 verified relevant postings relevant postings').
    Returns how many characters of ``after`` to drop (0 when there is no echo); longest echo wins.
    """
    tail = rendered.split()
    for k in range(min(max_words, len(tail)), 0, -1):
        words = tail[-k:]
        if not words[-1][-1:].isalpha():   # phrases ending in ')' or digits never echo
            continue
        m = re.match(r"\s+" + r"\s+".join(map(re.escape, words)) + r"\b", after, re.IGNORECASE)
        if m:
            return m.end()
    return 0


def resolve(text: str, metrics: dict[str, Metric]) -> str:
    """Replace every {metric_id} with its subject-bearing inline rendering (dropping echoed nouns)."""
    out, pos = [], 0
    for mt in PLACEHOLDER_RE.finditer(text):
        if mt.start() < pos:      # inside an echo we already dropped
            continue
        out.append(text[pos:mt.start()])
        m = metrics.get(mt.group(1))
        if m is None:
            out.append(mt.group(0))
            pos = mt.end()
            continue
        rendered = render_inline(m)
        out.append(rendered)
        pos = mt.end() + _echo_len(rendered, text[mt.end():])
    out.append(text[pos:])
    return "".join(out)
