"""Deterministic test doubles: a rule-based LLM client and an Adzuna HTTP backend.

FakeLLM implements the same ``structured`` / ``with_tools`` seam as ``scout.llm.LangChainLLM``
and reads only what the real prompts give the model, so the graph runs end to end offline.
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Callable, Optional

import httpx
from langchain_core.messages import AIMessage

from scout.schemas import (BriefDraft, Extraction, ExtractionBatch, HiringRequest, InsightDraft,
                           IntakeResult, RelevanceBatch, RelevanceVerdict, SkillMention, UsageRecord)

_KNOWN_SKILLS = ["Power BI", "PostgreSQL", "Postgres", "Python", "Tableau", "Excel", "SQL", "Statistics",
                 "AutoCAD", "Revit", "C++", "C#", "Kubernetes"]
_COUNTRY = {"bangalore": "in", "bengaluru": "in", "mumbai": "in", "texas": "us", "austin": "us",
            "london": "gb", "remote us": "us", "united states": "us"}
_REGIONS = {"texas", "california", "karnataka"}
_VAGUE = {"", "not sure", "idk", "whatever", "any", "dunno", "no idea", "don't know"}
_AD_RE = re.compile(r'<ad id="([^"]+)">\n(.*?)\n</ad>', re.S)


def _usage(node: str) -> UsageRecord:
    return UsageRecord(node=node, kind="llm", model_or_endpoint="fake:model", input_tokens=10,
                       output_tokens=5, seconds=0.0)


def _human(messages) -> str:
    return "\n".join(m.content for m in messages if m.type == "human" and isinstance(m.content, str))


def _request_from(text: str) -> HiringRequest:
    block = text.split("Hiring request:\n", 1)[1]
    end = block.index("\n}") + 2
    return HiringRequest.model_validate(json.loads(block[:end]))


def _ads(text: str) -> list[tuple[str, str]]:
    return [(pid, body) for pid, body in _AD_RE.findall(text)]


class FakeLLM:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.calls: list[str] = []
        self.plan_args: Optional[list[dict]] = None          # override first plan_search tool args
        self.relevance_drop: set[str] = set()                # IDs omitted from every relevance answer
        self.relevance_drop_once: set[str] = set()           # omitted on the first attempt only
        self.hallucinate_skill = False                       # add an unsupported skill mention
        self.brief_text: Optional[str] = None                # implication text for every insight
        self.brief_repair_text: Optional[str] = None         # implication used on the repair call
        self.fail_nodes: set[str] = set()                    # nodes whose calls raise LLMError
        self.broaden_calls = True

    # ------------------------------------------------------------ seam
    def structured(self, node, schema, messages):
        from scout.llm import LLMError
        with self.lock:
            self.calls.append(node)
        if node in self.fail_nodes:
            raise LLMError(f"{node}: injected failure")
        text = _human(messages)
        handler: Callable = {IntakeResult: self._intake, RelevanceBatch: self._relevance,
                             ExtractionBatch: self._extract, BriefDraft: self._brief}[schema]
        return handler(node, text), _usage(node)

    def with_tools(self, node, tools, messages):
        from scout.llm import LLMError
        with self.lock:
            self.calls.append(node)
        if node in self.fail_nodes:
            raise LLMError(f"{node}: injected failure")
        text = _human(messages)
        req = _request_from(text)
        where = re.search(r"where='([^']*)'", text).group(1)
        days = int(re.search(r"max_days_old(?:=|\s*<=\s*)(\d+)", text).group(1))
        if node == "plan_search":
            if self.plan_args is not None and "were rejected" not in text:
                args_list = self.plan_args
            else:
                args_list = [{"what": req.role, "where": where, "country": req.country_code,
                              "max_days_old": days, "search_mode": "title_only", "sort_by": "date"}]
        else:  # broaden
            if not self.broaden_calls:
                return AIMessage(content="no new searches", tool_calls=[]), _usage(node)
            rnd = int(re.search(r"Broadening round (\d+)", text).group(1))
            what = f"{req.role} Specialist" if rnd == 1 else req.role
            args_list = [{"what": what, "where": where, "country": req.country_code, "max_days_old": days,
                          "search_mode": "title_only", "sort_by": "date"}]
        calls = [{"name": "search_jobs", "args": a, "id": f"call_{node}_{i}_{len(self.calls)}", "type": "tool_call"}
                 for i, a in enumerate(args_list)]
        return AIMessage(content="", tool_calls=calls), _usage(node)

    # ------------------------------------------------------------ handlers
    def _intake(self, node, text):
        req_text = re.search(r"Request: (.*)", text).group(1).strip()
        role, _, loc = req_text.partition(",")
        role, loc = role.strip(), loc.strip()
        answers = re.findall(r"Q: (.*)\n  A: (.*)", text)
        seniority = "senior" if role.lower().startswith("senior ") else "any"
        core = re.sub(r"(?i)^senior\s+", "", role)
        for q, a in answers:
            a_low = a.strip().lower()
            if a_low in _VAGUE:
                continue
            if "discipline" in q.lower() and core.lower() in {"engineer", "developer", "analyst"}:
                core = f"{a.strip().title()} {core}"
            elif "city" in q.lower() or "whole" in q.lower():
                if "whole" in a_low or "state" in a_low:
                    loc = loc.split(",")[-1].strip()
                    loc = loc + " (whole)"
                else:
                    loc = f"{a.strip().title()}, {loc}"
        whole = loc.endswith(" (whole)")
        loc = loc.replace(" (whole)", "")
        primary = loc.split(",")[0].strip().lower()
        country = _COUNTRY.get(primary) or _COUNTRY.get(loc.split(",")[-1].strip().lower())
        scope = "region" if primary in _REGIONS else "remote" if "remote" in primary else "city"
        generic = core.lower() in {"engineer", "developer", "analyst", "manager"}
        loc_amb = scope == "region" and not whole
        questions = []
        if generic:
            questions.append("Which engineering discipline do you mean (for example civil, electrical, mechanical, software)?")
        if loc_amb:
            questions.append(f"Should I focus on a specific city in {loc}, or search the whole state?")
        return IntakeResult(
            request=HiringRequest(role=core or None, role_family=None, location=loc or None,
                                  location_scope=scope, country_code=country, currency=None,
                                  seniority=seniority, role_specificity="generic"),
            role_ambiguous=generic, location_ambiguous=loc_amb, ambiguities=[], questions=questions)

    def _relevance(self, node, text):
        req = _request_from(text)
        key = (req.role or "").split()[-1].lower()
        verdicts = []
        retry = "skipped these IDs" in text
        for pid, body in _ads(text):
            if pid in self.relevance_drop or (pid in self.relevance_drop_once and not retry):
                continue
            title = re.search(r"title: (.*)", body).group(1)
            ok = key in title.lower() or req.discipline_scope == "all" and "engineer" in title.lower()
            verdicts.append(RelevanceVerdict(id=pid, relevant=ok, evidence=title))
        return RelevanceBatch(verdicts=verdicts)

    def _extract(self, node, text):
        exts = []
        for pid, body in _ads(text):
            body = body.replace("&lt;", "<").replace("&gt;", ">")
            skills = []
            for s in _KNOWN_SKILLS:
                m = re.search(rf"(?<![\w+#]){re.escape(s)}(?![\w+#])", body)
                if m:
                    skills.append(SkillMention(skill=s, span=body[max(0, m.start() - 5):m.end()].strip()))
            if self.hallucinate_skill:
                skills.append(SkillMention(skill="Kubernetes", span="Kubernetes expert"))
            title = re.search(r"title: (.*)", body).group(1)
            exts.append(Extraction(id=pid, skills=skills,
                                   seniority_signal="senior" if "senior" in title.lower() else None,
                                   pay_text_period="hourly" if "per hour" in body.lower() else "none"))
        return ExtractionBatch(extractions=exts)

    def _brief(self, node, text):
        mids = re.findall(r"^([a-z_]+\.[A-Za-z0-9_.\-]+) \|", text, re.M)
        skill_ids = [m for m in mids if m.startswith("skill.")]
        repair = node == "validate_brief"
        impl = (self.brief_repair_text if repair and self.brief_repair_text is not None
                else self.brief_text if self.brief_text is not None
                else "Lead the job description with {%s}." % (skill_ids[0] if skill_ids else "demand.relevant_count"))
        insights = [InsightDraft(metric_ids=["demand.relevant_count"], insight_type="demand",
                                 implication="Plan sourcing around {demand.relevant_count}."),
                    InsightDraft(metric_ids=[skill_ids[0] if skill_ids else "demand.screened"],
                                 insight_type="skill", implication=impl),
                    InsightDraft(metric_ids=["demand.distinct_employers"], insight_type="employer",
                                 implication="Benchmark offers against {demand.top_employers}."),
                    InsightDraft(metric_ids=["does.not_exist"], insight_type="coverage",
                                 implication="This cites an unknown metric and must be dropped.")]
        return BriefDraft(summary="Demand is visible: {demand.relevant_count}.", insights=insights,
                          recommended_title="Data Analyst" if "Analyst" in text else "Civil Engineer",
                          lead_skill_metric_ids=skill_ids[:3],
                          outlook_reason="Employer competition drives the label.")


class FakeAdzuna:
    """httpx handler serving datasets keyed by lowercase title (title_only or what)."""

    def __init__(self, datasets: dict[str, list[dict]]):
        self.datasets = datasets
        self.requests: list[dict] = []
        self.script: list[int] = []          # status codes to return before normal responses
        self.headers: dict[str, str] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.requests.append(params)
        if self.script:
            code = self.script.pop(0)
            if code != 200:
                return httpx.Response(code, headers=self.headers, json={"error": code})
        page = int(request.url.path.rstrip("/").split("/")[-1])
        title = (params.get("title_only") or params.get("what") or "").lower()
        data = self.datasets.get(title, [])
        per = int(params.get("results_per_page", 50))
        chunk = data[(page - 1) * per: page * per]
        return httpx.Response(200, json={"count": len(data), "results": chunk})


def make_client(fake: FakeAdzuna, tmp_path, sleeps: Optional[list] = None, app_id: str = "id", app_key: str = "key"):
    from scout.jobs import AdzunaClient
    return AdzunaClient(app_id, app_key, cache_dir=str(tmp_path / "cache"),
                        http=httpx.Client(transport=httpx.MockTransport(fake)),
                        sleep=(sleeps.append if sleeps is not None else (lambda s: None)))


def run_to_end(graph, cfg, first: Any, answers: Optional[list] = None) -> dict:
    """Invoke and resume through interrupts with scripted answers."""
    from langgraph.types import Command
    answers = list(answers or [])
    out = graph.invoke(first, cfg)
    while "__interrupt__" in out:
        if not answers:
            return out
        out = graph.invoke(Command(resume=answers.pop(0)), cfg)
    return out
