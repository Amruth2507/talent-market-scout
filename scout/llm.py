"""Model factory and the single LLM seam used by every node (spec §7 preamble).

Structured calls: ``primary.with_structured_output(Model).with_retry(stop_after_attempt=2)``, then
``.with_fallbacks([fallback_chain])`` when ``LLM_FALLBACK_MODEL`` is set. Every call returns a
``UsageRecord`` so nodes can append it to state.

Anthropic models use ``method="json_schema"`` (native structured outputs): current Claude models
reject forced ``tool_choice``, which the default function-calling method relies on.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence, TypeVar

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel

from scout import config
from scout.schemas import UsageRecord

T = TypeVar("T", bound=BaseModel)
_PROMPT_DIR = Path(__file__).parent / "prompts"


class LLMError(RuntimeError):
    """Model call failed after retries and fallback."""


class LLMClient(Protocol):
    def structured(self, node: str, schema: type[T], messages: Sequence[BaseMessage]) -> tuple[T, UsageRecord]: ...

    def with_tools(self, node: str, tools: Sequence[Any], messages: Sequence[BaseMessage]) -> tuple[AIMessage, UsageRecord]: ...


def load_prompt(name: str) -> str:
    """Load a versioned prompt by logical name ('intake' -> prompts/intake_v1.md)."""
    return (_PROMPT_DIR / f"{config.PROMPT_VERSIONS[name]}.md").read_text(encoding="utf-8")


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> Optional[float]:
    for prefix, (p_in, p_out) in config.LLM_PRICES_PER_MTOK.items():
        if model.startswith(prefix):
            return round(input_tokens * p_in / 1e6 + output_tokens * p_out / 1e6, 6)
    return None


# Native JSON-schema structured output where the provider supports it well; function calling
# elsewhere (OpenAI strict json_schema rejects fields with defaults, which our schemas use).
_STRUCTURED_METHOD = {"anthropic": "json_schema", "google_genai": "json_schema", "openai": "function_calling"}


def _provider(spec: str) -> str:
    return spec.split(":", 1)[0] if ":" in spec else "anthropic"


def _model_name(spec: str) -> str:
    return spec.split(":", 1)[1] if ":" in spec else spec


def _build_chat_model(spec: str):
    from langchain.chat_models import init_chat_model

    kwargs: dict[str, Any] = {"max_tokens": config.LLM_MAX_TOKENS, "timeout": config.LLM_TIMEOUT_S}
    if config.LLM_TEMPERATURE:
        kwargs["temperature"] = float(config.LLM_TEMPERATURE)
    if config.LLM_EFFORT:
        kwargs["reasoning_effort"] = config.LLM_EFFORT
    return init_chat_model(spec, **kwargs)


class _Attempts:
    """Thread-safe attempt counter so UsageRecord.retries reflects with_retry/fallback attempts."""

    def __init__(self) -> None:
        self.n = 0
        self._lock = threading.Lock()

    def tick(self) -> None:
        with self._lock:
            self.n += 1


def _usage_from(msg: Any) -> tuple[int, int]:
    meta = getattr(msg, "usage_metadata", None) or {}
    return int(meta.get("input_tokens", 0) or 0), int(meta.get("output_tokens", 0) or 0)


class LangChainLLM:
    """Real client: primary model plus optional fallback, both with retry."""

    def __init__(self, model: str = config.LLM_MODEL, fallback: str = config.LLM_FALLBACK_MODEL):
        self.model_spec, self.fallback_spec = model, fallback or ""
        self._models: dict[str, Any] = {}

    def _chat(self, spec: str):
        if spec not in self._models:
            self._models[spec] = _build_chat_model(spec)
        return self._models[spec]

    def _specs(self) -> list[str]:
        return [self.model_spec] + ([self.fallback_spec] if self.fallback_spec else [])

    def _chain(self, build) -> Runnable:
        specs = self._specs()
        chains = [build(spec).with_retry(stop_after_attempt=2) for spec in specs]
        return chains[0].with_fallbacks(chains[1:]) if len(chains) > 1 else chains[0]

    def structured(self, node: str, schema: type[T], messages: Sequence[BaseMessage]) -> tuple[T, UsageRecord]:
        attempts = _Attempts()

        def build(spec: str) -> Runnable:
            method = _STRUCTURED_METHOD.get(_provider(spec), "function_calling")
            model = self._chat(spec).with_structured_output(schema, include_raw=True, method=method)

            def check(out: dict) -> dict:
                attempts.tick()
                if out.get("parsing_error") is not None or out.get("parsed") is None:
                    raise LLMError(f"{node}: structured output invalid: {out.get('parsing_error')}")
                return {**out, "_spec": spec}

            return model | RunnableLambda(check)

        start = time.perf_counter()
        try:
            out = self._chain(build).invoke(list(messages))
        except Exception as exc:  # noqa: BLE001 - surface as one error type to nodes
            raise LLMError(f"{node}: model call failed after retries/fallback: {exc}") from exc
        spec = out["_spec"]
        parsed = out["parsed"]
        if not isinstance(parsed, schema):
            parsed = schema.model_validate(parsed)
        return parsed, self._usage(node, spec, out.get("raw"), attempts.n, start)

    def with_tools(self, node: str, tools: Sequence[Any], messages: Sequence[BaseMessage]) -> tuple[AIMessage, UsageRecord]:
        attempts = _Attempts()

        def build(spec: str) -> Runnable:
            def tag(msg: AIMessage) -> AIMessage:
                attempts.tick()
                msg.response_metadata = {**(msg.response_metadata or {}), "_spec": spec}
                return msg

            return self._chat(spec).bind_tools(list(tools)) | RunnableLambda(tag)

        start = time.perf_counter()
        try:
            msg = self._chain(build).invoke(list(messages))
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"{node}: model call failed after retries/fallback: {exc}") from exc
        spec = msg.response_metadata.pop("_spec", self.model_spec)
        return msg, self._usage(node, spec, msg, attempts.n, start)

    @staticmethod
    def _usage(node: str, spec: str, raw: Any, attempts: int, start: float) -> UsageRecord:
        tin, tout = _usage_from(raw)
        name = _model_name(spec)
        return UsageRecord(node=node, kind="llm", model_or_endpoint=spec, input_tokens=tin,
                           output_tokens=tout, calls=max(1, attempts), retries=max(0, attempts - 1),
                           seconds=round(time.perf_counter() - start, 3),
                           est_cost_usd=estimate_cost(name, tin, tout))


_CLIENT: Optional[LLMClient] = None
_LOCK = threading.Lock()


def get_client() -> LLMClient:
    global _CLIENT
    with _LOCK:
        if _CLIENT is None:
            _CLIENT = LangChainLLM()
        return _CLIENT


def set_client(client: Optional[LLMClient]) -> None:
    """Swap the LLM client (tests inject a deterministic fake)."""
    global _CLIENT
    with _LOCK:
        _CLIENT = client
