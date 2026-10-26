"""OpenAI-compatible client for self-hosted vLLM servers.

Mirrors the interface and request semantics of the legacy OpenRouter client: every prompt is sent as a
single user message, an empty `choices` payload yields "", and failed requests are retried with linear
backoff. Reasoning is disabled through the chat template instead of a provider `reasoning` field.
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Any

import httpx

from ..harness.parsing import DEFAULT_REASONING_LEVEL, DEFAULT_THINKING_BUDGET, USE_CLIENT_DEFAULT

DEFAULT_LLM_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_EMBEDDING_BASE_URL = "http://127.0.0.1:8001/v1"
DEFAULT_GENERATION_MODEL = "Qwen/Qwen3.5-9B"
DEFAULT_EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-8B"
EMBEDDING_BATCH_SIZE = 64
DISABLED_THINKING_LEVELS = {"none", "off", "disabled", "minimal", "0"}

# Qwen3-Embedding expects task instructions on the embedded text itself.
EMBEDDING_INSTRUCTIONS = {
    "SEMANTIC_SIMILARITY": "Retrieve semantically similar text.",
}


def resolve_llm_base_url(value: str | None = None) -> str:
    return (value or os.environ.get("CARP_LLM_BASE_URL") or DEFAULT_LLM_BASE_URL).rstrip("/")


def resolve_embedding_base_url(value: str | None = None) -> str:
    return (value or os.environ.get("CARP_EMBEDDING_BASE_URL") or DEFAULT_EMBEDDING_BASE_URL).rstrip("/")


def resolve_generation_model(model: str | None) -> str:
    return model or os.environ.get("CARP_GENERATION_MODEL") or DEFAULT_GENERATION_MODEL


def resolve_embedding_model(model: str | None) -> str:
    return model or os.environ.get("CARP_EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL


def format_embedding_input(text: str, task_type: str | None) -> str:
    if not task_type:
        return text
    instruction = EMBEDDING_INSTRUCTIONS.get(task_type, task_type)
    return f"Instruct: {instruction}\nQuery:{text}"


def thinking_enabled(thinking_level: str | None) -> bool:
    if thinking_level is None:
        return False
    return str(thinking_level).strip().lower() not in DISABLED_THINKING_LEVELS


def _normalize_json_schema(schema: Any) -> Any:
    """Lower-case JSON-schema type names (legacy schemas use Gemini-style upper-case types)."""
    if isinstance(schema, dict):
        normalized = {}
        for key, value in schema.items():
            if key == "type" and isinstance(value, str):
                normalized[key] = value.lower()
            else:
                normalized[key] = _normalize_json_schema(value)
        return normalized
    if isinstance(schema, list):
        return [_normalize_json_schema(item) for item in schema]
    return schema


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(_content_text(item) for item in value)
    if isinstance(value, dict):
        return _content_text(value.get("text") or value.get("content") or "")
    return ""


def extract_chat_text(response_body: dict[str, Any]) -> str:
    choices = response_body.get("choices")
    if not isinstance(choices, list):
        return ""
    parts: list[str] = []
    for choice in choices:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            continue
        for key in ("content", "refusal", "reasoning_content", "reasoning"):
            text = _content_text(message.get(key)).strip()
            if text:
                parts.append(text)
                break
    return "".join(parts)


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0.0:
        return list(vector)
    return [value / norm for value in vector]


class VllmClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        embedding_base_url: str | None = None,
        max_retries: int = 2,
        retry_backoff_seconds: float = 2.0,
        default_timeout_seconds: float = 60.0,
        default_thinking_budget: int | None = DEFAULT_THINKING_BUDGET,
        default_thinking_level: str | None = DEFAULT_REASONING_LEVEL,
    ) -> None:
        self.base_url = resolve_llm_base_url(base_url)
        self.embedding_base_url = resolve_embedding_base_url(embedding_base_url)
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)
        self.default_timeout_seconds = float(default_timeout_seconds)
        self.default_thinking_budget = default_thinking_budget
        self.default_thinking_level = default_thinking_level
        self._http = httpx.Client()
        self._usage_lock = threading.Lock()
        self._usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "embedding_texts": 0}

    def _post(self, url: str, payload: dict[str, Any], timeout_seconds: float) -> dict[str, Any]:
        response = self._http.post(url, json=payload, timeout=timeout_seconds)
        response.raise_for_status()
        return response.json()

    def _record_usage(self, response_body: dict[str, Any]) -> None:
        usage = response_body.get("usage") or {}
        with self._usage_lock:
            self._usage["requests"] += 1
            self._usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            self._usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)

    def get_usage_summary(self) -> dict[str, int]:
        with self._usage_lock:
            return dict(self._usage)

    def build_chat_payload(
        self,
        prompt: str,
        model: str | None,
        *,
        temperature: float,
        max_output_tokens: int | None,
        thinking_level: str | None,
        seed: int | None,
        response_mime_type: str | None,
        response_schema: dict[str, Any] | None,
        top_p: float | None = None,
        top_k: int | None = None,
        structured_choice: list[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": resolve_generation_model(model),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": float(temperature),
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": thinking_enabled(thinking_level)},
        }
        if max_output_tokens is not None:
            payload["max_tokens"] = int(max_output_tokens)
        if seed is not None:
            payload["seed"] = int(seed)
        # Nucleus / top-k sampling, only for callers that sample (sent only when given).
        if top_p is not None:
            payload["top_p"] = float(top_p)
        if top_k is not None:
            payload["top_k"] = int(top_k)
        # Constrain the output to one of these strings (vLLM structured outputs).
        if structured_choice:
            payload["structured_outputs"] = {"choice": list(structured_choice)}
        if response_mime_type == "application/json":
            if isinstance(response_schema, dict) and response_schema:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "carp_structured_output",
                        "schema": _normalize_json_schema(response_schema),
                    },
                }
            else:
                payload["response_format"] = {"type": "json_object"}
        return payload

    def generate_text(
        self,
        prompt: str,
        model: str | None = None,
        *,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        thinking_budget: int | None = None,
        thinking_level: str | None | object = USE_CLIENT_DEFAULT,
        seed: int | None = None,
        response_mime_type: str | None = None,
        response_schema: dict[str, Any] | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        structured_choice: list[str] | None = None,
    ) -> str:
        effective_timeout = float(timeout_seconds or self.default_timeout_seconds)
        if thinking_level is USE_CLIENT_DEFAULT or thinking_level is None:
            effective_level = self.default_thinking_level
        else:
            effective_level = thinking_level
        payload = self.build_chat_payload(
            prompt,
            model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_level=effective_level,
            seed=seed,
            response_mime_type=response_mime_type,
            response_schema=response_schema,
            top_p=top_p,
            top_k=top_k,
            structured_choice=structured_choice,
        )
        last_error: RuntimeError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response_body = self._post(f"{self.base_url}/chat/completions", payload, effective_timeout)
                self._record_usage(response_body)
                text = extract_chat_text(response_body)
                if text:
                    return text.strip()
                if isinstance(response_body.get("choices"), list):
                    return ""
                raise RuntimeError("vLLM returned a response without choices.")
            except Exception as exc:
                last_error = RuntimeError(
                    f"vLLM request failed on attempt {attempt + 1}/{self.max_retries + 1} "
                    f"for model `{payload['model']}` after timeout={effective_timeout}s: {exc}"
                )
                if attempt >= self.max_retries:
                    break
                time.sleep(self.retry_backoff_seconds * (attempt + 1))
        assert last_error is not None
        raise last_error

    def embed_texts(
        self,
        texts: list[str],
        model: str | None = None,
        *,
        task_type: str | None = None,
        timeout_seconds: float | None = None,
    ) -> list[list[float]]:
        effective_timeout = float(timeout_seconds or self.default_timeout_seconds)
        resolved_model = resolve_embedding_model(model)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
            batch = [format_embedding_input(text, task_type) for text in texts[start : start + EMBEDDING_BATCH_SIZE]]
            payload = {"model": resolved_model, "input": batch, "encoding_format": "float"}
            last_error: RuntimeError | None = None
            for attempt in range(self.max_retries + 1):
                try:
                    body = self._post(f"{self.embedding_base_url}/embeddings", payload, effective_timeout)
                    rows = sorted(body.get("data") or [], key=lambda row: int(row.get("index", 0)))
                    if len(rows) != len(batch):
                        raise RuntimeError(f"expected {len(batch)} embeddings, got {len(rows)}")
                    vectors.extend(_l2_normalize([float(v) for v in row["embedding"]]) for row in rows)
                    last_error = None
                    break
                except Exception as exc:
                    last_error = RuntimeError(
                        f"vLLM embedding request failed on attempt {attempt + 1}/{self.max_retries + 1}: {exc}"
                    )
                    if attempt >= self.max_retries:
                        break
                    time.sleep(self.retry_backoff_seconds * (attempt + 1))
            if last_error is not None:
                raise last_error
        with self._usage_lock:
            self._usage["embedding_texts"] += len(texts)
        return vectors
