from __future__ import annotations

import re
from typing import Protocol


DEFAULT_THINKING_BUDGET = 0
DEFAULT_REASONING_LEVEL = "none"
USE_CLIENT_DEFAULT = object()


class TextGenerationClient(Protocol):
    def generate_text(
        self,
        prompt: str,
        model: str,
        *,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        thinking_budget: int | None = DEFAULT_THINKING_BUDGET,
        thinking_level: str | None | object = USE_CLIENT_DEFAULT,
        seed: int | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        structured_choice: list[str] | None = None,
    ) -> str:
        ...

    def embed_texts(
        self,
        texts: list[str],
        model: str,
        *,
        task_type: str | None = None,
        timeout_seconds: float | None = None,
    ) -> list[list[float]]:
        ...


def parse_yes_no(text: str) -> str | None:
    normalized = text.strip().lower()
    if not normalized:
        return None

    if normalized in {"yes", "no"}:
        return normalized

    matches = re.findall(r"\b(yes|no)\b", normalized)
    unique_matches = list(dict.fromkeys(matches))
    if len(unique_matches) == 1:
        return unique_matches[0]
    return None
