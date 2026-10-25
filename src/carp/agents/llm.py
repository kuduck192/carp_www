"""Direct-LLM baseline: the backbone answers zero-shot with the evaluation harness's assistant prompt.

No planning of any kind: no retrieval, guidance or rollouts, and none of CARP's prompt additions.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import build_assistant_turn_prompt, normalize_role_output


@dataclass
class DirectLLMAssistant:
    client: TextGenerationClient
    model: str
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "llm"

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        raw_text = self.client.generate_text(
            build_assistant_turn_prompt(scenario, history),
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )
        return normalize_role_output(raw_text)
