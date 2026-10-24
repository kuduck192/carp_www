from __future__ import annotations

from dataclasses import dataclass

from .parsing import TextGenerationClient, parse_yes_no
from .dataset import Message, Scenario
from .prompts import (
    build_moderator_prompt,
    build_moderator_repair_prompt,
    build_user_turn_prompt,
    normalize_role_output,
)


@dataclass(frozen=True)
class ModeratorDecision:
    accepted: bool | None
    raw_response: str
    parsed_response: str | None
    repair_raw_response: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, str | bool | None]:
        return {
            "accepted": self.accepted,
            "raw_response": self.raw_response,
            "parsed_response": self.parsed_response,
            "repair_raw_response": self.repair_raw_response,
            "error": self.error,
        }


class UserSimulator:
    def __init__(
        self,
        client: TextGenerationClient,
        *,
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
        request_timeout_seconds: float = 60.0,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.request_timeout_seconds = request_timeout_seconds

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        prompt = build_user_turn_prompt(scenario, history)
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
        )
        return normalize_role_output(raw_text)


class AcceptanceModerator:
    def __init__(
        self,
        client: TextGenerationClient,
        *,
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int | None = None,
        request_timeout_seconds: float = 60.0,
    ) -> None:
        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.request_timeout_seconds = request_timeout_seconds

    def judge_acceptance(self, scenario: Scenario, history: list[Message]) -> ModeratorDecision:
        prompt = build_moderator_prompt(scenario, history)
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
        )
        parsed = parse_yes_no(raw_text)
        if parsed is not None:
            return ModeratorDecision(
                accepted=(parsed == "yes"),
                raw_response=raw_text,
                parsed_response=parsed,
            )

        repair_prompt = build_moderator_repair_prompt(scenario, history, raw_text)
        repair_text = self.client.generate_text(
            repair_prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
        )
        repaired = parse_yes_no(repair_text)
        if repaired is not None:
            return ModeratorDecision(
                accepted=(repaired == "yes"),
                raw_response=raw_text,
                parsed_response=repaired,
                repair_raw_response=repair_text,
            )

        return ModeratorDecision(
            accepted=None,
            raw_response=raw_text,
            parsed_response=None,
            repair_raw_response=repair_text,
            error="Could not parse moderator response as yes/no after one repair attempt.",
        )
