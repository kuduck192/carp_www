from __future__ import annotations

from typing import Any, Protocol

from ..harness.dataset import Message, Scenario


class AssistantAdapter(Protocol):
    name: str

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        ...

    def get_assistant_meta(self) -> dict[str, Any]:
        ...
