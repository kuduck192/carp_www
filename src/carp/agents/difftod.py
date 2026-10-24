"""DiffTOD baseline: realizes precomputed SEDD dialogue plans turn by turn.

Ported from the legacy FIM adapter's cache-hit path. The legacy LLM proxy that wrote plans on a cache
miss is removed (its prompt contained ground-truth test dialogues); a missing plan is an error.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import build_assistant_turn_prompt, normalize_role_output

ROLE_LINE_RE = re.compile(r"^\s*(system|assistant|user)\s*:\s*(.+?)\s*$", flags=re.IGNORECASE)
TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def load_generation_cache(path: str | Path) -> dict[str, dict[str, Any]]:
    resolved = Path(path).expanduser().resolve()
    if not resolved.exists():
        return {}

    rows_by_id: dict[str, dict[str, Any]] = {}
    with resolved.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {resolved}: {exc}") from exc
            row_id = str(row.get("id", "")).strip()
            if not row_id:
                raise ValueError(f"Missing id on line {line_number} of {resolved}.")
            rows_by_id[row_id] = row
    return rows_by_id


def extract_dialogue_plan_turns(plan: str) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    for raw_line in str(plan or "").splitlines():
        match = ROLE_LINE_RE.match(raw_line)
        if match is None:
            continue
        role = match.group(1).strip().lower()
        text = match.group(2).strip()
        if not text:
            continue
        if role == "assistant":
            role = "system"
        turns.append((role, text))
    return turns


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(str(text or ""))]


def _overlap_f1(first: list[str], second: list[str]) -> float:
    if not first or not second:
        return 0.0
    first_counts: dict[str, int] = {}
    second_counts: dict[str, int] = {}
    for token in first:
        first_counts[token] = first_counts.get(token, 0) + 1
    for token in second:
        second_counts[token] = second_counts.get(token, 0) + 1
    overlap = sum(min(first_counts.get(token, 0), second_counts.get(token, 0)) for token in first_counts)
    precision = overlap / len(first)
    recall = overlap / len(second)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def select_central_plan(plans: list[str], *, max_plans: int | None = None) -> tuple[str, int]:
    candidates = [str(plan).strip() for plan in plans if str(plan).strip()]
    if max_plans is not None:
        candidates = candidates[: max(0, int(max_plans))]
    if not candidates:
        return "", -1
    if len(candidates) == 1:
        return candidates[0], 0

    tokenized = [_tokenize(plan) for plan in candidates]
    best_idx = 0
    best_score = -1.0
    for idx, tokens in enumerate(tokenized):
        score = 0.0
        for other_idx, other_tokens in enumerate(tokenized):
            if idx == other_idx:
                continue
            score += _overlap_f1(tokens, other_tokens)
        if score > best_score:
            best_idx = idx
            best_score = score
    return candidates[best_idx], best_idx


def _mentions_target_item(text: str, scenario: Scenario) -> bool:
    target = scenario.target_item.strip().lower()
    return bool(target and target in str(text or "").lower())


@dataclass
class DiffTODAssistantAdapter:
    client: TextGenerationClient
    model: str
    difftod_generation_path: str | Path
    difftod_semantic_guidance_number: int = 5
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "difftod"
    _plans_by_id: dict[str, dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _last_meta: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.difftod_semantic_guidance_number = int(self.difftod_semantic_guidance_number)
        if self.difftod_semantic_guidance_number <= 0:
            raise ValueError("difftod_semantic_guidance_number must be positive.")
        self._plans_by_id = load_generation_cache(Path(self.difftod_generation_path))
        if not self._plans_by_id:
            raise ValueError(f"No DiffTOD plans found in {self.difftod_generation_path}.")

    def _valid_cached_row(self, row: dict[str, Any] | None) -> bool:
        if not isinstance(row, dict):
            return False
        plans = row.get("planned_dialogues", [])
        return isinstance(plans, list) and any(str(plan).strip() for plan in plans)

    def _select_plan_for_scenario(self, scenario: Scenario) -> tuple[str, int, bool]:
        row = self._plans_by_id.get(str(scenario.id))
        if not self._valid_cached_row(row):
            raise RuntimeError(f"No DiffTOD plan for scenario {scenario.id}.")
        plans = row.get("planned_dialogues", [])
        plan, plan_index = select_central_plan(
            [str(plan) for plan in plans],
            max_plans=self.difftod_semantic_guidance_number,
        )
        return plan, plan_index, True

    def _planned_step_for_history(
        self,
        scenario: Scenario,
        history: list[Message],
        plan: str,
    ) -> tuple[str, str]:
        desired_system_index = sum(
            1 for message in history if message.role.strip().lower() == "assistant"
        )
        turns = extract_dialogue_plan_turns(plan)
        system_index = -1
        for turn_index, (role, text) in enumerate(turns):
            if role != "system":
                continue
            system_index += 1
            if system_index != desired_system_index:
                continue
            expected_user = ""
            if turn_index + 1 < len(turns) and turns[turn_index + 1][0] == "user":
                expected_user = turns[turn_index + 1][1]
            return text, expected_user
        return "", ""

    def _build_prompt(self, scenario: Scenario, history: list[Message], plan: str) -> str:
        base_prompt = build_assistant_turn_prompt(scenario, history)
        planned_system, expected_user = self._planned_step_for_history(scenario, history, plan)
        lines = [base_prompt]

        if not planned_system:
            return base_prompt

        lines.extend(["", "DiffTOD FIM Turn Guidance:"])
        if not history and _mentions_target_item(planned_system, scenario):
            lines.append(
                "Opening move: greet the user and ask about their broad preferences. "
                "Do not mention the target item yet."
            )
        else:
            lines.append(f"Planned assistant move: {planned_system}")
        if expected_user:
            lines.append(f"Expected user reaction: {expected_user}")
        lines.append(
            "Use this as high-level guidance for this turn only; adapt to the actual history."
        )
        lines.append("Generate only the next assistant reply.")
        return "\n".join(lines)

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        plan, plan_index, cache_hit = self._select_plan_for_scenario(scenario)
        planned_system, expected_user = self._planned_step_for_history(scenario, history, plan)
        self._last_meta = {
            "plan_found": bool(plan),
            "cache_hit": bool(cache_hit),
            "plan_index": plan_index,
            "plan_length_chars": len(plan),
            "planned_system_move": planned_system,
            "expected_user_reaction": expected_user,
        }
        prompt = self._build_prompt(scenario, history, plan)
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )
        normalized = normalize_role_output(raw_text)
        if normalized:
            return normalized
        return planned_system

    def get_assistant_meta(self) -> dict[str, Any]:
        return dict(self._last_meta)
