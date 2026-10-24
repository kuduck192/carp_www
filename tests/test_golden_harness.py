"""Prompts must be byte-identical to the legacy implementation (fixtures rendered by the legacy code)."""

import json
from pathlib import Path

import pytest

from carp.agents.difftod import DiffTODAssistantAdapter
from carp.harness.dataset import Message, normalize_topdial_row
from carp.harness.prompts import (
    build_assistant_turn_prompt,
    build_moderator_prompt,
    build_moderator_repair_prompt,
    build_user_turn_prompt,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/golden_harness_prompts.json").read_text(encoding="utf-8"))
SOURCES = {
    "topdial": (ROOT / "data/eval/topdial_test200_seed2911.jsonl", ROOT / "data/difftod/topdial_sedd_test200.jsonl"),
    "durecdial": (
        ROOT / "data/eval/durecdial_test200_seed2911.jsonl",
        ROOT / "data/difftod/durecdial_sedd_test200.jsonl",
    ),
}


class CaptureClient:
    def __init__(self):
        self.prompts = []

    def generate_text(self, prompt, model, **kwargs):
        self.prompts.append(prompt)
        return "assistant: Sure, here is a reply."


def scenario_for(case):
    path, _ = SOURCES[case["dataset"]]
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] == case["scenario_id"]:
            return normalize_topdial_row(row, source_path=str(path), dataset_kind=case["dataset_kind"])
    raise KeyError(case["scenario_id"])


def history_for(case):
    return [Message(**message) for message in FIXTURE["histories"][case["history_name"]]]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['scenario_id']}-{c['history_name']}")
def test_harness_prompts_match_legacy(case):
    scenario, history = scenario_for(case), history_for(case)
    assert build_user_turn_prompt(scenario, history) == case["user_prompt"]
    assert build_assistant_turn_prompt(scenario, history) == case["assistant_prompt"]
    assert build_moderator_prompt(scenario, history) == case["moderator_prompt"]
    assert build_moderator_repair_prompt(scenario, history, " maybe ") == case["repair_prompt"]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=lambda c: f"{c['scenario_id']}-{c['history_name']}")
def test_difftod_prompt_matches_legacy(case):
    _, plan_path = SOURCES[case["dataset"]]
    client = CaptureClient()
    adapter = DiffTODAssistantAdapter(client=client, model="any", difftod_generation_path=plan_path)
    reply = adapter.generate_reply(scenario_for(case), history_for(case))
    assert client.prompts == [case["difftod_prompt"]]
    assert reply == case["difftod_reply"]


def test_difftod_missing_plan_is_an_error(tmp_path):
    plan_file = tmp_path / "plans.jsonl"
    plan_file.write_text(json.dumps({"id": "other", "planned_dialogues": ["system: hi"]}) + "\n", encoding="utf-8")
    adapter = DiffTODAssistantAdapter(client=CaptureClient(), model="any", difftod_generation_path=plan_file)
    case = FIXTURE["cases"][0]
    with pytest.raises(RuntimeError, match="No DiffTOD plan"):
        adapter.generate_reply(scenario_for(case), [])
