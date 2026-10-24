"""CARP-R / CARP-Full prompts and online state text must match the legacy implementation byte for byte."""

import json
import types
from pathlib import Path

import pytest

pytest.importorskip("torch")

from carp.agents.carp_full import (  # noqa: E402
    CarpFullAssistant,
    build_assistant_role_description_for_ood,
    build_ood_batched_candidate_prompt,
    parse_ood_candidate_list,
)
from carp.agents.carp_r import (  # noqa: E402
    CarpRAssistant,
    RetrievedGuidance,
    build_assistant_role_description,
    build_assistant_turn_prompt,
    build_guided_assistant_prompt,
)
from carp.agents.runtime import GuidanceContext  # noqa: E402
from carp.harness.dataset import Message, normalize_topdial_row  # noqa: E402
from carp.reach.state_text import build_stream_items  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests/fixtures/golden_carp_prompts.json").read_text(encoding="utf-8"))
SOURCES = {
    "topdial": ROOT / "data/eval/topdial_test200_seed2911.jsonl",
    "durecdial": ROOT / "data/eval/durecdial_test200_seed2911.jsonl",
}
CASE_IDS = lambda c: f"{c['dataset']}-{c['scenario_id']}-{c['history_name']}"  # noqa: E731


class CaptureClient:
    def __init__(self, reply="assistant: Sure, here is a reply."):
        self.calls = []
        self.reply = reply

    def generate_text(self, prompt, model, **kwargs):
        self.calls.append({"prompt": prompt, "model": model, "kwargs": kwargs})
        return self.reply


def fake_self(client):
    return types.SimpleNamespace(
        client=client, model="gen-model", temperature=0.0, max_output_tokens=3072, request_timeout_seconds=60.0
    )


def scenario_for(case):
    path = SOURCES[case["dataset"]]
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["id"] == case["scenario_id"]:
            return normalize_topdial_row(row, source_path=str(path), dataset_kind=case["dataset_kind"])
    raise KeyError(case["scenario_id"])


def history_for(case):
    return [Message(**message) for message in FIXTURE["histories"][case["history_name"]]]


def contexts():
    return [
        GuidanceContext(**{key: tuple(v) if isinstance(v, list) else v for key, v in record.items()})
        for record in FIXTURE["guidance"]
    ]


def retrieved():
    return [
        RetrievedGuidance(node_id=c.source_node_id, guidance=c, distance=0.1 * (i + 1)) for i, c in enumerate(contexts())
    ]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=CASE_IDS)
def test_prompt_builders_match_legacy(case):
    scenario, history = scenario_for(case), history_for(case)
    assert build_assistant_role_description(scenario) == case["role_description"]
    assert build_assistant_role_description_for_ood(scenario) == case["ood_role_description"]
    assert build_assistant_turn_prompt(scenario, history) == case["base_prompt"]
    assert build_guided_assistant_prompt(scenario, history, contexts()[0]) == case["guided_prompt"]
    assert build_ood_batched_candidate_prompt(scenario, history, retrieved(), num_candidates=3) == case["ood_prompt_k3"]
    assert (
        build_ood_batched_candidate_prompt(scenario, history, retrieved()[:3], num_candidates=10)
        == case["ood_prompt_k10"]
    )


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=CASE_IDS)
def test_generation_calls_match_legacy(case):
    scenario, history = scenario_for(case), history_for(case)
    client = CaptureClient()
    CarpRAssistant.generate_reply_base(fake_self(client), scenario, list(history))
    CarpRAssistant._generate_with_guidance(fake_self(client), scenario, list(history), contexts()[0])
    CarpFullAssistant._simulate_one_user_turn(fake_self(client), scenario, list(history))
    CarpFullAssistant._simulate_one_assistant_turn(fake_self(client), scenario, list(history))
    assert client.calls == case["calls"]

    candidates_client = CaptureClient(reply=FIXTURE["parse_cases"][0]["raw"])
    parsed = CarpFullAssistant._generate_ood_candidates(
        fake_self(candidates_client), scenario, list(history), retrieved(), num_candidates=3
    )
    assert candidates_client.calls == [case["candidate_call"]]
    assert parsed == case["parsed_candidates"]


@pytest.mark.parametrize("case", FIXTURE["cases"], ids=CASE_IDS)
def test_online_state_text_matches_legacy(case):
    items = build_stream_items(scenario_for(case), history_for(case))
    assert [{"kind": item.kind, "text": item.text} for item in items] == case["state_items"]


@pytest.mark.parametrize("case", FIXTURE["parse_cases"], ids=lambda c: f"k{c['num_candidates']}-{c['raw'][:12]}")
def test_candidate_parsing_matches_legacy(case):
    assert parse_ood_candidate_list(case["raw"], num_candidates=case["num_candidates"]) == case["parsed"]
