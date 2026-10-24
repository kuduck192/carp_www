"""Dialogue-loop behavior of the ported harness, driven by a scripted fake client."""

import json
from pathlib import Path

from carp.harness.dataset import Message, normalize_topdial_row
from carp.harness.runner import EvalConfig, run_evaluation, run_scenario
from carp.harness.simulator import AcceptanceModerator, UserSimulator

ROOT = Path(__file__).resolve().parents[1]


def load_scenario(dataset: str, index: int = 0, kind: str = "auto"):
    path = ROOT / f"data/eval/{dataset}_test200_seed2911.jsonl"
    row = json.loads(path.read_text(encoding="utf-8").splitlines()[index])
    return normalize_topdial_row(row, source_path=str(path), dataset_kind=kind)


class ScriptedClient:
    """Answers user turns with a fixed line and moderator turns from a queue (default 'no')."""

    def __init__(self, moderator_answers=()):
        self.moderator_answers = list(moderator_answers)
        self.calls = []

    def generate_text(self, prompt, model, **kwargs):
        self.calls.append(prompt)
        if prompt.startswith("Please decide whether the user"):
            return self.moderator_answers.pop(0) if self.moderator_answers else "no"
        return "user: I am not sure yet."


class EchoAssistant:
    name = "echo"

    def generate_reply(self, scenario, history):
        return f"reply {sum(1 for m in history if m.role == 'assistant') + 1}"

    def get_assistant_meta(self):
        return {}


def run(scenario, client, max_turns=10, min_success_turn=1):
    return run_scenario(
        scenario,
        assistant=EchoAssistant(),
        user_simulator=UserSimulator(client, model="m"),
        moderator=AcceptanceModerator(client, model="m"),
        max_turns=max_turns,
        min_success_turn=min_success_turn,
    )


def test_accepts_at_turn_three():
    result = run(load_scenario("topdial"), ScriptedClient(["no", "no", "yes"]))
    assert result["success"] and result["turns"] == 3 and result["stop_reason"] == "accepted"
    assert len(result["transcript"]) == 6


def test_failure_counts_full_budget():
    result = run(load_scenario("topdial"), ScriptedClient())
    assert not result["success"] and result["turns"] == 10 and result["stop_reason"] == "max_turns"


def test_durecdial_forces_no_before_min_success_turn():
    scenario = load_scenario("durecdial", kind="durecdial")
    client = ScriptedClient(["yes"])
    result = run(scenario, client, min_success_turn=2)
    first = result["moderator_trace"][0]
    assert first["raw_response"] == "forced_no_before_min_success_turn:1"
    assert result["success"] and result["turns"] == 2


def test_moderator_repair_then_parse_error():
    client = ScriptedClient(["maybe", "yes"])
    result = run(load_scenario("topdial"), client)
    assert result["success"] and result["moderator_trace"][0]["repair_raw_response"] == "yes"
    result = run(load_scenario("topdial"), ScriptedClient(["maybe", "unsure"]))
    assert result["stop_reason"] == "moderator_parse_error" and result["turns"] == 1


def test_resume_and_workers_agree(tmp_path):
    data = ROOT / "data/eval/topdial_test200_seed2911.jsonl"
    scenarios = []
    for line in data.read_text(encoding="utf-8").splitlines()[:4]:
        scenarios.append(normalize_topdial_row(json.loads(line), source_path=str(data)))

    config = EvalConfig(dataset_path=data, output_dir=tmp_path / "single", sample_size=4)
    summary = run_evaluation(
        config,
        scenarios=scenarios,
        client=ScriptedClient(["no", "yes"] * 50),
        assistant=EchoAssistant(),
    )
    assert summary["num_scenarios"] == 4
    # Resume does not rerun completed scenarios.
    resumed = run_evaluation(
        EvalConfig(dataset_path=data, output_dir=tmp_path / "single", sample_size=4, resume=True),
        scenarios=scenarios,
        client=ScriptedClient(),
        assistant=EchoAssistant(),
    )
    assert resumed == summary


def test_history_roles_are_assistant_then_user():
    result = run(load_scenario("topdial"), ScriptedClient(["yes"]))
    assert [m["role"] for m in result["transcript"]] == ["assistant", "user"]
    assert Message("user", "x").to_dict() == {"role": "user", "text": "x"}
