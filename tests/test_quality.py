"""Overall dialogue quality judge: prompt, score parsing, resume."""

import json
from pathlib import Path

from carp.harness.dataset import load_scenarios
from carp.harness.quality import build_quality_prompt, parse_score, score_runs

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data/eval/topdial_test200_seed2911.jsonl"


class Judge:
    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate_text(self, prompt, model=None, **kwargs):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "2"


def test_prompt_and_parsing():
    scenario = load_scenarios(DATASET)[0]
    prompt = build_quality_prompt(scenario, [{"role": "assistant", "text": "Hi!"}, {"role": "user", "text": "Hello."}])
    assert prompt.startswith("You are an expert at evaluating the quality of target-oriented dialogues.")
    assert f"Target:\n\n{scenario.target_action}, {scenario.target_item}" in prompt
    assert "Dialogue History:\n\nsystem: Hi!\nuser: Hello." in prompt
    assert prompt.endswith("Please only give your score without any explanation.")
    assert [parse_score(t) for t in ("3", "Score: 2.", "I'd say 1/3", "none", "7")] == [3, 2, 1, None, None]


def test_score_runs_resumes(tmp_path):
    ids = [s.id for s in load_scenarios(DATASET)[:3]]
    results = tmp_path / "results.jsonl"
    results.write_text("".join(json.dumps({"scenario_id": i, "success": True, "turns": 2,
                                            "transcript": [{"role": "assistant", "text": "Hi"}]}) + "\n" for i in ids))
    judge = Judge(["3", "oops", "1", "2"])
    summary = score_runs({"m": results}, DATASET, tmp_path / "out", client=judge, model="j", workers=1)
    assert summary["runs"]["m"]["num_scored"] == 3 and len(judge.prompts) == 4  # one repair call
    again = Judge([])
    score_runs({"m": results}, DATASET, tmp_path / "out", client=again, model="j", workers=1)
    assert again.prompts == []
