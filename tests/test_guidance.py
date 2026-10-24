"""One-stage guidance: progress-ranked observed moves, prompt evidence, records the runtime reads."""

import json
import math
from pathlib import Path

import pytest

pytest.importorskip("torch")

from carp.graph.annotate import load_graph_dump  # noqa: E402
from carp.graph.guidance import (  # noqa: E402
    annotate_graph,
    build_guidance_prompt,
    collect_evidence,
    observed_moves,
    parse_guidance,
    select_moves,
)
from conftest import fake_guidance  # noqa: E402


def state(dialogue, t, node, *, terminal=False, accepted="no", turns=()):
    text = "[Current Dialogue State]\n" + "\n".join(turns)
    label = {"terminal_state": "yes" if terminal else "no", "accepted_target_item": accepted}
    return {"dialogue_id": dialogue, "t": t, "cluster_node_id": node, "is_terminal": terminal, "label": label,
            "text": text}


def test_observed_move_progress():
    dump = {"state_index": [
        state("a", 0, "v"), state("a", 1, "w", turns=["system: go w", "user: ok"]),
        state("b", 0, "v"), state("b", 1, "x", turns=["system: go x", "user: hmm"]),
        state("c", 0, "v"), state("c", 1, "g", terminal=True, accepted="yes", turns=["system: close", "user: yes!"]),
        state("d", 0, "v"), state("d", 1, "g", terminal=True, accepted="no", turns=["system: push", "user: no"]),
    ]}
    moves = {m["dialogue_id"]: m for m in observed_moves(dump, {"v": 2.0, "w": 1.0, "g": 0.0})["v"]}
    assert moves["a"]["progress"] == 1.0 and moves["a"]["move"] == "go w" and moves["a"]["reply"] == "ok"
    assert moves["b"]["progress"] == -math.inf  # node without a path to an anchor
    assert moves["c"]["progress"] == 2.0  # successful terminal counts as cost 0
    assert moves["d"]["progress"] == -math.inf  # failed terminal
    advancing, stalled = select_moves(list(moves.values()))
    assert [m["dialogue_id"] for m in advancing] == ["c", "a"]
    assert [m["dialogue_id"] for m in stalled] == ["d", "b"]


def test_parse_guidance_validates_fields():
    good = json.loads(fake_guidance("", {"properties": {"node_id": {"enum": ["subgoal_1"]}}}))
    assert parse_guidance(json.dumps(good), "subgoal_1")["next_move"] == "next move from subgoal_1"
    assert parse_guidance(json.dumps(good), "subgoal_2") is None
    assert parse_guidance(json.dumps({**good, "user_stance": "angry"}), "subgoal_1") is None
    assert parse_guidance(json.dumps({**good, "risk": " "}), "subgoal_1") is None
    assert parse_guidance("not json", "subgoal_1") is None


def test_annotate_graph_records_and_resume(built, tmp_path):
    graph_pkl = Path(built[2]["movie"])
    evidence, stats = collect_evidence(load_graph_dump(graph_pkl), domain="movie")
    assert stats["nodes_reaching_anchor"] == len(evidence) > 0
    assert any(item["advancing"] for item in evidence)
    source = next(item for item in evidence if not item["is_anchor"] and item["advancing"])
    prompt = build_guidance_prompt(source)
    assert "Moves that advanced toward acceptance:" in prompt and "assistant: move" in prompt
    assert "recommend the target now" not in prompt
    assert "recommend the target now" in build_guidance_prompt(source, "advance")
    assert "[user's favourite X]" in build_guidance_prompt(source, "bridge")
    with pytest.raises(ValueError, match="prompt_style"):
        annotate_graph(graph_pkl, tmp_path / "bad", generate=fake_guidance, domain="movie", prompt_style="loud")

    calls = []

    def generate(prompt, schema):
        calls.append(prompt)
        return fake_guidance(prompt, schema)

    manifest = annotate_graph(graph_pkl, tmp_path, generate=generate, domain="movie", workers=2)
    assert manifest["annotated_nodes"] == len(evidence) == len(calls) and not manifest["failed_nodes"]
    paths = [json.loads(line) for line in open(tmp_path / "path_guidance.jsonl")]
    by_id = {item["node_id"]: item for item in evidence}
    for record in paths:
        item = by_id[record["source_node_id"]]
        assert record["step_guidance"] == [f"next move from {item['node_id']}"] == [record["guidance"]]
        assert record["path_distance"] == pytest.approx(item["path_distance"]) and record["annotation_parse_ok"]
        assert record["example_move"] == (item["advancing"][0]["move"] if item["advancing"] else "")
    assert len(paths) == sum(1 for item in evidence if not item["is_anchor"])

    calls.clear()
    annotate_graph(graph_pkl, tmp_path, generate=generate, domain="movie", workers=2)
    assert calls == []  # resumed from guidance_raw.jsonl
