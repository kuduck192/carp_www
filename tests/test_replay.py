"""Evaluation replays become a corpus whose states are exactly the online serializer's state items."""

import json
from pathlib import Path

from carp.harness.dataset import Message, normalize_topdial_row
from carp.reach.corpus import load_corpus, replay_corpus
from carp.reach.state_text import build_stream_items

ROOT = Path(__file__).resolve().parents[1]


def test_replay_corpus_states_match_online_serializer(tmp_path):
    dataset = ROOT / "data/eval/topdial_test200_seed2911.jsonl"
    row = json.loads(dataset.read_text(encoding="utf-8").splitlines()[0])
    transcript = [
        {"role": "assistant", "text": "Hi! Any favourite films lately?"},
        {"role": "user", "text": "I liked a comedy last week."},
        {"role": "assistant", "text": "Then the target could suit you."},
        {"role": "user", "text": "Sure, I will watch it."},
    ]
    run = tmp_path / "topdial" / "difftod"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"dataset_path": str(dataset), "dataset_kind": "auto"}))
    results = [
        {"scenario_id": row["id"], "success": True, "transcript": transcript, "error": None},
        {"scenario_id": row["id"], "success": False, "transcript": [], "error": "boom"},  # skipped
    ]
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results))

    report = replay_corpus([run], tmp_path / "corpus.jsonl")
    assert report["dialogues"] == 1 and report["states"] == 3
    (dialogue,) = load_corpus(tmp_path / "corpus.jsonl")
    scenario = normalize_topdial_row(row, source_path=str(dataset), dataset_kind="auto")
    expected = [i.text for i in build_stream_items(scenario, [Message(**m) for m in transcript]) if i.kind == "state"]
    assert [s["text"] for s in dialogue["states"]] == expected
    assert dialogue["T"] == 2 and dialogue["label"] == {"terminal_state": "yes", "accepted_target_item": "yes"}
    assert dialogue["dialogue_id"] == f"topdial:difftod:{dataset.stem}:{row['id']}"
