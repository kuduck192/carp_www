"""Offline dialogue corpus: legacy trajectory pickles reduced to state texts and labels.

State texts are kept verbatim because the offline serializer differs slightly from the online one
(no trailing newline, profile/domain quirks); re-serializing would change the graph inputs.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Iterator
from pathlib import Path
from typing import Any

FEATURE_KEYS = {"raw_feats", "feats"}


def _strip_features(item: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if key not in FEATURE_KEYS}


def convert_legacy_pickle(pkl_path: Path, out_path: Path) -> dict[str, Any]:
    with Path(pkl_path).open("rb") as handle:
        samples = pickle.load(handle)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_states = 0
    with out_path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            record = {
                "dialogue_id": str(sample["dialogue_id"]),
                "label": dict(sample.get("label") or {}),
                "T": int(sample["T"]),
                "states": [_strip_features(dict(state)) for state in sample["states"]],
                "actions": [_strip_features(dict(action)) for action in sample.get("actions", [])],
            }
            num_states += len(record["states"])
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"source": Path(pkl_path).name, "dialogues": len(samples), "states": num_states, "out": str(out_path)}


def replay_corpus(run_dirs: list[Path], out_path: Path) -> dict[str, Any]:
    """Evaluation replays (results.jsonl of `carp eval` runs) as a corpus of online state texts.

    States are the online serializer's state items (empty history, then one per user reply), so
    graph prototypes and live retrieval embed identical texts. Labels follow the legacy corpus:
    accepted dialogues are {yes, yes}, the others {no, no}.
    """
    from ..harness.dataset import Message, normalize_topdial_row
    from .state_text import build_stream_items

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_dialogues = num_states = 0
    sources = []
    with out_path.open("w", encoding="utf-8") as handle:
        for run_dir in map(Path, run_dirs):
            config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
            dataset_path = Path(config["dataset_path"])
            scenarios = {}
            for line in dataset_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    scenario = normalize_topdial_row(row, source_path=str(dataset_path), dataset_kind=config["dataset_kind"])
                    scenarios[str(scenario.id)] = scenario
            count = 0
            for result in iter_corpus(run_dir / "results.jsonl"):
                if result.get("error"):
                    continue
                scenario = scenarios[str(result["scenario_id"])]
                history = [Message(role=m["role"], text=m["text"]) for m in result.get("transcript", [])]
                texts = [item.text for item in build_stream_items(scenario, history) if item.kind == "state"]
                accepted = "yes" if result.get("success") else "no"
                record = {
                    "dialogue_id": f"{run_dir.parent.name}:{run_dir.name}:{dataset_path.stem}:{result['scenario_id']}",
                    "label": {"terminal_state": accepted, "accepted_target_item": accepted},
                    "T": len(texts) - 1,
                    "states": [{"kind": "state", "t": t, "text": text} for t, text in enumerate(texts)],
                    "actions": [],
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                num_states += len(texts)
            num_dialogues += count
            sources.append({"run": str(run_dir), "dialogues": count})
    return {"out": str(out_path), "dialogues": num_dialogues, "states": num_states, "sources": sources}


def iter_corpus(path: Path) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_corpus(path: Path) -> list[dict[str, Any]]:
    return list(iter_corpus(path))


def state_offsets(dialogues: list[dict[str, Any]]) -> list[int]:
    """Row offset of each dialogue's first state in the flattened state matrix."""
    offsets, total = [], 0
    for dialogue in dialogues:
        offsets.append(total)
        total += len(dialogue["states"])
    return offsets
