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
