"""Shared pieces of the ported planning baselines (ProCoT, EnPL, SCOPE).

The three adapters port a colleague's frozen implementations (project `tdrl`, snapshot of 2026-10-20 under
/mnt/data/u26anhvl/crs/crs_code/crs_www/tdrl/src/tdrl). Those methods see a scenario only through its visible
fields, as the JSON object {"target": [action, item], "profile": {...}, "knowledge": [[s, r, o], ...]}, and derive
request seeds and audit hashes from canonical JSON. This module reproduces both exactly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..harness.dataset import Scenario

# Root seed of the colleague's runs; seeds of sampled requests derive from it.
ROOT_SEED = 17

# tdrl/planner.py ASSISTANT_POLICY, verbatim (EnPL's response prompt starts with it).
ASSISTANT_POLICY = (
    "You are a helpful conversational recommender. Use only the supplied conversation and "
    "permitted guidance. Training guidance specifies a conversational strategy, not facts about "
    "this user. Use the current target and permitted knowledge; do not copy reference people, "
    "items, preferences or factual claims. Suggest the target only when appropriate. Be natural and honest. Respect explicit refusal; do not repeat "
    "persuasion after refusal. Keep replies to one or two short sentences. "
    "Return only your final conversational response."
)


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha256(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def derived_seed(seed: int, seed_key: str, purpose: str, candidate: int = 0, depth: int = 0) -> int:
    return int(digest([seed, seed_key, purpose, candidate, depth])[:8], 16) % (2**31)


def visible_scenario(scenario: Scenario) -> dict[str, Any]:
    """The scenario as the ported methods see it (DuRecDial profiles already have the target removed)."""
    return {
        "target": [scenario.target_action, scenario.target_item],
        "profile": dict(scenario.user_profile),
        "knowledge": [list(triple) for triple in scenario.knowledge],
    }


def visible_context(scenario: Scenario) -> str:
    return json.dumps(visible_scenario(scenario), ensure_ascii=False, sort_keys=True)


def turn_index(history: list[Any]) -> int:
    """0-based index of the assistant turn being generated."""
    return sum(1 for message in history if message.role == "assistant")
