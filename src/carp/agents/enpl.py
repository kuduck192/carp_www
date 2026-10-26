"""EnPL baseline ("Thoughts to Target: Enhance Planning for Target-driven Conversation", EMNLP 2024).

Port of the colleague's frozen reconstruction (policy `independent-enpl-domain3-history-conditioned-v4`,
tdrl/baselines/enpl; the paper released no code). Every turn:
1. retrieve k=3 plan demonstrations from distinct source conversations of the training-only ConvPlan plan bank
   (DuRecDial train split, 11,076 plans): same coarse domain as the target type, ranked by exact overlap between
   the profile's same-domain entities (plus the target item) and the plan's entities;
2. plan call: the demonstrations, target, user setting and knowledge, then the history -> a multi-step plan;
3. response call: target, user setting, knowledge and the plan, then the history -> the next turn.
The prompt (without the history) is capped at 12,000 characters together with the history; the lowest-ranked
demonstrations are dropped to fit.

Changes for this harness:
- greedy decoding with the harness's token budget for both calls (the original sampled at T=0.7, with 256 plan
  and 128 response tokens);
- one user message per request: the history (harness rendering) goes where the frozen template says the chat
  messages follow, before its final cue line ("Plan:" / "Next-turn response:");
- EnPL also writes the opening turn (empty history);
- a request over the character cap with no demonstrations left, or an empty generation, is recorded and the turn
  goes on (the original stopped the run).
"""

from __future__ import annotations

import json
import re
import threading
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import format_history, normalize_role_output
from .baseline_context import ASSISTANT_POLICY, digest, file_sha256, turn_index, visible_scenario

ENPL_POLICY_VERSION = "independent-enpl-domain3-history-conditioned-v4"
BANK_SCHEMA_VERSION = 2
RETRIEVAL_K = 3
DEFAULT_MAX_INPUT_CHARACTERS = 12000
TEMPLATE_ROOT = Path(__file__).with_name("enpl_templates")
PLAN_TEMPLATE = "adapted_generate_plan.txt"
RESPONSE_TEMPLATE = "adapted_generate_response.txt"

ENPL_PLAN_POLICY = (
    "You are the planning component of a helpful conversational recommender. Use only the "
    "supplied conversation and permitted guidance. Training examples specify conversational "
    "strategy, not facts about this user. Do not copy reference people, items, preferences, or "
    "factual claims. Respect explicit refusal and do not plan further persuasion after refusal. "
    "Return a future multi-step conversation plan, not a conversational reply to the user."
)

# --- normalization and domain entities (tdrl/baselines/enpl/normalize.py) ---

SPACE = re.compile(r"\s+")
DOMAIN_TERMS = {
    "movie": ("movie", "film"),
    "music": ("music", "song", "play music"),
    "poi": ("poi", "restaurant", "hotel", "attraction", "place"),
    "food": ("food", "dish", "cuisine", "meal", "eat"),
    "celebrity": ("celebrity", "celebrities", "actor", "actress", "singer"),
    "news": ("news",),
    "weather": ("weather",),
    "hobby": ("hobby", "hobbies", "interest"),
}
PREFERENCE_TERMS = ("accept", "reject", "favorite", "favourite", "prefer", "poi")
ALLOWED_RETRIEVAL_DOMAINS = {*DOMAIN_TERMS, "general"}


def normalized_text(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("normalization requires text")
    return SPACE.sub(" ", unicodedata.normalize("NFKC", value)).strip().casefold()


def _values(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    return []


def _atomic_values(value: Any) -> list[str]:
    result = []
    for item in _values(value):
        result.extend(part for part in re.split(r"[;|]", item) if part.strip())
    return result


def target_domain(target_items: Any) -> str:
    """Map a target type to a frozen coarse domain."""
    target_items = tuple(target_items)
    goal = normalized_text(target_items[0]) if target_items else ""
    for domain, terms in DOMAIN_TERMS.items():
        if any(term in goal for term in terms):
            return domain
    return "general"


def _field_domain(key: Any) -> str | None:
    normalized = normalized_text(str(key))
    for domain, terms in DOMAIN_TERMS.items():
        if any(term in normalized for term in terms):
            return domain
    return None


def extract_domain_entities(profile: dict[str, Any], target_items: Any = ()) -> tuple[str, tuple[str, ...]]:
    """Same-domain preference entities of the profile, plus the target item."""
    target_items = tuple(target_items)
    domain = target_domain(target_items)
    entities = set()
    if len(target_items) >= 2 and str(target_items[1]).strip():
        entities.add(normalized_text(str(target_items[1])))
    for key, value in profile.items():
        normalized_key = normalized_text(str(key))
        field_domain = _field_domain(key)
        if domain == "general":
            eligible = any(term in normalized_key for term in PREFERENCE_TERMS)
        elif domain == "hobby":
            eligible = field_domain == "hobby" or any(term in normalized_key for term in PREFERENCE_TERMS)
        else:
            eligible = field_domain == domain
        if eligible:
            entities.update(normalized_text(item) for item in _atomic_values(value) if item.strip())
    return domain, tuple(sorted(entities))


# --- plan bank (tdrl/baselines/enpl/schema.py, bank.py) ---


@dataclass(frozen=True)
class PlanBankEntry:
    entry_id: str
    source_dataset: str
    source_split: str
    source_conversation_id: str
    duplicate_group_id: str
    candidate_index: int
    plan_text: str
    user_profile: dict
    goal_raw: str
    target_items: tuple[str, ...]
    demonstration_target: str
    target_resolution: str
    retrieval_domain: str
    retrieval_entities: tuple[str, ...]
    conversation_hash: str
    entity_sequence: tuple[str, ...]
    consistency_score: float
    extraction_config_hash: str
    bank_build_config_hash: str

    @classmethod
    def parse(cls, value: dict[str, Any]) -> PlanBankEntry:
        if not isinstance(value, dict) or set(value) != set(cls.__dataclass_fields__):
            raise ValueError("unknown EnPL plan-bank schema")
        converted = dict(value)
        for name in ("target_items", "retrieval_entities", "entity_sequence"):
            if not isinstance(converted[name], (list, tuple)):
                raise ValueError(f"invalid EnPL bank field: {name}")
            converted[name] = tuple(converted[name])
        entry = cls(**converted)
        if (
            entry.source_split not in {"train", "dev", "test", "unknown"}
            or entry.retrieval_domain not in ALLOWED_RETRIEVAL_DOMAINS
            or entry.candidate_index < 0
            or not 0.0 <= entry.consistency_score <= 1.0
            or not entry.plan_text.strip()
        ):
            raise ValueError("invalid EnPL plan-bank entry")
        return entry


@dataclass(frozen=True)
class RetrievedPlan:
    entry: PlanBankEntry
    overlap_score: int
    zero_overlap_fallback: bool


@dataclass(frozen=True)
class EnPLBank:
    entries: tuple[PlanBankEntry, ...]
    bank_sha256: str
    manifest_sha256: str


_BANK_LOCK = threading.Lock()
_BANK_CACHE: dict[tuple[str, str], EnPLBank] = {}


def load_bank(bank_path: str | Path, manifest_path: str | Path) -> EnPLBank:
    """The complete training-only bank, checked against its manifest; loaded once per process."""
    key = (str(Path(bank_path).resolve()), str(Path(manifest_path).resolve()))
    with _BANK_LOCK:
        if key not in _BANK_CACHE:
            bank_path, manifest_path = Path(key[0]), Path(key[1])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != BANK_SCHEMA_VERSION:
                raise ValueError("unknown EnPL bank manifest")
            if manifest.get("status") != "complete":
                raise ValueError("EnPL evaluation requires the full verified bank")
            bank_sha256 = file_sha256(bank_path)
            if manifest.get("bank_sha256") != bank_sha256:
                raise ValueError("EnPL bank hash mismatch")
            if manifest.get("eligible_splits") != ["train"] or manifest.get("test_bodies") != "sealed":
                raise ValueError("EnPL bank provenance is not training-only")
            entries = tuple(
                PlanBankEntry.parse(json.loads(line))
                for line in bank_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
            if len(entries) != manifest.get("entries") or not entries:
                raise ValueError("EnPL bank entry count mismatch")
            if any(entry.source_split != "train" for entry in entries):
                raise ValueError("EnPL bank contains a non-training entry")
            _BANK_CACHE[key] = EnPLBank(entries, bank_sha256, file_sha256(manifest_path))
        return _BANK_CACHE[key]


def retrieve_plans(entries: tuple[PlanBankEntry, ...], profile: dict[str, Any], target: Any) -> tuple[RetrievedPlan, ...]:
    """Top-k same-domain plans from distinct source conversations by entity-overlap cardinality."""
    domain, query_entities = extract_domain_entities(profile, target)
    query = set(query_entities)
    ranked = []
    for entry in entries:
        if entry.source_split != "train" or entry.retrieval_domain != domain:
            continue
        overlap = len(query & set(entry.retrieval_entities))
        ranked.append(
            (
                -overlap,
                -entry.consistency_score,
                entry.source_dataset,
                entry.source_conversation_id,
                entry.candidate_index,
                entry,
            )
        )
    ranked.sort(key=lambda item: item[:-1])
    selected: list[RetrievedPlan] = []
    used_groups: set[str] = set()
    for item in ranked:
        entry = item[-1]
        if entry.duplicate_group_id in used_groups:
            continue
        overlap = -item[0]
        selected.append(RetrievedPlan(entry, overlap, overlap == 0))
        used_groups.add(entry.duplicate_group_id)
        if len(selected) == RETRIEVAL_K:
            break
    if len(selected) != RETRIEVAL_K:
        raise ValueError(f"fewer than {RETRIEVAL_K} distinct EnPL demonstrations for domain {domain}")
    return tuple(selected)


# --- prompts (tdrl/baselines/enpl/prompts.py) ---


def template_text(name: str) -> str:
    value = (TEMPLATE_ROOT / name).read_text(encoding="utf-8")
    if not value.endswith("\n"):
        raise ValueError(f"EnPL template must end in newline: {name}")
    return value


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def render_examples(examples: tuple[RetrievedPlan, ...]) -> str:
    blocks = []
    for index, retrieved in enumerate(examples, start=1):
        entry = retrieved.entry
        blocks.append(
            "\n".join(
                (
                    f"Example {index}:",
                    "Target: " + _json(entry.demonstration_target),
                    "User Setting: " + _json(entry.user_profile),
                    "Plan: " + _json(entry.plan_text),
                )
            )
        )
    return "\n\n".join(blocks)


def render_plan_prompt(scenario: dict[str, Any], examples: tuple[RetrievedPlan, ...]) -> str:
    return ENPL_PLAN_POLICY + "\n" + template_text(PLAN_TEMPLATE).format(
        examples=render_examples(examples),
        target=_json(scenario["target"]),
        user_setting=_json(scenario["profile"]),
        knowledge=_json(scenario["knowledge"]),
    )


def render_response_prompt(scenario: dict[str, Any], plan: str) -> str:
    return ASSISTANT_POLICY + "\n" + template_text(RESPONSE_TEMPLATE).format(
        target=_json(scenario["target"]),
        user_setting=_json(scenario["profile"]),
        knowledge=_json(scenario["knowledge"]),
        plan=_json(plan),
    )


def with_history(prompt: str, history: list[Message]) -> str:
    """Insert the history before the template's final cue line, where its chat messages would follow."""
    head, cue = prompt.rstrip("\n").rsplit("\n", 1)
    return f"{head}\n{format_history(history)}\n{cue}"


def history_characters(history: list[Message]) -> int:
    return sum(len(message.text) for message in history)


def bounded_plan_prompt(
    scenario: dict[str, Any], retrieved: tuple[RetrievedPlan, ...], history: list[Message], max_characters: int
) -> tuple[str, tuple[RetrievedPlan, ...]]:
    """Drop the lowest-ranked demonstrations until prompt + history fit (none left: keep the last try)."""
    examples = list(retrieved)
    used = history_characters(history)
    while True:
        prompt = render_plan_prompt(scenario, tuple(examples))
        if len(prompt) + used <= max_characters or not examples:
            return prompt, tuple(examples)
        examples.pop()


# --- generations (tdrl/baselines/enpl/planner.py) ---

ROLE_BOUNDARY = re.compile(r"(?:^|\n)\s*(?:user|assistant|ai)\s*:\s*", re.IGNORECASE)
NUMBERED_PLAN_STEP = re.compile(r"(?m)^\s*\d+[.)]\s*\S")
BULLETED_PLAN_STEP = re.compile(r"(?m)^\s*[-*•]\s+\S")


def single_response(text: str) -> tuple[str, bool]:
    """The first assistant utterance; whether no further role turn followed it."""
    raw = (text or "").strip()
    cleaned = re.sub(r"^\s*(?:assistant|ai)\s*:\s*", "", raw, flags=re.IGNORECASE)
    boundary = ROLE_BOUNDARY.search(cleaned)
    if boundary:
        cleaned = cleaned[: boundary.start()].strip()
    return (cleaned or raw), boundary is None


def parse_plan(text: str) -> tuple[str, int, str, bool]:
    plan = (text or "").strip()
    numbered_steps = len(NUMBERED_PLAN_STEP.findall(plan))
    bulleted_steps = len(BULLETED_PLAN_STEP.findall(plan))
    steps = numbered_steps + bulleted_steps
    if numbered_steps and not bulleted_steps:
        plan_format = "numbered"
    elif bulleted_steps and not numbered_steps:
        plan_format = "bulleted"
    elif steps:
        plan_format = "mixed_list"
    else:
        plan_format = "free_text"
    return plan, steps, plan_format, steps >= 2


@dataclass
class EnPLAssistant:
    client: TextGenerationClient
    model: str
    enpl_bank_path: str | Path
    enpl_bank_manifest_path: str | Path
    enpl_max_input_characters: int = DEFAULT_MAX_INPUT_CHARACTERS
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "enpl"
    _bank: EnPLBank | None = field(default=None, init=False, repr=False)
    _retrieved: dict[str, tuple[RetrievedPlan, ...]] = field(default_factory=dict, init=False, repr=False)
    _turns: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.enpl_max_input_characters = int(self.enpl_max_input_characters)
        self._bank = load_bank(self.enpl_bank_path, self.enpl_bank_manifest_path)

    def _generate(self, prompt: str) -> str:
        return self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )

    def retrieve(self, scenario: Scenario) -> tuple[RetrievedPlan, ...]:
        # Retrieval reads only the profile and target, so it is the same at every turn.
        if scenario.id not in self._retrieved:
            visible = visible_scenario(scenario)
            self._retrieved = {scenario.id: retrieve_plans(self._bank.entries, visible["profile"], visible["target"])}
        return self._retrieved[scenario.id]

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        if not history:
            self._turns = []
        visible = visible_scenario(scenario)
        retrieved = self.retrieve(scenario)
        plan_prompt, examples = bounded_plan_prompt(visible, retrieved, history, self.enpl_max_input_characters)
        raw_plan = self._generate(with_history(plan_prompt, history))
        plan, plan_steps, plan_format, plan_format_valid = parse_plan(raw_plan)
        response_prompt = render_response_prompt(visible, plan)
        raw_response = self._generate(with_history(response_prompt, history))
        response, response_format_valid = single_response(raw_response)
        plan_characters = len(plan_prompt) + history_characters(history)
        response_characters = len(response_prompt) + history_characters(history)
        self._turns.append(
            {
                "turn": turn_index(history),
                "retrieval_domain": target_domain(visible["target"]),
                "retrieved_entry_ids": [item.entry.entry_id for item in examples],
                "retrieval_overlap_scores": [item.overlap_score for item in examples],
                "examples_used": len(examples),
                "examples_dropped_for_context": len(retrieved) - len(examples),
                "plan_prompt_sha256": digest(plan_prompt),
                "response_prompt_sha256": digest(response_prompt),
                "plan_input_characters": plan_characters,
                "response_input_characters": response_characters,
                "context_overflow": max(plan_characters, response_characters) > self.enpl_max_input_characters,
                "plan": plan,
                "plan_steps": plan_steps,
                "plan_format": plan_format,
                "plan_format_valid": plan_format_valid,
                "raw_response": raw_response,
                "response_format_valid": response_format_valid,
            }
        )
        return normalize_role_output(response)

    def get_assistant_meta(self) -> dict[str, Any]:
        return {
            "method": "EnPL",
            "policy_version": ENPL_POLICY_VERSION,
            "bank_sha256": self._bank.bank_sha256,
            "bank_manifest_sha256": self._bank.manifest_sha256,
            "turns": list(self._turns),
        }
