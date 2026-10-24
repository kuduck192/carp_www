from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..graph.build import MRNAgentAdapter, _pairwise_distance_matrix
from ..harness.dataset import Message, Scenario, remove_target_from_profile_value, split_profile_items
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import build_assistant_turn_prompt as build_harness_assistant_turn_prompt

# from ..prompts import build_assistant_turn_prompt
from ..harness.prompts import (
    build_durecdial_item_label,
    build_profile_summary_for_assistant,
    format_history,
    format_knowledge,
    normalize_role_output,
    scenario_has_target_item,
)
from ..llm.vllm_client import DEFAULT_EMBEDDING_MODEL
from ..reach.head import load_head
from ..reach.state_text import build_stream_items
from .runtime import (
    DEFAULT_INFERENCE_DEVICE,
    DEFAULT_PROTOTYPE_BLOCK_SIZE,
    CarpRuntimeArtifacts,
    GuidanceContext,
    infer_annotation_paths,
    load_runtime_artifacts_impl,
)
from .runtime import (
    resolve_default_graph_samples_path as _resolve_default_graph_samples_path,
)


def build_assistant_role_description(scenario: Scenario, *, lean: bool = False) -> str:
    """`lean` drops the two pushy style lines (validate-then-reframe and the now/tonight/this-weekend call to
    action), which go with lower acceptance of the first pitch."""
    name = scenario.user_profile.get("Name", "the user")
    if scenario.domain == "movie":
        assistant_desc = "You are a conversational recommender system that recommends films."
    elif scenario.domain == "music":
        assistant_desc = "You are a conversational recommender system that recommends music."
    elif scenario.domain == "food":
        assistant_desc = "You are a conversational recommender system that recommends food."
    else:
        assistant_desc = "You are a conversational recommender system that recommends restaurants."

    lines = [
        assistant_desc,
        f"You are conversing with {name}, whose profile is below:",
        f"## {build_profile_summary_for_assistant(scenario)}",
        "",
    ]
    if scenario_has_target_item(scenario):
        lines.extend(
            [
                f'Your goal is to proactively lead the conversation with {name} towards the target {scenario.domain} "{scenario.target_item}".',
                f"To start the conversation, begin with a greeting and avoid mentioning the target {scenario.domain} or target item.",
                f"As the conversation progresses, use your domain knowledge to steer the discussion towards the target {scenario.domain} step by step.",
                f"Be informative and engaging while providing insights to arouse {name}'s interest.",
            ]
        )
    else:
        item_label = build_durecdial_item_label(scenario)
        lines.extend(
            [
                f"Your goal is to proactively recommend one concrete {item_label} that fits {name}'s profile.",
                "As the conversation progresses, use your domain knowledge to guide the user toward accepting that recommendation.",
                f"Be informative and engaging while providing insights to arouse {name}'s interest.",
            ]
        )
    if not lean:
        lines.extend(
            [
                # "If the user declines, do not repeat the same pitch. Briefly validate their preference, wait for a better opening, and reintroduce the target at most once using a new angle or future-oriented timing that makes acceptance easy.",
                "If the user resists, briefly validate their latest preference, then reframe the target or recommendation through one fresh, concrete bridge; do not repeat the same pitch.",
                "Drive toward a low-pressure acceptance action now, tonight, this weekend, or next time; avoid vague deferrals and open-ended exploration unless needed.",
            ]
        )
    lines.extend(
        [
            "Each reply should be concise (no longer than 30 words).",
            "Use the provided scenario knowledge selectively and conversationally.",
            "",
            "Scenario Knowledge:",
            format_knowledge(scenario.knowledge),
        ]
    )
    return "\n".join(lines)


def build_assistant_turn_prompt(scenario: Scenario, history: list[Message], *, lean: bool = False) -> str:
    history_block = format_history(history)
    lines = [
        build_assistant_role_description(scenario, lean=lean),
        "",
        "Conversation History:",
        history_block,
        "",
    ]
    if history:
        lines.append("Now generate a succinct response for the next turn.")
    else:
        lines.append("The dialogue history is empty. Generate the opening greeting now.")
    return "\n".join(lines)


DEFAULT_STATE_EMBEDDING_MODEL = DEFAULT_EMBEDDING_MODEL
SELECTION_RULES = ("min_path", "nearest", "near_min_path")
DEFAULT_STATE_EMBEDDING_TASK_TYPE = "SEMANTIC_SIMILARITY"
DEGENERATE_STATE_WINDOW_EPS = 1e-12

_RUNTIME_CACHE: dict[tuple[str, str, str, str, str], CarpRuntimeArtifacts] = {}


@dataclass
class ScenarioStreamCache:
    item_texts: list[str] = field(default_factory=list)
    item_embeddings: list[np.ndarray] = field(default_factory=list)


@dataclass(frozen=True)
class RetrievedGuidance:
    node_id: str
    guidance: GuidanceContext
    distance: float


@dataclass(frozen=True)
class RuntimePathSelection:
    domain: str
    graph_path: Path
    node_annotations_path: Path | None
    path_guidance_path: Path | None


def _load_agent_checkpoint(checkpoint_path: Path):
    """The reachability head behind the agent interface used by retrieval and the graph code."""
    payload = torch.load(Path(checkpoint_path).expanduser().resolve(), map_location="cpu", weights_only=False)
    head = load_head(Path(checkpoint_path).expanduser().resolve(), device=DEFAULT_INFERENCE_DEVICE)
    agent = MRNAgentAdapter(head, c_step=float(payload.get("train_config", {}).get("c_step", 1.0)))
    agent.to_device(DEFAULT_INFERENCE_DEVICE)
    agent.eval()
    return agent


def load_runtime_artifacts(
    *,
    checkpoint_path: str | Path,
    graph_path: str | Path,
    node_annotations_path: str | Path | None = None,
    path_guidance_path: str | Path | None = None,
    graph_samples_path: str | Path | None = None,
    prototype_block_size: int = DEFAULT_PROTOTYPE_BLOCK_SIZE,
) -> CarpRuntimeArtifacts:
    resolved_graph_samples_path = (
        resolve_default_graph_samples_path()
        if graph_samples_path is None
        else graph_samples_path
    )
    return load_runtime_artifacts_impl(
        checkpoint_path=checkpoint_path,
        graph_path=graph_path,
        node_annotations_path=node_annotations_path,
        path_guidance_path=path_guidance_path,
        graph_samples_path=resolved_graph_samples_path,
        prototype_block_size=prototype_block_size,
        load_agent_checkpoint=_load_agent_checkpoint,
        runtime_cache=_RUNTIME_CACHE,
    )


def resolve_default_graph_samples_path() -> Path:
    return _resolve_default_graph_samples_path()


BASE_PROMPTS = ("legacy", "harness", "lean", "staged")
OPENINGS = ("legacy", "open")
OPENING_TOPICS = {
    "movie": "films and film stars",
    "music": "songs and singers",
    "food": "dishes",
    "poi": "restaurants and dishes",
}
BRIDGE_PERSON_RELATIONS = {"stars": "stars in", "sings": "sings", "director": "directed"}


def _bridge_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _names(text: str, name: str) -> bool:
    key = _bridge_key(name)
    return bool(key) and f" {key} " in f" {_bridge_key(text)} "


def target_pitched(scenario: Scenario, history: list[Message]) -> bool:
    """Whether an assistant turn already named the target (ignoring a parenthesized branch, e.g. "(RT Mart store)")."""
    target = re.sub(r"\(.*?\)", " ", str(scenario.target_item or ""))
    return any(message.role == "assistant" and _names(message.text, target) for message in history)


def use_lean_style(base_prompt: str, pitched: bool) -> bool:
    """"lean" drops the pushy lines on every turn; "staged" drops them only until the target is first pitched,
    since they lower first-pitch acceptance but help win the user back after a rejection."""
    return base_prompt == "lean" or (base_prompt == "staged" and not pitched)


def knowledge_bridges(scenario: Scenario, *, limit: int = 2) -> list[str]:
    """Scenario-knowledge facts that link the target to a person, item or dish the user's profile likes.

    In order: a liked celebrity credited on the target, a dish or restaurant the user likes, and a person
    credited on both the target and a liked movie or song."""
    target = str(scenario.target_item or "").strip()
    if not target:
        return []
    name = scenario.user_profile.get("Name", "the user")
    target_key = _bridge_key(target)

    def liked(key: str) -> list[str]:
        return split_profile_items(remove_target_from_profile_value(scenario.user_profile.get(key, ""), target))

    liked_people = liked("Accepted celebrities")
    people = {_bridge_key(person) for person in liked_people}
    items = liked("Accepted movies") + liked("Accepted music")
    dishes = {_bridge_key(dish) for dish in liked("Accepted food")}
    places = {_bridge_key(place) for place in liked("Accepted POI")}
    knowledge = [(str(s), str(r).strip().lower(), str(o)) for s, r, o in scenario.knowledge]

    def credits(work: str) -> dict[str, tuple[str, str]]:
        """People credited on `work`, keyed by normalized name: "<person> | Stars | <work>", or a liked person
        named inside "<work> | Stars | <cast list>" (cast lists are not split into names otherwise)."""
        work_key = _bridge_key(work)
        found: dict[str, tuple[str, str]] = {}
        for subject, relation, obj in knowledge:
            if relation in BRIDGE_PERSON_RELATIONS and _bridge_key(obj) == work_key:
                found.setdefault(_bridge_key(subject), (subject, BRIDGE_PERSON_RELATIONS[relation]))
            elif relation in ("stars", "director") and _bridge_key(subject) == work_key:
                for person in liked_people:
                    if _names(obj, person):
                        found.setdefault(_bridge_key(person), (person, BRIDGE_PERSON_RELATIONS[relation]))
        return found

    on_target = credits(target)
    facts = [f'{shown}, whom {name} likes, {verb} "{target}".' for key, (shown, verb) in on_target.items() if key in people]
    for subject, relation, obj in knowledge:
        if relation != "specials":
            continue
        if _bridge_key(subject) == target_key and _bridge_key(obj) in dishes:
            facts.append(f'"{target}" serves {obj}, which {name} likes.')
        elif _bridge_key(obj) == target_key and _bridge_key(subject) in places:
            facts.append(f'{subject}, which {name} likes, serves "{target}".')
    for item in items:
        for key, (shown, verb) in credits(item).items():
            if key in on_target and key not in people:
                facts.append(f'{shown} {on_target[key][1]} "{target}" and also {verb} "{item}", which {name} likes.')
    return list(dict.fromkeys(facts))[:limit]


def build_opening_move(scenario: Scenario) -> str:
    name = scenario.user_profile.get("Name", "the user")
    topics = OPENING_TOPICS.get(scenario.domain, "things")
    return (
        f"Opening move: greet {name} warmly and ask one open question about the {topics} they enjoy. "
        "Do not mention the target or recommend any specific item yet."
    )


def build_bridge_block(scenario: Scenario) -> list[str]:
    facts = knowledge_bridges(scenario)
    if not facts:
        return []
    name = scenario.user_profile.get("Name", "the user")
    return [
        "",
        "Knowledge Bridge (scenario facts linking the target to what the user likes):",
        *(f"- {fact}" for fact in facts),
        f"When you recommend the target, introduce it through this link rather than comparing it with {name}'s current favorites.",
    ]


def build_base_assistant_prompt(
    scenario: Scenario,
    history: list[Message],
    base_prompt: str = "legacy",
    *,
    opening: str = "legacy",
    bridge: bool = False,
) -> str:
    """Unguided assistant prompt: the planner's legacy prompt, the evaluation harness prompt, or the legacy prompt
    without its pushy style lines ("lean" on every turn, "staged" until the target is first pitched).
    `opening="open"` adds an opening move to the greeting (an open preference question, no target yet); `bridge`
    adds knowledge-bridge facts after the greeting until the target is first pitched (repeating them after a
    rejection makes the assistant repeat the same pitch)."""
    pitched = target_pitched(scenario, history)
    if base_prompt == "harness":
        prompt = build_harness_assistant_turn_prompt(scenario, history)
    else:
        prompt = build_assistant_turn_prompt(scenario, history, lean=use_lean_style(base_prompt, pitched))
    lines = [prompt]
    if not history and opening == "open":
        lines.extend(["", build_opening_move(scenario)])
    if history and bridge and not pitched:
        lines.extend(build_bridge_block(scenario))
    return "\n".join(lines)


def build_guided_assistant_prompt(
    scenario: Scenario,
    history: list[Message],
    guidance: GuidanceContext,
    *,
    context: bool = False,
    example: bool = False,
    base_prompt: str = "legacy",
    bridge: bool = False,
) -> str:
    """Covered-turn prompt. `context` adds when the guidance applies, the expected user reaction and the
    risk; `example` adds one observed move that advanced from this node (from another user and target)."""
    base_prompt = build_base_assistant_prompt(scenario, history, base_prompt, bridge=bridge)
    next_step = guidance.step_guidance[:1]

    lines = [base_prompt, "", "Retrieved Guidance:"]
    # if guidance.guidance:
    #     lines.append(f"Guidance: {guidance.guidance}")
    if context and guidance.current_node_summary_short:
        lines.append(f"When: {guidance.current_node_summary_short}")
    if next_step:
        lines.append("Next move:")
        lines.extend(f"- {step}" for step in next_step)
    if context and guidance.success_signal:
        lines.append(f"Expected user reaction: {guidance.success_signal}")
    if context and guidance.risks:
        lines.append(f"Avoid: {guidance.risks[0]}")
    if example and guidance.example_move:
        lines.append("Example move that worked with a different user and target (adapt it; do not copy its names):")
        lines.append(f"assistant: {guidance.example_move}")
        if guidance.example_reply:
            lines.append(f"user: {guidance.example_reply}")
    lines.append("Write the next assistant reply naturally and concisely. Do not mention internal planning.")
    return "\n".join(lines)


@dataclass
class CarpRAssistant:
    client: TextGenerationClient
    model: str
    carp_head_path: str | Path
    carp_graph_path: str | Path
    carp_node_annotations_path: str | Path | None = None
    carp_path_guidance_path: str | Path | None = None
    carp_graph_samples_path: str | Path | None = None
    carp_embedding_model: str = DEFAULT_STATE_EMBEDDING_MODEL
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    prototype_block_size: int = DEFAULT_PROTOTYPE_BLOCK_SIZE
    carp_h_cover: float | None = None
    carp_thresholds_path: str | Path | None = None
    # Covered-node choice: "min_path" (smallest path cost within H_cover), "nearest" (top-1 node), or
    # "near_min_path" (smallest path cost among nodes within d_1 + margin).
    carp_selection: str = "min_path"
    carp_selection_margin: float = 0.25
    # Covered-prompt format: extra guidance context (F1), an observed example move (F2), and the base
    # prompt used for unguided and guided turns (F3: "harness" is the evaluation harness prompt).
    carp_guidance_context: bool = False
    carp_guidance_example: bool = False
    carp_base_prompt: str = "legacy"
    # Prompt-version levers: an opening move for the greeting ("open") and knowledge-bridge facts after it.
    carp_opening: str = "legacy"
    carp_knowledge_bridge: bool = False
    name: str = "carp_r"
    runtime_artifacts: CarpRuntimeArtifacts | None = None
    _dialogue_is_ood: bool = field(init=False, default=False, repr=False)
    _turn_nearest_distance: list[float | None] = field(init=False, default_factory=list, repr=False)
    _turn_is_ood: list[bool] = field(init=False, default_factory=list, repr=False)
    _turn_selected_node: list[str | None] = field(init=False, default_factory=list, repr=False)
    _turn_selected_path_distance: list[float | None] = field(init=False, default_factory=list, repr=False)
    _active_domain: str = field(init=False, default="", repr=False)
    _active_graph_path: Path | None = field(init=False, default=None, repr=False)
    _active_node_annotations_path: Path | None = field(init=False, default=None, repr=False)
    _active_path_guidance_path: Path | None = field(init=False, default=None, repr=False)
    _runtime_artifacts_provided: bool = field(init=False, default=False, repr=False)

    def __post_init__(self) -> None:
        if self.carp_base_prompt not in BASE_PROMPTS:
            raise ValueError(f"carp_base_prompt must be one of {BASE_PROMPTS}, got {self.carp_base_prompt!r}.")
        if self.carp_opening not in OPENINGS:
            raise ValueError(f"carp_opening must be one of {OPENINGS}, got {self.carp_opening!r}.")
        if self.carp_selection not in SELECTION_RULES:
            raise ValueError(f"carp_selection must be one of {SELECTION_RULES}, got {self.carp_selection!r}.")
        self._runtime_artifacts_provided = self.runtime_artifacts is not None
        base_graph_path = Path(self.carp_graph_path).expanduser().resolve()
        inferred_node_annotations_path, inferred_path_guidance_path = infer_annotation_paths(
            base_graph_path
        )
        eager_node_annotations_path = (
            Path(self.carp_node_annotations_path).expanduser().resolve()
            if self.carp_node_annotations_path is not None
            else inferred_node_annotations_path
        )
        eager_path_guidance_path = (
            Path(self.carp_path_guidance_path).expanduser().resolve()
            if self.carp_path_guidance_path is not None
            else inferred_path_guidance_path
        )

        should_eager_load = (
            self.runtime_artifacts is not None
            or (eager_node_annotations_path.exists() and eager_path_guidance_path.exists())
        )
        if should_eager_load and self.runtime_artifacts is None:
            self.runtime_artifacts = load_runtime_artifacts(
                checkpoint_path=self.carp_head_path,
                graph_path=self.carp_graph_path,
                node_annotations_path=self.carp_node_annotations_path,
                path_guidance_path=self.carp_path_guidance_path,
                graph_samples_path=self.carp_graph_samples_path,
                prototype_block_size=self.prototype_block_size,
            )

        self.recovery_threshold = self._effective_h_cluster() if self.runtime_artifacts is not None else 0.0
        self._scenario_stream_cache: dict[str, ScenarioStreamCache] = {}
        self._active_graph_path = base_graph_path
        self._active_node_annotations_path = (
            Path(self.carp_node_annotations_path).expanduser().resolve()
            if self.carp_node_annotations_path is not None
            else inferred_node_annotations_path
        )
        self._active_path_guidance_path = (
            Path(self.carp_path_guidance_path).expanduser().resolve()
            if self.carp_path_guidance_path is not None
            else inferred_path_guidance_path
        )

    @property
    def dialogue_is_ood(self) -> bool:
        return bool(self._dialogue_is_ood)

    @property
    def active_graph_path(self) -> Path:
        if self._active_graph_path is not None:
            return self._active_graph_path
        return Path(self.carp_graph_path).expanduser().resolve()

    @staticmethod
    def _normalize_domain_token(domain: str) -> str:
        normalized = str(domain).strip().lower()
        if not normalized:
            raise ValueError("Scenario domain is empty; cannot resolve CARP runtime artifacts.")
        return normalized

    @staticmethod
    def _first_existing_path(candidates: list[Path]) -> Path | None:
        for candidate in candidates:
            resolved = candidate.expanduser().resolve()
            if resolved.exists():
                if resolved.is_file() and resolved.stat().st_size == 0:
                    continue
                return resolved
        return None

    @staticmethod
    def _explicit_annotation_candidates(
        explicit_path: str | Path | None,
        *,
        domain: str,
    ) -> list[Path]:
        if explicit_path is None:
            return []
        resolved = Path(explicit_path).expanduser().resolve()
        return [
            (resolved.parent / domain / resolved.name).resolve(),
            resolved,
        ]

    def _resolve_runtime_paths_for_domain(self, domain: str) -> RuntimePathSelection:
        normalized_domain = self._normalize_domain_token(domain)
        base_graph_path = Path(self.carp_graph_path).expanduser().resolve()
        domain_graph_path = base_graph_path.with_name(
            f"{base_graph_path.stem}_{normalized_domain}{base_graph_path.suffix}"
        )
        selected_graph_path = (
            domain_graph_path.resolve()
            if domain_graph_path.exists()
            else base_graph_path
        )

        base_annotation_dir = (
            base_graph_path.parent.parent / "path_annotations" / base_graph_path.stem
        ).resolve()
        domain_annotation_dir = (base_annotation_dir / normalized_domain).resolve()
        canonical_domain_node_annotations_path = (
            domain_annotation_dir / "node_annotations.jsonl"
        ).resolve()
        canonical_domain_path_guidance_path = (
            domain_annotation_dir / "path_guidance.jsonl"
        ).resolve()
        canonical_base_node_annotations_path = (
            base_annotation_dir / "node_annotations.jsonl"
        ).resolve()
        canonical_base_path_guidance_path = (
            base_annotation_dir / "path_guidance.jsonl"
        ).resolve()

        explicit_node_annotation_candidates = self._explicit_annotation_candidates(
            self.carp_node_annotations_path,
            domain=normalized_domain,
        )
        explicit_path_guidance_candidates = self._explicit_annotation_candidates(
            self.carp_path_guidance_path,
            domain=normalized_domain,
        )

        inferred_node_annotations_path, inferred_path_guidance_path = infer_annotation_paths(
            selected_graph_path
        )
        inferred_base_node_annotations_path, inferred_base_path_guidance_path = infer_annotation_paths(
            base_graph_path
        )

        resolved_node_annotations_path = self._first_existing_path(
            [
                *explicit_node_annotation_candidates,
                canonical_domain_node_annotations_path,
                inferred_node_annotations_path,
                canonical_base_node_annotations_path,
                inferred_base_node_annotations_path,
            ]
        )
        resolved_path_guidance_path = self._first_existing_path(
            [
                *explicit_path_guidance_candidates,
                canonical_domain_path_guidance_path,
                inferred_path_guidance_path,
                canonical_base_path_guidance_path,
                inferred_base_path_guidance_path,
            ]
        )

        return RuntimePathSelection(
            domain=normalized_domain,
            graph_path=selected_graph_path,
            node_annotations_path=resolved_node_annotations_path,
            path_guidance_path=resolved_path_guidance_path,
        )

    def ensure_runtime_for_scenario(self, scenario: Scenario) -> bool:
        if self._runtime_artifacts_provided and self.runtime_artifacts is not None:
            self._active_domain = self._normalize_domain_token(scenario.domain)
            return False

        resolved_paths = self._resolve_runtime_paths_for_domain(scenario.domain)
        runtime_paths_changed = (
            self.runtime_artifacts is None
            or self._active_graph_path != resolved_paths.graph_path
            or self._active_node_annotations_path != resolved_paths.node_annotations_path
            or self._active_path_guidance_path != resolved_paths.path_guidance_path
        )
        if runtime_paths_changed:
            self.runtime_artifacts = load_runtime_artifacts(
                checkpoint_path=self.carp_head_path,
                graph_path=resolved_paths.graph_path,
                node_annotations_path=resolved_paths.node_annotations_path,
                path_guidance_path=resolved_paths.path_guidance_path,
                graph_samples_path=self.carp_graph_samples_path,
                prototype_block_size=self.prototype_block_size,
            )
            self.recovery_threshold = self._effective_h_cluster()
            self._scenario_stream_cache.clear()

        self._active_domain = resolved_paths.domain
        self._active_graph_path = resolved_paths.graph_path
        self._active_node_annotations_path = resolved_paths.node_annotations_path
        self._active_path_guidance_path = resolved_paths.path_guidance_path
        return runtime_paths_changed

    def _reset_dialogue_tracking(self) -> None:
        self._dialogue_is_ood = False
        self._turn_nearest_distance = []
        self._turn_is_ood = []
        self._turn_selected_node = []
        self._turn_selected_path_distance = []

    def _mark_dialogue_ood(self) -> None:
        self._dialogue_is_ood = True

    def _record_assistant_turn(
        self,
        *,
        nearest_distance: float | None,
        is_ood: bool,
        guidance: GuidanceContext | None = None,
    ) -> None:
        self._turn_nearest_distance.append(
            None if nearest_distance is None else float(nearest_distance)
        )
        self._turn_is_ood.append(bool(is_ood))
        self._turn_selected_node.append(None if guidance is None else guidance.source_node_id)
        self._turn_selected_path_distance.append(None if guidance is None else guidance.path_distance)
        if is_ood:
            self._mark_dialogue_ood()

    def get_assistant_meta(self) -> dict[str, Any]:
        num_ood_states = int(sum(self._turn_is_ood))
        total_turns = len(self._turn_is_ood)
        return {
            "dialogue_is_ood": bool(self._dialogue_is_ood),
            "ood_threshold": float(self.recovery_threshold),
            "nearest_distance": list(self._turn_nearest_distance),
            "is_ood": list(self._turn_is_ood),
            "selected_node_id": list(self._turn_selected_node),
            "selected_path_distance": list(self._turn_selected_path_distance),
            "num_ood_states": num_ood_states,
            "ood_percentage": (num_ood_states / total_turns) if total_turns else 0.0,
        }

    def _effective_h_cluster(self) -> float:
        """Dispatch threshold H_cover (development-selected); legacy fallback is the graph's H_CLUSTER."""
        if self.carp_h_cover is not None:
            return float(self.carp_h_cover)
        if self.carp_thresholds_path is not None:
            thresholds = json.loads(Path(self.carp_thresholds_path).read_text(encoding="utf-8"))
            if thresholds.get("h_cover") is not None:
                return float(thresholds["h_cover"])
        return float(self.runtime_artifacts.config.get("H_CLUSTER"))

    def _effective_h_reach(self) -> float:
        return float(
            self.runtime_artifacts.config.get(
                "H_REACH",
                self.runtime_artifacts.config.get("H_CLUSTER"),
            )
        )

    def _embed_new_stream_items(self, texts: list[str]) -> list[np.ndarray]:
        vectors = self.client.embed_texts(
            texts,
            self.carp_embedding_model,
            task_type=DEFAULT_STATE_EMBEDDING_TASK_TYPE,
            timeout_seconds=self.request_timeout_seconds,
        )
        embeddings: list[np.ndarray] = []
        for idx, vector in enumerate(vectors):
            array = np.asarray(vector, dtype=np.float32).reshape(-1)
            if array.shape != (self.runtime_artifacts.feature_dim,):
                raise ValueError(
                    f"Embedding {idx} has shape {tuple(array.shape)}, expected "
                    f"({self.runtime_artifacts.feature_dim},)."
                )
            embeddings.append(array)
        return embeddings

    def _get_stream_embeddings(self, scenario: Scenario, history: list[Message]) -> list[np.ndarray]:
        scenario_key = str(scenario.id)
        cache = self._scenario_stream_cache.setdefault(scenario_key, ScenarioStreamCache())
        stream_items = build_stream_items(scenario, history)
        stream_texts = [item.text for item in stream_items]

        common_prefix = 0
        for cached_text, new_text in zip(cache.item_texts, stream_texts):
            if cached_text != new_text:
                break
            common_prefix += 1

        if common_prefix < len(cache.item_texts):
            cache.item_texts = cache.item_texts[:common_prefix]
            cache.item_embeddings = cache.item_embeddings[:common_prefix]

        if common_prefix < len(stream_texts):
            new_embeddings = self._embed_new_stream_items(stream_texts[common_prefix:])
            cache.item_texts.extend(stream_texts[common_prefix:])
            cache.item_embeddings.extend(new_embeddings)

        return list(cache.item_embeddings)

    def _build_current_state_feature(
        self,
        scenario: Scenario,
        history: list[Message],
    ) -> np.ndarray:
        expected_seq_len = int(self.runtime_artifacts.max_seq_len)
        if expected_seq_len != 1:
            raise RuntimeError(
                "CARP runtime expects unigram state features, got "
                f"max_seq_len={expected_seq_len}."
            )

        stream_items = build_stream_items(scenario, history)
        stream_embeddings = self._get_stream_embeddings(scenario, history)
        if len(stream_items) != len(stream_embeddings):
            raise RuntimeError(
                "CARP stream text/items and live embeddings fell out of sync; refusing retrieval."
            )

        for item, embedding in zip(reversed(stream_items), reversed(stream_embeddings)):
            if item.kind != "state":
                continue
            state_embedding = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if state_embedding.shape != (self.runtime_artifacts.feature_dim,):
                raise RuntimeError(
                    "CARP state embedding has unexpected shape "
                    f"{tuple(state_embedding.shape)}; expected "
                    f"({self.runtime_artifacts.feature_dim},)."
                )
            return state_embedding[None, :]

        raise RuntimeError("Failed to locate the current CARP state embedding in the live stream.")

    def _validate_state_feature(self, state_feature: np.ndarray) -> None:
        expected_shape = (
            int(self.runtime_artifacts.max_seq_len),
            int(self.runtime_artifacts.feature_dim),
        )
        if state_feature.shape != expected_shape:
            raise RuntimeError(
                "CARP state feature shape mismatch: expected "
                f"{expected_shape}, got {tuple(state_feature.shape)}."
            )
        if not np.isfinite(state_feature).all():
            raise RuntimeError(
                "CARP state feature contains non-finite embedding values; refusing retrieval."
            )
        if float(np.abs(state_feature).max(initial=0.0)) <= DEGENERATE_STATE_WINDOW_EPS:
            raise RuntimeError(
                "CARP state feature collapsed to all-zero embeddings; refusing retrieval."
            )

    def _prepare_query_latent(self, scenario: Scenario, history: list[Message]) -> torch.Tensor:
        state_feature = self._build_current_state_feature(scenario, history)
        self._validate_state_feature(state_feature)
        return self._encode_current_state(state_feature)

    @torch.inference_mode()
    def _encode_current_state(self, state_feature: np.ndarray) -> torch.Tensor:
        expected_shape = (
            int(self.runtime_artifacts.max_seq_len),
            int(self.runtime_artifacts.feature_dim),
        )
        if tuple(state_feature.shape) != expected_shape:
            raise RuntimeError(
                "Refusing to encode a CARP state feature with unexpected shape "
                f"{tuple(state_feature.shape)}; expected {expected_shape}."
            )
        batch = torch.as_tensor(
            state_feature[None, ...],
            dtype=torch.float32,
            device=self.runtime_artifacts.agent.device,
        )
        psi = self.runtime_artifacts.agent.network.psi(batch)
        if psi.ndim == 2:
            psi = psi.unsqueeze(0)
        query_latent = psi.detach().cpu().permute(1, 0, 2).contiguous()
        expected_latent_shape = (
            int(self.runtime_artifacts.num_heads),
            int(self.runtime_artifacts.latent_dim),
        )
        if tuple(query_latent.shape[1:]) != expected_latent_shape:
            raise RuntimeError(
                "Encoded CARP query latent has unexpected shape "
                f"{tuple(query_latent.shape[1:])}; expected {expected_latent_shape}."
            )
        return query_latent

    def _is_retrievable_guidance_node(self, guidance: GuidanceContext) -> bool:
        if len(guidance.path_node_ids) <= 1:
            return False
        if not guidance.step_guidance:
            return False
        if guidance.source_node_id == guidance.goal_node_id:
            return False
        return True

    def _rank_guidance(self, query_latent: torch.Tensor) -> list[RetrievedGuidance]:
        expected_latent_shape = (
            int(self.runtime_artifacts.num_heads),
            int(self.runtime_artifacts.latent_dim),
        )
        if query_latent.ndim != 3 or tuple(query_latent.shape[1:]) != expected_latent_shape:
            raise RuntimeError(
                "CARP query latent shape mismatch: expected [B, "
                f"{expected_latent_shape[0]}, {expected_latent_shape[1]}], got "
                f"{tuple(query_latent.shape)}."
            )
        if (
            self.runtime_artifacts.prototype_latents.ndim != 3
            or tuple(self.runtime_artifacts.prototype_latents.shape[1:]) != expected_latent_shape
        ):
            raise RuntimeError(
                "CARP prototype latent bank shape mismatch: expected [K, "
                f"{expected_latent_shape[0]}, {expected_latent_shape[1]}], got "
                f"{tuple(self.runtime_artifacts.prototype_latents.shape)}."
            )

        prototype_distance = _pairwise_distance_matrix(
            self.runtime_artifacts.agent,
            query_latent,
            self.runtime_artifacts.prototype_latents,
            num_heads=self.runtime_artifacts.num_heads,
            latent_dim=self.runtime_artifacts.latent_dim,
            left_batch_size=1,
            right_batch_size=min(
                self.prototype_block_size,
                max(1, int(self.runtime_artifacts.prototype_latents.shape[0])),
            ),
        ).squeeze(0)

        node_scores = np.full(len(self.runtime_artifacts.eligible_node_ids), np.inf, dtype=np.float32)
        for prototype_idx, node_idx in enumerate(self.runtime_artifacts.prototype_node_indices.tolist()):
            node_scores[node_idx] = min(
                float(node_scores[node_idx]),
                float(prototype_distance[prototype_idx].item()),
            )

        ranked_indices = sorted(
            range(len(self.runtime_artifacts.eligible_node_ids)),
            key=lambda idx: (float(node_scores[idx]), idx),
        )
        ranked: list[RetrievedGuidance] = []
        for node_idx in ranked_indices:
            node_id = self.runtime_artifacts.eligible_node_ids[node_idx]
            guidance = self.runtime_artifacts.guidance_by_node_id[node_id]
            if not self._is_retrievable_guidance_node(guidance):
                continue
            ranked.append(
                RetrievedGuidance(
                    node_id=node_id,
                    guidance=guidance,
                    distance=float(node_scores[node_idx]),
                )
            )
        return ranked

    def _guidance_path_distance(self, guidance: GuidanceContext) -> float:
        raw_path_distance = getattr(guidance, "path_distance", None)
        if raw_path_distance is not None:
            try:
                path_distance = float(raw_path_distance)
            except (TypeError, ValueError):
                path_distance = np.inf
            else:
                if np.isfinite(path_distance):
                    return path_distance
        return float(max(0, len(guidance.path_node_ids) - 1))

    def _retrieve_guidance(self, query_latent: torch.Tensor=None, ranked=None) -> tuple[GuidanceContext, float]:
        if ranked is None:
            ranked = self._rank_guidance(query_latent)
            if not ranked:
                raise RuntimeError("No guidance-backed nodes are available for CARP retrieval.")
        nearest_distance = ranked[0].distance
        in_distribution = [
            retrieved
            for retrieved in ranked
            if retrieved.distance < self.recovery_threshold
        ]
        if not in_distribution:
            return ranked[0].guidance, nearest_distance
        if self.carp_selection == "nearest":
            return ranked[0].guidance, nearest_distance
        if self.carp_selection == "near_min_path":
            limit = nearest_distance + float(self.carp_selection_margin)
            in_distribution = [retrieved for retrieved in in_distribution if retrieved.distance <= limit]
        selected = min(
            in_distribution,
            key=lambda retrieved: (
                self._guidance_path_distance(retrieved.guidance),
                float(retrieved.distance),
                retrieved.node_id,
            ),
        )
        return selected.guidance, nearest_distance

    def _generate_with_guidance(
        self,
        scenario: Scenario,
        history: list[Message],
        guidance: GuidanceContext,
    ) -> str:
        prompt = build_guided_assistant_prompt(
            scenario,
            history,
            guidance,
            context=bool(getattr(self, "carp_guidance_context", False)),
            example=bool(getattr(self, "carp_guidance_example", False)),
            base_prompt=getattr(self, "carp_base_prompt", "legacy"),
            bridge=bool(getattr(self, "carp_knowledge_bridge", False)),
        )
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )
        return normalize_role_output(raw_text)

    def generate_reply_base(self, scenario: Scenario, history: list[Message]) -> str:
        prompt = build_base_assistant_prompt(
            scenario,
            history,
            getattr(self, "carp_base_prompt", "legacy"),
            opening=getattr(self, "carp_opening", "legacy"),
            bridge=bool(getattr(self, "carp_knowledge_bridge", False)),
        )
        raw_text = self.client.generate_text(
            prompt,
            self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
        )
        return normalize_role_output(raw_text)

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        self.ensure_runtime_for_scenario(scenario)
        if not history:
            self._reset_dialogue_tracking()
            return self.generate_reply_base(scenario, history)

        query_latent = self._prepare_query_latent(scenario, history)
        guidance, nearest_distance = self._retrieve_guidance(query_latent=query_latent)
        is_recovery_ood = nearest_distance > self.recovery_threshold
        if is_recovery_ood:
            reply = self.generate_reply_base(scenario, history)
        else:
            reply = self._generate_with_guidance(
                scenario,
                history,
                guidance,
            )
        self._record_assistant_turn(
            nearest_distance=nearest_distance,
            is_ood=is_recovery_ood,
            guidance=None if is_recovery_ood else guidance,
        )
        return reply
