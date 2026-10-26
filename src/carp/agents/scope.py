"""SCOPE baseline ("Broaden your SCOPE! Efficient Multi-turn Conversation Planning for LLMs with Semantic Space",
ICLR 2025), as the colleague's SCOPE-CRS-lite (tdrl/baselines/scope, policy `scope-crs-lite-llamaguard1024-mcts-v1`).

Every turn: sample 5 candidate replies, place the dialogue and each candidate continuation in SCOPE's semantic
space, search from the current state with the candidates as the root actions, and reply with the candidate of the
highest root Q-value (models and search in scope_models.py).

Changes for this harness:
- the candidates come from the harness's own assistant prompt (the Qwen3.5 direct-LLM row), sampled at T=0.7,
  top_p 0.8, top_k 20 with one seed per (scenario, turn, candidate), so SCOPE = that baseline + semantic search;
- the search runs a fixed 14 simulations instead of 3 seconds of wall clock;
- SCOPE also writes the opening turn; the empty dialogue is the empty user turn that the semantic encoder puts in
  front of an assistant-first dialogue.
`scope_candidate_prompt="carp"` (SCOPE-V2, an analysis variant) samples the candidates from CARP's unguided prompt
instead: the planner's base prompt with CARP's opening move (the "CARP prompt, no planning" row).

Evaluation workers share one copy of the models per process. Llama Guard forwards and searches each run one at a
time (searches draw from the process-global torch RNG), which keeps a run reproducible at any worker count.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import build_assistant_turn_prompt, normalize_role_output
from .baseline_context import ROOT_SEED, derived_seed, file_sha256, turn_index, visible_context
from .carp_r import build_base_assistant_prompt
from .scope_models import (
    LlamaGuardSemanticEncoder,
    SearchConfig,
    SemanticMCTS,
    TransitionEnsemble,
    load_reward_checkpoint,
    verify_llama_guard_snapshot,
    verify_transition_manifest,
)

SCOPE_POLICY_VERSION = "scope-crs-lite-llamaguard1024-mcts-v1/fixed-simulations"
REWARD_DATASETS = {"topdial": "TopDial", "durecdial": "DuRecDial2.0"}
CANDIDATE_PROMPTS = ("harness", "carp")

_LOAD_LOCK = threading.Lock()
_ENCODE_LOCK = threading.Lock()
_SEARCH_LOCK = threading.Lock()
_RUNTIMES: dict[tuple[str, ...], ScopeRuntime] = {}


@dataclass(frozen=True)
class ScopeRuntime:
    encoder: Any
    transitions: Any
    reward: Any
    reward_dataset: str
    provenance: dict[str, str]


def load_scope_runtime(
    llama_guard_path: str | Path,
    llama_guard_manifest_path: str | Path,
    transition_path: str | Path,
    reward_path: str | Path,
    *,
    device: str = "cuda",
    verify_hashes: bool = True,
) -> ScopeRuntime:
    """Llama Guard, the transition ensemble and the reward head, checked against their manifests; once per process."""
    key = tuple(str(Path(path).resolve()) for path in (llama_guard_path, transition_path, reward_path)) + (device,)
    with _LOAD_LOCK:
        if key not in _RUNTIMES:
            provenance = {
                "llama_guard_manifest_sha256": verify_llama_guard_snapshot(
                    llama_guard_path, llama_guard_manifest_path, check_hashes=verify_hashes
                ),
                "transition_manifest_sha256": verify_transition_manifest(transition_path, check_hashes=verify_hashes),
                "reward_checkpoint_sha256": file_sha256(reward_path),
            }
            reward, metadata = load_reward_checkpoint(reward_path, device)
            _RUNTIMES[key] = ScopeRuntime(
                encoder=LlamaGuardSemanticEncoder(llama_guard_path, device),
                transitions=TransitionEnsemble.load(transition_path, device),
                reward=reward,
                reward_dataset=str(metadata.get("dataset")),
                provenance=provenance,
            )
        return _RUNTIMES[key]


def goal_messages(scenario: Scenario) -> list[dict[str, str]]:
    """The goal state: the visible target, profile and knowledge as one user turn (tdrl target_messages)."""
    return [{"role": "user", "content": "Recommendation goal and permitted context:\n" + visible_context(scenario)}]


def chat_rows(history: list[Message]) -> list[dict[str, str]]:
    return [{"role": message.role, "content": message.text} for message in history] or [{"role": "user", "content": ""}]


@dataclass
class ScopeAssistant:
    client: TextGenerationClient
    model: str
    scope_llama_guard_path: str | Path
    scope_llama_guard_manifest_path: str | Path
    scope_transition_path: str | Path
    scope_reward_path: str | Path
    scope_candidates: int = 5
    scope_candidate_prompt: str = "harness"
    scope_simulations: int = 14
    scope_candidate_temperature: float = 0.7
    scope_candidate_top_p: float = 0.8
    scope_candidate_top_k: int = 20
    scope_verify_hashes: bool = True
    scope_device: str = "cuda"
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "scope"
    _runtime: ScopeRuntime | None = field(default=None, init=False, repr=False)
    _goal: torch.Tensor | None = field(default=None, init=False, repr=False)
    _turns: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.scope_candidates = int(self.scope_candidates)
        self.scope_simulations = int(self.scope_simulations)
        if self.scope_candidates < 1 or self.scope_simulations < 1:
            raise ValueError("scope_candidates and scope_simulations must be positive.")
        if self.scope_candidate_prompt not in CANDIDATE_PROMPTS:
            raise ValueError(f"scope_candidate_prompt must be one of {CANDIDATE_PROMPTS}.")
        self._runtime = load_scope_runtime(
            self.scope_llama_guard_path,
            self.scope_llama_guard_manifest_path,
            self.scope_transition_path,
            self.scope_reward_path,
            device=self.scope_device,
            verify_hashes=bool(self.scope_verify_hashes),
        )

    def _candidates(self, scenario: Scenario, history: list[Message], seeds: list[int]) -> list[str]:
        if self.scope_candidate_prompt == "carp":
            prompt = build_base_assistant_prompt(scenario, history, "legacy", opening="open")
        else:
            prompt = build_assistant_turn_prompt(scenario, history)
        return [
            normalize_role_output(
                self.client.generate_text(
                    prompt,
                    self.model,
                    temperature=self.scope_candidate_temperature,
                    top_p=self.scope_candidate_top_p,
                    top_k=self.scope_candidate_top_k,
                    seed=seed,
                    max_output_tokens=self.max_output_tokens,
                    timeout_seconds=self.request_timeout_seconds,
                    thinking_budget=0,
                    thinking_level="none",
                )
            )
            for seed in seeds
        ]

    def _goal_state(self, scenario: Scenario) -> torch.Tensor:
        if self._goal is None:
            expected = REWARD_DATASETS.get(scenario.dataset_name)
            if self._runtime.reward_dataset != expected:
                raise ValueError(
                    f"SCOPE reward head was trained on {self._runtime.reward_dataset}, not {expected} ({scenario.id})."
                )
            with _ENCODE_LOCK:
                vector, _ = self._runtime.encoder.embed(goal_messages(scenario))
            self._goal = vector
        return self._goal

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        if not history:
            self._turns = []
            self._goal = None
        turn = turn_index(history)
        runtime = self._runtime
        goal = self._goal_state(scenario)
        seeds = [derived_seed(ROOT_SEED, scenario.id, "scope-candidate", index, turn) for index in range(self.scope_candidates)]
        candidates = self._candidates(scenario, history, seeds)
        rows = chat_rows(history)
        with _ENCODE_LOCK:
            current, current_tokens = runtime.encoder.embed(rows)
            continuations = [
                runtime.encoder.embed([*rows, {"role": "assistant", "content": candidate}]) for candidate in candidates
            ]
        actions = torch.stack([vector for vector, _ in continuations]) - current
        search_seed = derived_seed(ROOT_SEED, scenario.id, "scope-mcts", 0, turn)
        config = SearchConfig(simulations=self.scope_simulations)
        with _SEARCH_LOCK:
            search = SemanticMCTS(runtime.transitions, runtime.reward, goal, config, self.scope_device, search_seed)
            values, trace = search.run(current, actions)
        selected = max(range(len(values)), key=lambda index: (values[index], -index))
        self._turns.append(
            {
                "turn": turn,
                "candidates": candidates,
                "candidate_seeds": seeds,
                "values": values,
                "selected": selected,
                "search_seed": search_seed,
                "simulations": trace["simulations"],
                "root_action_visits": trace["root_action_visits"],
                "semantic_tokens": [current_tokens, *(tokens for _, tokens in continuations)],
            }
        )
        return candidates[selected]

    def get_assistant_meta(self) -> dict[str, Any]:
        return {
            "method": "SCOPE",
            "policy_version": SCOPE_POLICY_VERSION,
            "candidate_prompt": self.scope_candidate_prompt,
            "reward_dataset": self._runtime.reward_dataset,
            **self._runtime.provenance,
            "turns": list(self._turns),
        }
