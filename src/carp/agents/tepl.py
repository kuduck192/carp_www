"""T-EPL baseline ("Experience as Source for Anticipation and Planning: Experiential Policy Learning for Target-driven
Recommendation Dialogues", Dao et al., 2024).

Port of the colleague's T-EPL adaptation (baseline_crs @64ed80e, tdrl/baselines/epl: planner.py, rollout.py), whose run
gave the imported T-EPL records of Table 1; models, memory and search are in tepl_models.py. Every turn after the
opening:
- once the user has explicitly refused, a fixed reply (T-EPL's refusal guard);
- otherwise P-UCT over the 6 dialogue actions, 5 simulations, depth min(5, turns left). Each new edge is one realized
  assistant move (T-EPL's rollout prompt with the action), the simulated user's reply (T-EPL's own simulator prompt)
  and the experience-memory value of the resulting state;
- the reply is a fresh realization of the root action with the largest Q.

Changes for this harness:
- one user message per request: the frozen system prompt, then the history as role-labelled lines (the colleague sent
  chat messages, with the roles flipped for the simulated user);
- the opening turn is the harness assistant prompt's (byte-identical to the direct-LLM baseline's), as in the
  colleague's run, where all baselines shared that opening.
T-EPL's own requests keep its decoding (T=0.7, top_p 0.8, top_k 20, 128 tokens), with one derived seed per request.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import build_assistant_turn_prompt, normalize_role_output
from .baseline_context import ASSISTANT_POLICY, ROOT_SEED, derived_seed, file_sha256, turn_index
from .dpdp import visible_context, with_history
from .dpdp_models import ACTION_INSTRUCTIONS, ACTIONS, explicit_refusal
from .tepl_models import (
    PUCT_MAX_DEPTH,
    SPECIAL_TOKENS,
    EPLPolicy,
    ExperienceMemory,
    ExperiencePUCT,
    ExperienceSample,
    MiniLMEncoder,
    encode_policy_input,
    policy_text,
    search_priors,
)

TEPL_POLICY_VERSION = "baseline_crs-tepl_v2-64ed80e/harness-format"
# Dataset names in the checkpoints' metadata.
CHECKPOINT_DATASETS = {"topdial": "TopDial", "durecdial": "DuRecDial2.0"}
# configs/comparison.epl.json: T-EPL's assistant and simulator decoding.
TEPL_DECODING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_output_tokens": 128}

# tdrl/baselines/epl/planner.py and rollout.py, verbatim.
EPL_POLICY_REALIZER = (
    "Follow the supplied EPL policy action as the only next conversational move. "
    "Use visible profile and knowledge, remain natural and truthful, never reveal the action "
    "label, and return only the assistant reply."
)
EPL_ROLLOUT_POLICY = (
    "This is an internal T-EPL planning transition. Follow exactly the supplied dialogue action. "
    "Use only visible profile and knowledge, remain natural and truthful, never reveal the action "
    "label or planning process, and return only the assistant reply."
)
# tdrl/evaluation.py USER_POLICY and tdrl/autonomy.py REFUSAL_RESPONSE, verbatim.
USER_POLICY = (
    "Role-play the user whose profile and personality are supplied. Respond naturally to the "
    "assistant based on your own preferences. You may be skeptical, refuse, correct the assistant, "
    "or change topics. Do not accept simply because a target is supplied. Only if you independently "
    "choose an item, name it explicitly and state your intended action. Mention, uncertainty, "
    "prior consumption and polite thanks are not a new acceptance. Profile Accepted/Rejected "
    "entries describe prior preferences, not an exhaustive whitelist of future choices. Do not "
    "infer that you have already consumed an item merely because it is in an Accepted field. "
    "Keep stated facts and preferences consistent across turns; do not invent prior consumption "
    "to contradict them. Refusal remains a valid outcome. Keep replies to one or two short "
    "sentences. Return only your final reply."
)
REFUSAL_RESPONSE = "Understood. We can leave that recommendation aside. What would you like to discuss instead?"


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def realizer_system_prompt(scenario: Scenario, action: str) -> str:
    return "\n".join(
        (
            ASSISTANT_POLICY,
            EPL_POLICY_REALIZER,
            "Visible scenario context: " + _json(visible_context(scenario)),
            "EPL next action: " + action,
            "Action instruction: " + ACTION_INSTRUCTIONS[action],
        )
    )


def rollout_system_prompt(scenario: Scenario, action: str) -> str:
    return "\n".join(
        (
            ASSISTANT_POLICY,
            EPL_ROLLOUT_POLICY,
            "Visible scenario context: " + _json(visible_context(scenario)),
            "Required next dialogue action: " + action,
            "Action instruction: " + ACTION_INSTRUCTIONS[action],
        )
    )


def simulator_system_prompt(scenario: Scenario) -> str:
    context = visible_context(scenario)
    return USER_POLICY + "\n" + _json(
        {
            "profile": context["profile"],
            "personality": context["personality"],
            "permitted_knowledge": context["knowledge"],
            "system_target": context["target"],
        }
    )


@dataclass(frozen=True)
class TEPLRuntime:
    model: torch.nn.Module
    tokenizer: Any
    encode: Callable[[str], torch.Tensor]
    memory: ExperienceMemory
    dataset: str
    checkpoint_sha256: str
    lock: threading.Lock


_LOAD_LOCK = threading.Lock()
_RUNTIMES: dict[tuple[str, ...], TEPLRuntime] = {}


def load_tepl_runtime(checkpoint_path: str | Path, memory_dir: str | Path, encoder_path: str | Path,
                      retrieval_path: str | Path, device: str = "cuda") -> TEPLRuntime:
    """Policy (FP32 weights, BF16 autocast as in the colleague's planner), MiniLM and memory, loaded once per process."""
    key = tuple(str(Path(path).resolve()) for path in (checkpoint_path, memory_dir, encoder_path, retrieval_path))
    key += (device,)
    with _LOAD_LOCK:
        if key not in _RUNTIMES:
            # Imported under the lock: concurrent first imports of the lazy transformers module can fail.
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            checkpoint_sha256 = file_sha256(checkpoint_path)
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            tokenizer = AutoTokenizer.from_pretrained(str(encoder_path), local_files_only=True)
            tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
            encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(encoder_path), local_files_only=True))
            encoder.resize_token_embeddings(len(tokenizer))
            model = EPLPolicy(encoder)
            model.load_state_dict(payload["model"], strict=True)
            dataset = payload["metadata"]["dataset"]
            del payload
            _RUNTIMES[key] = TEPLRuntime(model.to(device).eval(), tokenizer, MiniLMEncoder(retrieval_path, device),
                                         ExperienceMemory.load(memory_dir), dataset, checkpoint_sha256,
                                         threading.Lock())
        return _RUNTIMES[key]


@dataclass
class TEPLAssistant:
    client: TextGenerationClient
    model: str
    tepl_checkpoint_path: str | Path
    tepl_memory_dir: str | Path
    tepl_encoder_path: str | Path
    tepl_retrieval_path: str | Path
    tepl_device: str = "cuda"
    max_turns: int = 10
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "tepl"
    _runtime: TEPLRuntime | None = field(default=None, init=False, repr=False)
    _turns: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._runtime = load_tepl_runtime(self.tepl_checkpoint_path, self.tepl_memory_dir, self.tepl_encoder_path,
                                          self.tepl_retrieval_path, self.tepl_device)

    def _sample(self, prompt: str, seed_key: str, purpose: str) -> str:
        """One of T-EPL's own requests: its sampling decoding with a derived seed."""
        return normalize_role_output(
            self.client.generate_text(
                prompt,
                self.model,
                seed=derived_seed(ROOT_SEED, seed_key, purpose),
                timeout_seconds=self.request_timeout_seconds,
                thinking_budget=0,
                thinking_level="none",
                **TEPL_DECODING,
            )
        )

    def policy(self, scenario: Scenario, state: tuple[tuple[str, str], ...]) -> list[float]:
        runtime = self._runtime
        ids = encode_policy_input(runtime.tokenizer, policy_text(scenario.target_item, list(state)))[None]
        device = next(runtime.model.parameters()).device
        with runtime.lock, torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                                  enabled=device.type == "cuda"):
            probabilities = runtime.model(ids.to(device), torch.ones_like(ids).to(device))[0]
        return search_priors(probabilities.float().cpu())

    def memory_value(self, scenario: Scenario, state: tuple[tuple[str, str], ...]) -> float:
        runtime = self._runtime
        with runtime.lock:
            query = runtime.encode(policy_text(scenario.target_item, list(state)))
        return runtime.memory.value(query, scenario.target_item)

    def _expand(self, scenario: Scenario, turn: int):
        def expand(state, action_index, path, simulation, depth) -> ExperienceSample:
            action = ACTIONS[action_index]
            prefix = f"{scenario.id}/turn/{turn}/simulation/{simulation}/depth/{depth}/path/{'/'.join(path)}"
            assistant = self._sample(with_history(rollout_system_prompt(scenario, action), list(state)), prefix,
                                     "assistant")
            after = (*state, ("assistant", assistant))
            user = self._sample(with_history(simulator_system_prompt(scenario), list(after)), prefix, "user")
            next_state = (*after, ("user", user))
            return ExperienceSample(assistant, user, self.memory_value(scenario, next_state), action == "farewell",
                                    next_state)

        return expand

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        if self._runtime.dataset != CHECKPOINT_DATASETS.get(scenario.dataset_name):
            raise ValueError(f"T-EPL checkpoint {self.tepl_checkpoint_path} is the {self._runtime.dataset} one, "
                             f"not the {scenario.dataset_name} one.")
        if not history:
            raw_text = self.client.generate_text(
                build_assistant_turn_prompt(scenario, history),
                self.model,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
                timeout_seconds=self.request_timeout_seconds,
                thinking_budget=0,
                thinking_level="none",
            )
            self._turns = [{"turn": 0, "opening": "harness"}]
            return normalize_role_output(raw_text)
        turn = turn_index(history)
        state = tuple((message.role, message.text) for message in history)
        if explicit_refusal(list(state)):
            self._turns.append({"turn": turn, "refusal_guard": True})
            return REFUSAL_RESPONSE
        search = ExperiencePUCT(lambda candidate: self.policy(scenario, candidate), self._expand(scenario, turn),
                                max_depth=min(PUCT_MAX_DEPTH, max(1, self.max_turns - turn)))
        action = ACTIONS[search.search(state)]
        reply = self._sample(with_history(realizer_system_prompt(scenario, action), list(state)),
                             f"{scenario.id}/turn/{turn}", "final-realization")
        root = search.nodes[()]
        self._turns.append(
            {
                "turn": turn,
                "action": action,
                "root_visits": root.visits,
                "root_q_values": root.q_values,
                "root_priors": root.priors,
                "realized_edges": search.realized_edges,
                "expanded_nodes": len(search.nodes),
                "max_depth_reached": search.max_depth_reached,
            }
        )
        return reply

    def get_assistant_meta(self) -> dict[str, Any]:
        return {
            "method": "T-EPL",
            "policy_version": TEPL_POLICY_VERSION,
            "checkpoint_sha256": self._runtime.checkpoint_sha256,
            "turns": list(self._turns),
        }
