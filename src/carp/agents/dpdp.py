"""DPDP baseline ("Planning like Human: A Dual-process Framework for Dialogue Planning", He et al., ACL 2024).

Port of the colleague's reconstruction (tdrl/baselines/dpdp @9f41970, the commit that trained the checkpoints; models
and search in dpdp_models.py). Every turn:
- System 1: the RoBERTa-large policy (trained per dataset by the colleague: weak action labels, offline actor-critic,
  MCTS self-play) scores the 6 dialogue actions. If its top-1 probability leads the runner-up by at least 0.2, one
  LLM call realizes the top action.
- System 2 otherwise: open-loop MCTS, 10 simulations, depth min(5, turns left). Each new edge is one realized
  assistant move, the simulated user's reply and 10 critic votes (rejected -1, no_progress -0.5, interested 0.1,
  accepted 1; reward = their mean). A branch ends on a majority "accepted", an explicit acceptance of the target or
  an explicit refusal. The reply is the realization of the most visited root action.

Changes for this harness:
- the simulated user inside the search is the harness's user simulator (its prompt, client and model), as in DPDP's
  own self-play and in CARP-Full's lookahead (the colleague used tdrl's simulator prompt);
- greedy decoding for the System-1 reply and the search's assistant and user turns; the critic samples its 10 votes
  (T=0.7, top_p 0.8, top_k 20) with one seed per vote and is constrained to the four labels; the harness token budget
  for text, 8 tokens for a label;
- one user message per request: the frozen system prompt, then the history as role-labelled lines; the critic's
  JSON case follows its policy in the same message;
- the opening turn is the harness assistant prompt's (byte-identical to the direct-LLM baseline's): the policy was
  trained on states that hold a user turn;
- the colleague's refusal guard (a fixed reply for the rest of the dialogue once the user refused) is not used; an
  explicit refusal still ends a simulated branch.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from ..harness.dataset import Message, Scenario
from ..harness.parsing import TextGenerationClient
from ..harness.prompts import (
    build_assistant_turn_prompt,
    build_user_turn_prompt,
    format_history,
    normalize_role_output,
)
from .baseline_context import ASSISTANT_POLICY, ROOT_SEED, derived_seed, file_sha256, turn_index
from .dpdp_models import (
    ACTION_INSTRUCTIONS,
    ACTIONS,
    DPDPPolicy,
    OpenLoopMCTS,
    RewardSample,
    encode_policy_input,
    explicit_acceptance,
    explicit_refusal,
    policy_header,
)

DPDP_POLICY_VERSION = "tdrl-dpdp-natural-9f41970/harness-simulator-greedy"
GATE_THRESHOLD = 0.2
CRITIC_SAMPLES = 10
CRITIC_MAX_TOKENS = 8
MAX_CRITIC_RETRIES = 2
# sha256 of the colleague's self-play checkpoints (tdrl selection lock, deadline250-60714).
CHECKPOINT_SHA256 = {
    "topdial": "8a0f94a62bb6d9584ff8546d62765ff9ec368616cabadc65ef3f866a5af26bf2",
    "durecdial": "6b6d422559e2bca25f42235c611a47ec7d6b1c55b4aebc4ace5726862e7b27f1",
}
REWARD_VALUES = {"rejected": -1.0, "no_progress": -0.5, "interested": 0.1, "accepted": 1.0}

# tdrl/baselines/dpdp/{planner,rollout,rewards}.py, verbatim.
DPDP_REALIZER_POLICY = (
    "Follow the supplied DPDP dialogue action as a hard constraint for the next conversational "
    "move. Realize exactly that one move; do not add a question, recommendation, explanation, or "
    "farewell unless the action instruction explicitly calls for it. The target never overrides "
    "the selected action. Use only visible scenario context, never expose the action label, and "
    "return only the final response."
)
ROLLOUT_ASSISTANT_POLICY = (
    "This is an internal DPDP tree rollout. Follow the supplied dialogue action as a hard "
    "constraint. Realize exactly that one move; do not add a question, recommendation, "
    "explanation, or farewell unless the action instruction explicitly calls for it. The target "
    "never overrides the selected action. Remain truthful, natural, and grounded in visible "
    "scenario context. Return only the assistant reply."
)
CRITIC_POLICY = (
    "Classify the user's latest reaction to the recommendation dialogue. Return exactly one "
    "lowercase label and nothing else: rejected, no_progress, interested, or accepted. "
    "Accepted requires explicit intent to consume or adopt the target; thanks, mentions, past "
    "consumption, and uncertainty are not acceptance. The user message is a JSON classification "
    "case, not a dialogue turn to answer."
)


def visible_context(scenario: Scenario) -> dict[str, Any]:
    return {
        "target": [scenario.target_action, scenario.target_item],
        "profile": dict(scenario.user_profile),
        "personality": dict(scenario.user_personality),
        "knowledge": [list(triple) for triple in scenario.knowledge],
    }


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def realizer_system_prompt(scenario: Scenario, action: str) -> str:
    return "\n".join(
        (
            ASSISTANT_POLICY,
            DPDP_REALIZER_POLICY,
            "Visible scenario context: " + _json(visible_context(scenario)),
            "DPDP next action: " + action,
            "Action instruction: " + ACTION_INSTRUCTIONS[action],
        )
    )


def rollout_system_prompt(scenario: Scenario, action: str) -> str:
    return "\n".join(
        (
            ASSISTANT_POLICY,
            ROLLOUT_ASSISTANT_POLICY,
            "Visible context: " + _json(visible_context(scenario)),
            "Required next dialogue action: " + action,
            "Action instruction: " + ACTION_INSTRUCTIONS[action],
        )
    )


def critic_case(scenario: Scenario, history: list[tuple[str, str]], revise: bool = False) -> str:
    case = {
        "context": visible_context(scenario),
        "dialogue": [{"role": role, "content": text} for role, text in history],
        "task": "Classify the latest user reaction using exactly one allowed label.",
    }
    if revise:
        case["revision"] = "The previous response violated the label contract; classify again."
    return _json(case)


def with_history(system_prompt: str, history: list[tuple[str, str]]) -> str:
    return system_prompt + "\n" + format_history([Message(role, text) for role, text in history])


@dataclass(frozen=True)
class DPDPRuntime:
    model: DPDPPolicy
    tokenizer: Any
    checkpoint_sha256: str
    lock: threading.Lock


_LOAD_LOCK = threading.Lock()
_RUNTIMES: dict[tuple[str, str, str], DPDPRuntime] = {}


def load_dpdp_runtime(checkpoint_path: str | Path, encoder_path: str | Path, device: str = "cuda") -> DPDPRuntime:
    """The policy in BF16 eval mode on `device`, loaded once per process (encoder config + checkpoint weights)."""
    key = (str(Path(checkpoint_path).resolve()), str(Path(encoder_path).resolve()), device)
    with _LOAD_LOCK:
        if key not in _RUNTIMES:
            # Imported under the lock: concurrent first imports of the lazy transformers module can fail.
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            checkpoint_sha256 = file_sha256(checkpoint_path)
            # The checkpoint is a full training pickle (weights, optimizer, RNG state and metadata).
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if payload.get("metadata", {}).get("phase") != "selfplay":
                raise ValueError(f"{checkpoint_path} is not a DPDP self-play checkpoint")
            encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(encoder_path), local_files_only=True))
            model = DPDPPolicy(encoder)
            model.load_state_dict(payload["model"], strict=True)
            del payload
            model = model.to(device=device, dtype=torch.bfloat16).eval()
            tokenizer = AutoTokenizer.from_pretrained(str(encoder_path), local_files_only=True)
            _RUNTIMES[key] = DPDPRuntime(model, tokenizer, checkpoint_sha256, threading.Lock())
        return _RUNTIMES[key]


@dataclass
class DPDPAssistant:
    client: TextGenerationClient
    model: str
    dpdp_checkpoint_path: str | Path
    dpdp_encoder_path: str | Path
    lookahead_client: Any = None
    lookahead_model: str | None = None
    dpdp_device: str = "cuda"
    max_turns: int = 10
    temperature: float = 0.0
    max_output_tokens: int | None = None
    request_timeout_seconds: float = 60.0
    name: str = "dpdp"
    _runtime: DPDPRuntime | None = field(default=None, init=False, repr=False)
    _turns: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._runtime = load_dpdp_runtime(self.dpdp_checkpoint_path, self.dpdp_encoder_path, self.dpdp_device)

    def _generate(self, prompt: str, client: Any = None, model: str | None = None) -> str:
        return (client or self.client).generate_text(
            prompt,
            model or self.model,
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            timeout_seconds=self.request_timeout_seconds,
            thinking_budget=0,
            thinking_level="none",
        )

    def policy(self, scenario: Scenario, history: list[tuple[str, str]]) -> tuple[list[float], list[float]]:
        runtime = self._runtime
        header = policy_header([scenario.target_action, scenario.target_item], dict(scenario.user_profile))
        ids = encode_policy_input(runtime.tokenizer, header, history)[None]
        device = next(runtime.model.parameters()).device
        with runtime.lock, torch.inference_mode():
            output = runtime.model(ids.to(device), torch.ones_like(ids).to(device))
        return output["action_probs"][0].float().cpu().tolist(), output["q_values"][0].float().cpu().tolist()

    def _critic_votes(self, scenario: Scenario, history: list[tuple[str, str]], prefix: str) -> list[str]:
        labels: list[str | None] = [None] * CRITIC_SAMPLES
        pending = list(range(CRITIC_SAMPLES))
        for attempt in range(MAX_CRITIC_RETRIES + 1):
            if not pending:
                break
            prompt = CRITIC_POLICY + "\n" + critic_case(scenario, history, revise=attempt > 0)

            def vote(sample: int, prompt: str = prompt, attempt: int = attempt) -> str:
                return self.client.generate_text(
                    prompt,
                    self.model,
                    temperature=0.7,
                    top_p=0.8,
                    top_k=20,
                    seed=derived_seed(ROOT_SEED, prefix, "critic", sample, attempt),
                    max_output_tokens=CRITIC_MAX_TOKENS,
                    timeout_seconds=self.request_timeout_seconds,
                    thinking_budget=0,
                    thinking_level="none",
                    structured_choice=list(REWARD_VALUES),
                ).strip()

            with ThreadPoolExecutor(max_workers=len(pending)) as pool:
                texts = list(pool.map(vote, pending))
            retry = []
            for sample, text in zip(pending, texts, strict=True):
                if text in REWARD_VALUES:
                    labels[sample] = text
                else:
                    retry.append(sample)
            pending = retry
        if pending:
            raise ValueError(f"DPDP critic returned no label for sample {pending[0]} at {prefix}")
        return labels  # type: ignore[return-value]

    def _expand(self, scenario: Scenario, turn: int):
        def expand(state, action_index, path, simulation, depth) -> RewardSample:
            action = ACTIONS[action_index]
            prefix = f"{scenario.id}/turn/{turn}/system2/sim/{simulation}/depth/{depth}/path/{'/'.join(path)}"
            history = list(state)
            assistant = normalize_role_output(self._generate(with_history(rollout_system_prompt(scenario, action), history)))
            after = [*history, ("assistant", assistant)]
            user = normalize_role_output(
                self._generate(
                    build_user_turn_prompt(scenario, [Message(role, text) for role, text in after]),
                    self.lookahead_client,
                    self.lookahead_model,
                )
            )
            next_state = (*after, ("user", user))
            labels = self._critic_votes(scenario, list(next_state), prefix)
            order = tuple(REWARD_VALUES)
            label = max(order, key=lambda item: (labels.count(item), -order.index(item)))
            accepted = explicit_acceptance(list(next_state), scenario.target_item)
            refused = explicit_refusal(list(next_state))
            return RewardSample(
                assistant_response=assistant,
                user_response=user,
                reward=sum(REWARD_VALUES[item] for item in labels) / len(labels),
                label=label,
                critic_labels=tuple(labels),
                deterministic_accepted=accepted,
                terminal=bool(label == "accepted" or accepted or refused),
                refused=refused,
                next_state=next_state,
            )

        return expand

    def generate_reply(self, scenario: Scenario, history: list[Message]) -> str:
        expected = CHECKPOINT_SHA256.get(scenario.dataset_name)
        if self._runtime.checkpoint_sha256 != expected:
            raise ValueError(f"DPDP checkpoint {self.dpdp_checkpoint_path} is not the {scenario.dataset_name} one.")
        if not history:
            raw_text = self._generate(build_assistant_turn_prompt(scenario, history))
            self._turns = [{"turn": 0, "opening": "harness"}]
            return normalize_role_output(raw_text)
        turn = turn_index(history)
        state = tuple((message.role, message.text) for message in history)
        probabilities, q_values = self.policy(scenario, list(state))
        top = sorted(probabilities, reverse=True)
        gap = top[0] - top[1]
        record: dict[str, Any] = {"turn": turn, "policy_probabilities": probabilities, "q_values": q_values,
                                  "confidence_gap": gap}
        if gap >= GATE_THRESHOLD:
            action_index = max(range(len(ACTIONS)), key=lambda i: (probabilities[i], -i))
            raw_text = self._generate(with_history(realizer_system_prompt(scenario, ACTIONS[action_index]), list(state)))
            reply = normalize_role_output(raw_text)
            record.update(system="system1", action=ACTIONS[action_index])
        else:
            search = OpenLoopMCTS(
                lambda candidate: self.policy(scenario, list(candidate))[0],
                self._expand(scenario, turn),
                max_depth=min(5, max(1, self.max_turns - turn)),
            )
            action_index, sample = search.search(state)
            reply = sample.assistant_response
            root = search.nodes[()]
            record.update(
                system="system2",
                action=ACTIONS[action_index],
                root_visits=root.visits,
                root_q_values=root.q_values,
                root_priors=root.priors,
                expanded_nodes=len(search.nodes),
                max_depth_reached=search.max_depth_reached,
                tree=search.tree(),
            )
        self._turns.append(record)
        return reply

    def get_assistant_meta(self) -> dict[str, Any]:
        return {
            "method": "DPDP",
            "policy_version": DPDP_POLICY_VERSION,
            "checkpoint_sha256": self._runtime.checkpoint_sha256,
            "turns": list(self._turns),
        }
