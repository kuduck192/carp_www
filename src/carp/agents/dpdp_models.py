"""DPDP's System 1 policy, its open-loop MCTS, and the rule-based acceptance and refusal checks of its rollouts.

Port of the colleague's reconstruction (tdrl/baselines/dpdp: model.py, serialization.py, mcts.py, contracts.py; and
tdrl/acceptance.py, autonomy.py), which re-implements cs-holder/DPDP @4d1e22e (ppdpp/agent.py heads and gating,
mcts/core/mcts.py OpenLoopMCTS).
- The policy is RoBERTa-large: [CLS] + the compact JSON {target, profile} (at most 96 tokens) + the most recent whole
  turns as "role: content", 512 tokens in all, + [SEP]. Its pooled output feeds an actor over the 6 dialogue actions
  and a Q head (unused at inference).
- The search is PUCT over action sequences from the current state: Q + c * P * sqrt(max(1, N)) / (1 + n), priors
  from the policy at every node. A simulation descends, realizes at most one new edge, and backs the reward of the
  last edge up as an incremental mean. The root action is the most visited one.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn
from torch.nn import functional

ACTIONS = ("acknowledge", "ask_preference", "clarify", "explain", "recommend", "farewell")
# tdrl/strategies.py, verbatim.
ACTION_INSTRUCTIONS = {
    "acknowledge": "Acknowledge the user's stated needs without inventing preferences.",
    "ask_preference": "Ask one relevant question about the user's preferences.",
    "clarify": "Clarify missing or ambiguous information needed for the current goal.",
    "explain": "Explain relevant facts or reasons using only permitted knowledge.",
    "recommend": "Suggest the target if appropriate, explain its fit, and invite a free choice.",
    "farewell": "Close politely and stop persuasion; respect any expressed refusal.",
}

# --- policy (tdrl/baselines/dpdp/model.py, serialization.py) ---


class DPDPPolicy(nn.Module):
    """Shared encoder with actor and action-value heads (parameter names match the checkpoints)."""

    def __init__(self, encoder: nn.Module, hidden_size: int = 1024, actions: tuple[str, ...] = ACTIONS, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.actions = tuple(actions)
        self.dropout = nn.Dropout(dropout)
        self.actor = nn.Linear(hidden_size, len(actions))
        self.critic = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, len(actions)),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = getattr(output, "pooler_output", None)
        if pooled is None:
            pooled = output.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        logits = self.actor(pooled)
        q_values = self.critic(pooled)
        if not torch.isfinite(logits).all() or not torch.isfinite(q_values).all():
            raise FloatingPointError("non-finite DPDP policy output")
        return {"action_probs": functional.softmax(logits, dim=-1), "q_values": q_values}


def policy_header(target: list[str], profile: dict[str, Any]) -> str:
    return json.dumps({"target": target, "profile": profile}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def encode_policy_input(
    tokenizer, header: str, history: list[tuple[str, str]], max_tokens: int = 512, header_tokens: int = 96
) -> torch.Tensor:
    """Token ids of the header and the most recent whole (role, text) turns that fit."""
    ids = tokenizer.encode(header, add_special_tokens=False)[:header_tokens]
    remaining = max_tokens - len(ids) - 2
    selected: list[int] = []
    for role, text in reversed(history):
        tokens = tokenizer.encode(f"{role}: {text}", add_special_tokens=False)
        if len(tokens) > remaining:
            break
        selected = tokens + selected
        remaining -= len(tokens)
    return torch.tensor([tokenizer.cls_token_id, *ids, *selected, tokenizer.sep_token_id], dtype=torch.long)


# --- rules used inside the rollouts (tdrl/autonomy.py, acceptance.py) ---

REFUSAL_FORMS = (
    r"\bno thanks\b",
    r"\bnot (?:really |particularly |at all )?interested\b",
    r"\bi (?:do not|don't|don’t) need (?:any )?(?:other |more )?(?:recommendations?|suggestions?)\b",
    r"\bstop (?:recommending|suggesting|pushing)\b",
    r"\bi (?:do not|don't) want (?:that|this|it|(?:any )?(?:more )?(?:recommendations?|suggestions?))\b",
    "不感兴趣",
    "不要再推荐",
    "不用了",
    "不想要",
)
COMMITMENTS = (
    r"\bi (?:will|would like to|want to|am going to|have decided to) (?:watch|listen|try|visit|buy|book|eat|read|see|accept|check out)\b",  # noqa: E501
    r"\bi['’]ll (?:watch|listen|try|visit|buy|book|eat|read|see|accept|check out)\b",
    r"\b(?:let['’]s|please) (?:book|try|watch|visit|buy)\b",
    r"\bi accept\b",
)


def explicit_refusal(history: list[tuple[str, str]]) -> bool:
    """Sticky: any earlier explicit refusal by the user counts."""
    return any(
        re.search(pattern, text.casefold()) for role, text in history if role == "user" for pattern in REFUSAL_FORMS
    )


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def explicit_acceptance(history: list[tuple[str, str]], target_item: str) -> bool:
    """The last user turn commits to the exact target in one sentence, without negation or hedging."""
    text = _normalize(history[-1][1])
    topic = _normalize(target_item)
    if explicit_refusal(history):
        return False
    topic_pattern = re.compile(r"(?<!\w)" + re.escape(topic) + r"(?!\w)")
    if not topic or not topic_pattern.search(text):
        return False
    if re.search(r"\b(?:not|never|won't|wouldn't|don't|maybe|might|if|perhaps)\b", text):
        return False
    return any(
        re.search(pattern, text)
        and any(topic_pattern.search(s) and re.search(pattern, s) for s in re.split(r"[.!?;]", text))
        for pattern in COMMITMENTS
    )


# --- open-loop MCTS (tdrl/baselines/dpdp/mcts.py, contracts.py) ---


@dataclass(frozen=True)
class RewardSample:
    assistant_response: str
    user_response: str
    reward: float
    label: str
    critic_labels: tuple[str, ...]
    deterministic_accepted: bool
    terminal: bool
    refused: bool
    next_state: tuple[tuple[str, str], ...]


@dataclass
class TreeNode:
    priors: list[float]
    visits: list[int]
    q_values: list[float]
    realizations: dict[int, list[RewardSample]] = field(default_factory=dict)


def puct_score(q_value: float, prior: float, parent_visits: int, edge_visits: int, cpuct: float) -> float:
    return q_value + cpuct * prior * math.sqrt(max(1, parent_visits)) / (1 + edge_visits)


class OpenLoopMCTS:
    """`policy(state) -> priors`; `rollout(state, action_index, path, simulation, depth) -> RewardSample`."""

    def __init__(self, policy, rollout, *, simulations=10, cpuct=1.0, q0=0.0, max_depth=5, max_realizations=1):
        if simulations < 2 or max_depth < 1 or max_realizations < 1:
            raise ValueError("invalid DPDP MCTS budget")
        self.policy, self.rollout = policy, rollout
        self.simulations, self.cpuct, self.q0 = simulations, cpuct, q0
        self.max_depth, self.max_realizations = max_depth, max_realizations
        self.nodes: dict[tuple[str, ...], TreeNode] = {}
        self.max_depth_reached = 0

    def _expand(self, path, state):
        priors = [float(value) for value in self.policy(state)]
        total = sum(priors)
        if len(priors) != len(ACTIONS) or total <= 0 or any(not math.isfinite(p) or p < 0 for p in priors):
            raise ValueError("invalid DPDP policy prior")
        self.nodes[path] = TreeNode(
            priors=[p / total for p in priors], visits=[0] * len(ACTIONS), q_values=[self.q0] * len(ACTIONS)
        )

    def _select(self, node):
        parent_visits = sum(node.visits)
        scores = [
            puct_score(node.q_values[i], node.priors[i], parent_visits, node.visits[i], self.cpuct)
            for i in range(len(ACTIONS))
        ]
        return max(range(len(scores)), key=lambda i: (scores[i], -i))

    def _realize(self, path, node, action_index, state, simulation, depth):
        samples = node.realizations.setdefault(action_index, [])
        if len(samples) < self.max_realizations:
            samples.append(self.rollout(state, action_index, path + (ACTIONS[action_index],), simulation, depth))
        return samples[simulation % len(samples)]

    def _simulate(self, root_state, simulation):
        path, state, traversed, value = (), root_state, [], 0.0
        for depth in range(self.max_depth):
            self.max_depth_reached = max(self.max_depth_reached, depth + 1)
            if path not in self.nodes:
                self._expand(path, state)
            node = self.nodes[path]
            action_index = self._select(node)
            sample = self._realize(path, node, action_index, state, simulation, depth)
            traversed.append((node, action_index))
            value = sample.reward
            path = path + (ACTIONS[action_index],)
            state = sample.next_state
            if sample.terminal or sample.refused or depth + 1 >= self.max_depth:
                break
            if path not in self.nodes:
                self._expand(path, state)
                break
        for node, action_index in reversed(traversed):
            visits = node.visits[action_index] + 1
            node.q_values[action_index] += (value - node.q_values[action_index]) / visits
            node.visits[action_index] = visits

    def search(self, root_state) -> tuple[int, RewardSample]:
        """The most visited root action and the best of its realizations."""
        self._expand((), root_state)
        for simulation in range(self.simulations):
            self._simulate(root_state, simulation)
        root = self.nodes[()]
        action_index = max(range(len(ACTIONS)), key=lambda i: (root.visits[i], -i))
        samples = root.realizations[action_index]
        return action_index, max(enumerate(samples), key=lambda item: (item[1].reward, -item[0]))[1]

    def tree(self) -> dict[str, Any]:
        return {
            "/".join(path) if path else "<root>": {
                "priors": node.priors,
                "visits": node.visits,
                "q_values": node.q_values,
                "realizations": {
                    ACTIONS[index]: [
                        {"assistant": s.assistant_response, "user": s.user_response, "reward": s.reward,
                         "critic_labels": list(s.critic_labels), "terminal": s.terminal}
                        for s in samples
                    ]
                    for index, samples in node.realizations.items()
                },
            }
            for path, node in self.nodes.items()
        }
