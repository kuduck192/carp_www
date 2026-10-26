"""T-EPL's policy, experience memory and P-UCT search.

Port of the colleague's T-EPL adaptation (baseline_crs @64ed80e, tdrl/baselines/epl: model.py, serialization.py,
memory.py, search.py and configs/epl/*.json), which adapts EPL (huyquangdao/EPL @364c6fd) to the six dialogue actions.
- The policy is bert-base-cased: [CLS] + "[PATH]:  [TARGET]: <target item> [CONTEXT]: " + the history as [USER] /
  [SYSTEM]-tagged turns, cut from the left to 512 tokens, + [SEP]. Its pooled output feeds a 128-unit ReLU layer and
  the 6 actions; the top 5 probabilities, renormalized, are the search priors.
- The experience memory holds train-only self-simulated states. A state is valued by its 20 nearest experiences under
  all-MiniLM-L6-v2 (mean pooling, no normalization, dot product), softmax-weighted. An experience scores
  +-3 * confidence (positive when its continuation names the target and was accepted) + exp(-len(continuation) / 0.5).
- The search is open-loop P-UCT with 5 simulations: Q + 100 * P * sqrt(log(max(1, N))) / (2 + n), N counting from 1,
  one realization per edge, Q the mean of the backed-up returns after a leading 0. A simulation stops after its first
  new edge (expanding the child), at farewell or at the depth limit; the root action is the one with the largest Q.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional

from .dpdp_models import ACTIONS

# configs/epl/{topdial,durecdial}.json, which differ only in the dataset name.
HIDDEN_SIZE = 128
MAX_SEQUENCE_LENGTH = 512
POLICY_TOP_K = 5
RETRIEVAL_K = 20
RETRIEVAL_TEMPERATURE = 1.0
RETRIEVAL_SUCCESS_THRESHOLD = 1.0
RETRIEVAL_MAX_LENGTH = 256
REWARD_ALPHA = 3.0
REWARD_LENGTH_WEIGHT = 1.0
REWARD_LENGTH_TEMPERATURE = 0.5
PUCT_SIMULATIONS = 5
PUCT_CPUCT = 100.0
PUCT_Q0 = 0.0
PUCT_MAX_DEPTH = 5
PUCT_MAX_REALIZATIONS = 1
GAMMA = 1.0
# Added to the BERT vocabulary before training (tdrl/baselines/epl/runtime.py).
SPECIAL_TOKENS = ("[USER]", "[SYSTEM]", "[KNOW]", "[PATH]", "[SEP]", "[PROFILE]", "[CONTEXT]", "[GOAL]", "[TARGET]")


# --- policy ---


def policy_text(target_item: str, history: list[tuple[str, str]]) -> str:
    dialogue = "".join(("[USER]" if role == "user" else "[SYSTEM]") + text for role, text in history)
    return f"[PATH]:  [TARGET]: {target_item} [CONTEXT]: {dialogue}"


def encode_policy_input(tokenizer: Any, text: str) -> torch.Tensor:
    tokens = tokenizer.convert_tokens_to_ids(tokenizer.tokenize(text))[-(MAX_SEQUENCE_LENGTH - 2) :]
    return torch.tensor([tokenizer.cls_token_id, *tokens, tokenizer.sep_token_id], dtype=torch.long)


class EPLPolicy(nn.Module):
    def __init__(self, encoder: nn.Module, encoder_size: int = 768, hidden_size: int = HIDDEN_SIZE) -> None:
        super().__init__()
        self.encoder = encoder
        # Declared but not applied in forward(), as in the released EPL module.
        self.dropout = nn.Dropout(0.5)
        self.projection = nn.Linear(encoder_size, hidden_size)
        self.output = nn.Linear(hidden_size, len(ACTIONS))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        pooled = getattr(encoded, "pooler_output", None)
        if pooled is None:
            pooled = encoded.last_hidden_state[:, 0]
        return functional.softmax(self.output(functional.relu(self.projection(pooled))), dim=-1)


def search_priors(probabilities: torch.Tensor) -> list[float]:
    """The policy's top-k probabilities, renormalized; the other actions get prior 0."""
    top = torch.topk(probabilities, POLICY_TOP_K).indices.tolist()
    masked = torch.zeros_like(probabilities)
    masked[top] = probabilities[top]
    return (masked / masked.sum()).tolist()


# --- experience memory ---


class MiniLMEncoder:
    """all-MiniLM-L6-v2 as EPL's SentenceTransformer: attention-mask mean pooling, no normalization."""

    def __init__(self, path: str | Path, device: str) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(path), local_files_only=True).to(device).eval()
        self.device = torch.device(device)

    def __call__(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer([text], padding=True, truncation=True, max_length=RETRIEVAL_MAX_LENGTH,
                                 return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = self.model(**encoded, return_dict=True).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            return ((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu()[0]


@dataclass(frozen=True)
class ExperienceMemory:
    vectors: torch.Tensor
    scores: list[float]
    lengths: list[int]
    assistant_turns: list[list[str]]  # casefolded assistant turns of each continuation

    @classmethod
    def load(cls, directory: str | Path) -> ExperienceMemory:
        directory = Path(directory)
        rows = [json.loads(line) for line in (directory / "experiences.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        payload = torch.load(directory / "vectors.pt", map_location="cpu", weights_only=False)
        if payload["experience_ids"] != [row["experience_id"] for row in rows]:
            raise ValueError(f"{directory}: vectors.pt does not match experiences.jsonl")
        return cls(
            payload["vectors"].float(),
            [float(row["score"]) for row in rows],
            [len(row["continuation"]) for row in rows],
            [[item["content"].casefold() for item in row["continuation"] if item["role"] == "assistant"]
             for row in rows],
        )

    def value(self, query: torch.Tensor, target_item: str) -> float:
        values, indices = torch.topk(self.vectors @ query, min(RETRIEVAL_K, len(self.scores)), sorted=True)
        weights = torch.softmax(values / RETRIEVAL_TEMPERATURE, dim=0)
        target = target_item.casefold().strip()
        rewards = []
        for index in indices.tolist():
            score = self.scores[index]
            positive = any(target in text for text in self.assistant_turns[index]) and (
                score >= RETRIEVAL_SUCCESS_THRESHOLD
            )
            confidence = score if positive else 1.0 - score
            rewards.append((1.0 if positive else -1.0) * REWARD_ALPHA * confidence
                           + REWARD_LENGTH_WEIGHT * math.exp(-self.lengths[index] / REWARD_LENGTH_TEMPERATURE))
        return float((weights * torch.tensor(rewards)).sum())


# --- search ---


def puct_score(q_value: float, prior: float, parent_visits: int, edge_visits: int) -> float:
    return q_value + PUCT_CPUCT * prior * math.sqrt(math.log(max(1, parent_visits))) / (2 + edge_visits)


@dataclass(frozen=True)
class ExperienceSample:
    assistant_response: str
    user_response: str
    reward: float
    terminal: bool
    next_state: tuple[tuple[str, str], ...]


@dataclass
class SearchNode:
    priors: list[float]
    visits: list[int]
    q_values: list[float]
    return_sums: list[float]
    realizations: dict[int, list[ExperienceSample]] = field(default_factory=dict)


class ExperiencePUCT:
    """expand(state, action_index, path, simulation, depth) realizes one edge; policy(state) gives the priors."""

    def __init__(self, policy: Callable[[Any], list[float]], expand: Callable[..., ExperienceSample],
                 max_depth: int) -> None:
        self.policy = policy
        self.expand = expand
        self.max_depth = max_depth
        self.nodes: dict[tuple[str, ...], SearchNode] = {}
        self.realized_edges = 0
        self.max_depth_reached = 0

    def _expand_node(self, path: tuple[str, ...], state: Any) -> None:
        probabilities = [float(value) for value in self.policy(state)]
        total = sum(probabilities)
        self.nodes[path] = SearchNode([value / total for value in probabilities], [0] * len(ACTIONS),
                                      [PUCT_Q0] * len(ACTIONS), [PUCT_Q0] * len(ACTIONS))

    def _select(self, node: SearchNode) -> int:
        parent_visits = 1 + sum(node.visits)
        scores = [puct_score(node.q_values[i], node.priors[i], parent_visits, node.visits[i])
                  for i in range(len(ACTIONS))]
        return max(range(len(ACTIONS)), key=lambda i: (scores[i], -i))

    def _realize(self, path: tuple[str, ...], node: SearchNode, action_index: int, state: Any, simulation: int,
                 depth: int) -> ExperienceSample:
        samples = node.realizations.setdefault(action_index, [])
        if len(samples) < PUCT_MAX_REALIZATIONS:
            samples.append(self.expand(state, action_index, path + (ACTIONS[action_index],), simulation, depth))
            self.realized_edges += 1
        return samples[simulation % len(samples)]

    def _simulate(self, root_state: Any, simulation: int) -> None:
        state, path, traversed = root_state, (), []
        for depth in range(self.max_depth):
            self.max_depth_reached = max(self.max_depth_reached, depth + 1)
            if path not in self.nodes:
                self._expand_node(path, state)
            node = self.nodes[path]
            action_index = self._select(node)
            sample = self._realize(path, node, action_index, state, simulation, depth)
            traversed.append((node, action_index, sample.reward))
            path = path + (ACTIONS[action_index],)
            if sample.terminal or depth + 1 >= self.max_depth:
                break
            state = sample.next_state
            if path not in self.nodes:
                self._expand_node(path, state)
                break
        value = 0.0
        for node, action_index, reward in reversed(traversed):
            value = reward + GAMMA * value
            visits = node.visits[action_index] + 1
            node.return_sums[action_index] += value
            node.q_values[action_index] = node.return_sums[action_index] / (visits + 1)
            node.visits[action_index] = visits

    def search(self, root_state: Any) -> int:
        self._expand_node((), root_state)
        for simulation in range(PUCT_SIMULATIONS):
            self._simulate(root_state, simulation)
        root = self.nodes[()]
        return max(range(len(ACTIONS)), key=lambda i: (root.q_values[i], -i))
