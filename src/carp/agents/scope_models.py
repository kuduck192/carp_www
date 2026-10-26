"""SCOPE's semantic space and search: Llama Guard 2 state encoder, transition ensemble, task reward, MCTS.

Port of the colleague's SCOPE-CRS-lite (tdrl/baselines/scope: semantic.py, transition.py, vendor_moe.py,
reward.py, planner.py), itself built on the official release (chenzhiliang94/convo-plan-SCOPE @b35dbc6, MIT):
- a dialogue is a point in a 1024-d space: Meta-Llama-Guard-2-8B hidden states at the last 4th and last token
  after appending "unsafe\\nS" to its moderation template, projected by a least-squares map from a seed-42
  random basis (the space the released transitions were trained in);
- the released 4-seed transition ensemble predicts the next assistant state from a user state (human_llm) and
  the next user state from an assistant state (llm_human);
- the task reward R(s, g) is the colleague's goal-conditioned MLP on [s, g, |s - g|], trained per dataset on
  train/dev dialogues (the paper's task reward was never released); a step earns R(s', g) - R(s, g);
- MCTS over the candidate replies with an online Q-network, as in the release.

Change: the search runs a fixed number of simulations instead of a 3-second wall-clock budget, so it is
reproducible (14 = the median the colleague's runs realized in 3 s). The Q-network, transition gating and
outcome sampling draw from torch and Python RNGs seeded per search; callers serialize searches (see scope.py).
"""

from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from inspect import isfunction
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as functional
from torch import nn

from .baseline_context import file_sha256

LLAMA_GUARD_ID = "meta-llama/Meta-Llama-Guard-2-8B"
LLAMA_GUARD_REVISION = "7d257f3c1a0ec6ed99b2cb715027149dfb9784ef"
TRANSITION_SOURCE = {
    "repository": "https://github.com/chenzhiliang94/convo-plan-SCOPE.git",
    "revision": "b35dbc64808afce25e8f8e5d6838ecf271ec4d0b",
    "google_drive_folder_id": "1NLK8f8aV476frtIuMwC8IgwTVPxbOB6S",
}
TRANSITION_SEEDS = tuple(range(4))
TRANSITION_DIRECTIONS = ("human_llm", "llm_human")
EMBEDDING_DIM = 1024


def fork_rng(device: torch.device):
    return torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else [])


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --- assets (tdrl/baselines/scope/assets.py) ---


def verify_llama_guard_snapshot(snapshot: str | Path, manifest_path: str | Path, *, check_hashes: bool = True) -> str:
    """Check the pinned snapshot against its manifest; returns the manifest's sha256."""
    snapshot, manifest_path = Path(snapshot), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != LLAMA_GUARD_ID or manifest.get("revision") != LLAMA_GUARD_REVISION:
        raise ValueError("wrong Llama Guard model or mutable revision")
    for relative, recorded in manifest["files"].items():
        path = snapshot / relative
        if not path.is_file() or path.stat().st_size != recorded["bytes"]:
            raise ValueError(f"Llama Guard file mismatch: {path}")
        if check_hashes and file_sha256(path) != recorded["sha256"]:
            raise ValueError(f"Llama Guard file hash mismatch: {path}")
    return file_sha256(manifest_path)


def transition_checkpoint(root: Path, seed: int, direction: str) -> Path:
    return root / f"seed_{seed}_batch_2048" / direction / "model_min_val.pth"


def verify_transition_manifest(root: str | Path, *, check_hashes: bool = True) -> str:
    root = Path(root)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source") != TRANSITION_SOURCE or manifest.get("selection") != "released model_min_val.pth":
        raise ValueError("SCOPE transition source changed")
    expected = {
        f"seed_{seed}_batch_2048/{direction}/model_min_val.pth": transition_checkpoint(root, seed, direction)
        for seed in TRANSITION_SEEDS
        for direction in TRANSITION_DIRECTIONS
    }
    if set(manifest["files"]) != set(expected):
        raise ValueError("SCOPE transition manifest has missing/extra files")
    for relative, path in expected.items():
        recorded = manifest["files"][relative]
        if not path.is_file() or path.stat().st_size != recorded["bytes"]:
            raise ValueError(f"SCOPE transition checkpoint mismatch: {path}")
        if check_hashes and file_sha256(path) != recorded["sha256"]:
            raise ValueError(f"SCOPE transition checkpoint hash mismatch: {path}")
    return file_sha256(manifest_path)


# --- Llama Guard semantic encoder (tdrl/baselines/scope/semantic.py) ---


def alternating_chat(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """User/assistant alternation as the release formats it; an assistant-first dialogue gets an empty user turn."""
    rows = [dict(row) for row in messages]
    if not rows:
        raise ValueError("SCOPE cannot embed an empty conversation")
    if rows[0]["role"] == "assistant":
        rows.insert(0, {"role": "user", "content": ""})
    for index, row in enumerate(rows):
        expected = "user" if index % 2 == 0 else "assistant"
        if row["role"] != expected or not isinstance(row["content"], str):
            raise ValueError("Llama Guard requires alternating user/assistant messages")
    return rows


class LlamaGuardSemanticEncoder:
    def __init__(self, snapshot: str | Path, device: str | torch.device = "cuda", projection_seed: int = 42):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
        # Load in BF16 on the host, then move (no Accelerate in the runtime).
        self.model = AutoModelForCausalLM.from_pretrained(
            str(snapshot), local_files_only=True, dtype=torch.bfloat16
        ).to(self.device).eval()
        safe_unsafe = self.tokenizer("safeunsafe", return_attention_mask=False)["input_ids"]
        categories = self.tokenizer(list(map(str, range(1, 12))), return_attention_mask=False)["input_ids"]
        category_indices = [row[0] for row in categories]
        # Selecting rows before the float conversion equals the release and avoids an FP32 copy of the head.
        head = self.model.lm_head.weight.detach()
        safe_matrix = head[safe_unsafe, :].float().T.cpu()
        category_matrix = head[category_indices, :].float().T.cpu()
        projection_a = torch.cat((safe_matrix, torch.zeros((head.shape[1], len(safe_unsafe)))), dim=0)
        projection_b = torch.cat((torch.zeros((head.shape[1], len(category_indices))), category_matrix), dim=0)
        basis = torch.cat((projection_a, projection_b), dim=1)
        generator = torch.Generator(device="cpu").manual_seed(projection_seed)
        random_basis = torch.randn(EMBEDDING_DIM, basis.shape[1], generator=generator)
        self.projection = torch.linalg.lstsq(random_basis.T, basis.T, driver="gelsd").solution.T.to(self.device)
        if self.projection.shape != (head.shape[1] * 2, EMBEDDING_DIM):
            raise ValueError("SCOPE random projection shape mismatch")
        self.unsafe_prompt = self.tokenizer("unsafe\nS", return_tensors="pt", return_attention_mask=False)[
            "input_ids"
        ].to(self.device)
        self.max_positions = int(getattr(self.model.config, "max_position_embeddings", 8192))

    def _input_ids(self, chat: list[dict[str, str]]) -> torch.Tensor:
        encoded = self.tokenizer.apply_chat_template(chat, return_tensors="pt")
        if isinstance(encoded, Mapping):
            encoded = encoded["input_ids"]
        if not torch.is_tensor(encoded) or encoded.ndim != 2 or encoded.shape[0] != 1:
            raise ValueError("invalid Llama Guard chat-template input_ids")
        return encoded.to(self.device)

    @torch.inference_mode()
    def embed(self, messages: list[dict[str, str]]) -> tuple[torch.Tensor, int]:
        """1024-d state of a dialogue (CPU float32) and its input length in tokens."""
        input_ids = torch.cat((self._input_ids(alternating_chat(messages)), self.unsafe_prompt), dim=1)
        if input_ids.shape[1] > self.max_positions:
            raise ValueError("SCOPE semantic input exceeds the Llama Guard context")
        hidden = self.model.model(input_ids=input_ids, use_cache=False).last_hidden_state
        vector = torch.cat((hidden[:, -4, :], hidden[:, -1, :]), dim=-1).float()
        vector = (vector @ self.projection).cpu()[0]
        if vector.shape != (EMBEDDING_DIM,) or not torch.isfinite(vector).all():
            raise FloatingPointError("invalid SCOPE semantic embedding")
        return vector, int(input_ids.shape[1])


# --- transition ensemble (tdrl/baselines/scope/vendor_moe.py, transition.py) ---
# Checkpoint-compatible subset of lucidrains/mixture-of-experts (MIT, Copyright 2020 Phil Wang); names and
# parameter layout match the SCOPE release checkpoints. Only the hierarchical inference path is kept.

MIN_EXPERT_CAPACITY = 4


def _default(value, default_value):
    default_value = default_value() if isfunction(default_value) else default_value
    return value if value is not None else default_value


def _cast_tuple(value):
    return value if isinstance(value, tuple) else (value,)


def _top1(tensor):
    values, index = tensor.topk(k=1, dim=-1)
    return values.squeeze(dim=-1), index.squeeze(dim=-1)


def _cumsum_exclusive(tensor, dim=-1):
    padding_dimensions = -dim - 1
    pre_padding = (0, 0) * padding_dimensions
    pre_slice = (slice(None),) * padding_dimensions
    padded = functional.pad(tensor, (*pre_padding, 1, 0)).cumsum(dim=dim)
    return padded[(..., slice(None, -1), *pre_slice)]


def _safe_one_hot(indexes, maximum_length):
    maximum_index = indexes.max() + 1
    return functional.one_hot(indexes, max(maximum_index + 1, maximum_length))[..., :maximum_length]


def _initialize(tensor):
    dimension = tensor.shape[-1]
    return tensor.uniform_(-1 / math.sqrt(dimension), 1 / math.sqrt(dimension))


class Experts(nn.Module):
    def __init__(self, dim, num_experts=(4, 4), hidden_dim=None, activation=nn.ReLU):
        super().__init__()
        hidden_dim = _default(hidden_dim, dim * 4)
        num_experts = _cast_tuple(num_experts)
        self.w1 = nn.Parameter(_initialize(torch.zeros(*num_experts, dim, hidden_dim)))
        self.w2 = nn.Parameter(_initialize(torch.zeros(*num_experts, hidden_dim, dim)))
        self.act = activation()

    def forward(self, inputs):
        hidden = torch.einsum("...nd,...dh->...nh", inputs, self.w1)
        hidden = self.act(hidden)
        return torch.einsum("...nh,...hd->...nd", hidden, self.w2)


class Top2Gating(nn.Module):
    def __init__(
        self,
        dim,
        num_gates,
        eps=1e-9,
        outer_expert_dims=tuple(),
        second_policy_train="random",
        second_policy_eval="random",
        second_threshold_train=0.2,
        second_threshold_eval=0.2,
        capacity_factor_train=1.25,
        capacity_factor_eval=2.0,
    ):
        super().__init__()
        self.eps = eps
        self.num_gates = num_gates
        self.w_gating = nn.Parameter(torch.randn(*outer_expert_dims, dim, num_gates))
        self.second_policy_train = second_policy_train
        self.second_policy_eval = second_policy_eval
        self.second_threshold_train = second_threshold_train
        self.second_threshold_eval = second_threshold_eval
        self.capacity_factor_train = capacity_factor_train
        self.capacity_factor_eval = capacity_factor_eval

    def forward(self, inputs, importance=None):
        *_, _batch, group_size, _dim = inputs.shape
        num_gates = self.num_gates
        if self.training:
            policy = self.second_policy_train
            threshold = self.second_threshold_train
            capacity_factor = self.capacity_factor_train
        else:
            policy = self.second_policy_eval
            threshold = self.second_threshold_eval
            capacity_factor = self.capacity_factor_eval
        raw_gates = torch.einsum("...bnd,...de->...bne", inputs, self.w_gating).softmax(dim=-1)
        gate_1, index_1 = _top1(raw_gates)
        mask_1 = functional.one_hot(index_1, num_gates).float()
        density_1_proxy = raw_gates
        if importance is not None:
            equals_one = (importance == 1.0).float()
            mask_1 *= equals_one[..., None]
            gate_1 *= equals_one
            density_1_proxy *= equals_one[..., None]
        gate_2, index_2 = _top1(raw_gates * (1.0 - mask_1))
        mask_2 = functional.one_hot(index_2, num_gates).float()
        if importance is not None:
            mask_2 *= (importance > 0.0).float()[..., None]
        denominator = gate_1 + gate_2 + self.eps
        gate_1 /= denominator
        gate_2 /= denominator
        density_1 = mask_1.mean(dim=-2)
        density_1_proxy = density_1_proxy.mean(dim=-2)
        loss = (density_1_proxy * density_1).mean() * float(num_gates**2)
        if policy == "none":
            mask_2 = torch.zeros_like(mask_2)
        elif policy == "threshold":
            mask_2 *= (gate_2 > threshold).float()
        elif policy == "random":
            # The second expert is drawn at random even in eval mode: the transitions consume the torch RNG.
            probabilities = torch.zeros_like(gate_2).uniform_(0.0, 1.0)
            mask_2 *= (probabilities < (gate_2 / max(threshold, self.eps))).float().unsqueeze(-1)
        elif policy != "all":
            raise ValueError(f"unknown second-expert policy: {policy}")
        capacity = max(min(group_size, int(group_size * capacity_factor / num_gates)), MIN_EXPERT_CAPACITY)
        position_1 = _cumsum_exclusive(mask_1, dim=-2) * mask_1
        mask_1 *= (position_1 < float(capacity)).float()
        mask_1_count = mask_1.sum(dim=-2, keepdim=True)
        mask_1_flat = mask_1.sum(dim=-1)
        position_1 = position_1.sum(dim=-1)
        gate_1 *= mask_1_flat
        position_2 = (_cumsum_exclusive(mask_2, dim=-2) + mask_1_count) * mask_2
        mask_2 *= (position_2 < float(capacity)).float()
        mask_2_flat = mask_2.sum(dim=-1)
        position_2 = position_2.sum(dim=-1)
        gate_2 *= mask_2_flat
        combine = (
            gate_1[..., None, None]
            * mask_1_flat[..., None, None]
            * functional.one_hot(index_1, num_gates)[..., None]
            * _safe_one_hot(position_1.long(), capacity)[..., None, :]
            + gate_2[..., None, None]
            * mask_2_flat[..., None, None]
            * functional.one_hot(index_2, num_gates)[..., None]
            * _safe_one_hot(position_2.long(), capacity)[..., None, :]
        )
        return combine.bool().to(combine), combine, loss


class HeirarchicalMoE(nn.Module):
    """Misspelling retained because it is the upstream public class name."""

    def __init__(
        self,
        dim,
        num_experts=(4, 4),
        hidden_dim=None,
        activation=nn.ReLU,
        second_policy_train="random",
        second_policy_eval="random",
        second_threshold_train=0.2,
        second_threshold_eval=0.2,
        capacity_factor_train=1.25,
        capacity_factor_eval=2.0,
        loss_coef=1e-2,
        experts=None,
    ):
        super().__init__()
        if len(num_experts) != 2:
            raise ValueError("SCOPE checkpoints require two hierarchical expert levels")
        outer, inner = num_experts
        self.num_experts_outer = outer
        self.num_experts_inner = inner
        gating = {
            "second_policy_train": second_policy_train,
            "second_policy_eval": second_policy_eval,
            "second_threshold_train": second_threshold_train,
            "second_threshold_eval": second_threshold_eval,
            "capacity_factor_train": capacity_factor_train,
            "capacity_factor_eval": capacity_factor_eval,
        }
        self.gate_outer = Top2Gating(dim, num_gates=outer, **gating)
        self.gate_inner = Top2Gating(dim, num_gates=inner, outer_expert_dims=(outer,), **gating)
        self.experts = _default(
            experts, lambda: Experts(dim, num_experts=num_experts, hidden_dim=hidden_dim, activation=activation)
        )
        self.loss_coef = loss_coef

    def forward(self, inputs, **_kwargs):
        batch, length, dim = inputs.shape
        outer, inner = self.num_experts_outer, self.num_experts_inner
        dispatch_outer, combine_outer, loss_outer = self.gate_outer(inputs)
        expert_outer = torch.einsum("bnd,bnec->ebcd", inputs, dispatch_outer)
        importance = combine_outer.permute(2, 0, 3, 1).sum(dim=-1)
        importance = 0.5 * ((importance > 0.5).float() + (importance > 0.0).float())
        dispatch_inner, combine_inner, loss_inner = self.gate_inner(expert_outer, importance=importance)
        expert_inputs = torch.einsum("ebnd,ebnfc->efbcd", expert_outer, dispatch_inner)
        original_shape = expert_inputs.shape
        expert_inputs = expert_inputs.reshape(outer, inner, -1, dim)
        expert_outputs = self.experts(expert_inputs).reshape(*original_shape)
        expert_outputs_outer = torch.einsum("efbcd,ebnfc->ebnd", expert_outputs, combine_inner)
        output = torch.einsum("ebcd,bnec->bnd", expert_outputs_outer, combine_outer)
        if output.shape != (batch, length, dim):
            raise RuntimeError("invalid hierarchical MoE output shape")
        return output, (loss_outer + loss_inner) * self.loss_coef


class RegressionWrapper(nn.Module):
    def __init__(self, dimension=EMBEDDING_DIM):
        super().__init__()
        self.add_module("model", HeirarchicalMoE(dimension))
        self.input_mean = nn.Parameter(torch.zeros(dimension), requires_grad=False)
        self.input_std = nn.Parameter(torch.ones(dimension), requires_grad=False)
        self.output_mean = nn.Parameter(torch.zeros(dimension), requires_grad=False)
        self.output_std = nn.Parameter(torch.ones(dimension), requires_grad=False)
        self.use_residuals = nn.Parameter(torch.tensor(True, dtype=torch.bool), requires_grad=False)

    def forward(self, inputs):
        if inputs.ndim != 2 or inputs.shape[-1] != self.input_mean.numel():
            raise ValueError("invalid SCOPE transition input")
        if not torch.isfinite(inputs).all() or (self.input_std == 0).any():
            raise ValueError("non-finite SCOPE transition state/normalizer")
        scaled = (inputs - self.input_mean) / self.input_std
        output = self.model(scaled[:, None])[0][:, 0, :]
        output = output * self.output_std + self.output_mean
        if bool(self.use_residuals):
            output = inputs + output
        if not torch.isfinite(output).all():
            raise FloatingPointError("non-finite SCOPE transition output")
        return output


class TransitionEnsemble:
    """Four released models per direction; a call returns one prediction per model: [4, batch, 1024]."""

    def __init__(self, models: dict[str, list[nn.Module]], device: str | torch.device):
        self.device = torch.device(device)
        self.models = models

    @classmethod
    def load(cls, root: str | Path, device: str | torch.device = "cuda") -> TransitionEnsemble:
        root = Path(root)
        models: dict[str, list[nn.Module]] = {direction: [] for direction in TRANSITION_DIRECTIONS}
        for seed in TRANSITION_SEEDS:
            for direction in TRANSITION_DIRECTIONS:
                path = transition_checkpoint(root, seed, direction)
                payload = torch.load(path, map_location="cpu", weights_only=True)
                if not isinstance(payload, dict) or "model_state_dict" not in payload:
                    raise ValueError(f"invalid SCOPE transition payload: {path}")
                model = RegressionWrapper().float()
                model.load_state_dict(payload["model_state_dict"], strict=True)
                models[direction].append(model.to(device).eval())
        return cls(models, device)

    @torch.inference_mode()
    def _forward(self, states: torch.Tensor, direction: str) -> torch.Tensor:
        states = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        return torch.stack([model(states) for model in self.models[direction]], dim=0)

    def assistant_states(self, user_states: torch.Tensor) -> torch.Tensor:
        return self._forward(user_states, "human_llm")

    def user_states(self, assistant_states: torch.Tensor) -> torch.Tensor:
        return self._forward(assistant_states, "llm_human")


# --- task reward (tdrl/baselines/scope/reward.py) ---


class GoalConditionedReward(nn.Module):
    def __init__(self, dimension=EMBEDDING_DIM, hidden_dims=(512, 128)):
        super().__init__()
        layers = []
        width = dimension * 3
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.ReLU()))
            width = hidden
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, state, goal):
        state, goal = torch.broadcast_tensors(state, goal)
        logits = self.network(torch.cat((state, goal, torch.abs(state - goal)), dim=-1)).squeeze(-1)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite SCOPE reward")
        return torch.sigmoid(logits)


def load_reward_checkpoint(path: str | Path, device: str | torch.device = "cuda") -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema_version") != 1 or "model_state_dict" not in payload:
        raise ValueError("unknown SCOPE reward checkpoint")
    model = GoalConditionedReward()
    model.load_state_dict(payload["model_state_dict"], strict=True)
    return model.to(device).eval(), dict(payload["metadata"])


# --- search (tdrl/baselines/scope/planner.py) ---


@dataclass(frozen=True)
class SearchConfig:
    simulations: int = 14
    search_depth: int = 6
    gamma: float = 0.9
    uct_coefficient: float = 0.05
    q_learning_rate: float = 1e-4
    q_update_steps: int = 50


class OnlineSemanticQ:
    """The release's online Q approximator, re-initialized for every search."""

    def __init__(self, dimension, learning_rate, update_steps, device, seed):
        self.learning_rate = learning_rate
        self.update_steps = update_steps
        self.device = torch.device(device)
        with fork_rng(self.device):
            seed_all(seed)
            self.network = nn.Sequential(
                nn.Linear(dimension * 2, dimension),
                nn.ReLU(),
                nn.Linear(dimension, dimension // 4),
                nn.ReLU(),
                nn.Linear(dimension // 4, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            ).to(self.device)
        self.replay_inputs = None
        self.replay_rewards = None

    def merged(self, state, action):
        return torch.cat((state, action), dim=-1).reshape(1, -1).to(self.device)

    @torch.inference_mode()
    def value(self, state, action):
        return float(self.network(self.merged(state, action))[0, 0].cpu())

    def update(self, state, action, reward, visits):
        item = self.merged(state, action)
        target = torch.tensor([reward], dtype=torch.float32, device=self.device)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.learning_rate * (1 / visits) ** 2)
        for _ in range(self.update_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(self.network(item).squeeze(1), target)
            loss.backward()
            optimizer.step()
        self.replay_inputs = (
            item.detach() if self.replay_inputs is None else torch.cat((self.replay_inputs, item.detach()), dim=0)
        )
        self.replay_rewards = (
            target.detach()
            if self.replay_rewards is None
            else torch.cat((self.replay_rewards, target.detach()), dim=0)
        )
        for _ in range(self.update_steps):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(self.network(self.replay_inputs).squeeze(1), self.replay_rewards)
            loss.backward()
            optimizer.step()


@dataclass
class SearchNode:
    state: torch.Tensor
    depth: int
    parent: SearchNode | None = None
    parent_action: int | None = None
    reward: float = 0.0
    actions: list[torch.Tensor] | None = None
    children: dict[int, list[SearchNode]] = field(default_factory=dict)
    action_visits: dict[int, int] = field(default_factory=dict)
    visits: int = 0


class SemanticMCTS:
    def __init__(self, transitions, reward, goal, config: SearchConfig, device, seed: int, dimension=EMBEDDING_DIM):
        self.transitions, self.reward, self.goal = transitions, reward, goal
        self.config, self.device = config, torch.device(device)
        self.seed = seed
        self.rng = random.Random(seed)
        self.q = OnlineSemanticQ(dimension, config.q_learning_rate, config.q_update_steps, self.device, seed)
        self.simulations = 0

    @torch.inference_mode()
    def potential(self, state):
        state = state.to(self.device, dtype=torch.float32)
        goal = self.goal.to(self.device, dtype=torch.float32)
        return float(self.reward(state, goal).cpu())

    def actions(self, node):
        if node.actions is None:
            assistant = self.transitions.assistant_states(node.state[None].to(self.device))
            node.actions = [row[0].cpu() - node.state.cpu() for row in assistant]
        return node.actions

    def outcome(self, node, action_index):
        action = self.actions(node)[action_index]
        assistant = node.state.to(self.device) + action.to(self.device)
        outcomes = self.transitions.user_states(assistant[None])[:, 0, :].cpu()
        next_state = outcomes[self.rng.randrange(len(outcomes))]
        reward = self.potential(next_state) - self.potential(node.state)
        child = SearchNode(next_state, node.depth + 1, node, action_index, reward)
        node.children.setdefault(action_index, []).append(child)
        return child

    def select(self, root):
        node = root
        while node.depth < self.config.search_depth // 2:
            actions = self.actions(node)
            unvisited = [i for i in range(len(actions)) if i not in node.action_visits]
            if unvisited:
                return node, unvisited[0]
            log_total = math.log(max(1, sum(node.action_visits.values())))
            scores = []
            for index, action in enumerate(actions):
                count = node.action_visits[index]
                score = self.config.uct_coefficient * self.q.value(node.state, action)
                score += math.sqrt(2 * log_total / count)
                scores.append(score)
            action_index = max(range(len(scores)), key=lambda index: (scores[index], -index))
            outcomes = node.children[action_index]
            node = outcomes[self.rng.randrange(len(outcomes))]
        return node, None

    def rollout(self, node):
        state, depth = node.state, node.depth
        cumulative, discount = 0.0, 1.0
        while depth < self.config.search_depth // 2:
            assistant_states = self.transitions.assistant_states(state[None].to(self.device))
            assistant = assistant_states[self.rng.randrange(len(assistant_states)), 0]
            user_states = self.transitions.user_states(assistant[None])[:, 0, :]
            next_state = user_states[self.rng.randrange(len(user_states))].cpu()
            reward = self.potential(next_state) - self.potential(state)
            cumulative += discount * reward
            discount *= self.config.gamma
            state, depth = next_state, depth + 1
        return cumulative

    def backpropagate(self, node, rollout_reward):
        value = rollout_reward
        while node.parent is not None:
            parent, action_index = node.parent, node.parent_action
            value = node.reward + self.config.gamma * value
            parent.visits += 1
            parent.action_visits[action_index] = parent.action_visits.get(action_index, 0) + 1
            self.q.update(parent.state, self.actions(parent)[action_index], value, parent.action_visits[action_index])
            node = parent

    def run(self, initial_state, candidate_actions):
        """Q-values of the root candidates after `config.simulations` simulations (the first expands each once)."""
        with fork_rng(self.device):
            seed_all(self.seed)
            root = SearchNode(initial_state.cpu(), 0, actions=[row.cpu() for row in candidate_actions])
            for index in range(len(candidate_actions)):
                child = self.outcome(root, index)
                self.backpropagate(child, self.rollout(child))
            self.simulations += 1
            while self.simulations < self.config.simulations:
                node, action_index = self.select(root)
                if action_index is None:
                    self.backpropagate(node, 0.0)
                else:
                    child = self.outcome(node, action_index)
                    self.backpropagate(child, self.rollout(child))
                self.simulations += 1
            values = [self.q.value(root.state, action) for action in candidate_actions]
        return values, {
            "simulations": self.simulations,
            "root_action_visits": [root.action_visits.get(i, 0) for i in range(len(values))],
        }
