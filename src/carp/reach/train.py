"""Train the MRN head with the Bellman cost-to-reach objective (method.tex, Eqs. bellman-target/loss).

The data pipeline follows the legacy trainer: human and simulated samples are concatenated, permuted with
`default_rng(dataset_seed)`, and the last `val_ratio` fraction is held out. Each transition draws a goal
from the current state (p=0.1), a uniform future state of the same dialogue (p=0.8), or a random state
(p=0.1). Current/future goals get the Bellman target y = c_step + gamma * m * d_target(s_{t+1}, g);
random goals from another dialogue and failed terminal sources get the hinge (M - d)_+.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .corpus import load_corpus, state_offsets
from .head import HeadConfig, MRNHead

ACCEPTED_TRUE_VALUES = frozenset({"yes", "true", "1"})


@dataclass(frozen=True)
class TrainConfig:
    c_step: float = 1.0
    gamma: float = 1.0
    margin: float = 3.0
    hinge_weight: float = 0.1
    huber_delta: float = 1.0
    ema_tau: float = 0.005
    p_current: float = 0.1
    p_future: float = 0.8
    p_random: float = 0.1
    failed_terminal_fraction: float = 0.1
    batch_size: int = 1024
    epochs: int = 300
    lr: float = 3e-4
    weight_decay: float = 0.0
    val_ratio: float = 0.1
    dataset_seed: int = 123
    seed: int = 0
    eval_every: int = 10
    hidden_dim: int = 1024
    latent_dim: int = 64


def _is_accepted_state(state: dict[str, Any]) -> bool:
    value = state.get("accepted_target_item")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value == 1
    if isinstance(value, str):
        return value.strip().lower() in ACCEPTED_TRUE_VALUES
    return False


def truncation_length(dialogue: dict[str, Any]) -> int:
    """Number of states kept after cutting at the first accepted state (legacy `_truncate_after_accept`)."""
    for index, state in enumerate(dialogue["states"]):
        if _is_accepted_state(state):
            return index + 1
    return len(dialogue["states"])


def terminal_label(dialogue: dict[str, Any]) -> str | None:
    label = dialogue.get("label") or {}
    terminal = str(label.get("terminal_state", "")).lower()
    accepted = str(label.get("accepted_target_item", "")).lower()
    if accepted == "yes":
        return "success"
    if terminal == "no" and accepted == "no":
        return "failure"
    return None


@dataclass
class TrajectoryData:
    """Flattened state matrix plus per-dialogue row ranges (after truncation)."""

    states: torch.Tensor
    starts: np.ndarray
    lengths: np.ndarray
    labels: list[str | None]
    dialogue_ids: list[str]

    @property
    def num_dialogues(self) -> int:
        return len(self.starts)

    def transitions(self) -> np.ndarray:
        rows = []
        for index, length in enumerate(self.lengths):
            for t in range(int(length) - 1):
                rows.append((index, t))
        return np.asarray(rows, dtype=np.int64)


def build_split(
    corpora: list[tuple[list[dict[str, Any]], np.ndarray]],
    *,
    config: TrainConfig,
    device: torch.device,
) -> tuple[TrajectoryData, TrajectoryData]:
    """Concatenate corpora in order, permute with the dataset seed, and hold out the tail."""
    dialogues, vectors = [], []
    for corpus, matrix in corpora:
        offsets = state_offsets(corpus)
        for dialogue, offset in zip(corpus, offsets, strict=True):
            dialogues.append(dialogue)
            vectors.append(matrix[offset : offset + len(dialogue["states"])])
    if len(corpora) > 1:
        permutation = np.random.default_rng(config.dataset_seed).permutation(len(dialogues))
        dialogues = [dialogues[int(i)] for i in permutation]
        vectors = [vectors[int(i)] for i in permutation]
    num_val = int(len(dialogues) * config.val_ratio)
    if num_val <= 0 or num_val >= len(dialogues):
        raise ValueError("invalid validation split")

    def pack(indices: range) -> TrajectoryData:
        rows, starts, lengths, labels, ids = [], [], [], [], []
        total = 0
        for i in indices:
            length = truncation_length(dialogues[i])
            rows.append(np.asarray(vectors[i][:length], dtype=np.float32))
            starts.append(total)
            lengths.append(length)
            labels.append(terminal_label(dialogues[i]))
            ids.append(str(dialogues[i]["dialogue_id"]))
            total += length
        states = torch.from_numpy(np.concatenate(rows, axis=0)).to(device)
        return TrajectoryData(states, np.asarray(starts), np.asarray(lengths), labels, ids)

    return pack(range(0, len(dialogues) - num_val)), pack(range(len(dialogues) - num_val, len(dialogues)))


def sample_goals(
    data: TrajectoryData,
    transitions: np.ndarray,
    rng: np.random.Generator,
    config: TrainConfig,
) -> dict[str, np.ndarray]:
    """Goal rows for each transition and which loss each pair belongs to."""
    dialogue_index = transitions[:, 0]
    t = transitions[:, 1]
    starts = data.starts[dialogue_index]
    lengths = data.lengths[dialogue_index]
    source = starts + t
    next_state = source + 1
    choice = rng.choice(3, size=len(transitions), p=[config.p_current, config.p_future, config.p_random])

    goal = source.copy()
    future_t = rng.integers(t + 1, lengths)  # uniform over [t+1, T]
    future_mask = choice == 1
    goal[future_mask] = (starts + future_t)[future_mask]

    random_mask = choice == 2
    total_states = int(data.states.shape[0])
    random_rows = rng.integers(0, total_states, size=len(transitions))
    owner = np.searchsorted(data.starts, random_rows, side="right") - 1
    clash = random_mask & (owner == dialogue_index)
    while clash.any():  # goals for the hinge must come from a different dialogue
        random_rows[clash] = rng.integers(0, total_states, size=int(clash.sum()))
        owner = np.searchsorted(data.starts, random_rows, side="right") - 1
        clash = random_mask & (owner == dialogue_index)
    goal[random_mask] = random_rows[random_mask]

    return {
        "source": source,
        "next": next_state,
        "goal": goal,
        "is_current": choice == 0,
        "is_random": random_mask,
        "next_is_goal": goal == next_state,
    }


def failed_terminal_pairs(data: TrajectoryData, rng: np.random.Generator, count: int) -> tuple[np.ndarray, np.ndarray]:
    failures = [i for i, label in enumerate(data.labels) if label == "failure"]
    successes = [i for i, label in enumerate(data.labels) if label == "success"]
    if not failures or not successes or count <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    src_d = rng.choice(failures, size=count)
    goal_d = rng.choice(successes, size=count)
    terminal = data.starts + data.lengths - 1
    return terminal[src_d], terminal[goal_d]


def bellman_targets(
    target_head: MRNHead,
    states: torch.Tensor,
    batch: dict[str, np.ndarray],
    config: TrainConfig,
) -> torch.Tensor:
    """y = 1[s_t != g] (c_step + gamma * m_{t+1}(g) * d_target(s_{t+1}, g))."""
    with torch.no_grad():
        next_states = states[torch.as_tensor(batch["next"], device=states.device)]
        goals = states[torch.as_tensor(batch["goal"], device=states.device)]
        bootstrap = target_head(next_states, goals)
        mask = torch.as_tensor(~batch["next_is_goal"], device=states.device, dtype=bootstrap.dtype)
        not_goal = torch.as_tensor(~batch["is_current"], device=states.device, dtype=bootstrap.dtype)
        return not_goal * (config.c_step + config.gamma * mask * bootstrap)


def compute_loss(
    head: MRNHead,
    target_head: MRNHead,
    data: TrajectoryData,
    batch: dict[str, np.ndarray],
    fail_src: np.ndarray,
    fail_goal: np.ndarray,
    config: TrainConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    states = data.states
    device = states.device
    reach = ~batch["is_random"]
    src = states[torch.as_tensor(batch["source"], device=device)]
    goal = states[torch.as_tensor(batch["goal"], device=device)]
    pred = head(src, goal)

    targets = bellman_targets(target_head, states, batch, config)
    reach_t = torch.as_tensor(reach, device=device)
    if reach_t.any():
        bellman = F.huber_loss(pred[reach_t], targets[reach_t], delta=config.huber_delta)
    else:
        bellman = pred.new_zeros(())

    hinge_terms = [torch.relu(config.margin - pred[~reach_t])]
    if len(fail_src):
        fail_pred = head(
            states[torch.as_tensor(fail_src, device=device)],
            states[torch.as_tensor(fail_goal, device=device)],
        )
        hinge_terms.append(torch.relu(config.margin - fail_pred))
    hinge_values = torch.cat(hinge_terms)
    hinge = hinge_values.mean() if hinge_values.numel() else pred.new_zeros(())

    loss = bellman + config.hinge_weight * hinge
    return loss, {"loss": float(loss), "bellman": float(bellman), "hinge": float(hinge)}


@torch.no_grad()
def ema_update(target: MRNHead, online: MRNHead, tau: float) -> None:
    for target_param, param in zip(target.parameters(), online.parameters(), strict=True):
        target_param.mul_(1.0 - tau).add_(param, alpha=tau)


@torch.no_grad()
def diagnostics(head: MRNHead, data: TrajectoryData, rng: np.random.Generator, max_pairs: int = 20000) -> dict[str, float]:
    """Held-out geometry checks: step scale, temporal ordering, direction, and cross-dialogue spread."""
    encoded = head.encode(data.states)
    transitions = data.transitions()
    if len(transitions) > max_pairs:
        transitions = transitions[rng.choice(len(transitions), size=max_pairs, replace=False)]
    d_idx, t = transitions[:, 0], transitions[:, 1]
    starts, lengths = data.starts[d_idx], data.lengths[d_idx]
    src = torch.as_tensor(starts + t, device=encoded.device)
    one_step = head.distance_encoded(encoded[src], encoded[src + 1]).cpu().numpy()

    future = rng.integers(t + 1, lengths)
    fut = torch.as_tensor(starts + future, device=encoded.device)
    forward = head.distance_encoded(encoded[src], encoded[fut]).cpu().numpy()
    reverse = head.distance_encoded(encoded[fut], encoded[src]).cpu().numpy()
    gaps = (future - t).astype(np.float64)

    def spearman(a: np.ndarray, b: np.ndarray) -> float:
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")

    other = torch.as_tensor(rng.integers(0, data.states.shape[0], size=len(src)), device=encoded.device)
    cross = head.distance_encoded(encoded[src], encoded[other]).cpu().numpy()
    return {
        "one_step_median": float(np.median(one_step)),
        "one_step_q90": float(np.quantile(one_step, 0.9)),
        "forward_lt_reverse": float(np.mean(forward < reverse)),
        "spearman_distance_gap": spearman(forward, gaps),
        "cross_dialogue_median": float(np.median(cross)),
        "cross_dialogue_q10": float(np.quantile(cross, 0.1)),
    }


@torch.no_grad()
def coverage_diagnostics(
    head: MRNHead,
    bank: TrajectoryData,
    queries: TrajectoryData,
    *,
    max_queries: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Nearest-neighbour distance d_1 from held-out states to states of other (training) dialogues.

    Retrieval direction (live -> stored). A head that separates dialogues instead of progress pushes
    d_1 far above the one-step scale, which would leave every unseen state off the map.
    """
    rng = np.random.default_rng(seed)
    count = min(max_queries, queries.states.shape[0])
    picked = torch.as_tensor(rng.choice(queries.states.shape[0], size=count, replace=False), device=queries.states.device)
    bank_latents = head.encode(bank.states)
    nearest = torch.cat(
        [head.pairwise_encoded(chunk, bank_latents).amin(dim=1) for chunk in head.encode(queries.states[picked]).split(256)]
    ).cpu().numpy()
    one_step = diagnostics(head, queries, np.random.default_rng(seed))["one_step_median"]
    return {
        "d1_median": float(np.median(nearest)),
        "d1_q10": float(np.quantile(nearest, 0.1)),
        "d1_q90": float(np.quantile(nearest, 0.9)),
        "d1_le_one_step": float(np.mean(nearest <= one_step)),
        "d1_le_1.5_one_step": float(np.mean(nearest <= 1.5 * one_step)),
    }


@torch.no_grad()
def validation_loss(head: MRNHead, target_head: MRNHead, data: TrajectoryData, config: TrainConfig) -> dict[str, float]:
    rng = np.random.default_rng(config.seed + 10_000)
    transitions = data.transitions()
    totals: dict[str, float] = {"loss": 0.0, "bellman": 0.0, "hinge": 0.0}
    batches = 0
    for start in range(0, len(transitions), config.batch_size):
        chunk = transitions[start : start + config.batch_size]
        batch = sample_goals(data, chunk, rng, config)
        fail_src, fail_goal = failed_terminal_pairs(data, rng, int(len(chunk) * config.failed_terminal_fraction))
        _, parts = compute_loss(head, target_head, data, batch, fail_src, fail_goal, config)
        for key in totals:
            totals[key] += parts[key]
        batches += 1
    return {key: value / max(1, batches) for key, value in totals.items()}


def train_head(
    corpora: list[tuple[list[dict[str, Any]], np.ndarray]],
    config: TrainConfig,
    *,
    out_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    torch.manual_seed(config.seed)
    rng = np.random.default_rng(config.seed)
    train_data, val_data = build_split(corpora, config=config, device=device)
    head = MRNHead(
        HeadConfig(input_dim=int(train_data.states.shape[1]), hidden_dim=config.hidden_dim, latent_dim=config.latent_dim)
    ).to(device)
    target_head = copy.deepcopy(head).requires_grad_(False)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    transitions = train_data.transitions()

    out_dir.mkdir(parents=True, exist_ok=True)
    history, best = [], {"val_bellman": math.inf}
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        head.train()
        order = rng.permutation(len(transitions))
        for start in range(0, len(order), config.batch_size):
            chunk = transitions[order[start : start + config.batch_size]]
            batch = sample_goals(train_data, chunk, rng, config)
            fail_src, fail_goal = failed_terminal_pairs(
                train_data, rng, int(len(chunk) * config.failed_terminal_fraction)
            )
            loss, _ = compute_loss(head, target_head, train_data, batch, fail_src, fail_goal, config)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            ema_update(target_head, head, config.ema_tau)

        if epoch % config.eval_every == 0 or epoch == config.epochs:
            head.eval()
            val = validation_loss(head, target_head, val_data, config)
            diag = diagnostics(head, val_data, np.random.default_rng(config.seed + 20_000))
            record = {"epoch": epoch, "seconds": round(time.time() - started, 1), **{f"val_{k}": v for k, v in val.items()}, **diag}
            history.append(record)
            print(json.dumps(record), flush=True)
            if val["bellman"] < best["val_bellman"]:
                best = {"val_bellman": val["bellman"], "epoch": epoch, **diag}
                torch.save({"head": head.checkpoint(), "train_config": asdict(config)}, out_dir / "head.pt")

    summary = {
        "config": asdict(config),
        "train_dialogues": train_data.num_dialogues,
        "val_dialogues": val_data.num_dialogues,
        "train_transitions": int(len(transitions)),
        "best": best,
        "history": history,
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def load_corpora(corpus_paths: list[Path], embedding_paths: list[Path]) -> list[tuple[list[dict[str, Any]], np.ndarray]]:
    corpora = []
    for corpus_path, embedding_path in zip(corpus_paths, embedding_paths, strict=True):
        corpus = load_corpus(corpus_path)
        matrix = np.load(embedding_path, mmap_mode="r")
        expected = sum(len(d["states"]) for d in corpus)
        if matrix.shape[0] != expected:
            raise ValueError(f"{embedding_path} has {matrix.shape[0]} rows, corpus has {expected} states")
        corpora.append((corpus, matrix))
    return corpora
