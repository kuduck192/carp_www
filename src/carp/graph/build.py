"""Prototype-based graph-building helpers for the quasi-GAS TopDial notebook."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pickle
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import numpy as np
import torch
from tqdm.auto import tqdm

try:  # spring_layout (plot positions only) needs scipy; fall back to a circular layout without it.
    import scipy  # noqa: F401

    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False

try:  # Plotting is optional; graphs are built with combined_png=None.
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    os.environ.setdefault("MPLBACKEND", "Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except ImportError:  # pragma: no cover
    plt = None
    Line2D = None

try:
    import cloudpickle as checkpoint_pickle
except ImportError:  # pragma: no cover - fallback for minimal environments.
    checkpoint_pickle = pickle


POSITIVE_GOAL_COLOR = "#1f9d55"
INTERMEDIATE_SUBGOAL_COLOR = "#8266c7"
START_NODE_COLOR = "#2f9e8f"
START_NODE_ID = "start_s0"
DEFAULT_ASSIGNMENT_PROTOTYPE_TOPK = 3
DEFAULT_PLANNING_PROTOTYPE_TOPK = 1
DEFAULT_PROTOTYPE_SUPPORT_SAMPLE_SIZE = 128
GRAPH_PKL_PREFIX = "carp_graph_"
SECTION_PATTERN = re.compile(r"^\[(.+?)\]\s*$", re.MULTILINE)
UNKNOWN_DOMAIN = "unknown"


@dataclass
class PrototypeCluster:
    cluster_id: int
    node_id: str
    key_member_indices: list[int] = field(default_factory=list)
    assignment_prototype_state_indices: list[int] = field(default_factory=list)

    def to_record(self) -> dict[str, Any]:
        return {
            "cluster_id": int(self.cluster_id),
            "node_id": self.node_id,
            "key_members": [int(idx) for idx in self.key_member_indices],
            "assignment_prototype_state_indices": [
                int(idx) for idx in self.assignment_prototype_state_indices
            ],
        }


def _state_bucket(label_dict: dict[str, Any]) -> str:
    terminal_state = str(label_dict.get("terminal_state", "")).lower()
    accepted = str(label_dict.get("accepted_target_item", "")).lower()
    if accepted == "yes":
        return "positive"
    if terminal_state == "no" and accepted == "no":
        return "negative"
    return "other"


def _truncate(text: Any, limit: int) -> str:
    text = "" if text is None else str(text)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _goal_bucket_to_node_id(bucket: Any) -> str | None:
    bucket = str(bucket).lower()
    if bucket == "positive":
        return "goal_pos"
    return None


def _bucket_to_goal_label(bucket: Any) -> str | None:
    bucket = str(bucket).lower()
    if bucket == "positive":
        return "pos"
    return None


def _normalize_goal_labels(labels: list[str] | tuple[str, ...] | set[str]) -> list[str]:
    normalized = {str(label).strip().lower() for label in labels if str(label).strip()}
    return ["pos"] if "pos" in normalized else []


def _goal_label_to_color(label: str) -> str:
    labels = set(_normalize_goal_labels(str(label).split("/")))
    if labels == {"pos"}:
        return POSITIVE_GOAL_COLOR
    return INTERMEDIATE_SUBGOAL_COLOR


def _collect_terminal_prototype_goal_nodes(
    subgoal_nodes: dict[int, dict[str, Any]],
    state_index: list[dict[str, Any]],
    *,
    min_terminal_prototype_count: int,
    min_terminal_member_frac: float,
) -> tuple[
    list[str],
    dict[str, str],
    dict[str, list[str]],
    dict[str, list[str]],
    dict[str, dict[str, list[dict[str, Any]]]],
]:
    goal_node_ids: list[str] = []
    goal_node_labels: dict[str, str] = {}
    goal_node_buckets_by_node: dict[str, list[str]] = {}
    goal_node_ids_by_label = {"neg": [], "pos": []}
    goal_node_terminal_prototypes: dict[str, dict[str, list[dict[str, Any]]]] = {}

    for cluster_id in sorted(subgoal_nodes):
        node = subgoal_nodes[cluster_id]
        terminal_prototypes_by_label = {"pos": []}
        terminal_members_by_label = {"pos": []}
        member_indices = [int(idx) for idx in node.get("members", [])]
        cluster_size = max(1, len(member_indices))

        for state_idx in member_indices:
            meta = state_index[state_idx]
            if not bool(meta.get("is_terminal", False)):
                continue
            goal_label = _bucket_to_goal_label(meta.get("bucket"))
            if goal_label is None:
                continue
            terminal_members_by_label[goal_label].append(state_idx)

        for proto in node.get("topk_state_prototypes", []):
            state_latent_index = int(proto["state_latent_index"])
            meta = state_index[state_latent_index]
            if not bool(meta.get("is_terminal", False)):
                continue
            goal_label = _bucket_to_goal_label(meta.get("bucket", proto.get("bucket")))
            if goal_label is None:
                continue
            terminal_prototypes_by_label[goal_label].append(dict(proto))

        terminal_prototype_counts = {
            "neg": 0,
            "pos": int(len(terminal_prototypes_by_label["pos"])),
        }
        terminal_member_counts = {
            "neg": 0,
            "pos": int(len(terminal_members_by_label["pos"])),
        }
        terminal_member_fracs = {
            "neg": 0.0,
            "pos": float(terminal_member_counts["pos"] / cluster_size),
        }
        goal_criteria_pass_by_label = {
            "neg": False,
            "pos": bool(
                terminal_prototype_counts["pos"] >= int(min_terminal_prototype_count)
                and terminal_member_fracs["pos"] >= float(min_terminal_member_frac)
            ),
        }
        labels = ["pos"] if goal_criteria_pass_by_label["pos"] else []
        node["is_goal_node"] = bool(labels)
        node["goal_labels"] = labels.copy()
        node["goal_label"] = "/".join(labels)
        node["terminal_goal_prototypes"] = {
            label: list(terminal_prototypes_by_label[label]) for label in labels
        }
        node["terminal_goal_prototype_counts"] = terminal_prototype_counts
        node["terminal_goal_member_counts"] = terminal_member_counts
        node["terminal_goal_member_fracs"] = terminal_member_fracs
        node["terminal_goal_criteria_pass_by_label"] = goal_criteria_pass_by_label
        if not labels:
            continue

        node_id = f"subgoal_{cluster_id}"
        goal_node_ids.append(node_id)
        goal_node_labels[node_id] = "/".join(labels)
        goal_node_buckets_by_node[node_id] = labels.copy()
        goal_node_terminal_prototypes[node_id] = {
            label: list(terminal_prototypes_by_label[label]) for label in labels
        }
        for label in labels:
            goal_node_ids_by_label[label].append(node_id)

    return (
        goal_node_ids,
        goal_node_labels,
        goal_node_buckets_by_node,
        goal_node_ids_by_label,
        goal_node_terminal_prototypes,
    )


def _collect_terminal_goal_state_latent_pools(
    state_latents_nhd: torch.Tensor,
    state_index: list[dict[str, Any]],
) -> tuple[dict[str, torch.Tensor], dict[str, list[int]], dict[str, int]]:
    goal_latents_by_node: dict[str, torch.Tensor] = {}
    goal_state_indices_by_node: dict[str, list[int]] = {}
    goal_state_counts_by_node: dict[str, int] = {}

    node_id = "goal_pos"
    state_indices = [
        int(state_idx)
        for state_idx, meta in enumerate(state_index)
        if bool(meta.get("is_terminal", False))
        and _bucket_to_goal_label(meta.get("bucket")) == "pos"
    ]
    if state_indices:
        goal_latents_by_node[node_id] = state_latents_nhd[state_indices].detach().cpu().contiguous()
        goal_state_indices_by_node[node_id] = state_indices
        goal_state_counts_by_node[node_id] = int(len(state_indices))

    return goal_latents_by_node, goal_state_indices_by_node, goal_state_counts_by_node


def _annotate_goal_nodes_on_graph(
    graph: nx.DiGraph,
    goal_node_buckets_by_node: dict[str, list[str]],
) -> None:
    for node_id in graph.nodes:
        graph.nodes[node_id]["is_goal"] = False
        graph.nodes[node_id]["goal_labels"] = []
        graph.nodes[node_id]["goal_label"] = ""

    for node_id, labels in goal_node_buckets_by_node.items():
        if node_id not in graph.nodes:
            continue
        normalized = _normalize_goal_labels(labels)
        graph.nodes[node_id]["is_goal"] = bool(normalized)
        graph.nodes[node_id]["goal_labels"] = normalized
        graph.nodes[node_id]["goal_label"] = "/".join(normalized)


def _ensure_nhd(latents: torch.Tensor | np.ndarray, num_heads: int, latent_dim: int) -> torch.Tensor:
    tensor = latents if torch.is_tensor(latents) else torch.as_tensor(latents)
    tensor = tensor.to(dtype=torch.float32)
    if tensor.ndim == 2:
        if num_heads > 1:
            if tuple(tensor.shape) != (num_heads, latent_dim):
                raise ValueError(
                    f"Expected single latent with shape ({num_heads}, {latent_dim}), got {tuple(tensor.shape)}."
                )
            return tensor.unsqueeze(0)
        if tensor.shape[-1] != latent_dim:
            raise ValueError(f"Expected latent dim {latent_dim}, got {tuple(tensor.shape)}.")
        return tensor.unsqueeze(1)
    if tensor.ndim == 3:
        if tensor.shape[1] == num_heads and tensor.shape[2] == latent_dim:
            return tensor.contiguous()
        if tensor.shape[0] == num_heads and tensor.shape[2] == latent_dim:
            return tensor.permute(1, 0, 2).contiguous()
    raise ValueError(f"Could not interpret latent tensor with shape {tuple(tensor.shape)}.")


def _to_device_batch(agent, arrays: list[np.ndarray]) -> torch.Tensor:
    return torch.as_tensor(np.stack(arrays, axis=0), dtype=torch.float32, device=agent.device)


@torch.inference_mode()
def _encode_states_with_psi(agent, samples: list[dict[str, Any]], batch_size: int) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    state_feats: list[np.ndarray] = []
    state_meta: list[dict[str, Any]] = []

    for sample_idx, sample in enumerate(samples):
        bucket = _state_bucket(sample.get("label", {}))
        dialogue_id = str(sample["dialogue_id"])
        label_dict = dict(sample.get("label", {}))
        for state_idx, state in enumerate(sample["states"]):
            state_feats.append(np.asarray(state["feats"], dtype=np.float32))
            state_meta.append(
                {
                    "state_latent_index": len(state_meta),
                    "dialogue_id": dialogue_id,
                    "t": int(state.get("t", state_idx)),
                    "text": str(state.get("text", "")),
                    "is_terminal": bool(state_idx == len(sample["states"]) - 1),
                    "bucket": bucket,
                    "label": label_dict,
                    "sample_index": int(sample_idx),
                    "state_index": int(state_idx),
                }
            )

    if not state_feats:
        raise ValueError("No states found in graph_samples.")

    latents: list[torch.Tensor] = []
    for start in range(0, len(state_feats), batch_size):
        batch_t = _to_device_batch(agent, state_feats[start : start + batch_size])
        psi = agent.network.psi(batch_t)
        if psi.ndim == 2:
            psi = psi.unsqueeze(0)
        latents.append(psi.detach().cpu().permute(1, 0, 2).contiguous())

    return torch.cat(latents, dim=0), state_meta


def _build_transition_index(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    transition_meta: list[dict[str, Any]] = []
    state_offset = 0
    for sample_idx, sample in enumerate(samples):
        bucket = _state_bucket(sample.get("label", {}))
        dialogue_id = str(sample["dialogue_id"])
        label_dict = dict(sample.get("label", {}))
        actions = sample["actions"]
        states = sample["states"]

        for action_idx, action in enumerate(actions):
            if action_idx + 1 >= len(states):
                break
            source_state = states[action_idx]
            target_state = states[action_idx + 1]
            transition_meta.append(
                {
                    "transition_index": len(transition_meta),
                    "dialogue_id": dialogue_id,
                    "t": int(action.get("t", action_idx)),
                    "bucket": bucket,
                    "label": label_dict,
                    "sample_index": int(sample_idx),
                    "action_index": int(action_idx),
                    "source_state_latent_index": int(state_offset + action_idx),
                    "target_state_latent_index": int(state_offset + action_idx + 1),
                    "source_state_text": str(source_state.get("text", "")),
                    "action_text": str(action.get("text", "")),
                    "target_state_text": str(target_state.get("text", "")),
                    "target_is_terminal": bool(action_idx + 1 == len(states) - 1),
                    "target_bucket": bucket,
                }
            )
        state_offset += len(states)
    return transition_meta


def _build_trajectory_ranges(samples: list[dict[str, Any]]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    start = 0
    for sample in samples:
        end = start + len(sample["states"])
        ranges.append((start, end))
        start = end
    return ranges


@torch.inference_mode()
def _pairwise_distance_matrix(
    agent,
    left: torch.Tensor | np.ndarray,
    right: torch.Tensor | np.ndarray,
    *,
    num_heads: int,
    latent_dim: int,
    left_batch_size: int = 128,
    right_batch_size: int = 128,
) -> torch.Tensor:
    left_nhd = _ensure_nhd(left, num_heads, latent_dim)
    right_nhd = _ensure_nhd(right, num_heads, latent_dim)

    out = torch.empty((left_nhd.shape[0], right_nhd.shape[0]), dtype=torch.float32)
    for li in range(0, left_nhd.shape[0], left_batch_size):
        lchunk = left_nhd[li : li + left_batch_size].permute(1, 0, 2).to(agent.device, non_blocking=True)
        for rj in range(0, right_nhd.shape[0], right_batch_size):
            rchunk = right_nhd[rj : rj + right_batch_size].permute(1, 0, 2).to(agent.device, non_blocking=True)
            dist = agent.distance(lchunk[:, :, None, :], rchunk[:, None, :, :])
            if dist.ndim == 3:
                dist = dist.mean(dim=0)
            out[li : li + dist.shape[0], rj : rj + dist.shape[1]] = dist.detach().cpu()
    return out


def _symmetric_pairwise_distance_matrix(
    agent,
    left: torch.Tensor | np.ndarray,
    right: torch.Tensor | np.ndarray,
    *,
    num_heads: int,
    latent_dim: int,
    left_batch_size: int = 128,
    right_batch_size: int = 128,
) -> torch.Tensor:
    """max(d(left -> right), d(right -> left)); equals the plain matrix for symmetric distances."""
    forward = _pairwise_distance_matrix(
        agent,
        left,
        right,
        num_heads=num_heads,
        latent_dim=latent_dim,
        left_batch_size=left_batch_size,
        right_batch_size=right_batch_size,
    )
    backward = _pairwise_distance_matrix(
        agent,
        right,
        left,
        num_heads=num_heads,
        latent_dim=latent_dim,
        left_batch_size=right_batch_size,
        right_batch_size=left_batch_size,
    )
    return torch.maximum(forward, backward.transpose(0, 1))


def _dedupe_state_indices(state_indices: list[int] | np.ndarray) -> list[int]:
    seen: set[int] = set()
    ordered: list[int] = []
    for state_idx in state_indices:
        state_idx = int(state_idx)
        if state_idx in seen:
            continue
        seen.add(state_idx)
        ordered.append(state_idx)
    return ordered


def _select_support_indices(member_indices: list[int], limit: int) -> list[int]:
    member_indices = _dedupe_state_indices(member_indices)
    if len(member_indices) <= limit:
        return member_indices

    selected: list[int] = []
    seen: set[int] = set()
    for offset in np.linspace(0, len(member_indices) - 1, num=limit, dtype=int).tolist():
        state_idx = int(member_indices[offset])
        if state_idx in seen:
            continue
        seen.add(state_idx)
        selected.append(state_idx)
    return selected


def _flatten_cluster_prototype_bank(
    cluster_prototype_state_indices: list[list[int]],
) -> tuple[list[int], np.ndarray]:
    prototype_state_indices: list[int] = []
    prototype_cluster_ids: list[int] = []
    for cluster_id, state_indices in enumerate(cluster_prototype_state_indices):
        unique_indices = _dedupe_state_indices(state_indices)
        if not unique_indices:
            raise ValueError(f"Cluster {cluster_id} has no prototype states.")
        prototype_state_indices.extend(unique_indices)
        prototype_cluster_ids.extend([int(cluster_id)] * len(unique_indices))
    return prototype_state_indices, np.asarray(prototype_cluster_ids, dtype=np.int32)


def _reduce_prototype_distances_to_clusters(
    prototype_distance_matrix: torch.Tensor,
    prototype_cluster_ids: np.ndarray,
    *,
    num_clusters: int,
) -> torch.Tensor:
    cluster_distances = torch.full(
        (prototype_distance_matrix.shape[0], num_clusters),
        float("inf"),
        dtype=prototype_distance_matrix.dtype,
    )
    for prototype_offset, cluster_id in enumerate(prototype_cluster_ids.tolist()):
        cluster_distances[:, cluster_id] = torch.minimum(
            cluster_distances[:, cluster_id],
            prototype_distance_matrix[:, prototype_offset],
        )
    return cluster_distances


@torch.inference_mode()
def _nearest_prototype_cluster_idx_and_dist(
    agent,
    query_nhd: torch.Tensor | np.ndarray,
    cluster_prototype_state_indices: list[list[int]],
    state_latents_nhd: torch.Tensor,
    *,
    num_heads: int,
    latent_dim: int,
    block_size: int = 512,
) -> tuple[int, float]:
    prototype_state_indices, prototype_cluster_ids = _flatten_cluster_prototype_bank(
        cluster_prototype_state_indices
    )
    prototype_distance = _symmetric_pairwise_distance_matrix(
        agent,
        _ensure_nhd(query_nhd, num_heads, latent_dim),
        state_latents_nhd[prototype_state_indices],
        num_heads=num_heads,
        latent_dim=latent_dim,
        left_batch_size=1,
        right_batch_size=min(block_size, max(1, len(prototype_state_indices))),
    )
    cluster_distance = _reduce_prototype_distances_to_clusters(
        prototype_distance,
        prototype_cluster_ids,
        num_clusters=len(cluster_prototype_state_indices),
    ).squeeze(0)
    best_cluster = int(torch.argmin(cluster_distance).item())
    return best_cluster, float(cluster_distance[best_cluster].item())


def _flatten_latents_for_te(state_latents_nhd: torch.Tensor) -> np.ndarray:
    return state_latents_nhd.detach().cpu().reshape(state_latents_nhd.shape[0], -1).numpy()


@torch.inference_mode()
def _collect_progress_states(
    agent,
    state_latents_nhd: torch.Tensor,
    *,
    trajectory_ranges: list[tuple[int, int]],
    te_step_horizon: int,
    te_distance_threshold: float,
    te_threshold: float,
    num_heads: int,
    latent_dim: int,
    graph_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    flat_latents = _flatten_latents_for_te(state_latents_nhd)
    num_states = int(state_latents_nhd.shape[0])
    te_mask = np.ones(num_states, dtype=bool)
    te_scores = np.full(num_states, np.nan, dtype=np.float32)
    kept_indices: list[int] = []
    evaluated = 0

    for traj_start, traj_end in tqdm(trajectory_ranges, desc="TE filtering"):
        traj_nhd = state_latents_nhd[traj_start:traj_end]
        traj_flat = flat_latents[traj_start:traj_end]
        traj_len = int(traj_end - traj_start)

        if traj_len <= 0:
            continue
        
        clamped_te_step_horizon = max(1, min(traj_len - 2, te_step_horizon))

        local_mask = np.ones(traj_len, dtype=bool)
        for local_idx in range(max(0, traj_len - clamped_te_step_horizon)):
            obs_t = traj_flat[local_idx]
            obs_t_plus_step = traj_flat[local_idx + clamped_te_step_horizon]

            future_distances = _pairwise_distance_matrix(
                agent,
                traj_nhd[local_idx : local_idx + 1],
                traj_nhd[local_idx + 1 :],
                num_heads=num_heads,
                latent_dim=latent_dim,
                left_batch_size=1,
                right_batch_size=min(graph_batch_size, max(1, traj_len - local_idx - 1)),
            ).squeeze(0).numpy()
            idxs_above = np.where(future_distances >= clamped_te_step_horizon * te_distance_threshold)[0]
            future_idx = local_idx + 1 + int(idxs_above[0]) if len(idxs_above) > 0 else traj_len - 1
            obs_t_plus_distance = traj_flat[future_idx]

            vector_step = obs_t_plus_step - obs_t
            vector_distance = obs_t_plus_distance - obs_t
            vector_step /= np.linalg.norm(vector_step) + 1e-10
            vector_distance /= np.linalg.norm(vector_distance) + 1e-10

            cosine_similarity = float(np.dot(vector_step, vector_distance))
            te_scores[traj_start + local_idx] = cosine_similarity
            local_mask[local_idx] = cosine_similarity >= te_threshold
            evaluated += 1

        traj_kept = np.arange(traj_start, traj_end)[local_mask]
        te_mask[traj_start:traj_end] = local_mask
        kept_indices.extend(int(idx) for idx in traj_kept)

    if not kept_indices:
        raise ValueError("No high-progress states survived TE filtering. Lower TE_THRESHOLD.")

    valid_scores = te_scores[np.isfinite(te_scores)]
    summary = {
        "enabled": True,
        "kept_count": int(len(kept_indices)),
        "kept_ratio": float(len(kept_indices) / max(1, num_states)),
        "evaluated_count": int(evaluated),
        "te_step_horizon": int(te_step_horizon),
        "te_distance_threshold": float(te_distance_threshold),
        "te_threshold": float(te_threshold),
        "score_summary": None
        if valid_scores.size == 0
        else {
            "min": float(valid_scores.min()),
            "p25": float(np.percentile(valid_scores, 25)),
            "p50": float(np.percentile(valid_scores, 50)),
            "p75": float(np.percentile(valid_scores, 75)),
            "max": float(valid_scores.max()),
        },
    }
    return np.asarray(sorted(kept_indices), dtype=np.int64), te_mask, te_scores, summary


def _skip_te_filtering(
    num_states: int,
    *,
    te_step_horizon: int,
    te_distance_threshold: float,
    te_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    kept_indices = np.arange(num_states, dtype=np.int64)
    te_mask = np.ones(num_states, dtype=bool)
    te_scores = np.full(num_states, np.nan, dtype=np.float32)
    summary = {
        "enabled": False,
        "kept_count": int(num_states),
        "kept_ratio": float(num_states / max(1, num_states)),
        "evaluated_count": 0,
        "te_step_horizon": int(te_step_horizon),
        "te_distance_threshold": float(te_distance_threshold),
        "te_threshold": float(te_threshold),
        "score_summary": None,
        "note": "TE filtering disabled; all states are used as clustering seeds.",
    }
    return kept_indices, te_mask, te_scores, summary


@torch.inference_mode()
def _td_aware_cluster_filtered_states(
    agent,
    state_latents_nhd: torch.Tensor,
    kept_indices: np.ndarray,
    *,
    num_heads: int,
    latent_dim: int,
    h_cluster: float,
    prototype_block: int,
    max_assignment_prototypes: int,
) -> list[PrototypeCluster]:
    kept_indices = np.asarray(kept_indices, dtype=np.int64)
    if kept_indices.size == 0:
        raise ValueError("kept_indices must be non-empty.")

    first_idx = int(kept_indices[0])
    clusters = [
        PrototypeCluster(
            cluster_id=0,
            node_id="subgoal_0",
            key_member_indices=[first_idx],
            assignment_prototype_state_indices=[first_idx],
        )
    ]
    prototype_update_threshold = max(float(h_cluster) * 0.5, 1e-6)

    for offset in tqdm(range(1, kept_indices.size), desc="TD-aware prototype clustering"):
        state_idx = int(kept_indices[offset])
        nearest_cluster, nearest_distance = _nearest_prototype_cluster_idx_and_dist(
            agent,
            state_latents_nhd[state_idx],
            [cluster.assignment_prototype_state_indices for cluster in clusters],
            state_latents_nhd,
            num_heads=num_heads,
            latent_dim=latent_dim,
            block_size=prototype_block,
        )

        if nearest_distance > h_cluster:
            cluster_id = len(clusters)
            clusters.append(
                PrototypeCluster(
                    cluster_id=cluster_id,
                    node_id=f"subgoal_{cluster_id}",
                    key_member_indices=[state_idx],
                    assignment_prototype_state_indices=[state_idx],
                )
            )
            continue

        cluster = clusters[nearest_cluster]
        cluster.key_member_indices.append(state_idx)
        if (
            state_idx not in cluster.assignment_prototype_state_indices
            and len(cluster.assignment_prototype_state_indices) < int(max_assignment_prototypes)
            and nearest_distance >= prototype_update_threshold
        ):
            cluster.assignment_prototype_state_indices.append(state_idx)

    return clusters


@torch.inference_mode()
def _assign_all_states_to_clusters(
    agent,
    state_latents_nhd: torch.Tensor,
    cluster_prototype_state_indices: list[list[int]],
    *,
    num_heads: int,
    latent_dim: int,
    graph_batch_size: int,
    prototype_block: int,
) -> tuple[np.ndarray, np.ndarray]:
    prototype_state_indices, prototype_cluster_ids = _flatten_cluster_prototype_bank(
        cluster_prototype_state_indices
    )
    assignments = np.empty(state_latents_nhd.shape[0], dtype=np.int32)
    min_distances = np.empty(state_latents_nhd.shape[0], dtype=np.float32)
    for start in tqdm(range(0, state_latents_nhd.shape[0], graph_batch_size), desc="Assigning states to key nodes"):
        end = min(start + graph_batch_size, state_latents_nhd.shape[0])
        prototype_distance = _symmetric_pairwise_distance_matrix(
            agent,
            state_latents_nhd[start:end],
            state_latents_nhd[prototype_state_indices],
            num_heads=num_heads,
            latent_dim=latent_dim,
            left_batch_size=min(graph_batch_size, end - start),
            right_batch_size=min(prototype_block, max(1, len(prototype_state_indices))),
        )
        cluster_distance = _reduce_prototype_distances_to_clusters(
            prototype_distance,
            prototype_cluster_ids,
            num_clusters=len(cluster_prototype_state_indices),
        )
        best_dist, best_idx = cluster_distance.min(dim=1)
        assignments[start:end] = best_idx.numpy().astype(np.int32)
        min_distances[start:end] = best_dist.numpy().astype(np.float32)
    return assignments, min_distances


def _find_node_budget_threshold(
    evaluate: Callable[[float], tuple[int, Any]],
    *,
    initial_threshold: float,
    max_clusters: int,
    max_threshold: float = 2.0,
    expansion_factor: float = 1.25,
    binary_search_steps: int = 6,
) -> tuple[float, Any, list[dict[str, float | int]]]:
    if max_clusters <= 0:
        raise ValueError(f"max_clusters must be > 0, got {max_clusters}.")
    if initial_threshold <= 0.0:
        raise ValueError(f"initial_threshold must be > 0, got {initial_threshold}.")

    trace: list[dict[str, float | int]] = []

    def run(threshold: float) -> tuple[int, Any]:
        count, payload = evaluate(float(threshold))
        trace.append({"h_cluster": float(threshold), "cluster_count": int(count)})
        return int(count), payload

    initial_count, initial_payload = run(initial_threshold)
    if initial_count <= max_clusters:
        return float(initial_threshold), initial_payload, trace

    low = float(initial_threshold)
    high = float(initial_threshold)
    best_payload: Any = None
    while high < float(max_threshold):
        high = min(float(max_threshold), high * float(expansion_factor))
        high_count, high_payload = run(high)
        if high_count <= max_clusters:
            best_payload = high_payload
            break
        low = high

    if best_payload is None:
        raise RuntimeError(
            f"Could not satisfy max_clusters={max_clusters} by H_CLUSTER={max_threshold}. "
            f"Last observed cluster_count={trace[-1]['cluster_count']}."
        )

    for _ in range(max(0, int(binary_search_steps))):
        midpoint = 0.5 * (low + high)
        midpoint_count, midpoint_payload = run(midpoint)
        if midpoint_count <= max_clusters:
            high = midpoint
            best_payload = midpoint_payload
        else:
            low = midpoint

    return float(high), best_payload, trace


@torch.inference_mode()
def _select_cluster_state_prototypes(
    agent,
    member_indices: list[int],
    candidate_indices: list[int],
    state_latents_nhd: torch.Tensor,
    state_index: list[dict[str, Any]],
    *,
    num_heads: int,
    latent_dim: int,
    topk: int,
    graph_batch_size: int,
    support_sample_size: int,
) -> list[dict[str, Any]]:
    candidate_indices = _dedupe_state_indices(candidate_indices)
    member_indices = _dedupe_state_indices(member_indices)
    topk = min(int(topk), len(candidate_indices))
    if topk <= 0 or not member_indices:
        return []

    support_indices = _select_support_indices(member_indices, int(support_sample_size))
    candidate_to_support = _pairwise_distance_matrix(
        agent,
        state_latents_nhd[candidate_indices],
        state_latents_nhd[support_indices],
        num_heads=num_heads,
        latent_dim=latent_dim,
        left_batch_size=min(graph_batch_size, max(1, len(candidate_indices))),
        right_batch_size=min(graph_batch_size, max(1, len(support_indices))),
    )
    mean_support_distance = candidate_to_support.mean(dim=1)
    first_position = int(torch.argmin(mean_support_distance).item())
    selected_positions = [first_position]
    selected_roles = ["central"]
    selected_position_set = {first_position}
    nearest_support_distance = candidate_to_support[first_position].clone()

    while len(selected_positions) < topk and len(selected_positions) < len(candidate_indices):
        best_position = None
        best_coverage_score = float("inf")
        for candidate_position in range(len(candidate_indices)):
            if candidate_position in selected_position_set:
                continue
            candidate_coverage = torch.minimum(
                nearest_support_distance,
                candidate_to_support[candidate_position],
            )
            candidate_score = float(candidate_coverage.mean().item())
            if candidate_score < best_coverage_score:
                best_coverage_score = candidate_score
                best_position = candidate_position
        if best_position is None:
            break
        selected_positions.append(best_position)
        selected_roles.append("coverage")
        selected_position_set.add(best_position)
        nearest_support_distance = torch.minimum(
            nearest_support_distance,
            candidate_to_support[best_position],
        )

    out: list[dict[str, Any]] = []
    for selection_rank, (selection_role, candidate_position) in enumerate(
        zip(selected_roles, selected_positions),
        start=1,
    ):
        state_idx = int(candidate_indices[candidate_position])
        support_distance = float(mean_support_distance[candidate_position].item())
        meta = state_index[int(state_idx)]
        out.append(
            {
                "cluster_support_distance": support_distance,
                "distance": support_distance,
                "state_latent_index": int(state_idx),
                "prototype_rank": int(selection_rank),
                "selection_role": selection_role,
                "dialogue_id": meta["dialogue_id"],
                "t": int(meta["t"]),
                "bucket": meta["bucket"],
                "text": meta["text"],
                "label": dict(meta["label"]),
            }
        )
    return out


@torch.inference_mode()
def _mean_cluster_pair_distance(
    agent,
    src_member_indices: list[int],
    tgt_member_indices: list[int],
    state_latents_nhd: torch.Tensor,
    *,
    num_heads: int,
    latent_dim: int,
    block_size: int,
) -> float:
    total = 0.0
    count = 0
    for si in range(0, len(src_member_indices), block_size):
        src_idx_block = src_member_indices[si : si + block_size]
        src_lat_block = state_latents_nhd[src_idx_block]
        for tj in range(0, len(tgt_member_indices), block_size):
            tgt_idx_block = tgt_member_indices[tj : tj + block_size]
            tgt_lat_block = state_latents_nhd[tgt_idx_block]
            dist = _pairwise_distance_matrix(
                agent,
                src_lat_block,
                tgt_lat_block,
                num_heads=num_heads,
                latent_dim=latent_dim,
                left_batch_size=min(block_size, len(src_idx_block)),
                right_batch_size=min(block_size, len(tgt_idx_block)),
            )
            total += float(dist.sum().item())
            count += int(dist.numel())
    return total / max(1, count)


@torch.inference_mode()
def _mean_cluster_to_goal_distance(
    agent,
    src_member_indices: list[int],
    goal_latent_nhd: torch.Tensor,
    state_latents_nhd: torch.Tensor,
    *,
    num_heads: int,
    latent_dim: int,
    block_size: int,
) -> float:
    total = 0.0
    count = 0
    goal_latent_nhd = _ensure_nhd(goal_latent_nhd, num_heads, latent_dim)
    for si in range(0, len(src_member_indices), block_size):
        src_idx_block = src_member_indices[si : si + block_size]
        src_lat_block = state_latents_nhd[src_idx_block]
        dist = _pairwise_distance_matrix(
            agent,
            src_lat_block,
            goal_latent_nhd,
            num_heads=num_heads,
            latent_dim=latent_dim,
            left_batch_size=min(block_size, len(src_idx_block)),
            right_batch_size=1,
        )
        total += float(dist.sum().item())
        count += int(dist.numel())
    return total / max(1, count)


def _summarize_cluster_temporal_profile(
    member_indices: list[int],
    state_index: list[dict[str, Any]],
) -> dict[str, Any]:
    if not member_indices:
        return {
            "member_t_min": -1,
            "member_t_max": -1,
            "dominant_t": -1,
            "t_histogram": {},
            "member_start_state_count": 0,
            "start_state_fraction": 0.0,
            "non_start_state_count": 0,
            "is_pure_start_singleton": False,
        }

    t_hist = Counter(int(state_index[int(idx)]["t"]) for idx in member_indices)
    member_count = int(len(member_indices))
    start_state_count = int(t_hist.get(0, 0))
    dominant_t = int(t_hist.most_common(1)[0][0])
    return {
        "member_t_min": int(min(t_hist)),
        "member_t_max": int(max(t_hist)),
        "dominant_t": dominant_t,
        "t_histogram": {int(t): int(count) for t, count in sorted(t_hist.items())},
        "member_start_state_count": start_state_count,
        "start_state_fraction": float(start_state_count / max(1, member_count)),
        "non_start_state_count": int(member_count - start_state_count),
        "is_pure_start_singleton": bool(member_count == 1 and start_state_count == 1),
    }


def _is_pure_start_singleton(node_meta: dict[str, Any] | None) -> bool:
    return bool((node_meta or {}).get("is_pure_start_singleton", False))


def _build_graph_from_adjacency(
    adj: np.ndarray,
    node_ids: list[str],
    node_sizes: np.ndarray,
    edge_meta: dict[tuple[str, str], dict[str, Any]] | None = None,
) -> nx.DiGraph:
    graph = nx.DiGraph()
    for i, node_id in enumerate(node_ids):
        graph.add_node(node_id, size=int(node_sizes[i]), node_type="subgoal")
    rows, cols = np.where(adj > 0)
    for i, j in zip(rows.tolist(), cols.tolist()):
        attrs: dict[str, Any] = {}
        if edge_meta is not None and (node_ids[i], node_ids[j]) in edge_meta:
            attrs.update(edge_meta[(node_ids[i], node_ids[j])])
        graph.add_edge(node_ids[i], node_ids[j], **attrs)
    return graph


def _add_start_node_to_graph(
    graph: nx.DiGraph,
    *,
    start_node_size: int,
    start_edge_meta: dict[tuple[str, str], dict[str, Any]],
) -> nx.DiGraph:
    augmented = graph.copy()
    augmented.add_node(
        START_NODE_ID,
        size=int(start_node_size),
        node_type="start",
        start_state_count=int(start_node_size),
    )
    for edge_key, edge_attrs in start_edge_meta.items():
        augmented.add_edge(edge_key[0], edge_key[1], **edge_attrs)
    return augmented


def _mark_start_clusters(
    graph: nx.DiGraph,
    start_cluster_counts: dict[int, int],
) -> nx.DiGraph:
    augmented = graph.copy()
    for cluster_id, start_count in start_cluster_counts.items():
        node_id = f"subgoal_{cluster_id}"
        if node_id not in augmented.nodes:
            continue
        augmented.nodes[node_id]["node_type"] = "start_subgoal"
        augmented.nodes[node_id]["start_state_count"] = int(start_count)
    return augmented


def _goal_overlay_positions(pos: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not pos:
        return {
            "goal_pos": np.array([0.55, 0.95], dtype=np.float32),
        }

    coords = np.asarray([np.asarray(pos[node_id], dtype=np.float32) for node_id in pos], dtype=np.float32)
    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    x_span = max(float(xmax - xmin), 1.0)
    y_span = max(float(ymax - ymin), 1.0)
    x_center = 0.5 * (float(xmin) + float(xmax))
    y_goal = float(ymax) + 0.22 * y_span
    return {
        "goal_pos": np.array([x_center, y_goal], dtype=np.float32),
    }


def overlay_goal_nodes(ax, pos: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    goal_pos = _goal_overlay_positions(pos)
    goal_node_ids = ["goal_pos"]
    goal_xy = np.asarray([goal_pos[node_id] for node_id in goal_node_ids], dtype=np.float32)
    ax.scatter(
        goal_xy[:, 0],
        goal_xy[:, 1],
        s=540,
        c=[POSITIVE_GOAL_COLOR],
        edgecolors="black",
        linewidths=1.0,
        zorder=5,
    )
    for node_id, label in [("goal_pos", "pos")]:
        x, y = goal_pos[node_id]
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
            zorder=6,
        )
    ax.margins(x=0.12, y=0.20)
    return goal_pos


def draw_goal_edges(
    ax,
    pos: dict[str, np.ndarray],
    goal_edge_meta: dict[tuple[str, str], dict[str, Any]] | None,
    *,
    edge_style: str = "solid",
    edge_color: str = "0.35",
    draw_labels: bool = True,
) -> None:
    if not goal_edge_meta:
        return

    combined_pos = {node_id: np.asarray(coord, dtype=np.float32) for node_id, coord in pos.items()}
    overlay_pos = _goal_overlay_positions(pos)
    for edge_key in goal_edge_meta:
        for node_id in edge_key:
            if node_id not in combined_pos and node_id in overlay_pos:
                combined_pos[node_id] = overlay_pos[node_id]

    graph_goal = nx.DiGraph()
    for edge_key, edge_attrs in goal_edge_meta.items():
        if edge_key[0] not in combined_pos or edge_key[1] not in combined_pos:
            continue
        graph_goal.add_edge(edge_key[0], edge_key[1], **edge_attrs)
    if graph_goal.number_of_edges() == 0:
        return

    widths = []
    for edge in graph_goal.edges():
        weight = float(graph_goal.edges[edge].get("weight", 1.0))
        widths.append(1.2 + min(2.0, max(0.0, weight)))

    nx.draw_networkx_edges(
        graph_goal,
        combined_pos,
        edgelist=list(graph_goal.edges()),
        arrows=True,
        arrowstyle="-|>",
        arrowsize=14,
        width=widths,
        edge_color=edge_color,
        style=edge_style,
        alpha=0.8,
        connectionstyle="arc3,rad=0.04",
        ax=ax,
    )

    if draw_labels and graph_goal.number_of_edges() <= 40:
        edge_labels = {}
        for edge in graph_goal.edges():
            label = str(graph_goal.edges[edge].get("label", ""))
            if label:
                edge_labels[edge] = label
        if edge_labels:
            nx.draw_networkx_edge_labels(
                graph_goal,
                combined_pos,
                edge_labels=edge_labels,
                font_size=7,
                rotate=False,
                label_pos=0.65,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.15},
                ax=ax,
            )


def draw_graph(
    ax,
    graph: nx.DiGraph,
    pos: dict[str, np.ndarray],
    subgoal_nodes_subset: dict[int, dict[str, Any]],
    title: str,
    *,
    edge_style: str = "solid",
    edge_color: str = "0.35",
    goal_edge_meta: dict[tuple[str, str], dict[str, Any]] | None = None,
    goal_node_labels: dict[str, str] | None = None,
    overlay_goal_markers: bool = True,
    draw_labels: bool = True,
    edge_styles_by_type: dict[str, dict[str, Any]] | None = None,
) -> None:
    ordered_nodes = list(graph.nodes())
    goal_node_labels = goal_node_labels or {}
    node_colors = []
    node_sizes = []
    for node_id in ordered_nodes:
        node_data = graph.nodes[node_id]
        node_type = str(node_data.get("node_type", "subgoal"))
        goal_label = str(goal_node_labels.get(node_id, node_data.get("goal_label", ""))).strip()
        if goal_label:
            node_colors.append(_goal_label_to_color(goal_label))
        elif node_type in {"start", "start_subgoal"}:
            node_colors.append(START_NODE_COLOR)
        else:
            node_colors.append(INTERMEDIATE_SUBGOAL_COLOR)
        node_sizes.append(380 + 28 * math.sqrt(max(1, int(node_data["size"]))))

    node_labels: dict[str, str] = {}
    if draw_labels:
        for node_id in ordered_nodes:
            node_data = graph.nodes[node_id]
            node_type = str(node_data.get("node_type", "subgoal"))
            goal_label = str(goal_node_labels.get(node_id, node_data.get("goal_label", ""))).strip()
            if node_type == "start":
                node_labels[node_id] = "start\ns_0"
                continue
            if node_type == "goal":
                goal_text = goal_label if goal_label else node_id
                node_labels[node_id] = goal_text
                continue
            cluster_id = int(node_id.split("_")[-1])
            if node_type == "start_subgoal":
                start_count = int(
                    node_data.get(
                        "start_state_count",
                        subgoal_nodes_subset[cluster_id].get("start_state_count", 0),
                    )
                )
                prefix = f"start {goal_label} " if goal_label else "start "
                node_labels[node_id] = (
                    f"{prefix}sg_{cluster_id}\n"
                    f"(n={subgoal_nodes_subset[cluster_id]['size']}, s0={start_count})"
                )
            else:
                prefix = f"{goal_label} " if goal_label else ""
                node_labels[node_id] = f"{prefix}sg_{cluster_id}\n(n={subgoal_nodes_subset[cluster_id]['size']})"

    nx.draw_networkx_nodes(graph, pos, node_color=node_colors, node_size=node_sizes, alpha=0.95, ax=ax)
    if graph.number_of_edges() > 0:
        if edge_styles_by_type:
            drawn_edges: set[tuple[str, str]] = set()
            for edge_type, style_kwargs in edge_styles_by_type.items():
                edge_list = [
                    (str(src), str(tgt))
                    for src, tgt in graph.edges()
                    if str(graph.edges[(src, tgt)].get("edge_type", "")) == str(edge_type)
                ]
                if not edge_list:
                    continue
                widths = []
                for edge in edge_list:
                    weight = float(graph.edges[edge].get("weight", 1.0))
                    widths.append(1.2 + min(2.0, max(0.0, weight)))
                nx.draw_networkx_edges(
                    graph,
                    pos,
                    edgelist=edge_list,
                    arrows=True,
                    arrowstyle="-|>",
                    arrowsize=14,
                    width=widths,
                    edge_color=str(style_kwargs.get("edge_color", edge_color)),
                    style=str(style_kwargs.get("edge_style", edge_style)),
                    alpha=float(style_kwargs.get("alpha", 0.8)),
                    connectionstyle=str(style_kwargs.get("connectionstyle", "arc3,rad=0.08")),
                    ax=ax,
                )
                drawn_edges.update(edge_list)
            remaining_edges = [edge for edge in graph.edges() if edge not in drawn_edges]
            if remaining_edges:
                widths = []
                for edge in remaining_edges:
                    weight = float(graph.edges[edge].get("weight", 1.0))
                    widths.append(1.2 + min(2.0, max(0.0, weight)))
                nx.draw_networkx_edges(
                    graph,
                    pos,
                    edgelist=remaining_edges,
                    arrows=True,
                    arrowstyle="-|>",
                    arrowsize=14,
                    width=widths,
                    edge_color=edge_color,
                    style=edge_style,
                    alpha=0.8,
                    connectionstyle="arc3,rad=0.08",
                    ax=ax,
                )
        else:
            widths = []
            for edge in graph.edges():
                weight = float(graph.edges[edge].get("weight", 1.0))
                widths.append(1.2 + min(2.0, max(0.0, weight)))
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=list(graph.edges()),
                arrows=True,
                arrowstyle="-|>",
                arrowsize=14,
                width=widths,
                edge_color=edge_color,
                style=edge_style,
                alpha=0.8,
                connectionstyle="arc3,rad=0.08",
                ax=ax,
            )
    draw_goal_edges(
        ax,
        {node_id: pos[node_id] for node_id in ordered_nodes},
        goal_edge_meta,
        edge_style=edge_style,
        edge_color=edge_color,
        draw_labels=draw_labels,
    )
    nx.draw_networkx_labels(graph, pos, labels=node_labels, font_size=8, font_weight="bold", ax=ax)
    if overlay_goal_markers:
        overlay_goal_nodes(ax, {node_id: pos[node_id] for node_id in ordered_nodes})
    ax.set_title(title)
    ax.axis("off")


@torch.inference_mode()
def _compute_cluster_prototype_distance_matrix(
    agent,
    cluster_prototype_state_indices: list[list[int]],
    state_latents_nhd: torch.Tensor,
    *,
    num_heads: int,
    latent_dim: int,
    graph_batch_size: int,
    prototype_block: int,
    distance_topk: int,
) -> np.ndarray:
    prototype_state_indices, prototype_cluster_ids = _flatten_cluster_prototype_bank(
        [state_indices[: max(1, int(distance_topk))] for state_indices in cluster_prototype_state_indices]
    )
    prototype_distances = _pairwise_distance_matrix(
        agent,
        state_latents_nhd[prototype_state_indices],
        state_latents_nhd[prototype_state_indices],
        num_heads=num_heads,
        latent_dim=latent_dim,
        left_batch_size=min(graph_batch_size, max(1, len(prototype_state_indices))),
        right_batch_size=min(prototype_block, max(1, len(prototype_state_indices))),
    )
    num_clusters = len(cluster_prototype_state_indices)
    # Nearest prototype of every target cluster, for each source prototype.
    per_target = _reduce_prototype_distances_to_clusters(
        prototype_distances, prototype_cluster_ids, num_clusters=num_clusters
    )
    # A cluster contributes at most `distance_topk` prototypes, so the mean of the k = min(distance_topk, n)
    # smallest per-source minima is the mean over all of the source cluster's prototypes.
    cluster_ids = torch.as_tensor(prototype_cluster_ids, dtype=torch.long)
    sums = torch.zeros((num_clusters, num_clusters), dtype=per_target.dtype).index_add_(0, cluster_ids, per_target)
    counts = torch.bincount(cluster_ids, minlength=num_clusters).to(per_target.dtype)
    cluster_distance_matrix = (sums / counts[:, None]).numpy().astype(np.float32)
    np.fill_diagonal(cluster_distance_matrix, np.inf)
    return cluster_distance_matrix


def _build_distance_cutoff_graph(
    pdist_matrix: np.ndarray,
    node_ids: list[str],
    node_sizes: np.ndarray,
    *,
    cutoff: float,
    skip_target_node_ids: set[str] | None = None,
) -> tuple[nx.DiGraph, np.ndarray, dict[tuple[str, str], dict[str, Any]]]:
    adjacency = np.zeros((len(node_ids), len(node_ids)), dtype=np.uint8)
    edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    graph = nx.DiGraph()
    skip_target_node_ids = set() if skip_target_node_ids is None else {str(node_id) for node_id in skip_target_node_ids}
    for node_id, node_size in zip(node_ids, node_sizes.tolist()):
        graph.add_node(node_id, size=int(node_size), node_type="subgoal")

    for row_idx in range(len(node_ids)):
        for col_idx in np.where(pdist_matrix[row_idx] <= cutoff)[0].tolist():
            if row_idx == col_idx:
                continue
            tgt = node_ids[col_idx]
            if tgt in skip_target_node_ids:
                continue
            adjacency[row_idx, col_idx] = 1
            src = node_ids[row_idx]
            distance = float(pdist_matrix[row_idx, col_idx])
            edge_attrs = {
                "weight": distance,
                "distance": distance,
                "edge_type": "distance",
                "stitched": False,
                "label": f"{distance:.2f}",
            }
            graph.add_edge(src, tgt, **edge_attrs)
            edge_meta[(src, tgt)] = edge_attrs
    return graph, adjacency, edge_meta


def _filter_edge_meta_by_node_ids(
    edge_meta: dict[tuple[str, str], dict[str, Any]],
    node_ids: list[str],
) -> dict[tuple[str, str], dict[str, Any]]:
    allowed = set(node_ids)
    return {
        (str(src), str(tgt)): dict(attrs)
        for (src, tgt), attrs in edge_meta.items()
        if str(src) in allowed and str(tgt) in allowed
    }


def _attach_pure_start_singletons(
    graph: nx.DiGraph,
    pdist_matrix: np.ndarray,
    node_ids: list[str],
    edge_meta: dict[tuple[str, str], dict[str, Any]],
    node_meta_by_id: dict[str, dict[str, Any]],
) -> tuple[nx.DiGraph, np.ndarray, dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    augmented_graph = graph.copy()
    augmented_edge_meta = dict(edge_meta)
    attachment_records: list[dict[str, Any]] = []
    node_id_to_pos = {str(node_id): idx for idx, node_id in enumerate(node_ids)}
    singleton_node_ids = [
        str(node_id)
        for node_id in node_ids
        if _is_pure_start_singleton(node_meta_by_id.get(str(node_id)))
    ]

    for node_id in singleton_node_ids:
        if augmented_graph.out_degree(node_id) > 0:
            continue
        src_meta = node_meta_by_id.get(node_id, {})
        src_dominant_t = int(src_meta.get("dominant_t", 0))
        row = pdist_matrix[node_id_to_pos[node_id]]
        preferred_candidates: list[tuple[float, str]] = []
        fallback_candidates: list[tuple[float, str]] = []
        for tgt_idx, distance in enumerate(row.tolist()):
            tgt_node_id = str(node_ids[tgt_idx])
            if tgt_node_id == node_id or not math.isfinite(float(distance)):
                continue
            tgt_meta = node_meta_by_id.get(tgt_node_id, {})
            if _is_pure_start_singleton(tgt_meta):
                continue
            distance = float(distance)
            fallback_candidates.append((distance, tgt_node_id))
            if float(tgt_meta.get("start_state_fraction", 0.0)) >= 0.95:
                continue
            if int(tgt_meta.get("member_t_max", -1)) <= src_dominant_t:
                continue
            preferred_candidates.append((distance, tgt_node_id))
        if not fallback_candidates:
            continue
        attach_distance, attach_target = min(
            preferred_candidates or fallback_candidates,
            key=lambda item: item[0],
        )
        edge_attrs = {
            "weight": float(attach_distance),
            "distance": float(attach_distance),
            "edge_type": "pure_start_singleton_attach",
            "stitched": True,
            "label": f"{float(attach_distance):.2f}",
        }
        augmented_graph.add_edge(node_id, attach_target, **edge_attrs)
        augmented_edge_meta[(node_id, attach_target)] = edge_attrs
        attachment_records.append(
            {
                "source": node_id,
                "target": attach_target,
                "distance": float(attach_distance),
                "edge_type": "pure_start_singleton_attach",
            }
        )
    augmented_adj = nx.to_numpy_array(augmented_graph, nodelist=node_ids, dtype=np.uint8)
    return augmented_graph, augmented_adj.astype(np.uint8), augmented_edge_meta, attachment_records


def _connect_strongly_connected_components(
    graph: nx.DiGraph,
    pdist_matrix: np.ndarray,
    node_ids: list[str],
    edge_meta: dict[tuple[str, str], dict[str, Any]],
) -> tuple[nx.DiGraph, np.ndarray, dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    stitched_graph = graph.copy()
    stitched_adj = nx.to_numpy_array(stitched_graph, nodelist=node_ids, dtype=np.uint8)
    stitched_meta = dict(edge_meta)
    stitch_records: list[dict[str, Any]] = []

    components = [sorted(component) for component in nx.strongly_connected_components(stitched_graph)]
    if len(components) <= 1:
        return stitched_graph, stitched_adj.astype(np.uint8), stitched_meta, stitch_records

    component_groups = [set(component) for component in sorted(components, key=len, reverse=True)]
    node_id_to_pos = {node_id: idx for idx, node_id in enumerate(node_ids)}

    with tqdm(total=max(0, len(component_groups) - 1), desc="Stitching SCCs") as progress:
        while len(component_groups) > 1:
            main_nodes = sorted(component_groups[0], key=node_id_to_pos.__getitem__)
            best = None
            best_other_idx = None
            for other_idx in range(1, len(component_groups)):
                other_nodes = sorted(component_groups[other_idx], key=node_id_to_pos.__getitem__)
                main_pos = [node_id_to_pos[node_id] for node_id in main_nodes]
                other_pos = [node_id_to_pos[node_id] for node_id in other_nodes]
                dist_matrix = pdist_matrix[np.ix_(main_pos, other_pos)]
                min_flat = int(np.argmin(dist_matrix))
                min_idx = np.unravel_index(min_flat, dist_matrix.shape)
                candidate_dist = float(dist_matrix[min_idx])
                if best is None or candidate_dist < best[2]:
                    best = (main_nodes[min_idx[0]], other_nodes[min_idx[1]], candidate_dist)
                    best_other_idx = other_idx

            if best is None or best_other_idx is None:
                break

            main_node, other_node, distance = best
            for src, tgt in [(main_node, other_node), (other_node, main_node)]:
                edge_attrs = {
                    "weight": distance,
                    "distance": distance,
                    "edge_type": "stitch",
                    "stitched": True,
                    "label": f"{distance:.2f}",
                }
                stitched_graph.add_edge(src, tgt, **edge_attrs)
                stitched_meta[(src, tgt)] = edge_attrs
                stitched_adj[node_id_to_pos[src], node_id_to_pos[tgt]] = 1

            stitch_records.append(
                {
                    "source": main_node,
                    "target": other_node,
                    "distance": float(distance),
                }
            )
            component_groups[0].update(component_groups[best_other_idx])
            component_groups.pop(best_other_idx)
            progress.update(1)

    return stitched_graph, stitched_adj.astype(np.uint8), stitched_meta, stitch_records


def _finalize_planning_graph(
    planning_graph_raw: nx.DiGraph,
    planning_adj_raw: np.ndarray,
    planning_edge_meta_raw: dict[tuple[str, str], dict[str, Any]],
    planning_pdist: np.ndarray,
    planning_node_ids: list[str],
    *,
    node_meta_by_id: dict[str, dict[str, Any]],
    enable_scc_stitching: bool,
) -> tuple[nx.DiGraph, np.ndarray, dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    raw_scc_count = int(nx.number_strongly_connected_components(planning_graph_raw))
    pure_start_singleton_node_ids = [
        str(node_id)
        for node_id in planning_node_ids
        if _is_pure_start_singleton(node_meta_by_id.get(str(node_id)))
    ]
    core_node_ids = [str(node_id) for node_id in planning_node_ids if str(node_id) not in pure_start_singleton_node_ids]
    core_graph_raw = planning_graph_raw.subgraph(core_node_ids).copy()
    core_edge_meta_raw = _filter_edge_meta_by_node_ids(planning_edge_meta_raw, core_node_ids)

    if enable_scc_stitching and core_node_ids:
        core_node_id_to_pos = {str(node_id): idx for idx, node_id in enumerate(planning_node_ids)}
        core_positions = [core_node_id_to_pos[node_id] for node_id in core_node_ids]
        core_pdist = planning_pdist[np.ix_(core_positions, core_positions)]
        core_graph, _, core_edge_meta, planning_stitch_records = _connect_strongly_connected_components(
            core_graph_raw,
            core_pdist,
            core_node_ids,
            core_edge_meta_raw,
        )
    else:
        core_graph = core_graph_raw.copy()
        core_edge_meta = dict(core_edge_meta_raw)
        planning_stitch_records = []

    planning_graph = core_graph.copy()
    planning_edge_meta = dict(core_edge_meta)
    core_node_id_set = set(core_node_ids)
    for node_id in planning_node_ids:
        if node_id not in planning_graph:
            planning_graph.add_node(node_id, **dict(planning_graph_raw.nodes[node_id]))
    for (src, tgt), edge_attrs in planning_edge_meta_raw.items():
        if str(src) in pure_start_singleton_node_ids and str(tgt) in core_node_id_set:
            planning_graph.add_edge(str(src), str(tgt), **edge_attrs)
            planning_edge_meta[(str(src), str(tgt))] = dict(edge_attrs)
    (
        planning_graph,
        planning_adj_final,
        planning_edge_meta,
        singleton_attach_records,
    ) = _attach_pure_start_singletons(
        planning_graph,
        planning_pdist,
        planning_node_ids,
        planning_edge_meta,
        node_meta_by_id,
    )
    planning_stitch_records.extend(singleton_attach_records)

    summary = {
        "enabled": bool(enable_scc_stitching),
        "raw_scc_count": raw_scc_count,
        "final_scc_count": int(nx.number_strongly_connected_components(planning_graph)),
        "base_edges": int(planning_graph_raw.number_of_edges()),
        "final_edges": int(planning_graph.number_of_edges()),
        "stitches_added": int(len(planning_stitch_records)),
        "pure_start_singleton_count": int(len(pure_start_singleton_node_ids)),
        "pure_start_singleton_attachments": int(len(singleton_attach_records)),
        "note": None,
    }
    note_parts: list[str] = []
    if not enable_scc_stitching:
        note_parts.append("SCC stitching disabled on the non-singleton planning core.")
    if pure_start_singleton_node_ids:
        note_parts.append(
            f"Protected {len(pure_start_singleton_node_ids)} pure-start singleton nodes with outward-only attachments."
        )
    if note_parts:
        summary["note"] = " ".join(note_parts)
    return planning_graph, planning_adj_final, planning_edge_meta, planning_stitch_records, summary


@torch.inference_mode()
def _attach_goal_node_by_prototypes(
    agent,
    graph: nx.DiGraph,
    node_ids: list[str],
    node_prototype_state_indices: list[list[int]],
    state_latents_nhd: torch.Tensor,
    goal_node_id: str,
    goal_latents_nhd: torch.Tensor,
    *,
    num_heads: int,
    latent_dim: int,
    cutoff: float,
    prototype_block: int,
    distance_topk: int,
) -> tuple[nx.DiGraph, dict[tuple[str, str], dict[str, Any]], float]:
    goal_graph = graph.copy()
    goal_graph.add_node(goal_node_id, size=1, node_type="goal")

    distances_to_goal = np.full(len(node_ids), np.inf, dtype=np.float32)
    goal_latents_nhd = _ensure_nhd(goal_latents_nhd, num_heads, latent_dim)
    if goal_latents_nhd.shape[0] <= 0:
        raise ValueError(f"Goal node {goal_node_id} has no terminal-state exemplars.")
    for node_offset, prototype_state_indices in enumerate(node_prototype_state_indices):
        prototype_state_indices = _dedupe_state_indices(prototype_state_indices)
        if not prototype_state_indices:
            continue
        prototype_distances = _pairwise_distance_matrix(
            agent,
            state_latents_nhd[prototype_state_indices],
            goal_latents_nhd,
            num_heads=num_heads,
            latent_dim=latent_dim,
            left_batch_size=min(prototype_block, max(1, len(prototype_state_indices))),
            right_batch_size=min(prototype_block, max(1, int(goal_latents_nhd.shape[0]))),
        )
        prototype_to_goal = prototype_distances.min(dim=1).values
        topk = min(int(distance_topk), int(prototype_to_goal.numel()))
        distances_to_goal[node_offset] = float(
            torch.topk(prototype_to_goal, k=topk, largest=False).values.mean().item()
        )
    threshold = max(float(cutoff), float(np.min(distances_to_goal)) * 1.2)

    goal_edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    for idx, node_id in enumerate(node_ids):
        distance = float(distances_to_goal[idx])
        if distance >= threshold:
            continue
        forward_attrs = {
            "weight": distance,
            "distance": distance,
            "edge_type": "goal_attachment",
            "label": f"{distance:.2f}",
        }
        backward_attrs = dict(forward_attrs)
        goal_graph.add_edge(node_id, goal_node_id, **forward_attrs)
        goal_graph.add_edge(goal_node_id, node_id, **backward_attrs)
        goal_edge_meta[(node_id, goal_node_id)] = forward_attrs
        goal_edge_meta[(goal_node_id, node_id)] = backward_attrs
    return goal_graph, goal_edge_meta, float(threshold)


def _compute_shortest_paths_to_goal(
    graph: nx.DiGraph,
    goal_node_id: str,
) -> tuple[dict[str, list[str]], dict[str, float]]:
    reverse_graph = graph.reverse(copy=False)
    lengths, paths = nx.single_source_dijkstra(reverse_graph, source=goal_node_id, weight="weight")
    shortest_paths: dict[str, list[str]] = {}
    shortest_distances: dict[str, float] = {}
    for node_id, path in paths.items():
        if node_id == goal_node_id:
            continue
        shortest_paths[node_id] = list(reversed(path))
        shortest_distances[node_id] = float(lengths[node_id])
    return shortest_paths, shortest_distances


@torch.inference_mode()
def lookup_goal_shortest_path(
    agent,
    source_latent_nhd: torch.Tensor | np.ndarray,
    *,
    node_prototype_state_indices: list[list[int]],
    state_latents_nhd: torch.Tensor,
    node_ids: list[str],
    goal_node_id: str,
    shortest_paths_by_goal: dict[str, dict[str, list[str]]],
    shortest_dists_by_goal: dict[str, dict[str, float]],
    planning_cutoff: float,
    num_heads: int,
    latent_dim: int,
    prototype_block: int = 512,
    force_closest: bool = True,
    distance_topk: int = DEFAULT_PLANNING_PROTOTYPE_TOPK,
) -> dict[str, Any] | None:
    source_nhd = _ensure_nhd(source_latent_nhd, num_heads, latent_dim)
    start_distances = np.full(len(node_ids), np.inf, dtype=np.float32)
    for node_offset, prototype_state_indices in enumerate(node_prototype_state_indices):
        prototype_state_indices = _dedupe_state_indices(prototype_state_indices)
        if not prototype_state_indices:
            continue
        prototype_distances = _pairwise_distance_matrix(
            agent,
            source_nhd,
            state_latents_nhd[prototype_state_indices],
            num_heads=num_heads,
            latent_dim=latent_dim,
            left_batch_size=1,
            right_batch_size=min(prototype_block, max(1, len(prototype_state_indices))),
        ).squeeze(0)
        topk = min(int(distance_topk), int(prototype_distances.numel()))
        start_distances[node_offset] = float(
            torch.topk(prototype_distances, k=topk, largest=False).values.mean().item()
        )

    available_paths = shortest_paths_by_goal.get(goal_node_id, {})
    available_dists = shortest_dists_by_goal.get(goal_node_id, {})
    valid_indices = [
        idx
        for idx, node_id in enumerate(node_ids)
        if node_id in available_paths and start_distances[idx] <= planning_cutoff
    ]
    if not valid_indices:
        if not force_closest:
            return None
        candidate_indices = [idx for idx, node_id in enumerate(node_ids) if node_id in available_paths]
        if not candidate_indices:
            return None
        closest = min(candidate_indices, key=lambda idx: float(start_distances[idx]))
        valid_indices = [closest]

    best_idx = min(
        valid_indices,
        key=lambda idx: float(start_distances[idx]) + float(available_dists[node_ids[idx]]),
    )
    start_node_id = node_ids[best_idx]
    return {
        "goal_node_id": goal_node_id,
        "start_node_id": start_node_id,
        "attach_distance": float(start_distances[best_idx]),
        "path_distance": float(available_dists[start_node_id]),
        "total_distance": float(start_distances[best_idx]) + float(available_dists[start_node_id]),
        "path_node_ids": list(available_paths[start_node_id]),
    }


def _aggregate_shortest_paths_by_goal_label(
    goal_node_ids_by_label: dict[str, list[str]],
    shortest_paths_by_goal: dict[str, dict[str, list[str]]],
    shortest_dists_by_goal: dict[str, dict[str, float]],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, dict[str, float]], dict[str, dict[str, str]]]:
    aggregated_paths: dict[str, dict[str, list[str]]] = {}
    aggregated_dists: dict[str, dict[str, float]] = {}
    aggregated_best_goal_nodes: dict[str, dict[str, str]] = {}

    for label, alias in (("neg", "goal_neg"), ("pos", "goal_pos")):
        goal_ids = list(goal_node_ids_by_label.get(label, []))
        aggregated_paths[alias] = {}
        aggregated_dists[alias] = {}
        aggregated_best_goal_nodes[alias] = {}
        if not goal_ids:
            continue

        candidate_sources = set()
        for goal_node_id in goal_ids:
            candidate_sources.update(shortest_paths_by_goal.get(goal_node_id, {}))

        for source_node_id in candidate_sources:
            best_goal_node_id = None
            best_distance = math.inf
            best_path = None
            for goal_node_id in goal_ids:
                goal_distances = shortest_dists_by_goal.get(goal_node_id, {})
                if source_node_id not in goal_distances:
                    continue
                distance = float(goal_distances[source_node_id])
                if distance < best_distance:
                    best_distance = distance
                    best_goal_node_id = goal_node_id
                    best_path = shortest_paths_by_goal[goal_node_id][source_node_id]
            if best_goal_node_id is None or best_path is None:
                continue
            aggregated_paths[alias][source_node_id] = list(best_path)
            aggregated_dists[alias][source_node_id] = float(best_distance)
            aggregated_best_goal_nodes[alias][source_node_id] = best_goal_node_id

    return aggregated_paths, aggregated_dists, aggregated_best_goal_nodes


def _build_subgoal_nodes(
    *,
    agent,
    clusters: list[PrototypeCluster],
    assigned_members_by_cluster: dict[int, list[int]],
    cluster_assignment_counts: np.ndarray,
    raw_start_cluster_counts: Counter,
    state_latents_nhd: torch.Tensor,
    state_index: list[dict[str, Any]],
    num_heads: int,
    latent_dim: int,
    topk_state_prototypes: int,
    graph_batch_size: int,
    prototype_support_sample_size: int,
    store_member_metadata: bool,
) -> dict[int, dict[str, Any]]:
    subgoal_nodes: dict[int, dict[str, Any]] = {}
    for cluster in tqdm(clusters, desc="Building subgoal nodes"):
        cluster_id = int(cluster.cluster_id)
        key_member_indices = [int(idx) for idx in cluster.key_member_indices]
        member_indices = [int(idx) for idx in assigned_members_by_cluster[cluster_id]]
        assignment_prototype_indices = [
            int(idx) for idx in cluster.assignment_prototype_state_indices
        ]
        temporal_profile = _summarize_cluster_temporal_profile(member_indices, state_index)

        target_state_prototypes = _select_cluster_state_prototypes(
            agent,
            member_indices=member_indices,
            candidate_indices=assignment_prototype_indices + key_member_indices,
            state_latents_nhd=state_latents_nhd,
            state_index=state_index,
            num_heads=num_heads,
            latent_dim=latent_dim,
            topk=topk_state_prototypes,
            graph_batch_size=graph_batch_size,
            support_sample_size=prototype_support_sample_size,
        )
        source_member_indices = [
            idx for idx in member_indices if not bool(state_index[int(idx)]["is_terminal"])
        ]
        source_candidate_indices = [
            idx
            for idx in assignment_prototype_indices + key_member_indices
            if not bool(state_index[int(idx)]["is_terminal"])
        ]
        source_state_prototypes = _select_cluster_state_prototypes(
            agent,
            member_indices=source_member_indices if source_member_indices else member_indices,
            candidate_indices=source_candidate_indices
            if source_candidate_indices
            else assignment_prototype_indices + key_member_indices,
            state_latents_nhd=state_latents_nhd,
            state_index=state_index,
            num_heads=num_heads,
            latent_dim=latent_dim,
            topk=topk_state_prototypes,
            graph_batch_size=graph_batch_size,
            support_sample_size=prototype_support_sample_size,
        )
        top1_prototype_is_start_state = (
            bool(target_state_prototypes) and int(target_state_prototypes[0].get("t", -1)) == 0
        )
        start_state_count = (
            int(raw_start_cluster_counts.get(cluster_id, 0))
            if top1_prototype_is_start_state
            else 0
        )

        subgoal_nodes[cluster_id] = {
            "node_id": cluster.node_id,
            "node_type": "subgoal",
            "cluster_id": cluster_id,
            "size": int(len(member_indices)),
            "key_state_count": int(len(key_member_indices)),
            "assigned_state_count": int(cluster_assignment_counts[cluster_id]),
            "members": member_indices,
            "key_members": key_member_indices,
            "assignment_prototype_state_indices": assignment_prototype_indices,
            "topk_state_prototypes": target_state_prototypes,
            "topk_source_state_prototypes": source_state_prototypes,
            "start_state_count": start_state_count,
            "raw_start_state_count": int(raw_start_cluster_counts.get(cluster_id, 0)),
            "top1_prototype_is_start_state": top1_prototype_is_start_state,
            "is_start_cluster": top1_prototype_is_start_state,
            **temporal_profile,
        }
        if store_member_metadata:
            subgoal_nodes[cluster_id]["member_metadata"] = [
                dict(state_index[int(idx)]) for idx in member_indices
            ]
    return subgoal_nodes


def _planning_prototype_state_indices(
    subgoal_nodes: dict[int, dict[str, Any]],
    *,
    planning_prototype_topk: int,
) -> list[list[int]]:
    planning_prototype_topk = max(1, int(planning_prototype_topk))
    prototype_indices_by_cluster: list[list[int]] = []
    for cluster_id in sorted(subgoal_nodes):
        node = subgoal_nodes[cluster_id]
        planning_indices = [
            int(proto["state_latent_index"])
            for proto in node.get("topk_state_prototypes", [])[:planning_prototype_topk]
        ]
        if not planning_indices:
            planning_indices = list(
                node.get("assignment_prototype_state_indices", [])[:planning_prototype_topk]
            )
        prototype_indices_by_cluster.append(_dedupe_state_indices(planning_indices))
    return prototype_indices_by_cluster

def build_quasi_gas_graphs(
    *,
    agent,
    graph_samples: list[dict[str, Any]],
    graph_samples_name: str,
    topk_state_prototypes: int = 5,
    topk_edge_actions: int = 5,
    collapse_start_states: bool = True,
    use_terminal_prototype_subgoals_as_goal_nodes: bool = False,
    h_cluster: float | None = None,
    h_reach: float | None = None,
    max_clusters: int | None = None,
    te_threshold: float = 0.1,
    te_step_horizon: int | None = None,
    planning_cutoff: float | None = None,
    enable_te_filtering: bool = True,
    enable_scc_stitching: bool = True,
    max_auto_thresh_states: int = 2000,
    graph_batch_size: int = 128,
    prototype_search_block: int | None = None,
    centroid_search_block: int = 512,  # Legacy alias for prototype_search_block.
    pair_block: int = 256,
    assignment_prototype_topk: int = DEFAULT_ASSIGNMENT_PROTOTYPE_TOPK,
    planning_prototype_topk: int = DEFAULT_PLANNING_PROTOTYPE_TOPK,
    prototype_support_sample_size: int = DEFAULT_PROTOTYPE_SUPPORT_SAMPLE_SIZE,
    plot_cluster_limit: int = 180,
    figsize_single: tuple[int, int] = (12, 10),
    figsize_combined: tuple[int, int] = (22, 10),
    output_pkl: str = "gas_sym_graph.pkl",
    combined_png: str | None = "planning_graph_final.png",
    seed: int = 42,
    edge_label_maxlen: int = 24,
    store_member_metadata: bool = False,
    terminal_goal_min_prototype_count: int = 2,
    terminal_goal_min_member_frac: float = 0.2,
    device: str | torch.device | None = None,
    checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    if graph_samples is None or len(graph_samples) == 0:
        raise ValueError("No samples available for graph construction.")

    target_device = device if device is not None else agent.device
    agent.to_device(target_device)
    agent.eval()
    torch.manual_seed(seed)
    np.random.seed(seed)

    state_latents, state_index = _encode_states_with_psi(agent, graph_samples, graph_batch_size)
    transition_index = _build_transition_index(graph_samples)

    num_states = int(state_latents.shape[0])
    num_heads = int(state_latents.shape[1])
    latent_dim = int(state_latents.shape[2])
    trajectory_ranges = _build_trajectory_ranges(graph_samples)
    stage_flags = {
        "enable_te_filtering": bool(enable_te_filtering),
        "enable_scc_stitching": bool(enable_scc_stitching),
    }
    start_mode = {
        "collapse_start_states": bool(collapse_start_states),
    }
    goal_mode = {
        "use_terminal_prototype_subgoals_as_goal_nodes": bool(use_terminal_prototype_subgoals_as_goal_nodes),
        "goal_nodes_are_subgoals": bool(use_terminal_prototype_subgoals_as_goal_nodes),
        "requested_use_terminal_prototype_subgoals_as_goal_nodes": bool(
            use_terminal_prototype_subgoals_as_goal_nodes
        ),
        "source": (
            "terminal_positive_prototype_subgoals"
            if bool(use_terminal_prototype_subgoals_as_goal_nodes)
            else "terminal_positive_state_exemplars"
        ),
        "terminal_goal_min_prototype_count": int(terminal_goal_min_prototype_count),
        "terminal_goal_min_member_frac": float(terminal_goal_min_member_frac),
    }

    print(f"Selected dataset: {graph_samples_name} ({len(graph_samples)} dialogues)")
    print(f"State count: {num_states}")
    print(f"Transition count: {len(transition_index)}")
    print(f"Latent shape: heads={num_heads}, dim={latent_dim}")

    threshold_notes = {"td_step_penalty_defaults": None}
    distance_metric = agent.distance_type_name() if hasattr(agent, "distance_type_name") else "cosine"
    te_threshold = 0.5 # float(agent.config.get("te_threshold", 0.9))
    default_cluster = float(agent.config.get("td_step_penalty", 0.1))
    if h_cluster is None:
        h_cluster = default_cluster * 0.5
    if h_reach is None:
        h_reach = 2.0 * float(h_cluster)
    threshold_notes["td_step_penalty_defaults"] = {
        "td_step_penalty": default_cluster,
        "resolved_h_cluster": float(h_cluster),
        "resolved_h_reach": float(h_reach),
    }

    h_cluster = float(h_cluster)
    h_reach = float(h_reach)
    te_step_horizon = 3 # int(te_step_horizon if te_step_horizon is not None else agent.config.get("way_steps", 8))
    te_step_horizon = max(1, te_step_horizon)
    planning_cutoff = float(h_reach if planning_cutoff is None else planning_cutoff)
    prototype_search_block = int(
        prototype_search_block
        if prototype_search_block is not None
        else centroid_search_block
    )
    assignment_prototype_topk = max(1, int(assignment_prototype_topk))
    planning_prototype_topk = max(
        1,
        min(int(planning_prototype_topk), int(topk_state_prototypes)),
    )
    prototype_support_sample_size = max(1, int(prototype_support_sample_size))

    print(f"Chosen H_CLUSTER: {h_cluster:.4f}")
    print(f"Chosen H_REACH: {h_reach:.4f}")
    print(
        "Prototype settings: "
        f"assignment_topk={assignment_prototype_topk}, "
        f"planning_topk={planning_prototype_topk}, "
        f"support_sample={prototype_support_sample_size}, "
        f"search_block={prototype_search_block}"
    )
    print(
        "Stage flags: "
        f"TE filtering={'on' if stage_flags['enable_te_filtering'] else 'off'}, "
        f"SCC stitching={'on' if stage_flags['enable_scc_stitching'] else 'off'}"
    )
    print(
        "Start-state mode: "
        + (
            "collapse all s_0 into one start node and only attach clusters whose top-1 prototype is s_0"
            if start_mode["collapse_start_states"]
            else "mark only clusters whose top-1 prototype is s_0 as start nodes"
        )
    )
    print(
        "Goal-node mode: "
        + (
            "reuse terminal positive-labeled subgoal nodes"
            if goal_mode["goal_nodes_are_subgoals"]
            else "attach synthetic positive goal node from labeled terminal-state exemplars"
        )
    )
    if goal_mode["goal_nodes_are_subgoals"]:
        print(
            "Goal-node criteria: "
            f"terminal_prototype_count>={int(terminal_goal_min_prototype_count)} "
            f"and terminal_member_frac>={float(terminal_goal_min_member_frac):.3f}"
        )

    if stage_flags["enable_te_filtering"]:
        print(
            f"TE filtering config: horizon_steps={te_step_horizon}, "
            f"distance_cutoff={planning_cutoff:.4f}, threshold={float(te_threshold):.3f}"
        )
        te_filtered_state_indices, te_mask, te_scores, te_summary = _collect_progress_states(
            agent,
            state_latents,
            trajectory_ranges=trajectory_ranges,
            te_step_horizon=te_step_horizon,
            te_distance_threshold=planning_cutoff,
            te_threshold=float(te_threshold),
            num_heads=num_heads,
            latent_dim=latent_dim,
            graph_batch_size=graph_batch_size,
        )
        print(
            f"TE filtering summary: kept={te_summary['kept_count']} / {num_states} "
            f"({100.0 * te_summary['kept_ratio']:.1f}%)"
        )
    else:
        te_filtered_state_indices, te_mask, te_scores, te_summary = _skip_te_filtering(
            num_states,
            te_step_horizon=te_step_horizon,
            te_distance_threshold=planning_cutoff,
            te_threshold=float(te_threshold),
        )
        print(f"TE filtering disabled: kept all {num_states} states for clustering.")

    def cluster_at_threshold(candidate_h_cluster: float) -> list[PrototypeCluster]:
        return _td_aware_cluster_filtered_states(
            agent,
            state_latents,
            te_filtered_state_indices,
            num_heads=num_heads,
            latent_dim=latent_dim,
            h_cluster=candidate_h_cluster,
            prototype_block=prototype_search_block,
            max_assignment_prototypes=assignment_prototype_topk,
        )

    cluster_tuning_trace: list[dict[str, float | int]] = []
    if max_clusters is None:
        clusters = cluster_at_threshold(h_cluster)
    else:
        requested_h_cluster = float(h_cluster)

        def evaluate_cluster_threshold(candidate: float) -> tuple[int, list[PrototypeCluster]]:
            candidate_clusters = cluster_at_threshold(candidate)
            return len(candidate_clusters), candidate_clusters

        h_cluster, clusters, cluster_tuning_trace = _find_node_budget_threshold(
            evaluate_cluster_threshold,
            initial_threshold=requested_h_cluster,
            max_clusters=int(max_clusters),
        )
        print(
            "Cluster-budget tuning: "
            f"max_clusters={int(max_clusters)}, requested_h_cluster={requested_h_cluster:.6f}, "
            f"chosen_h_cluster={h_cluster:.6f}, clusters={len(clusters)}, "
            f"trials={len(cluster_tuning_trace)}"
        )
    state_to_cluster, state_to_cluster_prototype_distance = _assign_all_states_to_clusters(
        agent,
        state_latents,
        [cluster.assignment_prototype_state_indices for cluster in clusters],
        num_heads=num_heads,
        latent_dim=latent_dim,
        graph_batch_size=graph_batch_size,
        prototype_block=prototype_search_block,
    )

    cluster_sizes = np.asarray([len(cluster.key_member_indices) for cluster in clusters], dtype=np.int64)
    cluster_seed_label = "te_kept" if stage_flags["enable_te_filtering"] else "seed_states"
    print(
        f"Clustering summary: raw_states={num_states}, {cluster_seed_label}={len(te_filtered_state_indices)}, "
        f"clusters={len(clusters)}, cluster_size_min={cluster_sizes.min()}, "
        f"cluster_size_median={np.median(cluster_sizes):.1f}, cluster_size_max={cluster_sizes.max()}"
    )

    for state_idx, cluster_id in enumerate(state_to_cluster.tolist()):
        state_index[state_idx]["cluster_id"] = int(cluster_id)
        state_index[state_idx]["cluster_node_id"] = f"subgoal_{cluster_id}"
        state_index[state_idx]["distance_to_cluster_prototype"] = float(
            state_to_cluster_prototype_distance[state_idx]
        )
        state_index[state_idx]["kept_by_te"] = bool(te_mask[state_idx])
        if np.isfinite(te_scores[state_idx]):
            state_index[state_idx]["te_score"] = float(te_scores[state_idx])

    for transition_meta in transition_index:
        src_cluster = int(state_to_cluster[transition_meta["source_state_latent_index"]])
        tgt_cluster = int(state_to_cluster[transition_meta["target_state_latent_index"]])
        transition_meta["source_cluster_id"] = src_cluster
        transition_meta["target_cluster_id"] = tgt_cluster
        transition_meta["source_node_id"] = f"subgoal_{src_cluster}"
        transition_meta["target_node_id"] = f"subgoal_{tgt_cluster}"

    cluster_assignment_counts = np.bincount(state_to_cluster, minlength=len(clusters))
    assigned_members_by_cluster: dict[int, list[int]] = {cluster_id: [] for cluster_id in range(len(clusters))}
    for state_idx, cluster_id in enumerate(state_to_cluster.tolist()):
        assigned_members_by_cluster[int(cluster_id)].append(int(state_idx))
    start_state_indices = [state_idx for state_idx, meta in enumerate(state_index) if int(meta["t"]) == 0]
    raw_start_cluster_counts = Counter(int(state_to_cluster[state_idx]) for state_idx in start_state_indices)

    subgoal_nodes = _build_subgoal_nodes(
        agent=agent,
        clusters=clusters,
        assigned_members_by_cluster=assigned_members_by_cluster,
        cluster_assignment_counts=cluster_assignment_counts,
        raw_start_cluster_counts=raw_start_cluster_counts,
        state_latents_nhd=state_latents,
        state_index=state_index,
        num_heads=num_heads,
        latent_dim=latent_dim,
        topk_state_prototypes=topk_state_prototypes,
        graph_batch_size=graph_batch_size,
        prototype_support_sample_size=prototype_support_sample_size,
        store_member_metadata=store_member_metadata,
    )

    start_cluster_counts = {
        cluster_id: int(node["start_state_count"])
        for cluster_id, node in subgoal_nodes.items()
        if bool(node.get("is_start_cluster", False))
    }

    goal_node_ids: list[str] = []
    goal_node_labels: dict[str, str] = {}
    goal_node_buckets_by_node: dict[str, list[str]] = {}
    goal_node_ids_by_label = {"neg": [], "pos": []}
    goal_node_terminal_prototypes: dict[str, dict[str, list[dict[str, Any]]]] = {}
    goal_latents_by_node: dict[str, torch.Tensor] = {}
    goal_node_terminal_state_indices: dict[str, list[int]] = {}
    goal_node_terminal_state_counts: dict[str, int] = {}
    if goal_mode["goal_nodes_are_subgoals"]:
        (
            goal_node_ids,
            goal_node_labels,
            goal_node_buckets_by_node,
            goal_node_ids_by_label,
            goal_node_terminal_prototypes,
        ) = _collect_terminal_prototype_goal_nodes(
            subgoal_nodes,
            state_index,
            min_terminal_prototype_count=int(terminal_goal_min_prototype_count),
            min_terminal_member_frac=float(terminal_goal_min_member_frac),
        )
        if not goal_node_ids:
            print(
                "No subgoal nodes satisfy the terminal positive-goal criteria; "
                "falling back to synthetic positive terminal goal nodes for this domain."
            )
            goal_mode["use_terminal_prototype_subgoals_as_goal_nodes"] = False
            goal_mode["goal_nodes_are_subgoals"] = False
            goal_mode["source"] = "terminal_positive_state_exemplars_fallback"
            for node in subgoal_nodes.values():
                node["is_goal_node"] = False
                node["goal_labels"] = []
                node["goal_label"] = ""
                node["terminal_goal_prototypes"] = {}
                node["terminal_goal_prototype_counts"] = {}
                node["terminal_goal_member_counts"] = {}
                node["terminal_goal_member_fracs"] = {}
                node["terminal_goal_criteria_pass_by_label"] = {}
            goal_node_ids = ["goal_pos"]
            goal_node_labels = {"goal_pos": "pos"}
            goal_node_buckets_by_node = {"goal_pos": ["pos"]}
            goal_node_ids_by_label = {"neg": [], "pos": ["goal_pos"]}
            goal_node_terminal_prototypes = {"goal_pos": {}}
            (
                goal_latents_by_node,
                goal_node_terminal_state_indices,
                goal_node_terminal_state_counts,
            ) = _collect_terminal_goal_state_latent_pools(state_latents, state_index)
            missing_goal_nodes = [
                node_id for node_id in goal_node_ids if node_id not in goal_latents_by_node
            ]
            if missing_goal_nodes:
                raise ValueError(
                    "Could not build fallback synthetic positive goal nodes because labeled terminal "
                    f"states were missing for {missing_goal_nodes}. Ensure graph_samples contain "
                    "positive terminal dialogues."
                )
    else:
        for node in subgoal_nodes.values():
            node["is_goal_node"] = False
            node["goal_labels"] = []
            node["goal_label"] = ""
            node["terminal_goal_prototypes"] = {}
            node["terminal_goal_prototype_counts"] = {}
            node["terminal_goal_member_counts"] = {}
            node["terminal_goal_member_fracs"] = {}
            node["terminal_goal_criteria_pass_by_label"] = {}
        goal_node_ids = ["goal_pos"]
        goal_node_labels = {"goal_pos": "pos"}
        goal_node_buckets_by_node = {"goal_pos": ["pos"]}
        goal_node_ids_by_label = {"neg": [], "pos": ["goal_pos"]}
        goal_node_terminal_prototypes = {"goal_pos": {}}
        (
            goal_latents_by_node,
            goal_node_terminal_state_indices,
            goal_node_terminal_state_counts,
        ) = _collect_terminal_goal_state_latent_pools(state_latents, state_index)
        missing_goal_nodes = [node_id for node_id in goal_node_ids if node_id not in goal_latents_by_node]
        if missing_goal_nodes:
            raise ValueError(
                "Could not build synthetic positive goal nodes because labeled terminal states were missing for "
                f"{missing_goal_nodes}. Ensure graph_samples contain positive terminal dialogues."
            )

    plot_cluster_ids = sorted(subgoal_nodes)
    plot_cluster_set = set(plot_cluster_ids)
    subgoal_nodes_plot = {cid: subgoal_nodes[cid] for cid in plot_cluster_ids}
    node_ids = [f"subgoal_{cid}" for cid in plot_cluster_ids]
    node_sizes = np.asarray([subgoal_nodes_plot[cid]["size"] for cid in plot_cluster_ids], dtype=np.int32)
    cluster_id_to_pos = {cid: i for i, cid in enumerate(plot_cluster_ids)}
    plot_start_cluster_counts = {
        int(cluster_id): int(count) for cluster_id, count in sorted(start_cluster_counts.items())
    }
    start_node_size = int(len(start_state_indices))
    start_node_meta = {
        "node_id": START_NODE_ID,
        "node_type": "start",
        "size": start_node_size,
        "start_state_count": start_node_size,
        "connected_cluster_ids": [int(cluster_id) for cluster_id in plot_start_cluster_counts],
        "connected_cluster_support": {
            int(cluster_id): int(count) for cluster_id, count in plot_start_cluster_counts.items()
        },
    }
    start_edge_meta = {
        (START_NODE_ID, f"subgoal_{cluster_id}"): {
            "weight": 1.0,
            "support_count": int(support_count),
            "edge_type": "start_attachment",
            "label": f"n={int(support_count)}",
        }
        for cluster_id, support_count in plot_start_cluster_counts.items()
    }
    start_cluster_node_ids = [f"subgoal_{cluster_id}" for cluster_id in plot_start_cluster_counts]

    print(
        f"Planning plot coverage: {len(plot_cluster_ids)} / {len(subgoal_nodes)} clusters "
        f"(full planning graph; plot_cluster_limit={int(plot_cluster_limit)} retained only for compatibility)"
    )
    print(
        f"Start node summary: s_0 states={start_node_size}, "
        f"eligible_start_clusters={len(start_cluster_counts)}, "
        f"raw_start_clusters={len(raw_start_cluster_counts)}, "
        f"plotted_links={len(plot_start_cluster_counts)}"
    )
    if goal_mode["goal_nodes_are_subgoals"]:
        print(
            f"Terminal-prototype goal summary: total_goal_nodes={len(goal_node_ids)}, "
            f"pos={len(goal_node_ids_by_label['pos'])}, "
            f"criteria=(proto>={int(terminal_goal_min_prototype_count)} and frac>={float(terminal_goal_min_member_frac):.3f})"
        )

    if goal_mode["goal_nodes_are_subgoals"]:
        goal_node_ids = sorted(goal_node_ids, key=lambda node_id: int(node_id.split("_")[-1]))

    prototype_alignment_summary = {
        "target_prototypes": {
            "total": 0,
            "assigned_cluster_match": 0,
            "assigned_cluster_mismatch": 0,
        },
        "source_prototypes": {
            "total": 0,
            "assigned_cluster_match": 0,
            "assigned_cluster_mismatch": 0,
        },
    }
    for cluster_id, node in subgoal_nodes.items():
        target_prototype_indices = {
            int(proto["state_latent_index"]) for proto in node.get("topk_state_prototypes", [])
        }
        source_prototype_indices = {
            int(proto["state_latent_index"]) for proto in node.get("topk_source_state_prototypes", [])
        }
        for state_idx in target_prototype_indices:
            prototype_alignment_summary["target_prototypes"]["total"] += 1
            if int(state_index[state_idx]["cluster_id"]) == int(cluster_id):
                prototype_alignment_summary["target_prototypes"]["assigned_cluster_match"] += 1
            else:
                prototype_alignment_summary["target_prototypes"]["assigned_cluster_mismatch"] += 1
        for state_idx in source_prototype_indices:
            prototype_alignment_summary["source_prototypes"]["total"] += 1
            if int(state_index[state_idx]["cluster_id"]) == int(cluster_id):
                prototype_alignment_summary["source_prototypes"]["assigned_cluster_match"] += 1
            else:
                prototype_alignment_summary["source_prototypes"]["assigned_cluster_mismatch"] += 1

    graph1_adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.uint8)
    graph1_edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    graph1_goal_edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    graph2_adj = np.zeros((len(node_ids), len(node_ids)), dtype=np.uint8)
    graph2_edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    graph2_goal_edge_meta: dict[tuple[str, str], dict[str, Any]] = {}
    graph2_gate_counts = Counter()

    planning_node_ids = [f"subgoal_{cluster_id}" for cluster_id in sorted(subgoal_nodes)]
    planning_node_sizes = np.asarray([subgoal_nodes[cid]["size"] for cid in sorted(subgoal_nodes)], dtype=np.int32)
    planning_node_meta_by_id = {
        str(subgoal_nodes[cid]["node_id"]): subgoal_nodes[cid] for cid in sorted(subgoal_nodes)
    }
    planning_skip_target_node_ids = {
        node_id
        for node_id, node_meta in planning_node_meta_by_id.items()
        if _is_pure_start_singleton(node_meta)
    }
    planning_node_prototype_state_indices = _planning_prototype_state_indices(
        subgoal_nodes,
        planning_prototype_topk=planning_prototype_topk,
    )
    planning_prototype_distance_matrix = _compute_cluster_prototype_distance_matrix(
        agent,
        planning_node_prototype_state_indices,
        state_latents,
        num_heads=num_heads,
        latent_dim=latent_dim,
        graph_batch_size=graph_batch_size,
        prototype_block=prototype_search_block,
        distance_topk=planning_prototype_topk,
    )
    np.fill_diagonal(planning_prototype_distance_matrix, np.inf)

    planning_graph_raw, planning_adj_raw, planning_prototype_edge_meta_raw = _build_distance_cutoff_graph(
        planning_prototype_distance_matrix,
        planning_node_ids,
        planning_node_sizes,
        cutoff=planning_cutoff,
        skip_target_node_ids=planning_skip_target_node_ids,
    )
    (
        planning_graph,
        planning_adj_stitched,
        planning_prototype_edge_meta,
        planning_stitch_records,
        planning_stitch_summary,
    ) = (
        _finalize_planning_graph(
            planning_graph_raw,
            planning_adj_raw,
            planning_prototype_edge_meta_raw,
            planning_prototype_distance_matrix,
            planning_node_ids,
            node_meta_by_id=planning_node_meta_by_id,
            enable_scc_stitching=stage_flags["enable_scc_stitching"],
        )
    )
    planning_pdist = planning_prototype_distance_matrix
    planning_edge_meta_raw = planning_prototype_edge_meta_raw
    planning_edge_meta = planning_prototype_edge_meta

    planning_goal_graphs: dict[str, nx.DiGraph] = {}
    planning_goal_edge_meta: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    planning_goal_shortest_paths: dict[str, dict[str, list[str]]] = {}
    planning_goal_shortest_path_distances: dict[str, dict[str, float]] = {}
    planning_goal_attachment_thresholds: dict[str, float] = {}
    planning_graph_goal_aug = planning_graph.copy()
    _annotate_goal_nodes_on_graph(planning_graph, goal_node_buckets_by_node)
    if goal_mode["goal_nodes_are_subgoals"]:
        for goal_node_id in goal_node_ids:
            planning_goal_graphs[goal_node_id] = planning_graph
            planning_goal_edge_meta[goal_node_id] = {}
            (
                planning_goal_shortest_paths[goal_node_id],
                planning_goal_shortest_path_distances[goal_node_id],
            ) = _compute_shortest_paths_to_goal(planning_graph, goal_node_id)
            planning_goal_attachment_thresholds[goal_node_id] = float(planning_cutoff)
    else:
        for goal_node_id in goal_node_ids:
            goal_graph, goal_edge_meta, goal_threshold = _attach_goal_node_by_prototypes(
                agent,
                planning_graph,
                planning_node_ids,
                planning_node_prototype_state_indices,
                state_latents,
                goal_node_id,
                goal_latents_by_node[goal_node_id],
                num_heads=num_heads,
                latent_dim=latent_dim,
                cutoff=planning_cutoff,
                prototype_block=prototype_search_block,
                distance_topk=planning_prototype_topk,
            )
            planning_goal_graphs[goal_node_id] = goal_graph
            planning_goal_edge_meta[goal_node_id] = goal_edge_meta
            planning_goal_shortest_paths[goal_node_id], planning_goal_shortest_path_distances[goal_node_id] = (
                _compute_shortest_paths_to_goal(goal_graph, goal_node_id)
            )
            planning_goal_attachment_thresholds[goal_node_id] = float(goal_threshold)
            planning_graph_goal_aug.add_node(goal_node_id, size=1, node_type="goal")
            for edge_key, edge_attrs in goal_edge_meta.items():
                planning_graph_goal_aug.add_edge(edge_key[0], edge_key[1], **edge_attrs)
    _annotate_goal_nodes_on_graph(planning_graph_goal_aug, goal_node_buckets_by_node)
    for goal_node_id in goal_node_ids:
        planning_goal_shortest_paths[goal_node_id].setdefault(goal_node_id, [goal_node_id])
        planning_goal_shortest_path_distances[goal_node_id].setdefault(goal_node_id, 0.0)

    (
        planning_goal_shortest_paths_by_label,
        planning_goal_shortest_path_distances_by_label,
        planning_goal_best_node_by_label,
    ) = _aggregate_shortest_paths_by_goal_label(
        goal_node_ids_by_label,
        planning_goal_shortest_paths,
        planning_goal_shortest_path_distances,
    )

    print(
        f"Planning graph summary: base_edges={planning_graph_raw.number_of_edges()}, "
        f"final_edges={planning_stitch_summary['final_edges']}, "
        f"stitches_added={planning_stitch_summary['stitches_added']}, "
        f"raw_sccs={planning_stitch_summary['raw_scc_count']}, "
        f"final_sccs={planning_stitch_summary['final_scc_count']}"
    )
    if planning_stitch_summary["note"] is not None:
        print(planning_stitch_summary["note"])
    if goal_mode["goal_nodes_are_subgoals"] and len(goal_node_ids) > 12:
        print(
            "Cached shortest paths to terminal-prototype goal subgoals: "
            f"total={len(goal_node_ids)}, pos={len(goal_node_ids_by_label['pos'])}"
        )
    else:
        for goal_node_id in goal_node_ids:
            print(
                f"Cached shortest paths to {goal_node_labels[goal_node_id]} goal: "
                f"{len(planning_goal_shortest_paths[goal_node_id])} start nodes"
            )

    planning_plot_graph = planning_graph_goal_aug.copy()
    if start_mode["collapse_start_states"]:
        planning_plot_graph = _add_start_node_to_graph(
            planning_plot_graph,
            start_node_size=start_node_size,
            start_edge_meta=start_edge_meta,
        )
        plot_start_node_ids = [START_NODE_ID] if start_node_size > 0 else []
    else:
        planning_plot_graph = _mark_start_clusters(planning_plot_graph, plot_start_cluster_counts)
        plot_start_node_ids = list(start_cluster_node_ids)
    _annotate_goal_nodes_on_graph(planning_plot_graph, goal_node_buckets_by_node)

    planning_plot_node_ids = list(planning_plot_graph.nodes())
    if planning_plot_graph.number_of_nodes() == 1:
        only_node_id = next(iter(planning_plot_graph.nodes()))
        planning_pos = {only_node_id: np.array([0.0, 0.0], dtype=np.float32)}
    elif planning_plot_graph.number_of_edges() > 0 and _HAS_SCIPY:
        planning_pos = nx.spring_layout(planning_plot_graph, seed=seed, k=None, iterations=200)
    else:
        planning_pos = nx.circular_layout(planning_plot_graph)
    pos = {node_id: np.asarray(coord, dtype=np.float32) for node_id, coord in planning_pos.items()}

    goal_node_id_set = set(goal_node_ids)
    goal_focus_components = []
    for component in nx.weakly_connected_components(planning_plot_graph):
        component_set = set(component)
        if component_set & goal_node_id_set:
            goal_focus_components.append(component_set)
    goal_focus_node_ids = set().union(*goal_focus_components) if goal_focus_components else set(goal_node_ids)
    plot_node_ids = planning_plot_node_ids
    goal_focus_plot_node_ids = [node_id for node_id in planning_plot_node_ids if node_id in goal_focus_node_ids]
    goal_focus_subgoal_node_ids = [
        node_id
        for node_id in goal_focus_plot_node_ids
        if str(planning_plot_graph.nodes[node_id].get("node_type")) in {"subgoal", "start_subgoal"}
    ]
    goal_focus_start_node_ids = [
        node_id
        for node_id in goal_focus_plot_node_ids
        if str(planning_plot_graph.nodes[node_id].get("node_type")) in {"start", "start_subgoal"}
    ]
    goal_focus_has_start = bool(goal_focus_start_node_ids)
    goal_focus_cluster_ids = [
        int(node_id.split("_")[-1]) for node_id in goal_focus_subgoal_node_ids if str(node_id).startswith("subgoal_")
    ]
    goal_focus_subgoal_nodes_plot = {cid: subgoal_nodes[cid] for cid in goal_focus_cluster_ids}
    goal_focus_component_goal_sets = [
        sorted(goal for goal in component if goal in goal_node_id_set)
        for component in goal_focus_components
    ]
    goal_focus_goals_merged = bool(goal_node_id_set) and any(
        goal_node_id_set <= component for component in goal_focus_components
    )
    goal_focus_pos = {node_id: pos[node_id] for node_id in goal_focus_plot_node_ids}

    graph1_goal_edge_meta_focus: dict[tuple[str, str], dict[str, Any]] = {}
    graph2_goal_edge_meta_focus: dict[tuple[str, str], dict[str, Any]] = {}
    g1 = _build_graph_from_adjacency(graph1_adj, node_ids, node_sizes, graph1_edge_meta)
    g2 = _build_graph_from_adjacency(graph2_adj, node_ids, node_sizes, graph2_edge_meta)
    union_adj = planning_adj_stitched.copy()
    g_union = planning_graph.copy()
    union_goal_edge_meta = {}
    for goal_edge_meta in planning_goal_edge_meta.values():
        for edge_key, edge_attrs in goal_edge_meta.items():
            union_goal_edge_meta[(str(edge_key[0]), str(edge_key[1]))] = dict(edge_attrs)
    g_union_goal_aug = planning_plot_graph.copy()
    g1_goal_focus = planning_plot_graph.subgraph(goal_focus_plot_node_ids).copy()
    g2_goal_focus = planning_plot_graph.subgraph(goal_focus_plot_node_ids).copy()

    planning_plot_edge_styles = {
        "distance": {"edge_color": "0.35", "edge_style": "solid"},
        "stitch": {"edge_color": "#c46a1a", "edge_style": "dashed"},
        "pure_start_singleton_attach": {"edge_color": "#2f9e8f", "edge_style": "dotted"},
        "start_attachment": {"edge_color": "#2f9e8f", "edge_style": "solid"},
        "goal_attachment": {"edge_color": "#2b8cbe", "edge_style": "solid"},
    }
    planning_edge_type_counts = Counter(
        str(edge_attrs.get("edge_type", "distance"))
        for _, _, edge_attrs in planning_plot_graph.edges(data=True)
    )
    cluster_records = [cluster.to_record() for cluster in clusters]

    graph_dump = {
        "model_provenance": {
            "checkpoint_sha256": checkpoint_sha256,
            "agent_signature": agent_model_signature(agent),
        },
        "config": {
            "selected_dataset": graph_samples_name,
            "num_dialogues": int(len(graph_samples)),
            "ENABLE_TE_FILTERING": stage_flags["enable_te_filtering"],
            "ENABLE_SCC_STITCHING": stage_flags["enable_scc_stitching"],
            "COLLAPSE_START_STATES": start_mode["collapse_start_states"],
            "USE_TERMINAL_PROTOTYPE_SUBGOALS_AS_GOAL_NODES": goal_mode["use_terminal_prototype_subgoals_as_goal_nodes"],
            "REQUESTED_USE_TERMINAL_PROTOTYPE_SUBGOALS_AS_GOAL_NODES": goal_mode[
                "requested_use_terminal_prototype_subgoals_as_goal_nodes"
            ],
            "START_NODE_ID": START_NODE_ID,
            "H_CLUSTER": float(h_cluster),
            "H_REACH": float(h_reach),
            "MAX_CLUSTERS": None if max_clusters is None else int(max_clusters),
            "TE_THRESHOLD": float(te_threshold),
            "TE_STEP_HORIZON": int(te_step_horizon),
            "PLANNING_CUTOFF": float(planning_cutoff),
            "TOPK_STATE_PROTOTYPES": int(topk_state_prototypes),
            "TOPK_EDGE_ACTIONS": int(topk_edge_actions),
            "ASSIGNMENT_PROTOTYPE_TOPK": int(assignment_prototype_topk),
            "PLANNING_PROTOTYPE_TOPK": int(planning_prototype_topk),
            "PROTOTYPE_SUPPORT_SAMPLE_SIZE": int(prototype_support_sample_size),
            "TERMINAL_GOAL_MIN_PROTOTYPE_COUNT": int(terminal_goal_min_prototype_count),
            "TERMINAL_GOAL_MIN_MEMBER_FRAC": float(terminal_goal_min_member_frac),
            "PLOT_CLUSTER_LIMIT": int(plot_cluster_limit),
            "GRAPH_BATCH_SIZE": int(graph_batch_size),
            "PROTOTYPE_SEARCH_BLOCK": int(prototype_search_block),
            "PAIR_BLOCK": int(pair_block),
            "SEED": int(seed),
        },
        "notes": {
            "cluster_budget_tuning": cluster_tuning_trace,
            "graph1": "Deprecated: Graph 1 is no longer built or plotted. Use planning_graph / planning_graph_goal_aug instead.",
            "graph2": "Deprecated: Graph 2 is no longer built or plotted. Use planning_graph / planning_graph_goal_aug instead.",
            "graph1_goal": "Deprecated together with Graph 1.",
            "graph2_goal": "Deprecated together with Graph 2.",
            "planning_graph": (
                "GAS-style planning graph built from "
                + ("TE-filtered key states" if stage_flags["enable_te_filtering"] else "all states (TE filtering disabled)")
                + f", using the configured {distance_metric} prototype distance with top-{planning_prototype_topk} retained prototypes per node"
                + ", "
                + ("stitched across SCCs" if stage_flags["enable_scc_stitching"] else "without SCC stitching")
                + ", while protecting pure-start singleton nodes from incoming shortcut edges"
                + (
                    ", with shortest paths cached directly to goal-labeled subgoal nodes."
                    if goal_mode["goal_nodes_are_subgoals"]
                    else ", then augmented with synthetic positive goal node attachments from labeled terminal-state exemplars."
                )
            ),
            "start_node": (
                "All begin states with t=0 are collapsed into a single auxiliary start node start_s0."
                if start_mode["collapse_start_states"]
                else "Every planning-graph cluster containing at least one begin state with t=0 is marked as a start node."
            ),
            "planning_plot": (
                "The final notebook plot is drawn directly from the final planning graph, "
                "including SCC stitches, start attachments, and terminal-state goal attachments."
            ),
            "plot_subset": "Deprecated: planning-graph plotting now uses all clusters. PLOT_CLUSTER_LIMIT is retained for backward compatibility only.",
            "layout": "Node positions are computed ONLY from adjacency via networkx.spring_layout on the final planning plot graph. No latent-space coordinates are used for plotting.",
            "goal_overlay": (
                "Goal-labeled subgoal nodes are colored directly on the final planning graph."
                if goal_mode["goal_nodes_are_subgoals"]
                else "Synthetic goal nodes derived from labeled terminal states are embedded directly in the final planning graph plot."
            ),
            "stage_flags": stage_flags,
            "start_mode": start_mode,
            "goal_mode": goal_mode,
            "threshold_notes": threshold_notes,
            "te_summary": te_summary,
            "planning_stitch_summary": planning_stitch_summary,
            "prototype_alignment_summary": prototype_alignment_summary,
            "planning_plot_edge_type_counts": dict(planning_edge_type_counts),
            "graph2_gate_counts": dict(graph2_gate_counts),
        },
        "num_states": int(num_states),
        "num_transitions": int(len(transition_index)),
        "num_clusters_total": int(len(subgoal_nodes)),
        "te_filtered_state_indices": te_filtered_state_indices,
        "te_mask": te_mask,
        "te_scores": te_scores,
        "plot_cluster_ids": [int(x) for x in plot_cluster_ids],
        "plot_node_ids": plot_node_ids,
        "subgoal_nodes_plot": subgoal_nodes_plot,
        "start_mode": start_mode,
        "start_node_id": START_NODE_ID,
        "plot_start_node_ids": plot_start_node_ids,
        "start_cluster_node_ids": start_cluster_node_ids,
        "start_node_meta": start_node_meta,
        "start_state_indices": start_state_indices,
        "start_cluster_counts": dict(start_cluster_counts),
        "raw_start_cluster_counts": dict(raw_start_cluster_counts),
        "plot_start_cluster_counts": plot_start_cluster_counts,
        "start_edge_meta": start_edge_meta,
        "graph1_adj": graph1_adj,
        "graph2_adj": graph2_adj,
        "union_adj": union_adj,
        "node_ids": node_ids,
        "goal_node_ids": goal_node_ids,
        "goal_node_labels": goal_node_labels,
        "goal_node_buckets_by_node": goal_node_buckets_by_node,
        "goal_node_ids_by_label": goal_node_ids_by_label,
        "goal_node_terminal_prototypes": goal_node_terminal_prototypes,
        "goal_node_terminal_state_indices": goal_node_terminal_state_indices,
        "goal_node_terminal_state_counts": goal_node_terminal_state_counts,
        "graph1_edges": graph1_edge_meta,
        "graph2_edges": graph2_edge_meta,
        "graph1_goal_edges": graph1_goal_edge_meta,
        "graph2_goal_edges": graph2_goal_edge_meta,
        "goal_focus_component_goal_sets": goal_focus_component_goal_sets,
        "goal_focus_goals_merged": bool(goal_focus_goals_merged),
        "goal_focus_node_ids": sorted(goal_focus_node_ids),
        "goal_focus_plot_node_ids": goal_focus_plot_node_ids,
        "goal_focus_start_node_ids": goal_focus_start_node_ids,
        "goal_focus_has_start": bool(goal_focus_has_start),
        "goal_focus_subgoal_node_ids": goal_focus_subgoal_node_ids,
        "state_index": state_index,
        "transition_index": transition_index,
        "clusters": cluster_records,
        "state_to_cluster": state_to_cluster,
        "state_to_cluster_prototype_distance": state_to_cluster_prototype_distance,
        "prototype_alignment_summary": prototype_alignment_summary,
        "graph2_gate_counts": dict(graph2_gate_counts),
        "planning_node_ids": planning_node_ids if goal_mode["goal_nodes_are_subgoals"] else planning_node_ids + goal_node_ids,
        "planning_node_prototype_state_indices": planning_node_prototype_state_indices,
        "planning_prototype_distance_matrix": planning_prototype_distance_matrix,
        "planning_adj_raw": planning_adj_raw,
        "planning_adj_stitched": planning_adj_stitched,
        "planning_prototype_edge_meta_raw": planning_prototype_edge_meta_raw,
        "planning_prototype_edge_meta": planning_prototype_edge_meta,
        "planning_edge_meta_raw": planning_edge_meta_raw,
        "planning_edge_meta": planning_edge_meta,
        "planning_stitch_records": planning_stitch_records,
        "planning_stitch_summary": planning_stitch_summary,
        "planning_goal_edge_meta": planning_goal_edge_meta,
        "planning_goal_attachment_thresholds": planning_goal_attachment_thresholds,
        "planning_goal_shortest_paths": planning_goal_shortest_paths,
        "planning_goal_shortest_path_distances": planning_goal_shortest_path_distances,
        "planning_goal_shortest_paths_by_label": planning_goal_shortest_paths_by_label,
        "planning_goal_shortest_path_distances_by_label": planning_goal_shortest_path_distances_by_label,
        "planning_goal_best_node_by_label": planning_goal_best_node_by_label,
        "planning_plot_graph": planning_plot_graph,
        "planning_plot_node_ids": planning_plot_node_ids,
        "planning_plot_pos": pos,
        "planning_plot_edge_type_counts": dict(planning_edge_type_counts),
        "png_paths": {
            "graph1_png": None,
            "graph2_png": None,
            "combined_png": combined_png,
            "planning_png": combined_png,
        },
    }

    with Path(output_pkl).open("wb") as file_obj:
        pickle.dump(graph_dump, file_obj)

    if combined_png is not None:
        plot_figsize = figsize_combined if len(planning_plot_node_ids) > 40 else figsize_single
        fig1, ax1 = plt.subplots(1, 1, figsize=plot_figsize)
        draw_graph(
            ax1,
            planning_plot_graph,
            pos,
            subgoal_nodes,
            title=(
                "Planning graph (final)\n"
                f"cutoff={planning_cutoff:.3f}, nodes={planning_plot_graph.number_of_nodes()}, "
                f"edges={planning_plot_graph.number_of_edges()}"
            ),
            edge_style="solid",
            edge_color="0.35",
            goal_node_labels=goal_node_labels,
            overlay_goal_markers=False,
            draw_labels=planning_plot_graph.number_of_nodes() <= 120,
            edge_styles_by_type=planning_plot_edge_styles,
        )

        legend_handles = [
            Line2D([0], [0], marker="o", color="w", label="Subgoal", markerfacecolor=INTERMEDIATE_SUBGOAL_COLOR, markeredgecolor="black", markersize=10),
            Line2D([0], [0], marker="o", color="w", label="Start / s_0", markerfacecolor=START_NODE_COLOR, markeredgecolor="black", markersize=10),
            Line2D([0], [0], marker="o", color="w", label="Positive goal", markerfacecolor=POSITIVE_GOAL_COLOR, markeredgecolor="black", markersize=10),
        ]
        edge_legend_specs = [
            ("distance", f"Prototype distance <= {planning_cutoff:.2f}", "0.35", "solid"),
            ("stitch", "SCC stitch", "#c46a1a", "dashed"),
            ("pure_start_singleton_attach", "Pure-start attach", "#2f9e8f", "dotted"),
            ("start_attachment", "Collapsed start attach", "#2f9e8f", "solid"),
            ("goal_attachment", "Goal attach", "#2b8cbe", "solid"),
        ]
        for edge_type, label, color, style in edge_legend_specs:
            if planning_edge_type_counts.get(edge_type, 0) <= 0:
                continue
            legend_handles.append(Line2D([0], [0], color=color, lw=2, linestyle=style, label=label))
        ax1.legend(
            handles=legend_handles,
            loc="best",
        )
        plt.tight_layout()
        fig1.savefig(combined_png, dpi=220, bbox_inches="tight")
        plt.close(fig1)
        if "agg" not in plt.get_backend().lower():
            plt.show()

    print(
        "Prototype alignment summary: "
        f"source_match={prototype_alignment_summary['source_prototypes']['assigned_cluster_match']} / "
        f"{prototype_alignment_summary['source_prototypes']['total']}, "
        f"target_match={prototype_alignment_summary['target_prototypes']['assigned_cluster_match']} / "
        f"{prototype_alignment_summary['target_prototypes']['total']}"
    )
    print(
        f"Planning plot summary: nodes={planning_plot_graph.number_of_nodes()}, "
        f"edges={planning_plot_graph.number_of_edges()}, "
        f"edge_types={dict(planning_edge_type_counts)}"
    )
    print(
        f"Goal-reachable planning nodes kept: {len(goal_focus_plot_node_ids)} plot nodes "
        f"({len(goal_focus_subgoal_node_ids)} cluster nodes, start_nodes={len(goal_focus_start_node_ids)}); "
        f"merged={bool(goal_focus_goals_merged)}; components={goal_focus_component_goal_sets}"
    )
    print(f"Planning plot clusters: {len(plot_cluster_ids)} / {len(subgoal_nodes)}")
    print(f"Saved pickle: {output_pkl}")
    if combined_png is None:
        print("Skipped planning PNG: combined_png=None")
    else:
        print(f"Saved planning PNG: {combined_png}")

    return {
        "TOPK_STATE_PROTOTYPES": int(topk_state_prototypes),
        "TOPK_EDGE_ACTIONS": int(topk_edge_actions),
        "ENABLE_TE_FILTERING": stage_flags["enable_te_filtering"],
        "ENABLE_SCC_STITCHING": stage_flags["enable_scc_stitching"],
        "COLLAPSE_START_STATES": start_mode["collapse_start_states"],
        "USE_TERMINAL_PROTOTYPE_SUBGOALS_AS_GOAL_NODES": goal_mode["use_terminal_prototype_subgoals_as_goal_nodes"],
        "REQUESTED_USE_TERMINAL_PROTOTYPE_SUBGOALS_AS_GOAL_NODES": goal_mode[
            "requested_use_terminal_prototype_subgoals_as_goal_nodes"
        ],
        "H_CLUSTER": float(h_cluster),
        "H_REACH": float(h_reach),
        "MAX_CLUSTERS": None if max_clusters is None else int(max_clusters),
        "CLUSTER_BUDGET_TUNING": cluster_tuning_trace,
        "TE_THRESHOLD": float(te_threshold),
        "TE_STEP_HORIZON": int(te_step_horizon),
        "PLANNING_CUTOFF": float(planning_cutoff),
        "MAX_AUTO_THRESH_STATES": int(max_auto_thresh_states),
        "TERMINAL_GOAL_MIN_PROTOTYPE_COUNT": int(terminal_goal_min_prototype_count),
        "TERMINAL_GOAL_MIN_MEMBER_FRAC": float(terminal_goal_min_member_frac),
        "GRAPH_BATCH_SIZE": int(graph_batch_size),
        "PROTOTYPE_SEARCH_BLOCK": int(prototype_search_block),
        "PAIR_BLOCK": int(pair_block),
        "ASSIGNMENT_PROTOTYPE_TOPK": int(assignment_prototype_topk),
        "PLANNING_PROTOTYPE_TOPK": int(planning_prototype_topk),
        "PROTOTYPE_SUPPORT_SAMPLE_SIZE": int(prototype_support_sample_size),
        "PLOT_CLUSTER_LIMIT": int(plot_cluster_limit),
        "FIGSIZE_SINGLE": tuple(figsize_single),
        "FIGSIZE_COMBINED": tuple(figsize_combined),
        "OUTPUT_PKL": output_pkl,
        "GRAPH1_PNG": None,
        "GRAPH2_PNG": None,
        "COMBINED_PNG": combined_png,
        "PLANNING_PNG": combined_png,
        "START_NODE_ID": START_NODE_ID,
        "SEED": int(seed),
        "EDGE_LABEL_MAXLEN": int(edge_label_maxlen),
        "STORE_MEMBER_METADATA": bool(store_member_metadata),
        "state_latents": state_latents,
        "state_index": state_index,
        "transition_index": transition_index,
        "prototype_alignment_summary": prototype_alignment_summary,
        "graph2_gate_counts": dict(graph2_gate_counts),
        "NUM_STATES": int(num_states),
        "NUM_HEADS": int(num_heads),
        "LATENT_DIM": int(latent_dim),
        "stage_flags": stage_flags,
        "start_mode": start_mode,
        "goal_mode": goal_mode,
        "threshold_notes": threshold_notes,
        "trajectory_ranges": trajectory_ranges,
        "te_summary": te_summary,
        "te_filtered_state_indices": te_filtered_state_indices,
        "te_mask": te_mask,
        "te_scores": te_scores,
        "clusters": cluster_records,
        "state_to_cluster": state_to_cluster,
        "state_to_cluster_prototype_distance": state_to_cluster_prototype_distance,
        "start_state_indices": start_state_indices,
        "start_cluster_counts": dict(start_cluster_counts),
        "raw_start_cluster_counts": dict(raw_start_cluster_counts),
        "plot_start_cluster_counts": plot_start_cluster_counts,
        "start_node_meta": start_node_meta,
        "start_edge_meta": start_edge_meta,
        "subgoal_nodes": subgoal_nodes,
        "plot_cluster_ids": plot_cluster_ids,
        "plot_cluster_set": plot_cluster_set,
        "plot_node_ids": plot_node_ids,
        "subgoal_nodes_plot": subgoal_nodes_plot,
        "node_ids": node_ids,
        "node_sizes": node_sizes,
        "cluster_id_to_pos": cluster_id_to_pos,
        "goal_node_ids": goal_node_ids,
        "goal_node_labels": goal_node_labels,
        "goal_node_buckets_by_node": goal_node_buckets_by_node,
        "goal_node_ids_by_label": goal_node_ids_by_label,
        "goal_node_terminal_prototypes": goal_node_terminal_prototypes,
        "goal_node_terminal_state_indices": goal_node_terminal_state_indices,
        "goal_node_terminal_state_counts": goal_node_terminal_state_counts,
        "goal_latents_by_node": goal_latents_by_node,
        "graph1_adj": graph1_adj,
        "graph1_edge_meta": graph1_edge_meta,
        "graph1_goal_edge_meta": graph1_goal_edge_meta,
        "graph2_adj": graph2_adj,
        "graph2_edge_meta": graph2_edge_meta,
        "graph2_goal_edge_meta": graph2_goal_edge_meta,
        "G1": g1,
        "G2": g2,
        "union_adj": union_adj,
        "G_union": g_union,
        "union_goal_edge_meta": union_goal_edge_meta,
        "G_union_goal_aug": g_union_goal_aug,
        "goal_focus_components": goal_focus_components,
        "goal_focus_node_ids": goal_focus_node_ids,
        "goal_focus_plot_node_ids": goal_focus_plot_node_ids,
        "goal_focus_start_node_ids": goal_focus_start_node_ids,
        "goal_focus_has_start": bool(goal_focus_has_start),
        "goal_focus_subgoal_node_ids": goal_focus_subgoal_node_ids,
        "goal_focus_cluster_ids": goal_focus_cluster_ids,
        "goal_focus_subgoal_nodes_plot": goal_focus_subgoal_nodes_plot,
        "graph1_goal_edge_meta_focus": graph1_goal_edge_meta_focus,
        "graph2_goal_edge_meta_focus": graph2_goal_edge_meta_focus,
        "G1_goal_focus": g1_goal_focus,
        "G2_goal_focus": g2_goal_focus,
        "goal_focus_component_goal_sets": goal_focus_component_goal_sets,
        "goal_focus_goals_merged": bool(goal_focus_goals_merged),
        "pos": pos,
        "goal_focus_pos": goal_focus_pos,
        "planning_node_ids": planning_node_ids if goal_mode["goal_nodes_are_subgoals"] else planning_node_ids + goal_node_ids,
        "planning_node_sizes": planning_node_sizes,
        "planning_node_prototype_state_indices": planning_node_prototype_state_indices,
        "planning_prototype_distance_matrix": planning_prototype_distance_matrix,
        "planning_pdist": planning_pdist,
        "planning_adj_raw": planning_adj_raw,
        "planning_adj_stitched": planning_adj_stitched,
        "planning_prototype_edge_meta_raw": planning_prototype_edge_meta_raw,
        "planning_prototype_edge_meta": planning_prototype_edge_meta,
        "planning_edge_meta_raw": planning_edge_meta_raw,
        "planning_edge_meta": planning_edge_meta,
        "planning_stitch_records": planning_stitch_records,
        "planning_stitch_summary": planning_stitch_summary,
        "planning_graph_raw": planning_graph_raw,
        "planning_graph": planning_graph,
        "planning_graph_goal_aug": planning_graph_goal_aug,
        "planning_goal_graphs": planning_goal_graphs,
        "planning_goal_edge_meta": planning_goal_edge_meta,
        "planning_goal_attachment_thresholds": planning_goal_attachment_thresholds,
        "planning_goal_shortest_paths": planning_goal_shortest_paths,
        "planning_goal_shortest_path_distances": planning_goal_shortest_path_distances,
        "planning_goal_shortest_paths_by_label": planning_goal_shortest_paths_by_label,
        "planning_goal_shortest_path_distances_by_label": planning_goal_shortest_path_distances_by_label,
        "planning_goal_best_node_by_label": planning_goal_best_node_by_label,
        "planning_plot_graph": planning_plot_graph,
        "planning_plot_node_ids": planning_plot_node_ids,
        "planning_plot_pos": pos,
        "planning_plot_edge_type_counts": dict(planning_edge_type_counts),
        "graph_dump": graph_dump,
    }


GRAPH_STAGE_FLAGS = {
    "enable_te_filtering": True,
    # SCC stitching adds two-way edges; reverse edges are never inferred from the directed distance.
    "enable_scc_stitching": False,
}

GRAPH_STRUCTURE = {
    "topk_state_prototypes": 20,
    "topk_edge_actions": 20,
    "planning_prototype_topk": 10,
    "collapse_start_states": False,
    "use_terminal_prototype_subgoals_as_goal_nodes": True,
    "plot_cluster_limit": 200,
    "store_member_metadata": False,
}

GRAPH_RUNTIME = {
    "max_auto_thresh_states": 2000,
    "graph_batch_size": 128,
    "centroid_search_block": 512,
    "pair_block": 256,
    "seed": 42,
}


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def agent_model_signature(agent: Any) -> dict[str, Any]:
    config = getattr(agent, "config", {})
    distance_type = (
        agent.distance_type_name()
        if hasattr(agent, "distance_type_name")
        else str(_config_value(config, "distance_type", "cosine"))
    )
    signature: dict[str, Any] = {
        "agent_class": f"{type(agent).__module__}.{type(agent).__qualname__}",
        "distance_type": str(distance_type),
        "latent_dim": int(_config_value(config, "latent_dim", 0)),
    }
    if str(distance_type) == "mrn":
        quasimetric = getattr(getattr(agent, "network", None), "quasimetric", None)
        signature.update(
            {
                "mrn_class": (
                    f"{type(quasimetric).__module__}.{type(quasimetric).__qualname__}"
                    if quasimetric is not None
                    else None
                ),
                "mrn_guaranteed_quasimetric": bool(
                    getattr(quasimetric, "guaranteed_quasimetric", False)
                ),
                "mrn_sym_p": float(_config_value(config, "mrn_sym_p", 0.0)),
                "mrn_projection_hidden_dim": int(
                    _config_value(config, "mrn_projection_hidden_dim", 0)
                ),
                "mrn_projection_dim": int(_config_value(config, "mrn_projection_dim", 0)),
            }
        )
    return signature


def _normalize_domain_name(value: Any) -> str:
    domain = " ".join(str(value or "").strip().split()).lower()
    return domain if domain else UNKNOWN_DOMAIN


def _extract_domain_from_sectioned_text(text: Any) -> str | None:
    raw_text = str(text or "")
    matches = list(SECTION_PATTERN.finditer(raw_text))
    for idx, match in enumerate(matches):
        section_name = " ".join(match.group(1).strip().split()).lower()
        if section_name != "domain":
            continue
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        section_value = " ".join(raw_text[start:end].split())
        if section_value:
            return _normalize_domain_name(section_value)
    return None


def extract_target_domain(sample: dict[str, Any]) -> str:
    sample_dict = sample if isinstance(sample, dict) else {}
    label = sample_dict.get("label", {})
    label = label if isinstance(label, dict) else {}

    direct_candidates = [
        sample_dict.get("target_domain"),
        sample_dict.get("domain"),
        label.get("target_domain"),
        label.get("domain"),
        label.get("target_topic"),
    ]
    for candidate in direct_candidates:
        normalized = _normalize_domain_name(candidate)
        if normalized != UNKNOWN_DOMAIN:
            return normalized

    states = sample_dict.get("states", [])
    states = states if isinstance(states, list) else []
    for state in states:
        if not isinstance(state, dict):
            continue
        for key in ("target_domain", "domain"):
            normalized = _normalize_domain_name(state.get(key))
            if normalized != UNKNOWN_DOMAIN:
                return normalized
        text_domain = _extract_domain_from_sectioned_text(state.get("text", ""))
        if text_domain is not None:
            return text_domain

    return UNKNOWN_DOMAIN


def split_samples_by_target_domain(
    samples: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    subsets: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        domain = extract_target_domain(sample)
        subsets.setdefault(domain, []).append(sample)
    return subsets


def _sanitize_domain_for_filename(domain: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(domain).lower()).strip("_")
    return normalized or UNKNOWN_DOMAIN


def with_domain_suffix(path: Path, domain: str) -> Path:
    domain_token = _sanitize_domain_for_filename(domain)
    return path.with_name(f"{path.stem}_{domain_token}{path.suffix}")


class _EncoderNetwork:
    """`network.psi` of the legacy agent: here the MRN latent [phi; psi] as a single head."""

    def __init__(self, head) -> None:
        self.head = head

    def psi(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 3:
            # Runtime features are (batch, seq_len=1, dim) windows of a single state.
            if z.shape[1] != 1:
                raise ValueError(f"Expected unigram state windows, got shape {tuple(z.shape)}.")
            z = z[:, 0, :]
        return self.head.encode(z)


class MRNAgentAdapter:
    """The agent API the graph builder expects, backed by the MRN reachability head."""

    def __init__(self, head, *, c_step: float) -> None:
        self.head = head
        self.network = _EncoderNetwork(head)
        self.config = {
            "td_step_penalty": float(c_step),
            "distance_type": "mrn",
            "latent_dim": 2 * int(head.config.latent_dim),
        }
        self.device = next(head.parameters()).device

    def to_device(self, device) -> None:
        self.head.to(device)
        self.device = torch.device(device)

    def eval(self):
        self.head.eval()
        return self

    def distance_type_name(self) -> str:
        return "mrn"

    def distance(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        return self.head.distance_encoded(left, right)


def corpus_to_graph_samples(corpus: list[dict[str, Any]], matrix: np.ndarray) -> list[dict[str, Any]]:
    """Legacy sample layout with one embedding vector per state (`feats`)."""
    samples: list[dict[str, Any]] = []
    offset = 0
    for dialogue in corpus:
        states = []
        for index, state in enumerate(dialogue["states"]):
            states.append(
                {
                    "t": state.get("t", index),
                    "text": state.get("text", ""),
                    "feats": np.asarray(matrix[offset + index], dtype=np.float32),
                }
            )
        offset += len(dialogue["states"])
        samples.append(
            {
                "dialogue_id": dialogue["dialogue_id"],
                "label": dialogue.get("label", {}),
                "T": dialogue["T"],
                "states": states,
                "actions": dialogue.get("actions", []),
            }
        )
    return samples


def build_domain_graphs(
    *,
    head,
    corpus: list[dict[str, Any]],
    matrix: np.ndarray,
    h_edge: float,
    c_step: float,
    out_dir: Path,
    name: str = "carp_graph",
    device: str = "cuda",
    domains: list[str] | None = None,
    checkpoint_sha256: str | None = None,
    cluster_radius: float | None = None,
) -> dict[str, str]:
    """One planning graph per target domain: cluster radius H_edge/2 (unless given), edge cutoff H_edge."""
    cluster_radius = float(h_edge) / 2.0 if cluster_radius is None else float(cluster_radius)
    agent = MRNAgentAdapter(head, c_step=c_step)
    samples_by_domain = split_samples_by_target_domain(corpus_to_graph_samples(corpus, matrix))
    selected = sorted(samples_by_domain) if not domains else list(domains)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    for domain in selected:
        output_pkl = with_domain_suffix(out_dir / f"{name}.pkl", domain)
        print(f"Building target-domain graph `{domain}` with {len(samples_by_domain[domain])} dialogues -> {output_pkl}")
        with torch.no_grad():
            _build_one_domain_graph(
                agent, samples_by_domain[domain], domain, h_edge, cluster_radius, output_pkl, device, checkpoint_sha256
            )
        outputs[domain] = str(output_pkl)
    write_runtime_samples(corpus, matrix, out_dir / "graph_samples.pkl")
    return outputs


def observed_transition_node_distances(graph_dump: dict[str, Any]) -> np.ndarray:
    """Node distance D(u, v) for each observed transition s_t in u -> s_{t+1} in v with u != v."""
    node_ids = [str(node_id) for node_id in graph_dump["planning_node_ids"]]
    position = {node_id: idx for idx, node_id in enumerate(node_ids)}
    distances = np.asarray(graph_dump["planning_prototype_distance_matrix"], dtype=np.float64)
    by_dialogue: dict[str, list[dict[str, Any]]] = {}
    for state in graph_dump["state_index"]:
        by_dialogue.setdefault(str(state["dialogue_id"]), []).append(state)
    values = []
    for states in by_dialogue.values():
        states.sort(key=lambda state: int(state["t"]))
        for current, following in zip(states, states[1:], strict=False):
            source = position.get(str(current.get("cluster_node_id")))
            target = position.get(str(following.get("cluster_node_id")))
            if source is not None and target is not None and source != target:
                values.append(distances[source, target])
    return np.asarray(values, dtype=np.float64)


def write_runtime_samples(corpus: list[dict[str, Any]], matrix: np.ndarray, path: Path) -> None:
    """Samples that online retrieval resolves prototypes against; `feats` are (seq_len=1, dim) windows."""
    samples = corpus_to_graph_samples(corpus, matrix)
    for sample in samples:
        for state in sample["states"]:
            state["feats"] = state["feats"][None, :]
    with Path(path).open("wb") as handle:
        pickle.dump(samples, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _build_one_domain_graph(
    agent, domain_samples, domain, h_edge, cluster_radius, output_pkl, device, checkpoint_sha256
) -> None:
    build_quasi_gas_graphs(
        agent=agent,
        graph_samples=domain_samples,
        graph_samples_name=f"sim:{domain}",
        h_cluster=float(cluster_radius),
        h_reach=float(h_edge),
        max_clusters=None,
        **GRAPH_STAGE_FLAGS,
        **GRAPH_STRUCTURE,
        **GRAPH_RUNTIME,
        figsize_single=(12, 10),
        figsize_combined=(22, 10),
        output_pkl=str(output_pkl),
        combined_png=None,
        edge_label_maxlen=24,
        device=device,
        checkpoint_sha256=checkpoint_sha256,
    )
