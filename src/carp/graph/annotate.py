from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pickle
import re
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import networkx as nx

from ..llm.vllm_client import VllmClient, resolve_generation_model
from .view import build_planning_graph, build_prototype_view, get_subgoal_map


def map_reasoning_effort(*, thinking_budget: int | None, thinking_level: str | None) -> dict[str, str] | None:
    """A zero thinking budget disables reasoning (legacy request settings)."""
    if thinking_level is not None:
        return {"effort": str(thinking_level)}
    if thinking_budget is not None and int(thinking_budget) <= 0:
        return {"effort": "none"}
    return None


class VllmAnnotationClient:
    """Target of `client_factory(api_key=...)`; the local vLLM server needs no key."""

    execution_mode = "vllm_local"

    def __init__(self, api_key: str | None = None, **_: Any) -> None:
        self._client = VllmClient(max_retries=2, retry_backoff_seconds=2.0, default_timeout_seconds=600.0)

    def generate_text(self, prompt: str, model: str | None = None, **kwargs: Any) -> str:
        return self._client.generate_text(prompt, model, **kwargs)


DEFAULT_MODEL_NAME = "Qwen/Qwen3.5-9B"
DEFAULT_THINKING_LEVEL = "none"
GENERATION_BACKENDS = ("vllm",)
DEFAULT_GENERATION_BACKEND = "vllm"
# Manifests written before generation_backend was recorded used the local backend.
LEGACY_MANIFEST_GENERATION_BACKEND = "vllm"
DEFAULT_GOAL_LABEL = "goal_pos"
DEFAULT_TOP_K = 5
DEFAULT_REQUEST_SHARD_SIZE = 100
DEFAULT_POLL_SECONDS = 30
DEFAULT_NODE_MAX_OUTPUT_TOKENS = 3072
DEFAULT_PATH_MAX_OUTPUT_TOKENS = 6144
LOCAL_REQUEST_API_RETRY_ATTEMPTS = 2
LOCAL_REQUEST_API_RETRY_BACKOFF_SECONDS = 1.0
NODE_PROGRESS_STAGES = ("opening", "grounding", "proposal", "refinement", "uptake", "goal", "mixed")
NODE_USER_STANCES = ("exploring", "receptive", "resistant", "accepting", "terminal", "mixed")
NODE_CONFIDENCE_LEVELS = ("high", "medium", "low")
ANNOTATION_SCHEMA_VERSION = "carp_path_annotation_v1"
PATH_REGRESSION_STEP_PENALTY = 0.05
PATH_REGRESSION_MAGNITUDE_PENALTY = 0.01
PROTOTYPE_DIVERSITY_DISTANCE_BONUS = 0.003
RUN_MANIFEST_NAME = "run_manifest.json"
PATH_MANIFEST_NAME = "path_manifest.jsonl"
NODE_ANNOTATIONS_NAME = "node_annotations.jsonl"
PATH_GUIDANCE_NAME = "path_guidance.jsonl"
TERMINAL_BATCH_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PAUSED",
}
RETRYABLE_BATCH_STATES = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


def normalize_generation_backend(value: str | None) -> str:
    normalized = str(value or DEFAULT_GENERATION_BACKEND).strip().lower()
    aliases = {
        "vllm": "vllm",
        "local": "vllm",
    }
    backend = aliases.get(normalized)
    if backend is None:
        raise ValueError(
            f"Unsupported generation backend {value!r}; expected one of {GENERATION_BACKENDS}."
        )
    return backend


def resolve_backend_model_name(model_name: str | None, generation_backend: str) -> str:
    normalize_generation_backend(generation_backend)
    return resolve_generation_model(model_name or DEFAULT_MODEL_NAME)


@dataclass(frozen=True)
class PathPlanRecord:
    annotation_version: str
    source_node_id: str
    goal_label: str
    goal_node_id: str
    path_node_ids: list[str]
    num_hops: int
    path_distance: float
    path_selection_score: float
    path_stage_proxy: list[int]


@dataclass(frozen=True)
class RunPaths:
    run_dir: Path
    request_root: Path
    result_root: Path
    node_request_dir: Path
    path_request_dir: Path
    node_result_dir: Path
    path_result_dir: Path
    run_manifest_path: Path
    path_manifest_path: Path
    node_annotations_path: Path
    path_guidance_path: Path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def batch_artifact_token() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def build_stage_request_filename(stage: str, *, batch_token: str, shard_idx: int) -> str:
    batch_token = str(batch_token).strip()
    if not batch_token:
        raise ValueError("batch_token must be non-empty.")
    return f"{stage}_batch_requests_{batch_token}_{int(shard_idx):03d}.jsonl"


def result_filename_for_request(request_file: Path) -> str:
    return f"{request_file.stem.replace('requests', 'output')}.jsonl"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    ensure_parent(path)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
    return records


def resolve_run_paths(graph_path: Path, output_dir: Path | None = None) -> RunPaths:
    graph_path = graph_path.resolve()
    run_dir = (output_dir or (graph_path.parent.parent / "path_annotations" / graph_path.stem)).resolve()
    request_root = run_dir / "requests"
    result_root = run_dir / "results"
    node_request_dir = request_root / "nodes"
    path_request_dir = request_root / "paths"
    node_result_dir = result_root / "nodes"
    path_result_dir = result_root / "paths"
    for directory in (
        run_dir,
        request_root,
        result_root,
        node_request_dir,
        path_request_dir,
        node_result_dir,
        path_result_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return RunPaths(
        run_dir=run_dir,
        request_root=request_root,
        result_root=result_root,
        node_request_dir=node_request_dir,
        path_request_dir=path_request_dir,
        node_result_dir=node_result_dir,
        path_result_dir=path_result_dir,
        run_manifest_path=run_dir / RUN_MANIFEST_NAME,
        path_manifest_path=run_dir / PATH_MANIFEST_NAME,
        node_annotations_path=run_dir / NODE_ANNOTATIONS_NAME,
        path_guidance_path=run_dir / PATH_GUIDANCE_NAME,
    )


def load_graph_dump(graph_path: Path) -> dict[str, Any]:
    graph_path = graph_path.resolve()
    with graph_path.open("rb") as handle:
        return pickle.load(handle)


def get_planning_graph(graph_dump: dict[str, Any]) -> nx.DiGraph:
    graph = graph_dump.get("planning_plot_graph")
    if isinstance(graph, nx.DiGraph):
        return graph.copy()
    return build_planning_graph(graph_dump)


def node_sort_key(node_id: str) -> tuple[int, str]:
    if "_" not in node_id:
        return (10**9, node_id)
    suffix = node_id.rsplit("_", 1)[-1]
    if suffix.isdigit():
        return (int(suffix), node_id)
    return (10**9, node_id)


def extract_goal_labels(node: dict[str, Any]) -> list[str]:
    labels = node.get("goal_labels") or []
    if isinstance(labels, str):
        labels = [labels]
    normalized = []
    for label in labels:
        label_text = str(label).strip().lower()
        if label_text and label_text not in normalized:
            normalized.append(label_text)
    goal_label = str(node.get("goal_label", "")).strip().lower()
    if goal_label:
        for part in goal_label.split("/"):
            part = part.strip()
            if part and part not in normalized:
                normalized.append(part)
    return normalized


def build_state_index_map(graph_dump: dict[str, Any]) -> dict[int, dict[str, Any]]:
    state_map: dict[int, dict[str, Any]] = {}
    for state in graph_dump.get("state_index", []):
        state_map[int(state["state_latent_index"])] = state
    return state_map


def build_positive_goal_set(
    subgoal_map: dict[str, dict[str, Any]],
    graph_dump: dict[str, Any],
    component_nodes: set[str],
) -> set[str]:
    positive_goals = {
        node_id
        for node_id, node in subgoal_map.items()
        if node_id in component_nodes and "pos" in set(extract_goal_labels(node))
    }
    dump_goal_nodes = graph_dump.get("goal_node_ids_by_label", {}).get("pos", []) or []
    positive_goals.update(str(node_id) for node_id in dump_goal_nodes if str(node_id) in component_nodes)
    return positive_goals


def multi_source_positive_goal_paths(
    planning_graph: nx.DiGraph,
    positive_goals: set[str],
) -> tuple[dict[str, float], dict[str, list[str]], dict[str, str]]:
    if not positive_goals:
        return {}, {}, {}
    reverse_graph = planning_graph.reverse(copy=False)
    lengths, raw_paths = nx.multi_source_dijkstra(reverse_graph, sources=sorted(positive_goals), weight="weight")
    distances: dict[str, float] = {}
    paths: dict[str, list[str]] = {}
    best_nodes: dict[str, str] = {}
    for node_id, reverse_path in raw_paths.items():
        node_key = str(node_id)
        forward_path = [str(path_node_id) for path_node_id in reversed(reverse_path)]
        if not forward_path:
            continue
        distances[node_key] = float(lengths[node_id])
        paths[node_key] = forward_path
        best_nodes[node_key] = forward_path[-1]
    return distances, paths, best_nodes


def validate_cached_positive_goal_paths(
    graph_dump: dict[str, Any],
    subgoal_map: dict[str, dict[str, Any]],
    planning_graph: nx.DiGraph,
) -> tuple[dict[str, float], dict[str, list[str]], dict[str, str], dict[str, Any]]:
    component_nodes = {str(node_id) for node_id in planning_graph.nodes}
    positive_goals = build_positive_goal_set(subgoal_map, graph_dump, component_nodes)
    if not positive_goals:
        raise ValueError("No positive goal nodes were found in the planning graph.")

    recomputed_distances, recomputed_paths, recomputed_best_nodes = multi_source_positive_goal_paths(
        planning_graph,
        positive_goals,
    )

    cached_paths_raw = graph_dump.get("planning_goal_shortest_paths_by_label", {}).get(DEFAULT_GOAL_LABEL, {}) or {}
    cached_dists_raw = (
        graph_dump.get("planning_goal_shortest_path_distances_by_label", {}).get(DEFAULT_GOAL_LABEL, {}) or {}
    )
    cached_best_raw = graph_dump.get("planning_goal_best_node_by_label", {}).get(DEFAULT_GOAL_LABEL, {}) or {}

    cached_paths: dict[str, list[str]] = {}
    cached_distances: dict[str, float] = {}
    cached_best_nodes: dict[str, str] = {}
    for node_id in component_nodes:
        raw_path = cached_paths_raw.get(node_id)
        raw_dist = cached_dists_raw.get(node_id)
        raw_best = cached_best_raw.get(node_id)
        if raw_path is None or raw_dist is None:
            continue
        path = [str(path_node_id) for path_node_id in raw_path if str(path_node_id) in component_nodes]
        if not path:
            continue
        cached_paths[node_id] = path
        cached_distances[node_id] = float(raw_dist)
        cached_best_nodes[node_id] = str(raw_best) if raw_best is not None else path[-1]

    missing_nodes = sorted(component_nodes - set(cached_paths))
    distance_mismatches: list[str] = []
    path_mismatches: list[str] = []
    bad_goal_nodes: list[str] = []

    for node_id in sorted(component_nodes):
        cached_path = cached_paths.get(node_id)
        cached_distance = cached_distances.get(node_id)
        if cached_path is None or cached_distance is None:
            continue
        recomputed_path = recomputed_paths.get(node_id)
        recomputed_distance = recomputed_distances.get(node_id)
        if recomputed_path is None or recomputed_distance is None:
            path_mismatches.append(node_id)
            continue
        if cached_path != recomputed_path:
            path_mismatches.append(node_id)
        if not math.isclose(float(cached_distance), float(recomputed_distance), rel_tol=0.0, abs_tol=1e-12):
            distance_mismatches.append(node_id)
        goal_node_id = cached_path[-1]
        node_goal_labels = set(extract_goal_labels(subgoal_map[goal_node_id]))
        if "pos" not in node_goal_labels:
            bad_goal_nodes.append(node_id)

    use_cached = not missing_nodes and not distance_mismatches and not path_mismatches and not bad_goal_nodes
    selected_distances = cached_distances if use_cached else recomputed_distances
    selected_paths = cached_paths if use_cached else recomputed_paths
    selected_best_nodes = cached_best_nodes if use_cached else recomputed_best_nodes
    validation = {
        "positive_goal_count": int(len(positive_goals)),
        "mixed_positive_goal_count": int(
            sum("neg" in set(extract_goal_labels(subgoal_map[node_id])) for node_id in positive_goals)
        ),
        "component_node_count": int(len(component_nodes)),
        "cached_path_count": int(len(cached_paths)),
        "recomputed_path_count": int(len(recomputed_paths)),
        "missing_nodes": missing_nodes[:50],
        "missing_node_count": int(len(missing_nodes)),
        "distance_mismatch_examples": distance_mismatches[:50],
        "distance_mismatch_count": int(len(distance_mismatches)),
        "path_mismatch_examples": path_mismatches[:50],
        "path_mismatch_count": int(len(path_mismatches)),
        "bad_goal_node_examples": bad_goal_nodes[:50],
        "bad_goal_node_count": int(len(bad_goal_nodes)),
        "used_cached_paths": bool(use_cached),
        "fallback_reason": None if use_cached else "cached goal_pos paths were missing or mismatched recomputed Dijkstra paths",
    }
    return selected_distances, selected_paths, selected_best_nodes, validation


def _prototype_distance(proto: dict[str, Any]) -> float:
    try:
        return float(proto.get("cluster_support_distance", proto.get("distance", 0.0)))
    except (TypeError, ValueError):
        return float("inf")


def _prototype_rank(proto: dict[str, Any]) -> tuple[int, int]:
    rank = proto.get("prototype_rank")
    try:
        return (0, int(rank))
    except (TypeError, ValueError):
        return (1, 10**9)


def _prototype_signature(proto: dict[str, Any]) -> str:
    try:
        view = build_prototype_view(proto)
    except Exception:
        return f"state_idx::{proto.get('state_latent_index', '')}"
    final_turns = [str(turn).strip().lower() for turn in view.final_turns if str(turn).strip()]
    if final_turns:
        return " || ".join(final_turns)
    return f"state_idx::{proto.get('state_latent_index', '')}"


def _prototype_metadata(proto: dict[str, Any]) -> dict[str, str]:
    try:
        view = build_prototype_view(proto)
    except Exception:
        return {
            "bucket": str(proto.get("bucket", "unknown")).strip().lower() or "unknown",
            "accepted_target_item": str((proto.get("label") or {}).get("accepted_target_item", "unknown")).strip().lower()
            or "unknown",
            "domain": "unknown",
        }
    return {
        "bucket": str(view.bucket).strip().lower() or "unknown",
        "accepted_target_item": str(view.accepted_target_item).strip().lower() or "unknown",
        "domain": str(view.domain).strip().lower() or "unknown",
    }


def _prototype_selection_cost(
    candidate: dict[str, Any],
    *,
    seen_buckets: set[str],
    seen_acceptance: set[str],
    seen_domains: set[str],
) -> tuple[float, int, int, int]:
    novelty = int(candidate["bucket"] not in seen_buckets) + int(
        candidate["accepted_target_item"] not in seen_acceptance
    ) + int(candidate["domain"] not in seen_domains)
    distance = float(candidate["distance"]) - (PROTOTYPE_DIVERSITY_DISTANCE_BONUS * float(novelty))
    rank_missing, rank_value = _prototype_rank(candidate["proto"])
    return (distance, rank_missing, rank_value, int(candidate["state_latent_index"]))


def _counter_to_sorted_dict(counter: Counter[str]) -> dict[str, int]:
    return {key: int(counter[key]) for key in sorted(counter)}


def node_stage_proxy_value(node: dict[str, Any]) -> int:
    try:
        return int(node.get("dominant_t", -1))
    except (TypeError, ValueError):
        return -1


def build_path_stage_proxy(path_node_ids: list[str], subgoal_map: dict[str, dict[str, Any]]) -> list[int]:
    proxies: list[int] = []
    for node_id in path_node_ids:
        node = subgoal_map.get(str(node_id), {})
        proxies.append(node_stage_proxy_value(node))
    return proxies


def stage_proxy_regression_stats(stage_proxy: list[int]) -> tuple[int, int]:
    regression_count = 0
    regression_magnitude = 0
    previous_value: int | None = None
    for value in stage_proxy:
        if int(value) < 0:
            continue
        if previous_value is not None and int(value) < int(previous_value):
            regression_count += 1
            regression_magnitude += int(previous_value) - int(value)
        previous_value = int(value)
    return regression_count, regression_magnitude


def score_path_candidate(path_distance: float, stage_proxy: list[int]) -> float:
    regression_count, regression_magnitude = stage_proxy_regression_stats(stage_proxy)
    return float(path_distance) + (
        PATH_REGRESSION_STEP_PENALTY * float(regression_count)
    ) + (
        PATH_REGRESSION_MAGNITUDE_PENALTY * float(regression_magnitude)
    )


def candidate_positive_goal_paths(
    planning_graph: nx.DiGraph,
    source_node_id: str,
    positive_goals: set[str],
) -> list[dict[str, Any]]:
    if source_node_id not in planning_graph:
        return []
    lengths, raw_paths = nx.single_source_dijkstra(planning_graph, source=source_node_id, weight="weight")
    candidates: list[dict[str, Any]] = []
    for goal_node_id in sorted(positive_goals, key=node_sort_key):
        if goal_node_id not in raw_paths:
            continue
        node_ids = [str(node_id) for node_id in raw_paths[goal_node_id]]
        if not node_ids:
            continue
        candidates.append(
            {
                "source_node_id": source_node_id,
                "goal_node_id": str(goal_node_id),
                "path_node_ids": node_ids,
                "path_distance": float(lengths[goal_node_id]),
            }
        )
    return candidates


def compute_path_distance(planning_graph: nx.DiGraph, path_node_ids: list[str]) -> float | None:
    if len(path_node_ids) <= 1:
        return 0.0
    total = 0.0
    for source_id, target_id in zip(path_node_ids[:-1], path_node_ids[1:]):
        edge = planning_graph.get_edge_data(source_id, target_id)
        if not isinstance(edge, dict):
            return None
        try:
            total += float(edge.get("weight", 1.0))
        except (TypeError, ValueError):
            return None
    return float(total)


def sort_prototypes(prototypes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _prototype_key(proto: dict[str, Any], idx: int) -> tuple[int, int]:
        rank = proto.get("prototype_rank")
        try:
            return (0, int(rank))
        except (TypeError, ValueError):
            return (1, idx)

    return [proto for _, proto in sorted(enumerate(prototypes), key=lambda pair: _prototype_key(pair[1], pair[0]))]


def make_fallback_prototype(state_meta: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        "state_latent_index": int(state_meta["state_latent_index"]),
        "prototype_rank": int(rank),
        "distance": 0.0,
        "cluster_support_distance": 0.0,
        "dialogue_id": state_meta.get("dialogue_id"),
        "t": state_meta.get("t"),
        "bucket": state_meta.get("bucket"),
        "text": state_meta.get("text"),
        "label": state_meta.get("label"),
    }


def gather_node_prototypes(
    node_id: str,
    node: dict[str, Any],
    state_by_idx: dict[int, dict[str, Any]],
    *,
    top_k: int,
) -> tuple[list[dict[str, Any]], str]:
    sorted_topk = sort_prototypes(list(node.get("topk_state_prototypes") or []))
    selected: list[dict[str, Any]] = []
    seen_state_indices: set[int] = set()
    member_state_indices: set[int] = set()
    for idx in node.get("members", []) or []:
        try:
            member_state_indices.add(int(idx))
        except (TypeError, ValueError):
            continue

    candidate_rows: list[dict[str, Any]] = []
    for proto in sorted_topk:
        try:
            state_idx = int(proto["state_latent_index"])
        except (KeyError, TypeError, ValueError):
            continue
        state_meta = state_by_idx.get(state_idx)
        if state_meta is None:
            continue
        if str(state_meta.get("cluster_node_id")) != node_id and state_idx not in member_state_indices:
            continue
        metadata = _prototype_metadata(proto)
        candidate_rows.append(
            {
                "proto": dict(proto),
                "state_latent_index": state_idx,
                "distance": _prototype_distance(proto),
                "signature": _prototype_signature(proto),
                "bucket": metadata["bucket"],
                "accepted_target_item": metadata["accepted_target_item"],
                "domain": metadata["domain"],
            }
        )

    candidate_rows = sorted(
        candidate_rows,
        key=lambda row: (
            _prototype_rank(row["proto"])[0],
            _prototype_rank(row["proto"])[1],
            float(row["distance"]),
            int(row["state_latent_index"]),
        ),
    )
    deduped_candidates: list[dict[str, Any]] = []
    seen_signatures: set[str] = set()
    for row in candidate_rows:
        signature = str(row["signature"])
        if signature in seen_signatures:
            continue
        seen_signatures.add(signature)
        deduped_candidates.append(row)

    seen_buckets: set[str] = set()
    seen_acceptance: set[str] = set()
    seen_domains: set[str] = set()
    while deduped_candidates and len(selected) < top_k:
        best_idx = min(
            range(len(deduped_candidates)),
            key=lambda idx: _prototype_selection_cost(
                deduped_candidates[idx],
                seen_buckets=seen_buckets,
                seen_acceptance=seen_acceptance,
                seen_domains=seen_domains,
            ),
        )
        best = deduped_candidates.pop(best_idx)
        state_idx = int(best["state_latent_index"])
        selected.append(dict(best["proto"]))
        seen_state_indices.add(state_idx)
        seen_buckets.add(str(best["bucket"]))
        seen_acceptance.add(str(best["accepted_target_item"]))
        seen_domains.add(str(best["domain"]))

    if len(selected) >= top_k:
        return selected, "topk_state_prototypes"

    for member_idx in node.get("members", []) or []:
        try:
            state_idx = int(member_idx)
        except (TypeError, ValueError):
            continue
        if state_idx in seen_state_indices:
            continue
        state_meta = state_by_idx.get(state_idx)
        if state_meta is None:
            continue
        fallback_proto = make_fallback_prototype(state_meta, rank=len(selected) + 1)
        fallback_signature = _prototype_signature(fallback_proto)
        if fallback_signature in seen_signatures:
            continue
        seen_signatures.add(fallback_signature)
        selected.append(fallback_proto)
        seen_state_indices.add(state_idx)
        if len(selected) >= top_k:
            return selected, "members_fallback"

    return selected, "topk_state_prototypes" if sorted_topk else "members_fallback"


def compact_state_record(proto: dict[str, Any]) -> dict[str, Any]:
    view = build_prototype_view(proto)
    return {
        "prototype_rank": int(proto.get("prototype_rank", -1)),
        "state_latent_index": int(proto.get("state_latent_index", -1)),
        "distance": float(proto.get("cluster_support_distance", proto.get("distance", 0.0))),
        "dialogue_id": view.dialogue_id,
        "t": int(view.t),
        "bucket": view.bucket,
        "terminal_state": view.terminal_state,
        "accepted_target_item": view.accepted_target_item,
        "domain": view.domain,
        "target_item": view.target_item,
        "final_turns": list(view.final_turns),
    }


def _normalized_counter_value(value: Any, *, fallback: str = "unknown") -> str:
    normalized = " ".join(str(value or "").strip().lower().split())
    return normalized or fallback


def build_evidence_profile(evidence_states: Iterable[dict[str, Any]]) -> dict[str, Any]:
    states = [dict(state) for state in evidence_states]
    domains = [_normalized_counter_value(state.get("domain")) for state in states]
    buckets = [_normalized_counter_value(state.get("bucket")) for state in states]
    accepted = [_normalized_counter_value(state.get("accepted_target_item"), fallback="uncertain") for state in states]

    distances: list[float] = []
    for state in states:
        try:
            value = float(state.get("distance", 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            distances.append(value)

    return {
        "domain_count": int(len(set(domains))),
        "bucket_mix": dict(Counter(buckets)),
        "accepted_mix": dict(Counter(accepted)),
        "distance_spread": float(max(distances) - min(distances)) if distances else 0.0,
    }


def calibrate_node_confidence(model_confidence: str, evidence_profile: dict[str, Any] | None) -> str:
    confidence = str(model_confidence or "").strip().lower()
    if confidence not in NODE_CONFIDENCE_LEVELS:
        return "low"

    profile = evidence_profile or {}
    bucket_mix = profile.get("bucket_mix") if isinstance(profile.get("bucket_mix"), dict) else {}
    accepted_mix = profile.get("accepted_mix") if isinstance(profile.get("accepted_mix"), dict) else {}
    try:
        domain_count = int(profile.get("domain_count", 0))
    except (TypeError, ValueError):
        domain_count = 0
    try:
        distance_spread = float(profile.get("distance_spread", 0.0))
    except (TypeError, ValueError):
        distance_spread = 0.0

    heterogeneity = 0
    heterogeneity += int(domain_count > 1)
    heterogeneity += int(len([key for key, value in bucket_mix.items() if int(value) > 0]) > 1)
    heterogeneity += int(len([key for key, value in accepted_mix.items() if int(value) > 0]) > 1)
    heterogeneity += int(distance_spread > 0.08)

    if confidence == "high" and heterogeneity >= 3:
        return "low"
    if confidence == "high" and heterogeneity > 0:
        return "medium"
    if confidence == "medium" and heterogeneity >= 3:
        return "low"
    return confidence


def build_node_record(
    node_id: str,
    node: dict[str, Any],
    state_by_idx: dict[int, dict[str, Any]],
    *,
    top_k: int,
) -> dict[str, Any]:
    prototypes, evidence_source = gather_node_prototypes(node_id, node, state_by_idx, top_k=top_k)
    compact_states = [compact_state_record(proto) for proto in prototypes]
    return {
        "annotation_version": ANNOTATION_SCHEMA_VERSION,
        "node_id": node_id,
        "cluster_id": int(node.get("cluster_id", node_id.rsplit("_", 1)[-1])),
        "node_type": str(node.get("node_type", "subgoal")),
        "size": int(node.get("size", len(node.get("members", []) or []))),
        "start_state_count": int(node.get("start_state_count", 0)),
        "is_goal_node": bool(node.get("is_goal_node", False)),
        "goal_labels": extract_goal_labels(node),
        "dominant_t": int(node.get("dominant_t", -1)),
        "evidence_source": evidence_source,
        "evidence_state_count": int(len(compact_states)),
        "evidence_states": compact_states,
        "evidence_profile": build_evidence_profile(compact_states),
    }


def get_completed_record_ids(path: Path, id_field: str) -> set[str]:
    completed: set[str] = set()
    for record in read_jsonl(path):
        record_id = record.get(id_field)
        if record_id is None:
            continue
        if bool(record.get("annotation_parse_ok")):
            completed.add(str(record_id))
    return completed


def load_path_manifest(paths: RunPaths) -> list[dict[str, Any]]:
    return read_jsonl(paths.path_manifest_path)


def path_record_lookup(path_records: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(record["source_node_id"]): dict(record) for record in path_records}


def node_record_lookup_from_graph(
    graph_dump: dict[str, Any],
    required_node_ids: Iterable[str],
    *,
    top_k: int,
) -> dict[str, dict[str, Any]]:
    subgoal_map = get_subgoal_map(graph_dump)
    state_by_idx = build_state_index_map(graph_dump)
    lookup: dict[str, dict[str, Any]] = {}
    for node_id in sorted(set(str(node_id) for node_id in required_node_ids), key=node_sort_key):
        node = subgoal_map[node_id]
        lookup[node_id] = build_node_record(node_id, node, state_by_idx, top_k=top_k)
    return lookup


def load_node_annotations(paths: RunPaths) -> dict[str, dict[str, Any]]:
    records = read_jsonl(paths.node_annotations_path)
    return {str(record["node_id"]): record for record in records if record.get("node_id") is not None}


def stage_request_settings(stage: str) -> tuple[int, str]:
    if stage == "nodes":
        return DEFAULT_NODE_MAX_OUTPUT_TOKENS, "node"
    if stage == "paths":
        return DEFAULT_PATH_MAX_OUTPUT_TOKENS, "path"
    raise ValueError(f"Unsupported stage: {stage}")


def load_run_manifest(paths: RunPaths) -> dict[str, Any]:
    if not paths.run_manifest_path.exists():
        raise FileNotFoundError(f"Run manifest does not exist: {paths.run_manifest_path}")
    return load_json(paths.run_manifest_path)


def save_run_manifest(paths: RunPaths, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = utc_now_iso()
    write_json(paths.run_manifest_path, manifest)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_annotation_run(
    graph_path: Path,
    *,
    output_dir: Path | None = None,
    model_name: str | None = None,
    generation_backend: str = DEFAULT_GENERATION_BACKEND,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    goal_label: str = DEFAULT_GOAL_LABEL,
    top_k: int = DEFAULT_TOP_K,
    request_shard_size: int = DEFAULT_REQUEST_SHARD_SIZE,
    source_limit: int | None = None,
    local_request_max_retries: int = LOCAL_REQUEST_API_RETRY_ATTEMPTS,
    local_request_retry_backoff_seconds: float = LOCAL_REQUEST_API_RETRY_BACKOFF_SECONDS,
) -> dict[str, Any]:
    if goal_label != DEFAULT_GOAL_LABEL:
        raise ValueError(f"Only goal_label={DEFAULT_GOAL_LABEL!r} is currently supported.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    normalized_local_request_max_retries, normalized_local_request_retry_backoff_seconds = (
        validate_local_request_retry_settings(
            local_request_max_retries,
            local_request_retry_backoff_seconds,
        )
    )
    normalized_generation_backend = normalize_generation_backend(generation_backend)
    resolved_model_name = resolve_backend_model_name(model_name, normalized_generation_backend)
    normalized_thinking_level = str(thinking_level or DEFAULT_THINKING_LEVEL).strip() or DEFAULT_THINKING_LEVEL

    graph_path = graph_path.resolve()
    paths = resolve_run_paths(graph_path, output_dir=output_dir)
    graph_sha256 = file_sha256(graph_path)
    existing_manifest = load_json(paths.run_manifest_path) if paths.run_manifest_path.exists() else {}
    if existing_manifest:
        existing_graph_sha256 = str(existing_manifest.get("graph_sha256") or "")
        if existing_graph_sha256 != graph_sha256:
            raise RuntimeError(
                "Annotation output directory belongs to a different graph artifact. "
                f"Expected graph_sha256={existing_graph_sha256 or '<missing>'}, "
                f"current={graph_sha256}. Archive or choose a fresh output directory: {paths.run_dir}"
            )
        existing_backend = normalize_generation_backend(
            existing_manifest.get(
                "generation_backend",
                LEGACY_MANIFEST_GENERATION_BACKEND,
            )
        )
        if existing_backend != normalized_generation_backend:
            raise RuntimeError(
                "Annotation output directory belongs to a different generation backend. "
                f"Expected generation_backend={existing_backend}, current={normalized_generation_backend}. "
                f"Archive or choose a fresh output directory: {paths.run_dir}"
            )
    graph_dump = load_graph_dump(graph_path)
    subgoal_map = get_subgoal_map(graph_dump)
    planning_graph = get_planning_graph(graph_dump)
    distances, path_map, best_nodes, validation = validate_cached_positive_goal_paths(
        graph_dump,
        subgoal_map,
        planning_graph,
    )
    component_nodes = {str(node_id) for node_id in planning_graph.nodes}
    positive_goals = build_positive_goal_set(subgoal_map, graph_dump, component_nodes)

    all_node_ids = sorted((str(node_id) for node_id in planning_graph.nodes), key=node_sort_key)
    non_goal_sources = [
        node_id
        for node_id in all_node_ids
        if not bool(subgoal_map[node_id].get("is_goal_node", False))
    ]
    if source_limit is not None:
        non_goal_sources = non_goal_sources[: int(source_limit)]

    path_records: list[PathPlanRecord] = []
    for source_node_id in non_goal_sources:
        scored_candidates: list[dict[str, Any]] = []
        for candidate in candidate_positive_goal_paths(planning_graph, source_node_id, positive_goals):
            goal_node_id = str(candidate["goal_node_id"])
            goal_labels = set(extract_goal_labels(subgoal_map[goal_node_id]))
            if "pos" not in goal_labels:
                continue
            path_node_ids = [str(node_id) for node_id in candidate["path_node_ids"]]
            stage_proxy = build_path_stage_proxy(path_node_ids, subgoal_map)
            selection_score = score_path_candidate(float(candidate["path_distance"]), stage_proxy)
            scored_candidates.append(
                {
                    **candidate,
                    "path_node_ids": path_node_ids,
                    "path_stage_proxy": [int(value) for value in stage_proxy],
                    "path_selection_score": float(selection_score),
                }
            )

        if scored_candidates:
            selected_candidate = min(
                scored_candidates,
                key=lambda item: (
                    float(item["path_selection_score"]),
                    float(item["path_distance"]),
                    node_sort_key(str(item["goal_node_id"])),
                ),
            )
            path_node_ids = [str(node_id) for node_id in selected_candidate["path_node_ids"]]
            goal_node_id = str(selected_candidate["goal_node_id"])
            path_distance = float(selected_candidate["path_distance"])
            path_selection_score = float(selected_candidate["path_selection_score"])
            path_stage_proxy = [int(value) for value in selected_candidate["path_stage_proxy"]]
        else:
            fallback_path = path_map.get(source_node_id)
            if fallback_path is None:
                continue
            path_node_ids = [str(node_id) for node_id in fallback_path]
            goal_node_id = str(best_nodes.get(source_node_id, path_node_ids[-1]))
            path_distance = float(distances[source_node_id])
            path_stage_proxy = build_path_stage_proxy(path_node_ids, subgoal_map)
            path_selection_score = float(score_path_candidate(path_distance, path_stage_proxy))

        goal_labels = set(extract_goal_labels(subgoal_map[goal_node_id]))
        if "pos" not in goal_labels:
            raise ValueError(f"Path for {source_node_id} does not terminate at a positive goal node: {goal_node_id}")
        record = PathPlanRecord(
            annotation_version=ANNOTATION_SCHEMA_VERSION,
            source_node_id=source_node_id,
            goal_label=goal_label,
            goal_node_id=goal_node_id,
            path_node_ids=path_node_ids,
            num_hops=max(0, len(path_node_ids) - 1),
            path_distance=float(path_distance),
            path_selection_score=float(path_selection_score),
            path_stage_proxy=[int(value) for value in path_stage_proxy],
        )
        path_records.append(record)

    unique_path_nodes = sorted(
        {node_id for record in path_records for node_id in record.path_node_ids},
        key=node_sort_key,
    )
    selected_positive_goals = sorted(
        {
            record.goal_node_id
            for record in path_records
            if "pos" in set(extract_goal_labels(subgoal_map[record.goal_node_id]))
        },
        key=node_sort_key,
    )

    write_jsonl(paths.path_manifest_path, [asdict(record) for record in path_records])
    if not paths.node_annotations_path.exists():
        write_jsonl(paths.node_annotations_path, [])
    if not paths.path_guidance_path.exists():
        write_jsonl(paths.path_guidance_path, [])

    existing_stages = existing_manifest.get("stages", {}) if isinstance(existing_manifest, dict) else {}
    manifest = {
        "created_at": str(existing_manifest.get("created_at") or utc_now_iso()),
        "updated_at": utc_now_iso(),
        "graph_path": str(graph_path),
        "graph_stem": graph_path.stem,
        "graph_sha256": graph_sha256,
        "run_dir": str(paths.run_dir),
        "model_name": resolved_model_name,
        "generation_backend": normalized_generation_backend,
        "thinking_level": normalized_thinking_level,
        "goal_label": goal_label,
        "top_k": int(top_k),
        "request_shard_size": int(request_shard_size),
        "source_limit": None if source_limit is None else int(source_limit),
        "local_request_max_retries": int(normalized_local_request_max_retries),
        "local_request_retry_backoff_seconds": float(normalized_local_request_retry_backoff_seconds),
        "counts": {
            "planning_node_count": int(len(all_node_ids)),
            "positive_goal_node_count": int(validation["positive_goal_count"]),
            "mixed_positive_goal_node_count": int(validation["mixed_positive_goal_count"]),
            "non_goal_source_count": int(len(path_records)),
            "unique_path_node_count": int(len(unique_path_nodes)),
            "selected_positive_goal_count": int(len(selected_positive_goals)),
        },
        "selected_positive_goals": selected_positive_goals,
        "validation": validation,
        "files": {
            "path_manifest": str(paths.path_manifest_path),
            "node_annotations": str(paths.node_annotations_path),
            "path_guidance": str(paths.path_guidance_path),
            "node_request_dir": str(paths.node_request_dir),
            "path_request_dir": str(paths.path_request_dir),
            "node_result_dir": str(paths.node_result_dir),
            "path_result_dir": str(paths.path_result_dir),
        },
        "stages": {
            "nodes": {
                "prepared_request_files": [],
                "jobs": list(existing_stages.get("nodes", {}).get("jobs", [])),
                "completed_record_count": int(len(get_completed_record_ids(paths.node_annotations_path, "node_id"))),
            },
            "paths": {
                "prepared_request_files": [],
                "jobs": list(existing_stages.get("paths", {}).get("jobs", [])),
                "completed_record_count": int(
                    len(get_completed_record_ids(paths.path_guidance_path, "source_node_id"))
                ),
            },
        },
    }
    save_run_manifest(paths, manifest)
    return manifest

RETRYABLE_HTTP_STATUS_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
RETRYABLE_API_ERROR_MARKERS = (
    "timed out",
    "timeout",
    "connecterror",
    "readtimeout",
    "writetimeout",
    "pooltimeout",
    "network is unreachable",
    "temporary failure in name resolution",
    "connection reset",
    "connection aborted",
    "connection refused",
    "connection closed",
    "remoteprotocolerror",
    "server disconnected",
    "temporarily unavailable",
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "rate limit",
    "too many requests",
)
STRUCTURED_OUTPUT_ERROR_MARKERS = (
    "response_format",
    "json_schema",
    "json_object",
    "response schema",
    "structured output",
)
STRUCTURED_OUTPUT_UNSUPPORTED_MARKERS = (
    "unsupported",
    "not supported",
    "invalid",
    "unknown",
    "bad request",
)


def validate_local_request_retry_settings(max_retries: int, retry_backoff_seconds: float) -> tuple[int, float]:
    max_retries = int(max_retries)
    retry_backoff_seconds = float(retry_backoff_seconds)
    if max_retries < 0:
        raise ValueError("local_request_max_retries must be >= 0.")
    if retry_backoff_seconds <= 0:
        raise ValueError("local_request_retry_backoff_seconds must be > 0.")
    return max_retries, retry_backoff_seconds


def _active_stage_jobs(stage_info: dict[str, Any]) -> list[dict[str, Any]]:
    jobs = list(stage_info.get("jobs", []))
    active_jobs: list[dict[str, Any]] = []
    for job in jobs:
        state = str(job.get("state", ""))
        if state not in TERMINAL_BATCH_STATES:
            active_jobs.append(job)
            continue
        if state == "JOB_STATE_SUCCEEDED" and not job.get("merged_at"):
            active_jobs.append(job)
    return active_jobs


def prepare_stage_requests_impl(
    run_dir: Path,
    stage: str,
    *,
    shard_size: int | None,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    load_graph_dump: Callable[[Path], dict[str, Any]],
    load_path_manifest: Callable[[Any], list[dict[str, Any]]],
    stage_request_settings: Callable[[str], tuple[int, str]],
    node_sort_key: Callable[[str], tuple[int, str]],
    node_record_lookup_from_graph: Callable[..., dict[str, dict[str, Any]]],
    get_completed_record_ids: Callable[[Path, str], set[str]],
    load_node_annotations: Callable[[Any], dict[str, dict[str, Any]]],
    build_prompt_text_node: Callable[[dict[str, Any]], str],
    build_prompt_text_path: Callable[[dict[str, Any], list[dict[str, Any]]], str],
    make_batch_request_record: Callable[..., dict[str, Any]],
    build_node_response_schema: Callable[[str], dict[str, Any]],
    build_path_response_schema: Callable[[str, str, int], dict[str, Any]],
    batch_artifact_token: Callable[[], str],
    build_stage_request_filename: Callable[..., str],
    write_jsonl: Callable[[Path, Iterable[dict[str, Any]]], int],
    save_run_manifest: Callable[[Any, dict[str, Any]], None],
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    graph_dump = load_graph_dump(graph_path)
    stage_info = dict(manifest["stages"][stage])
    active_jobs = _active_stage_jobs(stage_info)
    if active_jobs:
        raise RuntimeError(f"Stage `{stage}` has active or unmerged jobs; merge them before rewriting requests.")

    request_dir = paths.node_request_dir if stage == "nodes" else paths.path_request_dir
    max_output_tokens, key_prefix = stage_request_settings(stage)
    model_name = str(manifest.get("model_name", DEFAULT_MODEL_NAME))
    thinking_level = str(manifest.get("thinking_level", DEFAULT_THINKING_LEVEL))
    shard_size = int(shard_size or manifest.get("request_shard_size", DEFAULT_REQUEST_SHARD_SIZE))
    top_k = int(manifest.get("top_k", 5))
    path_records = load_path_manifest(paths)
    if stage == "nodes":
        required_node_ids = sorted(
            {node_id for record in path_records for node_id in record["path_node_ids"]},
            key=node_sort_key,
        )
        node_records = node_record_lookup_from_graph(graph_dump, required_node_ids, top_k=top_k)
        completed_ids = get_completed_record_ids(paths.node_annotations_path, "node_id")
        pending_records = [node_records[node_id] for node_id in required_node_ids if node_id not in completed_ids]
        request_payloads = [
            make_batch_request_record(
                build_prompt_text_node(record),
                key=f"{key_prefix}::{record['node_id']}",
                model_name=model_name,
                max_output_tokens=max_output_tokens,
                thinking_level=thinking_level,
                response_mime_type="application/json",
                response_schema=build_node_response_schema(str(record["node_id"])),
            )
            for record in pending_records
        ]
    else:
        node_annotations = load_node_annotations(paths)
        completed_ids = get_completed_record_ids(paths.path_guidance_path, "source_node_id")
        request_payloads = []
        for record in path_records:
            source_node_id = str(record["source_node_id"])
            if source_node_id in completed_ids:
                continue
            ordered_nodes = []
            missing_nodes = []
            for node_id in record["path_node_ids"]:
                node_annotation = node_annotations.get(str(node_id))
                if node_annotation is None or not node_annotation.get("annotation_parse_ok"):
                    missing_nodes.append(str(node_id))
                else:
                    ordered_nodes.append(node_annotation)
            if missing_nodes:
                continue
            request_payloads.append(
                make_batch_request_record(
                    build_prompt_text_path(record, ordered_nodes),
                    key=f"{key_prefix}::{source_node_id}::{manifest['goal_label']}",
                    model_name=model_name,
                    max_output_tokens=max_output_tokens,
                    thinking_level=thinking_level,
                    response_mime_type="application/json",
                    response_schema=build_path_response_schema(
                        expected_source_node_id=source_node_id,
                        expected_goal_node_id=str(record["goal_node_id"]),
                        expected_step_count=int(len(record["path_node_ids"])),
                    ),
                )
            )

    shard_groups = shard_records(request_payloads, shard_size) if request_payloads else []
    request_batch_token = batch_artifact_token() if shard_groups else None
    prepared_files: list[str] = []
    for shard_idx, shard in enumerate(shard_groups):
        request_path = request_dir / build_stage_request_filename(
            stage,
            batch_token=str(request_batch_token),
            shard_idx=shard_idx,
        )
        write_jsonl(request_path, shard)
        prepared_files.append(str(request_path))

    if request_batch_token is not None:
        stage_info["prepared_request_token"] = str(request_batch_token)
    else:
        stage_info.pop("prepared_request_token", None)
    stage_info["prepared_request_files"] = prepared_files
    stage_info["prepared_record_count"] = int(len(request_payloads))
    stage_info["prepared_at"] = utc_now_iso()
    manifest["stages"][stage] = stage_info
    save_run_manifest(paths, manifest)
    return {
        "stage": stage,
        "prepared_request_file_count": int(len(prepared_files)),
        "prepared_record_count": int(len(request_payloads)),
        "run_dir": str(paths.run_dir),
    }


def resolve_api_key(env_names: str | Iterable[str]) -> str:
    return "local"


def resolve_generation_runtime(
    *,
    run_dir: Path | None = None,
    generation_backend: str | None = None,
    api_key_env: tuple[str, ...] | None = None,
) -> tuple[str, tuple[str, ...], Callable[[str | Iterable[str]], str], Callable[..., Any]]:
    if run_dir is not None:
        manifest = load_json(Path(run_dir).resolve() / RUN_MANIFEST_NAME)
        manifest_backend = manifest.get(
            "generation_backend",
            LEGACY_MANIFEST_GENERATION_BACKEND,
        )
        if generation_backend is not None:
            requested_backend = normalize_generation_backend(generation_backend)
            if requested_backend != normalize_generation_backend(manifest_backend):
                raise RuntimeError(
                    "Generation backend does not match annotation manifest: "
                    f"requested={requested_backend}, manifest={manifest_backend}."
                )
        generation_backend = str(manifest_backend)

    backend = normalize_generation_backend(generation_backend)
    return backend, tuple(api_key_env or ()), resolve_api_key, VllmAnnotationClient


def _build_local_batch_name_impl(stage: str, request_file: Path, *, batch_artifact_token: Callable[[], str]) -> str:
    return f"local-batch://{stage}/{request_file.stem}/{batch_artifact_token()}"


def build_prompt_text_node(node_record: dict[str, Any]) -> str:
    import json

    evidence_json = json.dumps(node_record["evidence_states"], ensure_ascii=False, indent=2)
    return (
        "You are annotating a learned planning-graph node from a conversational recommender system.\n"
        "Summarize the shared strategic signal and dialogue progress across the evidence states.\n"
        "Focus on dialogue function, user stance, and recommendation progress, not item keywords.\n"
        "Return JSON only with exactly these keys:\n"
        "{\n"
        '  "node_id": string,\n'
        '  "summary_short": string,\n'
        '  "summary_long": string,\n'
        '  "strategic_signals": [string, ...],\n'
        '  "progress_stage": one of ["opening","grounding","proposal","refinement","uptake","goal","mixed"],\n'
        '  "user_stance": one of ["exploring","receptive","resistant","accepting","terminal","mixed"],\n'
        '  "assistant_strategy": string,\n'
        '  "confidence": one of ["high","medium","low"]\n'
        "}\n"
        "Rules:\n"
        "- summary_short must be one sentence and <= 18 words.\n"
        "- summary_long must be 2-3 sentences.\n"
        "- strategic_signals must contain 2-4 concise phrases.\n"
        "- Keep node_id exactly unchanged.\n"
        f"- This node has goal_labels={node_record['goal_labels']} and is_goal_node={node_record['is_goal_node']}.\n"
        "Evidence states:\n"
        f"{evidence_json}\n"
    )


def build_prompt_text_path(path_record: dict[str, Any], node_annotations: list[dict[str, Any]]) -> str:
    import json

    node_views = [
        {
            "node_id": item["node_id"],
            "summary_short": item["summary_short"],
            "summary_long": item["summary_long"],
            "strategic_signals": item["strategic_signals"],
            "progress_stage": item["progress_stage"],
            "user_stance": item["user_stance"],
            "assistant_strategy": item["assistant_strategy"],
            "confidence": item["confidence"],
            "is_goal_node": item.get("is_goal_node", False),
            "goal_labels": item.get("goal_labels", []),
        }
        for item in node_annotations
    ]
    path_json = json.dumps(
        {
            "source_node_id": path_record["source_node_id"],
            "goal_node_id": path_record["goal_node_id"],
            "goal_label": path_record["goal_label"],
            "path_node_ids": path_record["path_node_ids"],
            "num_hops": path_record["num_hops"],
            "path_distance": path_record["path_distance"],
        },
        ensure_ascii=False,
        indent=2,
    )
    node_json = json.dumps(node_views, ensure_ascii=False, indent=2)
    return (
        "You are annotating a positive-goal planning path from a conversational recommender system.\n"
        "Use the ordered node summaries to write natural-language guidance for how the dialogue should progress.\n"
        "Return JSON only with exactly these keys:\n"
        "{\n"
        '  "source_node_id": string,\n'
        '  "goal_node_id": string,\n'
        '  "guidance_title": string,\n'
        '  "guidance": string,\n'
        '  "step_guidance": [string, ...],\n'
        '  "success_signal": string,\n'
        '  "risks": [string, ...]\n'
        "}\n"
        "Rules:\n"
        "- step_guidance length must exactly equal the number of path nodes.\n"
        "- step_guidance[i] must align to path_node_ids[i].\n"
        "- guidance should describe a coherent recommendation strategy from source to positive goal.\n"
        "- Do not include farewell/thanks/closing language in non-final steps.\n"
        "- Reserve strong closure language for the final step only.\n"
        "- risks must contain 1-4 concise phrases.\n"
        "- Keep source_node_id and goal_node_id exactly unchanged.\n"
        f"Path metadata:\n{path_json}\n"
        f"Ordered node summaries:\n{node_json}\n"
    )


def build_node_response_schema(expected_node_id: str) -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            "node_id": {"type": "STRING", "enum": [str(expected_node_id)]},
            "summary_short": {"type": "STRING"},
            "summary_long": {"type": "STRING"},
            "strategic_signals": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "progress_stage": {"type": "STRING", "enum": list(NODE_PROGRESS_STAGES)},
            "user_stance": {"type": "STRING", "enum": list(NODE_USER_STANCES)},
            "assistant_strategy": {"type": "STRING"},
            "confidence": {"type": "STRING", "enum": list(NODE_CONFIDENCE_LEVELS)},
        },
        "required": [
            "node_id",
            "summary_short",
            "summary_long",
            "strategic_signals",
            "progress_stage",
            "user_stance",
            "assistant_strategy",
            "confidence",
        ],
    }


def build_path_response_schema(
    expected_source_node_id: str,
    expected_goal_node_id: str,
    expected_step_count: int,
) -> dict[str, Any]:
    return {
        "type": "OBJECT",
        "properties": {
            "source_node_id": {"type": "STRING", "enum": [str(expected_source_node_id)]},
            "goal_node_id": {"type": "STRING", "enum": [str(expected_goal_node_id)]},
            "guidance_title": {"type": "STRING"},
            "guidance": {"type": "STRING"},
            "step_guidance": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
            "success_signal": {"type": "STRING"},
            "risks": {
                "type": "ARRAY",
                "items": {"type": "STRING"},
            },
        },
        "required": [
            "source_node_id",
            "goal_node_id",
            "guidance_title",
            "guidance",
            "step_guidance",
            "success_signal",
            "risks",
        ],
    }


def build_batch_generation_config(
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    max_output_tokens: int,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    del model_name
    config: dict[str, Any] = {
        "temperature": 0,
        "max_output_tokens": int(max_output_tokens),
        "thinking_level": str(thinking_level or DEFAULT_THINKING_LEVEL),
    }
    if response_mime_type:
        config["response_mime_type"] = str(response_mime_type)
    if response_schema:
        config["response_schema"] = dict(response_schema)
    return config


def make_batch_request_record(
    prompt_text: str,
    key: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    max_output_tokens: int,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    response_mime_type: str | None = None,
    response_schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "key": key,
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt_text}],
                }
            ],
            "generation_config": build_batch_generation_config(
                model_name=model_name,
                max_output_tokens=max_output_tokens,
                thinking_level=thinking_level,
                response_mime_type=response_mime_type,
                response_schema=response_schema,
            ),
        },
    }


def shard_records(records: list[dict[str, Any]], shard_size: int) -> list[list[dict[str, Any]]]:
    if shard_size <= 0:
        raise ValueError("shard_size must be positive.")
    return [records[idx : idx + shard_size] for idx in range(0, len(records), shard_size)]


def extract_prompt_text_from_contents(contents: Any) -> str:
    texts: list[str] = []
    if not isinstance(contents, list):
        return ""
    for message in contents:
        if not isinstance(message, dict):
            continue
        parts = message.get("parts")
        if not isinstance(parts, list):
            continue
        for part in parts:
            if not isinstance(part, dict):
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
    return "\n".join(texts).strip()


def extract_request_generation_settings(record: dict[str, Any]) -> dict[str, Any]:
    request = record.get("request")
    if not isinstance(request, dict):
        raise ValueError("Batch request record is missing a `request` object.")

    generation_config = request.get("generationConfig")
    if not isinstance(generation_config, dict):
        generation_config = request.get("generation_config")
    if not isinstance(generation_config, dict):
        generation_config = {}

    thinking_config = generation_config.get("thinkingConfig")
    if not isinstance(thinking_config, dict):
        thinking_config = generation_config.get("thinking_config")
    if not isinstance(thinking_config, dict):
        thinking_config = {}

    return {
        "prompt_text": extract_prompt_text_from_contents(request.get("contents")),
        "temperature": float(generation_config.get("temperature", 0.0)),
        "max_output_tokens": generation_config.get("maxOutputTokens", generation_config.get("max_output_tokens")),
        "response_mime_type": generation_config.get(
            "responseMimeType",
            generation_config.get("response_mime_type"),
        ),
        "response_schema": generation_config.get(
            "responseSchema",
            generation_config.get("response_schema"),
        ),
        "thinking_budget": thinking_config.get("thinkingBudget", thinking_config.get("thinking_budget")),
        "thinking_level": generation_config.get(
            "thinkingLevel",
            generation_config.get(
                "thinking_level",
                thinking_config.get("thinkingLevel", thinking_config.get("thinking_level")),
            ),
        ),
    }


def _extract_http_status_code(error_text: str) -> int | None:
    match = re.search(r"\bhttp_status=(\d{3})\b", error_text)
    if match is None:
        return None
    return int(match.group(1))


def is_retryable_api_error(exc: Exception) -> bool:
    error_text = str(exc).strip().lower()
    if not error_text:
        return False

    status_code = _extract_http_status_code(error_text)
    if status_code is not None:
        return status_code in RETRYABLE_HTTP_STATUS_CODES

    return any(marker in error_text for marker in RETRYABLE_API_ERROR_MARKERS)


def _retryable_request_backoff_seconds(retry_index: int, *, retry_backoff_seconds: float) -> float:
    return float(retry_backoff_seconds) * float(retry_index + 1)


def is_structured_output_compatibility_error(exc: Exception) -> bool:
    error_text = str(exc).strip().lower()
    if not error_text:
        return False
    return any(marker in error_text for marker in STRUCTURED_OUTPUT_ERROR_MARKERS) and any(
        marker in error_text for marker in STRUCTURED_OUTPUT_UNSUPPORTED_MARKERS
    )


def _can_parse_json_object_response(raw_text: str) -> bool:
    text = str(raw_text or "").strip()
    if not text:
        return False
    candidates = [text]
    if text.startswith("```"):
        stripped = text.strip("`")
        fenced = stripped.split("\n", 1)
        if len(fenced) == 2:
            candidates.append(fenced[1].rsplit("```", 1)[0].strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return True
        if isinstance(payload, str):
            nested = payload.strip()
            if not (nested.startswith("{") and nested.endswith("}")):
                continue
            try:
                nested_payload = json.loads(nested)
            except json.JSONDecodeError:
                continue
            if isinstance(nested_payload, dict):
                return True
    return False


def _generate_text_with_api_retries(
    client: Any,
    prompt_text: str,
    model_name: str,
    request_kwargs: dict[str, Any],
    *,
    max_retries: int,
    retry_backoff_seconds: float,
) -> str:
    max_retries, retry_backoff_seconds = validate_local_request_retry_settings(
        max_retries,
        retry_backoff_seconds,
    )
    last_error: Exception | None = None
    for retry_index in range(max_retries + 1):
        try:
            return client.generate_text(
                prompt_text,
                model_name,
                **request_kwargs,
            )
        except Exception as exc:
            last_error = exc
            if retry_index >= max_retries or not is_retryable_api_error(exc):
                raise
            time.sleep(
                _retryable_request_backoff_seconds(
                    retry_index,
                    retry_backoff_seconds=retry_backoff_seconds,
                )
            )
    assert last_error is not None
    raise last_error


def _execute_request_file_locally_impl(
    client: Any,
    request_file: Path,
    result_file: Path,
    *,
    model_name: str,
    max_retries: int,
    retry_backoff_seconds: float,
    read_jsonl: Callable[[Path], list[dict[str, Any]]],
    write_jsonl: Callable[[Path, Iterable[dict[str, Any]]], int],
) -> dict[str, Any]:
    max_retries, retry_backoff_seconds = validate_local_request_retry_settings(
        max_retries,
        retry_backoff_seconds,
    )
    records = read_jsonl(request_file)
    concurrency_value = (
        os.environ.get("CARP_LOCAL_API_CONCURRENCY")
        or "1"
    ).strip() or "1"
    try:
        local_concurrency = max(1, int(concurrency_value))
    except ValueError:
        local_concurrency = 1
    local_concurrency = min(local_concurrency, len(records) or 1)

    def execute_one(record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        key = str(record.get("key") or "")
        if not key:
            raise ValueError(f"Missing request key in {request_file}.")

        try:
            settings = extract_request_generation_settings(record)
            prompt_text = str(settings["prompt_text"])
            if not prompt_text:
                raise ValueError("Batch request prompt text is empty.")
            thinking_budget = settings["thinking_budget"]
            thinking_level = settings["thinking_level"]
            if thinking_level is None and thinking_budget is not None:
                reasoning = map_reasoning_effort(
                    thinking_budget=int(thinking_budget),
                    thinking_level=None,
                )
                if isinstance(reasoning, dict) and reasoning.get("effort"):
                    thinking_level = str(reasoning["effort"])

            request_kwargs = {
                "temperature": float(settings["temperature"]),
                "max_output_tokens": (
                    int(settings["max_output_tokens"])
                    if settings["max_output_tokens"] is not None
                    else None
                ),
                "thinking_budget": (
                    int(thinking_budget)
                    if thinking_budget is not None
                    else None
                ),
                "thinking_level": (
                    str(thinking_level)
                    if thinking_level is not None
                    else None
                ),
                "response_mime_type": (
                    str(settings["response_mime_type"])
                    if settings["response_mime_type"] is not None
                    else None
                ),
                "response_schema": (
                    dict(settings["response_schema"])
                    if isinstance(settings["response_schema"], dict)
                    else None
                ),
            }
            structured_output_requested = request_kwargs["response_mime_type"] == "application/json"
            relaxed_request_kwargs = dict(request_kwargs)
            relaxed_request_kwargs["response_mime_type"] = None
            relaxed_request_kwargs["response_schema"] = None
            try:
                response_text = _generate_text_with_api_retries(
                    client,
                    prompt_text,
                    model_name,
                    request_kwargs,
                    max_retries=max_retries,
                    retry_backoff_seconds=retry_backoff_seconds,
                )
            except Exception as exc:
                if not structured_output_requested or not is_structured_output_compatibility_error(exc):
                    raise
                response_text = _generate_text_with_api_retries(
                    client,
                    prompt_text,
                    model_name,
                    relaxed_request_kwargs,
                    max_retries=max_retries,
                    retry_backoff_seconds=retry_backoff_seconds,
                )
            if structured_output_requested and not _can_parse_json_object_response(response_text):
                try:
                    relaxed_response_text = _generate_text_with_api_retries(
                        client,
                        prompt_text,
                        model_name,
                        relaxed_request_kwargs,
                        max_retries=max_retries,
                        retry_backoff_seconds=retry_backoff_seconds,
                    )
                    if _can_parse_json_object_response(relaxed_response_text):
                        response_text = relaxed_response_text
                except Exception:
                    pass
            return (
                {
                    "key": key,
                    "response": {
                        "text": response_text,
                    },
                },
                True,
            )
        except Exception as exc:
            return (
                {
                    "key": key,
                    "response": {},
                    "error": {
                        "message": str(exc),
                    },
                },
                False,
            )

    result_records: list[dict[str, Any]] = []
    request_count = len(records)
    success_count = 0
    error_count = 0

    if local_concurrency <= 1:
        for record in records:
            result_record, ok = execute_one(record)
            result_records.append(result_record)
            success_count += int(ok)
            error_count += int(not ok)
    else:
        indexed_results: list[tuple[dict[str, Any], bool] | None] = [None] * len(records)
        with ThreadPoolExecutor(max_workers=local_concurrency) as executor:
            futures = {
                executor.submit(execute_one, record): idx
                for idx, record in enumerate(records)
            }
            for future in as_completed(futures):
                idx = futures[future]
                result_record, ok = future.result()
                indexed_results[idx] = (result_record, ok)
                success_count += int(ok)
                error_count += int(not ok)
        for item in indexed_results:
            if item is None:
                raise RuntimeError(f"Missing local generation result while processing {request_file}.")
            result_records.append(item[0])

    write_jsonl(result_file, result_records)
    return {
        "request_count": int(request_count),
        "success_count": int(success_count),
        "error_count": int(error_count),
        "result_file": str(result_file),
    }


def sanitize_batch_request_record(record: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    sanitized = copy.deepcopy(record)
    request = sanitized.get("request")
    if not isinstance(request, dict):
        return sanitized, False

    changed = False
    for generation_key, thinking_key, budget_key, level_key in (
        ("generationConfig", "thinkingConfig", "thinkingBudget", "thinkingLevel"),
        ("generation_config", "thinking_config", "thinking_budget", "thinking_level"),
    ):
        generation_config = request.get(generation_key)
        if not isinstance(generation_config, dict):
            continue
        if thinking_key in generation_config:
            generation_config.pop(thinking_key, None)
            changed = True
        for key_name in (budget_key, level_key):
            if key_name in generation_config:
                generation_config.pop(key_name, None)
                changed = True
        if not generation_config:
            request.pop(generation_key, None)
    return sanitized, changed


def _sanitize_batch_request_file_impl(
    request_file: Path,
    *,
    read_jsonl: Callable[[Path], list[dict[str, Any]]],
    write_jsonl: Callable[[Path, Iterable[dict[str, Any]]], int],
) -> int:
    records = read_jsonl(request_file)
    sanitized_records: list[dict[str, Any]] = []
    changed_count = 0
    for record in records:
        sanitized_record, changed = sanitize_batch_request_record(record)
        sanitized_records.append(sanitized_record)
        changed_count += int(changed)
    if changed_count:
        write_jsonl(request_file, sanitized_records)
    return int(changed_count)


def poll_batch_until_terminal(
    client: Any,
    batch_name: str,
    *,
    poll_seconds: int,
    verbose: bool = True,
    label: str = "batch",
) -> Any:
    del client, poll_seconds
    if verbose:
        print(f"{label} {batch_name}: local execution is already terminal.", flush=True)
    return {"name": batch_name, "state": {"name": "JOB_STATE_SUCCEEDED"}}


def _refresh_stage_job_statuses_impl(
    client: Any,
    jobs: list[dict[str, Any]],
    *,
    utc_now_iso: Callable[[], str],
    verbose: bool = True,
    label: str = "batch-refresh",
) -> int:
    del client
    refreshed_jobs = 0
    for job in jobs:
        state = str(job.get("state", ""))
        result_file = Path(str(job.get("result_file") or ""))
        if result_file.exists():
            desired_state = (
                "JOB_STATE_FAILED"
                if int(job.get("success_count", 0) or 0) <= 0
                and int(job.get("error_count", 0) or 0) > 0
                else "JOB_STATE_SUCCEEDED"
            )
            if state != desired_state:
                job["state"] = desired_state
                job["last_polled_at"] = utc_now_iso()
                refreshed_jobs += 1
            if verbose:
                print(f"{label} {job.get('batch_name', '')}: state={job['state']}", flush=True)
            continue
        if state == "JOB_STATE_SUCCEEDED" and not bool(job.get("merged_at")):
            refreshed_jobs += 1
            job["state"] = "JOB_STATE_FAILED"
            job["last_polled_at"] = utc_now_iso()
            if verbose:
                print(
                    f"{label} {job.get('batch_name', '')}: local result file missing; "
                    f"state={job['state']}",
                    flush=True,
                )
            continue
        if state in TERMINAL_BATCH_STATES:
            continue
        refreshed_jobs += 1
        job["state"] = "JOB_STATE_FAILED"
        job["last_polled_at"] = utc_now_iso()
        if verbose:
            print(
                f"{label} {job.get('batch_name', '')}: local result file missing; state={job['state']}",
                flush=True,
            )
    return int(refreshed_jobs)


def refresh_stage_manifest_jobs_impl(
    run_dir: Path,
    stage: str,
    *,
    api_key_env: tuple[str, ...],
    verbose: bool,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    resolve_api_key: Callable[[str | Iterable[str]], str],
    refresh_stage_job_statuses: Callable[..., int],
    save_run_manifest: Callable[[Any, dict[str, Any]], None],
    utc_now_iso: Callable[[], str],
    client_factory: Callable[[str], Any] = VllmAnnotationClient,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    stage_info = dict(manifest["stages"][stage])
    jobs = list(stage_info.get("jobs", []))
    if not jobs:
        return {
            "stage": stage,
            "refreshed_jobs": 0,
            "tracked_jobs": 0,
        }

    api_key = resolve_api_key(api_key_env)
    client = client_factory(api_key=api_key)
    refreshed_jobs = refresh_stage_job_statuses(
        client,
        jobs,
        utc_now_iso=utc_now_iso,
        verbose=verbose,
        label=f"{stage}-refresh",
    )
    stage_info["jobs"] = jobs
    manifest["stages"][stage] = stage_info
    save_run_manifest(paths, manifest)
    return {
        "stage": stage,
        "refreshed_jobs": int(refreshed_jobs),
        "tracked_jobs": int(len(jobs)),
    }


def run_stage_annotation_impl(
    run_dir: Path,
    stage: str,
    *,
    shard_size: int | None,
    api_key_env: tuple[str, ...],
    poll_seconds: int,
    verbose: bool,
    refresh_stage_manifest_jobs: Callable[..., dict[str, Any]],
    download_and_merge_stage: Callable[..., dict[str, Any]],
    prepare_stage_requests: Callable[..., dict[str, Any]],
    submit_stage_batches: Callable[..., dict[str, Any]],
) -> dict[str, Any]:
    refresh_summary = refresh_stage_manifest_jobs(
        run_dir,
        stage,
        api_key_env=api_key_env,
        verbose=verbose,
    )

    def _merge_if_available() -> dict[str, Any]:
        try:
            return download_and_merge_stage(
                run_dir,
                stage,
                api_key_env=api_key_env,
                poll_seconds=poll_seconds,
                verbose=verbose,
            )
        except RuntimeError as exc:
            if "No tracked jobs found for stage" not in str(exc):
                raise
            return {
                "stage": stage,
                "merged_jobs": 0,
                "completed_record_count": 0,
            }

    merge_before = _merge_if_available()
    prepare_summary = prepare_stage_requests(run_dir, stage, shard_size=shard_size)

    if prepare_summary["prepared_request_file_count"] > 0:
        submit_summary = submit_stage_batches(
            run_dir,
            stage,
            api_key_env=api_key_env,
            poll_seconds=poll_seconds,
            wait_for_completion=True,
            verbose=verbose,
        )
    else:
        submit_summary = {
            "stage": stage,
            "wait_for_completion": True,
            "max_active_jobs": None,
            "submitted_jobs": 0,
            "waited_jobs": 0,
            "refreshed_jobs": 0,
            "active_jobs": 0,
            "stop_reason": "no_pending_records",
            "tracked_jobs": int(refresh_summary["tracked_jobs"]),
        }

    merge_after = _merge_if_available()
    return {
        "stage": stage,
        "refresh_before": refresh_summary,
        "merge_before": merge_before,
        "prepare": prepare_summary,
        "submit": submit_summary,
        "merge_after": merge_after,
    }


def count_inflight_jobs(jobs: Iterable[dict[str, Any]]) -> int:
    return int(
        sum(
            1
            for job in jobs
            if str(job.get("state", "")) not in TERMINAL_BATCH_STATES
            or (
                str(job.get("state", "")) == "JOB_STATE_SUCCEEDED"
                and not bool(job.get("merged_at"))
            )
        )
    )


def submit_stage_batches_impl(
    run_dir: Path,
    stage: str,
    *,
    api_key_env: tuple[str, ...],
    limit_shards: int | None,
    poll_seconds: int,
    wait_for_completion: bool,
    max_active_jobs: int | None,
    verbose: bool,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    resolve_api_key: Callable[[str | Iterable[str]], str],
    refresh_stage_job_statuses: Callable[..., int],
    count_inflight_jobs: Callable[[Iterable[dict[str, Any]]], int],
    execute_request_file_locally: Callable[..., dict[str, Any]],
    build_local_batch_name: Callable[..., str],
    result_filename_for_request: Callable[[Path], str],
    save_run_manifest: Callable[[Any, dict[str, Any]], None],
    batch_artifact_token: Callable[[], str],
    utc_now_iso: Callable[[], str],
    client_factory: Callable[[str], Any] = VllmAnnotationClient,
) -> dict[str, Any]:
    del poll_seconds
    if not wait_for_completion:
        if max_active_jobs is None:
            raise ValueError("submit_stage_batches requires max_active_jobs when wait_for_completion is False.")
        if int(max_active_jobs) <= 0:
            raise ValueError("max_active_jobs must be positive.")
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    model_name = str(manifest.get("model_name", DEFAULT_MODEL_NAME))
    stage_info = dict(manifest["stages"][stage])
    request_files = [Path(path_str) for path_str in stage_info.get("prepared_request_files", [])]
    if not request_files:
        raise RuntimeError(f"No prepared request files found for stage `{stage}`. Run prepare_stage_requests first.")

    api_key = resolve_api_key(api_key_env)
    client = client_factory(api_key=api_key)

    jobs = list(stage_info.get("jobs", []))
    existing_by_request = {str(job.get("request_file")): job for job in jobs}
    submitted_jobs = 0
    waited_jobs = 0
    refreshed_jobs = 0
    if not wait_for_completion:
        refreshed_jobs = refresh_stage_job_statuses(client, jobs, verbose=verbose, label=f"{stage}-refresh")
        stage_info["jobs"] = jobs
        manifest["stages"][stage] = stage_info
        save_run_manifest(paths, manifest)
        active_jobs = count_inflight_jobs(jobs)
    else:
        active_jobs = 0
    stop_reason: str | None = None
    for request_idx, request_file in enumerate(request_files):
        if limit_shards is not None and request_idx >= int(limit_shards):
            break
        request_key = str(request_file)
        job = existing_by_request.get(request_key)
        if job and job.get("state") not in RETRYABLE_BATCH_STATES:
            batch_name = str(job.get("batch_name"))
            state = str(job.get("state", ""))
            if state == "JOB_STATE_SUCCEEDED" and not job.get("merged_at"):
                if not wait_for_completion:
                    if verbose:
                        print(
                            f"Skipping already-generated local shard for stage `{stage}`: "
                            f"{request_file.name} ({batch_name}, awaiting merge)",
                            flush=True,
                        )
                    continue
                waited_jobs += 1
                continue
            if state in TERMINAL_BATCH_STATES:
                if verbose:
                    print(
                        f"Skipping already-completed request shard for stage `{stage}`: "
                        f"{request_file.name} ({batch_name}, state={state})",
                        flush=True,
                    )
                continue
            if not wait_for_completion:
                if verbose:
                    print(
                        f"Skipping already-submitted in-flight shard for stage `{stage}`: "
                        f"{request_file.name} ({batch_name}, state={state})",
                        flush=True,
                    )
                continue
            if verbose:
                print(
                    f"Skipping non-terminal local shard state for stage `{stage}`: "
                    f"{request_file.name} ({batch_name}, state={state})",
                    flush=True,
                )
            continue

        if not wait_for_completion and active_jobs >= int(max_active_jobs):
            stop_reason = f"max_active_jobs_reached:{int(max_active_jobs)}"
            if verbose:
                print(
                    f"Stopping stage `{stage}` submission with {active_jobs} in-flight jobs; "
                    f"max_active_jobs={int(max_active_jobs)}.",
                    flush=True,
                )
            break

        if verbose:
            execution_mode = str(getattr(client, "execution_mode", "vllm_local"))
            print(
                f"Executing local {execution_mode} shard {request_file} for stage `{stage}`...",
                flush=True,
            )

        result_file = (
            (paths.node_result_dir if stage == "nodes" else paths.path_result_dir)
            / result_filename_for_request(request_file)
        )
        local_request_max_retries, local_request_retry_backoff_seconds = validate_local_request_retry_settings(
            int(manifest.get("local_request_max_retries", LOCAL_REQUEST_API_RETRY_ATTEMPTS)),
            float(
                manifest.get(
                    "local_request_retry_backoff_seconds",
                    LOCAL_REQUEST_API_RETRY_BACKOFF_SECONDS,
                )
            ),
        )
        execution_summary = execute_request_file_locally(
            client,
            request_file,
            result_file,
            model_name=model_name,
            max_retries=local_request_max_retries,
            retry_backoff_seconds=local_request_retry_backoff_seconds,
        )
        batch_name = build_local_batch_name(stage, request_file)

        job_record = {
            "stage": stage,
            "request_file": str(request_file),
            "uploaded_file": str(request_file),
            "batch_name": batch_name,
            "state": (
                "JOB_STATE_SUCCEEDED"
                if int(execution_summary["success_count"]) > 0
                else "JOB_STATE_FAILED"
            ),
            "submitted_at": utc_now_iso(),
            "last_polled_at": utc_now_iso(),
            "finished_at": utc_now_iso(),
            "execution_mode": str(getattr(client, "execution_mode", "vllm_local")),
            "request_count": int(execution_summary["request_count"]),
            "success_count": int(execution_summary["success_count"]),
            "error_count": int(execution_summary["error_count"]),
            "result_file": str(result_file),
        }
        if job:
            jobs = [item for item in jobs if str(item.get("request_file")) != request_key]
        jobs.append(job_record)
        existing_by_request[request_key] = job_record
        submitted_jobs += 1
        stage_info["jobs"] = jobs
        manifest["stages"][stage] = stage_info
        save_run_manifest(paths, manifest)

        if int(execution_summary["success_count"]) <= 0:
            raise RuntimeError(
                f"Local {getattr(client, 'execution_mode', 'vLLM')} shard produced zero "
                f"successful records for stage `{stage}`: {request_file}. "
                f"errors={int(execution_summary['error_count'])}. Stopping before the next shard."
            )

        if not wait_for_completion:
            active_jobs += 1
            continue

        waited_jobs += 1

    stage_info["jobs"] = jobs
    manifest["stages"][stage] = stage_info
    save_run_manifest(paths, manifest)
    return {
        "stage": stage,
        "wait_for_completion": bool(wait_for_completion),
        "max_active_jobs": int(max_active_jobs) if max_active_jobs is not None else None,
        "submitted_jobs": int(submitted_jobs),
        "waited_jobs": int(waited_jobs),
        "refreshed_jobs": int(refreshed_jobs),
        "active_jobs": int(active_jobs if not wait_for_completion else count_inflight_jobs(jobs)),
        "stop_reason": stop_reason,
        "tracked_jobs": int(len(jobs)),
    }


def run_batch_smoke_test_impl(
    *,
    api_key_env: tuple[str, ...],
    model_name: str | None,
    max_retries: int,
    retry_backoff_seconds: float,
    poll_seconds: int,
    verbose: bool,
    prompts: list[str] | None,
    resolve_api_key: Callable[[str | Iterable[str]], str],
    make_batch_request_record: Callable[..., dict[str, Any]],
    write_jsonl: Callable[[Path, Iterable[dict[str, Any]]], int],
    execute_request_file_locally: Callable[..., dict[str, Any]],
    parse_batch_result_line: Callable[..., tuple[str, dict[str, Any], str | None]],
    extract_output_text: Callable[[dict[str, Any]], str],
    client_factory: Callable[[str], Any] = VllmAnnotationClient,
) -> dict[str, Any]:
    del poll_seconds
    smoke_prompts = list(
        prompts
        if prompts is not None
        else [
            "Return exactly this text and nothing else: smoke_ok_1",
            "Return exactly this text and nothing else: smoke_ok_2",
            "Return exactly this text and nothing else: smoke_ok_3",
        ]
    )
    if len(smoke_prompts) != 3:
        raise ValueError("run_batch_smoke_test expects exactly 3 prompts.")

    api_key = resolve_api_key(api_key_env)
    client = client_factory(api_key=api_key)
    resolved_model_name = resolve_generation_model(model_name)

    with tempfile.TemporaryDirectory(prefix="batch_smoke_") as temp_dir:
        temp_path = Path(temp_dir)
        request_path = temp_path / "smoke_batch_requests.jsonl"
        result_path = temp_path / "smoke_batch_output.jsonl"
        records = [
            make_batch_request_record(
                prompt,
                key=f"smoke::{idx}",
                model_name=resolved_model_name,
                max_output_tokens=32,
            )
            for idx, prompt in enumerate(smoke_prompts)
        ]
        write_jsonl(request_path, records)

        if verbose:
            print(f"Executing local smoke test request file: {request_path}", flush=True)
        execution_summary = execute_request_file_locally(
            client,
            request_path,
            result_path,
            model_name=resolved_model_name,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )
        outputs: list[dict[str, Any]] = []
        for line_no, line in enumerate(result_path.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            key, response_body, error_text = parse_batch_result_line(
                line,
                result_file=request_path,
                line_no=line_no,
            )
            response_text = extract_output_text(response_body)
            outputs.append(
                {
                    "key": key,
                    "prompt": smoke_prompts[int(key.rsplit("::", 1)[-1])],
                    "response_text": response_text,
                    "error": error_text,
                }
            )

        if verbose:
            for item in outputs:
                print(f"{item['key']}: {item['response_text']}", flush=True)

        expected_texts = ["smoke_ok_1", "smoke_ok_2", "smoke_ok_3"]
        exact_match_count = sum(
            item["response_text"].strip() == expected
            for item, expected in zip(outputs, expected_texts)
        )
        return {
            "batch_name": f"local-smoke://{request_path.stem}",
            "uploaded_file": str(request_path),
            "state": "JOB_STATE_SUCCEEDED",
            "output_count": int(len(outputs)),
            "exact_match_count": int(exact_match_count),
            "request_count": int(execution_summary["request_count"]),
            "success_count": int(execution_summary["success_count"]),
            "error_count": int(execution_summary["error_count"]),
            "outputs": outputs,
        }

def format_batch_result_error(error_body: Any) -> str:
    if error_body is None:
        return "Batch request failed without error details."
    if isinstance(error_body, str):
        return error_body.strip() or "Batch request failed without error details."
    try:
        text = json.dumps(error_body, ensure_ascii=False, sort_keys=True)
    except TypeError:
        text = str(error_body)
    return text.strip() or "Batch request failed without error details."


def parse_batch_result_line(
    raw_line: str,
    *,
    result_file: Path,
    line_no: int,
) -> tuple[str, dict[str, Any], str | None]:
    try:
        obj = json.loads(raw_line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON on line {line_no} of {result_file}: {exc}") from exc

    metadata = obj.get("metadata")
    metadata_key = metadata.get("key") if isinstance(metadata, dict) else None
    key = str(obj.get("key") or metadata_key or "")
    if not key:
        raise ValueError(f"Missing batch result key on line {line_no} of {result_file}.")
    response_body = obj.get("response") or {}
    error_text = format_batch_result_error(obj.get("error")) if obj.get("error") is not None else None
    return key, response_body if isinstance(response_body, dict) else {}, error_text


def extract_output_text(response_body: dict[str, Any]) -> str:
    if not isinstance(response_body, dict):
        return ""
    if isinstance(response_body.get("text"), str):
        return str(response_body["text"]).strip()
    texts: list[str] = []
    for candidate in response_body.get("candidates", []):
        content = candidate.get("content") or {}
        for part in content.get("parts", []):
            if isinstance(part.get("text"), str):
                texts.append(str(part["text"]))
    return "\n".join(texts).strip()


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Empty model response.")
    candidates = [text]
    if text.startswith("```"):
        stripped = text.strip("`")
        fenced = stripped.split("\n", 1)
        if len(fenced) == 2:
            candidates.append(fenced[1].rsplit("```", 1)[0].strip())
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace >= 0 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, str):
            nested_candidate = payload.strip()
            if nested_candidate.startswith("{") and nested_candidate.endswith("}"):
                try:
                    nested_payload = json.loads(nested_candidate)
                except json.JSONDecodeError:
                    continue
                if isinstance(nested_payload, dict):
                    return nested_payload
    raise ValueError("Could not parse a JSON object from model response.")


def validate_node_payload(payload: dict[str, Any], expected_node_id: str) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    # The request key and graph manifest own identity; the model only echoes it.
    # A bad echo must not discard otherwise valid semantic annotation content.
    summary_short = str(payload.get("summary_short", "")).strip()
    summary_long = str(payload.get("summary_long", "")).strip()
    strategic_signals_raw = payload.get("strategic_signals")
    if not isinstance(strategic_signals_raw, list):
        strategic_signals_raw = []
        errors.append("strategic_signals must be a list")
    strategic_signals = [str(item).strip() for item in strategic_signals_raw if str(item).strip()]
    progress_stage = str(payload.get("progress_stage", "")).strip().lower()
    user_stance = str(payload.get("user_stance", "")).strip().lower()
    assistant_strategy = str(payload.get("assistant_strategy", "")).strip()
    confidence = str(payload.get("confidence", "")).strip().lower()
    if progress_stage not in NODE_PROGRESS_STAGES:
        errors.append(f"invalid progress_stage: {progress_stage}")
    if user_stance not in NODE_USER_STANCES:
        errors.append(f"invalid user_stance: {user_stance}")
    if confidence not in NODE_CONFIDENCE_LEVELS:
        errors.append(f"invalid confidence: {confidence}")
    if not summary_short:
        errors.append("missing summary_short")
    if not summary_long:
        errors.append("missing summary_long")
    if not assistant_strategy:
        errors.append("missing assistant_strategy")
    if not (2 <= len(strategic_signals) <= 4):
        errors.append(f"strategic_signals must contain 2-4 items; got {len(strategic_signals)}")
    validated = {
        "node_id": expected_node_id,
        "summary_short": summary_short,
        "summary_long": summary_long,
        "strategic_signals": strategic_signals,
        "progress_stage": progress_stage,
        "user_stance": user_stance,
        "assistant_strategy": assistant_strategy,
        "confidence": confidence,
    }
    return validated, errors


def validate_path_payload(
    payload: dict[str, Any],
    expected_source_node_id: str,
    expected_goal_node_id: str,
    expected_step_count: int,
) -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    # Source and goal identities are canonicalized from the request key and path
    # manifest. Generated IDs are redundant metadata and are not trusted.
    guidance_title = str(payload.get("guidance_title", "")).strip()
    guidance = str(payload.get("guidance", "")).strip()
    success_signal = str(payload.get("success_signal", "")).strip()
    step_guidance_raw = payload.get("step_guidance")
    risks_raw = payload.get("risks")
    if not isinstance(step_guidance_raw, list):
        step_guidance_raw = []
        errors.append("step_guidance must be a list")
    if not isinstance(risks_raw, list):
        risks_raw = []
        errors.append("risks must be a list")
    step_guidance = [str(item).strip() for item in step_guidance_raw if str(item).strip()]
    risks = [str(item).strip() for item in risks_raw if str(item).strip()]
    if len(step_guidance) > expected_step_count:
        step_guidance = step_guidance[:expected_step_count]
    elif len(step_guidance) < expected_step_count:
        errors.append(f"step_guidance length mismatch: expected {expected_step_count}, got {len(step_guidance)}")
    if not guidance_title:
        errors.append("missing guidance_title")
    if not guidance:
        errors.append("missing guidance")
    if not success_signal:
        errors.append("missing success_signal")
    if not risks or len(risks) > 4:
        errors.append(f"risks must contain 1-4 items; got {len(risks)}")
    validated = {
        "source_node_id": expected_source_node_id,
        "goal_node_id": expected_goal_node_id,
        "guidance_title": guidance_title,
        "guidance": guidance,
        "step_guidance": step_guidance,
        "success_signal": success_signal,
        "risks": risks,
    }
    return validated, errors


def merge_stage_output_file_impl(
    run_dir: Path,
    stage: str,
    result_file: Path,
    *,
    batch_name: str,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    load_graph_dump: Callable[[Path], dict[str, Any]],
    load_path_manifest: Callable[[Any], list[dict[str, Any]]],
    node_record_lookup_from_graph: Callable[..., dict[str, dict[str, Any]]],
    read_jsonl: Callable[[Path], list[dict[str, Any]]],
    load_node_annotations: Callable[[Any], dict[str, dict[str, Any]]],
    parse_batch_result_line: Callable[..., tuple[str, dict[str, Any], str | None]],
    extract_output_text: Callable[[dict[str, Any]], str],
    extract_json_payload: Callable[[str], dict[str, Any]],
    validate_node_payload: Callable[[dict[str, Any], str], tuple[dict[str, Any], list[str]]],
    validate_path_payload: Callable[[dict[str, Any], str, str, int], tuple[dict[str, Any], list[str]]],
    path_record_lookup: Callable[[list[dict[str, Any]]], dict[str, dict[str, Any]]],
    write_jsonl: Callable[[Path, list[dict[str, Any]]], int],
    node_sort_key: Callable[[str], tuple[int, str]],
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    graph_dump = load_graph_dump(graph_path)
    top_k = int(manifest.get("top_k", DEFAULT_TOP_K))
    path_records = load_path_manifest(paths)

    if stage == "nodes":
        required_node_ids = {node_id for record in path_records for node_id in record["path_node_ids"]}
        base_lookup = node_record_lookup_from_graph(graph_dump, required_node_ids, top_k=top_k)
        existing_records = {
            str(record["node_id"]): record
            for record in read_jsonl(paths.node_annotations_path)
            if record.get("node_id") is not None
        }
    else:
        base_lookup = path_record_lookup(path_records)
        existing_records = {
            str(record["source_node_id"]): record
            for record in read_jsonl(paths.path_guidance_path)
            if record.get("source_node_id") is not None
        }
        node_annotations = load_node_annotations(paths)

    merged_count = 0
    for line_no, raw_line in enumerate(result_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        key, response_body, error_text = parse_batch_result_line(
            line,
            result_file=result_file,
            line_no=line_no,
        )
        raw_text = extract_output_text(response_body)
        parse_errors: list[str] = []

        if stage == "nodes":
            if not key.startswith("node::"):
                raise ValueError(f"Unexpected node result key: {key}")
            node_id = key.split("::", 1)[1]
            base_record = dict(base_lookup[node_id])
            if error_text is not None:
                parsed_payload = {
                    "node_id": node_id,
                    "summary_short": "",
                    "summary_long": "",
                    "strategic_signals": [],
                    "progress_stage": "",
                    "user_stance": "",
                    "assistant_strategy": "",
                    "confidence": "",
                }
                parse_errors = [f"Batch API error: {error_text}"]
            else:
                try:
                    payload = extract_json_payload(raw_text)
                    parsed_payload, parse_errors = validate_node_payload(payload, expected_node_id=node_id)
                except ValueError as exc:
                    parsed_payload = {
                        "node_id": node_id,
                        "summary_short": "",
                        "summary_long": "",
                        "strategic_signals": [],
                        "progress_stage": "",
                        "user_stance": "",
                        "assistant_strategy": "",
                        "confidence": "",
                    }
                    parse_errors = [str(exc)]
            model_confidence = str(parsed_payload.get("confidence", "")).strip().lower()
            calibrated_confidence = calibrate_node_confidence(
                model_confidence,
                base_record.get("evidence_profile") if isinstance(base_record, dict) else None,
            )
            parsed_payload["confidence"] = calibrated_confidence
            merged_record = {
                **base_record,
                **parsed_payload,
                "model_confidence": model_confidence,
                "annotation_raw": raw_text,
                "annotation_parse_ok": not parse_errors,
                "parse_errors": parse_errors,
                "batch_name": batch_name,
                "result_file": str(result_file),
            }
            existing_records[node_id] = merged_record
        else:
            if not key.startswith("path::"):
                raise ValueError(f"Unexpected path result key: {key}")
            parts = key.split("::")
            if len(parts) != 3:
                raise ValueError(f"Malformed path result key: {key}")
            source_node_id = parts[1]
            base_record = dict(base_lookup[source_node_id])
            ordered_summaries = []
            missing_summaries = []
            for node_id in base_record["path_node_ids"]:
                node_annotation = node_annotations.get(str(node_id))
                if node_annotation is None or not node_annotation.get("annotation_parse_ok"):
                    missing_summaries.append(str(node_id))
                else:
                    ordered_summaries.append(
                        {
                            "node_id": node_annotation["node_id"],
                            "summary_short": node_annotation["summary_short"],
                            "progress_stage": node_annotation["progress_stage"],
                            "user_stance": node_annotation["user_stance"],
                            "assistant_strategy": node_annotation["assistant_strategy"],
                        }
                    )
            if missing_summaries:
                raise RuntimeError(
                    "Cannot merge path guidance without complete node summaries for "
                    f"{source_node_id}: missing {missing_summaries}"
                )
            if error_text is not None:
                parsed_payload = {
                    "source_node_id": source_node_id,
                    "goal_node_id": str(base_record["goal_node_id"]),
                    "guidance_title": "",
                    "guidance": "",
                    "step_guidance": [],
                    "success_signal": "",
                    "risks": [],
                }
                parse_errors = [f"Batch API error: {error_text}"]
            else:
                try:
                    payload = extract_json_payload(raw_text)
                    parsed_payload, parse_errors = validate_path_payload(
                        payload,
                        expected_source_node_id=source_node_id,
                        expected_goal_node_id=str(base_record["goal_node_id"]),
                        expected_step_count=int(len(base_record["path_node_ids"])),
                    )
                except ValueError as exc:
                    parsed_payload = {
                        "source_node_id": source_node_id,
                        "goal_node_id": str(base_record["goal_node_id"]),
                        "guidance_title": "",
                        "guidance": "",
                        "step_guidance": [],
                        "success_signal": "",
                        "risks": [],
                    }
                    parse_errors = [str(exc)]
            merged_record = {
                **base_record,
                **parsed_payload,
                "path_node_summaries": ordered_summaries,
                "annotation_raw": raw_text,
                "annotation_parse_ok": not parse_errors,
                "parse_errors": parse_errors,
                "batch_name": batch_name,
                "result_file": str(result_file),
            }
            existing_records[source_node_id] = merged_record
        merged_count += 1

    sorted_records = sorted(
        existing_records.values(),
        key=lambda record: node_sort_key(
            str(record["node_id"] if stage == "nodes" else record["source_node_id"])
        ),
    )
    output_path = paths.node_annotations_path if stage == "nodes" else paths.path_guidance_path
    write_jsonl(output_path, sorted_records)
    return {
        "stage": stage,
        "merged_count": int(merged_count),
        "output_path": str(output_path),
    }


def download_and_merge_stage_impl(
    run_dir: Path,
    stage: str,
    *,
    api_key_env: tuple[str, ...],
    poll_seconds: int,
    verbose: bool,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    merge_stage_output_file: Callable[..., dict[str, Any]],
    get_completed_record_ids: Callable[[Path, str], set[str]],
    save_run_manifest: Callable[[Any, dict[str, Any]], None],
) -> dict[str, Any]:
    del api_key_env, poll_seconds
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    stage_info = dict(manifest["stages"][stage])
    jobs = list(stage_info.get("jobs", []))
    if not jobs:
        raise RuntimeError(f"No tracked jobs found for stage `{stage}`.")

    merged_jobs = 0
    for job in jobs:
        batch_name = str(job["batch_name"])
        if job.get("merged_at"):
            if verbose:
                print(f"Skipping already-merged batch {batch_name} for stage `{stage}`", flush=True)
            continue
        state = str(job.get("state", ""))
        job["state"] = state
        if state != "JOB_STATE_SUCCEEDED":
            if verbose:
                print(f"Batch {batch_name} finished with non-success terminal state={state}", flush=True)
            continue
        result_file = Path(job["result_file"])
        if not result_file.exists():
            raise RuntimeError(f"Local result file is missing for batch {batch_name}: {result_file}")
        merge_summary = merge_stage_output_file(run_dir, stage, result_file, batch_name=batch_name)
        if verbose:
            print(
                f"Merged {merge_summary['merged_count']} records from {result_file.name} into "
                f"{merge_summary['output_path']}",
                flush=True,
            )
        job["merged_at"] = utc_now_iso()
        merged_jobs += 1

    stage_output_path = paths.node_annotations_path if stage == "nodes" else paths.path_guidance_path
    stage_info["jobs"] = jobs
    stage_info["completed_record_count"] = int(
        len(get_completed_record_ids(stage_output_path, "node_id" if stage == "nodes" else "source_node_id"))
    )
    manifest["stages"][stage] = stage_info
    save_run_manifest(paths, manifest)
    return {
        "stage": stage,
        "merged_jobs": int(merged_jobs),
        "completed_record_count": int(stage_info["completed_record_count"]),
    }


def simulate_stage_completion_impl(
    run_dir: Path,
    stage: str,
    *,
    limit_shards: int | None,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    load_graph_dump: Callable[[Path], dict[str, Any]],
    load_path_manifest: Callable[[Any], list[dict[str, Any]]],
    node_record_lookup_from_graph: Callable[..., dict[str, dict[str, Any]]],
    path_record_lookup: Callable[[list[dict[str, Any]]], dict[str, dict[str, Any]]],
    load_node_annotations: Callable[[Any], dict[str, dict[str, Any]]],
    read_jsonl: Callable[[Path], list[dict[str, Any]]],
    write_jsonl: Callable[[Path, list[dict[str, Any]]], int],
    merge_stage_output_file: Callable[..., dict[str, Any]],
    get_completed_record_ids: Callable[[Path, str], set[str]],
    save_run_manifest: Callable[[Any, dict[str, Any]], None],
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    prepared_files = [
        Path(path_str)
        for path_str in manifest["stages"][stage].get("prepared_request_files", [])
    ]
    if not prepared_files:
        raise RuntimeError(f"No prepared request files found for stage `{stage}`.")

    if stage == "nodes":
        graph_dump = load_graph_dump(graph_path)
        path_records = load_path_manifest(paths)
        node_ids = {node_id for record in path_records for node_id in record["path_node_ids"]}
        node_records = node_record_lookup_from_graph(graph_dump, node_ids, top_k=int(manifest["top_k"]))
    else:
        path_records = path_record_lookup(load_path_manifest(paths))
        node_annotations = load_node_annotations(paths)
        del node_annotations

    merged_files = 0
    for shard_idx, request_file in enumerate(prepared_files):
        if limit_shards is not None and shard_idx >= int(limit_shards):
            break
        records = read_jsonl(request_file)
        mock_lines = []
        for record in records:
            key = str(record["key"])
            if stage == "nodes":
                node_id = key.split("::", 1)[1]
                node_record = node_records[node_id]
                goal_like = "pos" in set(node_record["goal_labels"])
                payload = {
                    "node_id": node_id,
                    "summary_short": (
                        "positive goal stabilization node"
                        if goal_like
                        else f"{node_record['node_type']} recommendation progress node"
                    ),
                    "summary_long": (
                        "This mock summary stands in for the shared dialogue strategy in the node. "
                        "It is intended only for local dry-run validation."
                    ),
                    "strategic_signals": ["mock strategy", "progress cue"],
                    "progress_stage": "goal" if goal_like else "refinement",
                    "user_stance": "accepting" if goal_like else "receptive",
                    "assistant_strategy": "mock recommendation guidance",
                    "confidence": "medium",
                }
            else:
                parts = key.split("::")
                source_node_id = parts[1]
                path_record = path_records[source_node_id]
                payload = {
                    "source_node_id": source_node_id,
                    "goal_node_id": path_record["goal_node_id"],
                    "guidance_title": f"Guide {source_node_id} to positive uptake",
                    "guidance": "Use the path summaries to move from current progress toward a stable positive goal.",
                    "step_guidance": [
                        f"Advance through {node_id} with the corresponding strategy."
                        for node_id in path_record["path_node_ids"]
                    ],
                    "success_signal": "The user shows clear positive uptake or the dialogue reaches a goal-like closeout.",
                    "risks": ["stage jump", "unsupported domain pivot"],
                }
            mock_lines.append(
                {
                    "key": key,
                    "response": {
                        "text": json.dumps(payload, ensure_ascii=False),
                    },
                }
            )

        result_dir = paths.node_result_dir if stage == "nodes" else paths.path_result_dir
        result_file = result_dir / f"{request_file.stem.replace('requests', 'mock_output')}.jsonl"
        write_jsonl(result_file, mock_lines)
        merge_stage_output_file(run_dir, stage, result_file, batch_name=f"mock::{stage}::{request_file.stem}")
        merged_files += 1

    refreshed_manifest = load_json(paths.run_manifest_path)
    stage_output_path = paths.node_annotations_path if stage == "nodes" else paths.path_guidance_path
    refreshed_manifest["stages"][stage]["completed_record_count"] = int(
        len(get_completed_record_ids(stage_output_path, "node_id" if stage == "nodes" else "source_node_id"))
    )
    save_run_manifest(paths, refreshed_manifest)
    return {
        "stage": stage,
        "mock_merged_files": int(merged_files),
        "completed_record_count": int(refreshed_manifest["stages"][stage]["completed_record_count"]),
    }


def find_node_evidence_errors(
    node_annotations: Iterable[dict[str, Any]],
    subgoal_map: dict[str, dict[str, Any]],
    state_index_by_id: dict[int, dict[str, Any]],
    *,
    top_k: int,
) -> list[str]:
    errors: list[str] = []
    for record in node_annotations:
        node_id = str(record["node_id"])
        evidence_states = list(record.get("evidence_states", []))
        if len(evidence_states) > top_k:
            errors.append(node_id)
            continue
        member_state_indices: set[int] = set()
        for member_idx in subgoal_map.get(node_id, {}).get("members", []) or []:
            try:
                member_state_indices.add(int(member_idx))
            except (TypeError, ValueError):
                continue
        seen_state_indices: set[int] = set()
        for evidence in evidence_states:
            try:
                state_idx = int(evidence.get("state_latent_index", -1))
            except (TypeError, ValueError):
                errors.append(node_id)
                break
            state_meta = state_index_by_id.get(state_idx)
            belongs_to_node = state_meta is not None and (
                str(state_meta.get("cluster_node_id")) == node_id or state_idx in member_state_indices
            )
            if not belongs_to_node or state_idx in seen_state_indices:
                errors.append(node_id)
                break
            seen_state_indices.add(state_idx)
    return errors


def validate_run_outputs_impl(
    run_dir: Path,
    *,
    dijkstra_sample_size: int,
    load_json: Callable[[Path], dict[str, Any]],
    resolve_run_paths: Callable[..., Any],
    load_graph_dump: Callable[[Path], dict[str, Any]],
    get_planning_graph: Callable[[dict[str, Any]], Any],
    extract_goal_labels: Callable[[dict[str, Any]], list[str]],
    validate_cached_positive_goal_paths: Callable[..., tuple[dict[str, float], dict[str, list[str]], dict[str, str], dict[str, Any]]],
    load_path_manifest: Callable[[Any], list[dict[str, Any]]],
    read_jsonl: Callable[[Path], list[dict[str, Any]]],
    build_state_index_map: Callable[[dict[str, Any]], dict[int, dict[str, Any]]],
    get_subgoal_map: Callable[[dict[str, Any]], dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest = load_json(run_dir / RUN_MANIFEST_NAME)
    graph_path = Path(manifest["graph_path"]).resolve()
    paths = resolve_run_paths(graph_path, output_dir=run_dir)
    graph_dump = load_graph_dump(graph_path)
    subgoal_map = get_subgoal_map(graph_dump)
    planning_graph = get_planning_graph(graph_dump)
    recomputed_distances, recomputed_paths, _, validation = validate_cached_positive_goal_paths(
        graph_dump,
        subgoal_map,
        planning_graph,
    )
    path_records = load_path_manifest(paths)
    node_annotations = read_jsonl(paths.node_annotations_path)
    path_guidance = read_jsonl(paths.path_guidance_path)
    node_annotation_lookup = {
        str(record["node_id"]): record for record in node_annotations if record.get("node_id") is not None
    }

    non_goal_errors = [
        record["source_node_id"]
        for record in path_records
        if bool(subgoal_map[str(record["source_node_id"])].get("is_goal_node", False))
    ]
    goal_errors = [
        record["source_node_id"]
        for record in path_records
        if "pos" not in set(extract_goal_labels(subgoal_map[str(record["goal_node_id"])]))
    ]

    sampled_sources = [record["source_node_id"] for record in path_records[: max(0, int(dijkstra_sample_size))]]
    dijkstra_mismatches = []
    for source_node_id in sampled_sources:
        record = next(item for item in path_records if str(item["source_node_id"]) == str(source_node_id))
        cached_path = [str(node_id) for node_id in record["path_node_ids"]]
        recomputed_path = recomputed_paths[str(source_node_id)]
        cached_distance = float(record["path_distance"])
        recomputed_distance = float(recomputed_distances[str(source_node_id)])
        if cached_path != recomputed_path or not math.isclose(
            cached_distance,
            recomputed_distance,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            dijkstra_mismatches.append(str(source_node_id))

    mixed_goal_nodes = [
        node_id
        for node_id in manifest.get("selected_positive_goals", [])
        if "neg" in set(extract_goal_labels(subgoal_map[str(node_id)]))
    ]

    top_k = int(manifest["top_k"])
    state_index_by_id = build_state_index_map(graph_dump)
    node_evidence_errors = find_node_evidence_errors(
        node_annotations,
        subgoal_map,
        state_index_by_id,
        top_k=top_k,
    )

    path_missing_node_summary = []
    for record in path_guidance:
        missing = [
            node_id
            for node_id in record.get("path_node_ids", [])
            if not node_annotation_lookup.get(str(node_id), {}).get("annotation_parse_ok")
        ]
        if missing:
            path_missing_node_summary.append(str(record["source_node_id"]))

    return {
        "run_dir": str(paths.run_dir),
        "path_manifest_count": int(len(path_records)),
        "expected_source_count": int(manifest["counts"]["non_goal_source_count"]),
        "node_annotation_count": int(len(node_annotations)),
        "path_guidance_count": int(len(path_guidance)),
        "non_goal_source_errors": non_goal_errors,
        "positive_goal_termination_errors": goal_errors,
        "dijkstra_sample_size": int(len(sampled_sources)),
        "dijkstra_mismatch_sources": dijkstra_mismatches,
        "mixed_positive_goal_nodes": mixed_goal_nodes,
        "node_evidence_errors": node_evidence_errors,
        "path_missing_node_summary_errors": path_missing_node_summary,
        "cached_path_validation": validation,
    }

def build_local_batch_name(stage: str, request_file: Path) -> str:
    return _build_local_batch_name_impl(
        stage,
        request_file,
        batch_artifact_token=batch_artifact_token,
    )


def execute_request_file_locally(
    client: Any,
    request_file: Path,
    result_file: Path,
    *,
    model_name: str,
    max_retries: int = LOCAL_REQUEST_API_RETRY_ATTEMPTS,
    retry_backoff_seconds: float = LOCAL_REQUEST_API_RETRY_BACKOFF_SECONDS,
) -> dict[str, Any]:
    return _execute_request_file_locally_impl(
        client,
        request_file,
        result_file,
        model_name=model_name,
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
        read_jsonl=read_jsonl,
        write_jsonl=write_jsonl,
    )


def sanitize_batch_request_file(request_file: Path) -> int:
    return _sanitize_batch_request_file_impl(
        request_file,
        read_jsonl=read_jsonl,
        write_jsonl=write_jsonl,
    )


def refresh_stage_job_statuses(
    client: Any,
    jobs: list[dict[str, Any]],
    *,
    verbose: bool = True,
    label: str = "batch-refresh",
) -> int:
    return _refresh_stage_job_statuses_impl(
        client,
        jobs,
        utc_now_iso=utc_now_iso,
        verbose=verbose,
        label=label,
    )


def refresh_stage_manifest_jobs(
    run_dir: Path,
    stage: str,
    *,
    api_key_env: tuple[str, ...] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    _, resolved_api_key_env, api_key_resolver, client_factory = resolve_generation_runtime(
        run_dir=run_dir,
        api_key_env=api_key_env,
    )
    return refresh_stage_manifest_jobs_impl(
        run_dir,
        stage,
        api_key_env=resolved_api_key_env,
        verbose=verbose,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        resolve_api_key=api_key_resolver,
        refresh_stage_job_statuses=_refresh_stage_job_statuses_impl,
        save_run_manifest=save_run_manifest,
        utc_now_iso=utc_now_iso,
        client_factory=client_factory,
    )


def prepare_stage_requests(
    run_dir: Path,
    stage: str,
    *,
    shard_size: int | None = None,
) -> dict[str, Any]:
    return prepare_stage_requests_impl(
        run_dir,
        stage,
        shard_size=shard_size,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        load_graph_dump=load_graph_dump,
        load_path_manifest=load_path_manifest,
        stage_request_settings=stage_request_settings,
        node_sort_key=node_sort_key,
        node_record_lookup_from_graph=node_record_lookup_from_graph,
        get_completed_record_ids=get_completed_record_ids,
        load_node_annotations=load_node_annotations,
        build_prompt_text_node=build_prompt_text_node,
        build_prompt_text_path=build_prompt_text_path,
        make_batch_request_record=make_batch_request_record,
        build_node_response_schema=build_node_response_schema,
        build_path_response_schema=build_path_response_schema,
        batch_artifact_token=batch_artifact_token,
        build_stage_request_filename=build_stage_request_filename,
        write_jsonl=write_jsonl,
        save_run_manifest=save_run_manifest,
    )


def run_stage_annotation(
    run_dir: Path,
    stage: str,
    *,
    shard_size: int | None = None,
    api_key_env: tuple[str, ...] | None = None,
    poll_seconds: int = DEFAULT_POLL_SECONDS,
    verbose: bool = True,
) -> dict[str, Any]:
    return run_stage_annotation_impl(
        run_dir,
        stage,
        shard_size=shard_size,
        api_key_env=api_key_env,
        poll_seconds=poll_seconds,
        verbose=verbose,
        refresh_stage_manifest_jobs=refresh_stage_manifest_jobs,
        download_and_merge_stage=download_and_merge_stage,
        prepare_stage_requests=prepare_stage_requests,
        submit_stage_batches=submit_stage_batches,
    )


def submit_stage_batches(
    run_dir: Path,
    stage: str,
    *,
    api_key_env: tuple[str, ...] | None = None,
    limit_shards: int | None = None,
    poll_seconds: int = DEFAULT_POLL_SECONDS,
    wait_for_completion: bool = True,
    max_active_jobs: int | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    backend, resolved_api_key_env, api_key_resolver, client_factory = resolve_generation_runtime(
        run_dir=run_dir,
        api_key_env=api_key_env,
    )
    return submit_stage_batches_impl(
        run_dir,
        stage,
        api_key_env=resolved_api_key_env,
        limit_shards=limit_shards,
        poll_seconds=poll_seconds,
        wait_for_completion=wait_for_completion,
        max_active_jobs=max_active_jobs,
        verbose=verbose,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        resolve_api_key=api_key_resolver,
        refresh_stage_job_statuses=refresh_stage_job_statuses,
        count_inflight_jobs=count_inflight_jobs,
        execute_request_file_locally=execute_request_file_locally,
        build_local_batch_name=build_local_batch_name,
        result_filename_for_request=result_filename_for_request,
        save_run_manifest=save_run_manifest,
        batch_artifact_token=batch_artifact_token,
        utc_now_iso=utc_now_iso,
        client_factory=client_factory,
    )


def merge_stage_output_file(
    run_dir: Path,
    stage: str,
    result_file: Path,
    *,
    batch_name: str,
) -> dict[str, Any]:
    return merge_stage_output_file_impl(
        run_dir,
        stage,
        result_file,
        batch_name=batch_name,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        load_graph_dump=load_graph_dump,
        load_path_manifest=load_path_manifest,
        node_record_lookup_from_graph=node_record_lookup_from_graph,
        read_jsonl=read_jsonl,
        load_node_annotations=load_node_annotations,
        parse_batch_result_line=parse_batch_result_line,
        extract_output_text=extract_output_text,
        extract_json_payload=extract_json_payload,
        validate_node_payload=validate_node_payload,
        validate_path_payload=validate_path_payload,
        path_record_lookup=path_record_lookup,
        write_jsonl=write_jsonl,
        node_sort_key=node_sort_key,
    )


def download_and_merge_stage(
    run_dir: Path,
    stage: str,
    *,
    api_key_env: tuple[str, ...] | None = None,
    poll_seconds: int = DEFAULT_POLL_SECONDS,
    verbose: bool = True,
) -> dict[str, Any]:
    return download_and_merge_stage_impl(
        run_dir,
        stage,
        api_key_env=tuple(api_key_env or ()),
        poll_seconds=poll_seconds,
        verbose=verbose,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        merge_stage_output_file=merge_stage_output_file,
        get_completed_record_ids=get_completed_record_ids,
        save_run_manifest=save_run_manifest,
    )


def run_batch_smoke_test(
    *,
    generation_backend: str = DEFAULT_GENERATION_BACKEND,
    api_key_env: tuple[str, ...] | None = None,
    model_name: str | None = None,
    max_retries: int = LOCAL_REQUEST_API_RETRY_ATTEMPTS,
    retry_backoff_seconds: float = LOCAL_REQUEST_API_RETRY_BACKOFF_SECONDS,
    poll_seconds: int = 10,
    verbose: bool = True,
    prompts: list[str] | None = None,
) -> dict[str, Any]:
    backend, resolved_api_key_env, api_key_resolver, client_factory = resolve_generation_runtime(
        generation_backend=generation_backend,
        api_key_env=api_key_env,
    )
    return run_batch_smoke_test_impl(
        api_key_env=resolved_api_key_env,
        model_name=resolve_backend_model_name(model_name, backend),
        max_retries=max_retries,
        retry_backoff_seconds=retry_backoff_seconds,
        poll_seconds=poll_seconds,
        verbose=verbose,
        prompts=prompts,
        resolve_api_key=api_key_resolver,
        make_batch_request_record=make_batch_request_record,
        write_jsonl=write_jsonl,
        execute_request_file_locally=execute_request_file_locally,
        parse_batch_result_line=parse_batch_result_line,
        extract_output_text=extract_output_text,
        client_factory=client_factory,
    )


def simulate_stage_completion(
    run_dir: Path,
    stage: str,
    *,
    limit_shards: int | None = None,
) -> dict[str, Any]:
    return simulate_stage_completion_impl(
        run_dir,
        stage,
        limit_shards=limit_shards,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        load_graph_dump=load_graph_dump,
        load_path_manifest=load_path_manifest,
        node_record_lookup_from_graph=node_record_lookup_from_graph,
        path_record_lookup=path_record_lookup,
        load_node_annotations=load_node_annotations,
        read_jsonl=read_jsonl,
        write_jsonl=write_jsonl,
        merge_stage_output_file=merge_stage_output_file,
        get_completed_record_ids=get_completed_record_ids,
        save_run_manifest=save_run_manifest,
    )


def validate_run_outputs(run_dir: Path, *, dijkstra_sample_size: int = 5) -> dict[str, Any]:
    return validate_run_outputs_impl(
        run_dir,
        dijkstra_sample_size=dijkstra_sample_size,
        load_json=load_json,
        resolve_run_paths=resolve_run_paths,
        load_graph_dump=load_graph_dump,
        get_planning_graph=get_planning_graph,
        extract_goal_labels=extract_goal_labels,
        validate_cached_positive_goal_paths=validate_cached_positive_goal_paths,
        load_path_manifest=load_path_manifest,
        read_jsonl=read_jsonl,
        build_state_index_map=build_state_index_map,
        get_subgoal_map=get_subgoal_map,
    )


def run_annotation(
    graph_pkl: Path,
    *,
    output_dir: Path | None = None,
    model_name: str | None = None,
    generation_backend: str = DEFAULT_GENERATION_BACKEND,
    thinking_level: str = DEFAULT_THINKING_LEVEL,
    top_k: int = DEFAULT_TOP_K,
    request_shard_size: int = DEFAULT_REQUEST_SHARD_SIZE,
    source_limit: int | None = None,
    local_request_max_retries: int = LOCAL_REQUEST_API_RETRY_ATTEMPTS,
    local_request_retry_backoff_seconds: float = LOCAL_REQUEST_API_RETRY_BACKOFF_SECONDS,
    dijkstra_sample_size: int = 5,
    api_key_env: tuple[str, ...] | None = None,
    poll_seconds: int = DEFAULT_POLL_SECONDS,
    verbose: bool = True,
) -> dict[str, Any]:
    manifest = prepare_annotation_run(
        graph_pkl,
        output_dir=output_dir,
        model_name=model_name,
        generation_backend=generation_backend,
        thinking_level=thinking_level,
        top_k=top_k,
        request_shard_size=request_shard_size,
        source_limit=source_limit,
        local_request_max_retries=local_request_max_retries,
        local_request_retry_backoff_seconds=local_request_retry_backoff_seconds,
    )
    run_dir = Path(manifest["run_dir"])
    node_summary = run_stage_annotation(
        run_dir,
        "nodes",
        api_key_env=api_key_env,
        poll_seconds=poll_seconds,
        verbose=verbose,
    )
    path_summary = run_stage_annotation(
        run_dir,
        "paths",
        api_key_env=api_key_env,
        poll_seconds=poll_seconds,
        verbose=verbose,
    )
    validation = validate_run_outputs(run_dir, dijkstra_sample_size=dijkstra_sample_size)
    return {
        "run_dir": str(run_dir),
        "manifest_path": str(run_dir / RUN_MANIFEST_NAME),
        "model_name": manifest["model_name"],
        "generation_backend": manifest.get(
            "generation_backend",
            LEGACY_MANIFEST_GENERATION_BACKEND,
        ),
        "thinking_level": manifest["thinking_level"],
        "nodes": node_summary,
        "paths": path_summary,
        "validation": validation,
    }


def print_json(data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True))


def resolve_graph_output_dir(
    output_dir: Path | None,
    graph_pkl: Path,
    *,
    multi_input: bool,
) -> Path | None:
    if output_dir is None:
        return None
    return (output_dir / graph_pkl.stem) if multi_input else output_dir
