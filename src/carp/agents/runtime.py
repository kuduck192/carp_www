from __future__ import annotations

import json
import pickle
import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..graph.view import get_subgoal_map

DEFAULT_PROTOTYPE_BLOCK_SIZE = 512
DEFAULT_INFERENCE_DEVICE = "cpu"
# Evaluation workers start together; without this lock each thread loads its own copy of the graph samples.
_RUNTIME_LOAD_LOCK = threading.Lock()


@dataclass(frozen=True)
class GuidanceContext:
    source_node_id: str
    goal_node_id: str
    path_node_ids: tuple[str, ...]
    guidance_title: str
    guidance: str
    step_guidance: tuple[str, ...]
    success_signal: str
    risks: tuple[str, ...]
    current_node_summary_short: str = ""
    current_node_summary_long: str = ""
    current_node_progress_stage: str = ""
    current_node_user_stance: str = ""
    current_node_assistant_strategy: str = ""
    next_node_summary_short: str = ""
    next_node_summary_long: str = ""
    next_node_progress_stage: str = ""
    next_node_user_stance: str = ""
    next_node_assistant_strategy: str = ""
    # Cost of the annotated path to the goal; used to choose among covered nodes.
    path_distance: float | None = None
    # One observed move that advanced from this node (another user and target), with the user's reply.
    example_move: str = ""
    example_reply: str = ""


@dataclass(frozen=True)
class CarpRuntimeArtifacts:
    agent: Any
    config: Any
    feature_dim: int
    max_seq_len: int
    num_heads: int
    latent_dim: int
    eligible_node_ids: tuple[str, ...]
    prototype_latents: torch.Tensor
    prototype_node_indices: np.ndarray
    guidance_by_node_id: dict[str, GuidanceContext]
    prototype_features: np.ndarray | None = None


def infer_annotation_paths(graph_path: str | Path) -> tuple[Path, Path]:
    resolved_graph_path = Path(graph_path).expanduser().resolve()
    run_dir = resolved_graph_path.parent.parent / "path_annotations" / resolved_graph_path.stem
    return (
        (run_dir / "node_annotations.jsonl").resolve(),
        (run_dir / "path_guidance.jsonl").resolve(),
    )


def resolve_default_graph_samples_path() -> Path:
    raise FileNotFoundError("Exact retrieval requires graph samples. Pass `carp_graph_samples_path` explicitly.")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    resolved_path = path.expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"JSONL path does not exist: {resolved_path}")

    records: list[dict[str, Any]] = []
    with resolved_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {resolved_path}: {exc}") from exc
    return records


def load_pickle(path: Path) -> Any:
    resolved_path = path.expanduser().resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Pickle path does not exist: {resolved_path}")
    with resolved_path.open("rb") as handle:
        return pickle.load(handle)


def filter_guidance_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for record in records:
        source_node_id = str(record.get("source_node_id", "")).strip()
        guidance = str(record.get("guidance", "")).strip()
        if not source_node_id or not guidance:
            continue
        if not bool(record.get("annotation_parse_ok")):
            continue
        filtered.append(record)
    return filtered


def _clean_node_annotation_lookup(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for record in records:
        node_id = record.get("node_id")
        if node_id is None:
            continue
        if not bool(record.get("annotation_parse_ok")):
            continue
        lookup[str(node_id)] = record
    return lookup


def _extract_node_summary_context(
    node_id: str,
    *,
    node_annotations: dict[str, dict[str, Any]],
    path_node_summaries: list[dict[str, Any]],
) -> tuple[str, str, str, str, str]:
    annotation = node_annotations.get(node_id) or {}
    path_summary = next(
        (item for item in path_node_summaries if str(item.get("node_id", "")) == node_id),
        {},
    )

    short = str(annotation.get("summary_short", "")).strip() or str(path_summary.get("summary_short", "")).strip()
    long = str(annotation.get("summary_long", "")).strip() or str(path_summary.get("summary_long", "")).strip()
    progress_stage = (
        str(annotation.get("progress_stage", "")).strip()
        or str(path_summary.get("progress_stage", "")).strip()
    )
    user_stance = (
        str(annotation.get("user_stance", "")).strip()
        or str(path_summary.get("user_stance", "")).strip()
    )
    assistant_strategy = (
        str(annotation.get("assistant_strategy", "")).strip()
        or str(path_summary.get("assistant_strategy", "")).strip()
    )
    if short or long or progress_stage or user_stance or assistant_strategy:
        return short, long or short, progress_stage, user_stance, assistant_strategy

    return "", "", "", "", ""


def _build_guidance_context(
    record: dict[str, Any],
    *,
    node_annotations: dict[str, dict[str, Any]],
) -> GuidanceContext:
    source_node_id = str(record["source_node_id"])
    goal_node_id = str(record.get("goal_node_id", ""))
    path_node_ids = tuple(str(node_id) for node_id in record.get("path_node_ids", []) if str(node_id).strip())
    path_node_summaries = list(record.get("path_node_summaries", []))
    next_node_id = path_node_ids[1] if len(path_node_ids) > 1 else ""
    current_short, current_long, current_progress_stage, current_user_stance, current_assistant_strategy = _extract_node_summary_context(
        source_node_id,
        node_annotations=node_annotations,
        path_node_summaries=path_node_summaries,
    )
    next_short, next_long, next_progress_stage, next_user_stance, next_assistant_strategy = _extract_node_summary_context(
        next_node_id,
        node_annotations=node_annotations,
        path_node_summaries=path_node_summaries,
    )
    return GuidanceContext(
        source_node_id=source_node_id,
        goal_node_id=goal_node_id,
        path_node_ids=path_node_ids,
        guidance_title=str(record.get("guidance_title", "")).strip(),
        guidance=str(record.get("guidance", "")).strip(),
        step_guidance=tuple(str(item).strip() for item in record.get("step_guidance", []) if str(item).strip()),
        success_signal=str(record.get("success_signal", "")).strip(),
        risks=tuple(str(item).strip() for item in record.get("risks", []) if str(item).strip()),
        current_node_summary_short=current_short,
        current_node_summary_long=current_long,
        current_node_progress_stage=current_progress_stage,
        current_node_user_stance=current_user_stance,
        current_node_assistant_strategy=current_assistant_strategy,
        next_node_summary_short=next_short,
        next_node_summary_long=next_long,
        next_node_progress_stage=next_progress_stage,
        next_node_user_stance=next_user_stance,
        next_node_assistant_strategy=next_assistant_strategy,
        path_distance=(float(record["path_distance"]) if record.get("path_distance") is not None else None),
        example_move=str(record.get("example_move") or "").strip(),
        example_reply=str(record.get("example_reply") or "").strip(),
    )


def _resolve_feature_dim(agent: Any) -> int:
    return int(agent.head.config.input_dim)


def _validate_sequence_features(
    feats: Any,
    *,
    feature_dim: int,
    source: str,
    expected_seq_len: int | None = None,
) -> tuple[np.ndarray, int]:
    matrix = np.asarray(feats, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[-1] != feature_dim:
        raise ValueError(
            "Expected prototype feats with shape [N, feature_dim], got "
            f"{tuple(matrix.shape)} for {source}."
        )

    seq_len = int(matrix.shape[0])
    if expected_seq_len is not None and seq_len != expected_seq_len:
        raise ValueError(
            f"Expected {source} to have seq_len={expected_seq_len}, got {seq_len}."
        )
    return matrix, seq_len


def load_runtime_artifacts_impl(
    *,
    checkpoint_path: str | Path,
    graph_path: str | Path,
    node_annotations_path: str | Path | None,
    path_guidance_path: str | Path | None,
    graph_samples_path: str | Path | None,
    prototype_block_size: int,
    load_agent_checkpoint: Any,
    runtime_cache: dict[tuple[str, str, str, str, str], CarpRuntimeArtifacts],
) -> CarpRuntimeArtifacts:
    resolved_checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    resolved_graph_path = Path(graph_path).expanduser().resolve()
    if node_annotations_path is None or path_guidance_path is None:
        inferred_node_path, inferred_guidance_path = infer_annotation_paths(resolved_graph_path)
        resolved_node_annotations_path = (
            inferred_node_path if node_annotations_path is None else Path(node_annotations_path).expanduser().resolve()
        )
        resolved_path_guidance_path = (
            inferred_guidance_path if path_guidance_path is None else Path(path_guidance_path).expanduser().resolve()
        )
    else:
        resolved_node_annotations_path = Path(node_annotations_path).expanduser().resolve()
        resolved_path_guidance_path = Path(path_guidance_path).expanduser().resolve()
    resolved_graph_samples_path = (
        resolve_default_graph_samples_path()
        if graph_samples_path is None
        else Path(graph_samples_path).expanduser().resolve()
    )

    cache_key = (
        str(resolved_checkpoint_path),
        str(resolved_graph_path),
        str(resolved_node_annotations_path),
        str(resolved_path_guidance_path),
        str(resolved_graph_samples_path),
    )
    cached = runtime_cache.get(cache_key)
    if cached is not None:
        return cached
    with _RUNTIME_LOAD_LOCK:
        cached = runtime_cache.get(cache_key)
        if cached is None:
            cached = runtime_cache[cache_key] = _build_runtime_artifacts(
                resolved_checkpoint_path=resolved_checkpoint_path,
                resolved_graph_path=resolved_graph_path,
                resolved_node_annotations_path=resolved_node_annotations_path,
                resolved_path_guidance_path=resolved_path_guidance_path,
                resolved_graph_samples_path=resolved_graph_samples_path,
                prototype_block_size=prototype_block_size,
                load_agent_checkpoint=load_agent_checkpoint,
            )
    return cached


def _build_runtime_artifacts(
    *,
    resolved_checkpoint_path: Path,
    resolved_graph_path: Path,
    resolved_node_annotations_path: Path,
    resolved_path_guidance_path: Path,
    resolved_graph_samples_path: Path,
    prototype_block_size: int,
    load_agent_checkpoint: Any,
) -> CarpRuntimeArtifacts:
    agent = load_agent_checkpoint(resolved_checkpoint_path)
    graph_dump = load_pickle(resolved_graph_path)
    config = dict(graph_dump.get("config", {}))
    if "H_CLUSTER" not in config:
        raise ValueError(f"Graph dump `{resolved_graph_path}` is missing config.H_CLUSTER.")
    graph_samples = load_pickle(resolved_graph_samples_path)
    node_annotations = _clean_node_annotation_lookup(read_jsonl(resolved_node_annotations_path))
    path_guidance_records = filter_guidance_records(read_jsonl(resolved_path_guidance_path))
    subgoal_map = get_subgoal_map(graph_dump)
    state_index = list(graph_dump.get("state_index", []))
    if not state_index:
        raise ValueError(f"Graph dump `{resolved_graph_path}` is missing `state_index`.")
    if not isinstance(graph_samples, list) or not graph_samples:
        raise ValueError(f"Expected a non-empty graph samples list in `{resolved_graph_samples_path}`.")
    sample_lookup = reconstruct_graph_sample_lookup(graph_dump, graph_samples)

    feature_dim = _resolve_feature_dim(agent)
    guidance_by_node_id: dict[str, GuidanceContext] = {}
    eligible_node_ids: list[str] = []
    prototype_node_indices: list[int] = []
    prototype_feats: list[np.ndarray] = []
    effective_max_seq_len: int | None = None

    for record in path_guidance_records:
        source_node_id = str(record["source_node_id"])
        node = subgoal_map.get(source_node_id)
        if node is None:
            continue
        prototypes = list(node.get("topk_state_prototypes", []))
        if not prototypes:
            continue

        guidance_by_node_id[source_node_id] = _build_guidance_context(
            record,
            node_annotations=node_annotations,
        )
        node_index = len(eligible_node_ids)
        eligible_node_ids.append(source_node_id)

        for prototype in prototypes:
            state_latent_index = int(prototype["state_latent_index"])
            try:
                state_meta = state_index[state_latent_index]
            except IndexError as exc:
                raise ValueError(
                    f"Prototype state index {state_latent_index} is out of range for `{resolved_graph_path}`."
                ) from exc
            sample_index = int(state_meta["sample_index"])
            state_position = int(state_meta["state_index"])
            try:
                sample = sample_lookup[sample_index]
            except KeyError as exc:
                raise ValueError(
                    f"Graph sample index {sample_index} from `{resolved_graph_path}` could not be resolved "
                    f"against `{resolved_graph_samples_path}`."
                ) from exc
            try:
                state = sample["states"][state_position]
            except IndexError as exc:
                raise ValueError(
                    f"Resolved dialogue `{sample.get('dialogue_id', '')}` from `{resolved_graph_samples_path}` "
                    f"does not contain state index {state_position} required by prototype "
                    f"{state_latent_index} in `{resolved_graph_path}`."
                ) from exc
            feats, seq_len = _validate_sequence_features(
                state["feats"],
                feature_dim=feature_dim,
                source=(
                    f"node `{source_node_id}` prototype state_latent_index={state_latent_index}"
                ),
                expected_seq_len=effective_max_seq_len,
            )
            if effective_max_seq_len is None:
                effective_max_seq_len = seq_len
            prototype_feats.append(feats)
            prototype_node_indices.append(node_index)

    if not eligible_node_ids:
        raise ValueError(
            "No eligible guidance-backed source nodes were found after filtering path annotations."
        )
    if effective_max_seq_len is None:
        raise ValueError("Failed to infer an effective max_seq_len from prototype state features.")

    prototype_latents = encode_selected_state_features(
        agent,
        prototype_feats,
        batch_size=max(1, int(prototype_block_size)),
    )
    num_heads = int(prototype_latents.shape[1])
    latent_dim = int(prototype_latents.shape[2])

    artifacts = CarpRuntimeArtifacts(
        agent=agent,
        config=config,
        feature_dim=feature_dim,
        max_seq_len=effective_max_seq_len,
        num_heads=num_heads,
        latent_dim=latent_dim,
        eligible_node_ids=tuple(eligible_node_ids),
        prototype_latents=prototype_latents,
        prototype_node_indices=np.asarray(prototype_node_indices, dtype=np.int32),
        guidance_by_node_id=guidance_by_node_id,
        prototype_features=np.stack(prototype_feats, axis=0).astype(np.float32, copy=False),
    )
    return artifacts


def reconstruct_graph_sample_lookup(
    graph_dump: dict[str, Any],
    all_samples: Sequence[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    state_index = list(graph_dump.get("state_index", []))
    if not state_index:
        raise ValueError("Graph dump is missing `state_index`; cannot reconstruct prototype states.")

    dialogue_to_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in all_samples:
        dialogue_to_samples[str(sample["dialogue_id"])].append(sample)

    sample_specs: dict[int, dict[str, Any]] = {}
    for meta in state_index:
        sample_index = int(meta["sample_index"])
        spec = sample_specs.setdefault(
            sample_index,
            {
                "dialogue_id": str(meta["dialogue_id"]),
                "state_count": 0,
            },
        )
        if spec["dialogue_id"] != str(meta["dialogue_id"]):
            raise ValueError(
                f"Graph sample index {sample_index} maps to multiple dialogue_ids: "
                f"{spec['dialogue_id']} vs {meta['dialogue_id']}."
            )
        spec["state_count"] += 1

    expected_dialogues = int(graph_dump.get("config", {}).get("num_dialogues", len(sample_specs)))
    if len(sample_specs) != expected_dialogues:
        raise ValueError(
            "Graph sample reconstruction mismatch: "
            f"state_index contains {len(sample_specs)} dialogues but config says {expected_dialogues}."
        )

    resolved: dict[int, dict[str, Any]] = {}
    for sample_index in range(expected_dialogues):
        if sample_index not in sample_specs:
            raise ValueError(f"Missing graph sample index {sample_index} in `state_index`.")
        spec = sample_specs[sample_index]
        candidates = dialogue_to_samples.get(spec["dialogue_id"], [])
        if not candidates:
            raise KeyError(
                f"Dialogue `{spec['dialogue_id']}` from the graph dump was not found in the provided samples."
            )

        chosen = None
        for sample in candidates:
            if len(sample["states"]) == int(spec["state_count"]):
                chosen = sample
                break
        if chosen is None:
            chosen = candidates[0]
        resolved[sample_index] = chosen
    return resolved


def encode_selected_state_features(
    agent,
    feats: Sequence[np.ndarray],
    *,
    batch_size: int,
) -> torch.Tensor:
    if not feats:
        raise ValueError("No state features were provided for encoding.")

    latents: list[torch.Tensor] = []
    for start in range(0, len(feats), batch_size):
        batch = torch.as_tensor(
            np.stack(feats[start : start + batch_size], axis=0),
            dtype=torch.float32,
            device=agent.device,
        )
        psi = agent.network.psi(batch)
        if psi.ndim == 2:
            psi = psi.unsqueeze(0)
        latents.append(psi.detach().cpu().permute(1, 0, 2).contiguous())
    return torch.cat(latents, dim=0)
