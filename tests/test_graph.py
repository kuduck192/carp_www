"""Graph construction with the MRN distance and the ported annotation pipeline (fake LLM)."""

import json
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import carp.graph.annotate as annotate  # noqa: E402
from carp.graph.build import MRNAgentAdapter, _symmetric_pairwise_distance_matrix  # noqa: E402
from conftest import FakeAnnotationClient  # noqa: E402


def test_domain_graphs_and_thresholds(built):
    _, h_edge, outputs = built
    assert set(outputs) == {"movie", "music"}
    graph = pickle.load(open(outputs["movie"], "rb"))
    config = graph["config"]
    assert config["ENABLE_SCC_STITCHING"] is False
    assert config["USE_TERMINAL_PROTOTYPE_SUBGOALS_AS_GOAL_NODES"] is True
    assert config["H_CLUSTER"] == pytest.approx(h_edge / 2)
    assert config["H_REACH"] == pytest.approx(h_edge)
    assert graph["planning_stitch_summary"]["stitches_added"] == 0
    assert graph["goal_node_ids_by_label"]["pos"]


def test_edges_respect_directed_cutoff(built):
    _, h_edge, outputs = built
    graph = pickle.load(open(outputs["movie"], "rb"))
    node_ids = list(graph["planning_node_ids"])
    distances = np.asarray(graph["planning_prototype_distance_matrix"])
    for (source, target), meta in graph["planning_prototype_edge_meta"].items():
        i, j = node_ids.index(source), node_ids.index(target)
        assert distances[i, j] <= h_edge + 1e-6, (source, target, meta)


def test_symmetric_cluster_distance(built):
    head = built[0]
    agent = MRNAgentAdapter(head, c_step=1.0)
    with torch.no_grad():
        latents = head.encode(torch.randn(6, 16))[:, None, :]
    sym = _symmetric_pairwise_distance_matrix(agent, latents, latents, num_heads=1, latent_dim=latents.shape[-1])
    assert torch.allclose(sym, sym.T)


def test_annotation_pipeline_with_fake_llm(built, tmp_path, monkeypatch):
    _, _, outputs = built
    monkeypatch.setattr(
        annotate, "resolve_generation_runtime", lambda **_: ("vllm", (), lambda env: "local", FakeAnnotationClient)
    )
    result = annotate.run_annotation(
        annotate.Path(outputs["movie"]),
        output_dir=tmp_path / "ann",
        model_name="fake",
        top_k=5,
        request_shard_size=5,
        dijkstra_sample_size=5,
        local_request_max_retries=0,
        verbose=False,
    )
    validation = result["validation"]
    assert validation["path_guidance_count"] == validation["path_manifest_count"] > 0
    assert not validation["dijkstra_mismatch_sources"]
    rows = [json.loads(line) for line in open(tmp_path / "ann" / "path_guidance.jsonl")]
    assert all("path_distance" in row and row["step_guidance"] for row in rows)


def _legacy_cluster_distance_matrix(prototype_distances, prototype_cluster_ids, num_clusters, distance_topk):
    """The original pairwise loop, kept as the reference for the vectorized version."""
    positions = {c: [] for c in range(num_clusters)}
    for position, cluster_id in enumerate(prototype_cluster_ids.tolist()):
        positions[int(cluster_id)].append(position)
    out = np.full((num_clusters, num_clusters), np.inf, dtype=np.float32)
    for src, src_pos in positions.items():
        for tgt, tgt_pos in positions.items():
            if src == tgt:
                continue
            per_source = prototype_distances[np.ix_(src_pos, tgt_pos)].min(dim=1).values
            k = min(int(distance_topk), int(per_source.numel()))
            out[src, tgt] = float(torch.topk(per_source, k=k, largest=False).values.mean().item())
    return out


def test_vectorized_cluster_distance_matches_legacy_loop(built):
    from carp.graph.build import (
        _compute_cluster_prototype_distance_matrix,
        _flatten_cluster_prototype_bank,
        _pairwise_distance_matrix,
    )

    head = built[0]
    agent = MRNAgentAdapter(head, c_step=1.0)
    rng = np.random.default_rng(0)
    with torch.no_grad():
        latents = head.encode(torch.randn(60, 16))[:, None, :]
    distance_topk = 4
    clusters = [rng.choice(60, size=int(rng.integers(1, 8)), replace=True).tolist() for _ in range(9)]
    fast = _compute_cluster_prototype_distance_matrix(
        agent, clusters, latents, num_heads=1, latent_dim=latents.shape[-1],
        graph_batch_size=16, prototype_block=16, distance_topk=distance_topk,
    )
    indices, cluster_ids = _flatten_cluster_prototype_bank([c[:distance_topk] for c in clusters])
    distances = _pairwise_distance_matrix(agent, latents[indices], latents[indices], num_heads=1,
                                          latent_dim=latents.shape[-1])
    reference = _legacy_cluster_distance_matrix(distances, cluster_ids, len(clusters), distance_topk)
    assert np.allclose(fast, reference, rtol=1e-5, atol=1e-6)


def test_observed_transition_node_distances(built):
    from carp.graph.build import observed_transition_node_distances

    graph = pickle.load(open(built[2]["movie"], "rb"))
    values = observed_transition_node_distances(graph)
    assert values.size > 0 and np.isfinite(values).all() and (values >= 0).all()
