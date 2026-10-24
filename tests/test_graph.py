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
