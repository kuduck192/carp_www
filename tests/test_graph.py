"""Graph construction with the MRN distance and the ported annotation pipeline (fake LLM)."""

import json
import pickle
import re

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import carp.graph.annotate as annotate  # noqa: E402
from carp.graph.build import MRNAgentAdapter, _symmetric_pairwise_distance_matrix, build_domain_graphs  # noqa: E402
from carp.reach.head import HeadConfig, MRNHead  # noqa: E402


def synthetic_corpus(num_dialogues=40, length=5, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    corpus, rows = [], []
    for d in range(num_dialogues):
        domain = "movie" if d % 2 == 0 else "music"
        base = rng.normal(size=dim)
        states = []
        for t in range(length + 1):
            text = (
                f"[Environment]\nx\n\n[Domain]\n{domain}\n\n[Target Item]\n\"i{d}\"\n\n"
                f"[User Profile]\np\n\n[Current Dialogue State]\nturn {t}"
            )
            states.append({"kind": "state", "t": t, "text": text})
            vector = base * 0.1 + np.eye(dim)[t] * 3 + rng.normal(scale=0.1, size=dim)
            rows.append(vector / np.linalg.norm(vector))
        success = d % 3 != 0
        label = {"terminal_state": "yes" if success else "no", "accepted_target_item": "yes" if success else "no"}
        corpus.append({"dialogue_id": f"sim0_{d}", "label": label, "T": length, "states": states, "actions": []})
    return corpus, np.asarray(rows, dtype=np.float32)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    corpus, matrix = synthetic_corpus()
    torch.manual_seed(0)
    head = MRNHead(HeadConfig(input_dim=16, hidden_dim=32, latent_dim=8)).eval()
    with torch.no_grad():
        encoded = head.encode(torch.from_numpy(matrix))
        h_edge = head.distance_encoded(encoded[:-1], encoded[1:]).median().item()
    out = tmp_path_factory.mktemp("graphs")
    outputs = build_domain_graphs(head=head, corpus=corpus, matrix=matrix, h_edge=h_edge, c_step=1.0, out_dir=out, device="cpu")
    return head, h_edge, outputs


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


def _instance(schema, hint=""):
    kind = str(schema.get("type", "")).lower()
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "object":
        return {key: _instance(value, key) for key, value in schema.get("properties", {}).items()}
    if kind == "array":
        count = 12 if hint == "step_guidance" else 2
        return [_instance(schema.get("items", {}), hint) for _ in range(count)]
    if kind in ("integer", "number"):
        return 0
    return f"{hint} text"


class FakeAnnotationClient:
    execution_mode = "fake_local"

    def __init__(self, api_key=None, **_):
        pass

    def generate_text(self, prompt, model=None, **kwargs):
        payload = _instance(kwargs.get("response_schema") or {})
        if "node_id" in payload:
            match = re.search(r"(subgoal_\d+)", prompt)
            payload["node_id"] = match.group(1) if match else payload["node_id"]
        return json.dumps(payload)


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
