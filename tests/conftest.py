"""Shared synthetic corpus, per-domain planning graphs and a fake structured-output LLM."""

import json
import re

import numpy as np
import pytest


def synthetic_corpus(num_dialogues=40, length=5, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    corpus, rows = [], []
    for d in range(num_dialogues):
        domain = "movie" if d % 2 == 0 else "music"
        base = rng.normal(size=dim)
        states = []
        for t in range(length + 1):
            turns = "".join(f"system: move {d}-{k}\nuser: reply {d}-{k}\n" for k in range(t)) or "[Empty Conversation]"
            text = (
                f"[Environment]\nx\n\n[Domain]\n{domain}\n\n[Target Item]\n\"i{d}\"\n\n"
                f"[User Profile]\np\n\n[Current Dialogue State]\n{turns}"
            )
            states.append({"kind": "state", "t": t, "text": text})
            vector = base * 0.1 + np.eye(dim)[t] * 3 + rng.normal(scale=0.1, size=dim)
            rows.append(vector / np.linalg.norm(vector))
        success = d % 3 != 0
        label = {"terminal_state": "yes" if success else "no", "accepted_target_item": "yes" if success else "no"}
        corpus.append({"dialogue_id": f"sim0_{d}", "label": label, "T": length, "states": states, "actions": []})
    return corpus, np.asarray(rows, dtype=np.float32)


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


def fake_guidance(prompt, schema):
    """Schema-valid guidance for the one-stage annotator."""
    node_id = schema["properties"]["node_id"]["enum"][0]
    return json.dumps(
        {
            "node_id": node_id,
            "summary_short": f"situation of {node_id}",
            "user_stance": "receptive",
            "next_move": f"next move from {node_id}",
            "success_signal": "user agrees",
            "risk": "pushing too hard",
        }
    )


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


@pytest.fixture(scope="session")
def built(tmp_path_factory):
    """Head, H_edge and per-domain graphs under <root>/graphs (runtime layout)."""
    torch = pytest.importorskip("torch")
    from carp.graph.build import build_domain_graphs
    from carp.reach.head import HeadConfig, MRNHead

    corpus, matrix = synthetic_corpus()
    torch.manual_seed(0)
    head = MRNHead(HeadConfig(input_dim=16, hidden_dim=32, latent_dim=8)).eval()
    with torch.no_grad():
        encoded = head.encode(torch.from_numpy(matrix))
        h_edge = head.distance_encoded(encoded[:-1], encoded[1:]).median().item()
    root = tmp_path_factory.mktemp("carp")
    outputs = build_domain_graphs(
        head=head, corpus=corpus, matrix=matrix, h_edge=h_edge, c_step=1.0, out_dir=root / "graphs", device="cpu"
    )
    return head, h_edge, outputs


@pytest.fixture(scope="session")
def annotated(built):
    """One-stage guidance for every domain graph in the canonical <root>/path_annotations/carp_graph/<domain>/."""
    from pathlib import Path

    from carp.graph.guidance import annotate_graph

    _, _, outputs = built
    for domain, graph_pkl in outputs.items():
        graph_pkl = Path(graph_pkl)
        out_dir = graph_pkl.parent.parent / "path_annotations" / "carp_graph" / domain
        annotate_graph(graph_pkl, out_dir, generate=fake_guidance, domain=domain, workers=4)
    return built
