"""CARP-R / CARP-Full end to end on synthetic per-domain graphs: loading, dispatch, selection, OOD route."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from carp.agents import build_assistant_adapter  # noqa: E402
from carp.agents.carp_full import CarpFullAssistant  # noqa: E402
from carp.agents.carp_r import CarpRAssistant, RetrievedGuidance, build_assistant_turn_prompt  # noqa: E402
from carp.agents.runtime import GuidanceContext  # noqa: E402
from carp.harness.dataset import Message, normalize_topdial_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CANDIDATES = "1. First option.\n2. Second option.\n3. Third option."
HISTORY = [
    Message("assistant", "Hi! Seen any good movies lately?"),
    Message("user", "Not really, I mostly listen to music these days."),
]


class FakeLLM:
    """Hash-seeded unit embeddings and scripted generations; records every prompt."""

    max_retries = 0

    def __init__(self, dim=16):
        self.dim = dim
        self.prompts = []

    def embed_texts(self, texts, model, *, task_type=None, timeout_seconds=None):
        vectors = []
        for text in texts:
            seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)
            vector = np.random.default_rng(seed).normal(size=self.dim)
            vectors.append((vector / np.linalg.norm(vector)).tolist())
        return vectors

    def generate_text(self, prompt, model=None, **kwargs):
        self.prompts.append(prompt)
        return CANDIDATES if "Generate exactly" in prompt else "Sounds good."


@pytest.fixture(scope="module")
def runtime(annotated, tmp_path_factory):
    head, h_edge, outputs = annotated
    head_path = tmp_path_factory.mktemp("head") / "head.pt"
    torch.save({"head": head.checkpoint(), "train_config": {"c_step": 1.0}}, head_path)
    graphs_dir = Path(outputs["movie"]).parent
    return {
        "carp_head_path": head_path,
        "carp_graph_path": graphs_dir / "carp_graph.pkl",
        "carp_graph_samples_path": graphs_dir / "graph_samples.pkl",
        "h_edge": h_edge,
    }


def movie_scenario():
    path = ROOT / "data/eval/topdial_test200_seed2911.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        scenario = normalize_topdial_row(json.loads(line), source_path=str(path), dataset_kind="auto")
        if scenario.domain == "movie":
            return scenario
    raise AssertionError("no movie scenario")


def make(cls, runtime, **kwargs):
    paths = {key: value for key, value in runtime.items() if key.startswith("carp_")}
    return cls(client=FakeLLM(), model="gen", **paths, **kwargs)


def test_runtime_loads_domain_graph_and_prototypes(runtime):
    adapter = make(CarpRAssistant, runtime, carp_h_cover=1e9)
    assert adapter.ensure_runtime_for_scenario(movie_scenario())
    artifacts = adapter.runtime_artifacts
    assert adapter.active_graph_path.name == "carp_graph_movie.pkl"
    assert artifacts.max_seq_len == 1 and artifacts.num_heads == 1 and artifacts.latent_dim == 16
    assert len(artifacts.prototype_node_indices) == artifacts.prototype_latents.shape[0] > 0
    assert all(g.path_distance is not None for g in artifacts.guidance_by_node_id.values())


def test_carp_r_dispatch(runtime):
    scenario = movie_scenario()
    covered = make(CarpRAssistant, runtime, carp_h_cover=1e9)
    covered.generate_reply(scenario, list(HISTORY))
    assert "Retrieved Guidance:\nNext move:\n- " in covered.client.prompts[-1]
    meta = covered.get_assistant_meta()
    assert meta["is_ood"] == [False]
    assert meta["selected_node_id"][0].startswith("subgoal_") and meta["selected_path_distance"][0] > 0

    off_map = make(CarpRAssistant, runtime, carp_h_cover=0.0)
    off_map.generate_reply(scenario, [])  # greeting turn is always plain
    off_map.generate_reply(scenario, list(HISTORY))
    assert off_map.client.prompts == [
        build_assistant_turn_prompt(scenario, []),
        build_assistant_turn_prompt(scenario, list(HISTORY)),
    ]
    assert off_map.get_assistant_meta()["is_ood"] == [True]
    assert off_map.get_assistant_meta()["selected_node_id"] == [None]


def test_h_cover_from_thresholds_file(runtime, tmp_path):
    thresholds = tmp_path / "thresholds.json"
    thresholds.write_text(json.dumps({"h_edge": 1.0, "h_cover": 0.75}), encoding="utf-8")
    adapter = make(CarpRAssistant, runtime, carp_thresholds_path=thresholds)
    adapter.ensure_runtime_for_scenario(movie_scenario())
    assert adapter.recovery_threshold == pytest.approx(0.75)


def _guidance(node_id, path_distance):
    return GuidanceContext(
        source_node_id=node_id, goal_node_id="goal", path_node_ids=(node_id, "goal"), guidance_title="",
        guidance="", step_guidance=("step",), success_signal="", risks=(), path_distance=path_distance,
    )


def test_covered_selection_prefers_shortest_annotated_path():
    adapter = object.__new__(CarpRAssistant)
    adapter.recovery_threshold = 0.5
    ranked = [
        RetrievedGuidance("a", _guidance("a", 5.0), 0.1),
        RetrievedGuidance("b", _guidance("b", 2.0), 0.3),
        RetrievedGuidance("c", _guidance("c", 2.0), 0.2),
        RetrievedGuidance("d", _guidance("d", 1.0), 0.6),  # outside H_cover
    ]
    guidance, nearest = adapter._retrieve_guidance(ranked=ranked)
    assert guidance.source_node_id == "c" and nearest == pytest.approx(0.1)


@pytest.mark.parametrize("rule, expected", [("min_path", "c"), ("nearest", "a"), ("near_min_path", "b")])
def test_selection_rules(rule, expected):
    adapter = object.__new__(CarpRAssistant)
    adapter.recovery_threshold, adapter.carp_selection, adapter.carp_selection_margin = 0.5, rule, 0.15
    ranked = [
        RetrievedGuidance("a", _guidance("a", 5.0), 0.1),
        RetrievedGuidance("b", _guidance("b", 3.0), 0.2),  # within d_1 + margin
        RetrievedGuidance("c", _guidance("c", 1.0), 0.4),  # covered, beyond d_1 + margin
        RetrievedGuidance("d", _guidance("d", 0.5), 0.6),  # outside H_cover
    ]
    guidance, nearest = adapter._retrieve_guidance(ranked=ranked)
    assert guidance.source_node_id == expected and nearest == pytest.approx(0.1)


def test_unknown_selection_rule_is_rejected(runtime):
    with pytest.raises(ValueError, match="carp_selection"):
        make(CarpRAssistant, runtime, carp_selection="farthest")


def test_carp_full_off_map_scores_candidates_by_lookahead(runtime):
    adapter = make(CarpFullAssistant, runtime, carp_h_cover=0.0, carp_ood_top_k=5, carp_ood_num_candidates=3)
    reply = adapter.generate_reply(movie_scenario(), list(HISTORY))
    assert reply in {"First option.", "Second option.", "Third option."}
    # one candidate call, then per candidate: user, assistant, user (two lookahead steps)
    assert len(adapter.client.prompts) == 1 + 3 * 3
    assert "Generate exactly 3 candidate responses." in adapter.client.prompts[0]


def test_carp_full_projection_check_routes_to_ood(runtime, monkeypatch):
    scenario = movie_scenario()
    adapter = make(CarpFullAssistant, runtime, carp_h_cover=1e9, carp_ood_num_candidates=3)
    adapter.ensure_runtime_for_scenario(scenario)
    h_reach = adapter._effective_h_reach()
    assert h_reach == pytest.approx(runtime["h_edge"])

    monkeypatch.setattr(adapter, "_score_ood_candidate", lambda *args: h_reach * 0.5)
    assert adapter.generate_reply(scenario, list(HISTORY)) == "Sounds good."
    assert "Retrieved Guidance:" in adapter.client.prompts[-1]

    monkeypatch.setattr(adapter, "_score_ood_candidate", lambda *args: h_reach * 2.0)
    adapter.client.prompts.clear()
    assert adapter.generate_reply(scenario, list(HISTORY)) in {"First option.", "Second option.", "Third option."}
    assert "Retrieved Guidance:" in adapter.client.prompts[0]
    assert "Generate exactly 3 candidate responses." in adapter.client.prompts[1]


def test_lookahead_is_clamped_by_remaining_turns():
    adapter = object.__new__(CarpFullAssistant)
    adapter.max_turns, adapter.num_steps_lookahead = 10, 2
    exchange = [Message("assistant", "a"), Message("user", "u")]
    assert adapter._effective_lookahead_steps(exchange * 8) == 2
    assert adapter._effective_lookahead_steps(exchange * 9) == 1
    assert adapter._effective_lookahead_steps(exchange * 10) == 0


def test_registry_requires_artifacts(runtime):
    with pytest.raises(ValueError, match="carp_head_path"):
        build_assistant_adapter("carp_full", client=FakeLLM(), model="gen", carp_graph_path="x")
    adapter = build_assistant_adapter("carp_full", client=FakeLLM(), model="gen", **{
        key: value for key, value in runtime.items() if key.startswith("carp_")
    })
    assert isinstance(adapter, CarpFullAssistant)
    assert (adapter.carp_ood_top_k, adapter.carp_ood_num_candidates) == (5, 10)


def test_guided_prompt_options():
    from carp.agents.carp_r import build_guided_assistant_prompt
    from carp.harness.prompts import build_assistant_turn_prompt as harness_prompt

    scenario = movie_scenario()
    guidance = GuidanceContext(
        source_node_id="v", goal_node_id="g", path_node_ids=("v", "g"), guidance_title="", guidance="go",
        step_guidance=("Bridge to the target.",), success_signal="User asks for details.", risks=("Pushing.",),
        current_node_summary_short="User is open.", example_move="Have you seen X?", example_reply="Not yet!",
    )
    plain = build_guided_assistant_prompt(scenario, list(HISTORY), guidance)
    assert "When:" not in plain and "Example move" not in plain
    rich = build_guided_assistant_prompt(scenario, list(HISTORY), guidance, context=True, example=True)
    assert rich.startswith(build_assistant_turn_prompt(scenario, list(HISTORY)))
    for line in ("When: User is open.", "Next move:\n- Bridge to the target.", "Expected user reaction: User asks for details.",
                 "Avoid: Pushing.", "assistant: Have you seen X?\nuser: Not yet!"):
        assert line in rich
    harness = build_guided_assistant_prompt(scenario, list(HISTORY), guidance, base_prompt="harness")
    assert harness.startswith(harness_prompt(scenario, list(HISTORY)))


def test_harness_base_prompt_for_unguided_turns(runtime):
    from carp.harness.prompts import build_assistant_turn_prompt as harness_prompt

    adapter = make(CarpRAssistant, runtime, carp_h_cover=0.0, carp_base_prompt="harness")
    adapter.generate_reply(movie_scenario(), [])
    assert adapter.client.prompts == [harness_prompt(movie_scenario(), [])]
    with pytest.raises(ValueError, match="carp_base_prompt"):
        make(CarpRAssistant, runtime, carp_base_prompt="fancy")


def test_example_move_reaches_the_runtime(runtime):
    adapter = make(CarpRAssistant, runtime, carp_h_cover=1e9)
    adapter.ensure_runtime_for_scenario(movie_scenario())
    contexts = adapter.runtime_artifacts.guidance_by_node_id.values()
    assert any(c.example_move.startswith("move ") for c in contexts)


def test_lookahead_user_turns_use_the_simulator_client(runtime):
    class Simulator:
        def __init__(self):
            self.calls = []

        def generate_text(self, prompt, model=None, **kwargs):
            self.calls.append(model)
            return "user: sounds good"

    simulator = Simulator()
    adapter = make(CarpFullAssistant, runtime, lookahead_client=simulator, lookahead_model="sim-model")
    reply = adapter._simulate_one_user_turn(movie_scenario(), list(HISTORY))
    assert reply == "sounds good" and simulator.calls == ["sim-model"] and adapter.client.prompts == []
