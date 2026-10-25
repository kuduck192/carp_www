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


def _bridge_scenario(**profile):
    from carp.harness.dataset import Scenario

    knowledge = [
        ("Anna Magdalena", "Stars", "Chen Huilin Jinchengwu Aaron Kwok"),
        ("Aaron Kwok", "Stars", "Anna Magdalena"),
        ("Kris Wu", "Stars", "Anna Magdalena"),
        ("Kris Wu", "Sings", "There Is a Place"),
        ("Anna Magdalena", "Rating", "7.6"),
    ]
    return Scenario(
        id="b", domain="movie", target_action="Movie recommendation", target_item="Anna Magdalena",
        user_profile={"Name": "Xinbin", **profile}, user_personality={}, knowledge=knowledge,
    )


def test_knowledge_bridges():
    from carp.agents.carp_r import knowledge_bridges
    from carp.harness.dataset import Scenario

    scenario = _bridge_scenario(**{"Accepted celebrities": "Aaron Kwok", "Accepted music": "There Is a Place"})
    assert knowledge_bridges(scenario) == [
        'Aaron Kwok, whom Xinbin likes, stars in "Anna Magdalena".',
        'Kris Wu stars in "Anna Magdalena" and also sings "There Is a Place", which Xinbin likes.',
    ]
    assert knowledge_bridges(_bridge_scenario()) == []
    poi = Scenario(
        id="p", domain="poi", target_action="POI recommendation", target_item="Zhaizhai Hunan Restaurant",
        user_profile={"Name": "Pingfei", "Accepted food": "Sautéed Beef Fillet"}, user_personality={},
        knowledge=[("Zhaizhai Hunan Restaurant", "Specials", "Sautéed Beef Fillet"),
                   ("Zhaizhai Hunan Restaurant", "Specials", "Steamed Fish Head")],
    )
    assert knowledge_bridges(poi) == ['"Zhaizhai Hunan Restaurant" serves Sautéed Beef Fillet, which Pingfei likes.']


def test_prompt_versions():
    from carp.agents.carp_r import build_base_assistant_prompt, build_guided_assistant_prompt

    scenario = _bridge_scenario(**{"Accepted celebrities": "Aaron Kwok"})
    legacy = build_base_assistant_prompt(scenario, list(HISTORY))
    assert legacy == build_assistant_turn_prompt(scenario, list(HISTORY))
    lean = build_base_assistant_prompt(scenario, list(HISTORY), "lean")
    assert "Drive toward" in legacy and "If the user resists" in legacy
    assert "Drive toward" not in lean and "If the user resists" not in lean

    greeting = build_base_assistant_prompt(scenario, [], opening="open", bridge=True)
    assert greeting.endswith("Do not mention the target or recommend any specific item yet.")
    assert "Opening move: greet Xinbin" in greeting and "Knowledge Bridge" not in greeting
    later = build_base_assistant_prompt(scenario, list(HISTORY), opening="open", bridge=True)
    assert "Opening move" not in later
    assert '- Aaron Kwok, whom Xinbin likes, stars in "Anna Magdalena".' in later

    guidance = GuidanceContext(
        source_node_id="v", goal_node_id="g", path_node_ids=("v", "g"), guidance_title="", guidance="go",
        step_guidance=("Bridge to the target.",), success_signal="", risks=(),
    )
    guided = build_guided_assistant_prompt(scenario, list(HISTORY), guidance, base_prompt="lean", bridge=True)
    assert guided.index("Knowledge Bridge") < guided.index("Retrieved Guidance:")

    # Once the target has been pitched, the bridge is dropped and "staged" returns to the legacy style lines.
    pitched = [*HISTORY, Message("assistant", "Have you seen Anna Magdalena?"), Message("user", "Not my genre.")]
    assert "Drive toward" not in build_base_assistant_prompt(scenario, list(HISTORY), "staged")
    after = build_base_assistant_prompt(scenario, pitched, "staged", bridge=True)
    assert after == build_assistant_turn_prompt(scenario, pitched)
    assert "Knowledge Bridge" not in build_base_assistant_prompt(scenario, pitched, "lean", bridge=True)


def test_prompt_versions_reach_the_llm(runtime):
    from carp.agents.carp_full import build_ood_batched_candidate_prompt
    from carp.agents.carp_r import build_base_assistant_prompt, knowledge_bridges

    scenario = movie_scenario()
    assert knowledge_bridges(scenario)
    adapter = make(CarpRAssistant, runtime, carp_h_cover=0.0, carp_base_prompt="lean", carp_opening="open",
                   carp_knowledge_bridge=True)
    adapter.generate_reply(scenario, [])
    adapter.generate_reply(scenario, list(HISTORY))
    assert adapter.client.prompts == [
        build_base_assistant_prompt(scenario, [], "lean", opening="open"),
        build_base_assistant_prompt(scenario, list(HISTORY), "lean", bridge=True),
    ]
    with pytest.raises(ValueError, match="carp_opening"):
        make(CarpRAssistant, runtime, carp_opening="loud")

    full = make(CarpFullAssistant, runtime, carp_h_cover=0.0, carp_ood_num_candidates=3, carp_base_prompt="lean",
                carp_knowledge_bridge=True)
    full.generate_reply(scenario, list(HISTORY))
    candidate_prompt = full.client.prompts[0]
    assert "Knowledge Bridge" in candidate_prompt and "now, tonight, this weekend" not in candidate_prompt
    assert "now, tonight, this weekend" in build_ood_batched_candidate_prompt(scenario, list(HISTORY), [], num_candidates=3)


def test_concurrent_workers_share_one_runtime_load(runtime):
    from concurrent.futures import ThreadPoolExecutor

    from carp.agents.carp_r import _load_agent_checkpoint
    from carp.agents.runtime import load_runtime_artifacts_impl

    calls = []

    def counting_loader(path):
        calls.append(path)
        return _load_agent_checkpoint(path)

    graphs_dir = Path(runtime["carp_graph_path"]).parent
    annotations = graphs_dir.parent / "path_annotations" / "carp_graph" / "movie"
    cache = {}

    def load(_):
        return load_runtime_artifacts_impl(
            checkpoint_path=runtime["carp_head_path"], graph_path=graphs_dir / "carp_graph_movie.pkl",
            node_annotations_path=annotations / "node_annotations.jsonl",
            path_guidance_path=annotations / "path_guidance.jsonl", graph_samples_path=runtime["carp_graph_samples_path"],
            prototype_block_size=64, load_agent_checkpoint=counting_loader, runtime_cache=cache,
        )

    with ThreadPoolExecutor(8) as pool:
        loaded = list(pool.map(load, range(8)))
    assert len(calls) == 1 and all(item is loaded[0] for item in loaded)


def test_random_route_ablation(runtime):
    scenario = movie_scenario()
    never = make(CarpFullAssistant, runtime, carp_h_cover=0.0, carp_route="random", carp_route_probability=0.0,
                 carp_ood_num_candidates=3)
    never.generate_reply(scenario, list(HISTORY))
    assert len(never.client.prompts) == 1 and "Retrieved Guidance:" in never.client.prompts[0]
    assert never.get_assistant_meta()["is_ood"] == [False]
    always = make(CarpFullAssistant, runtime, carp_h_cover=1e9, carp_route="random", carp_route_probability=1.0,
                  carp_ood_num_candidates=3)
    always.generate_reply(scenario, list(HISTORY))
    assert "Generate exactly 3 candidate responses." in always.client.prompts[0]
    assert always.get_assistant_meta()["is_ood"] == [True]
    with pytest.raises(ValueError, match="carp_route"):
        make(CarpFullAssistant, runtime, carp_route="sometimes")


def test_cosine_distance_ablation(runtime):
    scenario = movie_scenario()
    adapter = make(CarpFullAssistant, runtime, carp_distance="cosine", carp_h_reach=0.25)
    adapter.ensure_runtime_for_scenario(scenario)
    assert adapter._effective_h_reach() == 0.25
    ranked = adapter._rank_guidance_for_history(scenario, list(HISTORY))
    query = adapter._build_current_state_feature(scenario, list(HISTORY)).reshape(-1)
    artifacts = adapter.runtime_artifacts
    feats = artifacts.prototype_features.reshape(len(artifacts.prototype_node_indices), -1)
    cos = 1 - feats @ query / (np.linalg.norm(feats, axis=1) * np.linalg.norm(query))
    best = int(artifacts.prototype_node_indices[int(np.argmin(cos))])
    assert ranked[0].node_id == artifacts.eligible_node_ids[best]
    assert ranked[0].distance == pytest.approx(float(cos.min()), abs=1e-5)
    assert [r.distance for r in ranked] == sorted(r.distance for r in ranked)


def test_direct_llm_baseline_uses_the_harness_prompt_only():
    from carp.agents import DirectLLMAssistant
    from carp.harness.prompts import build_assistant_turn_prompt as harness_prompt

    adapter = build_assistant_adapter("llm", client=FakeLLM(), model="gen", carp_head_path="unused")
    assert isinstance(adapter, DirectLLMAssistant)
    scenario = movie_scenario()
    assert adapter.generate_reply(scenario, list(HISTORY)) == "Sounds good."
    assert adapter.client.prompts == [harness_prompt(scenario, list(HISTORY))]
    assert "Drive toward" not in adapter.client.prompts[0] and "Opening move" not in adapter.client.prompts[0]
