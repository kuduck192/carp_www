"""Ported planning baselines (ProCoT, EnPL, SCOPE) with fake clients, a synthetic plan bank and tiny CPU models."""

import functools
import hashlib
import json
import threading

import pytest

torch = pytest.importorskip("torch")

from carp.agents import build_assistant_adapter, enpl, scope  # noqa: E402
from carp.agents.baseline_context import ROOT_SEED, derived_seed, digest, visible_context  # noqa: E402
from carp.agents.procot import (  # noqa: E402
    PCOT_DEMONSTRATION,
    PCOT_INSTRUCTION,
    build_procot_prompt,
    parse_procot,
)
from carp.agents.scope_models import (  # noqa: E402
    EMBEDDING_DIM,
    HeirarchicalMoE,
    SearchConfig,
    SemanticMCTS,
    TransitionEnsemble,
    fork_rng,
    seed_all,
)
from carp.harness.dataset import Message, Scenario  # noqa: E402
from carp.llm.vllm_client import VllmClient  # noqa: E402

HISTORY = [
    Message("assistant", 'Hi Kunlin! Do you like "July Rhapsody"?'),
    Message("user", "Yes, I loved it."),
]
PROCOT_OUTPUT = (
    'The current topics are ["July Rhapsody"]. To bridge the current topics with the target topics, the next '
    'topics are ["Hong Kong films"]. Based on the predicted next topics, the response is "Then you may enjoy Anna '
    'Magdalena too!".'
)


def scenario(dataset_name="topdial"):
    return Scenario(
        id="s1",
        domain="movie",
        target_action="Movie recommendation",
        target_item="Anna Magdalena",
        user_profile={"Name": "Kunlin Mo", "Accepted movies": "July Rhapsody; Throw Down", "Accepted music": "Sleep"},
        user_personality={},
        knowledge=[("Anna Magdalena", "Director", "Yee Chung-man")],
        dataset_name=dataset_name,
    )


class FakeLLM:
    """Scripted generations keyed on the prompt's last line; records prompts and request options."""

    def __init__(self, reply=PROCOT_OUTPUT):
        self.reply = reply
        self.calls = []

    def generate_text(self, prompt, model=None, **kwargs):
        self.calls.append((prompt, kwargs))
        last = prompt.rsplit("\n", 1)[-1]
        if last == "Plan:":
            return "1. AI asks about films.\n2. AI recommends the target."
        if last == "Next-turn response:":
            return "AI: How about Anna Magdalena?\nUser: maybe"
        if callable(self.reply):
            return self.reply(prompt, kwargs)
        return self.reply


def test_visible_context_and_seeds_match_the_ported_contract():
    assert json.loads(visible_context(scenario())) == {
        "target": ["Movie recommendation", "Anna Magdalena"],
        "profile": {"Name": "Kunlin Mo", "Accepted movies": "July Rhapsody; Throw Down", "Accepted music": "Sleep"},
        "knowledge": [["Anna Magdalena", "Director", "Yee Chung-man"]],
    }
    expected = hashlib.sha256(json.dumps(["x"], separators=(",", ":")).encode()).hexdigest()
    assert digest(["x"]) == expected
    assert derived_seed(17, "s1", "p", 1, 2) == int(digest([17, "s1", "p", 1, 2])[:8], 16) % 2**31


def test_sampling_options_reach_the_payload_only_when_given():
    client = VllmClient(base_url="http://127.0.0.1:1/v1")
    common = dict(temperature=0.0, max_output_tokens=8, thinking_level="none", seed=None,
                  response_mime_type=None, response_schema=None)
    assert "top_p" not in client.build_chat_payload("hi", "m", **common)
    payload = client.build_chat_payload("hi", "m", **{**common, "seed": 3}, top_p=0.8, top_k=20)
    assert (payload["top_p"], payload["top_k"], payload["seed"]) == (0.8, 20, 3)


def test_procot_prompt_parser_and_adapter():
    prompt = build_procot_prompt(scenario(), HISTORY)
    assert prompt.startswith(PCOT_INSTRUCTION + " " + PCOT_DEMONSTRATION + ' The target topic is "Anna Magdalena". </s>')
    assert prompt.endswith(
        " Visible scenario context: " + visible_context(scenario())
        + ' The conversation history is ["system": Hi Kunlin! Do you like "July Rhapsody"?, "user": Yes, I loved it.]'
        + " Please reply: "
    )

    parsed = parse_procot(PROCOT_OUTPUT)
    assert parsed.format_valid and parsed.response == "Then you may enjoy Anna Magdalena too!"
    assert parsed.next_topics == '["Hong Kong films"]'
    echoed = parse_procot('The response is "Sure!" </s> The conversation history is ["user": x]')
    assert echoed.format_valid and echoed.response == "Sure!"
    raw = parse_procot("Hello there.")
    assert not raw.format_valid and raw.response == "Hello there."
    assert parse_procot("").response == ""

    # The opening is the direct-LLM baseline's turn: same prompt and request options.
    adapter = build_assistant_adapter("procot", client=FakeLLM("assistant: Hello Kunlin!"), model="gen",
                                      max_output_tokens=64)
    direct = build_assistant_adapter("llm", client=FakeLLM("assistant: Hello Kunlin!"), model="gen",
                                     max_output_tokens=64)
    assert adapter.generate_reply(scenario(), []) == direct.generate_reply(scenario(), []) == "Hello Kunlin!"
    assert adapter.client.calls == direct.client.calls
    adapter.client.reply = PROCOT_OUTPUT
    assert adapter.generate_reply(scenario(), HISTORY) == "Then you may enjoy Anna Magdalena too!"
    prompt, options = adapter.client.calls[-1]
    assert prompt == build_procot_prompt(scenario(), HISTORY)
    assert options["temperature"] == 0.0 and options["max_output_tokens"] == 64 and "seed" not in options
    meta = adapter.get_assistant_meta()
    assert [turn["turn"] for turn in meta["turns"]] == [0, 1] and meta["turns"][0]["opening"] == "harness"
    assert meta["turns"][1]["format_valid"]
    adapter.generate_reply(scenario(), [])
    assert len(adapter.get_assistant_meta()["turns"]) == 1


def bank_entry(index, domain, entities, group, consistency):
    return {
        "entry_id": f"e{index}",
        "source_dataset": "DuRecDial2.0",
        "source_split": "train",
        "source_conversation_id": f"c{group}",
        "duplicate_group_id": f"g{group}",
        "candidate_index": 0,
        "plan_text": f"1. Plan {index} step one.\n2. Plan {index} step two.",
        "user_profile": {"Name": f"User {index}"},
        "goal_raw": "",
        "target_items": ["Movie recommendation", f"T{index}"],
        "demonstration_target": f"T{index}",
        "target_resolution": "canonical",
        "retrieval_domain": domain,
        "retrieval_entities": sorted(entities),
        "conversation_hash": f"h{index}",
        "entity_sequence": [],
        "consistency_score": consistency,
        "extraction_config_hash": "x",
        "bank_build_config_hash": "x",
    }


@pytest.fixture()
def bank_paths(tmp_path):
    rows = [
        bank_entry(1, "movie", {"july rhapsody", "throw down"}, 1, 0.4),
        bank_entry(2, "movie", {"july rhapsody"}, 1, 0.9),  # same source conversation as e1
        bank_entry(3, "movie", {"anna magdalena"}, 2, 0.1),
        bank_entry(4, "movie", set(), 3, 0.99),
        bank_entry(5, "music", {"july rhapsody", "throw down", "anna magdalena"}, 4, 0.9),  # other domain
        bank_entry(6, "movie", {"other"}, 5, 0.5),
    ]
    bank = tmp_path / "plan-bank.jsonl"
    bank.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    manifest = tmp_path / "bank-manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 2, "status": "complete", "bank_sha256": hashlib.sha256(bank.read_bytes()).hexdigest(),
        "eligible_splits": ["train"], "test_bodies": "sealed", "entries": len(rows),
    }), encoding="utf-8")
    return {"enpl_bank_path": bank, "enpl_bank_manifest_path": manifest}


def test_enpl_retrieval_ranks_same_domain_overlap_with_distinct_sources(bank_paths):
    entries = enpl.load_bank(bank_paths["enpl_bank_path"], bank_paths["enpl_bank_manifest_path"]).entries
    domain, entities = enpl.extract_domain_entities(scenario().user_profile, ["Movie recommendation", "Anna Magdalena"])
    assert domain == "movie" and entities == ("anna magdalena", "july rhapsody", "throw down")
    picked = enpl.retrieve_plans(entries, scenario().user_profile, ["Movie recommendation", "Anna Magdalena"])
    assert [item.entry.entry_id for item in picked] == ["e1", "e3", "e4"]
    assert [item.overlap_score for item in picked] == [2, 1, 0] and picked[2].zero_overlap_fallback


def test_enpl_prompts_budget_and_adapter(bank_paths):
    with pytest.raises(ValueError, match="enpl_bank_manifest_path"):
        build_assistant_adapter("enpl", client=FakeLLM(), model="gen", enpl_bank_path="x")
    adapter = build_assistant_adapter("enpl", client=FakeLLM(), model="gen", **bank_paths)
    assert adapter.generate_reply(scenario(), list(HISTORY)) == "How about Anna Magdalena?"
    (plan_prompt, _), (response_prompt, _) = adapter.client.calls
    visible = enpl.visible_scenario(scenario())
    frozen_plan = enpl.render_plan_prompt(visible, adapter.retrieve(scenario()))
    assert plan_prompt == enpl.with_history(frozen_plan, HISTORY)
    assert plan_prompt.endswith(
        "The observed conversation history follows as chat messages.\n"
        'assistant: Hi Kunlin! Do you like "July Rhapsody"?\nuser: Yes, I loved it.\nPlan:'
    )
    assert "Example 3:" in plan_prompt and plan_prompt.startswith(enpl.ENPL_PLAN_POLICY + "\nExamples:\n")
    plan = "1. AI asks about films.\n2. AI recommends the target."
    assert response_prompt == enpl.with_history(enpl.render_response_prompt(visible, plan), HISTORY)
    assert response_prompt.endswith("user: Yes, I loved it.\nNext-turn response:")
    turn = adapter.get_assistant_meta()["turns"][0]
    assert turn["plan_format"] == "numbered" and turn["plan_steps"] == 2 and turn["plan_format_valid"]
    assert turn["retrieved_entry_ids"] == ["e1", "e3", "e4"] and not turn["response_format_valid"]
    assert turn["plan_prompt_sha256"] == digest(frozen_plan)

    # The character cap drops the lowest-ranked demonstrations, down to none.
    retrieved = adapter.retrieve(scenario())
    one = enpl.render_plan_prompt(visible, retrieved[:1])
    used = enpl.history_characters(HISTORY)
    prompt, examples = enpl.bounded_plan_prompt(visible, retrieved, HISTORY, len(one) + used)
    assert prompt == one and len(examples) == 1
    prompt, examples = enpl.bounded_plan_prompt(visible, retrieved, HISTORY, 10)
    assert examples == () and prompt == enpl.render_plan_prompt(visible, ())
    tight = build_assistant_adapter("enpl", client=FakeLLM(), model="gen", enpl_max_input_characters=10, **bank_paths)
    tight.generate_reply(scenario(), [])
    assert tight.get_assistant_meta()["turns"][0]["context_overflow"]


class Shift(torch.nn.Module):
    def __init__(self, offset):
        super().__init__()
        self.offset = offset

    def forward(self, states):
        return 0.9 * states + self.offset


class FakeEncoder:
    def embed(self, messages):
        seed = int(hashlib.sha256(json.dumps(messages).encode()).hexdigest()[:8], 16)
        return torch.randn(EMBEDDING_DIM, generator=torch.Generator().manual_seed(seed)), len(messages)


class FakeReward(torch.nn.Module):
    def forward(self, state, goal):
        return torch.sigmoid(-(state - goal).norm(dim=-1) / 32)


def fake_transitions(dimension=EMBEDDING_DIM):
    offsets = [torch.full((dimension,), 0.1 * (k + 1)) for k in range(4)]
    return TransitionEnsemble(
        {"human_llm": [Shift(o) for o in offsets], "llm_human": [Shift(-o) for o in offsets]}, "cpu"
    )


def test_semantic_mcts_runs_a_fixed_simulation_count_reproducibly():
    dimension = 16
    goal, state = torch.zeros(dimension), torch.ones(dimension)
    actions = torch.stack([torch.full((dimension,), -0.2 * k) for k in range(5)])
    runs = [
        SemanticMCTS(
            fake_transitions(dimension), FakeReward(), goal, SearchConfig(simulations=6, q_update_steps=5), "cpu", seed=7,
            dimension=dimension,
        ).run(state, actions)
        for _ in range(2)
    ]
    (values, trace), (values_again, _) = runs
    assert values == values_again and trace["simulations"] == 6
    assert sum(trace["root_action_visits"]) == len(actions) + 5


def test_vendored_moe_gating_draws_from_the_seeded_torch_rng():
    moe = HeirarchicalMoE(8).eval()
    inputs = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(0))
    outputs = []
    for _ in range(2):
        with fork_rng(torch.device("cpu")):
            seed_all(3)
            outputs.append(moe(inputs)[0])
    assert torch.equal(outputs[0], outputs[1])


@pytest.fixture()
def scope_runtime(monkeypatch):
    runtime = scope.ScopeRuntime(
        encoder=FakeEncoder(), transitions=fake_transitions(), reward=FakeReward(), reward_dataset="TopDial",
        provenance={"llama_guard_manifest_sha256": "lg"},
    )
    monkeypatch.setattr(scope, "load_scope_runtime", lambda *args, **kwargs: runtime)
    # Two Q-updates per backup keep the 1024-d search fast on CPU.
    monkeypatch.setattr(scope, "SearchConfig", functools.partial(SearchConfig, q_update_steps=2))
    return {
        "scope_llama_guard_path": "lg",
        "scope_llama_guard_manifest_path": "lg.json",
        "scope_transition_path": "tr",
        "scope_reward_path": "rw.pt",
        "scope_device": "cpu",
        "scope_simulations": 4,
    }


def test_scope_samples_seeded_candidates_and_picks_by_search(scope_runtime):
    with pytest.raises(ValueError, match="scope_reward_path"):
        build_assistant_adapter("scope", client=FakeLLM(), model="gen", scope_llama_guard_path="lg")

    def reply(prompt, options):
        return f"assistant: Candidate {options['seed'] % 97}"

    replies, metas = [], []
    for _ in range(2):
        adapter = build_assistant_adapter("scope", client=FakeLLM(reply), model="gen", max_output_tokens=64,
                                          **scope_runtime)
        replies.append(adapter.generate_reply(scenario(), []))
        metas.append(adapter.get_assistant_meta())
        calls = adapter.client.calls
    assert replies[0] == replies[1] and metas[0] == metas[1]
    turn = metas[0]["turns"][0]
    seeds = [derived_seed(ROOT_SEED, "s1", "scope-candidate", index, 0) for index in range(5)]
    assert turn["candidate_seeds"] == seeds and [options["seed"] for _, options in calls] == seeds
    assert all(
        (options["temperature"], options["top_p"], options["top_k"], options["max_output_tokens"]) == (0.7, 0.8, 20, 64)
        for _, options in calls
    )
    from carp.harness.prompts import build_assistant_turn_prompt

    assert all(prompt == build_assistant_turn_prompt(scenario(), []) for prompt, _ in calls)
    assert replies[0] == turn["candidates"][turn["selected"]] and replies[0].startswith("Candidate ")
    assert turn["simulations"] == 4 and turn["semantic_tokens"] == [1, 2, 2, 2, 2, 2]
    assert metas[0]["llama_guard_manifest_sha256"] == "lg"

    adapter.generate_reply(scenario(), list(HISTORY))
    assert [t["turn"] for t in adapter.get_assistant_meta()["turns"]] == [0, 1]
    with pytest.raises(ValueError, match="trained on TopDial"):
        adapter.generate_reply(scenario("durecdial"), [])



def test_scope_v2_samples_candidates_from_the_carp_prompt(scope_runtime):
    from carp.agents.carp_r import build_base_assistant_prompt

    with pytest.raises(ValueError, match="scope_candidate_prompt"):
        build_assistant_adapter("scope", client=FakeLLM(), model="gen", scope_candidate_prompt="other", **scope_runtime)
    adapter = build_assistant_adapter("scope", client=FakeLLM(), model="gen", scope_candidate_prompt="carp",
                                      **scope_runtime)
    adapter.generate_reply(scenario(), [])
    adapter.generate_reply(scenario(), list(HISTORY))
    prompts = [prompt for prompt, _ in adapter.client.calls]
    assert prompts[0] == build_base_assistant_prompt(scenario(), [], "legacy", opening="open")
    assert "Opening move:" in prompts[0] and "Opening move:" not in prompts[-1]
    assert prompts[-1] == build_base_assistant_prompt(scenario(), list(HISTORY), "legacy", opening="open")
    assert adapter.get_assistant_meta()["candidate_prompt"] == "carp"

class FakePolicyModel(torch.nn.Module):
    """Confident (System 1) on short inputs, flat (System 2) on long ones."""

    def __init__(self, threshold):
        super().__init__()
        self.threshold = threshold
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask):
        flat = torch.full((1, 6), 1 / 6)
        sharp = torch.tensor([[0.05, 0.05, 0.05, 0.05, 0.75, 0.05]])
        probs = sharp if input_ids.shape[1] < self.threshold else flat
        return {"action_probs": probs, "q_values": torch.zeros(1, 6)}


class FakeTokenizer:
    cls_token_id, sep_token_id = 0, 2

    def encode(self, text, add_special_tokens=False):
        return [5] * max(1, len(text) // 40)


class DPDPClient(FakeLLM):
    def generate_text(self, prompt, model=None, **kwargs):
        self.calls.append((prompt, kwargs))
        if kwargs.get("structured_choice"):
            return ("interested", "accepted", "no_progress")[kwargs["seed"] % 3]
        if prompt.startswith("Now enter the role-playing mode"):
            return "user: Maybe, tell me more."
        return f"assistant: move {len(self.calls)}"


@pytest.fixture()
def dpdp_runtime(monkeypatch):
    from carp.agents import dpdp

    def load(threshold):
        runtime = dpdp.DPDPRuntime(FakePolicyModel(threshold), FakeTokenizer(),
                                   dpdp.CHECKPOINT_SHA256["topdial"], threading.Lock())
        monkeypatch.setattr(dpdp, "load_dpdp_runtime", lambda *args, **kwargs: runtime)

    return load


def build_dpdp(**kwargs):
    simulator = DPDPClient()
    adapter = build_assistant_adapter("dpdp", client=DPDPClient(), lookahead_client=simulator, model="gen",
                                      lookahead_model="sim", dpdp_checkpoint_path="c.pt", dpdp_encoder_path="enc",
                                      dpdp_device="cpu", max_output_tokens=64, **kwargs)
    return adapter, simulator


def test_dpdp_opening_and_system1(dpdp_runtime):
    from carp.agents import dpdp

    with pytest.raises(ValueError, match="dpdp_encoder_path"):
        build_assistant_adapter("dpdp", client=DPDPClient(), model="gen", dpdp_checkpoint_path="c.pt")
    dpdp_runtime(threshold=10_000)
    adapter, simulator = build_dpdp()
    direct = build_assistant_adapter("llm", client=DPDPClient(), model="gen", max_output_tokens=64)
    assert adapter.generate_reply(scenario(), []) == direct.generate_reply(scenario(), [])
    assert adapter.client.calls == direct.client.calls
    assert adapter.generate_reply(scenario(), list(HISTORY)) == "move 2"
    prompt, options = adapter.client.calls[-1]
    assert prompt == dpdp.realizer_system_prompt(scenario(), "recommend") + (
        '\nassistant: Hi Kunlin! Do you like "July Rhapsody"?\nuser: Yes, I loved it.'
    )
    assert options["temperature"] == 0.0 and "seed" not in options and not simulator.calls
    turn = adapter.get_assistant_meta()["turns"][1]
    assert (turn["system"], turn["action"], turn["confidence_gap"]) == ("system1", "recommend", pytest.approx(0.7))
    with pytest.raises(ValueError, match="not the durecdial one"):
        adapter.generate_reply(scenario("durecdial"), [])


def test_dpdp_system2_searches_with_the_harness_simulator_and_seeded_critic(dpdp_runtime):
    from carp.agents import dpdp
    from carp.harness.prompts import build_user_turn_prompt

    dpdp_runtime(threshold=0)
    replies, metas = [], []
    for _ in range(2):
        adapter, simulator = build_dpdp()
        replies.append(adapter.generate_reply(scenario(), list(HISTORY)))
        metas.append(adapter.get_assistant_meta())
    assert replies[0] == replies[1] and metas[0] == metas[1]
    turn = metas[0]["turns"][0]
    assert turn["system"] == "system2" and sum(turn["root_visits"]) == 10
    assert replies[0] in {s["assistant"] for node in turn["tree"].values() for v in node["realizations"].values()
                          for s in v}
    critic = [(p, o) for p, o in adapter.client.calls if o.get("structured_choice")]
    assistant = [(p, o) for p, o in adapter.client.calls if not o.get("structured_choice")]
    assert len(critic) == 10 * len(assistant) == 10 * len(simulator.calls)
    assert all((o["temperature"], o["top_p"], o["top_k"], o["max_output_tokens"]) == (0.7, 0.8, 20, 8)
               and o["structured_choice"] == list(dpdp.REWARD_VALUES) for _, o in critic)
    assert len({o["seed"] for _, o in critic}) == len(critic)
    assert critic[0][0].startswith(dpdp.CRITIC_POLICY + "\n{")
    # Equal priors: the first simulation takes the lowest action index.
    assert assistant[0][0].startswith(dpdp.rollout_system_prompt(scenario(), dpdp.ACTIONS[0]) + "\nassistant: Hi")
    first_user_prompt, options = simulator.calls[0]
    realized = [*HISTORY, Message("assistant", "move 1")]
    assert first_user_prompt == build_user_turn_prompt(scenario(), realized) and options["temperature"] == 0.0


def test_dpdp_rollout_rules():
    from carp.agents.dpdp_models import explicit_acceptance, explicit_refusal

    accepted = [("assistant", "Try Anna Magdalena?"), ("user", "Great, I will watch Anna Magdalena tonight.")]
    assert explicit_acceptance(accepted, "Anna Magdalena")
    assert not explicit_acceptance([("user", "Maybe I will watch Anna Magdalena.")], "Anna Magdalena")
    assert explicit_refusal([("user", "No thanks."), ("user", "ok")]) and not explicit_refusal([("assistant", "no thanks")])


class TEPLPolicyModel(torch.nn.Module):
    """The same action probabilities for every state."""

    def __init__(self, probabilities):
        super().__init__()
        self.probabilities = torch.tensor([probabilities])
        self.anchor = torch.nn.Parameter(torch.zeros(1))

    def forward(self, input_ids, attention_mask):
        return self.probabilities


class TEPLTokenizer:
    cls_token_id, sep_token_id = 0, 2

    def tokenize(self, text):
        return text.split()

    def convert_tokens_to_ids(self, tokens):
        return [5] * len(tokens)


class TEPLClient(FakeLLM):
    def generate_text(self, prompt, model=None, **kwargs):
        from carp.agents import tepl

        self.calls.append((prompt, kwargs))
        if prompt.startswith(tepl.USER_POLICY):
            return "user: Maybe, tell me more."
        return f"assistant: move {len(self.calls)}"


@pytest.fixture()
def tepl_runtime(monkeypatch):
    from carp.agents import tepl
    from carp.agents.tepl_models import ExperienceMemory

    # An accepted experience whose continuation names the target, and a rejected one.
    memory = ExperienceMemory(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), [1.0, 0.0], [2, 4],
                              [["try anna magdalena?"], ["how about a song?"]])
    runtime = tepl.TEPLRuntime(TEPLPolicyModel([0.04, 0.12, 0.14, 0.2, 0.4, 0.1]), TEPLTokenizer(),
                               lambda text: torch.tensor([1.0, 0.0] if "move 1" in text else [0.0, 1.0]),
                               memory, "TopDial", "sha", threading.Lock())
    monkeypatch.setattr(tepl, "load_tepl_runtime", lambda *args, **kwargs: runtime)
    return runtime


def build_tepl():
    return build_assistant_adapter("tepl", client=TEPLClient(), model="gen", tepl_checkpoint_path="c.pt",
                                   tepl_memory_dir="m", tepl_encoder_path="bert", tepl_retrieval_path="minilm",
                                   tepl_device="cpu", max_output_tokens=64)


def test_tepl_memory_value_and_priors(tepl_runtime):
    import math

    from carp.agents.tepl_models import policy_text, search_priors

    weights = torch.softmax(torch.tensor([1.0, 0.0]), dim=0).tolist()
    expected = weights[0] * (3.0 + math.exp(-4)) + weights[1] * (-3.0 + math.exp(-8))
    assert tepl_runtime.memory.value(torch.tensor([1.0, 0.0]), "Anna Magdalena") == pytest.approx(expected)
    priors = search_priors(torch.tensor([0.04, 0.12, 0.14, 0.2, 0.4, 0.1]))
    assert priors[0] == 0 and sum(priors) == pytest.approx(1) and priors[4] == pytest.approx(0.4 / 0.96)
    assert policy_text("Anna", [("assistant", "Hi"), ("user", "Yo")]) == "[PATH]:  [TARGET]: Anna [CONTEXT]: [SYSTEM]Hi[USER]Yo"


def test_tepl_opening_search_and_refusal_guard(tepl_runtime):
    from carp.agents import tepl
    from carp.agents.dpdp import with_history
    from carp.agents.tepl_models import ACTIONS

    with pytest.raises(ValueError, match="tepl_retrieval_path"):
        build_assistant_adapter("tepl", client=TEPLClient(), model="gen", tepl_checkpoint_path="c.pt")
    adapter = build_tepl()
    direct = build_assistant_adapter("llm", client=TEPLClient(), model="gen", max_output_tokens=64)
    assert adapter.generate_reply(scenario(), []) == direct.generate_reply(scenario(), [])
    assert adapter.client.calls == direct.client.calls
    adapter = build_tepl()
    reply = adapter.generate_reply(scenario(), list(HISTORY))
    turn = adapter.get_assistant_meta()["turns"][-1]
    # Each of the 5 simulations realizes one new edge (assistant move + simulated user), then one final realization.
    calls = adapter.client.calls
    assert turn["realized_edges"] == 5 and len(calls) == 11 and reply == "move 11"
    assert all((o["temperature"], o["top_p"], o["top_k"], o["max_output_tokens"]) == (0.7, 0.8, 20, 128)
               for _, o in calls)
    assert len({o["seed"] for _, o in calls}) == 11
    state = [(m.role, m.text) for m in HISTORY]
    # N starts at 1, so the first simulation scores every action 0 and takes index 0 despite its zero prior.
    assert calls[0][0] == with_history(tepl.rollout_system_prompt(scenario(), ACTIONS[0]), state)
    assert calls[1][0] == with_history(tepl.simulator_system_prompt(scenario()), [*state, ("assistant", "move 1")])
    q_values = turn["root_q_values"]
    assert turn["action"] == ACTIONS[max(range(6), key=lambda i: (q_values[i], -i))]
    assert calls[-1][0] == with_history(tepl.realizer_system_prompt(scenario(), turn["action"]), state)
    refused = [*HISTORY, Message("assistant", "Try Anna Magdalena?"), Message("user", "No thanks.")]
    assert adapter.generate_reply(scenario(), refused) == tepl.REFUSAL_RESPONSE and len(adapter.client.calls) == 11
    with pytest.raises(ValueError, match="not the durecdial one"):
        adapter.generate_reply(scenario("durecdial"), [])
