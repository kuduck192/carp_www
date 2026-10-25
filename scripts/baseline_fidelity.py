"""Check the ported baselines against the colleague's implementation (tdrl) and the authors' release.

- enpl: replays the colleague's EnPL runs in this harness (carp-current, results.jsonl with per-turn plan_compute)
  through our port, turn by turn on their own histories: retrieved plans, plan and response prompts (sha256 of
  canonical JSON) and prompt lengths must all match.
- procot: the instruction and demonstration equal topkg/prompt.txt; without the visible-context line our prompt
  equals the colleague's ProCoT-native prompt (the authors' prompt) on every turn of their run.
- scope: our Llama Guard encoder against the goal and first user-state vectors stored in the colleague's
  reward-training data (cosine and max |diff|), and one search run twice with the same seed.
- dpdp: on every DPDP turn of the colleague's carp-legacy run, our policy's action probabilities and System 1/2
  choice; their System-1 realizer prompts and critic cases rebuilt from our prompt functions (request sha256 of
  their payload format); and their MCTS trees replayed through our search (root visits, Q-values and action).

    python scripts/baseline_fidelity.py enpl --run RUN/enpl_domain3/DuRecDial2.0 --dataset durecdial
    python scripts/baseline_fidelity.py procot --prompt-txt LLM-Proactive/topkg/prompt.txt \
        --run RUN/procot_native/DuRecDial2.0 --dataset durecdial
    python scripts/baseline_fidelity.py scope --reward-data REWARD_DATA/TopDial/dev --processed TOPDIAL/dev.jsonl \
        --device cuda
    python scripts/baseline_fidelity.py dpdp --run LEGACY/dpdp/TopDial --dataset topdial --checkpoint CKPT.pt \
        --encoder ROBERTA_LARGE_DIR
Asset paths default to the CARP_ENPL_BANK_DIR / CARP_SCOPE_* variables of scripts/h100/env.sh.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from carp.agents import enpl, procot
from carp.agents.baseline_context import digest, visible_context, visible_scenario
from carp.harness.dataset import Message, load_scenarios

REPO = Path(__file__).resolve().parents[1]


def eval_scenarios(dataset: str):
    path = REPO / "data" / "eval" / f"{dataset}_test200_seed2911.jsonl"
    return {s.id: s for s in load_scenarios(path, dataset_kind="durecdial" if dataset == "durecdial" else "auto")}


def method_turns(run: Path, strategy: str):
    """(results row, turn index, plan_compute) for each turn the colleague's method generated."""
    for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        for trace in row["assistant_meta"]["turn_traces"]:
            if trace["plan_compute"].get("strategy") == strategy:
                yield row, trace["turn_index"], trace["plan_compute"]


def history(row: dict, turn: int) -> list[Message]:
    return [Message(m["role"], m["text"]) for m in row["transcript"][: 2 * turn]]


def check_enpl(args) -> dict:
    bank = enpl.load_bank(args.bank_dir / "plan-bank.jsonl", args.bank_dir / "bank-manifest.json")
    scenarios = eval_scenarios(args.dataset)
    counts = Counter()
    for row, turn, compute in method_turns(args.run, "enpl-domain-entity-3-history-conditioned"):
        visible = visible_scenario(scenarios[row["scenario_id"]])
        past = history(row, turn)
        retrieved = enpl.retrieve_plans(bank.entries, visible["profile"], visible["target"])
        plan_prompt, examples = enpl.bounded_plan_prompt(visible, retrieved, past, enpl.DEFAULT_MAX_INPUT_CHARACTERS)
        response_prompt = enpl.render_response_prompt(visible, compute["generated_plan"])
        counts["turns"] += 1
        counts["retrieved_plans"] += [x.entry.entry_id for x in examples] == compute["retrieved_entry_ids"]
        counts["plan_prompt"] += digest(plan_prompt) == compute["plan_prompt_sha256"]
        counts["response_prompt"] += digest(response_prompt) == compute["response_prompt_sha256"]
        counts["response_characters"] += (
            len(response_prompt) + enpl.history_characters(past) == compute["response_input_characters"]
        )
    return {"bank_sha256": bank.bank_sha256, "bank_manifest_sha256": bank.manifest_sha256, **counts}


def check_procot(args) -> dict:
    lines = args.prompt_txt.read_text(encoding="utf-8").split("\n")
    result = {"instruction_verbatim": procot.PCOT_INSTRUCTION == lines[2],
              "demonstration_verbatim": procot.PCOT_DEMONSTRATION == lines[5]}
    scenarios = eval_scenarios(args.dataset)
    counts = Counter()
    for row, turn, compute in method_turns(args.run, "upstream-fs-pcot"):
        scenario = scenarios[row["scenario_id"]]
        prompt = procot.build_procot_prompt(scenario, history(row, turn))
        upstream = prompt.replace(" Visible scenario context: " + visible_context(scenario), "")
        counts["turns"] += 1
        counts["upstream_prompt"] += digest(upstream) == compute["prompt_sha256"]
    return {**result, **counts}


def check_scope(args) -> dict:
    import torch

    from carp.agents.scope_models import (
        LlamaGuardSemanticEncoder,
        SearchConfig,
        SemanticMCTS,
        TransitionEnsemble,
        load_reward_checkpoint,
    )

    encoder = LlamaGuardSemanticEncoder(args.llama_guard, args.device)
    rows = [json.loads(line) for line in args.processed.read_text(encoding="utf-8").splitlines()[: args.limit]]
    report = {"vectors": []}
    for row in rows:
        stored = args.reward_data / "goals" / f"{digest(row['id'])}.pt"
        goal = torch.load(stored, map_location="cpu", weights_only=True)["vector"].float()
        text = "Recommendation goal and permitted context:\n" + json.dumps(
            {"target": row["target"], "profile": row["profile"], "knowledge": row["knowledge"]},
            ensure_ascii=False, sort_keys=True,
        )
        ours, _ = encoder.embed([{"role": "user", "content": text}])
        shard = torch.load(args.reward_data / "shards" / stored.name, map_location="cpu", weights_only=True)
        first_user = next(i for i, m in enumerate(row["messages"]) if m["role"] == "user")
        state, _ = encoder.embed(row["messages"][: first_user + 1])
        for kind, a, b in (("goal", ours, goal), ("state", state, shard["states"][0].float())):
            a = a.half().float()
            report["vectors"].append({
                "id": row["id"], "kind": kind,
                "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
                "max_abs_diff": float((a - b).abs().max()),
            })
    transitions = TransitionEnsemble.load(args.transitions, args.device)
    reward, metadata = load_reward_checkpoint(args.reward, args.device)
    actions = 0.05 * torch.randn(5, 1024, generator=torch.Generator().manual_seed(0))
    runs = [SemanticMCTS(transitions, reward, goal, SearchConfig(), args.device, seed=123).run(state, actions)
            for _ in range(2)]
    report["search"] = {"reward_dataset": metadata.get("dataset"), "simulations": runs[0][1]["simulations"],
                        "repeat_identical": runs[0] == runs[1]}
    return report


def check_dpdp(args) -> dict:
    from carp.agents import dpdp
    from carp.agents.dpdp_models import ACTIONS, OpenLoopMCTS, RewardSample

    class ReplayedMCTS(OpenLoopMCTS):
        """Priors of the recorded tree at each node (the raw policy output at the root)."""

        def __init__(self, tree, root_probabilities, rollout, **kwargs):
            super().__init__(None, rollout, **kwargs)
            self.recorded, self.root_probabilities = tree, root_probabilities

        def _expand(self, path, state):
            priors = self.recorded["/".join(path)]["priors"] if path else self.root_probabilities
            self.policy = lambda _state: priors
            super()._expand(path, state)

    runtime = dpdp.load_dpdp_runtime(args.checkpoint, args.encoder, args.device)
    adapter = object.__new__(dpdp.DPDPAssistant)
    adapter._runtime = runtime
    scenarios = eval_scenarios(args.dataset)
    counts, max_diff = Counter(), 0.0
    for path in sorted((args.run / "dialogues").glob("*/dialogue.json")):
        dialogue = json.loads(path.read_text(encoding="utf-8"))
        scenario = scenarios[dialogue["scenario_id"]]
        for trace in dialogue["turns_trace"]:
            compute = (trace.get("plan") or {}).get("compute") or {}
            if compute.get("selected_system") not in ("system1", "system2"):
                continue
            past = [(m["role"], m["content"]) for m in dialogue["history"][: 2 * (trace["turn"] - 1)]]
            probabilities, _ = adapter.policy(scenario, past)
            counts["turns"] += 1
            counts["policy_probabilities"] += probabilities == compute["policy_probabilities"]
            max_diff = max(max_diff, max(abs(a - b) for a, b in zip(probabilities, compute["policy_probabilities"], strict=False)))
            top = sorted(probabilities, reverse=True)
            ours = "system1" if top[0] - top[1] >= dpdp.GATE_THRESHOLD else "system2"
            counts["system"] += ours == compute["selected_system"]
            for record in trace["generation"]:
                if record["role"] == "assistant" and compute["selected_system"] == "system1":
                    system = dpdp.realizer_system_prompt(scenario, compute["selected_action"])
                    messages = [{"role": "system", "content": system}] + [{"role": r, "content": t} for r, t in past]
                    counts["system1_prompts"] += 1
                    counts["system1_prompt_match"] += request_sha256(record, messages) == record["prompt_sha256"]
                elif record["role"] == "dpdp_rollout_critic":
                    branch = record["request_id"].split("/path/")[1].rsplit("/critic/", 1)[0].split("/")
                    node = compute["mcts_tree"]["/".join(branch[:-1]) or "<root>"]
                    sample = node["realizations"][branch[-1]][0]
                    state = [(m["role"], m["content"]) for m in sample["next_state"]]
                    revise = not record["request_id"].endswith("/attempt/0")
                    messages = [{"role": "system", "content": dpdp.CRITIC_POLICY},
                                {"role": "user", "content": dpdp.critic_case(scenario, state, revise)}]
                    counts["critic_prompts"] += 1
                    counts["critic_prompt_match"] += (
                        request_sha256(record, messages, {"choice": list(dpdp.REWARD_VALUES)}) == record["prompt_sha256"]
                    )
            if compute["selected_system"] == "system2":
                tree = compute["mcts_tree"]

                def recorded(state, action_index, branch, simulation, depth, tree=tree):
                    sample = tree["/".join(branch[:-1]) or "<root>"]["realizations"][ACTIONS[action_index]][0]
                    return RewardSample(sample["assistant_response"], sample["user_response"], sample["reward"],
                                        sample["label"], tuple(sample["critic_labels"]),
                                        sample["deterministic_accepted"], sample["terminal"], sample["refused"],
                                        tuple((m["role"], m["content"]) for m in sample["next_state"]))

                search = ReplayedMCTS(tree, compute["policy_probabilities"], recorded,
                                      max_depth=min(5, max(1, 10 - (trace["turn"] - 1))))
                action_index, _ = search.search(tuple(past))
                root = search.nodes[()]
                counts["searches"] += 1
                counts["search_match"] += (
                    ACTIONS[action_index] == compute["selected_action"]
                    and root.visits == compute["mcts_root_visits"]
                    and all(abs(a - b) < 1e-12 for a, b in zip(root.q_values, compute["mcts_root_q_values"], strict=False))
                )
    return {"checkpoint_sha256": runtime.checkpoint_sha256, "max_probability_diff": max_diff, **counts}


def request_sha256(record: dict, messages: list[dict], structured: dict | None = None) -> str:
    """tdrl backend request digest: payload (messages, decoding, seed, template kwargs), role, model provenance."""
    payload = {"model": record["model"]["model_id"], "messages": messages, **record["decoding"], "seed": record["seed"],
               "chat_template_kwargs": {"enable_thinking": False}}
    if structured is not None:
        payload["structured_outputs"] = structured
    return digest({"payload": payload, "role": record["role"], "model": record["model"]})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="method", required=True)
    for name in ("enpl", "procot"):
        command = sub.add_parser(name)
        command.add_argument("--run", type=Path, required=True, help="the colleague's run directory (results.jsonl)")
        command.add_argument("--dataset", choices=("topdial", "durecdial"), required=True)
    sub.choices["enpl"].add_argument("--bank-dir", type=Path, default=os.environ.get("CARP_ENPL_BANK_DIR"))
    sub.choices["procot"].add_argument("--prompt-txt", type=Path, required=True)
    scope = sub.add_parser("scope")
    scope.add_argument("--reward-data", type=Path, required=True, help="reward-data/<dataset>/<split> directory")
    scope.add_argument("--processed", type=Path, required=True, help="the split's processed scenarios (jsonl)")
    scope.add_argument("--limit", type=int, default=4)
    scope.add_argument("--device", default="cuda")
    scope.add_argument("--llama-guard", type=Path, default=os.environ.get("CARP_SCOPE_LLAMA_GUARD"))
    scope.add_argument("--transitions", type=Path, default=os.environ.get("CARP_SCOPE_TRANSITIONS"))
    scope.add_argument("--reward", type=Path,
                       default=Path(os.environ.get("CARP_SCOPE_REWARD_DIR", ".")) / "TopDial" / "checkpoint-best.pt")
    dpdp = sub.add_parser("dpdp")
    dpdp.add_argument("--run", type=Path, required=True, help="carp-legacy dpdp/<dataset> directory (dialogues/)")
    dpdp.add_argument("--dataset", choices=("topdial", "durecdial"), required=True)
    dpdp.add_argument("--checkpoint", type=Path, required=True)
    dpdp.add_argument("--encoder", type=Path, required=True)
    dpdp.add_argument("--device", default="cuda")
    args = parser.parse_args()
    check = {"enpl": check_enpl, "procot": check_procot, "scope": check_scope, "dpdp": check_dpdp}[args.method]
    print(json.dumps(check(args), indent=2))


if __name__ == "__main__":
    main()
