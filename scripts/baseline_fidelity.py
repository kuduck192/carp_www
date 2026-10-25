"""Check the ported baselines against the colleague's implementation (tdrl) and the authors' release.

- enpl: replays the colleague's EnPL runs in this harness (carp-current, results.jsonl with per-turn plan_compute)
  through our port, turn by turn on their own histories: retrieved plans, plan and response prompts (sha256 of
  canonical JSON) and prompt lengths must all match.
- procot: the instruction and demonstration equal topkg/prompt.txt; without the visible-context line our prompt
  equals the colleague's ProCoT-native prompt (the authors' prompt) on every turn of their run.
- scope: our Llama Guard encoder against the goal and first user-state vectors stored in the colleague's
  reward-training data (cosine and max |diff|), and one search run twice with the same seed.

    python scripts/baseline_fidelity.py enpl --run RUN/enpl_domain3/DuRecDial2.0 --dataset durecdial
    python scripts/baseline_fidelity.py procot --prompt-txt LLM-Proactive/topkg/prompt.txt \
        --run RUN/procot_native/DuRecDial2.0 --dataset durecdial
    python scripts/baseline_fidelity.py scope --reward-data REWARD_DATA/TopDial/dev --processed TOPDIAL/dev.jsonl \
        --device cuda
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
    args = parser.parse_args()
    check = {"enpl": check_enpl, "procot": check_procot, "scope": check_scope}[args.method]
    print(json.dumps(check(args), indent=2))


if __name__ == "__main__":
    main()
