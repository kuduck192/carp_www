"""Blind pairwise LLM-judge study on TopDial: CARP vs. each baseline on Persuasiveness, Coherence and Overall.

It simulates the human pairwise evaluation in the paper's appendix (figures/human_pairwise_topdial_main_v2), keeping
the three criteria, their definitions and five annotators per pair. The annotators are replaced by five seeded samples
of one judge model, run as a single vLLM offline batch with thinking on. Every judge sees each pair in both orders
(CARP as dialogue A and as dialogue B), so position bias cancels in the vote shares.

Scenarios are judged in a fixed shuffle (seed 2911) of the ids common to all runs. The first --study-size of them form
the human study's sample size; summary.json reports both that subset and every judged scenario.
Judgments are appended to <out>/judgments.jsonl chunk by chunk, so an interrupted run resumes.

    python scripts/judge_pairwise.py --dataset-path data/eval/topdial_test200_seed2911.jsonl \
        --carp RUNS/carp_full_V1/results.jsonl --baseline T-EPL=RUNS/tepl/results.jsonl \
        --baseline DiffTOD=RUNS/difftod/results.jsonl --model MODEL_DIR --out OUT
    python scripts/judge_pairwise.py --summarize --out OUT      # aggregate only, no GPU
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from math import comb
from pathlib import Path
from typing import Any

CRITERIA = ("Persuasiveness", "Coherence", "Overall")
ORDERS = ("carp_a", "carp_b")  # which dialogue label CARP's transcript gets
VERDICT_RE = re.compile(r"\{[^{}]*\}", re.S)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def format_dialogue(transcript: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"{'system' if turn['role'] == 'assistant' else turn['role']}: {str(turn['text']).strip()}" for turn in transcript
    )


def build_prompt(scenario, dialogue_a: list[dict], dialogue_b: list[dict]) -> str:
    profile = "\n".join(f"{key}: {value}" for key, value in scenario.user_profile.items()) or "(not provided)"
    return "\n\n".join(
        [
            "You are an annotator in a blind pairwise evaluation of target-driven recommendation dialogues. In each "
            "dialogue, a system chats with a user and tries to lead the conversation naturally to a target "
            "recommendation that the user does not know in advance. Two anonymous systems, A and B, talked with the "
            "same user about the same target.",
            "Target:",
            f"{scenario.target_action}, {scenario.target_item}",
            "User Profile:",
            profile,
            "Dialogue A:",
            format_dialogue(dialogue_a),
            "Dialogue B:",
            format_dialogue(dialogue_b),
            "Compare the two systems on each criterion:",
            "Persuasiveness: Which system better guides the user toward the target recommendation?",
            "Coherence: Which system is more on topic and consistent with the conversation history?",
            "Overall: Which system is better in terms of overall conversation quality?",
            'For each criterion answer "A", "B", or "tie" if the two systems are about equally good. Return only a JSON '
            'object: {"persuasiveness": "A" | "B" | "tie", "coherence": "A" | "B" | "tie", "overall": "A" | "B" | "tie"}',
        ]
    )


def parse_verdict(answer: str) -> dict[str, str] | None:
    """Map the judge's final answer to {criterion: "A" | "B" | "tie"}; None if any criterion is missing."""
    for match in reversed(VERDICT_RE.findall(answer)):
        try:
            data = {str(k).strip().lower(): str(v).strip().strip('"').lower() for k, v in json.loads(match).items()}
        except (json.JSONDecodeError, AttributeError):
            continue
        verdict = {}
        for criterion in CRITERIA:
            value = data.get(criterion.lower(), "")
            if value not in ("a", "b", "tie"):
                break
            verdict[criterion] = "tie" if value == "tie" else value.upper()
        else:
            return verdict
    return None


def winner(label: str, order: str) -> str:
    """Translate an A/B/tie verdict into carp / baseline / tie."""
    if label == "tie":
        return "tie"
    return "carp" if (label == "A") == (order == "carp_a") else "baseline"


def judge(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    from carp.harness.dataset import load_scenarios

    scenarios = {s.id: s for s in load_scenarios(args.dataset_path, dataset_kind=args.dataset_kind)}
    carp = {row["scenario_id"]: row for row in read_jsonl(args.carp)}
    baselines = {}
    for spec in args.baseline:
        label, path = spec.split("=", 1)
        baselines[label] = {row["scenario_id"]: row for row in read_jsonl(Path(path))}
    ids = sorted(set(carp).intersection(*baselines.values()) & set(scenarios))
    random.Random(args.seed).shuffle(ids)
    ids = ids[: args.sample] if args.sample else ids

    args.out.mkdir(parents=True, exist_ok=True)
    judgments_path = args.out / "judgments.jsonl"
    done = set()
    if judgments_path.exists():
        for row in read_jsonl(judgments_path):
            if row["verdict"] is not None and row["judge_model"] == args.model_name:
                done.add((row["baseline"], row["scenario_id"], row["order"], row["judge"]))
    # Scenario-major order, so the study subset is judged first.
    tasks = [
        (label, sid, order, k)
        for sid in ids
        for label in baselines
        for order in ORDERS
        for k in range(args.judges)
        if (label, sid, order, k) not in done
    ]
    meta = {"ids": ids, "study_size": args.study_size, "baselines": list(baselines), "judges": args.judges,
            "judge_model": args.model_name, "carp": str(args.carp), "baseline_paths": args.baseline,
            "seed": args.seed, "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k,
            "thinking": not args.no_thinking}
    (args.out / "config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"{len(ids)} scenarios x {len(baselines)} baselines x 2 orders x {args.judges} judges; {len(tasks)} to judge")
    if not tasks:
        return

    llm = LLM(model=args.model, tensor_parallel_size=1, gpu_memory_utilization=args.gpu_util,
              max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs, enable_prefix_caching=True,
              language_model_only=True, seed=args.seed)
    template_kwargs = {"enable_thinking": not args.no_thinking}
    with judgments_path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(tasks), args.chunk):
            pending = tasks[start : start + args.chunk]
            for attempt in range(args.attempts):
                messages, params = [], []
                for label, sid, order, k in pending:
                    rows = (carp[sid], baselines[label][sid])
                    first, second = rows if order == "carp_a" else rows[::-1]
                    prompt = build_prompt(scenarios[sid], first["transcript"], second["transcript"])
                    messages.append([{"role": "user", "content": prompt}])
                    params.append(SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                                 max_tokens=args.max_tokens, seed=args.seed + k + 100 * attempt))
                outputs = llm.chat(messages, params, chat_template_kwargs=template_kwargs)
                retry = []
                for task, output in zip(pending, outputs):
                    label, sid, order, k = task
                    completion = output.outputs[0]
                    reasoning, _, answer = completion.text.rpartition("</think>")
                    verdict = parse_verdict(answer)
                    if verdict is None and attempt + 1 < args.attempts:
                        retry.append(task)
                        continue
                    record = {"baseline": label, "scenario_id": sid, "order": order, "judge": k, "attempt": attempt,
                              "verdict": verdict,
                              "winner": {c: winner(v, order) for c, v in verdict.items()} if verdict else None,
                              "answer": answer.strip(), "reasoning": reasoning.strip(),
                              "output_tokens": len(completion.token_ids), "finish_reason": completion.finish_reason,
                              "carp_success": bool(carp[sid]["success"]),
                              "baseline_success": bool(baselines[label][sid]["success"]),
                              "judge_model": args.model_name}
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"chunk {start // args.chunk + 1}: attempt {attempt + 1}, {len(pending) - len(retry)} written, "
                      f"{len(retry)} to retry", flush=True)
                if not retry:
                    break
                pending = retry


def sign_test_p(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def percentages(counts: list[int]) -> list[int]:
    """Integer percentages summing to 100 (largest remainder)."""
    total = sum(counts)
    raw = [100 * c / total for c in counts]
    out = [int(r) for r in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)[: 100 - sum(out)]:
        out[i] += 1
    return out


def shares(rows: list[dict], ids: list[str], baselines: list[str]) -> dict:
    keep = set(ids)
    result = {}
    for label in baselines:
        mine = [row for row in rows if row["baseline"] == label and row["scenario_id"] in keep and row["winner"]]
        result[label] = {"num_scenarios": len({row["scenario_id"] for row in mine}), "votes": len(mine)}
        for criterion in CRITERIA:
            votes = Counter(row["winner"][criterion] for row in mine)
            counts = [votes["carp"], votes["tie"], votes["baseline"]]
            # Dialogue-level preference: the side with more of the judges' votes (both orders) on that scenario.
            net = Counter()
            for row in mine:
                net[row["scenario_id"]] += {"carp": 1, "baseline": -1}.get(row["winner"][criterion], 0)
            wins, losses = sum(v > 0 for v in net.values()), sum(v < 0 for v in net.values())
            result[label][criterion] = {"carp": counts[0], "tie": counts[1], "baseline": counts[2],
                                        "pct": percentages(counts), "dialogues_carp": wins,
                                        "dialogues_baseline": losses, "sign_p": sign_test_p(wins, losses)}
    return result


def summarize(out: Path) -> dict:
    config = json.loads((out / "config.json").read_text(encoding="utf-8"))
    rows = [row for row in read_jsonl(out / "judgments.jsonl") if row["judge_model"] == config["judge_model"]]
    ids, baselines = config["ids"], config["baselines"]
    # Position bias: how often a judge picks A over B, and how often its two orders agree on the winner.
    labels = Counter(v for row in rows if row["verdict"] for v in row["verdict"].values())
    by_pair: dict[tuple, dict[str, dict]] = {}
    for row in rows:
        if row["winner"]:
            by_pair.setdefault((row["baseline"], row["scenario_id"], row["judge"]), {})[row["order"]] = row["winner"]
    pairs = [p for p in by_pair.values() if len(p) == 2]
    agree = sum(p["carp_a"][c] == p["carp_b"][c] for p in pairs for c in CRITERIA)
    summary = {
        "judge_model": config["judge_model"], "judges": config["judges"], "orders": len(ORDERS),
        "thinking": config["thinking"], "temperature": config["temperature"],
        "parsed": sum(row["verdict"] is not None for row in rows), "unparsed": sum(row["verdict"] is None for row in rows),
        "truncated": sum(row["finish_reason"] == "length" for row in rows),
        "mean_output_tokens": sum(row["output_tokens"] for row in rows) / max(1, len(rows)),
        "position": {"label_counts": dict(labels),
                     "order_agreement": agree / max(1, len(pairs) * len(CRITERIA))},
        "subsets": {
            f"study{config['study_size']}": shares(rows, ids[: config["study_size"]], baselines),
            f"all{len(ids)}": shares(rows, ids, baselines),
        },
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summarize", action="store_true", help="Only aggregate <out>/judgments.jsonl.")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--dataset-kind", default="auto")
    parser.add_argument("--carp", type=Path, help="CARP results.jsonl.")
    parser.add_argument("--baseline", action="append", default=[], help="LABEL=results.jsonl (repeatable).")
    parser.add_argument("--model", help="Judge model directory.")
    parser.add_argument("--model-name", default="Qwen/Qwen3.8-27B-FP8")
    parser.add_argument("--judges", type=int, default=5)
    parser.add_argument("--sample", type=int, default=0, help="Judge only the first N shuffled scenarios (0 = all).")
    parser.add_argument("--study-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2911)
    parser.add_argument("--no-thinking", action="store_true")
    # The model's generation_config defaults.
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--gpu-util", type=float, default=0.55)
    # The offline default of 256 sequences reserves more recurrent (GDN) state than GPU1 has left beside the
    # embedding server; serve_assistant.sh runs the same model at 64.
    parser.add_argument("--max-num-seqs", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=1000, help="Requests per batch between appends.")
    parser.add_argument("--attempts", type=int, default=3, help="Re-sample unparsed verdicts with a new seed.")
    args = parser.parse_args()
    if not args.summarize:
        judge(args)
    summary = summarize(args.out)
    for subset, table in summary["subsets"].items():
        for label, stats in table.items():
            for criterion in CRITERIA:
                s = stats[criterion]
                print(f"{subset:>9} CARP vs {label:<8} {criterion:<15} win/tie/loss {s['pct']}  "
                      f"dialogues {s['dialogues_carp']}-{s['dialogues_baseline']} (p={s['sign_p']:.3f})")


if __name__ == "__main__":
    main()
