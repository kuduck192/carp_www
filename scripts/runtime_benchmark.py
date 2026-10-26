"""Wall-clock runtime per dialogue of one method, for the paper's runtime table.

The method replays its Table 1 configuration (that run's config.json) on a small scenario file, one dialogue at a time
(one worker). Per dialogue it records:
- the assistant's own time, including every LLM, embedding and model call the method makes, and its LLM requests and
  tokens;
- the user simulator's and moderator's time;
- the end-to-end dialogue time.
Process start-up (model and artifact loading) is reported separately and excluded from the per-dialogue numbers.
For a fair comparison, run every method on the same scenarios and servers, one method after another.

    python scripts/runtime_benchmark.py --config RUN/config.json --dataset-path SUBSET.jsonl --output-dir OUT \
        [--llm-base-url URL]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

from carp.harness import runner

STARTED = time.perf_counter()
FIRST_DIALOGUE: list[float] = []


def _usage(client) -> dict[str, int]:
    getter = getattr(client, "get_usage_summary", None)
    return getter() if getter is not None else {}


def timed_run_scenario(original):
    def run(scenario, *, assistant, user_simulator, moderator, **kwargs):
        if not FIRST_DIALOGUE:
            FIRST_DIALOGUE.append(time.perf_counter())
        timing = {"assistant_seconds": [], "user_seconds": [], "moderator_seconds": []}
        usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "embedding_texts": 0}
        client = getattr(assistant, "client", None)

        def wrap(obj, name, key, count_usage=False):
            method = getattr(obj, name)

            def inner(*args, **kw):
                before = _usage(client) if count_usage else {}
                start = time.perf_counter()
                try:
                    return method(*args, **kw)
                finally:
                    timing[key].append(time.perf_counter() - start)
                    if count_usage:
                        after = _usage(client)
                        for field in usage:
                            usage[field] += after.get(field, 0) - before.get(field, 0)

            setattr(obj, name, inner)

        wrap(assistant, "generate_reply", "assistant_seconds", count_usage=True)
        wrap(user_simulator, "generate_reply", "user_seconds")
        wrap(moderator, "judge_acceptance", "moderator_seconds")
        start = time.perf_counter()
        try:
            result = original(scenario, assistant=assistant, user_simulator=user_simulator, moderator=moderator,
                              **kwargs)
        finally:
            for obj, name in ((assistant, "generate_reply"), (user_simulator, "generate_reply"),
                              (moderator, "judge_acceptance")):
                vars(obj).pop(name, None)
        result["timing"] = {"dialogue_seconds": time.perf_counter() - start, **timing,
                            **{f"assistant_{k}": v for k, v in usage.items()}}
        return result

    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="config.json of the method's Table 1 run.")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--llm-base-url", default=None, help="Overrides the run's generation server.")
    args = parser.parse_args()

    saved = json.loads(args.config.read_text(encoding="utf-8"))
    fields = {f.name for f in dataclasses.fields(runner.EvalConfig)}
    values = {k: v for k, v in saved.items() if k in fields}
    values.update(dataset_path=str(args.dataset_path), output_dir=str(args.output_dir), num_workers=1, resume=False,
                  offset=0, sample_size=None, scenario_id=None)
    if args.llm_base_url:
        values["llm_base_url"] = args.llm_base_url
    runner.run_scenario = timed_run_scenario(runner.run_scenario)
    runner.run_evaluation(runner.EvalConfig(**values))

    rows = [json.loads(line) for line in (args.output_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    turns = sum(r["turns"] for r in rows)
    summary = {
        "method": values["assistant_adapter"],
        "source_config": str(args.config),
        "llm_base_url": values.get("llm_base_url"),
        "dialogues": len(rows),
        "turns": turns,
        "errors": sum(bool(r.get("error")) for r in rows),
        "startup_seconds": (FIRST_DIALOGUE[0] - STARTED) if FIRST_DIALOGUE else None,
        "dialogue_seconds_mean": sum(r["timing"]["dialogue_seconds"] for r in rows) / len(rows),
        "assistant_seconds_per_dialogue": sum(sum(r["timing"]["assistant_seconds"]) for r in rows) / len(rows),
        "assistant_seconds_per_turn": sum(sum(r["timing"]["assistant_seconds"]) for r in rows) / turns,
        "assistant_requests_per_turn": sum(r["timing"]["assistant_requests"] for r in rows) / turns,
        "assistant_prompt_tokens_per_turn": sum(r["timing"]["assistant_prompt_tokens"] for r in rows) / turns,
        "assistant_completion_tokens_per_turn": sum(r["timing"]["assistant_completion_tokens"] for r in rows) / turns,
        "assistant_embedding_texts_per_turn": sum(r["timing"]["assistant_embedding_texts"] for r in rows) / turns,
    }
    (args.output_dir / "runtime.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
