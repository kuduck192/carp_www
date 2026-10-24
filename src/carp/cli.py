from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .harness.runner import DEFAULT_MODEL, EvalConfig, run_evaluation


def parse_optional_text(value: str) -> str | None:
    normalized = value.strip()
    if not normalized:
        return None
    if normalized.lower() in {"omit", "auto", "default"}:
        return None
    return normalized


def parse_assistant_kwarg_value(value: str) -> Any:
    normalized = value.strip()
    if not normalized:
        return ""

    lowered = normalized.lower()
    if lowered in {"none", "null"}:
        return None
    if lowered in {"true", "false"}:
        return lowered == "true"

    try:
        return json.loads(normalized)
    except json.JSONDecodeError:
        return normalized


def parse_assistant_kwargs(raw_entries: list[str] | None) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    for raw_entry in raw_entries or []:
        if "=" not in raw_entry:
            raise ValueError(
                f"Invalid --assistant-kwarg value `{raw_entry}`. Expected KEY=VALUE."
            )
        key, value = raw_entry.split("=", 1)
        normalized_key = key.strip()
        if not normalized_key:
            raise ValueError(
                f"Invalid --assistant-kwarg value `{raw_entry}`. KEY cannot be empty."
            )
        parsed[normalized_key] = parse_assistant_kwarg_value(value)
    return parsed


def add_eval_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm-base-url", default=None, help="vLLM chat endpoint (default $CARP_LLM_BASE_URL).")
    parser.add_argument(
        "--embedding-base-url", default=None, help="vLLM embedding endpoint (default $CARP_EMBEDDING_BASE_URL)."
    )
    parser.add_argument("--dataset-path", type=Path, default=None, help="Scenario JSONL to evaluate.")
    parser.add_argument(
        "--dataset-kind",
        choices=("auto", "topdial", "durecdial"),
        default="auto",
        help=(
            "Dataset prompt/evaluation mode. `auto` infers from normalized row metadata "
            "or path; explicit values override inference."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--assistant-adapter", default="difftod", help="difftod | carp_r | carp_full")
    parser.add_argument("--assistant-model", default=None, help=f"Defaults to {DEFAULT_MODEL}.")
    parser.add_argument(
        "--assistant-kwarg",
        action="append",
        default=[],
        help="Free-form assistant kwarg in KEY=VALUE format. Can be repeated.",
    )
    parser.add_argument("--difftod-generation-path", type=Path, default=None)
    parser.add_argument(
        "--difftod-semantic-guidance-number",
        type=int,
        default=5,
        help="Number of DiffTOD sampled plans to consider when selecting the central plan.",
    )
    parser.add_argument("--carp-head-path", type=Path, default=None, help="Trained reachability head checkpoint.")
    parser.add_argument("--carp-graph-path", type=Path, default=None, help="Planning graph pickle (per-domain stem).")
    parser.add_argument(
        "--carp-graph-annotations-path",
        type=Path,
        default=None,
        help="Directory containing node_annotations.jsonl and path_guidance.jsonl.",
    )
    parser.add_argument(
        "--carp-graph-samples-path",
        type=Path,
        default=None,
        help="Offline state bank (texts + embeddings) used to rebuild prototype vectors.",
    )
    parser.add_argument("--carp-embedding-model", default=None)
    parser.add_argument(
        "--carp-thresholds-path",
        type=Path,
        default=None,
        help="Frozen thresholds file (H_EDGE, H_COVER). Defaults to the graph config.",
    )
    parser.add_argument("--carp-ood-top-k", type=int, default=3)
    parser.add_argument("--carp-ood-num-candidates", type=int, default=10)
    parser.add_argument("--carp-h-cover", type=float, default=None, help="Override for the dispatch threshold.")
    parser.add_argument("--user-model", default=None, help=f"Defaults to {DEFAULT_MODEL}.")
    parser.add_argument("--moderator-model", default=None, help=f"Defaults to {DEFAULT_MODEL}.")
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument(
        "--min-success-turn",
        type=int,
        default=None,
        help="Earliest turn that can count as accepted. Defaults to 2 for DuRecDial and 1 for TopDial.",
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=None)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--scenario-id", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=None)
    parser.add_argument("--thinking-budget", type=int, nargs="?", const=0, default=0)
    parser.add_argument("--thinking-level", type=parse_optional_text, default="none")
    parser.add_argument("--request-timeout-seconds", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--num-workers", "--concurrency", dest="num_workers", type=int, default=1)
    parser.add_argument("--smoke-test", action="store_true")


def run_eval_command(args: argparse.Namespace) -> int:
    assistant_kwargs = parse_assistant_kwargs(args.assistant_kwarg)
    config = EvalConfig(
        dataset_path=args.dataset_path,
        dataset_kind=args.dataset_kind,
        output_dir=args.output_dir,
        assistant_adapter=args.assistant_adapter,
        assistant_model=args.assistant_model,
        assistant_kwargs=assistant_kwargs,
        difftod_generation_path=args.difftod_generation_path,
        difftod_semantic_guidance_number=args.difftod_semantic_guidance_number,
        carp_head_path=args.carp_head_path,
        carp_graph_path=args.carp_graph_path,
        carp_graph_annotations_path=args.carp_graph_annotations_path,
        carp_graph_samples_path=args.carp_graph_samples_path,
        carp_embedding_model=args.carp_embedding_model,
        carp_thresholds_path=args.carp_thresholds_path,
        carp_ood_top_k=args.carp_ood_top_k,
        carp_ood_num_candidates=args.carp_ood_num_candidates,
        carp_h_cover=args.carp_h_cover,
        user_model=args.user_model,
        moderator_model=args.moderator_model,
        max_turns=args.max_turns,
        min_success_turn=args.min_success_turn,
        offset=args.offset,
        sample_size=args.sample_size,
        sample_seed=args.sample_seed,
        scenario_id=args.scenario_id,
        resume=args.resume,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        thinking_budget=args.thinking_budget,
        thinking_level=args.thinking_level,
        request_timeout_seconds=args.request_timeout_seconds,
        max_retries=args.max_retries,
        retry_backoff_seconds=args.retry_backoff_seconds,
        llm_base_url=args.llm_base_url,
        embedding_base_url=args.embedding_base_url,
        smoke_test=args.smoke_test,
        num_workers=args.num_workers,
    )
    summary = run_evaluation(config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def run_prepare_data_command(args: argparse.Namespace) -> int:
    from .data_prep import prepare_eval_data

    report = prepare_eval_data(
        topdial_test_unseen=args.topdial_test_unseen,
        topdial_dev=args.topdial_dev,
        topdial_train=args.topdial_train,
        durecdial_test=args.durecdial_test,
        difftod_topdial=args.difftod_topdial,
        difftod_durecdial=args.difftod_durecdial,
        output_dir=args.output_dir,
        sample_seed=args.sample_seed,
        sample_size=args.sample_size,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def run_smoke_command(args: argparse.Namespace) -> int:
    import math
    import time

    from .llm.vllm_client import VllmClient

    client = VllmClient(base_url=args.llm_base_url, embedding_base_url=args.embedding_base_url, max_retries=0)
    started = time.perf_counter()
    reply = client.generate_text("Reply with exactly one word: hello.", None, max_output_tokens=32)
    chat_seconds = time.perf_counter() - started
    started = time.perf_counter()
    vectors = client.embed_texts(["system: Hello!\nuser: Hi there.", "a different text"], None, task_type="SEMANTIC_SIMILARITY")
    embed_seconds = time.perf_counter() - started
    report = {
        "reply": reply,
        "chat_seconds": round(chat_seconds, 3),
        "embedding_dims": [len(vector) for vector in vectors],
        "embedding_norms": [round(math.sqrt(sum(v * v for v in vector)), 4) for vector in vectors],
        "embed_seconds": round(embed_seconds, 3),
        "usage": client.get_usage_summary(),
    }
    print(json.dumps(report, indent=2))
    ok = bool(reply) and "<think>" not in reply and all(dim == 4096 for dim in report["embedding_dims"])
    return 0 if ok else 1


def run_import_legacy_command(args: argparse.Namespace) -> int:
    from .reach.corpus import convert_legacy_pickle

    reports = [
        convert_legacy_pickle(args.human_pkl, args.out_dir / "topdial_human.jsonl"),
        convert_legacy_pickle(args.sim_pkl, args.out_dir / "topdial_sim0.jsonl"),
    ]
    print(json.dumps(reports, indent=2))
    return 0


def run_embed_corpus_command(args: argparse.Namespace) -> int:
    from .llm.vllm_client import VllmClient
    from .reach.embed import embed_corpus

    client = VllmClient(embedding_base_url=args.embedding_base_url, max_retries=5, retry_backoff_seconds=5.0)
    reports = []
    for corpus_path in args.corpus:
        out = args.out_dir / Path(corpus_path).stem
        reports.append(embed_corpus(corpus_path, out, client=client, workers=args.workers))
    print(json.dumps(reports, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="carp", description="CARP experiments.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    eval_parser = subparsers.add_parser("eval", help="Run interactive evaluation for one assistant.")
    add_eval_arguments(eval_parser)
    eval_parser.set_defaults(handler=run_eval_command)

    smoke = subparsers.add_parser("smoke", help="One chat and one embedding request against the vLLM servers.")
    smoke.add_argument("--llm-base-url", default=None)
    smoke.add_argument("--embedding-base-url", default=None)
    smoke.set_defaults(handler=run_smoke_command)

    legacy = subparsers.add_parser("import-legacy", help="Reduce legacy trajectory pickles to texts + labels.")
    legacy.add_argument("--human-pkl", type=Path, required=True)
    legacy.add_argument("--sim-pkl", type=Path, required=True)
    legacy.add_argument("--out-dir", type=Path, default=Path("artifacts/corpus"))
    legacy.set_defaults(handler=run_import_legacy_command)

    embed = subparsers.add_parser("embed-corpus", help="Embed every offline state with the embedding server.")
    embed.add_argument("--corpus", type=Path, nargs="+", required=True)
    embed.add_argument("--out-dir", type=Path, default=Path("artifacts/embeddings"))
    embed.add_argument("--embedding-base-url", default=None)
    embed.add_argument("--workers", type=int, default=8)
    embed.set_defaults(handler=run_embed_corpus_command)

    prep = subparsers.add_parser("prepare-data", help="Build the committed evaluation/dev scenario files.")
    prep.add_argument("--topdial-test-unseen", type=Path, required=True)
    prep.add_argument("--topdial-dev", type=Path, required=True)
    prep.add_argument("--topdial-train", type=Path, required=True)
    prep.add_argument("--durecdial-test", type=Path, required=True)
    prep.add_argument("--difftod-topdial", type=Path, required=True)
    prep.add_argument("--difftod-durecdial", type=Path, required=True)
    prep.add_argument("--output-dir", type=Path, default=Path("data"))
    prep.add_argument("--sample-seed", type=int, default=2911)
    prep.add_argument("--sample-size", type=int, default=200)
    prep.set_defaults(handler=run_prepare_data_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
