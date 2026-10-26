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
        "--assistant-llm-base-url", default=None,
        help="Separate chat endpoint for the assistant only; user simulator and moderator keep --llm-base-url.",
    )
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
    parser.add_argument(
        "--assistant-adapter",
        default="difftod",
        help="llm | difftod | carp_r | carp_full | procot | enpl | scope | dpdp | tepl",
    )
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
    parser.add_argument(
        "--carp-selection",
        choices=("min_path", "nearest", "near_min_path"),
        default="min_path",
        help="Covered-node choice: smallest path cost within H_cover, the nearest node, or the smallest path cost "
        "among nodes within d_1 + margin.",
    )
    parser.add_argument("--carp-selection-margin", type=float, default=0.25)
    parser.add_argument(
        "--carp-guidance-context", action="store_true", help="Covered prompt adds When / Expected user reaction / Avoid."
    )
    parser.add_argument(
        "--carp-guidance-example", action="store_true", help="Covered prompt adds one observed move that advanced."
    )
    parser.add_argument(
        "--carp-base-prompt", choices=("legacy", "harness", "lean", "staged"), default="legacy",
        help="Base assistant prompt of the planner: its legacy prompt, the evaluation harness prompt, or the legacy "
        "prompt without its validate-then-reframe and now/tonight/this-weekend lines on every turn (lean) or only "
        "until the target is first pitched (staged).",
    )
    parser.add_argument(
        "--carp-opening", choices=("legacy", "open"), default="legacy",
        help="Greeting turn: the base prompt alone, or an opening move (open preference question, no target yet).",
    )
    parser.add_argument(
        "--carp-knowledge-bridge", action="store_true",
        help="After the greeting and until the target is first pitched, list scenario-knowledge facts that link the "
        "target to what the user likes.",
    )
    parser.add_argument(
        "--carp-route", choices=("distance", "random"), default="distance",
        help="CARP-Full ablation: random sends each state to recovery with --carp-route-probability.",
    )
    parser.add_argument("--carp-route-probability", type=float, default=0.5)
    parser.add_argument(
        "--carp-distance", choices=("mrn", "cosine"), default="mrn",
        help="CARP-Full ablation: cosine distance of the frozen embeddings instead of the learned quasimetric.",
    )
    parser.add_argument("--carp-h-reach", type=float, default=None, help="Override for the projection threshold.")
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
        carp_selection=args.carp_selection,
        carp_selection_margin=args.carp_selection_margin,
        carp_guidance_context=args.carp_guidance_context,
        carp_guidance_example=args.carp_guidance_example,
        carp_base_prompt=args.carp_base_prompt,
        carp_opening=args.carp_opening,
        carp_knowledge_bridge=args.carp_knowledge_bridge,
        carp_route=args.carp_route,
        carp_route_probability=args.carp_route_probability,
        carp_distance=args.carp_distance,
        carp_h_reach=args.carp_h_reach,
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
        assistant_llm_base_url=args.assistant_llm_base_url,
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


def run_replay_corpus_command(args: argparse.Namespace) -> int:
    from .reach.corpus import replay_corpus

    print(json.dumps(replay_corpus(args.runs, args.out), indent=2))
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


def _corpora_from_args(args: argparse.Namespace):
    from .reach.train import load_corpora

    corpus_paths = [args.human_corpus, args.sim_corpus]
    embedding_paths = [args.embeddings_dir / f"{Path(path).stem}.npy" for path in corpus_paths]
    return load_corpora(corpus_paths, embedding_paths)


def run_train_head_command(args: argparse.Namespace) -> int:
    import torch

    from .reach.train import TrainConfig, train_head

    config = TrainConfig(
        margin=args.margin,
        hinge_weight=args.hinge_weight,
        gamma=args.gamma,
        c_step=args.c_step,
        epochs=args.epochs,
        seed=args.seed,
        lr=args.lr,
        batch_size=args.batch_size,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = train_head(_corpora_from_args(args), config, out_dir=args.out_dir, device=device)
    print(json.dumps({"best": summary["best"], "train_dialogues": summary["train_dialogues"]}, indent=2))
    return 0


def run_head_report_command(args: argparse.Namespace) -> int:
    import torch

    from .reach.head import load_head
    from .reach.train import TrainConfig, build_split, coverage_diagnostics

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    corpora = _corpora_from_args(args)
    rows, splits = [], {}
    for head_path in args.heads:
        payload = torch.load(head_path, map_location=device, weights_only=False)
        config = TrainConfig(**payload["train_config"])
        split_key = (config.dataset_seed, config.val_ratio)
        if split_key not in splits:
            splits[split_key] = build_split(corpora, config=config, device=device)
        train_data, val_data = splits[split_key]
        summary_path = Path(head_path).parent / "train_summary.json"
        best = json.loads(summary_path.read_text(encoding="utf-8"))["best"] if summary_path.exists() else {}
        row = {"head": str(head_path), "margin": config.margin, "hinge_weight": config.hinge_weight, **best}
        row.update(coverage_diagnostics(load_head(head_path, device=device), train_data, val_data))
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return 0


def sample_human_dialogues(corpus, matrix, *, per_domain: int, seed: int):
    """Up to `per_domain` human dialogues per target domain (all when negative), with their state rows."""
    import random

    import numpy as np

    from .graph.build import extract_target_domain
    from .reach.corpus import state_offsets

    offsets = state_offsets(corpus)
    by_domain: dict[str, list[int]] = {}
    for index, dialogue in enumerate(corpus):
        by_domain.setdefault(extract_target_domain(dialogue), []).append(index)
    chosen: list[int] = []
    counts: dict[str, int] = {}
    for domain, indices in sorted(by_domain.items()):
        if 0 <= per_domain < len(indices):
            indices = sorted(random.Random(seed).sample(indices, per_domain))
        chosen += indices
        counts[domain] = len(indices)
    chosen.sort()
    dialogues = [corpus[i] for i in chosen]
    rows = np.concatenate(
        [np.asarray(matrix[offsets[i] : offsets[i] + len(corpus[i]["states"])]) for i in chosen], axis=0
    )
    return dialogues, rows, counts


def run_build_graph_command(args: argparse.Namespace) -> int:
    import pickle

    import numpy as np
    import torch

    from .graph.build import build_domain_graphs, observed_transition_node_distances
    from .reach.corpus import load_corpus
    from .reach.head import load_head
    from .reach.train import TrainConfig, build_split

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.head, map_location=device, weights_only=False)
    head = load_head(args.head, device=device)
    train_config = TrainConfig(**payload["train_config"])

    if args.h_step is not None:
        h_step = float(args.h_step)
    else:  # Median of the one-step distances d(s_t, s_{t+1}) over training transitions.
        train_data, _ = build_split(_corpora_from_args(args), config=train_config, device=device)
        with torch.no_grad():
            encoded = head.encode(train_data.states)
            transitions = train_data.transitions()
            source = torch.as_tensor(train_data.starts[transitions[:, 0]] + transitions[:, 1], device=device)
            one_step = head.distance_encoded(encoded[source], encoded[source + 1]).cpu().numpy()
        h_step = float(np.quantile(one_step, args.h_step_quantile))
        del train_data, encoded
    cluster_radius = h_step * args.cluster_radius_mult

    graph_corpus = load_corpus(args.sim_corpus)
    matrix = np.load(args.embeddings_dir / f"{Path(args.sim_corpus).stem}.npy", mmap_mode="r")
    human_counts: dict[str, int] = {}
    if args.human_per_domain != 0:
        human_dialogues, human_rows, human_counts = sample_human_dialogues(
            load_corpus(args.human_corpus),
            np.load(args.embeddings_dir / f"{Path(args.human_corpus).stem}.npy", mmap_mode="r"),
            per_domain=args.human_per_domain,
            seed=args.human_seed,
        )
        graph_corpus = graph_corpus + human_dialogues
        matrix = np.concatenate([np.asarray(matrix), human_rows], axis=0)

    def build(h_edge: float, out_dir: Path) -> dict[str, str]:
        return build_domain_graphs(
            head=head,
            corpus=graph_corpus,
            matrix=matrix,
            h_edge=h_edge,
            c_step=train_config.c_step,
            out_dir=out_dir,
            device=str(device),
            cluster_radius=cluster_radius,
        )

    # Pass 1 fixes the clustering; H_edge is then the quantile of the node distance along observed
    # transitions between different nodes (pooled over the domain graphs), and pass 2 builds the edges.
    first_pass = build(h_step, Path(args.out_dir) / "pass1")
    observed = np.concatenate(
        [observed_transition_node_distances(pickle.load(open(path, "rb"))) for path in first_pass.values()]
    )
    h_edge = float(np.quantile(observed, args.edge_quantile))
    outputs = build(h_edge, Path(args.out_dir))
    report = {
        "h_step": h_step,
        "h_step_quantile": args.h_step_quantile,
        "cluster_radius": cluster_radius,
        "cluster_radius_mult": args.cluster_radius_mult,
        "h_edge": h_edge,
        "edge_quantile": args.edge_quantile,
        "observed_cross_node_transitions": int(observed.size),
        "human_dialogues_per_domain": human_counts,
        "graphs": outputs,
        "graph_samples": str(Path(args.out_dir) / "graph_samples.pkl"),
    }
    (Path(args.out_dir) / "thresholds.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def run_annotate_command(args: argparse.Namespace) -> int:
    graph_pkls = sorted(Path(args.graph_dir).glob("carp_graph_*.pkl"))
    if not args.two_stage:
        from .graph.guidance import annotate_graph
        from .llm.vllm_client import VllmClient

        client = VllmClient(
            base_url=args.llm_base_url, max_retries=3, retry_backoff_seconds=5.0, default_timeout_seconds=300.0
        )

        def generate(prompt: str, schema: dict[str, Any]) -> str:
            return client.generate_text(
                prompt,
                args.model,
                temperature=0.0,
                max_output_tokens=512,
                thinking_budget=0,
                thinking_level="none",
                response_mime_type="application/json",
                response_schema=schema,
            )

        summary = {}
        for graph_pkl in graph_pkls:
            domain = graph_pkl.stem.removeprefix("carp_graph_")
            manifest = annotate_graph(
                graph_pkl,
                args.out_dir / domain,
                generate=generate,
                domain=domain,
                workers=args.workers,
                prompt_style=args.prompt_style,
            )
            summary[domain] = {
                key: manifest[key]
                for key in ("planning_nodes", "anchors", "nodes_reaching_anchor", "annotated_nodes", "path_guidance_records")
            } | {"failed_nodes": len(manifest["failed_nodes"])}
            print(json.dumps({domain: summary[domain]}), flush=True)
        print(json.dumps(summary, indent=2))
        return 0

    from .graph.annotate import run_annotation

    reports = {}
    for graph_pkl in graph_pkls:
        domain = graph_pkl.stem.removeprefix("carp_graph_")
        result = run_annotation(
            graph_pkl,
            output_dir=args.out_dir / domain,
            model_name=args.model,
            thinking_level="none",
            top_k=5,
            request_shard_size=5,
            dijkstra_sample_size=5,
            local_request_max_retries=40,
            local_request_retry_backoff_seconds=10.0,
            verbose=False,
        )
        reports[domain] = {key: result["validation"].get(key) for key in ("node_annotation_count", "path_guidance_count")}
        print(json.dumps({domain: reports[domain]}), flush=True)
    print(json.dumps(reports, indent=2))
    return 0


def run_quality_command(args: argparse.Namespace) -> int:
    from .harness.quality import score_runs
    from .llm.vllm_client import VllmClient, resolve_generation_model

    runs = dict(item.split("=", 1) for item in args.run)
    client = VllmClient(base_url=args.llm_base_url, max_retries=5, retry_backoff_seconds=5.0, default_timeout_seconds=300.0)
    summary = score_runs(
        {label: Path(path) for label, path in runs.items()}, args.dataset_path, args.out_dir, client=client,
        model=resolve_generation_model(args.model), dataset_kind=args.dataset_kind, workers=args.workers,
    )
    print(json.dumps(summary, indent=2))
    return 0


def run_report_command(args: argparse.Namespace) -> int:
    from .report import collect_runs, render_report

    runs = collect_runs(args.runs_root)
    if not runs:
        raise SystemExit(f"No <dataset>/<method>/summary.json under {args.runs_root}")
    markdown, payload = render_report(
        runs, repo_root=Path(__file__).resolve().parents[2], title=args.out.name, note=args.note
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".md").write_text(markdown + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(markdown)
    return 0


def run_freeze_h_cover_command(args: argparse.Namespace) -> int:
    from .report import select_h_cover

    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    best, candidates = select_h_cover(args.runs)
    frozen = {
        "h_step": float(thresholds["h_step"]),
        "cluster_radius": float(thresholds["cluster_radius"]),
        "h_edge": float(thresholds["h_edge"]),
        "h_cover": best["h_cover"],
        "h_cover_over_h_step": best["h_cover"] / float(thresholds["h_step"]),
        "selected_by": "best development SR; ties -> lower OOD turn rate, then smaller H_cover",
        "development_runs": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))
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

    replay = subparsers.add_parser("replay-corpus", help="Turn `carp eval` replays into a corpus of online states.")
    replay.add_argument("--runs", type=Path, nargs="+", required=True, help="Run directories with results.jsonl.")
    replay.add_argument("--out", type=Path, required=True)
    replay.set_defaults(handler=run_replay_corpus_command)

    embed = subparsers.add_parser("embed-corpus", help="Embed every offline state with the embedding server.")
    embed.add_argument("--corpus", type=Path, nargs="+", required=True)
    embed.add_argument("--out-dir", type=Path, default=Path("artifacts/embeddings"))
    embed.add_argument("--embedding-base-url", default=None)
    embed.add_argument("--workers", type=int, default=8)
    embed.set_defaults(handler=run_embed_corpus_command)

    def add_corpus_args(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--human-corpus", type=Path, default=Path("artifacts/corpus/topdial_human.jsonl"))
        sub.add_argument("--sim-corpus", type=Path, default=Path("artifacts/corpus/topdial_sim0.jsonl"))
        sub.add_argument("--embeddings-dir", type=Path, default=Path("artifacts/embeddings"))

    train = subparsers.add_parser("train-head", help="Train the MRN reachability head.")
    add_corpus_args(train)
    train.add_argument("--out-dir", type=Path, required=True)
    train.add_argument("--margin", type=float, default=3.0)
    train.add_argument("--hinge-weight", type=float, default=0.1)
    train.add_argument("--gamma", type=float, default=1.0)
    train.add_argument("--c-step", type=float, default=1.0)
    train.add_argument("--epochs", type=int, default=300)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--batch-size", type=int, default=1024)
    train.add_argument("--seed", type=int, default=0)
    train.set_defaults(handler=run_train_head_command)

    head_report = subparsers.add_parser("head-report", help="Held-out diagnostics, incl. d_1 coverage, per head.")
    add_corpus_args(head_report)
    head_report.add_argument("--heads", type=Path, nargs="+", required=True)
    head_report.add_argument("--out", type=Path, default=None)
    head_report.set_defaults(handler=run_head_report_command)

    graph = subparsers.add_parser("build-graph", help="Build one planning graph per domain from the sim corpus.")
    add_corpus_args(graph)
    graph.add_argument("--head", type=Path, required=True)
    graph.add_argument("--out-dir", type=Path, required=True)
    graph.add_argument("--h-step", type=float, default=None, help="Explicit one-step scale (otherwise a quantile).")
    graph.add_argument("--h-step-quantile", type=float, default=0.5)
    graph.add_argument(
        "--cluster-radius-mult", type=float, default=1.5, help="Leader-clustering radius as a multiple of H_step."
    )
    graph.add_argument(
        "--human-per-domain", type=int, default=0,
        help="Also build from up to N human dialogues per domain (0: sim only, -1: all human dialogues).",
    )
    graph.add_argument("--human-seed", type=int, default=2911)
    graph.add_argument(
        "--edge-quantile", type=float, default=0.9, help="H_edge quantile of node distances along observed transitions."
    )
    graph.set_defaults(handler=run_build_graph_command)

    ann = subparsers.add_parser("annotate", help="One LLM call per node: guidance from progress-ranked observed moves.")
    ann.add_argument("--graph-dir", type=Path, required=True)
    ann.add_argument("--out-dir", type=Path, required=True)
    ann.add_argument("--model", default=None)
    ann.add_argument("--llm-base-url", default=None)
    ann.add_argument("--workers", type=int, default=64)
    ann.add_argument("--prompt-style", choices=("default", "advance", "bridge"), default="default")
    ann.add_argument("--two-stage", action="store_true", help="Legacy node-then-path annotation instead.")
    ann.set_defaults(handler=run_annotate_command)

    report = subparsers.add_parser("report", help="SR / AvgT tables for <runs-root>/<dataset>/<method> runs.")
    report.add_argument("--runs-root", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True, help="Output stem; writes .md and .json.")
    report.add_argument("--note", default=None, help="Highlighted note printed under the title.")
    report.set_defaults(handler=run_report_command)

    quality = subparsers.add_parser("quality", help="Overall dialogue quality (Ovr., 0-3) scored by an LLM judge.")
    quality.add_argument("--run", action="append", required=True, help="<label>=<results.jsonl>; repeat per run.")
    quality.add_argument("--dataset-path", type=Path, required=True)
    quality.add_argument("--dataset-kind", default="auto")
    quality.add_argument("--out-dir", type=Path, required=True)
    quality.add_argument("--model", default=None, help="Judge model (default $CARP_GENERATION_MODEL).")
    quality.add_argument("--llm-base-url", default=None)
    quality.add_argument("--workers", type=int, default=32)
    quality.set_defaults(handler=run_quality_command)

    freeze = subparsers.add_parser("freeze-h-cover", help="Choose H_cover from development runs and freeze it.")
    freeze.add_argument("--runs", type=Path, nargs="+", required=True)
    freeze.add_argument("--thresholds", type=Path, required=True, help="thresholds.json written by build-graph.")
    freeze.add_argument("--out", type=Path, required=True)
    freeze.set_defaults(handler=run_freeze_h_cover_command)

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
