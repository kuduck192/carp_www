from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from threading import local
from typing import Any, Sequence

from ..agents import build_assistant_adapter
from ..agents.base import AssistantAdapter
from ..llm.vllm_client import (
    DEFAULT_GENERATION_MODEL,
    VllmClient,
    resolve_embedding_model,
    resolve_generation_model,
)
from .dataset import (
    Message,
    Scenario,
    load_scenarios,
    normalize_dataset_kind,
    resolve_dataset_path,
)
from .parsing import TextGenerationClient
from .simulator import AcceptanceModerator, ModeratorDecision, UserSimulator

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is optional at runtime
    tqdm = None


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = DEFAULT_GENERATION_MODEL


def is_error_stop_reason(stop_reason: Any) -> bool:
    return isinstance(stop_reason, str) and stop_reason.endswith("_error")


def is_invalid_min_success_result(result: dict[str, Any], *, min_success_turn: int) -> bool:
    if not result.get("success"):
        return False
    try:
        turns = int(result.get("turns", 0))
    except (TypeError, ValueError):
        return True
    return turns < min_success_turn


@dataclass(frozen=True)
class EvalConfig:
    dataset_path: str | Path | None = None
    dataset_kind: str = "auto"
    output_dir: str | Path | None = None
    assistant_adapter: str = "difftod"
    assistant_model: str | None = None
    assistant_kwargs: dict[str, Any] = field(default_factory=dict)
    difftod_generation_path: str | Path | None = None
    difftod_semantic_guidance_number: int = 5
    carp_head_path: str | Path | None = None
    carp_graph_path: str | Path | None = None
    carp_graph_annotations_path: str | Path | None = None
    carp_node_annotations_path: str | Path | None = None
    carp_path_guidance_path: str | Path | None = None
    carp_graph_samples_path: str | Path | None = None
    carp_embedding_model: str | None = None
    carp_thresholds_path: str | Path | None = None
    carp_ood_top_k: int = 5
    carp_ood_num_candidates: int = 10
    carp_h_cover: float | None = None
    carp_selection: str = "min_path"
    carp_selection_margin: float = 0.25
    carp_guidance_context: bool = False
    carp_guidance_example: bool = False
    carp_base_prompt: str = "legacy"
    carp_route: str = "distance"
    carp_route_probability: float = 0.5
    carp_distance: str = "mrn"
    carp_h_reach: float | None = None
    carp_opening: str = "legacy"
    carp_knowledge_bridge: bool = False
    user_model: str | None = None
    moderator_model: str | None = None
    max_turns: int = 10
    min_success_turn: int | None = None
    offset: int = 0
    sample_size: int | None = None
    sample_seed: int = 42
    scenario_id: str | None = None
    resume: bool = False
    temperature: float = 0.0
    max_output_tokens: int | None = 256
    thinking_budget: int | None = 0
    thinking_level: str | None = "none"
    request_timeout_seconds: float = 60.0
    max_retries: int = 2
    retry_backoff_seconds: float = 2.0
    llm_base_url: str | None = None
    # Separate endpoint for the assistant only (user simulator and moderator stay on llm_base_url).
    assistant_llm_base_url: str | None = None
    embedding_base_url: str | None = None
    smoke_test: bool = False
    num_workers: int = 1


def build_default_output_dir(smoke_test: bool = False) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if smoke_test:
        return Path("/tmp") / f"topdial_eval_smoke_{timestamp}"
    return Path("artifacts") / "runs" / timestamp


def resolve_output_dir(config: EvalConfig) -> Path:
    if config.output_dir is not None:
        return Path(config.output_dir).expanduser().resolve()
    return build_default_output_dir(smoke_test=config.smoke_test).resolve()


def select_scenarios(
    scenarios: Sequence[Scenario],
    *,
    scenario_id: str | None = None,
    offset: int = 0,
    sample_size: int | None = None,
    sample_seed: int = 42,
) -> list[Scenario]:
    if scenario_id:
        selected = [scenario for scenario in scenarios if scenario.id == scenario_id]
        if not selected:
            raise ValueError(f"Scenario id not found: {scenario_id}")
        return selected

    selected_scenarios = list(scenarios)
    random.Random(sample_seed).shuffle(selected_scenarios)
    sliced = selected_scenarios[offset:]
    if sample_size is not None:
        if sample_size <= 0:
            raise ValueError("sample_size must be positive.")
        sliced = sliced[:sample_size]
    return sliced


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, payloads: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for payload in payloads:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def load_results(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    results: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                results.append(json.loads(stripped))
    return results


def dedupe_results_by_scenario(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    latest_by_scenario_id: dict[str, dict[str, Any]] = {}
    ordered_scenario_ids: list[str] = []
    for result in results:
        scenario_id = result.get("scenario_id")
        if not scenario_id:
            continue
        if scenario_id not in latest_by_scenario_id:
            ordered_scenario_ids.append(scenario_id)
        latest_by_scenario_id[scenario_id] = result
    return [latest_by_scenario_id[scenario_id] for scenario_id in ordered_scenario_ids]


def order_results_by_scenario_ids(
    results: Sequence[dict[str, Any]],
    scenario_ids: Sequence[str],
) -> list[dict[str, Any]]:
    selected_order = {scenario_id: index for index, scenario_id in enumerate(scenario_ids)}
    existing_order = {
        str(result.get("scenario_id")): index for index, result in enumerate(results)
    }
    return sorted(
        results,
        key=lambda result: (
            0,
            selected_order[str(result.get("scenario_id"))],
        )
        if str(result.get("scenario_id")) in selected_order
        else (
            1,
            existing_order[str(result.get("scenario_id"))],
        ),
    )


def compute_summary(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    num_scenarios = len(results)
    num_success = sum(1 for result in results if result.get("success"))
    total_turns = sum(int(result.get("turns", 0)) for result in results)
    stop_reason_counts = Counter(result.get("stop_reason", "unknown") for result in results)
    error_count = sum(1 for result in results if result.get("error"))

    per_domain_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        per_domain_buckets[str(result.get("domain", "unknown"))].append(result)

    per_domain: dict[str, dict[str, Any]] = {}
    for domain, domain_results in sorted(per_domain_buckets.items()):
        per_domain_success = sum(1 for result in domain_results if result.get("success"))
        per_domain[domain] = {
            "num_scenarios": len(domain_results),
            "num_success": per_domain_success,
            "success_rate": (
                per_domain_success / len(domain_results) if domain_results else 0.0
            ),
            "average_turns": (
                sum(int(result.get("turns", 0)) for result in domain_results) / len(domain_results)
                if domain_results
                else 0.0
            ),
        }

    return {
        "num_scenarios": num_scenarios,
        "num_success": num_success,
        "success_rate": (num_success / num_scenarios) if num_scenarios else 0.0,
        "average_turns": (total_turns / num_scenarios) if num_scenarios else 0.0,
        "stop_reason_counts": dict(stop_reason_counts),
        "error_count": error_count,
        "per_domain": per_domain,
    }


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# TopDial Auto-Eval Summary",
        "",
        f"- num_scenarios: {summary['num_scenarios']}",
        f"- num_success: {summary['num_success']}",
        f"- success_rate: {summary['success_rate']:.4f}",
        f"- average_turns: {summary['average_turns']:.4f}",
        f"- error_count: {summary['error_count']}",
        "",
        "## Stop Reasons",
    ]
    for stop_reason, count in sorted(summary["stop_reason_counts"].items()):
        lines.append(f"- {stop_reason}: {count}")

    lines.extend(["", "## Per Domain"])
    for domain, domain_summary in summary["per_domain"].items():
        lines.append(
            f"- {domain}: {domain_summary['num_success']}/{domain_summary['num_scenarios']} "
            f"success, success_rate={domain_summary['success_rate']:.4f}, "
            f"average_turns={domain_summary['average_turns']:.4f}"
        )
    return "\n".join(lines) + "\n"


def write_summary_files(output_dir: Path, results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    summary = compute_summary(results)
    summary_json_path = output_dir / "summary.json"
    summary_md_path = output_dir / "summary.md"
    summary_json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary_md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    return summary


def serialize_messages(history: Sequence[Message]) -> list[dict[str, str]]:
    return [message.to_dict() for message in history]


def serialize_moderator_trace(trace: Sequence[ModeratorDecision]) -> list[dict[str, Any]]:
    return [decision.to_dict() for decision in trace]


def read_assistant_meta(assistant: AssistantAdapter) -> dict[str, Any]:
    get_meta = getattr(assistant, "get_assistant_meta", None)
    if not callable(get_meta):
        return {}
    try:
        meta = get_meta()
    except Exception:
        return {}
    if not isinstance(meta, dict):
        return {}
    return meta


def read_dialogue_is_ood(assistant: AssistantAdapter, *, assistant_meta: dict[str, Any] | None = None) -> bool:
    if isinstance(assistant_meta, dict) and "dialogue_is_ood" in assistant_meta:
        return bool(assistant_meta["dialogue_is_ood"])
    return bool(getattr(assistant, "dialogue_is_ood", False))


def apply_dataset_kind_override(
    scenarios: Sequence[Scenario],
    *,
    dataset_kind: str,
) -> list[Scenario]:
    if dataset_kind == "auto":
        return list(scenarios)
    return [replace(scenario, dataset_name=dataset_kind) for scenario in scenarios]


def resolve_min_success_turn(
    config: EvalConfig,
    scenarios: Sequence[Scenario],
) -> int:
    if config.min_success_turn is not None:
        resolved = int(config.min_success_turn)
    else:
        has_durecdial = (
            normalize_dataset_kind(config.dataset_kind) == "durecdial"
            or any(scenario.dataset_name == "durecdial" for scenario in scenarios)
        )
        resolved = 2 if has_durecdial else 1

    if resolved <= 0:
        raise ValueError("min_success_turn must be positive.")
    return resolved


def run_scenario(
    scenario: Scenario,
    *,
    assistant: AssistantAdapter,
    user_simulator: Any,
    moderator: Any,
    max_turns: int,
    min_success_turn: int = 1,
) -> dict[str, Any]:
    if min_success_turn <= 0:
        raise ValueError("min_success_turn must be positive.")

    history: list[Message] = []
    moderator_trace: list[ModeratorDecision] = []
    completed_turns = 0
    success = False
    stop_reason = "max_turns"
    error: str | None = None

    for turn_index in range(1, max_turns + 1):
        assistant_text = assistant.generate_reply(scenario, history)
        # try:
        #     assistant_text = assistant.generate_reply(scenario, history)
        # except Exception as exc:
        #     stop_reason = "assistant_error"
        #     error = str(exc)
        #     break
        history.append(Message(role="assistant", text=assistant_text))

        try:
            user_text = user_simulator.generate_reply(scenario, history)
        except Exception as exc:
            stop_reason = "user_error"
            error = str(exc)
            break
        history.append(Message(role="user", text=user_text))
        completed_turns = turn_index

        if turn_index < min_success_turn:
            moderator_trace.append(
                ModeratorDecision(
                    accepted=False,
                    raw_response=f"forced_no_before_min_success_turn:{turn_index}",
                    parsed_response="no",
                )
            )
            continue

        try:
            decision = moderator.judge_acceptance(scenario, history)
        except Exception as exc:
            stop_reason = "moderator_error"
            error = str(exc)
            break

        moderator_trace.append(decision)
        if decision.accepted is None:
            stop_reason = "moderator_parse_error"
            error = decision.error
            break
        if decision.accepted:
            success = True
            stop_reason = "accepted"
            break
    else:
        stop_reason = "max_turns"

    assistant_meta = read_assistant_meta(assistant)

    return {
        "scenario_id": scenario.id,
        "dataset_name": scenario.dataset_name,
        "domain": scenario.domain,
        "target_action": scenario.target_action,
        "target_item": scenario.target_item,
        "success": success,
        "turns": completed_turns,
        "min_success_turn": min_success_turn,
        "stop_reason": stop_reason,
        "is_ood": read_dialogue_is_ood(assistant, assistant_meta=assistant_meta),
        "assistant_meta": assistant_meta,
        "transcript": serialize_messages(history),
        "moderator_trace": serialize_moderator_trace(moderator_trace),
        "error": error,
    }


def build_runtime_components(
    config: EvalConfig,
    *,
    client: TextGenerationClient | None = None,
    assistant: AssistantAdapter | None = None,
    user_simulator: Any | None = None,
    moderator: Any | None = None,
) -> tuple[AssistantAdapter, Any, Any]:
    llm_client = client
    if llm_client is None and (assistant is None or user_simulator is None or moderator is None):
        llm_client = VllmClient(
            base_url=config.llm_base_url,
            embedding_base_url=config.embedding_base_url,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_timeout_seconds=config.request_timeout_seconds,
            default_thinking_budget=config.thinking_budget,
            default_thinking_level=config.thinking_level,
        )

    assistant_client = llm_client
    if client is None and assistant is None and config.assistant_llm_base_url:
        assistant_client = VllmClient(
            base_url=config.assistant_llm_base_url,
            embedding_base_url=config.embedding_base_url,
            max_retries=config.max_retries,
            retry_backoff_seconds=config.retry_backoff_seconds,
            default_timeout_seconds=config.request_timeout_seconds,
            default_thinking_budget=config.thinking_budget,
            default_thinking_level=config.thinking_level,
        )

    resolved_carp_node_annotations_path = config.carp_node_annotations_path
    resolved_carp_path_guidance_path = config.carp_path_guidance_path
    if config.carp_graph_annotations_path is not None:
        annotations_dir = Path(config.carp_graph_annotations_path).expanduser().resolve()
        resolved_carp_node_annotations_path = (annotations_dir / "node_annotations.jsonl").resolve()
        resolved_carp_path_guidance_path = (annotations_dir / "path_guidance.jsonl").resolve()

    assistant_builder_kwargs = {
        "client": assistant_client,
        "lookahead_client": llm_client,
        "lookahead_model": config.user_model,
        "model": config.assistant_model,
        "difftod_generation_path": config.difftod_generation_path,
        "difftod_semantic_guidance_number": config.difftod_semantic_guidance_number,
        "carp_head_path": config.carp_head_path,
        "carp_graph_path": config.carp_graph_path,
        "carp_node_annotations_path": resolved_carp_node_annotations_path,
        "carp_path_guidance_path": resolved_carp_path_guidance_path,
        "carp_graph_samples_path": config.carp_graph_samples_path,
        "carp_embedding_model": config.carp_embedding_model,
        "carp_thresholds_path": config.carp_thresholds_path,
        "carp_ood_top_k": config.carp_ood_top_k,
        "carp_ood_num_candidates": config.carp_ood_num_candidates,
        "carp_h_cover": config.carp_h_cover,
        "carp_selection": config.carp_selection,
        "carp_selection_margin": config.carp_selection_margin,
        "carp_guidance_context": config.carp_guidance_context,
        "carp_guidance_example": config.carp_guidance_example,
        "carp_base_prompt": config.carp_base_prompt,
        "carp_route": config.carp_route,
        "carp_route_probability": config.carp_route_probability,
        "carp_distance": config.carp_distance,
        "carp_h_reach": config.carp_h_reach,
        "carp_opening": config.carp_opening,
        "carp_knowledge_bridge": config.carp_knowledge_bridge,
        "max_turns": config.max_turns,
        "temperature": config.temperature,
        "max_output_tokens": config.max_output_tokens,
        "request_timeout_seconds": config.request_timeout_seconds,
    }
    assistant_builder_kwargs.update(config.assistant_kwargs)

    built_assistant = assistant or build_assistant_adapter(
        config.assistant_adapter,
        **assistant_builder_kwargs,
    )
    built_user_simulator = user_simulator or UserSimulator(
        llm_client,
        model=config.user_model,
        temperature=config.temperature,
        max_output_tokens=config.max_output_tokens,
        request_timeout_seconds=config.request_timeout_seconds,
    )
    built_moderator = moderator or AcceptanceModerator(
        llm_client,
        model=config.moderator_model,
        temperature=config.temperature,
        max_output_tokens=config.max_output_tokens,
        request_timeout_seconds=config.request_timeout_seconds,
    )
    return built_assistant, built_user_simulator, built_moderator


def resolve_eval_models(config: EvalConfig) -> EvalConfig:
    return replace(
        config,
        assistant_model=resolve_generation_model(config.assistant_model),
        carp_embedding_model=resolve_embedding_model(config.carp_embedding_model),
        user_model=resolve_generation_model(config.user_model),
        moderator_model=resolve_generation_model(config.moderator_model),
    )


def build_config_payload(
    config: EvalConfig,
    *,
    dataset_path: Path,
    output_dir: Path,
    selected_count: int,
) -> dict[str, Any]:
    payload = asdict(config)
    for key, value in list(payload.items()):
        if isinstance(value, Path):
            payload[key] = str(value)
    payload.update(
        {
            "dataset_path": str(dataset_path),
            "output_dir": str(output_dir),
            "selected_count": selected_count,
        }
    )
    return payload


def run_evaluation(
    config: EvalConfig,
    *,
    scenarios: Sequence[Scenario] | None = None,
    client: TextGenerationClient | None = None,
    assistant: AssistantAdapter | None = None,
    user_simulator: Any | None = None,
    moderator: Any | None = None,
) -> dict[str, Any]:
    if config.max_turns <= 0:
        raise ValueError("max_turns must be positive.")
    if config.num_workers <= 0:
        raise ValueError("num_workers must be positive.")
    if config.num_workers > 1 and any(
        component is not None
        for component in (client, assistant, user_simulator, moderator)
    ):
        raise ValueError(
            "num_workers > 1 requires runner-built runtime components so each worker "
            "can own isolated assistant, simulator, moderator, and client state."
        )
    normalized_dataset_kind = normalize_dataset_kind(config.dataset_kind)

    effective_config = config
    if effective_config.smoke_test and effective_config.scenario_id is None:
        effective_config = EvalConfig(**{**asdict(config), "sample_size": 2})
    effective_config = replace(effective_config, dataset_kind=normalized_dataset_kind)
    effective_config = resolve_eval_models(effective_config)

    if scenarios is not None:
        loaded_scenarios = apply_dataset_kind_override(
            scenarios,
            dataset_kind=normalized_dataset_kind,
        )
        if effective_config.dataset_path is not None:
            resolved_dataset_path = resolve_dataset_path(effective_config.dataset_path)
        else:
            resolved_dataset_path = Path("<provided_scenarios>")
    else:
        resolved_dataset_path = resolve_dataset_path(effective_config.dataset_path)
        loaded_scenarios = load_scenarios(
            resolved_dataset_path,
            dataset_kind=normalized_dataset_kind,
        )
    selected_scenarios = select_scenarios(
        loaded_scenarios,
        scenario_id=effective_config.scenario_id,
        offset=effective_config.offset,
        sample_size=effective_config.sample_size,
        sample_seed=effective_config.sample_seed,
    )
    resolved_min_success_turn = resolve_min_success_turn(effective_config, selected_scenarios)
    effective_config = replace(effective_config, min_success_turn=resolved_min_success_turn)

    output_dir = resolve_output_dir(effective_config)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"
    config_path = output_dir / "config.json"

    if results_path.exists() and not effective_config.resume:
        raise FileExistsError(
            f"Results already exist at {results_path}. Use --resume or choose a new output directory."
        )

    config_payload = build_config_payload(
        effective_config,
        dataset_path=resolved_dataset_path,
        output_dir=output_dir,
        selected_count=len(selected_scenarios),
    )
    config_path.write_text(json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    existing_results = load_results(results_path)
    deduped_existing_results = dedupe_results_by_scenario(existing_results)
    latest_results_by_id = {
        result["scenario_id"]: result for result in deduped_existing_results
    }
    retryable_selected_ids = {
        scenario.id
        for scenario in selected_scenarios
        if (
            is_error_stop_reason(latest_results_by_id.get(scenario.id, {}).get("stop_reason"))
            or is_invalid_min_success_result(
                latest_results_by_id.get(scenario.id, {}),
                min_success_turn=resolved_min_success_turn,
            )
        )
    }
    completed_ids = {
        scenario.id
        for scenario in selected_scenarios
        if scenario.id in latest_results_by_id and scenario.id not in retryable_selected_ids
    }
    pending_scenarios = [
        scenario for scenario in selected_scenarios if scenario.id not in completed_ids
    ]
    completed_selected_count = len(selected_scenarios) - len(pending_scenarios)
    all_results = [
        result
        for result in deduped_existing_results
        if result["scenario_id"] not in retryable_selected_ids
    ]
    canonical_result_ids = [str(result["scenario_id"]) for result in all_results]
    canonical_result_ids.extend(scenario.id for scenario in pending_scenarios)
    if deduped_existing_results != existing_results or retryable_selected_ids:
        write_jsonl(results_path, all_results)

    progress = None
    if tqdm is not None:
        dataset_label = (
            "DuRecDial"
            if any(scenario.dataset_name == "durecdial" for scenario in selected_scenarios)
            else "TopDial"
        )
        progress = tqdm(
            total=len(selected_scenarios),
            initial=completed_selected_count,
            desc=f"Evaluating {dataset_label}",
            unit="sample",
            dynamic_ncols=True,
        )

    def record_result(result: dict[str, Any]) -> None:
        append_jsonl(results_path, result)
        all_results.append(result)
        write_summary_files(output_dir, all_results)
        if progress is not None:
            progress.update(1)
            progress.set_postfix(
                success=result["success"],
                turns=result["turns"],
                reason=result["stop_reason"],
                refresh=False,
            )

    try:
        if effective_config.num_workers == 1:
            built_assistant, built_user_simulator, built_moderator = build_runtime_components(
                effective_config,
                client=client,
                assistant=assistant,
                user_simulator=user_simulator,
                moderator=moderator,
            )
            for scenario in pending_scenarios:
                record_result(
                    run_scenario(
                        scenario,
                        assistant=built_assistant,
                        user_simulator=built_user_simulator,
                        moderator=built_moderator,
                        max_turns=effective_config.max_turns,
                        min_success_turn=resolved_min_success_turn,
                    )
                )
        elif pending_scenarios:
            worker_state = local()

            def run_scenario_in_worker(scenario: Scenario) -> dict[str, Any]:
                runtime_components = getattr(worker_state, "runtime_components", None)
                if runtime_components is None:
                    runtime_components = build_runtime_components(effective_config)
                    worker_state.runtime_components = runtime_components
                worker_assistant, worker_user_simulator, worker_moderator = runtime_components
                return run_scenario(
                    scenario,
                    assistant=worker_assistant,
                    user_simulator=worker_user_simulator,
                    moderator=worker_moderator,
                    max_turns=effective_config.max_turns,
                    min_success_turn=resolved_min_success_turn,
                )

            worker_count = min(effective_config.num_workers, len(pending_scenarios))
            with ThreadPoolExecutor(
                max_workers=worker_count,
                thread_name_prefix="eval-dialogue",
            ) as executor:
                future_to_scenario = {
                    executor.submit(run_scenario_in_worker, scenario): scenario
                    for scenario in pending_scenarios
                }
                # Persist each completed dialogue immediately. A slow early scenario
                # must not prevent later completed work from surviving interruption.
                for future in as_completed(future_to_scenario):
                    record_result(future.result())
    finally:
        if progress is not None:
            progress.close()

    all_results = order_results_by_scenario_ids(all_results, canonical_result_ids)
    write_jsonl(results_path, all_results)
    return write_summary_files(output_dir, all_results)
