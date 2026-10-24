"""One-stage guidance annotation (method.tex, "Offline shortest paths and guidance").

Every node that can reach a positive anchor gets one LLM call. Its evidence is the node's prototype
states, the assistant moves observed from its members ranked by the progress they made toward the
anchors (path-cost difference of the nodes before and after the move), and the path ahead. The model
generalizes the most advancing moves into the next move and the least advancing ones into a risk.

Records are written in the schema the runtime already reads (node_annotations.jsonl and
path_guidance.jsonl), so the online planner and its prompts are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .annotate import (
    NODE_USER_STANCES,
    build_positive_goal_set,
    build_state_index_map,
    compact_state_record,
    gather_node_prototypes,
    get_planning_graph,
    load_graph_dump,
    multi_source_positive_goal_paths,
    node_sort_key,
)
from .view import get_subgoal_map

ANNOTATION_VERSION = "carp_guidance_v1"
GOAL_LABEL = "goal_pos"
NUM_SITUATION_EXAMPLES = 3
NUM_ADVANCING_MOVES = 3
NUM_STALLED_MOVES = 2
MAX_LINE_CHARS = 300
RAW_NAME = "guidance_raw.jsonl"
PROMPT_STYLES = ("default", "advance", "bridge")


def _turn_lines(text: str) -> list[str]:
    return [line.strip() for line in str(text).splitlines() if line.strip().startswith(("system:", "user:"))]


def _last_turn(text: str, role: str) -> str:
    for line in reversed(_turn_lines(text)):
        if line.startswith(f"{role}:"):
            return line.split(":", 1)[1].strip()
    return ""


def _clip(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= MAX_LINE_CHARS else text[: MAX_LINE_CHARS - 3] + "..."


def _excerpt(record: dict[str, Any]) -> str:
    turns = record.get("final_turns") or []
    return "\n".join(f"  {_clip(turn)}" for turn in turns) or "  [Empty Conversation]"


def observed_moves(graph_dump: dict[str, Any], path_cost: dict[str, float]) -> dict[str, list[dict[str, Any]]]:
    """Moves observed from the members of each node, with their progress toward the anchors.

    A move from s_t in node v to s_{t+1} in node u progresses by cost(v) - cost(u). A successful terminal
    counts as cost 0; a failed terminal or a node without a path to an anchor ranks last (-inf).
    """
    by_dialogue: dict[str, list[dict[str, Any]]] = {}
    for state in graph_dump["state_index"]:
        by_dialogue.setdefault(str(state["dialogue_id"]), []).append(state)
    moves: dict[str, list[dict[str, Any]]] = {}
    for dialogue_id, states in by_dialogue.items():
        states.sort(key=lambda state: int(state["t"]))
        for current, following in zip(states, states[1:], strict=False):
            source = str(current.get("cluster_node_id", ""))
            if source not in path_cost:
                continue
            label = following.get("label") or {}
            accepted = str(label.get("accepted_target_item", "")).strip().lower() == "yes"
            if bool(following.get("is_terminal")) and accepted:
                target_cost = 0.0
            elif bool(following.get("is_terminal")):
                target_cost = math.inf
            else:
                target_cost = path_cost.get(str(following.get("cluster_node_id", "")), math.inf)
            move = _last_turn(following.get("text", ""), "system")
            if not move:
                continue
            moves.setdefault(source, []).append(
                {
                    "dialogue_id": dialogue_id,
                    "move": move,
                    "reply": _last_turn(following.get("text", ""), "user"),
                    "progress": path_cost[source] - target_cost,
                }
            )
    return moves


def select_moves(moves: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Most advancing moves (progress > 0) and least advancing ones (progress < 0), one per dialogue."""
    ranked, seen = [], set()
    for move in sorted(moves, key=lambda m: (-m["progress"], m["dialogue_id"])):
        if move["dialogue_id"] not in seen:
            seen.add(move["dialogue_id"])
            ranked.append(move)
    advancing = [move for move in ranked if move["progress"] > 0][:NUM_ADVANCING_MOVES]
    stalled = [move for move in reversed(ranked) if move["progress"] < 0][:NUM_STALLED_MOVES]
    return advancing, stalled


def _move_line(move: dict[str, Any]) -> str:
    progress = move["progress"]
    if math.isinf(progress):
        tag = "dead end"
    elif progress > 0:
        tag = f"advanced {progress:.1f}"
    else:
        tag = f"moved away {-progress:.1f}"
    return f"- ({tag}) assistant: {_clip(move['move'])}\n  user: {_clip(move['reply'])}"


def build_guidance_prompt(evidence: dict[str, Any], style: str = "default") -> str:
    lines = [
        f"You are writing planning guidance for a target-driven conversational recommender ({evidence['domain']} domain).",
        "A learned planning graph groups dialogue states into state types. You see one state type through example "
        "excerpts, and the assistant moves actually observed from it, scored by how far they advanced the dialogue "
        "toward the user accepting the recommended target (progress in learned reachability steps).",
        "",
        "Example excerpts of this state type:",
    ]
    for index, example in enumerate(evidence["situation"], start=1):
        lines += [f"[{index}]", example]
    if evidence["is_anchor"]:
        lines += ["", "This state type is a goal anchor: the user has accepted or is about to accept the target."]
    else:
        lines += ["", "Moves that advanced toward acceptance:"]
        lines += [_move_line(move) for move in evidence["advancing"]] or ["- (none observed)"]
        lines += ["", "Moves that stalled or backfired:"]
        lines += [_move_line(move) for move in evidence["stalled"]] or ["- (none observed)"]
        lines += [
            "",
            f"Path ahead: {evidence['hops']} more step(s) to acceptance on the planning graph.",
            "Example of the next state type on that path:",
            evidence["next_example"],
            "Example of the accepted end state:",
            evidence["goal_example"],
        ]
    if evidence["is_anchor"]:
        next_move_rule = (
            "- next_move: one imperative sentence (<= 25 words) on how to consolidate the acceptance and close smoothly."
        )
    elif style == "bridge":
        next_move_rule = (
            "- next_move: one imperative sentence (<= 25 words) that builds a bridge: connect something the user "
            "stated or likes (a favourite item, person, genre, place or attribute) to one attribute the target "
            "shares with it, then move one step toward the target. Write placeholders such as "
            "[user's favourite X] and [the target] instead of names. Generalize from the advancing moves."
        )
    elif style == "advance":
        next_move_rule = (
            "- next_move: one imperative sentence (<= 25 words) that moves the dialogue one clear step toward the user "
            "accepting the target: if the user is receptive or accepting, recommend the target now with a concrete "
            "low-commitment action; otherwise bridge from the user's latest stated preference to one attribute of the "
            "target. Generalize from the advancing moves."
        )
    else:
        next_move_rule = (
            "- next_move: one imperative sentence (<= 25 words) for the assistant's next turn that generalizes what "
            "the advancing moves did and moves toward the next state type."
        )
    lines += [
        "",
        "Write guidance that transfers to any dialogue of this state type, with a different user and target:",
        next_move_rule,
        "- success_signal: the user reaction (<= 15 words) showing the move worked.",
        "- risk: what to avoid (<= 12 words), drawn from the moves that stalled or backfired.",
        "- summary_short: one sentence (<= 18 words) describing the dialogue situation of this state type.",
        f"- user_stance: one of {list(NODE_USER_STANCES)}.",
        'Refer to "the target" instead of naming items, people or places from the excerpts.',
        f'Return JSON only with keys: node_id (exactly "{evidence["node_id"]}"), summary_short, user_stance, '
        "next_move, success_signal, risk.",
    ]
    return "\n".join(lines)


def guidance_schema(node_id: str) -> dict[str, Any]:
    text = {"type": "string"}
    return {
        "type": "object",
        "properties": {
            "node_id": {"type": "string", "enum": [node_id]},
            "summary_short": text,
            "user_stance": {"type": "string", "enum": list(NODE_USER_STANCES)},
            "next_move": text,
            "success_signal": text,
            "risk": text,
        },
        "required": ["node_id", "summary_short", "user_stance", "next_move", "success_signal", "risk"],
    }


def parse_guidance(raw_text: str, node_id: str) -> dict[str, str] | None:
    text = str(raw_text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    fields = ("summary_short", "user_stance", "next_move", "success_signal", "risk")
    if str(payload.get("node_id", "")).strip() != node_id or payload.get("user_stance") not in NODE_USER_STANCES:
        return None
    if not all(str(payload.get(field, "")).strip() for field in fields):
        return None
    return {field: str(payload[field]).strip() for field in fields}


def collect_evidence(graph_dump: dict[str, Any], *, domain: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evidence for every node that can reach a positive anchor (anchors included), plus path statistics."""
    subgoal_map = get_subgoal_map(graph_dump)
    planning_graph = get_planning_graph(graph_dump)
    component = {str(node_id) for node_id in planning_graph.nodes}
    anchors = build_positive_goal_set(subgoal_map, graph_dump, component)
    path_cost, paths, _ = multi_source_positive_goal_paths(planning_graph, anchors)
    state_by_idx = build_state_index_map(graph_dump)
    moves = observed_moves(graph_dump, path_cost)

    def examples(node_id: str, top_k: int) -> list[dict[str, Any]]:
        if node_id not in subgoal_map:  # synthetic goal node of the builder's fallback
            return []
        prototypes, _ = gather_node_prototypes(node_id, subgoal_map[node_id], state_by_idx, top_k=top_k)
        return [compact_state_record(proto) for proto in prototypes]

    def goal_example(node_id: str) -> str:
        records = examples(node_id, 5)
        accepted = [r for r in records if str(r.get("accepted_target_item", "")).lower() == "yes"]
        return _excerpt((accepted or records or [{}])[0])

    evidence = []
    for node_id in sorted(paths, key=node_sort_key):
        path = paths[node_id]
        advancing, stalled = select_moves(moves.get(node_id, []))
        is_anchor = node_id in anchors
        evidence.append(
            {
                "node_id": node_id,
                "domain": domain,
                "is_anchor": is_anchor,
                "path_node_ids": path,
                "path_distance": float(path_cost[node_id]),
                "hops": len(path) - 1,
                "situation": [_excerpt(r) for r in examples(node_id, NUM_SITUATION_EXAMPLES)],
                "advancing": advancing,
                "stalled": stalled,
                "next_example": "" if is_anchor else _excerpt((examples(path[1], 1) or [{}])[0]),
                "goal_example": "" if is_anchor else goal_example(path[-1]),
            }
        )
    stats = {
        "planning_nodes": len(component),
        "anchors": len(anchors),
        "nodes_reaching_anchor": len(paths),
        "nodes_with_advancing_moves": sum(1 for item in evidence if item["advancing"]),
    }
    return evidence, stats


def _records(item: dict[str, Any], guidance: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    node_record = {
        "annotation_version": ANNOTATION_VERSION,
        "node_id": item["node_id"],
        "summary_short": guidance["summary_short"],
        "summary_long": "",
        "strategic_signals": [],
        "progress_stage": "",
        "user_stance": guidance["user_stance"],
        "assistant_strategy": guidance["next_move"],
        "confidence": "",
        "is_goal_node": item["is_anchor"],
        "goal_labels": ["pos"] if item["is_anchor"] else [],
        "annotation_parse_ok": True,
    }
    if item["is_anchor"] or len(item["path_node_ids"]) < 2:
        return node_record, None
    path_record = {
        "annotation_version": ANNOTATION_VERSION,
        "source_node_id": item["node_id"],
        "goal_label": GOAL_LABEL,
        "goal_node_id": item["path_node_ids"][-1],
        "path_node_ids": item["path_node_ids"],
        "num_hops": item["hops"],
        "path_distance": item["path_distance"],
        "guidance_title": "",
        "guidance": guidance["next_move"],
        "step_guidance": [guidance["next_move"]],
        "success_signal": guidance["success_signal"],
        "risks": [guidance["risk"]],
        "num_advancing_moves": len(item["advancing"]),
        # The most advancing observed move from this node (another user and target), shown as an example.
        "example_move": item["advancing"][0]["move"] if item["advancing"] else "",
        "example_reply": item["advancing"][0]["reply"] if item["advancing"] else "",
        "annotation_parse_ok": True,
    }
    return node_record, path_record


def annotate_graph(
    graph_pkl: Path,
    out_dir: Path,
    *,
    generate: Callable[[str, dict[str, Any]], str],
    domain: str,
    workers: int = 64,
    attempts: int = 2,
    prompt_style: str = "default",
) -> dict[str, Any]:
    """Annotate one domain graph; resumable through `guidance_raw.jsonl` in `out_dir`."""
    if prompt_style not in PROMPT_STYLES:
        raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, got {prompt_style!r}.")
    graph_pkl, out_dir = Path(graph_pkl), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evidence, stats = collect_evidence(load_graph_dump(graph_pkl), domain=domain)
    raw_path = out_dir / RAW_NAME
    done: dict[str, dict[str, str]] = {}
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["node_id"]] = row["guidance"]
    lock = threading.Lock()

    def run(item: dict[str, Any]) -> bool:
        prompt = build_guidance_prompt(item, prompt_style)
        for _ in range(attempts):
            try:
                guidance = parse_guidance(generate(prompt, guidance_schema(item["node_id"])), item["node_id"])
            except Exception as exc:  # noqa: BLE001 - one bad node must not stop the domain
                print(f"warning: {item['node_id']} request failed: {exc}", flush=True)
                guidance = None
            if guidance is not None:
                with lock:
                    done[item["node_id"]] = guidance
                    with raw_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"node_id": item["node_id"], "guidance": guidance}) + "\n")
                return True
        return False

    pending = [item for item in evidence if item["node_id"] not in done]
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(run, item) for item in pending]
        for future in as_completed(futures):
            future.result()

    node_records, path_records = [], []
    for item in evidence:
        if item["node_id"] in done:
            node_record, path_record = _records(item, done[item["node_id"]])
            node_records.append(node_record)
            if path_record is not None:
                path_records.append(path_record)
    for name, records in (("node_annotations.jsonl", node_records), ("path_guidance.jsonl", path_records)):
        (out_dir / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    manifest = {
        "annotation_version": ANNOTATION_VERSION,
        "prompt_style": prompt_style,
        "graph_path": str(graph_pkl),
        "graph_sha256": hashlib.sha256(graph_pkl.read_bytes()).hexdigest(),
        **stats,
        "annotated_nodes": len(node_records),
        "path_guidance_records": len(path_records),
        "failed_nodes": sorted(set(item["node_id"] for item in evidence) - set(done), key=node_sort_key),
    }
    (out_dir / "guidance_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
