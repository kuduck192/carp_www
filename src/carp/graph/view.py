"""Planning-graph views used by the annotator and runtime (ported verbatim)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import networkx as nx


SECTION_PATTERN = re.compile(r"^\[(.+?)\]\s*$", re.MULTILINE)


def split_sections(text: str) -> dict[str, str]:
    matches = list(SECTION_PATTERN.finditer(text))
    sections: dict[str, str] = {}
    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        sections[match.group(1).strip()] = text[start:end].strip()
    return sections


def compact_user_profile(user_profile: str) -> str:
    line = " ".join(user_profile.split())
    if len(line) <= 220:
        return line
    return line[:217] + "..."


def extract_final_turns(dialogue_text: str, max_turns: int = 4) -> list[str]:
    turns = [line.strip() for line in dialogue_text.splitlines() if line.strip().startswith(("system:", "user:"))]
    return turns[-max_turns:]


@dataclass
class PrototypeView:
    distance: float
    state_latent_index: int
    dialogue_id: str
    t: int
    bucket: str
    terminal_state: str
    accepted_target_item: str
    domain: str
    target_item: str
    user_profile: str
    final_turns: list[str]


def _graph_dump_get(graph_dump: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        if key in graph_dump:
            return graph_dump[key]
    return default


def build_prototype_view(proto: dict[str, Any]) -> PrototypeView:
    text = str(proto.get("text", ""))
    sections = split_sections(text)
    return PrototypeView(
        distance=float(proto.get("cluster_support_distance", proto.get("distance", 0.0))),
        state_latent_index=int(proto.get("state_latent_index", -1)),
        dialogue_id=str(proto.get("dialogue_id", "")),
        t=int(proto.get("t", -1)),
        bucket=str(proto.get("bucket", "")),
        terminal_state=str(proto.get("label", {}).get("terminal_state", "")),
        accepted_target_item=str(proto.get("label", {}).get("accepted_target_item", "")),
        domain=" ".join(sections.get("Domain", "").split()),
        target_item=" ".join(sections.get("Target Item", "").split()),
        user_profile=compact_user_profile(sections.get("User Profile", "")),
        final_turns=extract_final_turns(sections.get("Current Dialogue State", "")),
    )


def get_subgoal_map(graph_dump: dict[str, Any]) -> dict[str, dict[str, Any]]:
    subgoal_map = {}
    node_store = _graph_dump_get(graph_dump, "subgoal_nodes", "subgoal_nodes_plot", default={}) or {}
    for cluster_id, node in node_store.items():
        subgoal_map[str(node["node_id"])] = node
    if len(subgoal_map) == len(graph_dump["planning_node_ids"]):
        return subgoal_map

    for state in graph_dump["state_index"]:
        node_id = str(state["cluster_node_id"])
        if node_id in subgoal_map:
            continue
        subgoal_map[node_id] = {
            "node_id": node_id,
            "cluster_id": int(state["cluster_id"]),
            "size": 0,
            "topk_state_prototypes": [],
            "topk_source_state_prototypes": [],
            "start_state_count": 0,
            "is_start_cluster": False,
            "is_goal_node": False,
            "goal_labels": [],
            "goal_label": "",
        }

    members_by_node: dict[str, list[int]] = {node_id: [] for node_id in subgoal_map}
    for state in graph_dump["state_index"]:
        members_by_node[str(state["cluster_node_id"])].append(int(state["state_latent_index"]))

    state_by_idx = {int(state["state_latent_index"]): state for state in graph_dump["state_index"]}
    for node_id, members in members_by_node.items():
        node = subgoal_map[node_id]
        node["size"] = int(len(members))
        if not node["topk_state_prototypes"]:
            node["topk_state_prototypes"] = [
                {
                    "distance": 0.0,
                    "state_latent_index": idx,
                    "dialogue_id": state_by_idx[idx]["dialogue_id"],
                    "t": state_by_idx[idx]["t"],
                    "bucket": state_by_idx[idx]["bucket"],
                    "text": state_by_idx[idx]["text"],
                    "label": state_by_idx[idx]["label"],
                }
                for idx in members[:20]
            ]
            node["topk_source_state_prototypes"] = list(node["topk_state_prototypes"])

    goal_labels_by_node: dict[str, list[str]] = {}
    for label, node_ids in (graph_dump.get("goal_node_ids_by_label", {}) or {}).items():
        label_text = str(label).strip().lower()
        if not label_text:
            continue
        for raw_node_id in node_ids or []:
            node_id = str(raw_node_id)
            labels = goal_labels_by_node.setdefault(node_id, [])
            if label_text not in labels:
                labels.append(label_text)

    terminal_state_indices_by_goal = graph_dump.get("goal_node_terminal_state_indices", {}) or {}
    for node_id, labels in goal_labels_by_node.items():
        if node_id in subgoal_map:
            subgoal_map[node_id]["is_goal_node"] = True
            subgoal_map[node_id]["goal_labels"] = labels
            subgoal_map[node_id]["goal_label"] = "/".join(labels)
            continue

        state_indices = [
            int(idx)
            for idx in terminal_state_indices_by_goal.get(node_id, [])[:20]
            if int(idx) in state_by_idx
        ]
        prototypes = [
            {
                "distance": 0.0,
                "state_latent_index": idx,
                "dialogue_id": state_by_idx[idx]["dialogue_id"],
                "t": state_by_idx[idx]["t"],
                "bucket": state_by_idx[idx]["bucket"],
                "text": state_by_idx[idx]["text"],
                "label": state_by_idx[idx]["label"],
            }
            for idx in state_indices
        ]
        subgoal_map[node_id] = {
            "node_id": node_id,
            "cluster_id": -1,
            "size": int(len(state_indices)),
            "members": state_indices,
            "topk_state_prototypes": prototypes,
            "topk_source_state_prototypes": list(prototypes),
            "start_state_count": 0,
            "is_start_cluster": False,
            "is_goal_node": True,
            "goal_labels": labels,
            "goal_label": "/".join(labels),
        }
    return subgoal_map


def build_planning_graph(graph_dump: dict[str, Any]) -> nx.DiGraph:
    graph = nx.DiGraph()
    for node_id in graph_dump["planning_node_ids"]:
        graph.add_node(str(node_id))
    for (src, tgt), meta in _graph_dump_get(
        graph_dump,
        "planning_prototype_edge_meta",
        "planning_edge_meta",
        default={},
    ).items():
        graph.add_edge(str(src), str(tgt), **meta)
    return graph
