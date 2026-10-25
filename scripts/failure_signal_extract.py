"""Online states of a frozen CARP-R trace, with their top-1 retrieval distance under the learned quasimetric and under
the cosine distance of the frozen Qwen3-Embedding vectors, plus the texts of the guidance-backed retrieval bank.

Feeds the failure-signal ablation (scripts/failure_signal.py), which adds lexical and generic-embedding retrievers
over the same bank and states. Run where the embedding server is reachable:

    python scripts/failure_signal_extract.py --trace RUN/results.jsonl --dataset-path DATA --dataset-kind auto \
        --head HEAD --graph-path GRAPHS/carp_graph.pkl --graph-samples-path GRAPHS/graph_samples.pkl --out OUT.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from carp.agents.carp_full import CarpFullAssistant
from carp.agents.runtime import filter_guidance_records, read_jsonl
from carp.graph.view import get_subgoal_map
from carp.harness.dataset import Message, load_scenarios
from carp.llm.vllm_client import VllmClient
from carp.reach.state_text import build_stream_items


def bank_texts(adapter: CarpFullAssistant) -> dict:
    """Prototype texts in the runtime's bank order, restricted to retrievable guidance nodes."""
    import pickle

    artifacts = adapter.runtime_artifacts
    graph_dump = pickle.loads(Path(adapter.active_graph_path).read_bytes())
    subgoal_map = get_subgoal_map(graph_dump)
    texts, node_ids = [], []
    for record in filter_guidance_records(read_jsonl(adapter._active_path_guidance_path)):
        node = subgoal_map.get(str(record["source_node_id"]))
        prototypes = list((node or {}).get("topk_state_prototypes", []))
        if node is None or not prototypes:
            continue
        for prototype in prototypes:
            texts.append(str(prototype["text"]))
            node_ids.append(str(record["source_node_id"]))
    if len(texts) != artifacts.prototype_features.shape[0]:
        raise RuntimeError(f"bank text count {len(texts)} != prototype count {artifacts.prototype_features.shape[0]}")
    keep = [adapter._is_retrievable_guidance_node(artifacts.guidance_by_node_id[n]) for n in node_ids]
    return {"texts": [t for t, k in zip(texts, keep, strict=True) if k],
            "node_ids": [n for n, k in zip(node_ids, keep, strict=True) if k]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--dataset-kind", default="auto")
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--graph-path", type=Path, required=True)
    parser.add_argument("--graph-samples-path", type=Path, required=True)
    parser.add_argument("--h-cover", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    scenarios = {s.id: s for s in load_scenarios(args.dataset_path, dataset_kind=args.dataset_kind)}
    adapter = CarpFullAssistant(
        client=VllmClient(max_retries=5, retry_backoff_seconds=5.0), model=None, carp_head_path=args.head,
        carp_graph_path=args.graph_path, carp_graph_samples_path=args.graph_samples_path, carp_h_cover=args.h_cover,
    )
    states, banks = [], {}
    for row in map(json.loads, args.trace.read_text(encoding="utf-8").splitlines()):
        scenario = scenarios[row["scenario_id"]]
        adapter.ensure_runtime_for_scenario(scenario)
        if scenario.domain not in banks:
            banks[scenario.domain] = bank_texts(adapter)
        messages = [Message(m["role"], m["text"]) for m in row["transcript"]]
        logged = (row.get("assistant_meta") or {}).get("nearest_distance") or []
        histories = [messages[:i] for i, m in enumerate(messages) if m.role == "assistant" and i > 0][: len(logged)]
        if len(histories) != len(logged):
            raise RuntimeError(f"{row['scenario_id']}: {len(histories)} histories vs {len(logged)} logged distances")
        for turn, (history, logged_distance) in enumerate(zip(histories, logged, strict=True)):
            feature = adapter._build_current_state_feature(scenario, history)
            mrn = adapter._rank_guidance(adapter._encode_current_state(feature))[0].distance
            cosine = adapter._rank_guidance_by_cosine(scenario, history)[0].distance
            text = [item.text for item in build_stream_items(scenario, history) if item.kind == "state"][-1]
            states.append({"scenario_id": row["scenario_id"], "turn": turn, "domain": scenario.domain, "text": text,
                           "bellman_logged": float(logged_distance), "bellman": float(mrn), "qwen_cosine": float(cosine)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"h_cover": args.h_cover, "trace": str(args.trace), "states": states, "banks": banks}),
                        encoding="utf-8")
    sizes = {domain: len(bank["texts"]) for domain, bank in banks.items()}
    print(f"{args.out}: {len(states)} states, bank sizes {sizes}")


if __name__ == "__main__":
    main()
