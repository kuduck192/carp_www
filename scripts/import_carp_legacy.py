"""Import a finished baseline run of the carp_legacy_v1 evaluator into this repository's run layout.

That evaluator (a colleague's runner) plays the same test scenarios with the same user simulator, moderator and
stopping rules as this harness, so its dialogues can be reported next to ours. It differs in that generation is not
batch-invariant, method-internal generation samples (temperature 0.7), and turn 1 is a shared opening. The import
keeps the dialogues as recorded and writes, per dataset:

    <out>/<dataset>/<label>/{results.jsonl, summary.json, summary.md, config.json}

    python scripts/import_carp_legacy.py --source RUN_ROOT/tepl_v2 --label tepl --out artifacts/runs/external/test200
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from carp.harness.runner import write_summary_files

DATASETS = {"TopDial": "topdial", "DuRecDial2.0": "durecdial"}
REPO = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_result(dialogue: dict) -> dict:
    """One dialogue.json -> one results.jsonl row of this harness (plan details kept in assistant_meta)."""
    plans = [turn.get("plan") or {} for turn in dialogue.get("turns_trace") or []]
    compute = [plan.get("compute") or {} for plan in plans]
    return {
        "scenario_id": dialogue["scenario_id"],
        "dataset_name": dialogue["dataset_name"],
        "domain": dialogue["domain"],
        "target_action": dialogue["target_action"],
        "target_item": dialogue["target_item"],
        "success": bool(dialogue["success"]),
        "turns": int(dialogue["turns"]),
        "min_success_turn": int(dialogue["min_success_turn"]),
        "stop_reason": dialogue["stop_reason"],
        "is_ood": False,
        "assistant_meta": {
            "strategy": [c.get("strategy") for c in compute],
            "generation_requests": [c.get("generation_requests") for c in compute],
            "search_simulations": [c.get("search_simulations") for c in compute],
        },
        "transcript": [{"role": m["role"], "text": m["text"]} for m in dialogue["transcript"]],
        "moderator_trace": dialogue.get("moderator_trace") or [],
        "error": dialogue.get("error"),
    }


def import_dataset(source: Path, dataset: str, label: str, out_root: Path) -> dict:
    name = DATASETS[dataset]
    report_path = source / dataset / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    dialogues = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((source / dataset / "dialogues").glob("*/dialogue.json"))]
    eval_path = REPO / "data" / "eval" / f"{name}_test200_seed2911.jsonl"
    eval_ids = [json.loads(line)["id"] for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if sorted(d["scenario_id"] for d in dialogues) != sorted(eval_ids):
        raise ValueError(f"{source}/{dataset}: dialogues do not cover {eval_path.name} exactly")
    order = {sid: i for i, sid in enumerate(eval_ids)}
    results = sorted((to_result(d) for d in dialogues), key=lambda r: order[r["scenario_id"]])

    out_dir = out_root / name / label
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    summary = write_summary_files(out_dir, results)
    theirs = report["summary"]
    agrees = (summary["num_success"], summary["average_turns"]) == (theirs["num_success"], theirs["average_turns"])
    runtime_path = source / "runtime" / f"{dataset}.json"
    config = {
        "imported_from": str(source / dataset),
        "imported_at": datetime.now(timezone.utc).isoformat(),
        "assistant_adapter": label,
        "method": report.get("method"),
        "protocol": report.get("mode"),
        "completed_at": report.get("completed_at"),
        "source_report_sha256": file_sha256(report_path),
        "source_summary_agrees": agrees,
        "evaluator_prompt_sha256": report.get("prompt_contract_sha256"),
        "assistant_decoding": (dialogues[0].get("contract") or {}).get("method_provenance", {}).get("assistant_decoding"),
        "runtime": json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else None,
        "dataset_path": str(eval_path.relative_to(REPO)),
        "selected_count": len(results),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"{dataset}: {len(results)} dialogues -> {out_dir}; SR {summary['success_rate']:.3f} AvgT {summary['average_turns']:.3f} "
          f"errors {summary['error_count']}; matches source report: {agrees}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True, help="<run root>/<method> of the carp_legacy_v1 evaluator.")
    parser.add_argument("--label", required=True, help="Method directory name for the imported runs.")
    parser.add_argument("--out", type=Path, required=True, help="Runs root; writes <out>/<dataset>/<label>/.")
    args = parser.parse_args()
    for dataset in DATASETS:
        if (args.source / dataset / "report.json").exists():
            import_dataset(args.source, dataset, args.label, args.out)


if __name__ == "__main__":
    main()
