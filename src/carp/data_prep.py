"""Build the fixed evaluation/dev scenario files and matching DiffTOD plan subsets.

Selection reproduces the legacy runner: shuffle the rows in file order with `random.Random(seed)` and keep
the first `sample_size`. Shuffling raw rows yields the same permutation as shuffling parsed scenarios.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

from .agents.difftod import load_generation_cache


def read_jsonl_lines(path: Path) -> list[tuple[str, dict[str, Any]]]:
    rows: list[tuple[str, dict[str, Any]]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                rows.append((stripped, json.loads(stripped)))
    return rows


def select_rows(rows: list[Any], *, seed: int, size: int) -> list[Any]:
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:size]


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def ids_digest(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest()


def subset_difftod_plans(plan_path: Path, scenario_ids: list[str]) -> list[str]:
    rows_by_id = load_generation_cache(plan_path)
    missing = [scenario_id for scenario_id in scenario_ids if scenario_id not in rows_by_id]
    if missing:
        raise ValueError(f"{len(missing)} scenarios have no DiffTOD plan in {plan_path}: {missing[:5]}")
    # `original_content` holds the ground-truth test dialogue; the adapter never reads it, so it is dropped.
    return [
        json.dumps(
            {key: value for key, value in rows_by_id[scenario_id].items() if key != "original_content"},
            ensure_ascii=False,
        )
        for scenario_id in scenario_ids
    ]


def prepare_eval_data(
    *,
    topdial_test_unseen: Path,
    topdial_dev: Path,
    topdial_train: Path,
    durecdial_test: Path,
    difftod_topdial: Path,
    difftod_durecdial: Path,
    output_dir: Path,
    sample_seed: int = 2911,
    sample_size: int = 200,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    suffix = f"{sample_size}_seed{sample_seed}"
    report: dict[str, Any] = {}

    for name, source in (("topdial_test", topdial_test_unseen), ("durecdial_test", durecdial_test)):
        selected = select_rows(read_jsonl_lines(source), seed=sample_seed, size=sample_size)
        write_lines(output_dir / "eval" / f"{name}{suffix}.jsonl", [line for line, _ in selected])
        ids = [str(row["id"]) for _, row in selected]
        report[name] = {"source": Path(source).name, "count": len(ids), "ids_sha256": ids_digest(ids)}

        plan_path = difftod_topdial if name == "topdial_test" else difftod_durecdial
        plans = subset_difftod_plans(plan_path, ids)
        dataset = name.split("_")[0]
        write_lines(output_dir / "difftod" / f"{dataset}_sedd_test{sample_size}.jsonl", plans)
        report[f"{dataset}_difftod"] = {"source": Path(plan_path).name, "count": len(plans)}

    # Dev scenarios whose target never appears in training, mirroring the unseen-target test split.
    train_targets = {str(row["target"][1]) for _, row in read_jsonl_lines(topdial_train)}
    dev_unseen = [(line, row) for line, row in read_jsonl_lines(topdial_dev) if str(row["target"][1]) not in train_targets]
    dev_selected = select_rows(dev_unseen, seed=sample_seed, size=sample_size)
    write_lines(output_dir / "eval" / f"topdial_dev{suffix}.jsonl", [line for line, _ in dev_selected])
    dev_ids = [str(row["id"]) for _, row in dev_selected]
    report["topdial_dev"] = {
        "source": Path(topdial_dev).name,
        "unseen_target_pool": len(dev_unseen),
        "count": len(dev_ids),
        "ids_sha256": ids_digest(dev_ids),
    }
    (output_dir / "eval" / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
