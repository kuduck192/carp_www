"""Result tables (SR / AvgT with a per-domain breakdown) and the development-set choice of H_cover."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DOMAINS = ("food", "movie", "music", "poi")
_NAME_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NAME_STOPWORDS = {"the", "a", "an", "of", "and"}
EVAL_FILES = {
    "topdial": "data/eval/topdial_test200_seed2911.jsonl",
    "durecdial": "data/eval/durecdial_test200_seed2911.jsonl",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _name_key(text: Any) -> str:
    return " ".join(_NAME_TOKEN_RE.findall(str(text or "").lower()))


def target_named(result: dict[str, Any]) -> bool:
    """Whether the dialogue names the target: its full name without a parenthesized branch, the first two content
    words of a longer name, or a restaurant's brand word (6+ letters, e.g. "Zhongtian")."""
    core = _name_key(re.sub(r"\(.*?\)", " ", str(result.get("target_item") or "")))
    if not core:
        return False
    words = core.split()
    content = [word for word in words if word not in _NAME_STOPWORDS]
    keys = {core}
    if len(words) >= 3 and len(content) >= 2:
        keys.add(" ".join(content[:2]))
    if result.get("domain") == "poi" and len(words) >= 2 and len(words[0]) >= 6:
        keys.add(words[0])
    dialogue = " " + " ".join(_name_key(message.get("text")) for message in result.get("transcript") or []) + " "
    return any(f" {key} " in dialogue for key in keys)


def run_record(run_dir: Path) -> dict[str, Any]:
    """Summary of one run directory plus the turn-level OOD rate of planner runs and the target-named SR."""
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    results = read_jsonl(run_dir / "results.jsonl")
    has_transcripts = all("transcript" in result for result in results)
    named = sum(bool(result.get("success")) and target_named(result) for result in results)
    ood_turns = total_turns = 0
    for result in results:
        meta = result.get("assistant_meta") or {}
        flags = meta.get("is_ood") if isinstance(meta, dict) else None
        if isinstance(flags, list):
            ood_turns += sum(bool(flag) for flag in flags)
            total_turns += len(flags)
    config_path = run_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    return {
        "run_dir": str(run_dir),
        "summary": summary,
        "scenario_ids": sorted(str(result["scenario_id"]) for result in results),
        "ood_turn_rate": (ood_turns / total_turns) if total_turns else None,
        "dataset_file": Path(str(config.get("dataset_path") or "")).name or None,
        "num_named_success": named if results and has_transcripts else None,
    }


def collect_runs(runs_root: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """runs_root/<dataset>/<method>/summary.json -> {dataset: {method: record}}."""
    runs: dict[str, dict[str, dict[str, Any]]] = {}
    for summary_path in sorted(Path(runs_root).glob("*/*/summary.json")):
        method_dir = summary_path.parent
        runs.setdefault(method_dir.parent.name, {})[method_dir.name] = run_record(method_dir)
    return runs


def expected_ids(dataset: str, repo_root: Path, dataset_file: str | None = None) -> list[str] | None:
    """Scenario IDs of the committed eval file the run used (by name), else the dataset's test file."""
    relative = f"data/eval/{dataset_file}" if dataset_file else EVAL_FILES.get(dataset)
    if relative is None or not (repo_root / relative).exists():
        return None
    return sorted(str(row["id"]) for row in read_jsonl(repo_root / relative))


def _fmt_sr(block: dict[str, Any]) -> str:
    return f"{block['success_rate']:.3f} ({block['num_success']}/{block['num_scenarios']})"


def render_report(
    runs: dict[str, dict[str, dict[str, Any]]], *, repo_root: Path, title: str, note: str | None = None
) -> tuple[str, dict]:
    lines = [f"# {title}", ""]
    if note:
        lines += [f"> {note}", ""]
    lines += ["SR = success rate; AvgT = average turns (failures count as max turns).", ""]
    payload: dict[str, Any] = {}
    datasets = sorted(runs)
    methods = sorted({method for dataset in datasets for method in runs[dataset]})

    header = "| Method | " + " | ".join(f"{d} SR | {d} AvgT" for d in datasets) + " |"
    lines += ["## Overall", "", header, "|---|" + "---|---|" * len(datasets)]
    for method in methods:
        cells = []
        for dataset in datasets:
            record = runs[dataset].get(method)
            if record is None:
                cells += ["-", "-"]
                continue
            summary = record["summary"]
            cells += [_fmt_sr(summary), f"{summary['average_turns']:.3f}"]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    lines.append("")

    named_rows = []
    for method in methods:
        cells = []
        for dataset in datasets:
            record = runs[dataset].get(method)
            named = None if record is None else record.get("num_named_success")
            total = None if record is None else record["summary"]["num_scenarios"]
            cells.append("-" if named is None or not total else f"{named / total:.3f} ({named}/{total})")
        if any(cell != "-" for cell in cells):
            named_rows.append(f"| {method} | " + " | ".join(cells) + " |")
    if named_rows:
        lines += [
            "## SR with the target named",
            "",
            "The moderator also answers yes when the user agrees to some other item. This SR keeps only successes "
            "whose dialogue names the target (heuristic name match).",
            "",
            "| Method | " + " | ".join(datasets) + " |",
            "|---|" + "---|" * len(datasets),
            *named_rows,
            "",
        ]

    for dataset in datasets:
        lines += [f"## {dataset} by domain", ""]
        lines.append("| Method | " + " | ".join(DOMAINS) + " | errors | OOD turns | ids match |")
        lines.append("|---|" + "---|" * (len(DOMAINS) + 3))
        for method, record in sorted(runs[dataset].items()):
            summary = record["summary"]
            per_domain = summary.get("per_domain", {})
            cells = [
                f"{per_domain[d]['success_rate']:.3f} ({per_domain[d]['num_success']}/{per_domain[d]['num_scenarios']}), "
                f"T={per_domain[d]['average_turns']:.2f}"
                if d in per_domain
                else "-"
                for d in DOMAINS
            ]
            ood = record["ood_turn_rate"]
            ids = expected_ids(dataset, repo_root, record.get("dataset_file"))
            ids_match = None if ids is None else record["scenario_ids"] == ids
            cells += [
                str(summary.get("error_count", 0)),
                "-" if ood is None else f"{ood:.3f}",
                "-" if ids_match is None else ("yes" if ids_match else "NO"),
            ]
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
            named = record.get("num_named_success")
            payload.setdefault(dataset, {})[method] = {
                "success_rate": summary["success_rate"],
                "target_named_success_rate": None if named is None else named / summary["num_scenarios"],
                "average_turns": summary["average_turns"],
                "num_scenarios": summary["num_scenarios"],
                "error_count": summary.get("error_count", 0),
                "ood_turn_rate": ood,
                "ids_match": ids_match,
                "per_domain": per_domain,
                "run_dir": record["run_dir"],
            }
        lines.append("")
    return "\n".join(lines), payload


def select_h_cover(run_dirs: list[Path]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Best development SR; ties go to the lower turn-level OOD rate, then the smaller H_cover."""
    candidates = []
    for run_dir in run_dirs:
        record = run_record(run_dir)
        config = json.loads((Path(run_dir) / "config.json").read_text(encoding="utf-8"))
        if config.get("carp_h_cover") is None:
            raise ValueError(f"{run_dir} was not run with an explicit carp_h_cover")
        candidates.append(
            {
                "run_dir": str(run_dir),
                "h_cover": float(config["carp_h_cover"]),
                "success_rate": record["summary"]["success_rate"],
                "average_turns": record["summary"]["average_turns"],
                "error_count": record["summary"].get("error_count", 0),
                "ood_turn_rate": record["ood_turn_rate"] if record["ood_turn_rate"] is not None else 1.0,
            }
        )
    best = min(candidates, key=lambda c: (-c["success_rate"], c["ood_turn_rate"], c["h_cover"]))
    return best, candidates
