"""Overall dialogue quality (Ovr.): an LLM judge scores each finished transcript from 0 to 3.

The prompt is the DiffTOD-style evaluation prompt of the paper's appendix (helpfulness, appropriateness,
target achievement, coherency -> one overall score). Judgments are appended to <out>/judgments.jsonl as they
finish, so an interrupted run resumes; summary.json holds the per-run mean.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .dataset import Scenario, load_scenarios
from .parsing import TextGenerationClient

SCORE_RE = re.compile(r"\b([0-3])\b")


def build_quality_prompt(scenario: Scenario, transcript: list[dict[str, Any]]) -> str:
    profile = "\n".join(f"{key}: {value}" for key, value in scenario.user_profile.items()) or "(not provided)"
    history = "\n".join(
        f"{'system' if turn['role'] == 'assistant' else turn['role']}: {str(turn['text']).strip()}" for turn in transcript
    )
    return "\n\n".join(
        [
            "You are an expert at evaluating the quality of target-oriented dialogues. Below, you are provided with the "
            "following details to assess the quality of the dialogue between the system and the user:",
            "Target:",
            f"{scenario.target_action}, {scenario.target_item}",
            "User Profile:",
            profile,
            "Dialogue History:",
            history,
            "Please evaluate the dialogue based on the following criteria:",
            "Helpfulness: Does the system provide useful and relevant information to the user?",
            "Appropriateness: Are the system's responses aligned with the system's role, the dialogue context, and the "
            "user's profile?",
            "Target Achievement: How effectively does the system's dialogue strategy guide the conversation toward "
            "achieving the target?",
            "Coherency: Are the system's responses logically consistent with the prior dialogue?",
            "Provide an overall score between 0 and 3 based on these criteria. Please only give your score without any "
            "explanation.",
        ]
    )


def parse_score(text: str) -> int | None:
    match = SCORE_RE.search(str(text or ""))
    return int(match.group(1)) if match else None


def judge_one(client: TextGenerationClient, model: str | None, prompt: str) -> tuple[int | None, str]:
    raw = client.generate_text(prompt, model, temperature=0.0, max_output_tokens=16, thinking_level="none")
    score = parse_score(raw)
    if score is None:
        raw = client.generate_text(
            prompt + "\n\nReturn exactly one integer from 0 to 3.", model, temperature=0.0, max_output_tokens=16,
            thinking_level="none",
        )
        score = parse_score(raw)
    return score, raw


def score_runs(
    runs: dict[str, Path],
    dataset_path: Path,
    out_dir: Path,
    *,
    client: TextGenerationClient,
    model: str | None,
    dataset_kind: str = "auto",
    workers: int = 32,
) -> dict[str, Any]:
    """Score every transcript of each run (label -> results.jsonl) and write judgments.jsonl and summary.json."""
    scenarios = {s.id: s for s in load_scenarios(dataset_path, dataset_kind=dataset_kind)}
    out_dir.mkdir(parents=True, exist_ok=True)
    judgments_path = out_dir / "judgments.jsonl"
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if judgments_path.exists():
        for line in judgments_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row["score"] is not None and row.get("judge_model") == model:
                    done[(row["run"], row["scenario_id"])] = row
    results = {
        label: [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        for label, path in runs.items()
    }
    tasks = [(label, row) for label, rows in results.items() for row in rows if (label, row["scenario_id"]) not in done]
    with judgments_path.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(max(1, workers)) as pool:
        futures = {
            pool.submit(judge_one, client, model, build_quality_prompt(scenarios[row["scenario_id"]], row["transcript"])):
            (label, row)
            for label, row in tasks
        }
        for future in as_completed(futures):
            label, row = futures[future]
            score, raw = future.result()
            record = {"run": label, "scenario_id": row["scenario_id"], "success": bool(row["success"]),
                      "turns": row["turns"], "score": score, "raw": raw, "judge_model": model}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            done[(label, row["scenario_id"])] = record
    summary: dict[str, Any] = {"judge_model": model, "dataset_path": str(dataset_path), "runs": {}}
    for label, rows in results.items():
        scores = [done[(label, row["scenario_id"])]["score"] for row in rows]
        valid = [s for s in scores if s is not None]
        summary["runs"][label] = {
            "source": str(runs[label]),
            "num_dialogues": len(rows),
            "num_scored": len(valid),
            "ovr_mean": sum(valid) / len(valid) if valid else None,
            "score_counts": {str(k): Counter(valid)[k] for k in range(4)},
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
