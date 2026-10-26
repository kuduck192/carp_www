"""Paper Table 1 on the batch-invariant test-200 runs: bootstrap SR / AvgT / Ovr. and paired comparisons.

- SR / AvgT / Ovr.: means over 1000 bootstrap resamples of the 200 scenarios, drawn once with
  numpy.random.default_rng(2911) over the scenario ids in sorted order and shared by every method.
- Ovr.: the judge scores of `carp quality` (artifacts/quality/bic_test200/<dataset>/judgments.jsonl).
- Paired comparison with the reference row (--reference, default Qwen3.5): scenarios won only by the method vs only
  by the reference, with an exact two-sided sign-test p-value.
- --quality: the rows of the Ovr. table (results/test200_bic_quality.md): mean, bootstrap mean ± std, the 2.5-97.5
  percentile interval of the bootstrap means, and the mean on successful and on failed dialogues.

    python scripts/paper_tables.py [--rows qwen35,difftod,...] [--reference qwen35] [--quality] [--json OUT.json]
Table 1's Qwen3.5 row is the colleague's carp_legacy_v1 direct-LLM run (qwen35): shared opening, temperature 0.7,
not batch-invariant. qwen35_bic is the same baseline in this harness. Table 1's SCOPE row is scope_v2 (SCOPE with candidates from CARP's unguided prompt). Rows outside Table 1, for the
analysis in results/test200_bic_baselines.md: qwen35_bic, scope (SCOPE with the harness prompt) and carp_prompt (CARP's
unguided prompt, no planning).
"""

from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "artifacts" / "runs" / "bic"
QUALITY = REPO / "artifacts" / "quality" / "bic_test200"
DATASETS = {"topdial": "TopDial", "durecdial": "DuRecDial"}
SEED, RESAMPLES = 2911, 1000
# key: (table label, run directory under artifacts/runs/bic with {dataset}, judge label)
ROWS = {
    # Table 1's Qwen3.5 row: the colleague's carp_legacy_v1 direct-LLM records (imported by scripts/import_carp_legacy.py).
    "qwen35": ("Qwen3.5 (direct LLM)", "../external/test200/{dataset}/direct_llm", "Qwen3.5-direct-legacy"),
    # The same baseline run in this harness (`--assistant-adapter llm`, batch-invariant, greedy); outside Table 1.
    "qwen35_bic": ("Qwen3.5 (direct LLM, this harness)", "table1/{dataset}/qwen35_direct", "Qwen3.5-direct"),
    "difftod": ("DiffTOD", "test200/{dataset}/difftod", "DiffTOD"),
    "procot": ("ProCoT", "table1/{dataset}/procot", "ProCoT"),
    "enpl": ("EnPL", "table1/{dataset}/enpl", "EnPL"),
    "scope": ("SCOPE", "table1/{dataset}/scope", "SCOPE"),
    "dpdp": ("DPDP", "table1/{dataset}/dpdp", "DPDP"),
    "carp_r": ("CARP-R", "test200/{dataset}/carp_r_V1", "CARP-R"),
    "carp": ("CARP", "test200/{dataset}/carp_full_V1", "CARP"),
    "carp_prompt": ("CARP prompt, no planning", "table2/{dataset}/no_rollouts", "Qwen3.5"),
    "scope_v2": ("SCOPE-V2", "analysis/{dataset}/scope_v2", "SCOPE-V2"),
}
DEFAULT_ROWS = ("qwen35", "difftod", "procot", "enpl", "scope_v2", "dpdp", "carp_r", "carp")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sign_test_p(wins: int, losses: int) -> float:
    n, k = wins + losses, min(wins, losses)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0


def load_judgments(dataset: str) -> dict[str, dict[str, int]]:
    path = QUALITY / dataset / "judgments.jsonl"
    scores: dict[str, dict[str, int]] = {}
    for row in read_jsonl(path) if path.exists() else []:
        if row["score"] is not None:
            scores.setdefault(row["run"], {})[row["scenario_id"]] = row["score"]
    return scores


def dataset_table(dataset: str, keys: list[str], reference: str = "qwen35") -> dict[str, dict]:
    judgments = load_judgments(dataset)
    runs = {key: {r["scenario_id"]: r for r in read_jsonl(RUNS / ROWS[key][1].format(dataset=dataset) / "results.jsonl")}
            for key in keys}
    ids = sorted(runs[keys[0]])
    for key, rows in runs.items():
        if sorted(rows) != ids:
            raise ValueError(f"{dataset}/{key}: scenario ids differ from {keys[0]}")
        errors = [sid for sid, r in rows.items() if str(r.get("stop_reason", "")).endswith("_error")]
        if errors:
            raise ValueError(f"{dataset}/{key}: {len(errors)} dialogues ended in an error")
    index = np.random.default_rng(SEED).integers(0, len(ids), size=(RESAMPLES, len(ids)))
    table = {}
    for key in keys:
        success = np.array([float(runs[key][sid]["success"]) for sid in ids])
        turns = np.array([float(runs[key][sid]["turns"]) for sid in ids])
        scores = judgments.get(ROWS[key][2], {})
        ovr = np.array([scores[sid] for sid in ids], dtype=float) if all(sid in scores for sid in ids) else None
        entry = {
            "sr": float(success[index].mean(axis=1).mean()),
            "avg_turns": float(turns[index].mean(axis=1).mean()),
            "ovr": None if ovr is None else float(ovr[index].mean(axis=1).mean()),
            "raw_sr": float(success.mean()),
            "raw_avg_turns": float(turns.mean()),
        }
        if ovr is not None:
            means, won = ovr[index].mean(axis=1), success.astype(bool)
            entry["quality"] = {
                "mean": float(ovr.mean()),
                "bootstrap_std": float(means.std()),
                "ci95": [float(x) for x in np.percentile(means, [2.5, 97.5])],
                "on_success": [float(ovr[won].mean()), int(won.sum())],
                "on_failure": [float(ovr[~won].mean()), int((~won).sum())],
            }
        if key != reference and reference in runs:
            wins = sum(runs[key][sid]["success"] and not runs[reference][sid]["success"] for sid in ids)
            losses = sum(runs[reference][sid]["success"] and not runs[key][sid]["success"] for sid in ids)
            entry["paired"] = {"wins": int(wins), "losses": int(losses), "p": sign_test_p(wins, losses)}
        table[key] = entry
    return table


def fmt_paired(paired: dict) -> str:
    text = f"{paired['wins']}–{paired['losses']}"
    if paired["p"] < 0.001:
        return text + " (p<0.001)"
    return text + (f" (p={paired['p']:.3f})" if paired["p"] < 0.05 else "")


def render(tables: dict[str, dict[str, dict]], keys: list[str], reference: str = "qwen35") -> str:
    header = "| Method | " + " | ".join(f"{name} SR | {name} AvgT | {name} Ovr." for name in DATASETS.values()) + " |"
    lines = ["## Table 1", "", header, "|---|" + "---|---|---|" * len(DATASETS)]
    for key in keys:
        cells = []
        for dataset in DATASETS:
            entry = tables[dataset][key]
            ovr = "-" if entry["ovr"] is None else f"{entry['ovr']:.2f}"
            cells += [f"{entry['sr']:.3f}", f"{entry['avg_turns']:.2f}", ovr]
        lines.append(f"| {ROWS[key][0]} | " + " | ".join(cells) + " |")
    name = "Qwen3.5" if reference == "qwen35" else ROWS[reference][0]
    lines += ["", f"Paired comparison with {name} (scenarios won only by the method vs only by {name}):", "",
              "| Method | " + " | ".join(DATASETS.values()) + " |", "|---|" + "---|" * len(DATASETS)]
    for key in reversed(keys):
        if key == reference:
            continue
        lines.append(f"| {ROWS[key][0]} | " + " | ".join(fmt_paired(tables[d][key]["paired"]) for d in DATASETS) + " |")
    return "\n".join(lines) + "\n"


def render_quality(tables: dict[str, dict[str, dict]], keys: list[str]) -> str:
    lines = ["| Dataset | Method | Ovr. mean | Bootstrap mean ± std | 95% CI | Ovr. on successes | Ovr. on failures |",
             "|---|---|---|---|---|---|---|"]
    for dataset, name in (("topdial", "TopDial"), ("durecdial", "DuRecDial2.0")):
        for key in keys:
            entry = tables[dataset][key]
            q = entry.get("quality")
            if q is None:
                continue
            lines.append(
                f"| {name} | {ROWS[key][0]} | {q['mean']:.3f} | {entry['ovr']:.3f} ± {q['bootstrap_std']:.3f} | "
                f"[{q['ci95'][0]:.2f}, {q['ci95'][1]:.2f}] | {q['on_success'][0]:.2f} (n={q['on_success'][1]}) | "
                f"{q['on_failure'][0]:.2f} (n={q['on_failure'][1]}) |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rows", default=",".join(DEFAULT_ROWS), help=f"comma-separated, from {', '.join(ROWS)}")
    parser.add_argument("--reference", default="qwen35", choices=sorted(ROWS), help="row of the paired comparisons")
    parser.add_argument("--quality", action="store_true", help="also print the rows of the Ovr. table")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    keys = [key.strip() for key in args.rows.split(",") if key.strip()]
    if args.reference not in keys:
        keys.insert(0, args.reference)
    tables = {dataset: dataset_table(dataset, keys, args.reference) for dataset in DATASETS}
    print(render(tables, keys, args.reference), end="")
    if args.quality:
        print("\n" + render_quality(tables, keys), end="")
    if args.json is not None:
        args.json.write_text(json.dumps(tables, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
