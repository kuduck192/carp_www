"""Coverage-analysis figure: SR and AvgT on covered vs off-map dialogues, in the paper's figure style.

The split comes from one CARP-R run. A scenario is off-map when any of its turns crossed H_cover and covered
otherwise, including dialogues that ended at the greeting. Every method is scored on that same split.

    python scripts/plot_coverage.py --runs-root RUNS --split carp_r_V1 \
        --method difftod=DiffTOD --method "carp_r_V1=CARP-R V1" --method "carp_full_V1=CARP V1" --out FIG

RUNS holds <dataset>/<method>/results.jsonl; FIG is an output stem (writes .pdf and .png).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

DATASETS = {"topdial": "TopDial", "durecdial": "DuRecDial2.0"}
# Colors of the existing paper figure: solid = covered, light tint + hatch = off-map.
ROLE_COLORS = {"baseline": ("#666a76", "#bfc0c5"), "carp_r": ("#d89000", "#efd094"), "carp": ("#008c79", "#94cfc7")}
WORSE, BETTER = "#b03a2e", "#008c79"
SHADE, GRID, MUTED = "#f4f4f4", "#dcdcdc", "#555555"
FONT_DIR = Path("/usr/share/fonts/opentype/linux-libertine")


def setup_fonts() -> None:
    for name in ("LinLibertine_R.otf", "LinLibertine_RI.otf", "LinLibertine_RZ.otf", "LinLibertine_RB.otf"):
        if (FONT_DIR / name).exists():
            font_manager.fontManager.addfont(str(FONT_DIR / name))
    plt.rcParams.update({
        "font.family": "Linux Libertine O", "pdf.fonttype": 42, "font.size": 8.5, "axes.titlesize": 11,
        "axes.labelsize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8, "legend.fontsize": 8.5,
        "hatch.linewidth": 0.5,
    })


def role(method: str) -> str:
    if method.startswith("carp_full"):
        return "carp"
    return "carp_r" if method.startswith("carp_r") else "baseline"


def load(path: Path) -> dict[str, dict]:
    return {row["scenario_id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if row}


def split_ids(rows: dict[str, dict]) -> tuple[list[str], list[str]]:
    off = sorted(sid for sid, row in rows.items() if any((row.get("assistant_meta") or {}).get("is_ood") or []))
    return sorted(set(rows) - set(off)), off


def scores(rows: dict[str, dict], ids: list[str]) -> tuple[float, float]:
    return (sum(bool(rows[i]["success"]) for i in ids) / len(ids), sum(rows[i]["turns"] for i in ids) / len(ids))


def draw(runs_root: Path, split: str, methods: list[tuple[str, str]], out: Path) -> dict:
    setup_fonts()
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(6.81, 4.4), sharex=True)
    summary: dict = {}
    width, gap = 0.3, 0.04
    xs = list(range(len(methods)))
    # Many methods leave no room for a value on every bar: show only the Δ labels and slant the method names.
    crowded = len(methods) > 4
    first_carp = next((i for i, (key, _) in enumerate(methods) if role(key) != "baseline"), None)
    for col, (dataset, title) in enumerate(DATASETS.items()):
        covered, off_map = split_ids(load(runs_root / dataset / split / "results.jsonl"))
        summary[dataset] = {"covered": len(covered), "off_map": len(off_map)}
        # Headroom above the tallest bar holds its value label and the Δ label.
        for row, (metric, ylabel, ymax) in enumerate((("SR", "Success Rate ↑", 1.24), ("AvgT", "Avg. Turns ↓", 11.6))):
            ax = axes[row][col]
            if first_carp is not None:
                ax.axvspan(first_carp - 0.5, len(methods) - 0.4, color=SHADE, zorder=0, lw=0)
                ax.axvline(first_carp - 0.5, color="#8a8a8a", ls=(0, (2, 2)), lw=0.8, zorder=1)
            for x, (key, _) in zip(xs, methods, strict=True):
                rows = load(runs_root / dataset / key / "results.jsonl")
                (sr_c, t_c), (sr_o, t_o) = scores(rows, covered), scores(rows, off_map)
                summary[dataset].setdefault(key, {}).update(
                    {"covered_sr": sr_c, "covered_avgt": t_c, "off_map_sr": sr_o, "off_map_avgt": t_o})
                c_val, o_val = (sr_c, sr_o) if metric == "SR" else (t_c, t_o)
                solid, tint = ROLE_COLORS[role(key)]
                left, right = x - width / 2 - gap / 2, x + width / 2 + gap / 2
                ax.bar(left, c_val, width, color=solid, edgecolor=solid, lw=0.6, zorder=3)
                ax.bar(right, o_val, width, color=tint, edgecolor=solid, hatch="//", lw=0.6, zorder=3)
                fmt = "{:.2f}" if metric == "SR" else "{:.1f}"
                for bx, val in () if crowded else ((left, c_val), (right, o_val)):
                    ax.text(bx, val + ymax * 0.012, fmt.format(val), ha="center", va="bottom", fontsize=6.8,
                            color=MUTED, zorder=4)
                if role(key) != "baseline":
                    delta = o_val - c_val
                    worse = delta < 0 if metric == "SR" else delta > 0
                    sign = "+" if delta >= 0 else "−"
                    ax.text(x, max(c_val, o_val) + ymax * (0.02 if crowded else 0.065), f"Δ{sign}{abs(delta):.2f}",
                            ha="center", va="bottom", fontsize=6.4 if crowded else 8.5,
                            color=WORSE if worse else BETTER, zorder=4)
            ax.set_ylim(0, ymax)
            ax.set_xlim(-0.6, len(methods) - 0.4)
            ax.yaxis.grid(True, color=GRID, lw=0.7, zorder=0)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(axis="x", length=0)
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 0:
                ax.set_title(title, fontweight="semibold", pad=14)
                ax.text(0.5, 1.015, f"covered {len(covered)} · off-map {len(off_map)} dialogues",
                        transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color=MUTED)
            ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0] if metric == "SR" else [0, 2, 4, 6, 8, 10])
        if crowded:
            axes[1][col].set_xticks(xs, [label for _, label in methods], rotation=30, ha="right",
                                    rotation_mode="anchor")
        else:
            axes[1][col].set_xticks(xs, [label.replace(" ", "\n", 1) for _, label in methods], rotation=0)
    handles = [
        Patch(facecolor=ROLE_COLORS["baseline"][0], label="Covered"),
        Patch(facecolor=ROLE_COLORS["baseline"][1], edgecolor=ROLE_COLORS["baseline"][0], hatch="//", label="Off-map"),
        Patch(facecolor=ROLE_COLORS["baseline"][0], label="Baseline"),
        Patch(facecolor=ROLE_COLORS["carp_r"][0], label="CARP-R (retrieval only)"),
        Patch(facecolor=ROLE_COLORS["carp"][0], label="CARP"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=True, fancybox=True, edgecolor="#cccccc",
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2)
    fig.text(0.5, 0.012, "Δ labels show off-map − covered for the two CARP variants; red indicates degradation, "
             "teal indicates improvement.", ha="center", va="bottom", fontsize=8.5, style="italic", color="#444444")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93), h_pad=1.2, w_pad=2.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--split", required=True, help="Method directory whose dialogues define the split.")
    parser.add_argument("--method", action="append", required=True, help="<method dir>=<label>, in plot order.")
    parser.add_argument("--out", type=Path, required=True, help="Output stem (.pdf and .png).")
    args = parser.parse_args()
    methods = [tuple(item.split("=", 1)) for item in args.method]
    print(json.dumps(draw(args.runs_root, args.split, methods, args.out), indent=2))


if __name__ == "__main__":
    main()
