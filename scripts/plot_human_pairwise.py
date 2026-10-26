"""Human pairwise evaluation on TopDial (paper appendix figure): 100% stacked CARP-win / tie / baseline-win bars.

The percentages are the blind pairwise study's (crs/emnlp26_crs/viz_human_codex.ipynb); tie = 100 - win - loss.

    python scripts/plot_human_pairwise.py --out ../www26_crs/figures/human_pairwise_topdial_main_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

# (baseline label, criterion, CARP win %, baseline win %)
STUDY = [
    ("T-EPL", "Persuasiveness", 61, 12),
    ("T-EPL", "Coherence", 53, 27),
    ("T-EPL", "Overall", 56, 11),
    ("DiffTOD", "Persuasiveness", 46, 19),
    ("DiffTOD", "Coherence", 36, 29),
    ("DiffTOD", "Overall", 48, 32),
]
# CARP's teal as in the other figures, a rust pole for the baseline, and a neutral gray tie (validated diverging pair).
WIN, TIE, LOSS = "#008c79", "#d5d9de", "#c0562b"
INK, MUTED, RULE = "#1f2328", "#4b5563", "#e5e7eb"
FONT_DIR = Path("/usr/share/fonts/opentype/linux-libertine")


def setup_fonts() -> None:
    for name in ("LinLibertine_R.otf", "LinLibertine_RB.otf", "LinLibertine_RZ.otf"):
        if (FONT_DIR / name).exists():
            font_manager.fontManager.addfont(str(FONT_DIR / name))
    plt.rcParams.update({"font.family": "Linux Libertine O", "pdf.fonttype": 42, "font.size": 8})


def draw(out: Path) -> None:
    setup_fonts()
    fig, ax = plt.subplots(figsize=(3.33, 2.2))
    groups = list(dict.fromkeys(baseline for baseline, *_ in STUDY))
    rows, headers, y = [], [], 0.0
    for baseline in reversed(groups):  # bottom-up, so the first group ends on top
        members = [row for row in STUDY if row[0] == baseline]
        for row in reversed(members):
            rows.append((y, row))
            y += 1.0
        headers.append((y - 0.38, baseline))
        y += 0.95
    height = 0.66
    for yi, (_, _, win, loss) in rows:
        tie = 100 - win - loss
        left = 0
        for value, color, text_color, weight in ((win, WIN, "white", "bold"), (tie, TIE, MUTED, "normal"),
                                                 (loss, LOSS, "white", "bold")):
            ax.barh(yi, value, left=left, height=height, color=color, edgecolor="white", linewidth=1.0, zorder=2)
            ax.text(left + value / 2, yi, f"{value}", ha="center", va="center", fontsize=7.6, color=text_color,
                    fontweight=weight, zorder=3)
            left += value
    ax.set_yticks([yi for yi, _ in rows], [criterion for _, (_, criterion, _, _) in rows])
    label_x = blended_transform_factory(fig.transFigure, ax.transData)
    for yh, baseline in headers:
        ax.text(0.015, yh, f"CARP vs. {baseline}", transform=label_x, ha="left", va="center", fontsize=8.4,
                fontweight="bold", color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, y - 0.95 + 0.3)
    ax.set_xticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
    ax.xaxis.grid(True, color=RULE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=3, labelsize=7.6, colors=INK)
    ax.tick_params(axis="x", colors=MUTED)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    handles = [Patch(facecolor=WIN, label="CARP wins"), Patch(facecolor=TIE, label="Tie"),
               Patch(facecolor=LOSS, label="Baseline wins")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7.8, handlelength=1.1,
               handleheight=0.9, columnspacing=1.2, bbox_to_anchor=(0.56, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="Output stem (.pdf and .png).")
    draw(parser.parse_args().out)


if __name__ == "__main__":
    main()
