"""Failure-prediction figure: AUPRC of each retrieval representation on TopDial and DuRecDial, side by side.

Reads the results of scripts/failure_signal.py (results/failure_signal_bic_test200_<dataset>.json) and draws one
panel per dataset in the style of failure_signal.plot. The rows are shared: CARP Bellman first, then the other
representations by their mean AUPRC averaged over the two datasets.

    python scripts/plot_failure_signal.py --out FIG [--topdial JSON] [--durecdial JSON]

FIG is an output stem (writes .pdf and .png).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from failure_signal import PLOT_FONT, draw_panel, legend_handles, representation_order  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DATASETS = {"topdial": "TopDial", "durecdial": "DuRecDial2.0"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for key in DATASETS:
        parser.add_argument(f"--{key}", type=Path, default=REPO / "results" / f"failure_signal_bic_test200_{key}.json")
    parser.add_argument("--out", type=Path, required=True, help="Output stem (.pdf and .png).")
    args = parser.parse_args()
    results = {key: json.loads(getattr(args, key).read_text(encoding="utf-8")) for key in DATASETS}
    order = representation_order(list(results.values()))
    plt.rcParams.update(PLOT_FONT)
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(6.8, 2.3), sharey=True)
    for ax, (key, title) in zip(axes, DATASETS.items(), strict=True):
        draw_panel(ax, results[key], order)
        ax.set_title(f"{title} ({results[key]['num_states']} states, {len(results[key]['methods'])} methods)",
                     fontsize=9, pad=4)
    fig.legend(handles=legend_handles(), loc="upper center", ncol=3, frameon=False, fontsize=8, handletextpad=0.3,
               columnspacing=1.2, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out.with_suffix(".pdf"))
    fig.savefig(args.out.with_suffix(".png"), dpi=300)
    for key, result in results.items():
        print(key, {k: round(v["mean_auprc"], 3) for k, v in result["representations"].items()})


if __name__ == "__main__":
    main()
