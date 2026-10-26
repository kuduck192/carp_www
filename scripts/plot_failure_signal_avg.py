"""Failure-prediction figure averaged over datasets (paper Figure 4): one panel, one point per method.

Each method's point is its AUPRC averaged over the datasets, where on each dataset a representation uses its better
score (max retrieval distance or off-map count, as chosen by scripts/failure_signal.py). Diamonds are the mean over
methods and bars a 95% bootstrap CI over methods (5000 resamples, seed 2911).

    python scripts/plot_failure_signal_avg.py --result TOPDIAL.json --result DURECDIAL.json --out FIG
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from failure_signal import plot


def average(results: list[dict], *, seed: int = 2911, resamples: int = 5000) -> dict:
    methods = results[0]["methods"]
    if any(r["methods"] != methods for r in results):
        raise ValueError("the results do not cover the same methods")
    rng = np.random.default_rng(seed)
    out = {"methods": methods, "representations": {}}
    for key, first in results[0]["representations"].items():
        per = np.array([
            np.mean([r["representations"][key]["scores"][r["representations"][key]["best_score"]][m]["auprc"]
                     for r in results])
            for m in methods
        ])
        boot = per[rng.integers(0, len(per), size=(resamples, len(per)))].mean(axis=1)
        out["representations"][key] = {
            "label": first["label"], "best_score": "average", "mean_auprc": float(per.mean()),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "scores": {"average": {m: {"auprc": float(v)} for m, v in zip(methods, per, strict=True)}},
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--result", type=Path, action="append", required=True, help="failure_signal.json per dataset")
    parser.add_argument("--out", type=Path, required=True, help="Output stem (.pdf and .png).")
    args = parser.parse_args()
    result = average([json.loads(path.read_text(encoding="utf-8")) for path in args.result])
    plot(result, args.out)
    for rep in sorted(result["representations"].values(), key=lambda r: -r["mean_auprc"]):
        print(f"{rep['label']:13s} {rep['mean_auprc']:.3f} CI [{rep['ci95'][0]:.3f}, {rep['ci95'][1]:.3f}]")


if __name__ == "__main__":
    main()
