# CARP-R tuning on TopDial dev-200

All runs: CARP-R, shared H_cover = 1.0 x H_step (1.059) unless noted, one run each, 0 errors.

> Noise: an identical repeat of the baseline gives SR 0.495 vs 0.530, with 57 of 200 scenarios flipping
> and only 39/200 identical transcripts (vLLM is not deterministic under batching at temperature 0).
> Differences of a few points between single 200-dialogue runs are therefore not meaningful.

| Variant | SR | AvgT | guided turns | distinct nodes |
|---|---|---|---|---|
| baseline (min_path, default one-stage guidance, base graph) | 0.530 | 6.185 | 387/1037 | 262 |
| baseline, identical repeat | 0.495 | 6.470 | 428/1094 | 275 |
| annotation: legacy two-stage (node -> path) | 0.525 | 5.900 | 377/980 | 252 |
| selection: nearest | 0.490 | 6.510 | 443/1102 | 284 |
| selection: near_min_path (margin 0.25 H_step) | 0.505 | 6.585 | 454/1117 | 291 |
| diagnostic: nearest, always guided (H_cover inf) | 0.530 | 6.580 | 1116/1116 | 572 |
| annotation: advance style | 0.465 | 6.620 | 444/1124 | 289 |
| graph: radius 1.25 H_step | 0.470 | 6.665 | 275/1133 | 205 |
| graph: radius 2.0 H_step | 0.490 | 6.575 | 389/1115 | 159 |
| graph: edge quantile 0.75 | 0.500 | 6.480 | 302/1096 | 204 |
| reference: plain prompt (H_cover 0) | 0.475 | 6.505 | 0/1101 | - |
| reference: constant hint (min_path, H_cover inf) | 0.505 | 6.255 | 1051/1051 | - |
