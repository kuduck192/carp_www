# test200_assistant27b

> *_assistant27b rows: the assistant (incl. CARP-Full candidates and simulated assistant turns) runs on Qwen3.8-27B-FP8; user simulator, moderator and CARP-Full lookahead user turns stay on Qwen3.5-9B. All other rows (DiffTOD included) use Qwen3.5-9B for the assistant. Base CARP config (sim graph, H_cover 1.059). Single runs.

SR = success rate; AvgT = average turns (failures count as max turns).

## Overall

| Method | durecdial SR | durecdial AvgT | topdial SR | topdial AvgT |
|---|---|---|---|---|
| carp_full | 0.705 (141/200) | 5.330 | 0.565 (113/200) | 6.380 |
| carp_full_assistant27b | 0.810 (162/200) | 4.670 | 0.705 (141/200) | 5.460 |
| carp_r | 0.630 (126/200) | 5.650 | 0.385 (77/200) | 7.165 |
| carp_r_assistant27b | 0.735 (147/200) | 5.285 | 0.565 (113/200) | 6.035 |
| difftod | 0.725 (145/200) | 5.095 | 0.440 (88/200) | 6.825 |

## durecdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.625 (10/16), T=6.38 | 0.600 (51/85), T=6.12 | 0.775 (62/80), T=4.79 | 0.947 (18/19), T=3.21 | 0 | 0.596 | yes |
| carp_full_assistant27b | 0.688 (11/16), T=5.75 | 0.765 (65/85), T=5.41 | 0.863 (69/80), T=3.94 | 0.895 (17/19), T=3.53 | 0 | 0.548 | yes |
| carp_r | 0.562 (9/16), T=6.62 | 0.576 (49/85), T=5.86 | 0.613 (49/80), T=5.86 | 1.000 (19/19), T=3.00 | 0 | 0.648 | yes |
| carp_r_assistant27b | 0.625 (10/16), T=6.12 | 0.635 (54/85), T=6.18 | 0.838 (67/80), T=4.36 | 0.842 (16/19), T=4.47 | 0 | 0.649 | yes |
| difftod | 0.562 (9/16), T=7.00 | 0.694 (59/85), T=5.11 | 0.738 (59/80), T=5.15 | 0.947 (18/19), T=3.21 | 0 | - | yes |

## topdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.500 (5/10), T=7.20 | 0.424 (39/92), T=7.29 | 0.676 (50/74), T=5.92 | 0.792 (19/24), T=3.96 | 0 | 0.549 | yes |
| carp_full_assistant27b | 0.700 (7/10), T=6.60 | 0.565 (52/92), T=6.52 | 0.824 (61/74), T=4.73 | 0.875 (21/24), T=3.17 | 0 | 0.480 | yes |
| carp_r | 0.500 (5/10), T=7.00 | 0.272 (25/92), T=7.98 | 0.459 (34/74), T=6.76 | 0.542 (13/24), T=5.38 | 0 | 0.626 | yes |
| carp_r_assistant27b | 0.500 (5/10), T=6.90 | 0.446 (41/92), T=6.89 | 0.689 (51/74), T=5.31 | 0.667 (16/24), T=4.62 | 0 | 0.552 | yes |
| difftod | 0.200 (2/10), T=8.70 | 0.380 (35/92), T=7.20 | 0.514 (38/74), T=6.43 | 0.542 (13/24), T=5.83 | 0 | - | yes |

