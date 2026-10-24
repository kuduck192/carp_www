# test200_bic

> All roles (assistant, user simulator, moderator, lookahead) on one batch-invariant Qwen3.5-9B server (vLLM 0.30 + PR #60033, 32768 batched tokens, 256 seqs), so every run is reproducible; numbers are not comparable to the stock-server runs in test200.md. Prompt versions were picked on dev-200 before these runs (results/dev200_prompt_versions.md): V0 legacy, V1 = --carp-opening open (the single configuration for both datasets), V8 = V1 + --carp-base-prompt staged (the DuRecDial pick).

SR = success rate; AvgT = average turns (failures count as max turns).

## Overall

| Method | durecdial SR | durecdial AvgT | topdial SR | topdial AvgT |
|---|---|---|---|---|
| carp_full_V0 | 0.670 (134/200) | 5.415 | 0.525 (105/200) | 6.510 |
| carp_full_V1 | 0.765 (153/200) | 4.780 | 0.570 (114/200) | 6.495 |
| carp_full_V8 | 0.775 (155/200) | 4.585 | - | - |
| carp_r_V0 | 0.545 (109/200) | 6.205 | 0.435 (87/200) | 6.905 |
| carp_r_V1 | 0.710 (142/200) | 4.860 | 0.465 (93/200) | 6.855 |
| carp_r_V8 | 0.785 (157/200) | 4.465 | 0.455 (91/200) | 6.985 |
| difftod | 0.655 (131/200) | 5.330 | 0.480 (96/200) | 6.625 |

## SR with the target named

The moderator also answers yes when the user agrees to some other item. This SR keeps only successes whose dialogue names the target (heuristic name match).

| Method | durecdial | topdial |
|---|---|---|
| carp_full_V0 | 0.635 (127/200) | 0.430 (86/200) |
| carp_full_V1 | 0.755 (151/200) | 0.525 (105/200) |
| carp_full_V8 | 0.725 (145/200) | - |
| carp_r_V0 | 0.500 (100/200) | 0.340 (68/200) |
| carp_r_V1 | 0.700 (140/200) | 0.420 (84/200) |
| carp_r_V8 | 0.730 (146/200) | 0.410 (82/200) |
| difftod | 0.630 (126/200) | 0.380 (76/200) |

## durecdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full_V0 | 0.625 (10/16), T=6.31 | 0.541 (46/85), T=6.12 | 0.738 (59/80), T=5.10 | 1.000 (19/19), T=2.84 | 0 | 0.601 | yes |
| carp_full_V1 | 0.500 (8/16), T=6.69 | 0.729 (62/85), T=4.88 | 0.812 (65/80), T=4.59 | 0.947 (18/19), T=3.53 | 0 | 0.585 | yes |
| carp_full_V8 | 0.625 (10/16), T=5.94 | 0.682 (58/85), T=5.18 | 0.863 (69/80), T=3.99 | 0.947 (18/19), T=3.32 | 0 | 0.579 | yes |
| carp_r_V0 | 0.438 (7/16), T=7.19 | 0.494 (42/85), T=6.55 | 0.537 (43/80), T=6.30 | 0.895 (17/19), T=3.42 | 0 | 0.716 | yes |
| carp_r_V1 | 0.375 (6/16), T=7.62 | 0.671 (57/85), T=4.91 | 0.762 (61/80), T=4.61 | 0.947 (18/19), T=3.37 | 0 | 0.649 | yes |
| carp_r_V8 | 0.812 (13/16), T=5.94 | 0.718 (61/85), T=4.66 | 0.800 (64/80), T=4.31 | 1.000 (19/19), T=3.00 | 0 | 0.618 | yes |
| difftod | 0.375 (6/16), T=8.06 | 0.671 (57/85), T=5.05 | 0.650 (52/80), T=5.39 | 0.842 (16/19), T=4.05 | 0 | - | yes |

## topdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full_V0 | 0.500 (5/10), T=7.00 | 0.370 (34/92), T=7.52 | 0.662 (49/74), T=5.80 | 0.708 (17/24), T=4.62 | 0 | 0.540 | yes |
| carp_full_V1 | 0.500 (5/10), T=7.30 | 0.478 (44/92), T=6.96 | 0.649 (48/74), T=6.34 | 0.708 (17/24), T=4.88 | 0 | 0.534 | yes |
| carp_r_V0 | 0.500 (5/10), T=6.60 | 0.315 (29/92), T=7.63 | 0.500 (37/74), T=6.73 | 0.667 (16/24), T=4.79 | 0 | 0.638 | yes |
| carp_r_V1 | 0.600 (6/10), T=7.50 | 0.391 (36/92), T=7.29 | 0.486 (36/74), T=6.73 | 0.625 (15/24), T=5.29 | 0 | 0.666 | yes |
| carp_r_V8 | 0.300 (3/10), T=8.70 | 0.446 (41/92), T=7.01 | 0.405 (30/74), T=7.32 | 0.708 (17/24), T=5.12 | 0 | 0.637 | yes |
| difftod | 0.400 (4/10), T=7.80 | 0.424 (39/92), T=6.84 | 0.486 (36/74), T=6.86 | 0.708 (17/24), T=4.58 | 0 | - | yes |

