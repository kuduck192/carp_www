# test200_replay_oracle

> ORACLE / TEST LEAKAGE: the *_oracle rows use graphs built from replays of these same test scenarios (DiffTOD, CARP-R, CARP-Full test runs; TopDial also dev-200 runs), including evaluator labels. Not comparable to DiffTOD; the clean results are in test200.md.

SR = success rate; AvgT = average turns (failures count as max turns).

## Overall

| Method | durecdial SR | durecdial AvgT | topdial SR | topdial AvgT |
|---|---|---|---|---|
| carp_full | 0.705 (141/200) | 5.330 | 0.565 (113/200) | 6.380 |
| carp_full_oracle | 0.695 (139/200) | 5.495 | 0.600 (120/200) | 6.335 |
| carp_r | 0.630 (126/200) | 5.650 | 0.385 (77/200) | 7.165 |
| carp_r_oracle | 0.580 (116/200) | 6.070 | 0.435 (87/200) | 6.920 |
| difftod | 0.725 (145/200) | 5.095 | 0.440 (88/200) | 6.825 |

## durecdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.625 (10/16), T=6.38 | 0.600 (51/85), T=6.12 | 0.775 (62/80), T=4.79 | 0.947 (18/19), T=3.21 | 0 | 0.596 | yes |
| carp_full_oracle | 0.625 (10/16), T=6.25 | 0.671 (57/85), T=5.82 | 0.700 (56/80), T=5.39 | 0.842 (16/19), T=3.84 | 0 | 0.694 | yes |
| carp_r | 0.562 (9/16), T=6.62 | 0.576 (49/85), T=5.86 | 0.613 (49/80), T=5.86 | 1.000 (19/19), T=3.00 | 0 | 0.648 | yes |
| carp_r_oracle | 0.750 (12/16), T=5.81 | 0.471 (40/85), T=6.72 | 0.588 (47/80), T=5.84 | 0.895 (17/19), T=4.37 | 0 | 0.688 | yes |
| difftod | 0.562 (9/16), T=7.00 | 0.694 (59/85), T=5.11 | 0.738 (59/80), T=5.15 | 0.947 (18/19), T=3.21 | 0 | - | yes |

## topdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.500 (5/10), T=7.20 | 0.424 (39/92), T=7.29 | 0.676 (50/74), T=5.92 | 0.792 (19/24), T=3.96 | 0 | 0.549 | yes |
| carp_full_oracle | 0.600 (6/10), T=5.50 | 0.467 (43/92), T=7.22 | 0.730 (54/74), T=5.74 | 0.708 (17/24), T=5.12 | 0 | 0.184 | yes |
| carp_r | 0.500 (5/10), T=7.00 | 0.272 (25/92), T=7.98 | 0.459 (34/74), T=6.76 | 0.542 (13/24), T=5.38 | 0 | 0.626 | yes |
| carp_r_oracle | 0.500 (5/10), T=6.60 | 0.261 (24/92), T=8.07 | 0.595 (44/74), T=6.14 | 0.583 (14/24), T=5.08 | 0 | 0.236 | yes |
| difftod | 0.200 (2/10), T=8.70 | 0.380 (35/92), T=7.20 | 0.514 (38/74), T=6.43 | 0.542 (13/24), T=5.83 | 0 | - | yes |

