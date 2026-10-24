# test200_tune_human1000

> TUNED ON TEST (at the author's request): *_human1000 rows build the domain graphs from sim0 + up to 1000 human TopDial dialogues per domain (food: all 833); head, rules and H_cover unchanged. Single runs; run-to-run noise is about 3.5 SR points.

SR = success rate; AvgT = average turns (failures count as max turns).

## Overall

| Method | durecdial SR | durecdial AvgT | topdial SR | topdial AvgT |
|---|---|---|---|---|
| carp_full | 0.705 (141/200) | 5.330 | 0.565 (113/200) | 6.380 |
| carp_full_human1000 | 0.680 (136/200) | 5.510 | 0.525 (105/200) | 6.615 |
| carp_r | 0.630 (126/200) | 5.650 | 0.385 (77/200) | 7.165 |
| carp_r_human1000 | 0.605 (121/200) | 5.870 | 0.430 (86/200) | 6.895 |
| difftod | 0.725 (145/200) | 5.095 | 0.440 (88/200) | 6.825 |

## durecdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.625 (10/16), T=6.38 | 0.600 (51/85), T=6.12 | 0.775 (62/80), T=4.79 | 0.947 (18/19), T=3.21 | 0 | 0.596 | yes |
| carp_full_human1000 | 0.812 (13/16), T=5.06 | 0.576 (49/85), T=6.21 | 0.700 (56/80), T=5.46 | 0.947 (18/19), T=2.95 | 0 | 0.522 | yes |
| carp_r | 0.562 (9/16), T=6.62 | 0.576 (49/85), T=5.86 | 0.613 (49/80), T=5.86 | 1.000 (19/19), T=3.00 | 0 | 0.648 | yes |
| carp_r_human1000 | 0.438 (7/16), T=7.19 | 0.541 (46/85), T=6.33 | 0.613 (49/80), T=5.91 | 1.000 (19/19), T=2.53 | 0 | 0.588 | yes |
| difftod | 0.562 (9/16), T=7.00 | 0.694 (59/85), T=5.11 | 0.738 (59/80), T=5.15 | 0.947 (18/19), T=3.21 | 0 | - | yes |

## topdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.500 (5/10), T=7.20 | 0.424 (39/92), T=7.29 | 0.676 (50/74), T=5.92 | 0.792 (19/24), T=3.96 | 0 | 0.549 | yes |
| carp_full_human1000 | 0.100 (1/10), T=9.40 | 0.413 (38/92), T=7.25 | 0.662 (49/74), T=6.19 | 0.708 (17/24), T=4.33 | 0 | 0.443 | yes |
| carp_r | 0.500 (5/10), T=7.00 | 0.272 (25/92), T=7.98 | 0.459 (34/74), T=6.76 | 0.542 (13/24), T=5.38 | 0 | 0.626 | yes |
| carp_r_human1000 | 0.400 (4/10), T=7.50 | 0.348 (32/92), T=7.47 | 0.459 (34/74), T=6.84 | 0.667 (16/24), T=4.62 | 0 | 0.503 | yes |
| difftod | 0.200 (2/10), T=8.70 | 0.380 (35/92), T=7.20 | 0.514 (38/74), T=6.43 | 0.542 (13/24), T=5.83 | 0 | - | yes |

