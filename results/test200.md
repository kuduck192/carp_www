# test200

SR = success rate; AvgT = average turns (failures count as max turns).

## Overall

| Method | durecdial SR | durecdial AvgT | topdial SR | topdial AvgT |
|---|---|---|---|---|
| carp_full | 0.705 (141/200) | 5.330 | 0.565 (113/200) | 6.380 |
| carp_r | 0.630 (126/200) | 5.650 | 0.385 (77/200) | 7.165 |
| difftod | 0.725 (145/200) | 5.095 | 0.440 (88/200) | 6.825 |

## durecdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.625 (10/16), T=6.38 | 0.600 (51/85), T=6.12 | 0.775 (62/80), T=4.79 | 0.947 (18/19), T=3.21 | 0 | 0.596 | yes |
| carp_r | 0.562 (9/16), T=6.62 | 0.576 (49/85), T=5.86 | 0.613 (49/80), T=5.86 | 1.000 (19/19), T=3.00 | 0 | 0.648 | yes |
| difftod | 0.562 (9/16), T=7.00 | 0.694 (59/85), T=5.11 | 0.738 (59/80), T=5.15 | 0.947 (18/19), T=3.21 | 0 | - | yes |

## topdial by domain

| Method | food | movie | music | poi | errors | OOD turns | ids match |
|---|---|---|---|---|---|---|---|
| carp_full | 0.500 (5/10), T=7.20 | 0.424 (39/92), T=7.29 | 0.676 (50/74), T=5.92 | 0.792 (19/24), T=3.96 | 0 | 0.549 | yes |
| carp_r | 0.500 (5/10), T=7.00 | 0.272 (25/92), T=7.98 | 0.459 (34/74), T=6.76 | 0.542 (13/24), T=5.38 | 0 | 0.626 | yes |
| difftod | 0.200 (2/10), T=8.70 | 0.380 (35/92), T=7.20 | 0.514 (38/74), T=6.43 | 0.542 (13/24), T=5.83 | 0 | - | yes |

