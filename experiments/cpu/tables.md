## Task performance (test rows; mean ± std over seeds)

**Condition: none**

| method | ECE | NLL | AUROC | hazard F1 | stale AUROC (C2) |
|---|---|---|---|---|---|
| map_only | 0.075 ± 0.001 | 0.347 ± 0.001 | 0.559 ± 0.007 | 0.318 ± 0.030 | - |
| camera | 0.110 ± 0.002 | 0.854 ± 0.005 | 0.601 ± 0.010 | 0.106 ± 0.007 | - |
| lidar | 0.040 ± 0.003 | 0.368 ± 0.002 | 0.632 ± 0.006 | 0.083 ± 0.007 | - |
| early | 0.100 ± 0.001 | 0.791 ± 0.015 | 0.680 ± 0.010 | 0.194 ± 0.017 | - |
| late | 0.090 ± 0.002 | 0.640 ± 0.020 | 0.653 ± 0.007 | 0.145 ± 0.011 | - |
| attention | 0.118 ± 0.007 | 1.119 ± 0.042 | 0.630 ± 0.013 | 0.181 ± 0.023 | - |
| tmc | 0.084 ± 0.001 | 0.449 ± 0.003 | 0.691 ± 0.001 | 0.070 ± 0.005 | - |

**Condition: map_flip**

| method | ECE | NLL | AUROC | hazard F1 | stale AUROC (C2) |
|---|---|---|---|---|---|
| map_only | 0.065 ± 0.001 | 0.413 ± 0.001 | 0.402 ± 0.001 | 0.000 ± 0.000 | - |
| camera | 0.110 ± 0.002 | 0.854 ± 0.005 | 0.601 ± 0.010 | 0.106 ± 0.007 | - |
| lidar | 0.040 ± 0.003 | 0.368 ± 0.002 | 0.632 ± 0.006 | 0.083 ± 0.007 | - |
| early | 0.108 ± 0.001 | 0.889 ± 0.015 | 0.630 ± 0.011 | 0.117 ± 0.012 | - |
| late | 0.097 ± 0.002 | 0.701 ± 0.020 | 0.613 ± 0.006 | 0.081 ± 0.009 | - |
| attention | 0.124 ± 0.007 | 1.193 ± 0.037 | 0.600 ± 0.012 | 0.118 ± 0.016 | - |
| tmc | 0.088 ± 0.001 | 0.499 ± 0.004 | 0.627 ± 0.002 | 0.030 ± 0.005 | 0.573 ± 0.005 |

## Policy behaviour (test edges; mean ± std over seeds)

**Condition: none**

| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | act rate | frames used | decision range m | failure detection | flagged by C2 | I1 violations |
|---|---|---|---|---|---|---|---|---|---|---|
| b0_map | 0.683 ± 0.000 | 215/315 [0.629, 0.731] | 0.022 ± 0.000 | 0.000 ± 0.000 | 0.935 ± 0.000 | - | - | - | - | 0 ± 0 |
| b2_veto | 0.143 ± 0.022 | 45/315 [0.109, 0.186] | 0.573 ± 0.022 | 0.156 ± 0.003 | 0.386 ± 0.021 | 9.31 ± 0.32 | 7.5 ± 0.7 | - | - | 0 ± 0 |
| b3_tmc | 0.044 ± 0.012 | 14/315 [0.027, 0.073] | 0.700 ± 0.022 | 0.573 ± 0.025 | 0.263 ± 0.020 | 18.49 ± 0.39 | 5.0 ± 0.8 | - | - | 0 ± 0 |

**Condition: map_flip**

| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | act rate | frames used | decision range m | failure detection | flagged by C2 | I1 violations |
|---|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 ± 0.000 | 315/315 [0.988, 1.000] | 0.022 ± 0.000 | 0.000 ± 0.000 | 0.981 ± 0.000 | - | - | 0.000 ± 0.000 | 0.000 ± 0.000 | 0 ± 0 |
| b2_veto | 0.162 ± 0.025 | 51/315 [0.125, 0.207] | 0.573 ± 0.022 | 0.156 ± 0.003 | 0.388 ± 0.021 | 9.58 ± 0.32 | 6.9 ± 0.6 | 0.838 ± 0.025 | 0.000 ± 0.000 | 0 ± 0 |
| b3_tmc | 0.079 ± 0.010 | 25/315 [0.054, 0.115] | 0.700 ± 0.022 | 0.573 ± 0.025 | 0.268 ± 0.020 | 18.55 ± 0.41 | 4.8 ± 0.9 | 0.921 ± 0.010 | 0.194 ± 0.025 | 0 ± 0 |

## Checker C1 on test rows

resolved 0.431 (within 5 m: 0.8630490956072352); FAIL rate on hazard rows 0.09605026929982047, on traversable rows 0.07583191126279863

## Evaluation protocol: location_cv

Scored: 432 edges (63 hazard), 10490 rows; every scored edge is a test edge in exactly one fold. Metrics are pooled over folds, then mean ± std over seeds.

| fold | test edges (hazard) | cal hazard edges | train edges | buffer-dropped | tau (seed 0) | min certifiable alpha |
|---|---|---|---|---|---|---|
| fold0 | 88 (14) | 12 | 250 | 24 | 0.9982 | 0.077 |
| fold1 | 73 (13) | 14 | 258 | 34 | 0.9997 | 0.067 |
| fold2 | 70 (14) | 9 | 201 | 42 | 0.9984 | 0.100 |
| fold3 | 136 (11) | 8 | 195 | 40 | 0.9936 | 0.111 |
| fold4 | 65 (11) | 13 | 257 | 27 | 0.9966 | 0.071 |

Gate config (seed 0): `{"fold0": {"method": "conformal", "n_cal_hazard_edges": 12, "alpha": 0.01, "tau": 0.9982373724447021, "min_certifiable_alpha": 0.07692307692307693}, "fold1": {"method": "conformal", "n_cal_hazard_edges": 14, "alpha": 0.01, "tau": 0.9997162828908691, "min_certifiable_alpha": 0.06666666666666667}, "fold2": {"method": "conformal", "n_cal_hazard_edges": 9, "alpha": 0.01, "tau": 0.9983692775235901, "min_certifiable_alpha": 0.1}, "fold3": {"method": "conformal", "n_cal_hazard_edges": 8, "alpha": 0.01, "tau": 0.9936233172879944, "min_certifiable_alpha": 0.1111111111111111}, "fold4": {"method": "conformal", "n_cal_hazard_edges": 13, "alpha": 0.01, "tau": 0.9966355572210083, "min_certifiable_alpha": 0.07142857142857142}}`

