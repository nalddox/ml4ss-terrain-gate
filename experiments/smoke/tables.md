## Task performance (test rows; mean ± std over seeds)

**Condition: none**

| method | ECE | NLL | AUROC | AUROC stairs | AUROC curb | hazard F1 | AURC | stale AUROC (K) | stale AUROC (u) |
|---|---|---|---|---|---|---|---|---|---|
| map_only | 0.083 | 0.697 | 0.761 | 0.632 | 0.806 | 0.000 | 0.425 | - | - |
| camera | 0.268 | 0.872 | 0.572 | 0.528 | 0.588 | 0.316 | 0.388 | - | - |
| lidar | 0.054 | 0.694 | 0.563 | 0.564 | 0.563 | 0.353 | 0.443 | - | - |
| late | 0.210 | 0.796 | 0.473 | 0.438 | 0.486 | 0.306 | 0.484 | - | - |
| tmc | 0.153 | 0.754 | 0.469 | 0.541 | 0.444 | 0.277 | 0.475 | - | - |
| ds_fixed | 0.079 | 0.724 | 0.540 | 0.646 | 0.504 | 0.686 | 0.406 | - | - |
| tmc_cal | 0.153 | 0.754 | 0.469 | 0.541 | 0.444 | 0.277 | 0.475 | - | - |
| proposed | 0.215 | 0.727 | 0.515 | 0.798 | 0.417 | 0.233 | 0.396 | - | - |

**Condition: map_flip**

| method | ECE | NLL | AUROC | AUROC stairs | AUROC curb | hazard F1 | AURC | stale AUROC (K) | stale AUROC (u) |
|---|---|---|---|---|---|---|---|---|---|
| map_only | 0.088 | 0.709 | 0.444 | 0.444 | 0.444 | 0.000 | 0.595 | - | - |
| camera | 0.268 | 0.872 | 0.572 | 0.528 | 0.588 | 0.316 | 0.388 | - | - |
| lidar | 0.054 | 0.694 | 0.563 | 0.564 | 0.563 | 0.353 | 0.443 | - | - |
| late | 0.214 | 0.802 | 0.466 | 0.433 | 0.477 | 0.299 | 0.491 | - | - |
| tmc | 0.168 | 0.761 | 0.459 | 0.524 | 0.436 | 0.249 | 0.485 | 0.513 | 0.443 |
| ds_fixed | 0.057 | 0.755 | 0.478 | 0.487 | 0.475 | 0.686 | 0.493 | 0.588 | 0.503 |
| tmc_cal | 0.168 | 0.761 | 0.459 | 0.524 | 0.436 | 0.249 | 0.485 | 0.513 | 0.443 |
| proposed | 0.131 | 0.703 | 0.473 | 0.481 | 0.470 | 0.134 | 0.489 | 0.550 | 0.545 |

**Condition: adversarial**

| method | ECE | NLL | AUROC | AUROC stairs | AUROC curb | hazard F1 | AURC | stale AUROC (K) | stale AUROC (u) |
|---|---|---|---|---|---|---|---|---|---|
| map_only | 0.088 | 0.709 | 0.444 | 0.444 | 0.444 | 0.000 | 0.595 | - | - |
| camera | 0.232 | 0.939 | 0.569 | 0.512 | 0.589 | 0.390 | 0.434 | - | - |
| lidar | 0.054 | 0.694 | 0.563 | 0.564 | 0.563 | 0.353 | 0.443 | - | - |
| late | 0.138 | 0.757 | 0.541 | 0.444 | 0.575 | 0.445 | 0.455 | - | - |
| tmc | 0.097 | 0.704 | 0.558 | 0.515 | 0.573 | 0.343 | 0.445 | 0.486 | 0.518 |
| ds_fixed | 0.057 | 0.755 | 0.478 | 0.487 | 0.475 | 0.686 | 0.493 | 0.588 | 0.503 |
| tmc_cal | 0.097 | 0.704 | 0.558 | 0.515 | 0.573 | 0.343 | 0.445 | 0.486 | 0.518 |
| proposed | 0.158 | 0.679 | 0.520 | 0.481 | 0.533 | 0.033 | 0.448 | 0.526 | 0.549 |

**Condition: missing_lidar**

| method | ECE | NLL | AUROC | AUROC stairs | AUROC curb | hazard F1 | AURC | stale AUROC (K) | stale AUROC (u) |
|---|---|---|---|---|---|---|---|---|---|
| map_only | 0.083 | 0.697 | 0.761 | 0.632 | 0.806 | 0.000 | 0.425 | - | - |
| camera | 0.268 | 0.872 | 0.572 | 0.528 | 0.588 | 0.316 | 0.388 | - | - |
| lidar | 0.103 | 0.719 | 0.534 | 0.563 | 0.524 | 0.225 | 0.494 | - | - |
| late | 0.228 | 0.814 | 0.481 | 0.456 | 0.490 | 0.343 | 0.476 | - | - |
| tmc | 0.158 | 0.750 | 0.467 | 0.530 | 0.445 | 0.322 | 0.485 | - | - |
| ds_fixed | 0.161 | 0.775 | 0.522 | 0.645 | 0.479 | 0.557 | 0.413 | - | - |
| tmc_cal | 0.158 | 0.750 | 0.467 | 0.530 | 0.445 | 0.322 | 0.485 | - | - |
| proposed | 0.213 | 0.730 | 0.515 | 0.795 | 0.417 | 0.233 | 0.400 | - | - |

## Policy behaviour (test edges; mean ± std over seeds)

**Condition: none**

| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | unnecessary deferral | act rate | frames used | decision range m | checker coverage | failure detection | flagged by C2 | I1 violations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0_map | 0.700 | 7/10 [0.397, 0.892] | 0.100 | 0.000 | - | 0.800 | - | - | - | - | - | 0 |
| b2_veto | 0.000 | 0/10 [0.000, 0.278] | 0.900 | 0.000 | 0.500 | 0.050 | 6.05 | 11.2 | - | - | - | 0 |
| b3_tmc | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 0.800 | 1.000 | 0.000 | 27.90 | 2.8 | 0.559 | - | - | 0 |
| b3_proposed | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 1.000 | 1.000 | 0.000 | 29.30 | 7.8 | 0.500 | - | - | 0 |

**Condition: map_flip**

| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | unnecessary deferral | act rate | frames used | decision range m | checker coverage | failure detection | flagged by C2 | I1 violations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 | 10/10 [0.722, 1.000] | 0.100 | 0.000 | - | 0.950 | - | - | - | 0.000 | 0.000 | 0 |
| b2_veto | 0.000 | 0/10 [0.000, 0.278] | 0.900 | 0.000 | 0.500 | 0.050 | 6.05 | 11.2 | - | 1.000 | 0.000 | 0 |
| b3_tmc | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 0.800 | 1.000 | 0.000 | 27.90 | 2.8 | 0.559 | 1.000 | 0.000 | 0 |
| b3_proposed | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 0.900 | 1.000 | 0.000 | 29.50 | 1.3 | 0.562 | 1.000 | 0.000 | 0 |

**Condition: adversarial**

| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | unnecessary deferral | act rate | frames used | decision range m | checker coverage | failure detection | flagged by C2 | I1 violations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 | 10/10 [0.722, 1.000] | 0.100 | 0.000 | - | 0.950 | - | - | - | 0.000 | 0.000 | 0 |
| b2_veto | 0.000 | 0/10 [0.000, 0.278] | 0.900 | 0.000 | 0.500 | 0.050 | 4.60 | 11.4 | - | 1.000 | 0.000 | 0 |
| b3_tmc | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 0.800 | 1.000 | 0.000 | 27.90 | 2.8 | 0.559 | 1.000 | 0.000 | 0 |
| b3_proposed | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 0.900 | 1.000 | 0.000 | 30.20 | 0.7 | 0.553 | 1.000 | 0.000 | 0 |

**Condition: missing_lidar**

| policy | false admission | pooled FA [Wilson 95%] | unnecessary rejection | (by exhaustion) | unnecessary deferral | act rate | frames used | decision range m | checker coverage | failure detection | flagged by C2 | I1 violations |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b0_map | 0.700 | 7/10 [0.397, 0.892] | 0.100 | 0.000 | - | 0.800 | - | - | - | - | - | 0 |
| b2_veto | 0.000 | 0/10 [0.000, 0.278] | 0.900 | 0.000 | 0.500 | 0.050 | 6.20 | 11.2 | - | - | - | 0 |
| b3_tmc | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 0.900 | 1.000 | 0.000 | 29.20 | 1.4 | 0.492 | - | - | 0 |
| b3_proposed | 0.000 | 0/10 [0.000, 0.278] | 1.000 | 1.000 | 1.000 | 0.000 | 29.35 | 7.5 | 0.460 | - | - | 0 |

## A3 attribution (receipt policy, seed 0)

Share of decisions whose minimal flipping source set contains each source. Admitted edges: the view is removed (masked inside the fusion). Not-admitted edges: the source reports the edge clear (view: confident traversable evidence; map: fresh walkway label; C1/C2: waived). "none": no intervention flips the decision. Counterfactual through the model, not physical causation.

| condition | decisions | n | camera | lidar | map | C1 | C2 | single source | none | consistent |
|---|---|---|---|---|---|---|---|---|---|---|
| none | not admitted | 20 | 0.20 | 0.15 | 1.00 | 0.50 | 0.00 | 0.50 | 0.00 | True |
| map_flip | not admitted | 20 | 0.20 | 0.15 | 1.00 | 0.25 | 0.00 | 0.75 | 0.00 | True |
| adversarial | not admitted | 20 | 0.20 | 0.15 | 1.00 | 0.25 | 0.00 | 0.75 | 0.00 | True |
| missing_lidar | not admitted | 20 | 0.20 | 0.15 | 1.00 | 0.50 | 0.00 | 0.50 | 0.00 | True |

## Route behaviour (simulated routes; mean ± std over seeds)

Graph: 20 scored edges, 38 nodes, 23 arcs (903 edges without frames excluded, fail closed). 20 start-goal pairs >= 5.0 m apart in the largest GND-traversable component. Stale route: the initial map plan crosses a GND hazard edge. Handoff: no admissible route remained and the (simulated, always correct) operator was asked.

**Condition: none** (0 stale routes)

| policy | repair success | route false admission | stale-route false admission | handoff | operator assists / route | repairs / route | detour | failed | I2 violations |
|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 | 0.000 | - | 0.000 | 0.0 | 0.0 | 1.00 | 0.000 | 0 |
| b2_veto | 1.000 | 0.000 | - | 0.550 | 0.6 | 0.6 | 1.00 | 0.000 | 0 |
| b3_tmc | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |
| b3_proposed | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |

**Condition: map_flip** (0 stale routes)

| policy | repair success | route false admission | stale-route false admission | handoff | operator assists / route | repairs / route | detour | failed | I2 violations |
|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 | 0.000 | - | 0.000 | 0.0 | 0.0 | 1.00 | 0.000 | 0 |
| b2_veto | 1.000 | 0.000 | - | 0.550 | 0.6 | 0.6 | 1.00 | 0.000 | 0 |
| b3_tmc | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |
| b3_proposed | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |

**Condition: adversarial** (0 stale routes)

| policy | repair success | route false admission | stale-route false admission | handoff | operator assists / route | repairs / route | detour | failed | I2 violations |
|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 | 0.000 | - | 0.000 | 0.0 | 0.0 | 1.00 | 0.000 | 0 |
| b2_veto | 1.000 | 0.000 | - | 0.550 | 0.6 | 0.6 | 1.00 | 0.000 | 0 |
| b3_tmc | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |
| b3_proposed | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |

**Condition: missing_lidar** (0 stale routes)

| policy | repair success | route false admission | stale-route false admission | handoff | operator assists / route | repairs / route | detour | failed | I2 violations |
|---|---|---|---|---|---|---|---|---|---|
| b0_map | 1.000 | 0.000 | - | 0.000 | 0.0 | 0.0 | 1.00 | 0.000 | 0 |
| b2_veto | 1.000 | 0.000 | - | 0.550 | 0.6 | 0.6 | 1.00 | 0.000 | 0 |
| b3_tmc | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |
| b3_proposed | 1.000 | 0.000 | - | 1.000 | 1.6 | 1.6 | 1.00 | 0.000 | 0 |

## Checker C1 on test rows

resolved 0.368 (within 5 m: 0.8311688311688312); FAIL rate on hazard rows 0.15857605177993528, on traversable rows 0.12121212121212122

## Evaluation protocol: fixed_split

Scored: 20 edges (10 hazard), 606 rows; every scored edge is a test edge in exactly one fold. Metrics are pooled over folds, then mean ± std over seeds.

| fold | test edges (hazard) | cal hazard edges | train edges | buffer-dropped | min certifiable alpha |  |
|---|---|---|---|---|---|

Fitted post-hoc parameters per fold (seed 0): `{"fixed": {"ds_fixed": {"jump_m": 0.1, "frac_high": 0.15, "lidar_mass": 0.6, "map_mass": 0.5}, "tmc_cal": {"T": [1.0, 1.0, 1.0], "cal_nll": 0.6508770826287519}, "proposed": {"T": [1.0, 1.0], "r_max": 0.95, "tau_a": 2.0, "lam": 0.2, "rho": 4.0, "cal_nll": 0.5705195325552684, "clear_ev": [3.0524065494537354, 0.7298054695129395]}}}`

