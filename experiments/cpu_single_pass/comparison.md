# Single-pass sensitivity

Rows scored: 20502 merged → 17025 single pass; edges 761 → 761, hazard edges 86 → 86. Each cell: merged → single pass.

## Policy (hazard-edge false admissions pooled over seeds; others mean over seeds)

| condition | policy | false admission | unnecessary rejection | frames used | decision range (m) | route false adm. |
|---|---|---|---|---|---|---|
| Clean | TMC | 5/430 → 5/430 | 0.79 → 0.74 | 22.4 → 17.9 | 4.10 → 3.39 | 0.00 → 0.00 |
| Clean | TMC (cal.) | 15/430 → 10/430 | 0.82 → 0.80 | 23.4 → 19.4 | 2.68 → 2.58 | 0.04 → 0.01 |
| Clean | Proposed | 17/430 → 10/430 | 0.67 → 0.68 | 21.7 → 18.6 | 2.16 → 1.99 | 0.01 → 0.00 |
| Stale map | TMC | 25/430 → 38/430 | 0.79 → 0.74 | 22.4 → 18.0 | 4.36 → 3.50 | 0.11 → 0.11 |
| Stale map | TMC (cal.) | 19/430 → 26/430 | 0.82 → 0.80 | 23.5 → 19.4 | 2.57 → 2.61 | 0.08 → 0.10 |
| Stale map | Proposed | 7/430 → 6/430 | 0.84 → 0.86 | 24.8 → 21.2 | 1.67 → 0.83 | 0.04 → 0.03 |
| Adversarial | TMC | 72/430 → 68/430 | 0.79 → 0.74 | 22.2 → 17.9 | 4.06 → 3.22 | 0.36 → 0.26 |
| Adversarial | TMC (cal.) | 71/430 → 56/430 | 0.82 → 0.80 | 23.3 → 19.3 | 2.60 → 2.53 | 0.39 → 0.28 |
| Adversarial | Proposed | 26/430 → 10/430 | 0.84 → 0.86 | 24.8 → 21.2 | 1.67 → 0.83 | 0.11 → 0.06 |
| Missing LiDAR | TMC | 1/430 → 4/430 | 0.84 → 0.80 | 22.7 → 18.1 | 4.68 → 4.13 | 0.00 → 0.00 |
| Missing LiDAR | TMC (cal.) | 10/430 → 7/430 | 0.85 → 0.84 | 24.2 → 20.0 | 2.77 → 3.01 | 0.02 → 0.01 |
| Missing LiDAR | Proposed | 2/430 → 0/430 | 0.82 → 0.83 | 24.0 → 20.3 | 1.98 → 1.73 | 0.00 → 0.00 |

## Task (per-frame, test rows)

| condition | method | ECE | AUROC |
|---|---|---|---|
| Clean | TMC | 0.067 → 0.064 | 0.709 → 0.711 |
| Clean | TMC (cal.) | 0.016 → 0.020 | 0.745 → 0.759 |
| Clean | Proposed | 0.026 → 0.018 | 0.719 → 0.733 |
| Stale map | TMC | 0.071 → 0.070 | 0.637 → 0.637 |
| Stale map | TMC (cal.) | 0.025 → 0.027 | 0.653 → 0.675 |
| Stale map | Proposed | 0.041 → 0.043 | 0.639 → 0.641 |
| Adversarial | TMC | 0.075 → 0.073 | 0.513 → 0.521 |
| Adversarial | TMC (cal.) | 0.032 → 0.028 | 0.585 → 0.606 |
| Adversarial | Proposed | 0.054 → 0.053 | 0.575 → 0.576 |
| Missing LiDAR | TMC | 0.062 → 0.059 | 0.689 → 0.693 |
| Missing LiDAR | TMC (cal.) | 0.041 → 0.039 | 0.683 → 0.681 |
| Missing LiDAR | Proposed | 0.024 → 0.021 | 0.719 → 0.732 |
