# Rotation experiment: O, E and L under quarter turns - maps of split(s) test only

Unit: base configuration (map, S, G); each seen at rotations I (0°), II (90°), III (180°), IV (270°). O = opened nodes, E = expanded nodes, L = path moves. Paired tests over configurations.

## A*

Configurations: 1000.

| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |
|---|---|---|---|---|---|---|---|---|
| O | I (0°) | 114.61 | 83.12 | 81.0 | - | - | - | 2.496 |
| O | II (90°) | 114.61 | 83.12 | 81.0 | -0.00 [-0.01, +0.00] | +0.0 | 0.52 | 2.492 |
| O | III (180°) | 114.63 | 83.13 | 80.5 | +0.02 [-0.01, +0.06] | +0.0 | 0.52 | 2.504 |
| O | IV (270°) | 114.64 | 83.12 | 80.5 | +0.03 [-0.01, +0.06] | +0.0 | 0.52 | 2.508 |
| E | I (0°) | 64.92 | 76.11 | 25.0 | - | - | - | 2.497 |
| E | II (90°) | 64.91 | 76.11 | 25.0 | -0.00 [-0.01, +0.00] | +0.0 | 0.32 | 2.493 |
| E | III (180°) | 64.94 | 76.12 | 25.0 | +0.03 [-0.00, +0.05] | +0.0 | 0.23 | 2.503 |
| E | IV (270°) | 64.94 | 76.12 | 25.0 | +0.03 [+0.00, +0.06] | +0.0 | 0.23 | 2.507 |
| L | I (0°) | 20.08 | 7.48 | 18.0 | - | - | - | 2.500 |
| L | II (90°) | 20.08 | 7.48 | 18.0 | +0.00 [+0.00, +0.00] | +0.0 | 1 | 2.500 |
| L | III (180°) | 20.08 | 7.48 | 18.0 | +0.00 [+0.00, +0.00] | +0.0 | 1 | 2.500 |
| L | IV (270°) | 20.08 | 7.48 | 18.0 | +0.00 [+0.00, +0.00] | +0.0 | 1 | 2.500 |

| metric | invariance rate | mean range | median range | p90 range | mean rel. range | within-config variance share | Friedman p | Kendall's W |
|---|---|---|---|---|---|---|---|---|
| O | 95.6% | 0.10 | 0.0 | 0.0 | 0.10% | 0.00% | 0.44 | 0.0009 |
| E | 95.5% | 0.09 | 0.0 | 0.0 | 0.22% | 0.00% | 0.59 | 0.0006 |
| L | 100.0% | 0.00 | 0.0 | 0.0 | 0.00% | 0.00% | n/a | n/a |

Routes: I (0°) optimal 100.0% (L/D_OPT 1.0000), II (90°) optimal 100.0% (L/D_OPT 1.0000), III (180°) optimal 100.0% (L/D_OPT 1.0000), IV (270°) optimal 100.0% (L/D_OPT 1.0000).
Same length on all four copies: 100.0%; same cells (original frame): 100.0%; suboptimal executions: 0.

**Assumption I (A* optimal on every copy): holds.**

Rotation with the fewest expansions (ties shared): I (0°) 25.1%, II (90°) 25.2%, III (180°) 24.9%, IV (270°) 24.8%.

### By split and by distance

| stratum | n | E invariance | E mean rel. range | O mean rel. range | L invariance | L optimal |
|---|---|---|---|---|---|---|
| valid+test (unseen) | 1000 | 95.5% | 0.22% | 0.10% | 100.0% | 100.0% |
| long | 330 | 93.3% | 0.21% | 0.10% | 100.0% | 100.0% |
| medium | 271 | 95.6% | 0.19% | 0.09% | 100.0% | 100.0% |
| short | 399 | 97.2% | 0.24% | 0.11% | 100.0% | 100.0% |

## Neural A* (rotation-resistant model)

Configurations: 1000.

| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |
|---|---|---|---|---|---|---|---|---|
| O | I (0°) | 95.66 | 49.93 | 81.0 | - | - | - | 2.628 |
| O | II (90°) | 94.23 | 48.94 | 78.0 | -1.43 [-1.97, -0.92] | +0.0 | 1.4e-10 | 2.333 |
| O | III (180°) | 95.28 | 49.89 | 79.0 | -0.38 [-1.09, +0.30] | +0.0 | 0.87 | 2.611 |
| O | IV (270°) | 94.49 | 49.42 | 79.5 | -1.17 [-1.83, -0.52] | +0.0 | 9.6e-06 | 2.428 |
| E | I (0°) | 34.10 | 36.31 | 21.0 | - | - | - | 2.517 |
| E | II (90°) | 33.75 | 35.97 | 21.0 | -0.35 [-0.84, +0.08] | +0.0 | 0.29 | 2.475 |
| E | III (180°) | 33.91 | 36.13 | 20.0 | -0.20 [-0.81, +0.35] | +0.0 | 1 | 2.518 |
| E | IV (270°) | 33.77 | 36.23 | 20.0 | -0.34 [-0.90, +0.23] | +0.0 | 1 | 2.491 |
| L | I (0°) | 20.30 | 7.65 | 18.0 | - | - | - | 2.498 |
| L | II (90°) | 20.26 | 7.61 | 18.0 | -0.04 [-0.09, +0.01] | +0.0 | 0.59 | 2.495 |
| L | III (180°) | 20.32 | 7.75 | 18.0 | +0.02 [-0.05, +0.10] | +0.0 | 1 | 2.497 |
| L | IV (270°) | 20.32 | 7.72 | 18.0 | +0.02 [-0.04, +0.09] | +0.0 | 1 | 2.510 |

| metric | invariance rate | mean range | median range | p90 range | mean rel. range | within-config variance share | Friedman p | Kendall's W |
|---|---|---|---|---|---|---|---|---|
| O | 3.7% | 9.19 | 6.0 | 19.0 | 9.41% | 1.53% | 3.6e-09 | 0.0141 |
| E | 54.3% | 5.47 | 0.0 | 17.0 | 11.78% | 2.13% | 0.57 | 0.0007 |
| L | 86.5% | 0.37 | 0.0 | 1.0 | 1.50% | 0.57% | 0.86 | 0.0003 |

Routes: I (0°) optimal 91.2% (L/D_OPT 1.0098), II (90°) optimal 91.4% (L/D_OPT 1.0081), III (180°) optimal 91.8% (L/D_OPT 1.0097), IV (270°) optimal 90.9% (L/D_OPT 1.0103).
Same length on all four copies: 86.5%; same cells (original frame): 2.2%; suboptimal executions: 347.

Rotation with the fewest expansions (ties shared): I (0°) 24.4%, II (90°) 26.0%, III (180°) 24.7%, IV (270°) 24.9%.

### By split and by distance

| stratum | n | E invariance | E mean rel. range | O mean rel. range | L invariance | L optimal |
|---|---|---|---|---|---|---|
| valid+test (unseen) | 1000 | 54.3% | 11.78% | 9.41% | 86.5% | 91.3% |
| long | 330 | 17.9% | 18.64% | 9.26% | 74.5% | 83.4% |
| medium | 271 | 55.0% | 11.51% | 9.37% | 87.8% | 92.2% |
| short | 399 | 84.0% | 6.30% | 9.56% | 95.5% | 97.3% |

## Neural A* vs A*

Executions matched: 4000.

- O ratio Neural/A*: mean 0.968, median 1.000; Neural opens/expands more in 48.9% of executions; per rotation I (0°) 0.976, II (90°) 0.961, III (180°) 0.970, IV (270°) 0.963.
- E ratio Neural/A*: mean 0.763, median 0.968; Neural opens/expands more in 7.8% of executions; per rotation I (0°) 0.771, II (90°) 0.763, III (180°) 0.758, IV (270°) 0.759.
- O within-configuration relative range: Neural 9.41% vs A* 0.10%; Neural larger in 96.1% of configurations, equal in 3.7% (Wilcoxon p 4.3e-159).
- E within-configuration relative range: Neural 11.78% vs A* 0.22%; Neural larger in 45.7% of configurations, equal in 53.0% (Wilcoxon p 3.5e-75).
- L within-configuration relative range: Neural 1.50% vs A* 0.00%; Neural larger in 13.5% of configurations, equal in 86.5% (Wilcoxon p 6.7e-24).

![relative_range_ecdf](figures_C_test/relative_range_ecdf.png)
![delta_vs_0](figures_C_test/delta_vs_0.png)
