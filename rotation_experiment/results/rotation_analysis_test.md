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

## Neural A* (original model)

Configurations: 1000.

| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |
|---|---|---|---|---|---|---|---|---|
| O | I (0°) | 94.83 | 49.33 | 80.0 | - | - | - | 1.985 |
| O | II (90°) | 112.15 | 66.82 | 89.5 | +17.32 [+15.60, +19.15] | +9.0 | 1.6e-81 | 3.030 |
| O | III (180°) | 94.40 | 49.30 | 79.0 | -0.43 [-0.92, +0.01] | +0.0 | 0.41 | 1.964 |
| O | IV (270°) | 112.09 | 67.80 | 88.0 | +17.26 [+15.48, +18.98] | +8.0 | 1e-76 | 3.021 |
| E | I (0°) | 33.88 | 36.35 | 21.0 | - | - | - | 1.958 |
| E | II (90°) | 52.54 | 56.87 | 29.5 | +18.66 [+16.94, +20.54] | +6.0 | 3.8e-89 | 3.047 |
| E | III (180°) | 33.57 | 35.97 | 20.0 | -0.32 [-0.69, +0.03] | +0.0 | 0.53 | 1.956 |
| E | IV (270°) | 52.38 | 57.35 | 29.0 | +18.50 [+16.62, +20.37] | +5.0 | 2.3e-86 | 3.038 |
| L | I (0°) | 20.30 | 7.65 | 18.0 | - | - | - | 2.332 |
| L | II (90°) | 20.65 | 7.96 | 18.0 | +0.35 [+0.27, +0.43] | +0.0 | 2.6e-16 | 2.661 |
| L | III (180°) | 20.29 | 7.65 | 18.0 | -0.01 [-0.05, +0.03] | +0.0 | 0.79 | 2.344 |
| L | IV (270°) | 20.63 | 7.94 | 18.0 | +0.33 [+0.25, +0.41] | +0.0 | 1.4e-14 | 2.663 |

| metric | invariance rate | mean range | median range | p90 range | mean rel. range | within-config variance share | Friedman p | Kendall's W |
|---|---|---|---|---|---|---|---|---|
| O | 1.4% | 26.30 | 16.0 | 66.0 | 22.89% | 8.39% | 9.6e-152 | 0.2339 |
| E | 32.3% | 23.50 | 12.0 | 69.0 | 41.14% | 14.20% | 9.3e-247 | 0.3799 |
| L | 63.3% | 0.94 | 0.0 | 3.0 | 3.85% | 0.91% | 3.4e-49 | 0.0761 |

Routes: I (0°) optimal 91.4% (L/D_OPT 1.0100), II (90°) optimal 73.7% (L/D_OPT 1.0252), III (180°) optimal 90.1% (L/D_OPT 1.0095), IV (270°) optimal 74.3% (L/D_OPT 1.0245).
Same length on all four copies: 63.3%; same cells (original frame): 0.9%; suboptimal executions: 705.

Rotation with the fewest expansions (ties shared): I (0°) 38.5%, II (90°) 11.7%, III (180°) 38.0%, IV (270°) 11.8%.

### By split and by distance

| stratum | n | E invariance | E mean rel. range | O mean rel. range | L invariance | L optimal |
|---|---|---|---|---|---|---|
| valid+test (unseen) | 1000 | 32.3% | 41.14% | 22.89% | 63.3% | 82.4% |
| long | 330 | 1.5% | 63.67% | 28.27% | 36.1% | 69.5% |
| medium | 271 | 23.6% | 44.06% | 22.19% | 66.4% | 83.4% |
| short | 399 | 63.7% | 20.54% | 18.93% | 83.7% | 92.3% |

## Neural A* vs A*

Executions matched: 4000.

- O ratio Neural/A*: mean 1.026, median 1.029; Neural opens/expands more in 53.3% of executions; per rotation I (0°) 0.969, II (90°) 1.086, III (180°) 0.964, IV (270°) 1.083.
- E ratio Neural/A*: mean 0.892, median 1.000; Neural opens/expands more in 16.4% of executions; per rotation I (0°) 0.769, II (90°) 1.025, III (180°) 0.759, IV (270°) 1.015.
- O within-configuration relative range: Neural 22.89% vs A* 0.10%; Neural larger in 98.6% of configurations, equal in 1.4% (Wilcoxon p 6.4e-163).
- E within-configuration relative range: Neural 41.14% vs A* 0.22%; Neural larger in 67.7% of configurations, equal in 32.1% (Wilcoxon p 1.3e-112).
- L within-configuration relative range: Neural 3.85% vs A* 0.00%; Neural larger in 36.7% of configurations, equal in 63.3% (Wilcoxon p 6.7e-62).

![relative_range_ecdf](figures_test/relative_range_ecdf.png)
![delta_vs_0](figures_test/delta_vs_0.png)
