# Rotation experiment: O, E and L under quarter turns

Unit: base configuration (map, S, G); each seen at rotations I (0°), II (90°), III (180°), IV (270°). O = opened nodes, E = expanded nodes, L = path moves. Paired tests over configurations.

## A*

Configurations: 10000.

| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |
|---|---|---|---|---|---|---|---|---|
| O | I (0°) | 119.23 | 90.53 | 83.0 | - | - | - | 2.499 |
| O | II (90°) | 119.23 | 90.53 | 83.0 | -0.00 [-0.00, +0.00] | +0.0 | 1 | 2.498 |
| O | III (180°) | 119.23 | 90.53 | 83.0 | +0.00 [-0.01, +0.01] | +0.0 | 1 | 2.501 |
| O | IV (270°) | 119.23 | 90.53 | 83.0 | +0.00 [-0.01, +0.01] | +0.0 | 1 | 2.502 |
| E | I (0°) | 69.40 | 83.36 | 27.0 | - | - | - | 2.500 |
| E | II (90°) | 69.40 | 83.36 | 27.0 | +0.00 [-0.00, +0.00] | +0.0 | 1 | 2.500 |
| E | III (180°) | 69.40 | 83.36 | 26.0 | +0.00 [-0.01, +0.01] | +0.0 | 1 | 2.500 |
| E | IV (270°) | 69.40 | 83.36 | 26.0 | -0.00 [-0.01, +0.01] | +0.0 | 1 | 2.500 |
| L | I (0°) | 20.38 | 7.92 | 18.0 | - | - | - | 2.500 |
| L | II (90°) | 20.38 | 7.92 | 18.0 | +0.00 [+0.00, +0.00] | +0.0 | 1 | 2.500 |
| L | III (180°) | 20.38 | 7.92 | 18.0 | +0.00 [+0.00, +0.00] | +0.0 | 1 | 2.500 |
| L | IV (270°) | 20.38 | 7.92 | 18.0 | +0.00 [+0.00, +0.00] | +0.0 | 1 | 2.500 |

| metric | invariance rate | mean range | median range | p90 range | mean rel. range | within-config variance share | Friedman p | Kendall's W |
|---|---|---|---|---|---|---|---|---|
| O | 95.2% | 0.12 | 0.0 | 0.0 | 0.12% | 0.00% | 0.78 | 0.0000 |
| E | 94.6% | 0.10 | 0.0 | 0.0 | 0.25% | 0.00% | 1 | 0.0000 |
| L | 100.0% | 0.00 | 0.0 | 0.0 | 0.00% | 0.00% | n/a | n/a |

Routes: I (0°) optimal 100.0% (L/D_OPT 1.0000), II (90°) optimal 100.0% (L/D_OPT 1.0000), III (180°) optimal 100.0% (L/D_OPT 1.0000), IV (270°) optimal 100.0% (L/D_OPT 1.0000).
Same length on all four copies: 100.0%; same cells (original frame): 100.0%; suboptimal executions: 0.

**Assumption I (A* optimal on every copy): holds.**

Rotation with the fewest expansions (ties shared): I (0°) 25.0%, II (90°) 25.0%, III (180°) 25.0%, IV (270°) 25.0%.

### By split and by distance

| stratum | n | E invariance | E mean rel. range | O mean rel. range | L invariance | L optimal |
|---|---|---|---|---|---|---|
| train (seen) | 8000 | 94.6% | 0.25% | 0.12% | 100.0% | 100.0% |
| valid+test (unseen) | 2000 | 94.8% | 0.25% | 0.12% | 100.0% | 100.0% |
| long | 3197 | 92.2% | 0.23% | 0.11% | 100.0% | 100.0% |
| medium | 2942 | 95.0% | 0.25% | 0.12% | 100.0% | 100.0% |
| short | 3861 | 96.3% | 0.26% | 0.13% | 100.0% | 100.0% |

## Neural A* (original model)

Configurations: 10000.

| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |
|---|---|---|---|---|---|---|---|---|
| O | I (0°) | 97.18 | 53.24 | 81.0 | - | - | - | 2.000 |
| O | II (90°) | 115.86 | 73.40 | 90.0 | +18.68 [+18.07, +19.31] | +8.0 | < 1e-300 | 2.989 |
| O | III (180°) | 97.23 | 53.27 | 81.0 | +0.05 [-0.09, +0.20] | +0.0 | 0.095 | 2.020 |
| O | IV (270°) | 115.80 | 73.44 | 90.0 | +18.62 [+17.98, +19.23] | +8.0 | < 1e-300 | 2.991 |
| E | I (0°) | 35.65 | 39.29 | 22.0 | - | - | - | 1.978 |
| E | II (90°) | 55.76 | 63.17 | 29.0 | +20.11 [+19.46, +20.76] | +5.0 | < 1e-300 | 3.017 |
| E | III (180°) | 35.66 | 39.32 | 22.0 | +0.01 [-0.11, +0.14] | +0.0 | 0.2 | 1.984 |
| E | IV (270°) | 55.74 | 63.22 | 29.0 | +20.09 [+19.41, +20.76] | +5.0 | < 1e-300 | 3.021 |
| L | I (0°) | 20.62 | 8.10 | 18.0 | - | - | - | 2.332 |
| L | II (90°) | 20.99 | 8.43 | 19.0 | +0.38 [+0.35, +0.40] | +0.0 | 5.6e-182 | 2.671 |
| L | III (180°) | 20.61 | 8.09 | 18.0 | -0.00 [-0.02, +0.01] | +0.0 | 0.58 | 2.330 |
| L | IV (270°) | 20.98 | 8.41 | 19.0 | +0.36 [+0.34, +0.39] | +0.0 | 2.3e-172 | 2.667 |

| metric | invariance rate | mean range | median range | p90 range | mean rel. range | within-config variance share | Friedman p | Kendall's W |
|---|---|---|---|---|---|---|---|---|
| O | 1.6% | 27.95 | 16.0 | 73.0 | 23.28% | 8.38% | < 1e-300 | 0.2036 |
| E | 31.9% | 25.35 | 12.0 | 75.0 | 41.23% | 14.19% | < 1e-300 | 0.3457 |
| L | 63.4% | 0.95 | 0.0 | 3.0 | 3.87% | 0.86% | < 1e-300 | 0.0833 |

Routes: I (0°) optimal 90.0% (L/D_OPT 1.0105), II (90°) optimal 73.3% (L/D_OPT 1.0267), III (180°) optimal 90.0% (L/D_OPT 1.0105), IV (270°) optimal 73.5% (L/D_OPT 1.0262).
Same length on all four copies: 63.4%; same cells (original frame): 0.8%; suboptimal executions: 7309.

Rotation with the fewest expansions (ties shared): I (0°) 37.9%, II (90°) 12.3%, III (180°) 37.5%, IV (270°) 12.3%.

### By split and by distance

| stratum | n | E invariance | E mean rel. range | O mean rel. range | L invariance | L optimal |
|---|---|---|---|---|---|---|
| train (seen) | 8000 | 32.1% | 41.25% | 23.39% | 63.4% | 81.6% |
| valid+test (unseen) | 2000 | 31.1% | 41.14% | 22.80% | 63.4% | 82.1% |
| long | 3197 | 3.0% | 64.26% | 29.62% | 37.1% | 68.2% |
| medium | 2942 | 25.4% | 43.66% | 22.58% | 66.8% | 82.7% |
| short | 3861 | 60.8% | 20.31% | 18.55% | 82.6% | 92.2% |

## Neural A* vs A*

Executions matched: 40000.

- O ratio Neural/A*: mean 1.022, median 1.031; Neural opens/expands more in 53.9% of executions; per rotation I (0°) 0.963, II (90°) 1.082, III (180°) 0.963, IV (270°) 1.081.
- E ratio Neural/A*: mean 0.882, median 1.000; Neural opens/expands more in 17.0% of executions; per rotation I (0°) 0.758, II (90°) 1.007, III (180°) 0.757, IV (270°) 1.005.
- O within-configuration relative range: Neural 23.28% vs A* 0.12%; Neural larger in 98.3% of configurations, equal in 1.6% (Wilcoxon p < 1e-300).
- E within-configuration relative range: Neural 41.23% vs A* 0.25%; Neural larger in 68.1% of configurations, equal in 31.6% (Wilcoxon p < 1e-300).
- L within-configuration relative range: Neural 3.87% vs A* 0.00%; Neural larger in 36.6% of configurations, equal in 63.4% (Wilcoxon p < 1e-300).

![relative_range_ecdf](figures/relative_range_ecdf.png)
![delta_vs_0](figures/delta_vs_0.png)
