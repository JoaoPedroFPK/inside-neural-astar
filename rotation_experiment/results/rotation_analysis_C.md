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

## Neural A* (rotation-resistant model)

Configurations: 10000.

| metric | rotation | mean | sd | median | Δ vs 0° mean [95% CI] | Δ median | p (Holm) | mean rank |
|---|---|---|---|---|---|---|---|---|
| O | I (0°) | 98.12 | 54.33 | 81.0 | - | - | - | 2.635 |
| O | II (90°) | 96.89 | 53.41 | 80.0 | -1.23 [-1.38, -1.07] | +0.0 | 1.7e-85 | 2.345 |
| O | III (180°) | 98.20 | 54.24 | 81.0 | +0.07 [-0.13, +0.27] | +0.0 | 0.43 | 2.643 |
| O | IV (270°) | 97.01 | 53.65 | 80.0 | -1.12 [-1.32, -0.92] | +0.0 | 1.4e-58 | 2.377 |
| E | I (0°) | 36.03 | 39.91 | 21.0 | - | - | - | 2.518 |
| E | II (90°) | 35.77 | 39.80 | 22.0 | -0.26 [-0.40, -0.11] | +0.0 | 2.1e-06 | 2.478 |
| E | III (180°) | 36.07 | 39.79 | 22.0 | +0.04 [-0.12, +0.21] | +0.0 | 0.6 | 2.517 |
| E | IV (270°) | 35.89 | 40.04 | 21.0 | -0.14 [-0.33, +0.04] | +0.0 | 0.024 | 2.486 |
| L | I (0°) | 20.64 | 8.14 | 18.0 | - | - | - | 2.495 |
| L | II (90°) | 20.62 | 8.11 | 18.0 | -0.01 [-0.03, +0.00] | +0.0 | 1 | 2.503 |
| L | III (180°) | 20.64 | 8.14 | 18.0 | +0.01 [-0.02, +0.03] | +0.0 | 1 | 2.498 |
| L | IV (270°) | 20.62 | 8.11 | 18.0 | -0.01 [-0.03, +0.01] | +0.0 | 1 | 2.504 |

| metric | invariance rate | mean range | median range | p90 range | mean rel. range | within-config variance share | Friedman p | Kendall's W |
|---|---|---|---|---|---|---|---|---|
| O | 3.3% | 9.27 | 6.0 | 20.0 | 9.34% | 1.19% | 6.8e-115 | 0.0177 |
| E | 51.7% | 5.56 | 0.0 | 18.0 | 11.34% | 1.73% | 0.00031 | 0.0006 |
| L | 85.4% | 0.40 | 0.0 | 1.0 | 1.61% | 0.53% | 0.4 | 0.0001 |

Routes: I (0°) optimal 90.3% (L/D_OPT 1.0112), II (90°) optimal 89.8% (L/D_OPT 1.0108), III (180°) optimal 90.4% (L/D_OPT 1.0117), IV (270°) optimal 89.8% (L/D_OPT 1.0108).
Same length on all four copies: 85.4%; same cells (original frame): 2.2%; suboptimal executions: 3969.

Rotation with the fewest expansions (ties shared): I (0°) 24.4%, II (90°) 25.5%, III (180°) 24.6%, IV (270°) 25.4%.

### By split and by distance

| stratum | n | E invariance | E mean rel. range | O mean rel. range | L invariance | L optimal |
|---|---|---|---|---|---|---|
| train (seen) | 8000 | 51.6% | 11.33% | 9.35% | 85.3% | 89.9% |
| valid+test (unseen) | 2000 | 52.1% | 11.41% | 9.30% | 85.9% | 90.7% |
| long | 3197 | 16.6% | 17.81% | 9.06% | 73.5% | 81.5% |
| medium | 2942 | 51.8% | 12.03% | 9.51% | 85.7% | 90.0% |
| short | 3861 | 80.7% | 5.47% | 9.43% | 95.1% | 97.2% |

## Neural A* vs A*

Executions matched: 40000.

- O ratio Neural/A*: mean 0.964, median 1.000; Neural opens/expands more in 48.9% of executions; per rotation I (0°) 0.969, II (90°) 0.958, III (180°) 0.970, IV (270°) 0.958.
- E ratio Neural/A*: mean 0.759, median 0.950; Neural opens/expands more in 8.7% of executions; per rotation I (0°) 0.760, II (90°) 0.759, III (180°) 0.759, IV (270°) 0.759.
- O within-configuration relative range: Neural 9.34% vs A* 0.12%; Neural larger in 96.4% of configurations, equal in 3.2% (Wilcoxon p < 1e-300).
- E within-configuration relative range: Neural 11.34% vs A* 0.25%; Neural larger in 48.1% of configurations, equal in 50.6% (Wilcoxon p < 1e-300).
- L within-configuration relative range: Neural 1.61% vs A* 0.00%; Neural larger in 14.6% of configurations, equal in 85.4% (Wilcoxon p 1e-239).

![relative_range_ecdf](figures_C/relative_range_ecdf.png)
![delta_vs_0](figures_C/delta_vs_0.png)
