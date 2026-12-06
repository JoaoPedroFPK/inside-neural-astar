# Original vs rotation-resistant Neural A* under rotation - all 1000 maps (800 of them are training maps)

Configurations: 10000 (x 4 rotations). Opt/Exp/Hmean as in upstream (vs classical A* on the same execution). Quarter-turn gap = mean(90°, 270°) - mean(0°, 180°) per configuration; half-turn gap = 180° - 0°.

## Paper metrics per rotation

| model | rotation | Opt | Exp | Hmean | E mean | E / E(A*) |
|---|---|---|---|---|---|---|
| original | I (0°) | 0.900 | 0.268 | 0.413 | 35.7 | 0.758 |
| original | II (90°) | 0.733 | 0.135 | 0.228 | 55.8 | 1.007 |
| original | III (180°) | 0.900 | 0.267 | 0.412 | 35.7 | 0.757 |
| original | IV (270°) | 0.735 | 0.134 | 0.227 | 55.7 | 1.005 |
| original | pooled | 0.817 | 0.201 | 0.323 | 45.7 | 0.882 |
| rotation-resistant | I (0°) | 0.903 | 0.266 | 0.410 | 36.0 | 0.760 |
| rotation-resistant | II (90°) | 0.898 | 0.268 | 0.412 | 35.8 | 0.759 |
| rotation-resistant | III (180°) | 0.904 | 0.265 | 0.410 | 36.1 | 0.759 |
| rotation-resistant | IV (270°) | 0.898 | 0.268 | 0.412 | 35.9 | 0.759 |
| rotation-resistant | pooled | 0.901 | 0.266 | 0.411 | 35.9 | 0.759 |

Classical A*: E mean per rotation I (0°) 69.4, II (90°) 69.4, III (180°) 69.4, IV (270°) 69.4; quarter-turn gap +0.00; optimal routes I (0°) 100.0%, II (90°) 100.0%, III (180°) 100.0%, IV (270°) 100.0%.

## Orientation bias

| model | E quarter-turn gap [95% CI] | relative | p | E half-turn gap [95% CI] | p | optimal-share quarter-turn gap | p | Friedman W (E) | E rel. range | E invariant |
|---|---|---|---|---|---|---|---|---|---|---|
| original | +20.09 [+19.44, +20.75] | +56.3% | < 1e-300 | +0.01 [-0.11, +0.13] | 0.2 | -0.166 | 1.6e-320 | 0.346 | 41.2% | 31.9% |
| rotation-resistant | -0.22 [-0.32, -0.12] | -0.6% | 4.5e-11 | +0.04 [-0.13, +0.21] | 0.6 | -0.006 | 0.00096 | 0.001 | 11.3% | 51.7% |

Classical A* reference: quarter-turn gap +0.000, E relative range 0.25%.

## Between models (paired by configuration)

| quantity | difference | mean | share where the second is lower | p (Holm) |
|---|---|---|---|---|
| E_quarter_gap | rotation-resistant - original | -20.312 | 61.2% | < 1e-300 |
| E_relative_range | rotation-resistant - original | -0.299 | 63.0% | < 1e-300 |
| E_mean | rotation-resistant - original | -9.763 | 63.0% | < 1e-300 |

![models_per_rotation](figures_models/models_per_rotation.png)
