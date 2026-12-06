# Original vs rotation-resistant Neural A* under rotation - maps of the test split only (never seen in training, in any orientation)

Configurations: 1000 (x 4 rotations). Opt/Exp/Hmean as in upstream (vs classical A* on the same execution). Quarter-turn gap = mean(90°, 270°) - mean(0°, 180°) per configuration; half-turn gap = 180° - 0°.

## Paper metrics per rotation

| model | rotation | Opt | Exp | Hmean | E mean | E / E(A*) |
|---|---|---|---|---|---|---|
| original | I (0°) | 0.914 | 0.268 | 0.414 | 33.9 | 0.769 |
| original | II (90°) | 0.737 | 0.134 | 0.227 | 52.5 | 1.025 |
| original | III (180°) | 0.901 | 0.269 | 0.414 | 33.6 | 0.759 |
| original | IV (270°) | 0.743 | 0.134 | 0.227 | 52.4 | 1.015 |
| original | pooled | 0.824 | 0.201 | 0.323 | 43.1 | 0.892 |
| rotation-resistant | I (0°) | 0.912 | 0.264 | 0.409 | 34.1 | 0.771 |
| rotation-resistant | II (90°) | 0.914 | 0.266 | 0.412 | 33.7 | 0.763 |
| rotation-resistant | III (180°) | 0.918 | 0.265 | 0.411 | 33.9 | 0.758 |
| rotation-resistant | IV (270°) | 0.909 | 0.267 | 0.413 | 33.8 | 0.759 |
| rotation-resistant | pooled | 0.913 | 0.265 | 0.411 | 33.9 | 0.763 |

Classical A*: E mean per rotation I (0°) 64.9, II (90°) 64.9, III (180°) 64.9, IV (270°) 64.9; quarter-turn gap +0.00; optimal routes I (0°) 100.0%, II (90°) 100.0%, III (180°) 100.0%, IV (270°) 100.0%.

## Orientation bias

| model | E quarter-turn gap [95% CI] | relative | p | E half-turn gap [95% CI] | p | optimal-share quarter-turn gap | p | Friedman W (E) | E rel. range | E invariant |
|---|---|---|---|---|---|---|---|---|---|---|
| original | +18.74 [+16.89, +20.67] | +55.6% | 7.4e-96 | -0.32 [-0.69, +0.02] | 0.53 | -0.168 | 4.8e-34 | 0.380 | 41.1% | 32.3% |
| rotation-resistant | -0.25 [-0.54, +0.06] | -0.7% | 0.041 | -0.20 [-0.78, +0.40] | 0.85 | -0.004 | 0.49 | 0.001 | 11.8% | 54.3% |

Classical A* reference: quarter-turn gap +0.000, E relative range 0.22%.

## Between models (paired by configuration)

| quantity | difference | mean | share where the second is lower | p (Holm) |
|---|---|---|---|---|
| E_quarter_gap | rotation-resistant - original | -18.985 | 61.9% | 3.5e-90 |
| E_relative_range | rotation-resistant - original | -0.294 | 62.3% | 1.1e-99 |
| E_mean | rotation-resistant - original | -9.212 | 64.0% | 7.9e-102 |

![models_per_rotation](figures_models_test/models_per_rotation.png)
