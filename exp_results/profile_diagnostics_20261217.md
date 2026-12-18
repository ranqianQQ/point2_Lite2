# chameleon: profile diagnostics

Sample standard deviations across splits; accuracy and F1 are in percent. Attention and gradient metrics are summarized per split, not pooled over nodes.

| Mode | Splits | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|---:|
| Stats | 10 | 48.4270 ± 3.7714 (n=10) | 42.7883 ± 3.6128 (n=10) |
| Profile-Tanh | 10 | 48.0337 ± 5.0614 (n=10) | 42.4256 ± 6.3890 (n=10) |
| Profile-Linear | 10 | 45.2809 ± 5.2781 (n=10) | 39.5806 ± 4.1891 (n=10) |
| Profile-NoGlobal | 10 | 46.5169 ± 5.3938 (n=10) | 40.3580 ± 4.3463 (n=10) |

## Matched differences

Candidate minus reference, in percentage points: mean ± paired sample SD; 95% paired t interval. Only equal split hashes and seeds are included.

| Comparison | Accuracy Δ ± SD; 95% CI | Macro-F1 Δ ± SD; 95% CI |
|---|---:|---:|
| Profile-Tanh − Stats | -0.39 ± 3.81; [-3.12, +2.33] (n=10) | -0.36 ± 5.74; [-4.47, +3.74] (n=10) |
| Profile-Linear − Stats | -3.15 ± 3.47; [-5.62, -0.67] (n=10) | -3.21 ± 4.01; [-6.08, -0.34] (n=10) |
| Profile-NoGlobal − Stats | -1.91 ± 5.07; [-5.54, +1.72] (n=10) | -2.43 ± 4.80; [-5.87, +1.00] (n=10) |
| Profile-Linear − Profile-Tanh | -2.75 ± 2.67; [-4.66, -0.84] (n=10) | -2.84 ± 5.36; [-6.68, +0.99] (n=10) |
| Profile-NoGlobal − Profile-Tanh | -1.52 ± 4.32; [-4.61, +1.57] (n=10) | -2.07 ± 5.86; [-6.26, +2.13] (n=10) |

## Structural attention at the validation-best checkpoint

All-node topology summaries exclude nodes without active relations; TV, entropy and top-1 change below use nodes with at least two active relations. Statistics are descriptive and do not use labels. `—` means unavailable.

| Mode | Scale | Raw mean | Raw SD | Raw min | Raw max | Transformed SD | Bias SD | Centered bias SD | Relative bias SD | TV | Top-1 change | Entropy before → after | Max weight before → after |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stats | — | — | — | — | — | — | — | — | — | — | — | — → — | — → — |
| Profile-Tanh | 0.7274 ± 0.1266 (n=10) | -0.0812 ± 0.2832 (n=10) | 0.0506 ± 0.1373 (n=10) | -0.2228 ± 0.6757 (n=10) | 0.0266 ± 0.0576 (n=10) | 0.0299 ± 0.0721 (n=10) | 0.0218 ± 0.0539 (n=10) | 0.0156 ± 0.0387 (n=10) | 0.0071 ± 0.0172 (n=10) | 0.0023 ± 0.0044 (n=10) | 0.0053 ± 0.0094 (n=10) | 1.3793 ± 0.4214 (n=10) → 1.3788 ± 0.4227 (n=10) | 0.5074 ± 0.1235 (n=10) → 0.5073 ± 0.1233 (n=10) |
| Profile-Linear | 0.7831 ± 0.0924 (n=10) | -0.9418 ± 2.1654 (n=10) | 0.4279 ± 0.9435 (n=10) | -2.2170 ± 4.9746 (n=10) | -0.0685 ± 0.3062 (n=10) | 0.4279 ± 0.9435 (n=10) | 0.3828 ± 0.8732 (n=10) | 0.2782 ± 0.6355 (n=10) | 0.1221 ± 0.2726 (n=10) | 0.0529 ± 0.1062 (n=10) | 0.0801 ± 0.1470 (n=10) | 1.2760 ± 0.2884 (n=10) → 1.2495 ± 0.3113 (n=10) | 0.5370 ± 0.0985 (n=10) → 0.5412 ± 0.0998 (n=10) |
| Profile-NoGlobal | 0.7557 ± 0.0954 (n=10) | -0.0421 ± 0.1075 (n=10) | 0.0250 ± 0.0487 (n=10) | -0.1222 ± 0.2691 (n=10) | 0.0114 ± 0.0480 (n=10) | 0.0232 ± 0.0433 (n=10) | 0.0181 ± 0.0363 (n=10) | 0.0128 ± 0.0254 (n=10) | 0.0063 ± 0.0129 (n=10) | 0.0041 ± 0.0087 (n=10) | 0.0151 ± 0.0376 (n=10) | 1.6282 ± 0.3338 (n=10) → 1.6266 ± 0.3344 (n=10) | 0.4358 ± 0.1023 (n=10) → 0.4368 ± 0.1026 (n=10) |

## Parameter and gradient norms

Gradient norms are from the training forward/backward at the indicated epoch; parameters are measured at the validation-best checkpoint. NoGlobal intentionally disconnects the profile network, so missing gradients are expected.

| Mode | Parameter | Best-checkpoint parameter norm | First-epoch gradient norm | Best-epoch gradient norm |
|---|---|---:|---:|---:|
| Profile-Tanh | profile.0.weight | 0.0298 ± 0.0593 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.625e-08 ± 3.371e-08 (n=10) |
| Profile-Tanh | profile.0.bias | 0.0034 ± 0.0070 (n=10) | 0.0000 ± 0.0000 (n=10) | 5.847e-10 ± 1.198e-09 (n=10) |
| Profile-Tanh | profile.2.weight | 0.2703 ± 0.3268 (n=10) | 0.0000 ± 0.0000 (n=10) | 8.978e-10 ± 2.651e-09 (n=10) |
| Profile-Tanh | profile.2.bias | 0.0429 ± 0.0518 (n=10) | 0.0000 ± 0.0000 (n=10) | 6.996e-08 ± 2.120e-07 (n=10) |
| Profile-Tanh | profile_hidden.weight | 0.1725 ± 0.1694 (n=10) | 0.0000 ± 0.0000 (n=10) | 5.738e-04 ± 9.618e-04 (n=10) |
| Profile-Tanh | profile_hidden.bias | 0.0226 ± 0.0333 (n=10) | 0.0000 ± 0.0000 (n=10) | 2.543e-05 ± 7.811e-05 (n=10) |
| Profile-Tanh | profile_output.weight | 0.0633 ± 0.1025 (n=10) | 0.0000 ± 0.0000 (n=10) | 5.921e-04 ± 0.0012 (n=10) |
| Profile-Tanh | profile_output.bias | 0.0077 ± 0.0189 (n=10) | 0.0000 ± 0.0000 (n=10) | 7.767e-05 ± 2.289e-04 (n=10) |
| Profile-Tanh | structure_scale | 0.7274 ± 0.1266 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.763e-04 ± 3.639e-04 (n=10) |
| Profile-Linear | profile.0.weight | 0.0126 ± 0.0248 (n=10) | 0.0000 ± 0.0000 (n=10) | 5.620e-09 ± 1.641e-08 (n=10) |
| Profile-Linear | profile.0.bias | 0.0014 ± 0.0028 (n=10) | 0.0000 ± 0.0000 (n=10) | 2.617e-10 ± 7.782e-10 (n=10) |
| Profile-Linear | profile.2.weight | 0.1976 ± 0.2330 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.856e-10 ± 5.431e-10 (n=10) |
| Profile-Linear | profile.2.bias | 0.0321 ± 0.0388 (n=10) | 0.0000 ± 0.0000 (n=10) | 4.542e-09 ± 1.070e-08 (n=10) |
| Profile-Linear | profile_hidden.weight | 0.3564 ± 0.3877 (n=10) | 0.0000 ± 0.0000 (n=10) | 0.0040 ± 0.0092 (n=10) |
| Profile-Linear | profile_hidden.bias | 0.0241 ± 0.0302 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.375e-05 ± 3.458e-05 (n=10) |
| Profile-Linear | profile_output.weight | 0.2011 ± 0.2761 (n=10) | 0.0000 ± 0.0000 (n=10) | 0.0017 ± 0.0031 (n=10) |
| Profile-Linear | profile_output.bias | 2.038e-05 ± 3.305e-05 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.109e-09 ± 1.743e-09 (n=10) |
| Profile-Linear | structure_scale | 0.7831 ± 0.0924 (n=10) | 0.0000 ± 0.0000 (n=10) | 0.0012 ± 0.0028 (n=10) |
| Profile-NoGlobal | profile.0.weight | 3.2684 ± 0.0298 (n=10) | — | — |
| Profile-NoGlobal | profile.0.bias | 0.3117 ± 0.0323 (n=10) | — | — |
| Profile-NoGlobal | profile.2.weight | 3.2657 ± 0.0450 (n=10) | — | — |
| Profile-NoGlobal | profile.2.bias | 0.5449 ± 0.0625 (n=10) | — | — |
| Profile-NoGlobal | profile_hidden.weight | 0.1300 ± 0.1005 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.359e-04 ± 1.910e-04 (n=10) |
| Profile-NoGlobal | profile_hidden.bias | 0.0131 ± 0.0128 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.597e-06 ± 2.244e-06 (n=10) |
| Profile-NoGlobal | profile_output.weight | 0.0573 ± 0.0624 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.630e-04 ± 2.452e-04 (n=10) |
| Profile-NoGlobal | profile_output.bias | 0.0052 ± 0.0093 (n=10) | 0.0000 ± 0.0000 (n=10) | 2.216e-06 ± 3.235e-06 (n=10) |
| Profile-NoGlobal | structure_scale | 0.7557 ± 0.0954 (n=10) | 0.0000 ± 0.0000 (n=10) | 1.906e-05 ± 3.028e-05 (n=10) |

## Splits 3 and 7

| Split | Mode | Accuracy (%) | Macro-F1 (%) | Test predictions by class | Scale | TV (multiple relations) | Top-1 change |
|---:|---|---:|---:|---|---:|---:|---:|
| 3 | Stats | 47.1910 | 41.2858 | [62, 17, 64, 14, 21] | — | — | — |
| 3 | Profile-Tanh | 42.1348 | 28.8443 | [74, 2, 60, 0, 42] | 0.8751 | 0.0002 | 0.0000 |
| 3 | Profile-Linear | 43.2584 | 37.2727 | [56, 20, 57, 30, 15] | 0.9278 | 0.3068 | 0.3562 |
| 3 | Profile-NoGlobal | 44.3820 | 39.8774 | [55, 19, 54, 28, 22] | 0.6309 | 0.0041 | 0.0022 |
| 7 | Stats | 47.7528 | 43.5776 | [55, 3, 75, 21, 24] | — | — | — |
| 7 | Profile-Tanh | 39.8876 | 35.1417 | [51, 2, 73, 35, 17] | 0.6375 | 0.0030 | 0.0079 |
| 7 | Profile-Linear | 37.6404 | 33.6318 | [50, 4, 73, 33, 18] | 0.6715 | 0.0183 | 0.0449 |
| 7 | Profile-NoGlobal | 35.9551 | 32.0242 | [51, 3, 68, 40, 16] | 0.5818 | 0.0037 | 0.0034 |
