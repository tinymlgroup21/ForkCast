# T2f. Few-shot adaptation: per-parent effect MAE after k measured programs of every new checkpoint

Table `T2f_fewshot`. Written 2026-12-01T02:20:03Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `83b994dad910`.

- `new_family`: 1,611 main evaluation units on 58 parents, derived splits `new_family_k0`, `new_family_k1`, `new_family_k2`, `new_family_k4`, `new_family_k8`.
- `heldout_stage`: 582 main evaluation units on 18 parents, derived splits `heldout_stage_k0`, `heldout_stage_k1`, `heldout_stage_k2`, `heldout_stage_k4`, `heldout_stage_k8`.
- `heldout_size`: 1,431 main evaluation units on 54 parents, derived splits `heldout_size_k0`, `heldout_size_k1`, `heldout_size_k2`, `heldout_size_k4`, `heldout_size_k8`.

## New family: per-parent effect MAE on `d_c4`, `one_shot`, main evaluation units, nats per token, by shots per parent k

|  | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| noise floor | 0.0200 [0.0169, 0.0239] | 0.0200 [0.0169, 0.0239] | 0.0200 [0.0169, 0.0239] | 0.0200 [0.0169, 0.0239] | 0.0200 [0.0169, 0.0239] |
| main evaluation units | 1,611 | 1,611 | 1,611 | 1,611 | 1,611 |
| shots per parent | 0 | 1 | 2 | 4 | 8 |
| parent_copy | 0.2385 [0.2064, 0.2711] | 0.2385 [0.2064, 0.2711] | 0.2385 [0.2064, 0.2711] | 0.2385 [0.2064, 0.2711] | 0.2385 [0.2064, 0.2711] |
| program_mean | 0.3022 [0.2718, 0.3347] (1,293 of 1,611) | 0.3007 [0.2706, 0.3331] (1,293 of 1,611) | 0.2992 [0.2691, 0.3313] (1,293 of 1,611) | 0.2970 [0.2670, 0.3289] (1,293 of 1,611) | 0.2929 [0.2634, 0.3246] (1,293 of 1,611) |
| parent_copy on program_mean units | 0.2336 [0.2010, 0.2675] (1,293 of 1,293) | 0.2336 [0.2010, 0.2675] (1,293 of 1,293) | 0.2336 [0.2010, 0.2675] (1,293 of 1,293) | 0.2336 [0.2010, 0.2675] (1,293 of 1,293) | 0.2336 [0.2010, 0.2675] (1,293 of 1,293) |
| action_mean | 0.3127 [0.2957, 0.3313] | 0.3101 [0.2933, 0.3289] | 0.3078 [0.2910, 0.3264] | 0.3033 [0.2866, 0.3219] | 0.2947 [0.2784, 0.3130] |
| lookup | n/a (no_data) | 0.0666 [0.0314, 0.1077] (19 of 1,611) | 0.0478 [0.0239, 0.0731] (24 of 1,611) | 0.0434 [0.0223, 0.0667] (35 of 1,611) | 0.0443 [0.0298, 0.0593] (64 of 1,611) |
| parent_copy on lookup units | n/a (no_data) | 0.1501 [0.0806, 0.2209] (19 of 19) | 0.1215 [0.0750, 0.1695] (24 of 24) | 0.1335 [0.0705, 0.2082] (35 of 35) | 0.1224 [0.0738, 0.1807] (64 of 64) |
| gbdt | 0.1445 [0.1256, 0.1652] | 0.1025 [0.0853, 0.1215] | 0.0995 [0.0850, 0.1160] | 0.0798 [0.0671, 0.0939] | 0.0785 [0.0672, 0.0916] |
| scaling_law | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| parent_copy on scaling_law units | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| tabpfn | 0.2178 [0.1880, 0.2484] | 0.0784 [0.0644, 0.0946] | 0.0631 [0.0529, 0.0751] | 0.0540 [0.0463, 0.0629] | 0.0500 [0.0423, 0.0588] |
| latent_wm | 0.6113 [0.5581, 0.6670] | 0.2381 [0.2060, 0.2709] | 0.1720 [0.1531, 0.1933] | 0.1521 [0.1325, 0.1734] | 0.1355 [0.1203, 0.1518] |
| forkcast:effects:oneshot | 0.1680 [0.1469, 0.1908] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | 0.1111 [0.0965, 0.1259] |

## New family: change of the per-parent MAE against k = 0 (the method at k minus the same method at k = 0), paired over parents

|  | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| tabpfn: k minus k = 0 | -0.1394 [-0.1678, -0.1115] | -0.1547 [-0.1813, -0.1284] | -0.1639 [-0.1908, -0.1381] | -0.1678 [-0.1950, -0.1416] |
| gbdt: k minus k = 0 | -0.0420 [-0.0533, -0.0311] | -0.0449 [-0.0564, -0.0337] | -0.0646 [-0.0768, -0.0528] | -0.0659 [-0.0786, -0.0539] |

## New family: `tabpfn` minus `gbdt` at each k, paired over parents

|  | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| tabpfn minus gbdt | 0.0733 [0.0493, 0.0983] | -0.0241 [-0.0458, -0.0046] | -0.0365 [-0.0527, -0.0220] | -0.0259 [-0.0401, -0.0134] | -0.0285 [-0.0406, -0.0177] |

## Held-out stage: per-parent effect MAE on `d_c4`, `one_shot`, main evaluation units, nats per token, by shots per parent k

|  | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| noise floor | 0.0497 [0.0377, 0.0645] | 0.0497 [0.0377, 0.0645] | 0.0497 [0.0377, 0.0645] | 0.0497 [0.0377, 0.0645] | 0.0497 [0.0377, 0.0645] |
| main evaluation units | 582 | 582 | 582 | 582 | 582 |
| shots per parent | 0 | 1 | 2 | 4 | 8 |
| parent_copy | 0.7456 [0.6341, 0.8623] | 0.7456 [0.6341, 0.8623] | 0.7456 [0.6341, 0.8623] | 0.7456 [0.6341, 0.8623] | 0.7456 [0.6341, 0.8623] |
| program_mean | 0.5811 [0.4670, 0.7111] (383 of 582) | 0.5784 [0.4646, 0.7078] (383 of 582) | 0.5762 [0.4624, 0.7053] (383 of 582) | 0.5696 [0.4564, 0.6970] (383 of 582) | 0.5620 [0.4490, 0.6887] (383 of 582) |
| parent_copy on program_mean units | 0.7634 [0.6304, 0.9127] (383 of 383) | 0.7634 [0.6304, 0.9127] (383 of 383) | 0.7634 [0.6304, 0.9127] (383 of 383) | 0.7634 [0.6304, 0.9127] (383 of 383) | 0.7634 [0.6304, 0.9127] (383 of 383) |
| action_mean | 0.6039 [0.5065, 0.7053] | 0.6020 [0.5051, 0.7025] | 0.6001 [0.5034, 0.7001] | 0.5929 [0.4970, 0.6927] | 0.5857 [0.4900, 0.6856] |
| lookup | n/a (no_data) | 0.1741 [0.0689, 0.3012] (27 of 582) | 0.1864 [0.0911, 0.3068] (44 of 582) | 0.2127 [0.1352, 0.2911] (66 of 582) | 0.1383 [0.0898, 0.1921] (82 of 582) |
| parent_copy on lookup units | n/a (no_data) | 0.3914 [0.1709, 0.6306] (27 of 27) | 0.4882 [0.3067, 0.6995] (44 of 44) | 0.6361 [0.4630, 0.8126] (66 of 66) | 0.5553 [0.3997, 0.7197] (82 of 82) |
| gbdt | 0.4778 [0.3933, 0.5749] | 0.4052 [0.3296, 0.4913] | 0.3705 [0.3019, 0.4478] | 0.2735 [0.2187, 0.3385] | 0.2694 [0.2179, 0.3275] |
| scaling_law | 0.5530 [0.4557, 0.6504] (184 of 582) | 0.4884 [0.4126, 0.5686] (184 of 582) | 0.4708 [0.3963, 0.5499] (184 of 582) | 0.4181 [0.3470, 0.4913] (184 of 582) | 0.3464 [0.2789, 0.4220] (184 of 582) |
| parent_copy on scaling_law units | 1.0290 [0.8637, 1.1928] (184 of 184) | 1.0290 [0.8637, 1.1928] (184 of 184) | 1.0290 [0.8637, 1.1928] (184 of 184) | 1.0290 [0.8637, 1.1928] (184 of 184) | 1.0290 [0.8637, 1.1928] (184 of 184) |
| tabpfn | 0.4539 [0.3724, 0.5513] | 0.3068 [0.2455, 0.3781] | 0.2639 [0.2049, 0.3334] | 0.2364 [0.1807, 0.3021] | 0.2436 [0.1842, 0.3124] |
| latent_wm | 0.3822 [0.2964, 0.4853] | 0.2931 [0.2321, 0.3703] | 0.2812 [0.2175, 0.3634] | 0.2525 [0.1951, 0.3263] | 0.2531 [0.1900, 0.3373] |

## Held-out stage: change of the per-parent MAE against k = 0 (the method at k minus the same method at k = 0), paired over parents

|  | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| tabpfn: k minus k = 0 | -0.1470 [-0.1802, -0.1163] | -0.1900 [-0.2202, -0.1597] | -0.2174 [-0.2536, -0.1800] | -0.2103 [-0.2436, -0.1759] |
| gbdt: k minus k = 0 | -0.0726 [-0.1040, -0.0418] | -0.1073 [-0.1370, -0.0801] | -0.2043 [-0.2510, -0.1612] | -0.2084 [-0.2614, -0.1611] |

## Held-out stage: `tabpfn` minus `gbdt` at each k, paired over parents

|  | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| tabpfn minus gbdt | -0.0240 [-0.0343, -0.0116] | -0.0984 [-0.1235, -0.0752] | -0.1067 [-0.1247, -0.0880] | -0.0371 [-0.0656, -0.0116] | -0.0258 [-0.0641, 0.0098] |

## Held-out size: per-parent effect MAE on `d_c4`, `one_shot`, main evaluation units, nats per token, by shots per parent k

|  | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| noise floor | 0.0079 [0.0053, 0.0107] | 0.0079 [0.0053, 0.0107] | 0.0079 [0.0053, 0.0107] | 0.0079 [0.0053, 0.0107] | 0.0079 [0.0053, 0.0107] |
| main evaluation units | 1,431 | 1,431 | 1,431 | 1,431 | 1,431 |
| shots per parent | 0 | 1 | 2 | 4 | 8 |
| parent_copy | 0.3399 [0.2945, 0.3864] | 0.3399 [0.2945, 0.3864] | 0.3399 [0.2945, 0.3864] | 0.3399 [0.2945, 0.3864] | 0.3399 [0.2945, 0.3864] |
| program_mean | 0.2798 [0.2476, 0.3122] (1,078 of 1,431) | 0.2784 [0.2464, 0.3108] (1,078 of 1,431) | 0.2776 [0.2457, 0.3099] (1,078 of 1,431) | 0.2762 [0.2443, 0.3085] (1,078 of 1,431) | 0.2738 [0.2418, 0.3055] (1,078 of 1,431) |
| parent_copy on program_mean units | 0.3562 [0.3053, 0.4091] (1,078 of 1,078) | 0.3562 [0.3053, 0.4091] (1,078 of 1,078) | 0.3562 [0.3053, 0.4091] (1,078 of 1,078) | 0.3562 [0.3053, 0.4091] (1,078 of 1,078) | 0.3562 [0.3053, 0.4091] (1,078 of 1,078) |
| action_mean | 0.3325 [0.3103, 0.3566] | 0.3302 [0.3080, 0.3544] | 0.3279 [0.3058, 0.3520] | 0.3251 [0.3028, 0.3493] | 0.3195 [0.2974, 0.3437] |
| lookup | n/a (no_data) | 0.0460 [0.0229, 0.0743] (59 of 1,431) | 0.0376 [0.0234, 0.0528] (100 of 1,431) | 0.0539 [0.0349, 0.0752] (169 of 1,431) | 0.0490 [0.0334, 0.0673] (207 of 1,431) |
| parent_copy on lookup units | n/a (no_data) | 0.1925 [0.0885, 0.3146] (59 of 59) | 0.1813 [0.1140, 0.2592] (100 of 100) | 0.2331 [0.1620, 0.3196] (169 of 169) | 0.2020 [0.1504, 0.2645] (207 of 207) |
| gbdt | 0.1141 [0.0901, 0.1406] | 0.0875 [0.0688, 0.1079] | 0.0759 [0.0615, 0.0915] | 0.0655 [0.0518, 0.0812] | 0.0635 [0.0520, 0.0764] |
| scaling_law | 0.7526 [0.6356, 0.8864] (486 of 1,431) | 0.2670 [0.2196, 0.3228] (486 of 1,431) | 0.2537 [0.2075, 0.3066] (486 of 1,431) | 0.2243 [0.1928, 0.2605] (486 of 1,431) | 0.2134 [0.1816, 0.2497] (486 of 1,431) |
| parent_copy on scaling_law units | 0.4667 [0.3808, 0.5565] (486 of 486) | 0.4667 [0.3808, 0.5565] (486 of 486) | 0.4667 [0.3808, 0.5565] (486 of 486) | 0.4667 [0.3808, 0.5565] (486 of 486) | 0.4667 [0.3808, 0.5565] (486 of 486) |
| tabpfn | 0.0870 [0.0671, 0.1108] | 0.0627 [0.0493, 0.0777] | 0.0615 [0.0487, 0.0758] | 0.0418 [0.0336, 0.0509] | 0.0373 [0.0302, 0.0458] |
| latent_wm | 0.3958 [0.3650, 0.4255] | 0.1101 [0.0993, 0.1226] | 0.0994 [0.0907, 0.1093] | 0.0812 [0.0738, 0.0893] | 0.0845 [0.0768, 0.0934] |

## Held-out size: change of the per-parent MAE against k = 0 (the method at k minus the same method at k = 0), paired over parents

|  | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| tabpfn: k minus k = 0 | -0.0243 [-0.0354, -0.0151] | -0.0255 [-0.0361, -0.0167] | -0.0452 [-0.0612, -0.0320] | -0.0497 [-0.0659, -0.0363] |
| gbdt: k minus k = 0 | -0.0266 [-0.0338, -0.0196] | -0.0382 [-0.0503, -0.0265] | -0.0486 [-0.0618, -0.0360] | -0.0506 [-0.0658, -0.0366] |

## Held-out size: `tabpfn` minus `gbdt` at each k, paired over parents

|  | k = 0 | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|---|
| tabpfn minus gbdt | -0.0270 [-0.0358, -0.0190] | -0.0248 [-0.0338, -0.0155] | -0.0143 [-0.0214, -0.0074] | -0.0237 [-0.0325, -0.0159] | -0.0262 [-0.0326, -0.0202] |

## Notes

- An addition to the spec, not one of its tables. Development-split numbers only: the derived splits are built from the development splits, and no sealed unit is used.
- Shots: k measured units of every score parent moved to the training side, drawn from the parent's main units with one action in a fixed seeded order (scripts/fewshot/make_splits.py, results/v3_fewshot/shots.json). The shots of a smaller k are among the shots of every larger k. Inner folds follow the base split's rule on the derived training side, so the shot parents take part in the hyperparameter selection.
- Evaluation units: the base split's score units minus the shots of the largest k. Every column of a block scores the same units, and no shot is ever scored. So the k = 0 column is not the T2 cell: it scores the T2 units minus the shot units.
- Cell: per-parent effect MAE with the 95 percent parent bootstrap interval (spec section 8.1). Partial-coverage methods show their coverage as `available of evaluation units` and are followed by `parent_copy` on the same units. The noise floor row is the mean `tau_tie` over the evaluation parents (spec section 5.6) and is the same in every column.
- Difference blocks: the bootstrap of the per-parent difference over the parents both cells score (spec section 8.1, paired comparison). A negative value means a lower error than the reference: than k = 0 in the second block, than `gbdt` in the third.
- A `forkcast` row rests on one fine-tuning run per derived split. Fine-tuning on the GPU is not deterministic, and the parent bootstrap does not cover the spread between runs, which the build log's few-shot section measures on `new_family_k0`.
