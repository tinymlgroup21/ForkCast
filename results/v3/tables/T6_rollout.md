# T6. Rollout versus one-shot, `d_c4`, main units, per-parent MAE

Table `T6_rollout`. Written 2026-12-01T02:31:10Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Split `heldout_seed`, method `gbdt`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0523 [0.0383, 0.0674] | 0.0506 [0.0349, 0.0680] | 0.0506 [0.0349, 0.0680] (378 of 378) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.0791 [0.0542, 0.1082] | 0.0897 [0.0651, 0.1147] | 0.0577 [0.0432, 0.0729] (345 of 345) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0573 [0.0426, 0.0774] | 0.0912 [0.0712, 0.1146] | 0.0318 [0.0216, 0.0448] (208 of 208) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0463 [0.0290, 0.0726] | 0.0772 [0.0612, 0.0964] | 0.0071 [0.0045, 0.0105] (72 of 72) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`: standardized full-state error of the `gbdt` rollout after each step, non-quantized intermediate nodes (median over the fields of the group)

|  | quality | weights | activations | gradients | sparsity | nll |
|---|---|---|---|---|---|---|
| Step 1 | 1.7799 | 1.4231 | 1.4502 | 0.1896 | 0.2849 | 1.4437 |
| Step 2 | 2.1303 | 2.7378 | 1.6737 | 0.1617 | 2.9073 | 2.1752 |
| Step 3 | 1.5936 | 2.9043 | 1.6556 | 0.0922 | 3.6668 | 1.4621 |

## Split `heldout_seed`, method `parent_copy`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.3595 [0.2872, 0.4342] | 0.3595 [0.2872, 0.4342] | 0.3595 [0.2872, 0.4342] (378 of 378) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.5395 [0.4259, 0.6601] | 0.5395 [0.4259, 0.6601] | 0.4238 [0.3310, 0.5274] (345 of 345) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.4060 [0.3332, 0.4901] | 0.4060 [0.3332, 0.4901] | 0.2177 [0.1725, 0.2671] (208 of 208) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.2786 [0.2095, 0.3588] | 0.2786 [0.2095, 0.3588] | 0.0306 [0.0152, 0.0515] (72 of 72) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`, method `latent_wm`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0562 [0.0407, 0.0727] | 0.0562 [0.0407, 0.0727] | 0.0562 [0.0407, 0.0727] (378 of 378) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.0794 [0.0565, 0.1058] | 0.0794 [0.0565, 0.1058] | 0.0674 [0.0478, 0.0878] (345 of 345) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0574 [0.0390, 0.0798] | 0.0574 [0.0390, 0.0798] | 0.0463 [0.0329, 0.0619] (208 of 208) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0364 [0.0233, 0.0526] | 0.0364 [0.0233, 0.0526] | 0.0388 [0.0293, 0.0499] (72 of 72) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`, method `tabpfn`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0408 [0.0287, 0.0543] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.0597 [0.0425, 0.0779] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0443 [0.0288, 0.0651] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0352 [0.0226, 0.0540] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`, method `tabpfn:stepwise`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0573 [0.0386, 0.0778] | 0.0573 [0.0386, 0.0778] | 0.0573 [0.0386, 0.0778] (378 of 378) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.0958 [0.0687, 0.1274] | 0.0958 [0.0687, 0.1274] | 0.0336 [0.0214, 0.0483] (345 of 345) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0811 [0.0561, 0.1100] | 0.0811 [0.0561, 0.1100] | 0.0142 [0.0093, 0.0208] (208 of 208) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0548 [0.0421, 0.0694] | 0.0548 [0.0421, 0.0694] | 0.0039 [0.0018, 0.0069] (72 of 72) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`: standardized full-state error of the `tabpfn:stepwise` rollout after each step, non-quantized intermediate nodes (median over the fields of the group)

|  | quality | weights | activations | gradients | sparsity | nll |
|---|---|---|---|---|---|---|
| Step 1 | 3.1772 | 2.3384 | 1.7894 | 0.2652 | 0.6920 | 1.5027 |
| Step 2 | 5.0809 | 4.2035 | 2.2848 | 0.2738 | 2.0324 | 2.7531 |
| Step 3 | 3.2273 | 4.2593 | 2.2351 | 0.1728 | 2.5347 | 1.1377 |

## Split `heldout_seed`, method `forkcast:effects`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0755 [0.0563, 0.0946] | 0.0755 [0.0563, 0.0946] | 0.0761 [0.0568, 0.0956] (378 of 378) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.1833 [0.1528, 0.2128] | 0.1833 [0.1528, 0.2128] | 0.0524 [0.0408, 0.0653] (345 of 345) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.2638 [0.2192, 0.3067] | 0.2638 [0.2192, 0.3067] | 0.0233 [0.0178, 0.0294] (208 of 208) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.2778 [0.2132, 0.3431] | 0.2778 [0.2132, 0.3431] | 0.0079 [0.0021, 0.0161] (72 of 72) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`, method `forkcast:effects:oneshot`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0722 [0.0533, 0.0949] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.0938 [0.0692, 0.1237] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0713 [0.0530, 0.0987] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0550 [0.0350, 0.0851] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`, method `forkcast`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0945 [0.0682, 0.1221] | 0.0945 [0.0682, 0.1221] | 0.0939 [0.0675, 0.1209] (378 of 378) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.1247 [0.0932, 0.1592] | 0.1247 [0.0932, 0.1592] | 0.0706 [0.0537, 0.0880] (345 of 345) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0842 [0.0668, 0.1053] | 0.0842 [0.0668, 0.1053] | 0.0388 [0.0306, 0.0484] (208 of 208) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0590 [0.0417, 0.0817] | 0.0590 [0.0417, 0.0817] | 0.0111 [0.0038, 0.0217] (72 of 72) | 0.0225 [0.0172, 0.0289] |

## Split `heldout_seed`: standardized full-state error of the `forkcast` rollout after each step, non-quantized intermediate nodes (median over the fields of the group)

|  | quality | weights | activations | gradients | sparsity | nll |
|---|---|---|---|---|---|---|
| Step 1 | 2.4347 | 3.3030 | 1.7681 | 0.2097 | 0.6920 | 2.4634 |
| Step 2 | 2.4364 | 5.3560 | 2.4973 | 0.1528 | 2.0324 | 2.7355 |
| Step 3 | 1.5426 | 5.9529 | 2.1800 | 0.0555 | 2.5347 | 1.2757 |

## Split `heldout_seed`, method `forkcast:oneshot`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 378 | 0.0741 [0.0580, 0.0929] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 345 | 0.0991 [0.0769, 0.1248] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 208 | 0.0745 [0.0594, 0.0921] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 72 | 0.0719 [0.0564, 0.0882] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |

## Split `loso`, method `gbdt`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 2,037 | 0.0727 [0.0614, 0.0841] | 0.0762 [0.0629, 0.0899] | 0.0762 [0.0629, 0.0899] (2037 of 2037) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 1,843 | 0.1055 [0.0852, 0.1267] | 0.1130 [0.0928, 0.1340] | 0.0642 [0.0535, 0.0755] (1733 of 1843) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 1,077 | 0.0797 [0.0676, 0.0920] | 0.1034 [0.0893, 0.1178] | 0.0351 [0.0287, 0.0425] (988 of 1077) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 393 | 0.0644 [0.0530, 0.0781] | 0.0920 [0.0792, 0.1068] | 0.0102 [0.0077, 0.0137] (357 of 393) | 0.0225 [0.0171, 0.0289] |

## Split `loso`: standardized full-state error of the `gbdt` rollout after each step, non-quantized intermediate nodes (median over the fields of the group)

|  | quality | weights | activations | gradients | sparsity | nll |
|---|---|---|---|---|---|---|
| Step 1 | 1.9632 | 1.4374 | 1.5292 | 0.1664 | 0.8610 | 1.7570 |
| Step 2 | 2.6197 | 2.7782 | 2.0251 | 0.1768 | 3.1856 | 2.7637 |
| Step 3 | 2.0413 | 3.1282 | 2.2578 | 0.0907 | 4.6974 | 1.8706 |

## Split `loso`, method `parent_copy`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 2,037 | 0.3696 [0.3343, 0.4064] | 0.3696 [0.3343, 0.4064] | 0.3696 [0.3343, 0.4064] (2037 of 2037) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 1,843 | 0.5282 [0.4753, 0.5816] | 0.5282 [0.4753, 0.5816] | 0.3996 [0.3586, 0.4413] (1733 of 1843) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 1,077 | 0.4293 [0.3873, 0.4705] | 0.4293 [0.3873, 0.4705] | 0.2301 [0.1986, 0.2604] (988 of 1077) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 393 | 0.3400 [0.3011, 0.3798] | 0.3400 [0.3011, 0.3798] | 0.0301 [0.0236, 0.0381] (357 of 393) | 0.0225 [0.0171, 0.0289] |

## Split `loso`, method `latent_wm`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 2,037 | 0.1052 [0.0881, 0.1223] | 0.1052 [0.0881, 0.1223] | 0.1052 [0.0881, 0.1223] (2037 of 2037) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 1,843 | 0.1154 [0.0926, 0.1404] | 0.1154 [0.0926, 0.1404] | 0.1082 [0.0875, 0.1305] (1733 of 1843) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 1,077 | 0.0793 [0.0662, 0.0930] | 0.0793 [0.0662, 0.0930] | 0.0784 [0.0661, 0.0909] (988 of 1077) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 393 | 0.0697 [0.0582, 0.0831] | 0.0697 [0.0582, 0.0831] | 0.0640 [0.0559, 0.0733] (357 of 393) | 0.0225 [0.0171, 0.0289] |

## Split `loso`, method `tabpfn`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 2,037 | 0.0642 [0.0543, 0.0745] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 1,843 | 0.0864 [0.0716, 0.1026] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 1,077 | 0.0682 [0.0564, 0.0800] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 393 | 0.0582 [0.0471, 0.0719] | n/a (no_method_output) | n/a (no_method_output) | 0.0225 [0.0171, 0.0289] |

## Split `loso`, method `tabpfn:stepwise`

|  | Units | One-shot | Rollout | Last step from measured state | Noise floor |
|---|---|---|---|---|---|
| Length 1 | 2,037 | 0.0671 [0.0562, 0.0779] | 0.0671 [0.0562, 0.0779] | 0.0671 [0.0562, 0.0779] (2037 of 2037) | 0.0225 [0.0172, 0.0289] |
| Length 2 | 1,843 | 0.1342 [0.1149, 0.1533] | 0.1342 [0.1149, 0.1533] | 0.0444 [0.0355, 0.0543] (1733 of 1843) | 0.0225 [0.0172, 0.0289] |
| Length 3 | 1,077 | 0.1343 [0.1178, 0.1519] | 0.1343 [0.1178, 0.1519] | 0.0213 [0.0169, 0.0263] (988 of 1077) | 0.0225 [0.0172, 0.0289] |
| Length 4 | 393 | 0.1272 [0.1110, 0.1447] | 0.1272 [0.1110, 0.1447] | 0.0062 [0.0042, 0.0088] (357 of 393) | 0.0225 [0.0171, 0.0289] |

## Split `loso`: standardized full-state error of the `tabpfn:stepwise` rollout after each step, non-quantized intermediate nodes (median over the fields of the group)

|  | quality | weights | activations | gradients | sparsity | nll |
|---|---|---|---|---|---|---|
| Step 1 | 3.1693 | 3.1708 | 2.0498 | 0.2634 | 0.7126 | 1.5622 |
| Step 2 | 4.7556 | 5.3988 | 2.5904 | 0.3454 | 2.2553 | 4.0631 |
| Step 3 | 3.3725 | 5.7333 | 2.7241 | 0.2145 | 2.4356 | 3.0127 |

## Notes

- For length 1 the rollout and last-step cells of `gbdt` apply the same one-step model to the same measured root and are identical; the one-shot cell comes from the one-shot model fitted on units of every length (spec section 9.6). For `parent_copy` the three cells are identical.
- The last-step column uses only units with `avail_last_step_measured` true and states the count.
- `latent_wm`, `tabpfn:stepwise`, `forkcast:effects` and `forkcast` are stepwise world models: their one-shot cell is their rollout from the measured root, so the one-shot and rollout cells are identical, and for length 1 all three cells are.
- `tabpfn` is the one-shot TabPFN of spec section 6.6, fitted on units of every length. Only its one-shot cell is filled. Its one-shot cell against the rollout cell of `tabpfn:stepwise`, which applies TabPFN one-step models with the same features and package, is the test of stepwise prediction for TabPFN.
- `forkcast:effects:oneshot` and `forkcast:oneshot` are separate one-shot models that read the whole program in one prompt, not a rollout. Only their one-shot cell is filled. Their one-shot cell against the rollout cell of `forkcast:effects` and `forkcast` is the test of stepwise prediction, with the same base model, adapter settings, state text and sampling.
