# T5. Order effects Omega = d(A then B) - d(B then A), `d_c4`, nats per token

Table `T5_order_effects`. Written 2026-11-30T17:46:48Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Measured, all labelled train and val units

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 105 | -1.0548 | -0.4308 | 1.0551 | 0.8667 | 0.0127 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |  |
| other (same multiset, three actions) | 5 | 0.1333 | 0.0430 | 0.1333 | 0.4000 | n/a (no_data) |
|   by recovery kind: prune and LoRA | 68 | -0.9201 | -0.2849 | 0.9207 | 0.8382 | 0.0185 |
|   by recovery kind: prune and full fine-tuning | 37 | -1.3023 | -0.5501 | 1.3023 | 0.9189 | 0.0000 |
|   by stage: step4000 | 5 | -0.2379 | -0.1010 | 0.2379 | 1.0000 | 0.0000 |
|   by stage: step16000 | 6 | -0.5603 | -0.1434 | 0.5603 | 1.0000 | 0.0000 |
|   by stage: step64000 | 5 | -1.4293 | -1.4626 | 1.4293 | 0.8000 | 0.0000 |
|   by stage: step100000 | 4 | -0.2753 | -0.2849 | 0.2753 | 0.7500 | 0.0000 |
|   by stage: step120000 | 3 | -0.3782 | -0.4308 | 0.3917 | 0.6667 | 0.0000 |
|   by stage: step143000 | 24 | -0.9728 | -0.5619 | 0.9728 | 0.9167 | 0.0000 |
|   by stage: final | 45 | -1.4671 | -0.4476 | 1.4671 | 0.8444 | 0.0000 |
|   by size: 125m | 1 | -0.0284 | -0.0284 | 0.0284 | 1.0000 | n/a (no_data) |
|   by size: 135m | 1 | -0.0105 | -0.0105 | 0.0105 | 0.0000 | 0.0000 |
|   by size: 160m | 14 | -0.8873 | -0.5179 | 0.8873 | 0.9286 | 0.0000 |
|   by size: 1b0 | 1 | -0.4476 | -0.4476 | 0.4476 | 1.0000 | 0.0000 |
|   by size: 1b7 | 1 | -0.1999 | -0.1999 | 0.1999 | 1.0000 | 0.0000 |
|   by size: 1b9 | 1 | -0.9630 | -0.9630 | 0.9630 | 1.0000 | n/a (no_data) |
|   by size: 360m | 16 | -1.6304 | -0.4267 | 1.6304 | 0.7500 | 0.0000 |
|   by size: 410m | 34 | -0.8346 | -0.4379 | 0.8346 | 0.9706 | 0.0000 |
|   by size: 530m | 2 | -0.5854 | -0.5854 | 0.5854 | 0.5000 | 0.0000 |
|   by size: 560m | 1 | -0.0459 | -0.0459 | 0.0459 | 0.0000 | 0.0000 |
|   by size: 600m | 23 | -1.6142 | -0.4977 | 1.6142 | 0.9130 | 0.0000 |
|   by size: 70m | 10 | -0.3873 | -0.1673 | 0.3914 | 0.7000 | 0.1667 |

## Predicted by `tabpfn` (lowest `loso` MAE among full-coverage methods), pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 6 | 0.0642 | 1.0000 | -0.1779 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `tabpfn` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 6 | -0.1779 | -0.1503 | 0.1779 | 0.8333 | n/a (no_data) |

## Predicted by `gbdt:with_history`, pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 6 | 0.0591 | 1.0000 | -0.2272 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `gbdt:with_history` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 6 | -0.2272 | -0.1744 | 0.2272 | 1.0000 | n/a (no_data) |

## Predicted by `forkcast:effects`, pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 6 | 0.1429 | 1.0000 | -0.2475 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `forkcast:effects` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 6 | -0.2475 | -0.0503 | 0.2475 | 0.8333 | n/a (no_data) |

## Predicted by `forkcast`, pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 6 | 0.0874 | 1.0000 | -0.2145 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `forkcast` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 6 | -0.2145 | -0.0800 | 0.2145 | 0.8333 | n/a (no_data) |

## Predicted by `forkcast:effects:oneshot`, pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 6 | 0.0703 | 1.0000 | -0.1938 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `forkcast:effects:oneshot` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 6 | -0.1938 | -0.1505 | 0.1938 | 0.8333 | n/a (no_data) |

## Predicted by `forkcast:oneshot`, pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 6 | 0.0713 | 1.0000 | -0.2114 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `forkcast:oneshot` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 6 | -0.2114 | -0.1678 | 0.2114 | 0.6667 | n/a (no_data) |

## Notes

- The second row is empty by construction: no registered program quantizes before another action (spec section 2.2).
- Share above noise: share of pairs with |Omega| above `tau_90` of the parent (spec section 5.6), to be read against the 10 percent expected under pure noise.
- Milder step first: the single action with the smaller single-action `d_c4` on the same parent is the milder one; the share counts pairs where the ordering with that action first has the lower effect, over pairs where both single-action units exist and differ.
- Blocks `predicted: <method>` score the methods of `tables.predicted_methods` in the config on the same pairs, whatever their `loso` error. A method without a one-shot `d_c4` file on `heldout_seed` shows `no_method_output`.
