## Predicted by `action_mean` (lowest `loso` MAE among full-coverage methods), pairs with both units scored on `heldout_seed`

|  | Pairs | MAE of predicted Omega | Sign agreement | Mean predicted Omega |
|---|---|---|---|---|
| prune then train versus train then prune | 4 | 0.2813 | 1.0000 | -0.3488 |
| prune then quant versus quant then prune | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| other (same multiset, three actions) | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) |

## Summary of the predicted Omega of `action_mean` on the same pairs

|  | Pairs | Mean | Median | Mean absolute | Share above noise | Share where the milder step first is better |
|---|---|---|---|---|---|---|
| prune then train versus train then prune | 4 | -0.3488 | -0.3488 | 0.3488 | 1.0000 | n/a (no_data) |
