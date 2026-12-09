## Predicted by `action_mean` (lowest `loso` MAE among full-coverage methods), triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 0 | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| prune then train | 4 | 0.6003 | 1.0000 | 0.1783 | 0.0252 |
| train then quant | 4 | 0.2926 | 0.0000 | 0.1994 | 0.0159 |
| train then prune | 4 | 0.3190 | 0.0000 | 0.1030 | 0.0423 |
