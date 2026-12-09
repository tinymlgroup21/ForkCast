# T7. Full-state prediction on `heldout_seed`, `gbdt` one-shot from the root, errors standardized by replicate noise

Table `T7_full_state`. Written 2026-12-01T02:31:29Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Field groups (state fields on non-quantized endpoints, NLL on all main units, accuracy on endpoints with downstream labels)

|  | Fields | Parent copy error | Gradient-boosted trees error | Skill versus copy | Latent world model error | Latent world model skill versus copy | TabPFN one-shot error | TabPFN one-shot skill versus copy | TabPFN stepwise error | TabPFN stepwise skill versus copy | ForkCast error | ForkCast skill versus copy | ForkCast one-shot error | ForkCast one-shot skill versus copy | Fields skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| quality | 8 | 7.9568 | 1.5612 | 0.8038 | 1.7215 | 0.7836 | 1.4656 | 0.8158 | 3.6355 | 0.5431 | 2.1263 | 0.7328 | 1.9008 | 0.7611 | 0 |
| weights | 40 | 7.7468 | 2.0551 | 0.7347 | 20.7471 | -1.6782 | 2.1195 | 0.7264 | 3.3016 | 0.5738 | 4.8412 | 0.3751 | 4.4973 | 0.4195 | 0 |
| activations | 16 | 2.5112 | 1.6713 | 0.3345 | 2.0478 | 0.1845 | 1.4256 | 0.4323 | 1.9625 | 0.2185 | 2.0523 | 0.1828 | 1.8833 | 0.2500 | 0 |
| gradients | 8 | 0.3012 | 0.1423 | 0.5276 | 0.1577 | 0.4764 | 0.1204 | 0.6002 | 0.2413 | 0.1987 | 0.1570 | 0.4788 | 0.1396 | 0.5366 | 0 |
| sparsity | 8 | 14,532.7 | 25.8117 | 0.9982 | 719.1 | 0.9505 | 7.5839 | 0.9995 | 1.3737 | 0.9999 | 1.3737 | 0.9999 | 1.3737 | 0.9999 | 0 |
| nll | 4 | 9.2716 | 1.3424 | 0.8552 | 1.4560 | 0.8430 | 1.1434 | 0.8767 | 1.6432 | 0.8228 | 2.1181 | 0.7715 | 1.8011 | 0.8057 | 0 |
| downstream | 6 | 5.1556 | 1.4759 | 0.7137 | 1.5655 | 0.6963 | 1.3540 | 0.7374 | 1.3613 | 0.7360 | 1.9159 | 0.6284 | 1.6532 | 0.6793 | 0 |
| runtime | 3 | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_method_output) | n/a (no_data) | n/a (no_method_output) | n/a (no_data) | n/a (no_method_output) | n/a (no_data) | n/a (no_method_output) | n/a (no_data) | n/a (no_method_output) | 3, no data |

## Notes

- Error of a field: mean over units of |prediction - measurement| / sigma_f (spec section 8.7), per parent then averaged; group error: median over the fields of the group. The runtime fields are absent from the dataset.
- The sparsity group is deterministic given the program for pruned nodes, so a method that fills it by rule scores near zero error.
