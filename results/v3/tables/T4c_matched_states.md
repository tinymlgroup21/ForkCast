# T4c. Matched states: step effects of transitions with the same action and the closest source states

Table `T4c_matched_states`. Written 2026-11-29T23:20:26Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Full-state distance, by action type (matched pairs are the lowest 5 percent of distances per action)

|  | Transitions | Pairs | Matched pairs | Matched gap | Random gap | sqrt(2) x noise floor | Matched over random |
|---|---|---|---|---|---|---|---|
| prune | 2,310 | 457,092 | 22,852 | 0.2098 | 0.4797 | 0.0318 | 0.4373 |
| quant | 2,459 | 713,886 | 35,692 | 0.0292 | 0.0494 | 0.0318 | 0.5905 |
| train | 3,243 | 532,885 | 26,641 | 0.1012 | 0.5203 | 0.0318 | 0.1945 |

## Full-state distance, by canonical action

|  | Transitions | Matched pairs | Matched gap | Random gap | Pairs dropped (under 60 fields) |
|---|---|---|---|---|---|
| {"act_order": true, "bits": 4, "method": "gptq", "op": "quant"} | 904 | 20,407 | 0.0313 | 0.0474 | 0 |
| {"budget": 1, "kind": "lora", "op": "train", "rank": 16} | 593 | 8,776 | 0.1330 | 0.4890 | 0 |
| {"method": "wanda", "op": "prune", "sparsity": 0.5} | 529 | 6,982 | 0.2231 | 0.4532 | 0 |
| {"bits": 4, "method": "rtn", "op": "quant"} | 462 | 5,324 | 0.0742 | 0.1468 | 0 |
| {"act_order": true, "bits": 6, "method": "gptq", "op": "quant"} | 391 | 3,812 | 0.0017 | 0.0031 | 0 |
| {"method": "sparsegpt", "op": "prune", "sparsity": "2:4"} | 385 | 3,696 | 0.2756 | 0.6811 | 0 |
| {"method": "sparsegpt", "op": "prune", "sparsity": 0.5} | 371 | 3,431 | 0.2470 | 0.5380 | 0 |
| {"bits": 8, "method": "rtn", "op": "quant"} | 363 | 3,285 | 0.0004 | 0.0009 | 0 |
| {"method": "wanda", "op": "prune", "sparsity": 0.3} | 359 | 3,213 | 0.0580 | 0.0910 | 0 |
| {"method": "wanda", "op": "prune", "sparsity": "2:4"} | 341 | 2,898 | 0.3344 | 0.9279 | 0 |
| {"act_order": true, "bits": 8, "method": "gptq", "op": "quant"} | 339 | 2,864 | 0.0002 | 0.0003 | 0 |
| {"method": "sparsegpt", "op": "prune", "sparsity": 0.3} | 325 | 2,632 | 0.0816 | 0.1723 | 0 |
| {"budget": 1, "kind": "ft", "op": "train", "r": 0.1} | 323 | 2,600 | 0.0676 | 0.6167 | 0 |
| {"budget": 1, "kind": "ft", "op": "train", "r": 0.3} | 287 | 2,052 | 0.1164 | 0.6495 | 0 |
| {"budget": 0.5, "kind": "lora", "op": "train", "rank": 8} | 282 | 1,981 | 0.0802 | 0.4508 | 0 |
| {"budget": 0.5, "kind": "lora", "op": "train", "rank": 16} | 278 | 1,925 | 0.0774 | 0.4767 | 0 |
| {"budget": 0.5, "kind": "ft", "op": "train", "r": 0.1} | 274 | 1,870 | 0.1084 | 0.6419 | 0 |
| {"budget": 1, "kind": "lora", "op": "train", "rank": 32} | 266 | 1,762 | 0.0851 | 0.5028 | 0 |
| {"budget": 0.5, "kind": "lora", "op": "train", "rank": 32} | 263 | 1,722 | 0.0788 | 0.5407 | 0 |
| {"budget": 0.5, "kind": "ft", "op": "train", "r": 0.3} | 258 | 1,657 | 0.0975 | 0.6281 | 0 |
| {"budget": 1, "kind": "lora", "op": "train", "rank": 8} | 257 | 1,644 | 0.0632 | 0.3888 | 0 |
| {"budget": 1, "kind": "cpt", "op": "train"} | 162 | 652 | 0.0796 | 0.1917 | 0 |

## Reduced-state distance, by action type (matched pairs are the lowest 5 percent of distances per action)

|  | Transitions | Pairs | Matched pairs | Matched gap | Random gap | sqrt(2) x noise floor | Matched over random |
|---|---|---|---|---|---|---|---|
| prune | 2,310 | 457,092 | 22,852 | 0.3615 | 0.4797 | 0.0318 | 0.7536 |
| quant | 2,459 | 713,886 | 35,692 | 0.0514 | 0.0494 | 0.0318 | 1.0408 |
| train | 3,243 | 532,885 | 26,641 | 0.1117 | 0.5203 | 0.0318 | 0.2147 |

## Reduced-state distance, by canonical action

|  | Transitions | Matched pairs | Matched gap | Random gap | Pairs dropped (under 60 fields) |
|---|---|---|---|---|---|
| {"act_order": true, "bits": 4, "method": "gptq", "op": "quant"} | 904 | 20,407 | 0.0515 | 0.0474 | 0 |
| {"budget": 1, "kind": "lora", "op": "train", "rank": 16} | 593 | 8,776 | 0.1201 | 0.4890 | 0 |
| {"method": "wanda", "op": "prune", "sparsity": 0.5} | 529 | 6,982 | 0.3734 | 0.4532 | 0 |
| {"bits": 4, "method": "rtn", "op": "quant"} | 462 | 5,324 | 0.1450 | 0.1468 | 0 |
| {"act_order": true, "bits": 6, "method": "gptq", "op": "quant"} | 391 | 3,812 | 0.0026 | 0.0031 | 0 |
| {"method": "sparsegpt", "op": "prune", "sparsity": "2:4"} | 385 | 3,696 | 0.4889 | 0.6811 | 0 |
| {"method": "sparsegpt", "op": "prune", "sparsity": 0.5} | 371 | 3,431 | 0.4083 | 0.5380 | 0 |
| {"bits": 8, "method": "rtn", "op": "quant"} | 363 | 3,285 | 0.0005 | 0.0009 | 0 |
| {"method": "wanda", "op": "prune", "sparsity": 0.3} | 359 | 3,213 | 0.0925 | 0.0910 | 0 |
| {"method": "wanda", "op": "prune", "sparsity": "2:4"} | 341 | 2,898 | 0.6012 | 0.9279 | 0 |
| {"act_order": true, "bits": 8, "method": "gptq", "op": "quant"} | 339 | 2,864 | 0.0002 | 0.0003 | 0 |
| {"method": "sparsegpt", "op": "prune", "sparsity": 0.3} | 325 | 2,632 | 0.1546 | 0.1723 | 0 |
| {"budget": 1, "kind": "ft", "op": "train", "r": 0.1} | 323 | 2,600 | 0.0702 | 0.6167 | 0 |
| {"budget": 1, "kind": "ft", "op": "train", "r": 0.3} | 287 | 2,052 | 0.1209 | 0.6495 | 0 |
| {"budget": 0.5, "kind": "lora", "op": "train", "rank": 8} | 282 | 1,981 | 0.1094 | 0.4508 | 0 |
| {"budget": 0.5, "kind": "lora", "op": "train", "rank": 16} | 278 | 1,925 | 0.1206 | 0.4767 | 0 |
| {"budget": 0.5, "kind": "ft", "op": "train", "r": 0.1} | 274 | 1,870 | 0.0984 | 0.6419 | 0 |
| {"budget": 1, "kind": "lora", "op": "train", "rank": 32} | 266 | 1,762 | 0.1186 | 0.5028 | 0 |
| {"budget": 0.5, "kind": "lora", "op": "train", "rank": 32} | 263 | 1,722 | 0.1248 | 0.5407 | 0 |
| {"budget": 0.5, "kind": "ft", "op": "train", "r": 0.3} | 258 | 1,657 | 0.1232 | 0.6281 | 0 |
| {"budget": 1, "kind": "lora", "op": "train", "rank": 8} | 257 | 1,644 | 0.0812 | 0.3888 | 0 |
| {"budget": 1, "kind": "cpt", "op": "train"} | 162 | 652 | 0.1485 | 0.1917 | 0 |

## Notes

- Spec section 8.8: fields standardized over all transitions, NaN fields excluded per pair, distance divided by the number of fields used, pairs with fewer than 60 usable fields dropped. Random gap: mean over 10,000 random pairs with the same action, seed 0. Transitions on the paths of the labelled training-side and score-side units of `heldout_seed`.
