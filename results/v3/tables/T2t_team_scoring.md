# T2t. The team's single-action views scored with the team's definition, `d_c4`, mode `one_shot`

Table `T2t_team_scoring`. Written 2026-12-01T21:50:27Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `fb0baccb6d67`.

- The team's definition (`summary` of `code/wm/metrics.py`, imported, not copied): each score per parent over the parents with at least two programs, then the mean over parents. No bootstrap, as in the team's table.
- Each cell gives the value and the number of parents scored. A method that predicts only some of a view's units also shows how many it predicts. Only units with a prediction and a measured value enter.
- Rows of this evaluation: the one-shot `d_c4` prediction against the unit's `d_c4`. Rows of the team: `predicted_d` against `measured_d` of its per-unit file. `target` is `comp_target` of the unit's program in both.

## Effect MAE, nats per token, lower is better. This evaluation's methods

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| lookup | 0.1050 (27 parents, 476 of 486) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0.0867 (27 parents) | n/a (no_data) | 0.5263 (18 parents) | 0.1564 (54 parents) | 0.2614 (3 parents) |
| gbdt:llm | 0.0998 (27 parents) | n/a (no_data) | 0.5201 (18 parents) | 0.1565 (54 parents) | 0.2649 (3 parents) |
| gbdt:llm:adapter | 0.0969 (27 parents) | n/a (no_data) | 0.5502 (18 parents) | 0.1565 (54 parents) | 0.2723 (3 parents) |
| scaling_law | 0.2501 (27 parents, 284 of 486) | n/a (no_data) | 0.6294 (18 parents, 165 of 279) | 0.8176 (54 parents, 467 of 779) | n/a (no_data) |
| tabpfn | 0.0775 (27 parents) | n/a (no_data) | 0.5283 (18 parents) | 0.1842 (54 parents) | 0.4502 (3 parents) |
| tabpfn:llm | 0.0754 (27 parents) | n/a (no_data) | 0.4877 (18 parents) | 0.1617 (54 parents) | 0.5084 (3 parents) |
| tabpfn:llm:adapter | 0.0777 (27 parents) | n/a (no_data) | 0.4919 (18 parents) | 0.1567 (54 parents) | 0.4254 (3 parents) |
| tabpfn:stepwise | 0.0911 (27 parents) | n/a (no_data) | 0.4308 (18 parents) | 0.1324 (54 parents) | 0.2496 (3 parents) |
| fewshot_llm | 0.2087 (27 parents, 484 of 486) | n/a (no_data) | 0.6245 (18 parents) | 0.2548 (54 parents, 775 of 779) | 0.3581 (3 parents) |
| forkcast | 0.1273 (27 parents) | n/a (no_data) | 0.6328 (18 parents) | 0.2163 (54 parents) | 0.1793 (3 parents) |
| forkcast:effects | 0.1118 (27 parents) | n/a (no_data) | 0.5982 (18 parents) | 0.1930 (54 parents) | 0.1638 (3 parents) |
| forkcast:effects:oneshot | 0.1311 (27 parents) | n/a (no_data) | 0.6182 (18 parents) | 0.1687 (54 parents) | 0.1439 (3 parents) |

## Effect MAE, nats per token, lower is better. The team's methods, from its per-unit file

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| Parent copy | 0.7043 (27 parents) | n/a (no_method_output) | 1.0020 (18 parents) | n/a (no_method_output) | 0.5501 (3 parents) |
| Program mean | 0.3106 (27 parents) | n/a (no_method_output) | 0.7026 (18 parents) | n/a (no_method_output) | 0.1915 (3 parents) |
| Lookup | 0.1057 (27 parents) | n/a (no_method_output) | 0.7022 (18 parents) | n/a (no_method_output) | 0.1915 (3 parents) |
| GBDT (quantile) | 0.0856 (27 parents) | n/a (no_method_output) | 0.5682 (18 parents) | n/a (no_method_output) | 0.2545 (3 parents) |
| TabPFN-3.5 | 0.0924 (27 parents) | n/a (no_method_output) | 0.5147 (18 parents) | n/a (no_method_output) | 0.2157 (3 parents) |
| LLM one-shot | 0.0919 (27 parents) | n/a (no_method_output) | 0.6067 (18 parents) | n/a (no_method_output) | 0.1844 (3 parents) |
| LLM stepwise | 0.1170 (27 parents) | n/a (no_method_output) | 0.6712 (18 parents) | n/a (no_method_output) | 0.2146 (3 parents) |

## Kendall tau per parent, higher is better. This evaluation's methods

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| lookup | 0.8968 (27 parents, 476 of 486) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0.9245 (27 parents) | n/a (no_data) | 0.6882 (18 parents) | 0.8790 (54 parents) | 0.6186 (3 parents) |
| gbdt:llm | 0.9177 (27 parents) | n/a (no_data) | 0.6791 (18 parents) | 0.8810 (54 parents) | 0.6768 (3 parents) |
| gbdt:llm:adapter | 0.9269 (27 parents) | n/a (no_data) | 0.6856 (18 parents) | 0.8860 (54 parents) | 0.6348 (3 parents) |
| scaling_law | 0.8707 (27 parents, 284 of 486) | n/a (no_data) | 0.9355 (18 parents, 165 of 279) | 0.9435 (54 parents, 467 of 779) | n/a (no_data) |
| tabpfn | 0.9342 (27 parents) | n/a (no_data) | 0.7117 (18 parents) | 0.8891 (54 parents) | 0.4669 (3 parents) |
| tabpfn:llm | 0.9327 (27 parents) | n/a (no_data) | 0.7091 (18 parents) | 0.8907 (54 parents) | 0.3636 (3 parents) |
| tabpfn:llm:adapter | 0.9366 (27 parents) | n/a (no_data) | 0.7123 (18 parents) | 0.8905 (54 parents) | 0.4749 (3 parents) |
| tabpfn:stepwise | 0.9371 (27 parents) | n/a (no_data) | 0.7101 (18 parents) | 0.8565 (54 parents) | 0.5020 (3 parents) |
| fewshot_llm | 0.8058 (27 parents, 484 of 486) | n/a (no_data) | 0.6716 (18 parents) | 0.7744 (54 parents, 775 of 779) | 0.4726 (3 parents) |
| forkcast | 0.8589 (27 parents) | n/a (no_data) | 0.6535 (18 parents) | 0.8705 (54 parents) | 0.6879 (3 parents) |
| forkcast:effects | 0.9044 (27 parents) | n/a (no_data) | 0.6908 (18 parents) | 0.8701 (54 parents) | 0.6804 (3 parents) |
| forkcast:effects:oneshot | 0.8772 (27 parents) | n/a (no_data) | 0.6745 (18 parents) | 0.8581 (54 parents) | 0.6622 (3 parents) |

## Kendall tau per parent, higher is better. The team's methods, from its per-unit file

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| Parent copy | n/a (no_data) | n/a (no_method_output) | n/a (no_data) | n/a (no_method_output) | n/a (no_data) |
| Program mean | 0.8164 (27 parents) | n/a (no_method_output) | 0.6946 (18 parents) | n/a (no_method_output) | 0.5928 (3 parents) |
| Lookup | 0.9020 (27 parents) | n/a (no_method_output) | 0.6803 (18 parents) | n/a (no_method_output) | 0.5928 (3 parents) |
| GBDT (quantile) | 0.9265 (27 parents) | n/a (no_method_output) | 0.6983 (18 parents) | n/a (no_method_output) | 0.5415 (3 parents) |
| TabPFN-3.5 | 0.9359 (27 parents) | n/a (no_method_output) | 0.7104 (18 parents) | n/a (no_method_output) | 0.6399 (3 parents) |
| LLM one-shot | 0.9281 (27 parents) | n/a (no_method_output) | 0.6810 (18 parents) | n/a (no_method_output) | 0.7514 (3 parents) |
| LLM stepwise | 0.9082 (27 parents) | n/a (no_method_output) | 0.6327 (18 parents) | n/a (no_method_output) | 0.7192 (3 parents) |

## Top-1 within the same compression target, higher is better. This evaluation's methods

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| lookup | 0.9031 (27 parents, 476 of 486) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0.9432 (27 parents) | n/a (no_data) | 0.8917 (18 parents) | 0.9281 (54 parents) | 0.6722 (3 parents) |
| gbdt:llm | 0.9278 (27 parents) | n/a (no_data) | 0.8472 (18 parents) | 0.9043 (54 parents) | 0.5500 (3 parents) |
| gbdt:llm:adapter | 0.9340 (27 parents) | n/a (no_data) | 0.8806 (18 parents) | 0.9210 (54 parents) | 0.6056 (3 parents) |
| scaling_law | 0.9142 (27 parents, 284 of 486) | n/a (no_data) | 0.9537 (18 parents, 165 of 279) | 0.8588 (54 parents, 467 of 779) | n/a (no_data) |
| tabpfn | 0.9549 (27 parents) | n/a (no_data) | 0.9278 (18 parents) | 0.9293 (54 parents) | 0.6722 (3 parents) |
| tabpfn:llm | 0.9549 (27 parents) | n/a (no_data) | 0.9139 (18 parents) | 0.9448 (54 parents) | 0.7278 (3 parents) |
| tabpfn:llm:adapter | 0.9475 (27 parents) | n/a (no_data) | 0.9139 (18 parents) | 0.9364 (54 parents) | 0.6722 (3 parents) |
| tabpfn:stepwise | 0.9494 (27 parents) | n/a (no_data) | 0.9167 (18 parents) | 0.9164 (54 parents) | 0.7278 (3 parents) |
| fewshot_llm | 0.8167 (27 parents, 484 of 486) | n/a (no_data) | 0.7898 (18 parents) | 0.8281 (54 parents, 775 of 779) | 0.6167 (3 parents) |
| forkcast | 0.8778 (27 parents) | n/a (no_data) | 0.7731 (18 parents) | 0.8731 (54 parents) | 0.7278 (3 parents) |
| forkcast:effects | 0.8981 (27 parents) | n/a (no_data) | 0.8944 (18 parents) | 0.8682 (54 parents) | 0.6056 (3 parents) |
| forkcast:effects:oneshot | 0.8698 (27 parents) | n/a (no_data) | 0.8722 (18 parents) | 0.9142 (54 parents) | 0.6722 (3 parents) |

## Top-1 within the same compression target, higher is better. The team's methods, from its per-unit file

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| Parent copy | 0.2302 (27 parents) | n/a (no_method_output) | 0.2324 (18 parents) | n/a (no_method_output) | 0.4389 (3 parents) |
| Program mean | 0.9130 (27 parents) | n/a (no_method_output) | 0.9056 (18 parents) | n/a (no_method_output) | 0.6722 (3 parents) |
| Lookup | 0.9272 (27 parents) | n/a (no_method_output) | 0.9056 (18 parents) | n/a (no_method_output) | 0.6722 (3 parents) |
| GBDT (quantile) | 0.9549 (27 parents) | n/a (no_method_output) | 0.9167 (18 parents) | n/a (no_method_output) | 0.6722 (3 parents) |
| TabPFN-3.5 | 0.9716 (27 parents) | n/a (no_method_output) | 0.9167 (18 parents) | n/a (no_method_output) | 0.6722 (3 parents) |
| LLM one-shot | 0.9475 (27 parents) | n/a (no_method_output) | 0.8426 (18 parents) | n/a (no_method_output) | 0.7278 (3 parents) |
| LLM stepwise | 0.9074 (27 parents) | n/a (no_method_output) | 0.7602 (18 parents) | n/a (no_method_output) | 0.7278 (3 parents) |

## Regret within the same compression target, nats per token, lower is better. This evaluation's methods

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| lookup | 0.0136 (27 parents, 476 of 486) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0.0004 (27 parents) | n/a (no_data) | 0.0259 (18 parents) | 0.0021 (54 parents) | 0.0014 (3 parents) |
| gbdt:llm | 0.0004 (27 parents) | n/a (no_data) | 0.0277 (18 parents) | 0.0052 (54 parents) | 0.0059 (3 parents) |
| gbdt:llm:adapter | 0.0005 (27 parents) | n/a (no_data) | 0.0275 (18 parents) | 0.0049 (54 parents) | 0.0059 (3 parents) |
| scaling_law | 0.0242 (27 parents, 284 of 486) | n/a (no_data) | 0.0177 (18 parents, 165 of 279) | 0.0205 (54 parents, 467 of 779) | n/a (no_data) |
| tabpfn | 0.0004 (27 parents) | n/a (no_data) | 0.0147 (18 parents) | 0.0053 (54 parents) | 0.0014 (3 parents) |
| tabpfn:llm | 0.0004 (27 parents) | n/a (no_data) | 0.0191 (18 parents) | 0.0010 (54 parents) | 0.0013 (3 parents) |
| tabpfn:llm:adapter | 0.0004 (27 parents) | n/a (no_data) | 0.0191 (18 parents) | 0.0021 (54 parents) | 0.0014 (3 parents) |
| tabpfn:stepwise | 0.0086 (27 parents) | n/a (no_data) | 0.0175 (18 parents) | 0.0007 (54 parents) | 0.0013 (3 parents) |
| fewshot_llm | 0.2056 (27 parents, 484 of 486) | n/a (no_data) | 0.2984 (18 parents) | 0.1469 (54 parents, 775 of 779) | 0.0265 (3 parents) |
| forkcast | 0.0223 (27 parents) | n/a (no_data) | 0.0431 (18 parents) | 0.0015 (54 parents) | 0.0045 (3 parents) |
| forkcast:effects | 0.0094 (27 parents) | n/a (no_data) | 0.0138 (18 parents) | 0.0019 (54 parents) | 0.0114 (3 parents) |
| forkcast:effects:oneshot | 0.0221 (27 parents) | n/a (no_data) | 0.0188 (18 parents) | 0.0018 (54 parents) | 0.0014 (3 parents) |

## Regret within the same compression target, nats per token, lower is better. The team's methods, from its per-unit file

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| Parent copy | 0.9795 (27 parents) | n/a (no_method_output) | 1.0698 (18 parents) | n/a (no_method_output) | 0.8364 (3 parents) |
| Program mean | 0.0203 (27 parents) | n/a (no_method_output) | 0.0141 (18 parents) | n/a (no_method_output) | 0.0014 (3 parents) |
| Lookup | 0.0094 (27 parents) | n/a (no_method_output) | 0.0151 (18 parents) | n/a (no_method_output) | 0.0014 (3 parents) |
| GBDT (quantile) | 0.0033 (27 parents) | n/a (no_method_output) | 0.0183 (18 parents) | n/a (no_method_output) | 0.0014 (3 parents) |
| TabPFN-3.5 | 0.0032 (27 parents) | n/a (no_method_output) | 0.0183 (18 parents) | n/a (no_method_output) | 0.0014 (3 parents) |
| LLM one-shot | 0.0007 (27 parents) | n/a (no_method_output) | 0.0255 (18 parents) | n/a (no_method_output) | 0.0013 (3 parents) |
| LLM stepwise | 0.0209 (27 parents) | n/a (no_method_output) | 0.0323 (18 parents) | n/a (no_method_output) | 0.0013 (3 parents) |

## Compression-target groups whose lowest prediction is tied, of the groups that top-1 and regret score. This evaluation's methods

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| lookup | 0 of 135 | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| gbdt:llm | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| gbdt:llm:adapter | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| scaling_law | 0 of 111 | n/a (no_data) | 0 of 63 | 0 of 168 | n/a (no_data) |
| tabpfn | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| tabpfn:llm | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| tabpfn:llm:adapter | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| tabpfn:stepwise | 0 of 138 | n/a (no_data) | 0 of 81 | 0 of 222 | 0 of 15 |
| fewshot_llm | 1 of 138 | n/a (no_data) | 1 of 81 | 2 of 222 | 0 of 15 |
| forkcast | 3 of 138 | n/a (no_data) | 1 of 81 | 13 of 222 | 1 of 15 |
| forkcast:effects | 5 of 138 | n/a (no_data) | 1 of 81 | 9 of 222 | 1 of 15 |
| forkcast:effects:oneshot | 4 of 138 | n/a (no_data) | 2 of 81 | 11 of 222 | 0 of 15 |

## Compression-target groups whose lowest prediction is tied, of the groups that top-1 and regret score. The team's methods

|  | Held-out seed (486 units) | New programs (58 units) | Held-out stage (279 units) | Held-out size (779 units) | New family (54 units) |
|---|---|---|---|---|---|
| Parent copy | 138 of 138 | n/a (no_method_output) | 81 of 81 | n/a (no_method_output) | 15 of 15 |
| Program mean | 0 of 138 | n/a (no_method_output) | 0 of 81 | n/a (no_method_output) | 0 of 15 |
| Lookup | 0 of 138 | n/a (no_method_output) | 1 of 81 | n/a (no_method_output) | 0 of 15 |
| GBDT (quantile) | 1 of 138 | n/a (no_method_output) | 1 of 81 | n/a (no_method_output) | 0 of 15 |
| TabPFN-3.5 | 0 of 138 | n/a (no_method_output) | 0 of 81 | n/a (no_method_output) | 0 of 15 |
| LLM one-shot | 6 of 138 | n/a (no_method_output) | 3 of 81 | n/a (no_method_output) | 2 of 15 |
| LLM stepwise | 6 of 138 | n/a (no_method_output) | 5 of 81 | n/a (no_method_output) | 3 of 15 |

## Effect MAE on the new programs view over every parent (spec section 8.1), with the parent bootstrap. This evaluation's methods

|  | New programs (58 units) |
|---|---|
| lookup | 0.0477 [0.0179, 0.0880] (38 parents, 38 of 58) |
| gbdt | 0.0139 [0.0079, 0.0208] (58 parents) |
| gbdt:llm | 0.0157 [0.0089, 0.0238] (58 parents) |
| gbdt:llm:adapter | 0.0162 [0.0093, 0.0244] (58 parents) |
| scaling_law | n/a (no_data) |
| tabpfn | 0.0194 [0.0117, 0.0286] (58 parents) |
| tabpfn:llm | 0.0186 [0.0110, 0.0276] (58 parents) |
| tabpfn:llm:adapter | 0.0182 [0.0111, 0.0267] (58 parents) |
| tabpfn:stepwise | 0.0218 [0.0131, 0.0324] (58 parents) |
| fewshot_llm | 0.1030 [0.0739, 0.1369] (57 parents, 57 of 58) |
| forkcast | 0.0407 [0.0233, 0.0632] (58 parents) |
| forkcast:effects | 0.0365 [0.0218, 0.0547] (58 parents) |
| forkcast:effects:oneshot | 0.0311 [0.0195, 0.0449] (58 parents) |

## Notes

- `forkcast:effects` is the ForkCast Effect Predictor (Version A) and `forkcast` the ForkCast State Predictor (Version B). Earlier notes call them ForkCast A and B.
- The team's definition needs two programs per parent. On the new programs view, which holds out one program per parent, it scores no parent, and the column shows `n/a (no_data)`. The last block gives that view's effect MAE over every parent instead (spec section 8.1). With one unit per parent, it is the mean over units. Kendall tau, top-1 and regret are not defined with one unit per parent.
- Kendall tau is undefined for a parent whose predictions are all equal, so a method that predicts one value per parent shows `n/a (no_data)` in that block.
- Top-1 and regret pick the row with the lowest prediction of each group, and of tied rows the first (`_pick` in `wm.metrics`). Where a group's lowest prediction is tied, these two scores depend on the row order. The ties blocks count those groups. Rows of this evaluation come in unit-id order, rows of the team in the order of its per-unit file.
- The noise floor row of the team's table comes from replicate measurements, which the per-unit file does not hold, so it is not scored here.
- The team's blocks reproduce every effect MAE of `results/single_action.md`. Kendall tau, top-1 and regret can differ where the per-unit file's predictions, rounded to 4 decimals, tie. For `Parent copy`, which predicts 0 for every unit, every group is tied, so its top-1 and regret here follow the file's row order and differ from that table.
