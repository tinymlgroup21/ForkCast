# T4d. History from state: out-of-fold R^2 and MAE of predicting the history fields from the state, Pythia parents

Table `T4d_history_from_state`. Written 2026-11-29T23:20:26Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Roots only (the state the one-shot models read)

|  | Rows | Out-of-fold R^2 | Out-of-fold MAE | MAE of predicting the mean |
|---|---|---|---|---|
| full state: stage_frac | 162 | 0.9483 | 0.0481 | 0.2749 |
| full state: log10_tokens_seen | 162 | 0.9003 | 0.0769 | 0.3841 |
| full state: log10_current_lr | 162 | 0.9719 | 0.0514 | 0.3512 |
| reduced state: stage_frac | 162 | 0.3599 | 0.2087 | 0.2749 |
| reduced state: log10_tokens_seen | 162 | 0.4938 | 0.2456 | 0.3841 |
| reduced state: log10_current_lr | 162 | 0.4159 | 0.2625 | 0.3512 |

## Roots only (the state the one-shot models read): out-of-fold MAE of `stage_frac` per stage (recoverable below 0.042)

|  | step4000 | step16000 | step64000 | step100000 | step120000 | step143000 |
|---|---|---|---|---|---|---|
| full state | 0.0515 (not recoverable) | 0.0459 (not recoverable) | 0.0572 (not recoverable) | 0.0452 (not recoverable) | 0.0356 (recoverable) | 0.0728 (not recoverable) |
| reduced state | 0.2601 (not recoverable) | 0.2827 (not recoverable) | 0.2290 (not recoverable) | 0.0845 (not recoverable) | 0.1588 (not recoverable) | 0.3538 (not recoverable) |

## Roots and nodes

|  | Rows | Out-of-fold R^2 | Out-of-fold MAE | MAE of predicting the mean |
|---|---|---|---|---|
| full state: stage_frac | 9,310 | 0.9778 | 0.0282 | 0.2764 |
| full state: log10_tokens_seen | 9,310 | 0.9839 | 0.0241 | 0.3781 |
| full state: log10_current_lr | 9,310 | 0.9803 | 0.0343 | 0.3608 |
| reduced state: stage_frac | 9,310 | 0.0823 | 0.2603 | 0.2764 |
| reduced state: log10_tokens_seen | 9,310 | 0.1298 | 0.3431 | 0.3781 |
| reduced state: log10_current_lr | 9,310 | 0.3290 | 0.3062 | 0.3608 |

## Roots and nodes: out-of-fold MAE of `stage_frac` per stage (recoverable below 0.042)

|  | step4000 | step16000 | step64000 | step100000 | step120000 | step143000 |
|---|---|---|---|---|---|---|
| full state | 0.0060 (recoverable) | 0.0023 (recoverable) | 0.0242 (recoverable) | 0.0304 (recoverable) | 0.0311 (recoverable) | 0.0596 (not recoverable) |
| reduced state | 0.4683 (not recoverable) | 0.4425 (not recoverable) | 0.1808 (not recoverable) | 0.1175 (not recoverable) | 0.2173 (not recoverable) | 0.3628 (not recoverable) |

## Notes

- Full state: the 80 state fields, the four NLL values and log10 parameters. Reduced state: log10 parameters and the C4 NLL. Auxiliary LightGBM of spec section 8.8, 5-fold grouped by parent, seed 0. Targets: `stage_frac`, log10 tokens seen, log10 current learning rate.
