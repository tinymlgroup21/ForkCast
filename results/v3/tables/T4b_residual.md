# T4b. Residual test: history fields predicting the residuals of the history-free `gbdt`, out of fold

Table `T4b_residual`. Written 2026-11-29T23:20:26Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Split `heldout_seed`, score units

|  | Out-of-fold R^2 | MAE reduction | Mean absolute residual | Noise floor |
|---|---|---|---|---|
| Full state | 0.0602 | -0.0062 | 0.0622 | 0.0225 |
| Reduced state | 0.1574 | -0.0240 | 0.1389 | 0.0225 |

## Split `heldout_seed`, per stage stratum

|  | Out-of-fold R^2 | MAE reduction |
|---|---|---|
| Full state, step4000 | -0.0039 | 0.0001 |
| Full state, step16000 | -0.0300 | -0.0074 |
| Full state, step64000 | -0.0487 | -0.0017 |
| Full state, step100000 | -0.2590 | -0.0125 |
| Full state, step120000 | -0.2584 | -0.0145 |
| Full state, step143000 | -0.1060 | -0.0144 |
| Reduced state, step4000 | -0.0780 | -0.0181 |
| Reduced state, step16000 | -0.1015 | -0.0052 |
| Reduced state, step64000 | -0.8103 | -0.0320 |
| Reduced state, step100000 | -0.7839 | -0.1039 |
| Reduced state, step120000 | -0.0101 | -0.0139 |
| Reduced state, step143000 | -0.0252 | 0.0375 |

## Split `loso`, score units

|  | Out-of-fold R^2 | MAE reduction | Mean absolute residual | Noise floor |
|---|---|---|---|---|
| Full state | -0.0831 | -0.0173 | 0.0856 | 0.0225 |
| Reduced state | 0.1005 | -0.0126 | 0.1529 | 0.0225 |

## Split `loso`, per stage stratum

|  | Out-of-fold R^2 | MAE reduction |
|---|---|---|
| Full state, step4000 | -0.0975 | -0.0033 |
| Full state, step16000 | -0.0338 | -0.0013 |
| Full state, step64000 | -0.0423 | -0.0007 |
| Full state, step100000 | -0.1307 | -0.0158 |
| Full state, step120000 | -0.1645 | -0.0411 |
| Full state, step143000 | -0.0662 | -0.0308 |
| Reduced state, step4000 | 0.0059 | -0.0092 |
| Reduced state, step16000 | -0.1199 | -0.0240 |
| Reduced state, step64000 | 0.3071 | 0.0410 |
| Reduced state, step100000 | -0.1298 | -0.0131 |
| Reduced state, step120000 | -0.1427 | -0.0294 |
| Reduced state, step143000 | -0.0684 | -0.0110 |

## Notes

- Auxiliary LightGBM of spec section 8.8 from `h.stage_frac`, `h.tokens_seen`, `h.current_lr` to the residual `pred - d`, 5-fold grouped by parent. R^2 near zero means history explains none of the residual.
