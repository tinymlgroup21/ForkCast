# T4a. History ablation: `gbdt` with and without history features, `d_c4`, main units

Table `T4a_history_ablation`. Written 2026-12-01T02:09:20Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Split `heldout_seed`, pooled

|  | Without history | With history | Gap, with minus without | Gap divided by noise floor |
|---|---|---|---|---|
| Full state | 0.0621 [0.0454, 0.0811] | 0.0605 [0.0447, 0.0795] | -0.0016 [-0.0047, 0.0019] | -0.0728 |
| Reduced state | 0.1392 [0.1034, 0.1741] | 0.0602 [0.0427, 0.0795] | -0.0790 [-0.1051, -0.0547] | -3.5113 |
| ForkCast state model (`forkcast`) | 0.1000 [0.0761, 0.1259] | 0.0965 [0.0744, 0.1203] | -0.0035 [-0.0117, 0.0054] | -0.1555 |
| ForkCast effect model (`forkcast:effects`) | 0.1664 [0.1409, 0.1880] | 0.0995 [0.0783, 0.1228] | -0.0668 [-0.0891, -0.0435] | -2.9708 |
| Noise floor | 0.0225 [0.0172, 0.0289] |  |  |  |
| Lookup (history only) | n/a (no_data) | 0.0757 [0.0501, 0.1036] (539 of 1003) |  |  |

## Split `heldout_seed`, per stage stratum of the score parents, with the T4d root `stage_frac` MAE of the stratum

|  | Without history | With history | Gap, with minus without | T4d root stage_frac MAE | Reading |
|---|---|---|---|---|---|
| Full state, step4000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0515 | not recoverable |
| Reduced state, step4000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.2601 | not recoverable |
| Full state, step16000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0459 | not recoverable |
| Reduced state, step16000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.2827 | not recoverable |
| Full state, step64000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0572 | not recoverable |
| Reduced state, step64000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.2290 | not recoverable |
| Full state, step100000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0452 | not recoverable |
| Reduced state, step100000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0845 | not recoverable |
| Full state, step120000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0356 | history recoverable |
| Reduced state, step120000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.1588 | not recoverable |
| Full state, step143000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0728 | not recoverable |
| Reduced state, step143000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.3538 | not recoverable |

## Split `loso`, pooled

|  | Without history | With history | Gap, with minus without | Gap divided by noise floor |
|---|---|---|---|---|
| Full state | 0.0846 [0.0709, 0.0988] | 0.0803 [0.0675, 0.0935] | -0.0043 [-0.0072, -0.0015] | -0.1905 |
| Reduced state | 0.1539 [0.1322, 0.1762] | 0.0827 [0.0688, 0.0965] | -0.0712 [-0.0856, -0.0575] | -3.1655 |
| Noise floor | 0.0225 [0.0172, 0.0289] |  |  |  |
| Lookup (history only) | n/a (no_data) | 0.0830 [0.0703, 0.0958] (2942 of 5350) |  |  |

## Split `loso`, per stage stratum of the score parents, with the T4d root `stage_frac` MAE of the stratum

|  | Without history | With history | Gap, with minus without | T4d root stage_frac MAE | Reading |
|---|---|---|---|---|---|
| Full state, step4000 | 0.0173 [0.0136, 0.0220] | 0.0164 [0.0128, 0.0207] | -0.0010 [-0.0026, 0.0005] | 0.0515 | not recoverable |
| Reduced state, step4000 | 0.0418 [0.0355, 0.0482] | 0.0137 [0.0111, 0.0169] | -0.0281 [-0.0343, -0.0221] | 0.2601 | not recoverable |
| Full state, step16000 | 0.0147 [0.0127, 0.0166] | 0.0148 [0.0120, 0.0179] | 0.0001 [-0.0014, 0.0017] | 0.0459 | not recoverable |
| Reduced state, step16000 | 0.0707 [0.0414, 0.1204] | 0.0138 [0.0110, 0.0172] | -0.0569 [-0.1042, -0.0289] | 0.2827 | not recoverable |
| Full state, step64000 | 0.0349 [0.0242, 0.0461] | 0.0304 [0.0213, 0.0407] | -0.0045 [-0.0084, -0.0009] | 0.0572 | not recoverable |
| Reduced state, step64000 | 0.1522 [0.0905, 0.2156] | 0.0313 [0.0209, 0.0440] | -0.1209 [-0.1831, -0.0603] | 0.2290 | not recoverable |
| Full state, step100000 | 0.0853 [0.0651, 0.1086] | 0.0817 [0.0625, 0.1031] | -0.0037 [-0.0127, 0.0029] | 0.0452 | not recoverable |
| Reduced state, step100000 | 0.1291 [0.1027, 0.1585] | 0.0836 [0.0583, 0.1133] | -0.0455 [-0.0614, -0.0306] | 0.0845 | not recoverable |
| Full state, step120000 | 0.1332 [0.0893, 0.1998] | 0.1284 [0.0869, 0.1901] | -0.0048 [-0.0202, 0.0068] | 0.0356 | history recoverable |
| Reduced state, step120000 | 0.2162 [0.1466, 0.3081] | 0.1337 [0.0890, 0.2047] | -0.0825 [-0.1225, -0.0456] | 0.1588 | not recoverable |
| Full state, step143000 | 0.1742 [0.1234, 0.2345] | 0.1636 [0.1189, 0.2171] | -0.0106 [-0.0265, 0.0011] | 0.0728 | not recoverable |
| Reduced state, step143000 | 0.3068 [0.2327, 0.3850] | 0.1676 [0.1253, 0.2201] | -0.1392 [-0.1907, -0.0856] | 0.3538 | not recoverable |

## Split `heldout_stage`, pooled

|  | Without history | With history | Gap, with minus without | Gap divided by noise floor |
|---|---|---|---|---|
| Full state | 0.4508 [0.3702, 0.5397] | 0.4433 [0.3615, 0.5325] | -0.0075 [-0.0113, -0.0037] | -0.1502 |
| Reduced state | 0.4776 [0.3891, 0.5811] | 0.4534 [0.3687, 0.5470] | -0.0243 [-0.0474, -0.0047] | -0.4884 |
| Noise floor | 0.0497 [0.0377, 0.0645] |  |  |  |
| Lookup (history only) | n/a (no_data) | n/a (no_data) |  |  |

## Split `heldout_stage`, per stage stratum of the score parents, with the T4d root `stage_frac` MAE of the stratum

|  | Without history | With history | Gap, with minus without | T4d root stage_frac MAE | Reading |
|---|---|---|---|---|---|
| Full state, step143000 | 0.4508 [0.3702, 0.5397] | 0.4433 [0.3615, 0.5325] | -0.0075 [-0.0113, -0.0037] | 0.0728 | not recoverable |
| Reduced state, step143000 | 0.4776 [0.3891, 0.5811] | 0.4534 [0.3687, 0.5470] | -0.0243 [-0.0474, -0.0047] | 0.3538 | not recoverable |

## Split `heldout_size`, pooled

|  | Without history | With history | Gap, with minus without | Gap divided by noise floor |
|---|---|---|---|---|
| Full state | 0.1076 [0.0852, 0.1318] | 0.0986 [0.0814, 0.1167] | -0.0090 [-0.0159, -0.0028] | -1.1290 |
| Reduced state | 0.2083 [0.1823, 0.2364] | 0.1129 [0.0893, 0.1426] | -0.0953 [-0.1309, -0.0589] | -11.9938 |
| Noise floor | 0.0079 [0.0053, 0.0107] |  |  |  |
| Lookup (history only) | n/a (no_data) | n/a (no_data) |  |  |

## Split `heldout_size`, per stage stratum of the score parents, with the T4d root `stage_frac` MAE of the stratum

|  | Without history | With history | Gap, with minus without | T4d root stage_frac MAE | Reading |
|---|---|---|---|---|---|
| Full state, step4000 | 0.0411 [0.0347, 0.0452] | 0.0363 [0.0307, 0.0409] | -0.0048 [-0.0065, -0.0033] | 0.0515 | not recoverable |
| Reduced state, step4000 | 0.0946 [0.0821, 0.1058] | 0.0271 [0.0215, 0.0338] | -0.0676 [-0.0805, -0.0505] | 0.2601 | not recoverable |
| Full state, step16000 | 0.0214 [0.0191, 0.0234] | 0.0347 [0.0304, 0.0385] | 0.0133 [0.0099, 0.0170] | 0.0459 | not recoverable |
| Reduced state, step16000 | 0.3973 [0.3697, 0.4264] | 0.0400 [0.0346, 0.0456] | -0.3573 [-0.3821, -0.3335] | 0.2827 | not recoverable |
| Full state, step64000 | 0.0350 [0.0312, 0.0386] | 0.0496 [0.0446, 0.0554] | 0.0146 [0.0120, 0.0181] | 0.0572 | not recoverable |
| Reduced state, step64000 | 0.2843 [0.2566, 0.3182] | 0.0570 [0.0512, 0.0632] | -0.2274 [-0.2549, -0.2033] | 0.2290 | not recoverable |
| Full state, step100000 | 0.0856 [0.0640, 0.1106] | 0.0845 [0.0672, 0.1026] | -0.0012 [-0.0123, 0.0090] | 0.0452 | not recoverable |
| Reduced state, step100000 | 0.1994 [0.1780, 0.2313] | 0.1030 [0.0825, 0.1289] | -0.0963 [-0.1056, -0.0884] | 0.0845 | not recoverable |
| Full state, step120000 | 0.1792 [0.1327, 0.2280] | 0.1434 [0.1107, 0.1752] | -0.0358 [-0.0552, -0.0193] | 0.0356 | history recoverable |
| Reduced state, step120000 | 0.1370 [0.1050, 0.1776] | 0.1347 [0.1001, 0.1825] | -0.0023 [-0.0180, 0.0126] | 0.1588 | not recoverable |
| Full state, step143000 | 0.2438 [0.1696, 0.3286] | 0.2035 [0.1365, 0.2769] | -0.0403 [-0.0546, -0.0281] | 0.0728 | not recoverable |
| Reduced state, step143000 | 0.1774 [0.1271, 0.2232] | 0.1846 [0.1340, 0.2488] | 0.0072 [-0.0351, 0.0676] | 0.3538 | not recoverable |

## Split `new_family`, pooled

|  | Without history | With history | Gap, with minus without | Gap divided by noise floor |
|---|---|---|---|---|
| Full state | 0.1393 [0.1221, 0.1584] | 0.1328 [0.1206, 0.1456] | -0.0065 [-0.0170, 0.0031] | -0.3245 |
| Reduced state | 0.2436 [0.2219, 0.2651] | 0.1248 [0.0993, 0.1535] | -0.1188 [-0.1589, -0.0754] | -5.9278 |
| Noise floor | 0.0200 [0.0169, 0.0239] |  |  |  |
| Lookup (history only) | n/a (no_data) | n/a (no_data) |  |  |

## Split `new_family`, per stage stratum of the score parents, with the T4d root `stage_frac` MAE of the stratum

|  | Without history | With history | Gap, with minus without | T4d root stage_frac MAE | Reading |
|---|---|---|---|---|---|
| Full state, step100000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0452 | not recoverable |
| Reduced state, step100000 | n/a (too_few_parents) | n/a (too_few_parents) | n/a (too_few_parents) | 0.0845 | not recoverable |
| Full state, final | 0.1477 [0.1216, 0.1770] | 0.1409 [0.1251, 0.1582] | -0.0067 [-0.0238, 0.0090] | n/a (no_data) | n/a (no_data) |
| Reduced state, final | 0.2189 [0.1883, 0.2494] | 0.1536 [0.1117, 0.2014] | -0.0654 [-0.1274, 0.0012] | n/a (no_data) | n/a (no_data) |

## Notes

- Reading rule (spec section 9.4): a gap above its paired bootstrap interval is evidence against the Markov hypothesis for that state. A gap inside the interval supports it only where the history fields are not recoverable from the state, so strata marked `history recoverable` (root `stage_frac` out-of-fold MAE below 0.042) do not count as evidence for the hypothesis. The noise floor is shown for scale only.
- Gap divided by noise floor: the point value of the gap over the noise floor of the split, for scale. It has no interval of its own. The pooled blocks only.
- The ForkCast rows (`heldout_seed` only) compare a ForkCast variant with the same variant reading a History block in every state record (`forkcast:with_history`, `forkcast:effects:with_history`). They show `no_method_output` until both prediction files exist.
