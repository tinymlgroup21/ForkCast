# T2l. LLM features: per-parent effect MAE and paired differences

Written 2026-12-01T21:50:21Z. Label version v3. Development splits only. `d_c4`, `one_shot`, main units, nats per token. A difference is the method on the left minus the method on the right, per parent, then averaged over parents, with the 95 percent parent bootstrap. A negative difference means the left method has the lower error.

## Per-parent MAE

| Split | Method | Value | Parents |
|---|---|---|---|
| New family | `gbdt` | 0.1393 [0.1221, 0.1584] | 58 |
| New family | `gbdt:llm` | 0.1362 [0.1172, 0.1570] | 58 |
| New family | `gbdt:llm:adapter` | 0.1484 [0.1312, 0.1675] | 58 |
| New family | `tabpfn` | 0.2143 [0.1841, 0.2456] | 58 |
| New family | `tabpfn:llm` | 0.1936 [0.1671, 0.2216] | 58 |
| New family | `tabpfn:llm:adapter` | 0.1877 [0.1615, 0.2155] | 58 |
| New family | `tabpfn:llm:cardonly` | 0.2230 [0.1889, 0.2593] | 58 |
| Held-out seed | `gbdt` | 0.0621 [0.0454, 0.0811] | 27 |
| Held-out seed | `gbdt:llm` | 0.0746 [0.0556, 0.0963] | 27 |
| Held-out seed | `gbdt:llm:adapter` | 0.0681 [0.0506, 0.0883] | 27 |
| Held-out seed | `tabpfn` | 0.0477 [0.0342, 0.0629] | 27 |
| Held-out seed | `tabpfn:llm` | 0.0492 [0.0351, 0.0652] | 27 |
| Held-out seed | `tabpfn:llm:adapter` | 0.0471 [0.0346, 0.0610] | 27 |
| Leave one seed out | `gbdt` | 0.0846 [0.0709, 0.0988] | 162 |
| Leave one seed out | `gbdt:llm` | 0.0887 [0.0743, 0.1034] | 162 |
| Leave one seed out | `tabpfn` | 0.0722 [0.0607, 0.0840] | 162 |
| Leave one seed out | `tabpfn:llm` | 0.0729 [0.0610, 0.0848] | 162 |
| New programs, seen | `gbdt` | 0.0557 [0.0430, 0.0716] | 123 |
| New programs, seen | `gbdt:llm` | 0.0614 [0.0464, 0.0809] | 123 |
| New programs, seen | `gbdt:llm:adapter` | 0.0581 [0.0444, 0.0749] | 123 |
| New programs, seen | `tabpfn` | 0.0401 [0.0292, 0.0528] | 123 |
| New programs, seen | `tabpfn:llm` | 0.0375 [0.0279, 0.0490] | 123 |
| New programs, seen | `tabpfn:llm:adapter` | 0.0382 [0.0281, 0.0503] | 123 |
| New programs, new | `gbdt` | 0.0551 [0.0349, 0.0811] | 48 |
| New programs, new | `gbdt:llm` | 0.0658 [0.0415, 0.0976] | 48 |
| New programs, new | `gbdt:llm:adapter` | 0.0642 [0.0420, 0.0925] | 48 |
| New programs, new | `tabpfn` | 0.0532 [0.0368, 0.0718] | 48 |
| New programs, new | `tabpfn:llm` | 0.0514 [0.0358, 0.0700] | 48 |
| New programs, new | `tabpfn:llm:adapter` | 0.0551 [0.0382, 0.0747] | 48 |
| Held-out stage | `gbdt` | 0.4508 [0.3702, 0.5397] | 18 |
| Held-out stage | `gbdt:llm` | 0.4246 [0.3448, 0.5128] | 18 |
| Held-out stage | `gbdt:llm:adapter` | 0.4482 [0.3661, 0.5390] | 18 |
| Held-out stage | `tabpfn` | 0.4278 [0.3491, 0.5169] | 18 |
| Held-out stage | `tabpfn:llm` | 0.4215 [0.3415, 0.5095] | 18 |
| Held-out stage | `tabpfn:llm:adapter` | 0.4241 [0.3447, 0.5130] | 18 |
| Held-out size | `gbdt` | 0.1076 [0.0852, 0.1318] | 54 |
| Held-out size | `gbdt:llm` | 0.1188 [0.0954, 0.1438] | 54 |
| Held-out size | `gbdt:llm:adapter` | 0.1076 [0.0876, 0.1291] | 54 |
| Held-out size | `tabpfn` | 0.0839 [0.0646, 0.1058] | 54 |
| Held-out size | `tabpfn:llm` | 0.0838 [0.0641, 0.1065] | 54 |
| Held-out size | `tabpfn:llm:adapter` | 0.0820 [0.0628, 0.1044] | 54 |
| Single action, new family | `gbdt` | 0.2649 (3 parents, no interval) | 3 |
| Single action, new family | `gbdt:llm` | 0.2692 (3 parents, no interval) | 3 |
| Single action, new family | `gbdt:llm:adapter` | 0.2766 (3 parents, no interval) | 3 |
| Single action, new family | `tabpfn` | 0.4550 (3 parents, no interval) | 3 |
| Single action, new family | `tabpfn:llm` | 0.5116 (3 parents, no interval) | 3 |
| Single action, new family | `tabpfn:llm:adapter` | 0.4291 (3 parents, no interval) | 3 |
| Single action, held-out seed | `gbdt` | 0.0892 [0.0667, 0.1113] | 27 |
| Single action, held-out seed | `gbdt:llm` | 0.1028 [0.0787, 0.1268] | 27 |
| Single action, held-out seed | `gbdt:llm:adapter` | 0.0995 [0.0744, 0.1236] | 27 |
| Single action, held-out seed | `tabpfn` | 0.0795 [0.0591, 0.0999] | 27 |
| Single action, held-out seed | `tabpfn:llm` | 0.0775 [0.0576, 0.0980] | 27 |
| Single action, held-out seed | `tabpfn:llm:adapter` | 0.0801 [0.0595, 0.1009] | 27 |
| Single action, new programs | `gbdt` | 0.0139 [0.0079, 0.0208] | 58 |
| Single action, new programs | `gbdt:llm` | 0.0157 [0.0089, 0.0238] | 58 |
| Single action, new programs | `gbdt:llm:adapter` | 0.0162 [0.0093, 0.0244] | 58 |
| Single action, new programs | `tabpfn` | 0.0194 [0.0117, 0.0286] | 58 |
| Single action, new programs | `tabpfn:llm` | 0.0186 [0.0110, 0.0276] | 58 |
| Single action, new programs | `tabpfn:llm:adapter` | 0.0182 [0.0111, 0.0267] | 58 |
| Single action, held-out stage | `gbdt` | 0.5384 [0.4460, 0.6379] | 18 |
| Single action, held-out stage | `gbdt:llm` | 0.5322 [0.4393, 0.6323] | 18 |
| Single action, held-out stage | `gbdt:llm:adapter` | 0.5645 [0.4680, 0.6679] | 18 |
| Single action, held-out stage | `tabpfn` | 0.5413 [0.4512, 0.6363] | 18 |
| Single action, held-out stage | `tabpfn:llm` | 0.4978 [0.4150, 0.5860] | 18 |
| Single action, held-out stage | `tabpfn:llm:adapter` | 0.5025 [0.4157, 0.5957] | 18 |
| Single action, held-out size | `gbdt` | 0.1646 [0.1356, 0.1949] | 54 |
| Single action, held-out size | `gbdt:llm` | 0.1652 [0.1355, 0.1959] | 54 |
| Single action, held-out size | `gbdt:llm:adapter` | 0.1655 [0.1321, 0.1984] | 54 |
| Single action, held-out size | `tabpfn` | 0.1940 [0.1591, 0.2294] | 54 |
| Single action, held-out size | `tabpfn:llm` | 0.1701 [0.1363, 0.2059] | 54 |
| Single action, held-out size | `tabpfn:llm:adapter` | 0.1650 [0.1310, 0.2011] | 54 |

## Paired differences

| Split | Method | Value | Parents |
|---|---|---|---|
| New family | `tabpfn:llm` - `tabpfn` | -0.0207 [-0.0279, -0.0135] | 58 |
| New family | `gbdt:llm` - `gbdt` | -0.0031 [-0.0077, +0.0017] | 58 |
| New family | `tabpfn:llm` - `gbdt:llm` | +0.0575 [+0.0365, +0.0783] | 58 |
| New family | `tabpfn:llm:cardonly` - `tabpfn:llm` | +0.0294 [+0.0184, +0.0406] | 58 |
| New family | `tabpfn:llm:adapter` - `tabpfn:llm` | -0.0059 [-0.0104, -0.0014] | 58 |
| New family | `gbdt:llm:adapter` - `gbdt:llm` | +0.0123 [+0.0060, +0.0184] | 58 |
| Held-out seed | `tabpfn:llm` - `tabpfn` | +0.0015 [+0.0001, +0.0031] | 27 |
| Held-out seed | `gbdt:llm` - `gbdt` | +0.0125 [+0.0080, +0.0176] | 27 |
| Held-out seed | `tabpfn:llm` - `gbdt:llm` | -0.0255 [-0.0370, -0.0160] | 27 |
| Held-out seed | `tabpfn:llm:adapter` - `tabpfn:llm` | -0.0020 [-0.0053, +0.0008] | 27 |
| Held-out seed | `gbdt:llm:adapter` - `gbdt:llm` | -0.0065 [-0.0105, -0.0028] | 27 |
| Leave one seed out | `tabpfn:llm` - `tabpfn` | +0.0008 [-0.0005, +0.0021] | 162 |
| Leave one seed out | `gbdt:llm` - `gbdt` | +0.0041 [+0.0027, +0.0054] | 162 |
| Leave one seed out | `tabpfn:llm` - `gbdt:llm` | -0.0158 [-0.0218, -0.0100] | 162 |
| New programs, seen | `tabpfn:llm` - `tabpfn` | -0.0026 [-0.0051, -0.0005] | 123 |
| New programs, seen | `gbdt:llm` - `gbdt` | +0.0057 [-0.0002, +0.0120] | 123 |
| New programs, seen | `tabpfn:llm` - `gbdt:llm` | -0.0239 [-0.0364, -0.0130] | 123 |
| New programs, seen | `tabpfn:llm:adapter` - `tabpfn:llm` | +0.0007 [-0.0007, +0.0022] | 123 |
| New programs, seen | `gbdt:llm:adapter` - `gbdt:llm` | -0.0033 [-0.0083, +0.0015] | 123 |
| New programs, new | `tabpfn:llm` - `tabpfn` | -0.0018 [-0.0066, +0.0030] | 48 |
| New programs, new | `gbdt:llm` - `gbdt` | +0.0107 [+0.0002, +0.0224] | 48 |
| New programs, new | `tabpfn:llm` - `gbdt:llm` | -0.0144 [-0.0312, -0.0005] | 48 |
| New programs, new | `tabpfn:llm:adapter` - `tabpfn:llm` | +0.0037 [+0.0008, +0.0067] | 48 |
| New programs, new | `gbdt:llm:adapter` - `gbdt:llm` | -0.0016 [-0.0111, +0.0072] | 48 |
| Held-out stage | `tabpfn:llm` - `tabpfn` | -0.0062 [-0.0109, -0.0025] | 18 |
| Held-out stage | `gbdt:llm` - `gbdt` | -0.0261 [-0.0321, -0.0205] | 18 |
| Held-out stage | `tabpfn:llm` - `gbdt:llm` | -0.0031 [-0.0085, +0.0028] | 18 |
| Held-out stage | `tabpfn:llm:adapter` - `tabpfn:llm` | +0.0026 [-0.0004, +0.0057] | 18 |
| Held-out stage | `gbdt:llm:adapter` - `gbdt:llm` | +0.0236 [+0.0176, +0.0298] | 18 |
| Held-out size | `tabpfn:llm` - `tabpfn` | -0.0001 [-0.0021, +0.0020] | 54 |
| Held-out size | `gbdt:llm` - `gbdt` | +0.0112 [+0.0077, +0.0144] | 54 |
| Held-out size | `tabpfn:llm` - `gbdt:llm` | -0.0350 [-0.0457, -0.0242] | 54 |
| Held-out size | `tabpfn:llm:adapter` - `tabpfn:llm` | -0.0018 [-0.0028, -0.0009] | 54 |
| Held-out size | `gbdt:llm:adapter` - `gbdt:llm` | -0.0112 [-0.0158, -0.0066] | 54 |
| Single action, new family | `tabpfn:llm` - `tabpfn` | +0.0566 (3 parents, no interval) | 3 |
| Single action, new family | `gbdt:llm` - `gbdt` | +0.0043 (3 parents, no interval) | 3 |
| Single action, new family | `tabpfn:llm` - `gbdt:llm` | +0.2424 (3 parents, no interval) | 3 |
| Single action, new family | `tabpfn:llm:adapter` - `tabpfn:llm` | -0.0825 (3 parents, no interval) | 3 |
| Single action, new family | `gbdt:llm:adapter` - `gbdt:llm` | +0.0074 (3 parents, no interval) | 3 |
| Single action, held-out seed | `tabpfn:llm` - `tabpfn` | -0.0021 [-0.0055, +0.0015] | 27 |
| Single action, held-out seed | `gbdt:llm` - `gbdt` | +0.0136 [+0.0047, +0.0231] | 27 |
| Single action, held-out seed | `tabpfn:llm` - `gbdt:llm` | -0.0253 [-0.0387, -0.0127] | 27 |
| Single action, held-out seed | `tabpfn:llm:adapter` - `tabpfn:llm` | +0.0026 [-0.0012, +0.0069] | 27 |
| Single action, held-out seed | `gbdt:llm:adapter` - `gbdt:llm` | -0.0032 [-0.0114, +0.0047] | 27 |
| Single action, new programs | `tabpfn:llm` - `tabpfn` | -0.0008 [-0.0021, +0.0003] | 58 |
| Single action, new programs | `gbdt:llm` - `gbdt` | +0.0018 [-0.0031, +0.0060] | 58 |
| Single action, new programs | `tabpfn:llm` - `gbdt:llm` | +0.0028 [+0.0003, +0.0058] | 58 |
| Single action, new programs | `tabpfn:llm:adapter` - `tabpfn:llm` | -0.0003 [-0.0011, +0.0004] | 58 |
| Single action, new programs | `gbdt:llm:adapter` - `gbdt:llm` | +0.0004 [-0.0013, +0.0023] | 58 |
| Single action, held-out stage | `tabpfn:llm` - `tabpfn` | -0.0436 [-0.0544, -0.0322] | 18 |
| Single action, held-out stage | `gbdt:llm` - `gbdt` | -0.0062 [-0.0116, -0.0004] | 18 |
| Single action, held-out stage | `tabpfn:llm` - `gbdt:llm` | -0.0345 [-0.0519, -0.0162] | 18 |
| Single action, held-out stage | `tabpfn:llm:adapter` - `tabpfn:llm` | +0.0047 [-0.0042, +0.0131] | 18 |
| Single action, held-out stage | `gbdt:llm:adapter` - `gbdt:llm` | +0.0323 [+0.0203, +0.0455] | 18 |
| Single action, held-out size | `tabpfn:llm` - `tabpfn` | -0.0239 [-0.0297, -0.0182] | 54 |
| Single action, held-out size | `gbdt:llm` - `gbdt` | +0.0006 [-0.0069, +0.0083] | 54 |
| Single action, held-out size | `tabpfn:llm` - `gbdt:llm` | +0.0048 [-0.0085, +0.0179] | 54 |
| Single action, held-out size | `tabpfn:llm:adapter` - `tabpfn:llm` | -0.0050 [-0.0073, -0.0028] | 54 |
| Single action, held-out size | `gbdt:llm:adapter` - `gbdt:llm` | +0.0002 [-0.0076, +0.0081] | 54 |

## Gap to `gbdt` on new family

`tabpfn` 0.2143, `tabpfn:llm` 0.1936, `gbdt` 0.1393. Share of the gap from `tabpfn` to `gbdt` that `tabpfn:llm` closes: 0.28.

