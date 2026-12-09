# T2s. Label accuracy on single-action programs: per-parent effect MAE and Kendall tau, main units with one action

Table `T2s_single_action`. Written 2026-12-01T21:46:30Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Per-parent effect MAE on `d_c4`, `one_shot`, nats per token

|  | Held-out seed | Leave one seed out | New programs, seen | New programs, new | Held-out stage | Held-out size | New family |
|---|---|---|---|---|---|---|---|
| noise floor | 0.0225 [0.0172, 0.0289] | 0.0225 [0.0172, 0.0289] | 0.0236 [0.0179, 0.0303] | n/a (no_data) | 0.0497 [0.0377, 0.0645] | 0.0079 [0.0053, 0.0107] | 0.0200 [0.0169, 0.0239] |
| units | 378 | 2,037 | 109 | 0 | 234 | 669 | 754 |
| parent_copy | 0.3595 [0.2872, 0.4342] | 0.3696 [0.3343, 0.4064] | 0.3598 [0.2181, 0.5210] | n/a (no_method_output) | 0.5752 [0.4623, 0.7008] | 0.2653 [0.2284, 0.3029] | 0.1680 [0.1442, 0.1932] |
| program_mean | 0.1950 [0.1630, 0.2287] (378 of 378) | 0.2031 [0.1831, 0.2241] (2,037 of 2,037) | 0.2000 [0.1409, 0.2677] (109 of 109) | n/a (no_method_output) | 0.4640 [0.3606, 0.5800] (234 of 234) | 0.2050 [0.1788, 0.2321] (669 of 669) | 0.2334 [0.2122, 0.2549] (754 of 754) |
| parent_copy on program_mean units | 0.3595 [0.2872, 0.4342] (378 of 378) | 0.3696 [0.3343, 0.4064] (2,037 of 2,037) | 0.3598 [0.2181, 0.5210] (109 of 109) | n/a (no_data) | 0.5752 [0.4623, 0.7008] (234 of 234) | 0.2653 [0.2284, 0.3029] (669 of 669) | 0.1680 [0.1442, 0.1932] (754 of 754) |
| action_mean | 0.2965 [0.2707, 0.3229] | 0.2868 [0.2713, 0.3032] | 0.2851 [0.2324, 0.3460] | n/a (no_method_output) | 0.4428 [0.3481, 0.5504] | 0.3341 [0.3109, 0.3582] | 0.3415 [0.3212, 0.3617] |
| lookup | 0.0685 [0.0447, 0.0947] (368 of 378) | 0.0776 [0.0654, 0.0899] (1,983 of 2,037) | 0.0955 [0.0557, 0.1408] (90 of 109) | n/a (no_method_output) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| parent_copy on lookup units | 0.3672 [0.2930, 0.4464] (368 of 368) | 0.3728 [0.3363, 0.4102] (1,983 of 1,983) | 0.3164 [0.1987, 0.4464] (90 of 90) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0.0523 [0.0383, 0.0674] | 0.0727 [0.0614, 0.0841] | 0.0611 [0.0402, 0.0855] | n/a (no_method_output) | 0.3902 [0.3036, 0.4896] | 0.0822 [0.0634, 0.1016] | 0.1212 [0.1063, 0.1367] |
| gbdt:llm | 0.0596 [0.0437, 0.0769] | 0.0759 [0.0638, 0.0881] | 0.0679 [0.0441, 0.0951] | n/a (no_method_output) | 0.3671 [0.2832, 0.4643] | 0.0924 [0.0728, 0.1119] | 0.1172 [0.1007, 0.1344] |
| gbdt:llm:adapter | 0.0580 [0.0422, 0.0747] | n/a (no_method_output) | 0.0628 [0.0408, 0.0869] | n/a (no_method_output) | 0.3871 [0.2981, 0.4895] | 0.0849 [0.0685, 0.1014] | 0.1355 [0.1202, 0.1514] |
| gbdt:reduced | 0.1259 [0.0928, 0.1585] | 0.1418 [0.1217, 0.1623] | 0.0945 [0.0603, 0.1354] | n/a (no_method_output) | 0.4235 [0.3258, 0.5341] | 0.1900 [0.1630, 0.2181] | 0.2208 [0.1998, 0.2420] |
| gbdt:reduced:with_history | 0.0535 [0.0380, 0.0702] | 0.0749 [0.0630, 0.0864] | 0.0507 [0.0355, 0.0686] | n/a (no_method_output) | 0.4017 [0.3095, 0.5038] | 0.1070 [0.0867, 0.1322] | 0.0992 [0.0801, 0.1207] |
| gbdt:with_history | 0.0502 [0.0366, 0.0649] | 0.0689 [0.0582, 0.0800] | 0.0595 [0.0382, 0.0852] | n/a (no_method_output) | 0.3817 [0.2944, 0.4818] | 0.0729 [0.0589, 0.0867] | 0.1144 [0.1038, 0.1255] |
| scaling_law | 0.1843 [0.1542, 0.2182] (203 of 378) | 0.1831 [0.1647, 0.2007] (1,130 of 2,037) | 0.1554 [0.0959, 0.2258] (50 of 109) | n/a (no_method_output) | 0.5148 [0.4004, 0.6258] (124 of 234) | 0.6090 [0.5020, 0.7386] (376 of 669) | n/a (no_data) |
| parent_copy on scaling_law units | 0.6244 [0.4986, 0.7537] (203 of 203) | 0.6046 [0.5479, 0.6609] (1,130 of 1,130) | 0.6668 [0.3892, 0.9660] (50 of 50) | n/a (no_data) | 0.9447 [0.7804, 1.1094] (124 of 124) | 0.4619 [0.3882, 0.5344] (376 of 376) | n/a (no_data) |
| tabpfn | 0.0408 [0.0287, 0.0543] | 0.0642 [0.0543, 0.0745] | 0.0290 [0.0194, 0.0404] | n/a (no_method_output) | 0.3675 [0.2833, 0.4636] | 0.0698 [0.0515, 0.0895] | 0.2000 [0.1697, 0.2312] |
| tabpfn:fullstate | 0.0408 [0.0287, 0.0543] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) |
| tabpfn:llm | 0.0414 [0.0285, 0.0552] | 0.0639 [0.0537, 0.0740] | 0.0266 [0.0181, 0.0370] | n/a (no_method_output) | 0.3640 [0.2801, 0.4591] | 0.0699 [0.0516, 0.0899] | 0.1827 [0.1542, 0.2125] |
| tabpfn:llm:adapter | 0.0400 [0.0287, 0.0517] | n/a (no_method_output) | 0.0283 [0.0191, 0.0393] | n/a (no_method_output) | 0.3663 [0.2826, 0.4626] | 0.0689 [0.0510, 0.0888] | 0.1780 [0.1499, 0.2076] |
| tabpfn:llm:cardonly | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | 0.2274 [0.1909, 0.2670] |
| tabpfn:stepwise | 0.0573 [0.0386, 0.0778] | 0.0671 [0.0562, 0.0779] | 0.0252 [0.0159, 0.0368] | n/a (no_method_output) | 0.3419 [0.2602, 0.4356] | 0.1423 [0.1261, 0.1586] | 0.2303 [0.2082, 0.2549] |
| fewshot_llm | 0.0974 [0.0757, 0.1206] (376 of 378) | 0.1260 [0.1066, 0.1456] (2,028 of 2,037) | 0.1454 [0.0983, 0.1993] (109 of 109) | n/a (no_method_output) | 0.4146 [0.3121, 0.5294] (234 of 234) | 0.1674 [0.1408, 0.1964] (665 of 669) | 0.3480 [0.3018, 0.3922] (751 of 754) |
| parent_copy on fewshot_llm units | 0.3600 [0.2877, 0.4346] (376 of 376) | 0.3701 [0.3347, 0.4067] (2,028 of 2,028) | 0.3598 [0.2181, 0.5210] (109 of 109) | n/a (no_data) | 0.5752 [0.4623, 0.7008] (234 of 234) | 0.2659 [0.2293, 0.3036] (665 of 665) | 0.1685 [0.1449, 0.1935] (751 of 751) |
| latent_wm | 0.0562 [0.0407, 0.0727] | 0.1052 [0.0881, 0.1223] | 0.1331 [0.0904, 0.1798] | n/a (no_method_output) | 0.3530 [0.2767, 0.4437] | 0.4137 [0.3835, 0.4455] | 0.6271 [0.5711, 0.6850] |
| forkcast | 0.0945 [0.0682, 0.1221] | n/a (no_method_output) | 0.0730 [0.0486, 0.0999] | n/a (no_method_output) | 0.4417 [0.3424, 0.5534] | 0.1125 [0.0911, 0.1344] | 0.1104 [0.0938, 0.1284] |
| forkcast:effects | 0.0755 [0.0563, 0.0946] | n/a (no_method_output) | 0.0608 [0.0377, 0.0877] | n/a (no_method_output) | 0.4249 [0.3306, 0.5310] | 0.1039 [0.0835, 0.1240] | 0.1093 [0.0965, 0.1236] |
| forkcast:effects:oneshot | 0.0722 [0.0533, 0.0949] | n/a (no_method_output) | 0.0572 [0.0383, 0.0795] | n/a (no_method_output) | 0.4497 [0.3507, 0.5609] | 0.0899 [0.0754, 0.1055] | 0.1271 [0.1137, 0.1426] |
| forkcast:effects:with_history | 0.0857 [0.0631, 0.1102] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) |
| forkcast:oneshot | 0.0741 [0.0580, 0.0929] | n/a (no_method_output) | 0.0831 [0.0530, 0.1155] | n/a (no_method_output) | 0.4866 [0.3859, 0.5995] | 0.1067 [0.0906, 0.1234] | 0.1605 [0.1416, 0.1800] |
| forkcast:with_history | 0.0855 [0.0635, 0.1094] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) |

## Kendall tau-b over all single-action programs of a parent (parent-level, no tie threshold), then averaged over parents

|  | Held-out seed | Leave one seed out | New programs, seen | New programs, new | Held-out stage | Held-out size | New family |
|---|---|---|---|---|---|---|---|
| parent_copy | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| program_mean | 0.7648 [0.7338, 0.7973] | 0.7693 [0.7511, 0.7875] | 0.7160 [0.4568, 0.9259] | n/a (no_data) | 0.6115 [0.5384, 0.6836] | 0.7229 [0.6932, 0.7510] | 0.6718 [0.6403, 0.7032] |
| action_mean | 0.6484 [0.5954, 0.7054] | 0.6683 [0.6410, 0.6977] | 0.0864 [-0.2346, 0.4321] | n/a (no_data) | 0.4876 [0.4305, 0.5431] | 0.7003 [0.6666, 0.7339] | 0.5757 [0.5189, 0.6348] |
| lookup | 0.8692 [0.8198, 0.9159] (368 of 378) | 0.8875 [0.8695, 0.9053] (1,983 of 2,037) | 0.6296 [0.2593, 0.9630] (90 of 109) | n/a (no_data) | n/a (no_data) | n/a (no_data) | n/a (no_data) |
| gbdt | 0.9202 [0.8950, 0.9430] | 0.9007 [0.8847, 0.9170] | 0.7901 [0.5679, 0.9753] | n/a (no_data) | 0.6077 [0.5394, 0.6751] | 0.8606 [0.8328, 0.8884] | 0.6820 [0.6378, 0.7281] |
| gbdt:llm | 0.9105 [0.8844, 0.9357] | 0.8928 [0.8778, 0.9084] | 0.8642 [0.6790, 1.0000] | n/a (no_data) | 0.5994 [0.5235, 0.6706] | 0.8585 [0.8286, 0.8881] | 0.6859 [0.6362, 0.7365] |
| gbdt:llm:adapter | 0.9145 [0.8909, 0.9365] | n/a (no_method_output) | 0.8272 [0.6296, 0.9753] | n/a (no_data) | 0.6179 [0.5546, 0.6796] | 0.8632 [0.8373, 0.8898] | 0.6716 [0.6240, 0.7224] |
| gbdt:reduced | 0.8559 [0.8193, 0.8901] | 0.8413 [0.8197, 0.8627] | 0.8025 [0.6049, 0.9753] | n/a (no_data) | 0.6178 [0.5482, 0.6865] | 0.7636 [0.7266, 0.8005] | 0.7169 [0.6741, 0.7597] |
| gbdt:reduced:with_history | 0.9219 [0.8999, 0.9414] | 0.8955 [0.8781, 0.9130] | 0.8148 [0.5926, 1.0000] | n/a (no_data) | 0.6387 [0.5717, 0.7042] | 0.8121 [0.7821, 0.8422] | 0.6831 [0.6172, 0.7497] |
| gbdt:with_history | 0.9219 [0.8958, 0.9455] | 0.9028 [0.8868, 0.9187] | 0.7160 [0.4568, 0.9383] | n/a (no_data) | 0.6081 [0.5367, 0.6790] | 0.8730 [0.8430, 0.9029] | 0.6496 [0.6002, 0.6997] |
| scaling_law | 0.8751 [0.7848, 0.9347] (203 of 378) | 0.8972 [0.8628, 0.9267] (1,130 of 2,037) | 0.3333 [-0.3333, 1.0000] (50 of 109) | n/a (no_data) | 0.8668 [0.8192, 0.9084] (124 of 234) | 0.9212 [0.8993, 0.9420] (376 of 669) | n/a (no_data) |
| tabpfn | 0.9284 [0.9015, 0.9520] | 0.9201 [0.9068, 0.9340] | 0.9383 [0.8395, 1.0000] | n/a (no_data) | 0.6825 [0.6254, 0.7380] | 0.8894 [0.8669, 0.9133] | 0.6099 [0.5747, 0.6444] |
| tabpfn:fullstate | 0.9276 [0.9007, 0.9512] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) |
| tabpfn:llm | 0.9324 [0.9056, 0.9544] | 0.9161 [0.9016, 0.9302] | 0.8642 [0.6790, 1.0000] | n/a (no_data) | 0.6544 [0.6007, 0.7045] | 0.8996 [0.8749, 0.9237] | 0.5962 [0.5552, 0.6351] |
| tabpfn:llm:adapter | 0.9284 [0.9015, 0.9512] | n/a (no_method_output) | 0.8642 [0.6790, 1.0000] | n/a (no_data) | 0.6470 [0.5871, 0.7049] | 0.8724 [0.8492, 0.8963] | 0.6255 [0.5864, 0.6646] |
| tabpfn:llm:cardonly | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | 0.5661 [0.5311, 0.5998] |
| tabpfn:stepwise | 0.9324 [0.9072, 0.9569] | 0.9206 [0.9067, 0.9347] | 0.8765 [0.7037, 1.0000] | n/a (no_data) | 0.6299 [0.5623, 0.6961] | 0.7789 [0.7435, 0.8140] | 0.6581 [0.6219, 0.6904] |
| fewshot_llm | 0.8077 [0.7494, 0.8594] (376 of 378) | 0.8021 [0.7773, 0.8263] (2,028 of 2,037) | 0.5802 [0.2840, 0.8519] | n/a (no_data) | 0.5815 [0.5067, 0.6544] | 0.7470 [0.7043, 0.7909] (665 of 669) | 0.6516 [0.5940, 0.7033] (751 of 754) |
| latent_wm | 0.8763 [0.8339, 0.9137] | 0.8153 [0.7912, 0.8395] | 0.4321 [0.1111, 0.7043] | n/a (no_data) | 0.5236 [0.4581, 0.5903] | 0.8007 [0.7698, 0.8308] | 0.6834 [0.6193, 0.7498] |
| forkcast | 0.8610 [0.8232, 0.8941] | n/a (no_method_output) | 0.7654 [0.5552, 0.9506] | n/a (no_data) | 0.5588 [0.4895, 0.6263] | 0.8706 [0.8410, 0.8989] | 0.7268 [0.6731, 0.7828] |
| forkcast:effects | 0.8713 [0.8318, 0.9075] | n/a (no_method_output) | 0.7160 [0.4568, 0.9259] | n/a (no_data) | 0.6229 [0.5608, 0.6818] | 0.8779 [0.8509, 0.9039] | 0.6745 [0.6207, 0.7276] |
| forkcast:effects:oneshot | 0.8980 [0.8691, 0.9241] | n/a (no_method_output) | 0.8025 [0.5802, 1.0000] | n/a (no_data) | 0.6206 [0.5517, 0.6883] | 0.8522 [0.8237, 0.8805] | 0.7183 [0.6652, 0.7738] |
| forkcast:effects:with_history | 0.8537 [0.8055, 0.8984] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) |
| forkcast:oneshot | 0.8988 [0.8747, 0.9206] | n/a (no_method_output) | 0.6914 [0.4321, 0.9136] | n/a (no_data) | 0.5520 [0.4767, 0.6278] | 0.8381 [0.8095, 0.8670] | 0.6984 [0.6427, 0.7557] |
| forkcast:with_history | 0.8480 [0.8085, 0.8857] | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) | n/a (no_method_output) |

## Notes

- An addition to the spec, not one of its tables: the cells of T2 restricted to main units with one action, next to a parent-level Kendall tau that matches the definition in code/wm/metrics.py (all programs of a parent, tau-b, no tie threshold). The spec's set-level ranking metrics are in T3.
