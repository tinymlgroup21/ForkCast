# T5b. Sibling interactions I = d(A then B) - d(A) - d(B), `d_c4`, nats per token

Table `T5b_interactions`. Written 2026-11-30T17:47:30Z. Label version v3. Unit table hash `c2d6b10d0f5f`. Splits manifest hash `b08e5070a14a`.

## Measured, all labelled train and val units, triples without a cpt action

|  | Triples | Mean | Median | Mean absolute | Share above noise |
|---|---|---|---|---|---|
| prune then quant | 411 | -0.0220 | -0.0013 | 0.0455 | 0.1776 |
| prune then train | 611 | -0.9728 | -0.6457 | 0.9728 | 0.9051 |
| train then quant | 393 | -0.0386 | -0.0018 | 0.0419 | 0.1425 |
| train then prune | 421 | -0.2129 | -0.0581 | 0.2415 | 0.5653 |

## Measured, triples with a cpt action

|  | Triples | Mean | Median | Mean absolute | Share above noise |
|---|---|---|---|---|---|
| all cpt triples | 335 | -0.3198 | -0.0925 | 0.3294 | 0.6537 |
| train then prune | 291 | -0.3630 | -0.1387 | 0.3739 | 0.7285 |
| train then quant | 44 | -0.0345 | -0.0054 | 0.0350 | 0.1591 |

## Measured, by method pair (triples without a cpt action)

|  | Triples | Mean | Median | Mean absolute | Share above noise |
|---|---|---|---|---|---|
| lora rank 16 budget 1 then gptq 4 | 220 | -0.0455 | -0.0049 | 0.0461 | 0.1591 |
| wanda 0.5 then lora rank 16 budget 1 | 220 | -0.5217 | -0.3408 | 0.5217 | 0.9227 |
| sparsegpt 0.5 then gptq 4 | 111 | -0.0364 | -0.0061 | 0.0443 | 0.1351 |
| lora rank 16 budget 1 then magnitude 2:4 | 17 | -0.2117 | -0.0940 | 0.2603 | 0.7059 |
| ft r 0.1 budget 1 then gptq 4 | 16 | -0.0406 | -0.0080 | 0.0407 | 0.0625 |
| ft r 0.1 budget 1 then rtn 4 | 15 | -0.0779 | -0.0475 | 0.0878 | 0.4000 |
| ft r 0.1 budget 1 then sparsegpt 2:4 | 15 | -0.2540 | -0.1367 | 0.2740 | 0.7333 |
| magnitude 0.3 then ft r 0.1 budget 1 | 15 | -1.0688 | -0.7683 | 1.0688 | 0.9333 |
| magnitude 0.3 then gptq 4 | 15 | -0.0246 | -0.0005 | 0.0297 | 0.0667 |
| sparsegpt 2:4 then lora rank 16 budget 1 | 15 | -0.8094 | -0.8068 | 0.8094 | 1.0000 |
| magnitude 2:4 then lora rank 16 budget 1 | 14 | -1.8136 | -1.7747 | 1.8136 | 1.0000 |
| magnitude 2:4 then rtn 4 | 14 | 0.0014 | -0.0005 | 0.1855 | 0.5714 |
| ft r 0.1 budget 1 then wanda 0.5 | 13 | -0.1105 | -0.0256 | 0.1221 | 0.4615 |
| lora rank 16 budget 1 then sparsegpt 2:4 | 13 | -0.2929 | -0.0347 | 0.3024 | 0.4615 |
| wanda 0.5 then gptq 4 | 13 | 0.0234 | 0.0061 | 0.0354 | 0.1538 |
| ft r 0.1 budget 1 then magnitude 0.3 | 12 | -0.2071 | -0.1336 | 0.2493 | 0.6667 |
| lora rank 16 budget 1 then wanda 0.5 | 12 | -0.2021 | -0.0740 | 0.2061 | 0.6667 |
| magnitude 0.5 then gptq 4 | 12 | -0.0772 | -0.0797 | 0.0792 | 0.4167 |
| magnitude 0.5 then lora rank 16 budget 1 | 12 | -1.5251 | -1.7992 | 1.5251 | 1.0000 |
| magnitude 2:4 then ft r 0.3 budget 1 | 12 | -2.8385 | -3.1488 | 2.8385 | 1.0000 |
| magnitude 2:4 then gptq 4 | 12 | -0.0396 | 0.0120 | 0.0662 | 0.3333 |
| wanda 0.5 then rtn 4 | 12 | -0.0393 | -0.0052 | 0.0755 | 0.4167 |
| lora rank 16 budget 1 then sparsegpt 0.3 | 11 | -0.1304 | -0.0112 | 0.1319 | 0.4545 |
| lora rank 16 budget 1 then wanda 2:4 | 11 | -0.1468 | -0.0032 | 0.1985 | 0.7273 |
| magnitude 0.3 then ft r 0.3 budget 1 | 11 | -0.4116 | -0.1868 | 0.4116 | 1.0000 |
| magnitude 0.3 then lora rank 16 budget 1 | 11 | -0.9993 | -0.6378 | 0.9993 | 0.7273 |
| sparsegpt 2:4 then ft r 0.1 budget 1 | 11 | -1.1790 | -1.0103 | 1.1790 | 1.0000 |
| sparsegpt 2:4 then gptq 6 | 11 | 0.0017 | 0.0007 | 0.0040 | 0.0000 |
| sparsegpt 2:4 then rtn 4 | 11 | -0.0335 | 0.0004 | 0.0712 | 0.2727 |
| ft r 0.1 budget 1 then sparsegpt 0.3 | 10 | -0.0121 | 0.0009 | 0.0152 | 0.1000 |
| ft r 0.1 budget 1 then wanda 2:4 | 10 | -0.2683 | -0.0755 | 0.2984 | 0.6000 |
| lora rank 16 budget 1 then magnitude 0.3 | 10 | -0.0404 | -0.0782 | 0.1395 | 0.7000 |
| magnitude 0.5 then rtn 4 | 10 | -0.1059 | -0.0742 | 0.1059 | 0.7000 |
| magnitude 2:4 then ft r 0.1 budget 1 | 10 | -2.9683 | -3.0389 | 2.9683 | 1.0000 |
| sparsegpt 0.3 then rtn 4 | 10 | -0.0223 | -0.0147 | 0.0226 | 0.2000 |
| sparsegpt 0.5 then ft r 0.1 budget 1 | 10 | -0.6092 | -0.4231 | 0.6092 | 0.8000 |
| sparsegpt 0.5 then rtn 4 | 10 | -0.0281 | -0.0107 | 0.0509 | 0.4000 |
| sparsegpt 2:4 then lora rank 16 budget 0.5 | 10 | -0.5365 | -0.5091 | 0.5365 | 0.9000 |
| wanda 0.5 then ft r 0.1 budget 1 | 10 | -0.9172 | -1.0500 | 0.9172 | 1.0000 |
| ft r 0.1 budget 1 then magnitude 2:4 | 9 | -0.1730 | -0.0748 | 0.2330 | 0.5556 |
| ft r 0.1 budget 1 then sparsegpt 0.5 | 9 | -0.2269 | -0.0600 | 0.2290 | 0.5556 |
| ft r 0.3 budget 0.5 then magnitude 0.3 | 9 | -0.2975 | -0.0882 | 0.3042 | 0.6667 |
| lora rank 16 budget 1 then gptq 6 | 9 | -0.0019 | -0.0011 | 0.0022 | 0.0000 |
| lora rank 16 budget 1 then rtn 4 | 9 | -0.0079 | -0.0018 | 0.0567 | 0.3333 |
| lora rank 16 budget 1 then wanda 0.3 | 9 | -0.0351 | 0.0001 | 0.0368 | 0.2222 |
| magnitude 0.3 then gptq 6 | 9 | -0.0185 | -0.0001 | 0.0189 | 0.1111 |
| magnitude 0.3 then rtn 4 | 9 | -0.1176 | -0.0572 | 0.1188 | 0.4444 |
| magnitude 0.5 then gptq 6 | 9 | -0.0021 | -0.0005 | 0.0053 | 0.0000 |
| wanda 0.3 then gptq 4 | 9 | -0.0152 | -0.0059 | 0.0307 | 0.0000 |
| ft r 0.1 budget 1 then magnitude 0.5 | 8 | -0.1865 | -0.0643 | 0.2775 | 0.8750 |
| ft r 0.3 budget 1 then magnitude 0.3 | 8 | -0.3351 | -0.1740 | 0.3369 | 0.6250 |
| lora rank 16 budget 0.5 then magnitude 0.5 | 8 | -0.2565 | -0.2778 | 0.2565 | 0.6250 |
| lora rank 16 budget 0.5 then sparsegpt 2:4 | 8 | -0.1262 | -0.0042 | 0.1349 | 0.3750 |
| magnitude 2:4 then lora rank 32 budget 1 | 8 | -2.5181 | -2.3711 | 2.5181 | 1.0000 |
| sparsegpt 2:4 then gptq 4 | 8 | -0.0332 | -0.0063 | 0.0400 | 0.2500 |
| wanda 0.3 then rtn 4 | 8 | -0.0193 | -0.0081 | 0.0193 | 0.1250 |
| wanda 2:4 then gptq 4 | 8 | -0.0409 | -0.0004 | 0.0674 | 0.2500 |
| ft r 0.3 budget 0.5 then magnitude 0.5 | 7 | -0.6186 | -0.5422 | 0.6186 | 0.8571 |
| ft r 0.3 budget 1 then gptq 4 | 7 | -0.1108 | -0.0776 | 0.1116 | 0.2857 |
| ft r 0.3 budget 1 then magnitude 0.5 | 7 | -0.8335 | -0.9144 | 0.8335 | 0.8571 |
| lora rank 16 budget 0.5 then magnitude 0.3 | 7 | -0.1041 | -0.0316 | 0.1067 | 0.2857 |
| lora rank 16 budget 1 then magnitude 0.5 | 7 | -0.3237 | -0.2715 | 0.3256 | 0.7143 |
| lora rank 16 budget 1 then rtn 8 | 7 | -0.0001 | -0.0001 | 0.0002 | 0.0000 |
| lora rank 8 budget 1 then rtn 4 | 7 | 0.0212 | 0.0002 | 0.0232 | 0.0000 |
| magnitude 0.5 then ft r 0.3 budget 0.5 | 7 | -3.3335 | -3.5064 | 3.3335 | 1.0000 |
| magnitude 0.5 then lora rank 8 budget 0.5 | 7 | -2.1026 | -2.1693 | 2.1026 | 1.0000 |
| sparsegpt 2:4 then ft r 0.3 budget 1 | 7 | -0.8948 | -0.7814 | 0.8948 | 1.0000 |
| wanda 0.3 then lora rank 16 budget 1 | 7 | -0.0501 | -0.0218 | 0.0501 | 0.1429 |
| wanda 0.5 then lora rank 16 budget 0.5 | 7 | -0.4870 | -0.2657 | 0.4870 | 1.0000 |
| wanda 2:4 then ft r 0.1 budget 1 | 7 | -1.6492 | -1.8031 | 1.6492 | 1.0000 |
| wanda 2:4 then rtn 4 | 7 | 0.2279 | 0.0635 | 0.2279 | 0.7143 |
| ft r 0.1 budget 0.5 then gptq 4 | 6 | -0.0540 | -0.0537 | 0.0545 | 0.1667 |
| ft r 0.1 budget 1 then gptq 6 | 6 | -0.0016 | -0.0013 | 0.0016 | 0.0000 |
| ft r 0.1 budget 1 then wanda 0.3 | 6 | -0.0786 | -0.0467 | 0.0791 | 0.3333 |
| lora rank 16 budget 0.5 then gptq 4 | 6 | -0.0202 | -0.0002 | 0.0208 | 0.1667 |
| lora rank 16 budget 0.5 then sparsegpt 0.5 | 6 | -0.1226 | -0.0054 | 0.1289 | 0.3333 |
| lora rank 16 budget 0.5 then wanda 0.5 | 6 | -0.1045 | -0.0086 | 0.1083 | 0.1667 |
| lora rank 16 budget 1 then sparsegpt 0.5 | 6 | -0.0238 | 0.0015 | 0.0305 | 0.1667 |
| lora rank 32 budget 0.5 then magnitude 2:4 | 6 | -0.2667 | -0.2512 | 0.3388 | 0.8333 |
| lora rank 8 budget 0.5 then wanda 0.5 | 6 | -0.3132 | -0.2821 | 0.3151 | 0.5000 |
| lora rank 8 budget 1 then sparsegpt 2:4 | 6 | -0.1740 | -0.0847 | 0.1904 | 0.6667 |
| magnitude 0.3 then lora rank 8 budget 0.5 | 6 | -0.3120 | -0.2984 | 0.3120 | 0.6667 |
| magnitude 0.5 then ft r 0.1 budget 1 | 6 | -2.7211 | -2.9649 | 2.7211 | 1.0000 |
| magnitude 0.5 then ft r 0.3 budget 1 | 6 | -2.1313 | -2.6686 | 2.1313 | 1.0000 |
| magnitude 2:4 then ft r 0.3 budget 0.5 | 6 | -3.1325 | -3.7011 | 3.1325 | 1.0000 |
| sparsegpt 0.3 then ft r 0.1 budget 1 | 6 | -0.1245 | -0.0389 | 0.1245 | 0.5000 |
| sparsegpt 0.5 then gptq 6 | 6 | -0.0005 | 0.0000 | 0.0011 | 0.0000 |
| sparsegpt 0.5 then lora rank 16 budget 1 | 6 | -0.2670 | -0.2010 | 0.2670 | 1.0000 |
| sparsegpt 2:4 then lora rank 32 budget 1 | 6 | -0.6002 | -0.5346 | 0.6002 | 1.0000 |
| wanda 0.3 then ft r 0.1 budget 1 | 6 | -0.0697 | -0.0404 | 0.0697 | 0.5000 |
| wanda 0.5 then gptq 6 | 6 | 0.0029 | 0.0002 | 0.0034 | 0.0000 |
| wanda 2:4 then lora rank 16 budget 1 | 6 | -1.5824 | -1.6637 | 1.5824 | 1.0000 |
| ft r 0.1 budget 0.5 then magnitude 2:4 | 5 | -0.3971 | -0.3852 | 0.4648 | 1.0000 |
| ft r 0.1 budget 0.5 then sparsegpt 0.3 | 5 | -0.1203 | -0.0067 | 0.1206 | 0.4000 |
| ft r 0.3 budget 0.5 then magnitude 2:4 | 5 | -0.5634 | -0.3355 | 0.6869 | 1.0000 |
| lora rank 16 budget 0.5 then magnitude 2:4 | 5 | -0.0686 | -0.0187 | 0.1440 | 0.8000 |
| lora rank 16 budget 0.5 then rtn 4 | 5 | -0.0444 | -0.0642 | 0.0496 | 0.2000 |
| lora rank 16 budget 1 then gptq 8 | 5 | -0.0001 | -0.0001 | 0.0001 | 0.0000 |
| lora rank 32 budget 1 then magnitude 2:4 | 5 | -0.0500 | 0.0698 | 0.1581 | 1.0000 |
| lora rank 8 budget 0.5 then rtn 4 | 5 | -0.0211 | -0.0012 | 0.0612 | 0.0000 |
| lora rank 8 budget 1 then magnitude 0.3 | 5 | -0.1724 | 0.0018 | 0.1801 | 0.6000 |
| lora rank 8 budget 1 then magnitude 0.5 | 5 | 0.1446 | -0.0037 | 0.3284 | 0.4000 |
| magnitude 0.3 then ft r 0.1 budget 0.5 | 5 | -0.3602 | -0.1724 | 0.3602 | 1.0000 |
| magnitude 0.3 then lora rank 32 budget 0.5 | 5 | -0.4616 | -0.1153 | 0.4616 | 0.8000 |
| magnitude 0.3 then rtn 8 | 5 | 0.0022 | -0.0002 | 0.0030 | 0.0000 |
| magnitude 0.5 then ft r 0.1 budget 0.5 | 5 | -2.2163 | -2.4087 | 2.2163 | 1.0000 |
| magnitude 0.5 then gptq 8 | 5 | -0.0000 | -0.0001 | 0.0003 | 0.0000 |
| magnitude 0.5 then lora rank 16 budget 0.5 | 5 | -1.5931 | -1.5617 | 1.5931 | 1.0000 |
| magnitude 0.5 then lora rank 32 budget 0.5 | 5 | -1.8986 | -2.1749 | 1.8986 | 1.0000 |
| magnitude 2:4 then gptq 6 | 5 | 0.0001 | -0.0001 | 0.0049 | 0.0000 |
| magnitude 2:4 then gptq 8 | 5 | -0.0136 | 0.0010 | 0.0205 | 0.0000 |
| sparsegpt 0.3 then gptq 4 | 5 | -0.0928 | -0.0678 | 0.0928 | 0.4000 |
| sparsegpt 0.3 then lora rank 16 budget 0.5 | 5 | -0.0927 | -0.0298 | 0.0927 | 0.4000 |
| sparsegpt 0.5 then rtn 8 | 5 | -0.0017 | -0.0017 | 0.0017 | 0.0000 |
| wanda 0.3 then gptq 6 | 5 | -0.0004 | -0.0002 | 0.0012 | 0.0000 |
| wanda 0.3 then lora rank 16 budget 0.5 | 5 | -0.1796 | -0.1611 | 0.1796 | 0.6000 |
| wanda 2:4 then gptq 6 | 5 | -0.0079 | -0.0078 | 0.0088 | 0.0000 |
| ft r 0.1 budget 0.5 then magnitude 0.3 | 4 | -0.3607 | -0.3658 | 0.3627 | 0.7500 |
| ft r 0.1 budget 0.5 then wanda 0.5 | 4 | -0.4014 | -0.4451 | 0.4014 | 0.7500 |
| ft r 0.1 budget 1 then rtn 8 | 4 | -0.0002 | -0.0001 | 0.0002 | 0.0000 |
| ft r 0.3 budget 0.5 then gptq 6 | 4 | -0.0041 | -0.0043 | 0.0042 | 0.0000 |
| ft r 0.3 budget 0.5 then sparsegpt 0.5 | 4 | -0.3520 | -0.0831 | 0.3520 | 0.5000 |
| ft r 0.3 budget 0.5 then wanda 0.5 | 4 | -0.3863 | -0.4123 | 0.3923 | 1.0000 |
| ft r 0.3 budget 1 then magnitude 2:4 | 4 | -0.5339 | -0.6053 | 0.5431 | 0.7500 |
| ft r 0.3 budget 1 then sparsegpt 2:4 | 4 | -0.6083 | -0.7460 | 0.6227 | 0.7500 |
| ft r 0.3 budget 1 then wanda 0.5 | 4 | -0.0509 | 0.0139 | 0.0868 | 0.5000 |
| lora rank 16 budget 0.5 then gptq 6 | 4 | -0.0022 | -0.0017 | 0.0022 | 0.0000 |
| lora rank 16 budget 0.5 then gptq 8 | 4 | -0.0003 | -0.0002 | 0.0003 | 0.0000 |
| lora rank 16 budget 0.5 then wanda 0.3 | 4 | -0.0322 | 0.0001 | 0.0331 | 0.0000 |
| lora rank 16 budget 0.5 then wanda 2:4 | 4 | -0.0446 | 0.0022 | 0.0879 | 0.5000 |
| lora rank 32 budget 0.5 then gptq 4 | 4 | -0.0657 | -0.0569 | 0.0669 | 0.2500 |
| lora rank 32 budget 0.5 then rtn 4 | 4 | -0.0091 | -0.0115 | 0.0107 | 0.0000 |
| lora rank 32 budget 1 then magnitude 0.3 | 4 | -0.1185 | -0.0495 | 0.1238 | 0.5000 |
| lora rank 32 budget 1 then sparsegpt 0.3 | 4 | -0.2603 | -0.1672 | 0.2611 | 0.5000 |
| lora rank 8 budget 0.5 then gptq 4 | 4 | -0.0694 | -0.0390 | 0.0694 | 0.2500 |
| magnitude 0.5 then lora rank 8 budget 1 | 4 | -1.9752 | -2.5072 | 1.9752 | 1.0000 |
| magnitude 2:4 then ft r 0.1 budget 0.5 | 4 | -3.0226 | -2.6490 | 3.0226 | 1.0000 |
| magnitude 2:4 then lora rank 16 budget 0.5 | 4 | -2.0705 | -1.6157 | 2.0705 | 1.0000 |
| magnitude 2:4 then lora rank 8 budget 0.5 | 4 | -2.1217 | -2.0250 | 2.1217 | 1.0000 |
| magnitude 2:4 then rtn 8 | 4 | -0.0215 | -0.0027 | 0.0215 | 0.0000 |
| sparsegpt 0.3 then gptq 6 | 4 | -0.0015 | -0.0014 | 0.0015 | 0.0000 |
| sparsegpt 0.3 then lora rank 16 budget 1 | 4 | -0.1803 | -0.1010 | 0.1803 | 0.5000 |
| sparsegpt 0.3 then lora rank 32 budget 1 | 4 | -0.2495 | -0.2602 | 0.2495 | 0.5000 |
| sparsegpt 0.5 then lora rank 16 budget 0.5 | 4 | -0.1898 | -0.1729 | 0.1898 | 0.7500 |
| sparsegpt 2:4 then gptq 8 | 4 | -0.0003 | 0.0004 | 0.0015 | 0.0000 |
| sparsegpt 2:4 then rtn 8 | 4 | -0.0013 | -0.0012 | 0.0013 | 0.0000 |
| wanda 0.3 then gptq 8 | 4 | 0.0000 | 0.0002 | 0.0004 | 0.0000 |
| wanda 0.3 then rtn 8 | 4 | -0.0017 | -0.0007 | 0.0017 | 0.0000 |
| wanda 0.5 then gptq 8 | 4 | 0.0001 | 0.0001 | 0.0001 | 0.0000 |
| wanda 0.5 then lora rank 32 budget 0.5 | 4 | -0.5952 | -0.4152 | 0.5952 | 0.7500 |
| wanda 0.5 then lora rank 8 budget 1 | 4 | -0.5962 | -0.3876 | 0.5962 | 0.7500 |
| wanda 2:4 then gptq 8 | 4 | -0.0000 | -0.0000 | 0.0010 | 0.0000 |
| wanda 2:4 then rtn 8 | 4 | 0.0032 | 0.0008 | 0.0036 | 0.0000 |
| ft r 0.1 budget 0.5 then rtn 4 | 3 | -0.0207 | 0.0016 | 0.0239 | 0.3333 |
| ft r 0.1 budget 0.5 then sparsegpt 2:4 | 3 | -0.0446 | -0.0177 | 0.0446 | 0.3333 |
| ft r 0.1 budget 1 then gptq 8 | 3 | -0.0002 | -0.0001 | 0.0002 | 0.0000 |
| ft r 0.3 budget 1 then sparsegpt 0.5 | 3 | -0.5419 | -0.0217 | 0.5435 | 0.3333 |
| ft r 0.3 budget 1 then wanda 2:4 | 3 | 0.0264 | 0.0444 | 0.0785 | 0.3333 |
| lora rank 32 budget 0.5 then magnitude 0.5 | 3 | -0.1104 | -0.0024 | 0.1514 | 0.6667 |
| lora rank 32 budget 0.5 then sparsegpt 0.5 | 3 | -0.6418 | -0.7201 | 0.6418 | 0.6667 |
| lora rank 32 budget 0.5 then sparsegpt 2:4 | 3 | -0.2699 | -0.2213 | 0.2719 | 0.6667 |
| lora rank 32 budget 1 then gptq 4 | 3 | -0.0997 | -0.0818 | 0.1000 | 0.3333 |
| lora rank 32 budget 1 then rtn 4 | 3 | -0.0234 | -0.0071 | 0.0255 | 0.0000 |
| lora rank 8 budget 0.5 then magnitude 0.3 | 3 | -0.3510 | -0.4010 | 0.3510 | 0.6667 |
| lora rank 8 budget 0.5 then magnitude 2:4 | 3 | -0.2668 | -0.3186 | 0.2851 | 1.0000 |
| lora rank 8 budget 1 then gptq 8 | 3 | -0.0002 | -0.0004 | 0.0005 | 0.0000 |
| lora rank 8 budget 1 then sparsegpt 0.5 | 3 | -0.2577 | -0.1090 | 0.2650 | 0.6667 |
| magnitude 0.3 then ft r 0.3 budget 0.5 | 3 | -0.6365 | -0.7650 | 0.6365 | 1.0000 |
| magnitude 0.3 then gptq 8 | 3 | 0.0064 | 0.0025 | 0.0064 | 0.0000 |
| magnitude 0.3 then lora rank 16 budget 0.5 | 3 | -0.6204 | -0.5293 | 0.6204 | 1.0000 |
| magnitude 0.5 then rtn 8 | 3 | -0.0003 | -0.0000 | 0.0010 | 0.0000 |
| magnitude 2:4 then lora rank 32 budget 0.5 | 3 | -2.6921 | -2.6357 | 2.6921 | 1.0000 |
| sparsegpt 0.3 then rtn 8 | 3 | -0.0004 | -0.0003 | 0.0004 | 0.0000 |
| sparsegpt 0.5 then ft r 0.1 budget 0.5 | 3 | -0.7416 | -0.8156 | 0.7416 | 1.0000 |
| sparsegpt 0.5 then ft r 0.3 budget 1 | 3 | -0.8587 | -0.8084 | 0.8587 | 1.0000 |
| sparsegpt 0.5 then gptq 8 | 3 | -0.0001 | 0.0000 | 0.0004 | 0.0000 |
| sparsegpt 0.5 then lora rank 8 budget 1 | 3 | -0.4785 | -0.0434 | 0.4785 | 1.0000 |
| sparsegpt 2:4 then ft r 0.1 budget 0.5 | 3 | -0.3704 | -0.3116 | 0.3704 | 1.0000 |
| sparsegpt 2:4 then ft r 0.3 budget 0.5 | 3 | -1.5853 | -1.7345 | 1.5853 | 1.0000 |
| sparsegpt 2:4 then lora rank 32 budget 0.5 | 3 | -0.4413 | -0.4414 | 0.4413 | 1.0000 |
| sparsegpt 2:4 then lora rank 8 budget 0.5 | 3 | -0.4558 | -0.5345 | 0.4558 | 1.0000 |
| sparsegpt 2:4 then lora rank 8 budget 1 | 3 | -0.9110 | -0.8847 | 0.9110 | 1.0000 |
| wanda 0.5 then ft r 0.3 budget 1 | 3 | -1.2129 | -1.5277 | 1.2129 | 1.0000 |
| wanda 0.5 then lora rank 8 budget 0.5 | 3 | -0.4330 | -0.2931 | 0.4330 | 1.0000 |
| wanda 2:4 then ft r 0.3 budget 1 | 3 | -2.3162 | -2.4068 | 2.3162 | 1.0000 |
| wanda 2:4 then lora rank 16 budget 0.5 | 3 | -1.4430 | -1.5601 | 1.4430 | 1.0000 |
| ft r 0.1 budget 0.5 then magnitude 0.5 | 2 | -0.3047 | -0.3047 | 0.3047 | 1.0000 |
| ft r 0.1 budget 0.5 then rtn 8 | 2 | -0.0001 | -0.0001 | 0.0001 | 0.0000 |
| ft r 0.3 budget 0.5 then gptq 4 | 2 | -0.0919 | -0.0919 | 0.0919 | 0.0000 |
| ft r 0.3 budget 0.5 then gptq 8 | 2 | -0.0000 | -0.0000 | 0.0000 | 0.0000 |
| ft r 0.3 budget 0.5 then rtn 4 | 2 | -0.0306 | -0.0306 | 0.0306 | 0.5000 |
| ft r 0.3 budget 0.5 then sparsegpt 0.3 | 2 | -0.1606 | -0.1606 | 0.1634 | 0.5000 |
| ft r 0.3 budget 1 then gptq 6 | 2 | -0.0057 | -0.0057 | 0.0057 | 0.0000 |
| ft r 0.3 budget 1 then gptq 8 | 2 | -0.0002 | -0.0002 | 0.0002 | 0.0000 |
| ft r 0.3 budget 1 then sparsegpt 0.3 | 2 | -0.0565 | -0.0565 | 0.0580 | 0.5000 |
| lora rank 16 budget 0.5 then sparsegpt 0.3 | 2 | -0.2286 | -0.2286 | 0.2286 | 0.5000 |
| lora rank 32 budget 0.5 then gptq 6 | 2 | -0.0003 | -0.0003 | 0.0003 | 0.0000 |
| lora rank 32 budget 0.5 then magnitude 0.3 | 2 | 0.0008 | 0.0008 | 0.0049 | 0.0000 |
| lora rank 32 budget 0.5 then wanda 0.3 | 2 | -0.1857 | -0.1857 | 0.1857 | 0.5000 |
| lora rank 32 budget 0.5 then wanda 0.5 | 2 | -0.4302 | -0.4302 | 0.4302 | 0.5000 |
| lora rank 32 budget 0.5 then wanda 2:4 | 2 | -0.2805 | -0.2805 | 0.2805 | 0.5000 |
| lora rank 32 budget 1 then gptq 6 | 2 | -0.0000 | -0.0000 | 0.0002 | 0.0000 |
| lora rank 32 budget 1 then gptq 8 | 2 | 0.0002 | 0.0002 | 0.0002 | 0.0000 |
| lora rank 32 budget 1 then sparsegpt 2:4 | 2 | -0.6251 | -0.6251 | 0.6251 | 1.0000 |
| lora rank 32 budget 1 then wanda 0.3 | 2 | -0.1388 | -0.1388 | 0.1388 | 0.0000 |
| lora rank 32 budget 1 then wanda 2:4 | 2 | -0.0099 | -0.0099 | 0.0713 | 0.5000 |
| lora rank 8 budget 0.5 then magnitude 0.5 | 2 | -0.2638 | -0.2638 | 0.2638 | 0.5000 |
| lora rank 8 budget 1 then gptq 4 | 2 | -0.1086 | -0.1086 | 0.1086 | 0.0000 |
| lora rank 8 budget 1 then sparsegpt 0.3 | 2 | -0.2278 | -0.2278 | 0.2292 | 0.5000 |
| lora rank 8 budget 1 then wanda 0.5 | 2 | -0.0377 | -0.0377 | 0.0392 | 0.5000 |
| lora rank 8 budget 1 then wanda 2:4 | 2 | 0.0009 | 0.0009 | 0.1979 | 0.5000 |
| magnitude 0.3 then lora rank 32 budget 1 | 2 | -0.5762 | -0.5762 | 0.5762 | 1.0000 |
| magnitude 0.3 then lora rank 8 budget 1 | 2 | -0.0947 | -0.0947 | 0.0947 | 1.0000 |
| magnitude 2:4 then lora rank 8 budget 1 | 2 | -2.0824 | -2.0824 | 2.0824 | 1.0000 |
| sparsegpt 0.3 then ft r 0.1 budget 0.5 | 2 | -0.0152 | -0.0152 | 0.0152 | 0.5000 |
| sparsegpt 0.3 then gptq 8 | 2 | -0.0003 | -0.0003 | 0.0003 | 0.0000 |
| sparsegpt 0.3 then lora rank 8 budget 0.5 | 2 | -0.0058 | -0.0058 | 0.0058 | 0.0000 |
| sparsegpt 0.5 then ft r 0.3 budget 0.5 | 2 | -1.1194 | -1.1194 | 1.1194 | 1.0000 |
| sparsegpt 0.5 then lora rank 32 budget 1 | 2 | -0.0457 | -0.0457 | 0.0457 | 0.5000 |
| wanda 0.3 then lora rank 8 budget 0.5 | 2 | -0.0310 | -0.0310 | 0.0310 | 0.0000 |
| wanda 2:4 then lora rank 32 budget 1 | 2 | -2.0169 | -2.0169 | 2.0169 | 1.0000 |
| wanda 2:4 then lora rank 8 budget 1 | 2 | -1.6866 | -1.6866 | 1.6866 | 1.0000 |
| ft r 0.1 budget 0.5 then sparsegpt 0.5 | 1 | -0.0156 | -0.0156 | 0.0156 | 0.0000 |
| ft r 0.3 budget 0.5 then rtn 8 | 1 | -0.0024 | -0.0024 | 0.0024 | 0.0000 |
| ft r 0.3 budget 0.5 then sparsegpt 2:4 | 1 | -0.0094 | -0.0094 | 0.0094 | 0.0000 |
| ft r 0.3 budget 0.5 then wanda 0.3 | 1 | 0.0007 | 0.0007 | 0.0007 | 0.0000 |
| ft r 0.3 budget 0.5 then wanda 2:4 | 1 | 0.0304 | 0.0304 | 0.0304 | 0.0000 |
| ft r 0.3 budget 1 then rtn 4 | 1 | -0.3356 | -0.3356 | 0.3356 | 1.0000 |
| ft r 0.3 budget 1 then wanda 0.3 | 1 | -0.0017 | -0.0017 | 0.0017 | 0.0000 |
| lora rank 16 budget 0.5 then rtn 8 | 1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| lora rank 32 budget 1 then rtn 8 | 1 | 0.0002 | 0.0002 | 0.0002 | 0.0000 |
| lora rank 32 budget 1 then sparsegpt 0.5 | 1 | 0.0034 | 0.0034 | 0.0034 | 0.0000 |
| lora rank 32 budget 1 then wanda 0.5 | 1 | 0.0354 | 0.0354 | 0.0354 | 0.0000 |
| lora rank 8 budget 0.5 then gptq 8 | 1 | -0.0005 | -0.0005 | 0.0005 | 0.0000 |
| lora rank 8 budget 0.5 then sparsegpt 0.3 | 1 | -0.0001 | -0.0001 | 0.0001 | 0.0000 |
| lora rank 8 budget 0.5 then sparsegpt 0.5 | 1 | -0.2074 | -0.2074 | 0.2074 | 1.0000 |
| lora rank 8 budget 0.5 then sparsegpt 2:4 | 1 | -0.1891 | -0.1891 | 0.1891 | 1.0000 |
| lora rank 8 budget 0.5 then wanda 0.3 | 1 | -0.0001 | -0.0001 | 0.0001 | 0.0000 |
| lora rank 8 budget 0.5 then wanda 2:4 | 1 | 0.0084 | 0.0084 | 0.0084 | 0.0000 |
| lora rank 8 budget 1 then gptq 6 | 1 | -0.0002 | -0.0002 | 0.0002 | 0.0000 |
| lora rank 8 budget 1 then magnitude 2:4 | 1 | 0.0294 | 0.0294 | 0.0294 | 0.0000 |
| lora rank 8 budget 1 then rtn 8 | 1 | -0.0003 | -0.0003 | 0.0003 | 0.0000 |
| magnitude 0.5 then lora rank 32 budget 1 | 1 | -2.4610 | -2.4610 | 2.4610 | 1.0000 |
| sparsegpt 0.3 then ft r 0.3 budget 0.5 | 1 | -0.0178 | -0.0178 | 0.0178 | 1.0000 |
| sparsegpt 0.3 then lora rank 8 budget 1 | 1 | -0.6534 | -0.6534 | 0.6534 | 1.0000 |
| sparsegpt 0.5 then lora rank 32 budget 0.5 | 1 | -1.2507 | -1.2507 | 1.2507 | 1.0000 |
| wanda 0.3 then lora rank 32 budget 0.5 | 1 | -0.1704 | -0.1704 | 0.1704 | 1.0000 |
| wanda 0.3 then lora rank 32 budget 1 | 1 | -0.0521 | -0.0521 | 0.0521 | 0.0000 |
| wanda 0.5 then ft r 0.1 budget 0.5 | 1 | -0.8124 | -0.8124 | 0.8124 | 1.0000 |
| wanda 0.5 then lora rank 32 budget 1 | 1 | -0.6322 | -0.6322 | 0.6322 | 1.0000 |
| wanda 0.5 then rtn 8 | 1 | -0.0011 | -0.0011 | 0.0011 | 0.0000 |
| wanda 2:4 then ft r 0.1 budget 0.5 | 1 | -2.1240 | -2.1240 | 2.1240 | 1.0000 |
| wanda 2:4 then lora rank 8 budget 0.5 | 1 | -2.3222 | -2.3222 | 2.3222 | 1.0000 |

## Measured, by stage and by size (triples without a cpt action)

|  | Triples | Mean | Median | Mean absolute | Share above noise |
|---|---|---|---|---|---|
| stage step4000 | 125 | -0.0854 | -0.0006 | 0.0978 | 0.4880 |
| stage step16000 | 131 | -0.0784 | -0.0002 | 0.1029 | 0.4427 |
| stage step64000 | 129 | -0.3402 | -0.0194 | 0.3466 | 0.4961 |
| stage step100000 | 156 | -0.5460 | -0.1356 | 0.5519 | 0.5962 |
| stage step120000 | 123 | -0.6575 | -0.4469 | 0.6785 | 0.7236 |
| stage step143000 | 225 | -0.6897 | -0.2402 | 0.6954 | 0.6800 |
| stage final | 379 | -0.1978 | -0.0041 | 0.2236 | 0.2902 |
| size 125m | 5 | -0.3507 | -0.1015 | 0.4158 | 0.8000 |
| size 135m | 31 | -0.4671 | -0.0023 | 0.4815 | 0.3226 |
| size 150m | 26 | -0.1431 | -0.0004 | 0.1449 | 0.1923 |
| size 152m | 7 | -0.4269 | -0.0136 | 0.4269 | 0.2857 |
| size 160m | 403 | -0.6228 | -0.1980 | 0.6287 | 0.6452 |
| size 1b0 | 82 | -0.0662 | -0.0034 | 0.0691 | 0.2073 |
| size 1b1 | 53 | -0.0622 | -0.0050 | 0.0642 | 0.1321 |
| size 1b2 | 32 | -0.1553 | -0.0015 | 0.2204 | 0.4688 |
| size 1b3 | 5 | -0.0669 | 0.0015 | 0.0768 | 0.4000 |
| size 1b5 | 4 | -0.7328 | -0.0771 | 0.7403 | 0.5000 |
| size 1b7 | 54 | -0.0771 | -0.0028 | 0.0814 | 0.2037 |
| size 1b9 | 6 | -0.0186 | -0.0022 | 0.0302 | 0.1667 |
| size 268m | 7 | -0.0848 | -0.0367 | 0.0900 | 0.1429 |
| size 350m | 3 | -0.0580 | 0.0041 | 0.0663 | 0.3333 |
| size 353m | 7 | -0.1601 | -0.0521 | 0.1758 | 0.4286 |
| size 360m | 106 | -0.3230 | -0.0023 | 0.3777 | 0.2736 |
| size 410m | 456 | -0.3600 | -0.0953 | 0.3670 | 0.6316 |
| size 447m | 6 | -0.1106 | -0.0151 | 0.1119 | 0.3333 |
| size 494m | 6 | -0.7157 | -0.0059 | 0.7647 | 0.5000 |
| size 530m | 18 | -0.2863 | -0.0198 | 0.2907 | 0.3889 |
| size 560m | 22 | -0.0163 | -0.0000 | 0.0207 | 0.1364 |
| size 600m | 79 | -0.1356 | -0.0069 | 0.1528 | 0.2658 |
| size 70m | 410 | -0.4658 | -0.1303 | 0.4804 | 0.5463 |
| size 990m | 8 | -0.0706 | -0.0034 | 0.0716 | 0.2500 |

## Additive null model d(A) + d(B) as a predictor of d(A then B)

|  | Triples | MAE of d(A) + d(B) against d(A then B) |
|---|---|---|
| prune then quant | 411 | 0.0455 |
| prune then train | 611 | 0.9728 |
| train then quant | 393 | 0.0419 |
| train then prune | 421 | 0.2415 |

## Predicted by `tabpfn` (lowest `loso` MAE among full-coverage methods), triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 27 | 0.0451 | 0.7407 | 0.1372 | 0.0630 |
| prune then train | 61 | 0.0803 | 1.0000 | 0.0325 | 0.7735 |
| train then quant | 53 | 0.0260 | 0.7547 | 0.0272 | 0.0660 |
| train then prune | 35 | 0.0755 | 0.9143 | 0.0654 | 0.3608 |

## Predicted by `gbdt:with_history`, triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 27 | 0.0377 | 0.8519 | 0.1304 | 0.0630 |
| prune then train | 61 | 0.0941 | 0.9836 | 0.0438 | 0.7735 |
| train then quant | 53 | 0.0397 | 0.7358 | 0.0469 | 0.0660 |
| train then prune | 35 | 0.0956 | 0.9143 | 0.0946 | 0.3608 |

## Predicted by `forkcast:effects`, triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 27 | 0.0430 | 0.8148 | 0.2514 | 0.0630 |
| prune then train | 61 | 0.3217 | 0.9508 | 0.3116 | 0.7735 |
| train then quant | 53 | 0.0503 | 0.6415 | 0.0336 | 0.0660 |
| train then prune | 35 | 0.2050 | 0.8857 | 0.1923 | 0.3608 |

## Predicted by `forkcast`, triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 27 | 0.0547 | 0.5185 | 0.3275 | 0.0630 |
| prune then train | 61 | 0.2659 | 0.9836 | 0.0835 | 0.7735 |
| train then quant | 53 | 0.0531 | 0.7736 | 0.0511 | 0.0660 |
| train then prune | 35 | 0.1979 | 0.8000 | 0.1344 | 0.3608 |

## Predicted by `forkcast:effects:oneshot`, triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 27 | 0.1214 | 0.5556 | 0.2086 | 0.0630 |
| prune then train | 61 | 0.1561 | 1.0000 | 0.0570 | 0.7735 |
| train then quant | 53 | 0.0526 | 0.5849 | 0.0486 | 0.0660 |
| train then prune | 35 | 0.1466 | 0.8857 | 0.1315 | 0.3608 |

## Predicted by `forkcast:oneshot`, triples with all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| prune then quant | 27 | 0.1482 | 0.3704 | 0.1819 | 0.0630 |
| prune then train | 61 | 0.1855 | 0.9836 | 0.0662 | 0.7735 |
| train then quant | 53 | 0.0549 | 0.6792 | 0.0510 | 0.0660 |
| train then prune | 35 | 0.1940 | 0.8000 | 0.1119 | 0.3608 |

## Predicted by `tabpfn` (lowest `loso` MAE among full-coverage methods), triples with a cpt action and all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| train then prune | 28 | 0.0932 | 1.0000 | 0.0569 | 0.4804 |
| train then quant | 3 | 0.0053 | 1.0000 | 0.0275 | 0.0138 |

## Predicted by `gbdt:with_history`, triples with a cpt action and all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| train then prune | 28 | 0.1078 | 0.9643 | 0.0682 | 0.4804 |
| train then quant | 3 | 0.0047 | 0.3333 | 0.0156 | 0.0138 |

## Predicted by `forkcast:effects`, triples with a cpt action and all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| train then prune | 28 | 0.2902 | 0.8571 | 0.3343 | 0.4804 |
| train then quant | 3 | 0.0167 | 0.3333 | 0.0302 | 0.0138 |

## Predicted by `forkcast`, triples with a cpt action and all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| train then prune | 28 | 0.1927 | 0.8571 | 0.1006 | 0.4804 |
| train then quant | 3 | 0.0087 | 0.3333 | 0.0174 | 0.0138 |

## Predicted by `forkcast:effects:oneshot`, triples with a cpt action and all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| train then prune | 28 | 0.1434 | 1.0000 | 0.0922 | 0.4804 |
| train then quant | 3 | 0.0285 | 0.0000 | 0.0521 | 0.0138 |

## Predicted by `forkcast:oneshot`, triples with a cpt action and all three units scored on `heldout_seed`

|  | Triples | MAE of predicted I | Sign agreement | MAE of predicted d(A then B) | MAE of d(A) + d(B) on the same triples |
|---|---|---|---|---|---|
| train then prune | 28 | 0.1885 | 0.9286 | 0.0897 | 0.4804 |
| train then quant | 3 | 0.0290 | 0.3333 | 0.0186 | 0.0138 |

## Notes

- Share above noise: share of triples with |I| above `tau_90_triple` of the parent (spec section 5.6), against the 10 percent expected under pure noise.
- Blocks `predicted: <method>` score the methods of `tables.predicted_methods` in the config on the same triples, whatever their `loso` error. A method without a one-shot `d_c4` file on `heldout_seed` shows `no_method_output`.
- Blocks `predicted cpt` score the two rows of the measured cpt block, continued training then pruning and continued training then quantization, on the triples whose three units are all scored on `heldout_seed`.
