# Programs of 1 to 4 actions on eight held-out settings

Evaluated on the 8 held-out development axes (held-out C4 loss change, nats per token, programs of 1 to 4 actions).

Arms:
- `A` (`masked`): Qwen3.5-9B fine-tuned directly on checkpoint state and program text (no model-name leakage, lr 5e-6, epoch 5).
- `S` (`stack-gbdtq`): Qwen3.5-9B with out-of-fold quantile GBDT predictions added to the prompt (grouped by training run; no TabPFN-3.5 output used in training).
- `T` (`tabpfn35`): TabPFN-3.5 median prediction (used strictly as a baseline and in post-hoc combinations).

## 0. Three-seed summary across all 8 held-out axes (matching the Final Report)

Per-axis entries show Kendall tau (with per-axis Effect MAE in parentheses for calibrated headline forms):

| Method | Kendall tau | Top-1 | Regret | Effect MAE | seed | stage | size | family | programs | settings-interp | settings-extrap | method |
|---|---:|---:|---:|---:|---|---|---|---|---|---|---|---|
| **ForkCast**, order-preserving calibration | **0.904** | 0.847 | **0.005** | 0.130 | 0.946 (0.067) | 0.914 (0.133) | 0.899 (0.133) | 0.871 (0.319) | 0.945 (0.043) | 0.937 (0.020) | 0.843 (0.163) | 0.874 (0.158) |
| **ForkCast**, calibrated for MAE | 0.898 | **0.848** | **0.005** | **0.124** | 0.939 (0.071) | 0.912 (0.137) | 0.890 (0.140) | 0.844 (0.320) | 0.946 (0.042) | 0.946 (0.019) | 0.818 (0.134) | 0.889 (0.130) |
| **ForkCast**, uncalibrated | 0.903 | 0.846 | **0.005** | 0.145 | 0.946 (0.069) | 0.914 (0.157) | 0.899 (0.145) | 0.871 (0.278) | 0.944 (0.043) | 0.937 (0.027) | 0.843 (0.206) | 0.874 (0.237) |
| **ForkCast-Open**, order-preserving (no TabPFN) | 0.898 | 0.833 | 0.006 | 0.131 | 0.943 (0.069) | 0.910 (0.134) | 0.884 (0.136) | 0.864 (0.309) | 0.934 (0.052) | 0.942 (0.027) | 0.838 (0.158) | 0.871 (0.160) |
| **ForkCast-Open**, calibrated for MAE (no TabPFN) | 0.895 | 0.835 | 0.006 | 0.126 | 0.938 (0.074) | 0.910 (0.133) | 0.877 (0.143) | 0.837 (0.310) | 0.935 (0.051) | 0.944 (0.026) | 0.834 (0.137) | 0.884 (0.137) |
| Tabular ensemble (GBDT, CatBoost, TabPFN-3.5), calibrated | 0.894 | 0.838 | 0.007 | 0.127 | 0.932 (0.074) | 0.904 (0.146) | 0.870 (0.142) | 0.849 (0.308) | 0.941 (0.044) | 0.947 (0.026) | 0.830 (0.137) | 0.875 (0.140) |
| Tabular ensemble (GBDT, CatBoost, TabPFN-3.5), raw | 0.893 | 0.837 | 0.007 | 0.155 | 0.941 (0.070) | 0.904 (0.151) | 0.871 (0.172) | 0.860 (0.287) | 0.935 (0.048) | 0.932 (0.038) | 0.846 (0.180) | 0.853 (0.290) |
| TabPFN-3.5, calibrated | 0.892 | 0.839 | 0.007 | 0.129 | 0.933 (0.076) | 0.898 (0.154) | 0.864 (0.148) | 0.849 (0.315) | 0.941 (0.044) | 0.950 (0.016) | 0.826 (0.136) | 0.876 (0.142) |
| TabPFN-3.5, raw | 0.892 | 0.839 | 0.007 | 0.172 | 0.942 (0.070) | 0.902 (0.158) | 0.863 (0.213) | 0.851 (0.358) | 0.935 (0.048) | 0.943 (0.024) | 0.846 (0.184) | 0.850 (0.321) |
| Open tabular ensemble (GBDT, CatBoost, TabICLv2, TabDPT) | 0.884 | 0.819 | 0.007 | 0.153 | 0.934 (0.076) | 0.900 (0.143) | 0.876 (0.140) | 0.848 (0.309) | 0.906 (0.071) | 0.948 (0.034) | 0.818 (0.164) | 0.842 (0.288) |
| Direct 9B LLM (arm A, 3-seed) | 0.876 | 0.827 | 0.010 | 0.208 | 0.944 | 0.892 | 0.879 | 0.861 | 0.931 | 0.935 | 0.708 | 0.857 |
| Stacked 9B LLM (arm S, 3-seed) | 0.878 | 0.812 | 0.008 | 0.174 | 0.937 | 0.902 | 0.871 | 0.855 | 0.900 | 0.914 | 0.803 | 0.846 |
| GBDT-quantile (tuned) | 0.874 | 0.822 | 0.008 | 0.183 | 0.925 (0.085) | 0.893 (0.193) | 0.869 (0.165) | 0.856 (0.282) | 0.877 (0.118) | 0.943 (0.081) | 0.793 (0.218) | 0.832 (0.321) |
| TabDPT (Apache-2.0) | 0.866 | 0.818 | 0.007 | 0.197 | 0.934 (0.080) | 0.893 (0.157) | 0.866 (0.142) | 0.829 (0.411) | 0.902 (0.071) | 0.959 (0.035) | 0.743 (0.292) | 0.806 (0.389) |
| CatBoost (tuned) | 0.860 | 0.775 | 0.010 | 0.182 | 0.911 (0.085) | 0.881 (0.151) | 0.831 (0.234) | 0.828 (0.320) | 0.858 (0.103) | 0.949 (0.071) | 0.795 (0.194) | 0.825 (0.298) |
| Replicate noise ceiling | 0.978 | 0.948 | 0.001 | 0.017 | --- | --- | --- | --- | --- | --- | --- | --- |

## 1. Initial single-seed (seed 0) archive across all 8 held-out axes

| Method | Kendall tau | Top-1 | Regret | Effect MAE | Sibling MAE | seed | stage | size | family | programs | settings-interp | settings-extrap | method |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|---|
| `ens-w` (LORO weights on A, S, T) | 0.904 | 0.844 | 0.006 | 0.150 | 0.150 | 0.944 (0.071) | 0.912 (0.153) | 0.895 (0.141) | 0.867 (0.290) | 0.940 (0.046) | 0.958 (0.024) | 0.844 (0.220) | 0.869 (0.251) |
| `ensemble-half-cal` (affine cal.) | 0.902 | 0.843 | 0.006 | 0.137 | 0.144 | 0.938 (0.070) | 0.911 (0.150) | 0.893 (0.137) | 0.859 (0.298) | 0.940 (0.052) | 0.943 (0.029) | 0.862 (0.169) | 0.874 (0.191) |
| `ensemble3s-cal` (affine cal.) | 0.900 | 0.844 | 0.006 | 0.136 | 0.144 | 0.933 (0.074) | 0.908 (0.157) | 0.889 (0.139) | 0.854 (0.301) | 0.935 (0.057) | 0.941 (0.035) | 0.865 (0.157) | 0.872 (0.169) |
| `ensemble-half` (`0.25A+0.25S+0.5T`) | 0.901 | 0.845 | 0.006 | 0.158 | 0.156 | 0.944 (0.068) | 0.913 (0.174) | 0.897 (0.148) | 0.870 (0.279) | 0.935 (0.055) | 0.940 (0.042) | 0.844 (0.220) | 0.861 (0.281) |
| `rank-mag` | 0.899 | 0.845 | 0.006 | 0.150 | 0.151 | 0.944 (0.068) | 0.909 (0.145) | 0.894 (0.147) | 0.867 (0.285) | 0.935 (0.055) | 0.940 (0.042) | 0.837 (0.177) | 0.861 (0.281) |
| `ensemble3s` (`(A+S+T)/3`) | 0.898 | 0.841 | 0.007 | 0.161 | 0.159 | 0.943 (0.068) | 0.912 (0.182) | 0.894 (0.156) | 0.868 (0.276) | 0.932 (0.060) | 0.935 (0.050) | 0.841 (0.217) | 0.858 (0.280) |
| `ensemble` (`(A+T)/2`) | 0.895 | 0.841 | 0.008 | 0.177 | 0.168 | 0.944 (0.070) | 0.908 (0.230) | 0.899 (0.153) | 0.869 (0.281) | 0.937 (0.049) | 0.937 (0.043) | 0.808 (0.318) | 0.856 (0.270) |
| `ensemble-stack-gbdtq` (`(S+T)/2`) | 0.893 | 0.835 | 0.007 | 0.155 | 0.156 | 0.941 (0.070) | 0.908 (0.145) | 0.891 (0.147) | 0.864 (0.281) | 0.922 (0.072) | 0.929 (0.050) | 0.829 (0.179) | 0.857 (0.299) |
| `ens-w` bar (gbdt-q, catboost, T) | 0.893 | 0.837 | 0.007 | 0.155 | 0.153 | 0.941 (0.070) | 0.904 (0.151) | 0.871 (0.172) | 0.860 (0.287) | 0.935 (0.048) | 0.932 (0.038) | 0.846 (0.180) | 0.853 (0.290) |
| TabPFN-3.5 | 0.892 | 0.839 | 0.007 | 0.172 | 0.169 | 0.942 (0.070) | 0.902 (0.158) | 0.863 (0.213) | 0.851 (0.358) | 0.935 (0.048) | 0.943 (0.024) | 0.846 (0.184) | 0.850 (0.321) |
| `gbdt-q + T` (best of 84 tabular means) | 0.888 | 0.840 | 0.007 | 0.168 | 0.168 | 0.938 (0.073) | 0.905 (0.163) | 0.873 (0.183) | 0.860 (0.295) | 0.915 (0.076) | 0.945 (0.050) | 0.821 (0.184) | 0.849 (0.318) |
| `gbdt-q + T` (affine cal.) | 0.889 | 0.843 | 0.006 | 0.136 | 0.146 | 0.925 (0.074) | 0.905 (0.150) | 0.867 (0.169) | 0.851 (0.304) | 0.925 (0.064) | 0.949 (0.036) | 0.822 (0.150) | 0.868 (0.145) |
| `catboost + T` (affine cal.) | 0.883 | 0.821 | 0.007 | 0.133 | 0.139 | 0.916 (0.075) | 0.901 (0.138) | 0.854 (0.169) | 0.841 (0.298) | 0.917 (0.060) | 0.949 (0.030) | 0.822 (0.145) | 0.865 (0.145) |
| `gbdt-quantile` | 0.874 | 0.822 | 0.008 | 0.183 | 0.188 | 0.925 (0.085) | 0.893 (0.193) | 0.869 (0.165) | 0.856 (0.282) | 0.877 (0.118) | 0.943 (0.081) | 0.793 (0.218) | 0.832 (0.321) |
| `masked` (Qwen3.5-9B) | 0.872 | 0.813 | 0.010 | 0.210 | 0.195 | 0.937 | 0.885 | 0.891 | 0.858 | 0.917 | 0.944 | 0.704 | 0.843 |
| `stack-gbdtq` (Qwen3.5-9B) | 0.872 | 0.798 | 0.010 | 0.182 | 0.183 | 0.928 | 0.890 | 0.869 | 0.847 | 0.890 | 0.912 | 0.799 | 0.839 |
| TabDPT 1.3.2 (default) | 0.866 | 0.818 | 0.007 | 0.197 | 0.187 | 0.934 (0.080) | 0.893 (0.157) | 0.866 (0.142) | 0.829 (0.411) | 0.902 (0.071) | 0.959 (0.035) | 0.743 (0.292) | 0.806 (0.389) |
| CatBoost 1.2.10 | 0.860 | 0.775 | 0.010 | 0.182 | 0.172 | 0.911 (0.085) | 0.881 (0.151) | 0.831 (0.234) | 0.828 (0.320) | 0.858 (0.103) | 0.949 (0.071) | 0.795 (0.194) | 0.825 (0.298) |
| CatBoost-quantile / MAE (a=0.5, untuned) | 0.831 | 0.759 | 0.012 | 0.207 | 0.212 | 0.888 (0.122) | 0.859 (0.208) | 0.757 (0.187) | 0.838 (0.301) | 0.842 (0.146) | 0.859 (0.104) | 0.789 (0.225) | 0.814 (0.365) |
| LightGBM-quantile (a=0.5, untuned) | 0.826 | 0.747 | 0.013 | 0.243 | 0.245 | 0.885 (0.123) | 0.855 (0.232) | 0.794 (0.203) | 0.828 (0.307) | 0.837 (0.158) | 0.861 (0.113) | 0.754 (0.379) | 0.793 (0.427) |

## 2. Paired comparison vs TabPFN-3.5 (95% bootstrap CI over runs; `*` excludes 0)

- `ens-w` tau: 5 significant wins (`stage +0.010*`, `size +0.032*`, `family +0.016*`, `programs +0.004*`, `method +0.019*`), 3 ties (`seed +0.002`, `settings-interp +0.015`, `settings-extrap -0.002`), 0 significant losses.
- `ens-w` MAE: 4 significant wins (`size -0.072*`, `family -0.068*`, `programs -0.002*`, `method -0.070*`), 3 ties (`stage -0.005`, `settings-interp -0.000`, `seed +0.001`), 1 significant loss (`settings-extrap +0.036*`).
- `ensemble-half-cal` tau: 5 significant wins (`stage +0.009*`, `size +0.030*`, `programs +0.004*`, `settings-extrap +0.016*`, `method +0.023*`), 0 significant losses.
- `ensemble-half-cal` MAE: 3 significant wins (`size -0.076*`, `settings-extrap -0.015*`, `method -0.131*`), 2 small losses (`programs +0.004*`, `settings-interp +0.005*`).
- Note on calibration attribution: affine calibration lowers the tabular-only bar's MAE by a similar amount (0.168 to 0.133-0.136), so calibrated MAE is not below the calibrated tabular bar; on tau, `ensemble-half-cal` remains +0.013 above its calibrated bar (0.902 vs 0.889).

## 3. Per-length `ens-w` Kendall tau (1 to 4 actions, vs TabPFN-3.5)

| Length | seed | stage | size | family | programs | settings-interp | settings-extrap | method |
|---|---|---|---|---|---|---|---|---|
| 1 action | 0.938 (+0.005) | 0.884 (-0.009) | 0.846 (+0.018) | 0.800 (+0.006) | 0.905 (+0.009*) | - | 0.828 (+0.109*) | 0.983 (+0.001) |
| 2 actions | 0.939 (-0.007) | 0.921 (+0.008) | 0.889 (+0.046*) | 0.871 (+0.025) | 0.942 (-0.000) | 0.982 (-0.001) | 0.864 (-0.013*) | 0.874 (+0.020*) |
| 3 actions | 0.938 (+0.006) | 0.908 (+0.008*) | 0.926 (+0.038*) | 0.879 (+0.024*) | 0.933 (+0.001) | 0.926 (+0.000) | 0.812 (-0.001) | 0.874 (+0.021*) |
| 4 actions | 0.920 (-0.013) | 0.949 (+0.017) | 0.906 (+0.048*) | 0.856 (-0.032) | 0.939 (-0.021*) | 0.916 (-0.070) | 0.784 (-0.038) | 0.834 (+0.017) |

## 4. Whole-group component routing pilot (`comp-main`)

Routes entire `(parent, compression target)` groups when measured single-step component effects are available on the same parent, keeping within-group rankings valid:
- `programs-0` (62.6% routed): tau 0.9328 to 0.9343 (+0.0015), MAE 0.0617 to 0.0590 (-4.4%).
- `programs-1` (87.2% routed): tau 0.9223 to 0.9328 (+0.0105), MAE 0.0623 to 0.0447 (-28.2%).
- Mean tau gain +0.0060 (passes the pre-registered +0.005 gate).

## 5. Inference speedup (`--shared 1` shared-KV prompt prefill)

Tested on `settings-interp` (604 score units x 32 draws = 19,328 samples):
- Plain prefill: 2,761 s, tau 0.962, MAE 0.0248, top-1 0.960.
- Shared-KV prefill (`--shared 1`): 2,138 s (-22.6%, 1.29x faster), tau 0.966, MAE 0.0246, top-1 0.960.
- Equivalence: 18,608 / 19,328 (96.3%) samples identical; mean absolute difference in unit `mu` is 0.0013 (within bf16 noise).
