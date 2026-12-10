# Structured combinations of the step outputs: full run on server 2 (2026-11-21)

512 model-generated calibration images, 107 test images, 4 calls, 150 fits, no failures. PSNR / LPIPS; brackets = PSNR change against scalar weights.
Base configuration per task as in `launch_llew.sh` (no frequency-weighted data-fit). Masked phase retrieval is scored as produced.
## Job 3 (server 2 run): frequency-band, gated and data-fit-term combinations, 107 test images, 4 calls, calibrated on generated images
| Task | Scalar (9 numbers) | 8 frequency bands | gated by step-to-step change | scalar + data-fit term | 8 bands + data-fit term |
|---|---|---|---|---|---|
| sr_bicubic | 27.96/0.285 | 28.08/0.302 (+0.12) | 27.98/0.287 (+0.02) | 27.92/0.294 (-0.04) | 28.12/0.303 (+0.16) |
| deblur_gauss | 29.50/0.249 | 29.67/0.255 (+0.17) | 29.53/0.248 (+0.03) | 29.51/0.250 (+0.01) | 29.67/0.253 (+0.17) |
| inpainting | 29.52/0.213 | 29.96/0.205 (+0.44) | 29.53/0.214 (+0.00) | 29.55/0.211 (+0.03) | 29.96/0.205 (+0.44) |
| jpeg | 26.35/0.363 | 26.57/0.345 (+0.23) | 26.39/0.360 (+0.05) | 26.45/0.348 (+0.10) | 26.63/0.345 (+0.28) |
| jpegtrue | 26.62/0.359 | 26.66/0.359 (+0.04) | 26.65/0.359 (+0.03) | 26.63/0.357 (+0.01) | 26.68/0.355 (+0.06) |
| deblur_nl | 26.01/0.365 | 26.18/0.345 (+0.17) | 26.03/0.365 (+0.02) | 26.00/0.365 (-0.01) | 26.21/0.342 (+0.20) |
| hdr | 25.17/0.302 | 25.59/0.291 (+0.41) | 25.63/0.304 (+0.46) | 25.66/0.289 (+0.48) | 25.93/0.272 (+0.75) |
| quant | 30.55/0.229 | 30.70/0.228 (+0.15) | 30.59/0.231 (+0.04) | 30.63/0.225 (+0.08) | 30.83/0.216 (+0.29) |
| onebit | 28.45/0.271 | 29.45/0.241 (+1.00) | 28.47/0.269 (+0.02) | 28.54/0.270 (+0.09) | 29.49/0.241 (+1.04) |
| prmask | 23.65/0.376 | 23.79/0.324 (+0.14) | 23.66/0.390 (+0.01) | 23.71/0.341 (+0.06) | 23.89/0.309 (+0.24) |

```
LLEFIT2 j3cal3_scalar_sr_bicubic_sr_bicubic step 4 mode scalar n=512: scalar solution +0.027 -0.053 -0.250 +1.281 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_sr_bicubic_sr_bicubic step 4 mode band8 n=512: overall +0.008 -0.134 +0.420 +0.707 | last term per bin +0.71 +0.71 +0.71 +0.71 +0.72 +0.72 +0.64 +0.63
LLEFIT2 j3cal3_gate_sr_bicubic_sr_bicubic step 4 mode gate n=512: overall +0.026 -0.034 -0.248 +1.260 | last term per bin +1.26 +1.26 +1.27 +1.26 +1.26 +1.26
LLEFIT2 j3cal3_zscalar_sr_bicubic_sr_bicubic step 4 mode zscalar n=512: overall +0.212 -1.315 +2.125 -1.022 +1.019 | last term per bin +1.02 | data-fit term per bin -1.02
LLEFIT2 j3cal3_zband8_sr_bicubic_sr_bicubic step 4 mode zband8 n=512: overall +0.124 -0.893 +1.864 -0.624 +0.540 | last term per bin +0.54 +0.54 +0.54 +0.54 +0.53 +0.55 +0.53 +0.52 | data-fit term per bin -0.62 -0.62 -0.62 -0.62 -0.63 -0.63 -0.64 -0.66
LLEFIT2 j3cal3_scalar_deblur_gauss_deblur_gauss step 4 mode scalar n=512: scalar solution -0.008 +0.044 +0.110 +0.855 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_deblur_gauss_deblur_gauss step 4 mode band8 n=512: overall -0.009 +0.004 +0.544 +0.461 | last term per bin +0.46 +0.46 +0.46 +0.46 +0.46 +0.47 +0.50 +0.45
LLEFIT2 j3cal3_gate_deblur_gauss_deblur_gauss step 4 mode gate n=512: overall -0.006 +0.041 +0.110 +0.855 | last term per bin +0.85 +0.86 +0.88 +0.85 +0.85 +0.85
LLEFIT2 j3cal3_zscalar_deblur_gauss_deblur_gauss step 4 mode zscalar n=512: overall -0.048 +0.298 -0.512 +0.410 +0.853 | last term per bin +0.85 | data-fit term per bin +0.41
LLEFIT2 j3cal3_zband8_deblur_gauss_deblur_gauss step 4 mode zband8 n=512: overall -0.021 +0.058 +0.393 +0.108 +0.463 | last term per bin +0.46 +0.46 +0.46 +0.46 +0.46 +0.47 +0.50 +0.47 | data-fit term per bin +0.11 +0.11 +0.11 +0.11 +0.11 +0.11 +0.09 +0.17
LLEFIT2 j3cal3_scalar_inpainting_inpainting step 4 mode scalar n=512: scalar solution +0.010 -0.146 -0.244 +1.380 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_inpainting_inpainting step 4 mode band8 n=512: overall -0.006 -0.374 +0.248 +1.133 | last term per bin +1.13 +1.13 +1.13 +1.14 +1.15 +1.17 +1.13 +0.94
LLEFIT2 j3cal3_gate_inpainting_inpainting step 4 mode gate n=512: overall +0.009 -0.146 -0.238 +1.375 | last term per bin +1.37 +1.37 +1.37 +1.37 +1.37 +1.37
LLEFIT2 j3cal3_zscalar_inpainting_inpainting step 4 mode zscalar n=512: overall +0.002 -0.124 -0.164 -0.018 +1.304 | last term per bin +1.30 | data-fit term per bin -0.02
LLEFIT2 j3cal3_zband8_inpainting_inpainting step 4 mode zband8 n=512: overall -0.011 -0.247 +0.164 +0.002 +1.093 | last term per bin +1.09 +1.09 +1.09 +1.10 +1.11 +1.12 +1.11 +0.93 | data-fit term per bin +0.00 +0.00 +0.00 +0.01 +0.01 +0.03 -0.02 -0.08
LLEFIT2 j3cal3_scalar_jpeg_jpeg step 4 mode scalar n=512: scalar solution -0.194 -0.246 -0.161 +1.575 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_jpeg_jpeg step 4 mode band8 n=512: overall +0.038 -0.911 +0.191 +1.690 | last term per bin +1.71 +1.69 +1.69 +1.67 +1.68 +1.69 +1.47 +1.33
LLEFIT2 j3cal3_gate_jpeg_jpeg step 4 mode gate n=512: overall -0.190 -0.237 -0.170 +1.571 | last term per bin +1.57 +1.57 +1.57 +1.59 +1.93 +2.18
LLEFIT2 j3cal3_zscalar_jpeg_jpeg step 4 mode zscalar n=512: overall -0.043 -0.884 +1.431 -0.774 +1.275 | last term per bin +1.28 | data-fit term per bin -0.77
LLEFIT2 j3cal3_zband8_jpeg_jpeg step 4 mode zband8 n=512: overall -0.021 -1.015 +1.346 -0.719 +1.417 | last term per bin +1.43 +1.42 +1.41 +1.40 +1.40 +1.42 +1.28 +1.23 | data-fit term per bin -0.70 -0.72 -0.73 -0.74 -0.76 -0.79 -0.63 -0.51
LLEFIT2 j3cal3_scalar_jpegtrue_jpeg step 4 mode scalar n=512: scalar solution -0.126 -0.061 -0.065 +1.246 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_jpegtrue_jpeg step 4 mode band8 n=512: overall -0.041 -0.391 +0.160 +1.270 | last term per bin +1.27 +1.27 +1.27 +1.26 +1.27 +1.31 +1.23 +1.22
LLEFIT2 j3cal3_gate_jpegtrue_jpeg step 4 mode gate n=512: overall -0.122 -0.060 -0.067 +1.244 | last term per bin +1.24 +1.24 +1.24 +1.27 +1.41 +1.24
LLEFIT2 j3cal3_zscalar_jpegtrue_jpeg step 4 mode zscalar n=512: overall -0.128 -0.179 +0.166 -0.082 +1.216 | last term per bin +1.22 | data-fit term per bin -0.08
LLEFIT2 j3cal3_zband8_jpegtrue_jpeg step 4 mode zband8 n=512: overall -0.065 -0.372 +0.302 -0.074 +1.207 | last term per bin +1.21 +1.21 +1.20 +1.19 +1.21 +1.26 +1.21 +1.18 | data-fit term per bin -0.08 -0.07 -0.07 -0.05 -0.08 -0.13 -0.07 -0.03
LLEFIT2 j3cal3_scalar_deblur_nl_deblur_nl step 4 mode scalar n=512: scalar solution -0.061 -0.030 +0.471 +0.616 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_deblur_nl_deblur_nl step 4 mode band8 n=512: overall +0.015 -0.259 +0.858 +0.376 | last term per bin +0.38 +0.38 +0.38 +0.39 +0.49 +0.44 +0.32 +0.21
LLEFIT2 j3cal3_gate_deblur_nl_deblur_nl step 4 mode gate n=512: overall -0.055 -0.016 +0.451 +0.615 | last term per bin +0.61 +0.61 +0.61 +0.63 +0.68 +0.58
LLEFIT2 j3cal3_zscalar_deblur_nl_deblur_nl step 4 mode zscalar n=512: overall -0.049 -0.062 +0.571 -0.097 +0.634 | last term per bin +0.63 | data-fit term per bin -0.10
LLEFIT2 j3cal3_zband8_deblur_nl_deblur_nl step 4 mode zband8 n=512: overall +0.002 -0.291 +0.996 -0.106 +0.392 | last term per bin +0.39 +0.39 +0.39 +0.41 +0.52 +0.49 +0.35 +0.21 | data-fit term per bin -0.11 -0.11 -0.11 -0.11 -0.12 -0.18 -0.16 -0.12
LLEFIT2 j3cal3_scalar_hdr_deblur_nl step 4 mode scalar n=512: scalar solution +0.058 +0.088 +0.530 +0.341 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_hdr_deblur_nl step 4 mode band8 n=512: overall +0.049 -0.101 +0.824 +0.238 | last term per bin +0.27 +0.26 +0.25 +0.25 +0.26 +0.27 +0.23 +0.15
LLEFIT2 j3cal3_gate_hdr_deblur_nl step 4 mode gate n=512: overall +0.059 +0.010 +0.641 +0.301 | last term per bin +0.32 +0.33 +0.33 +0.33 +0.28 +0.22
LLEFIT2 j3cal3_zscalar_hdr_deblur_nl step 4 mode zscalar n=512: overall +0.026 +0.113 +0.401 +0.177 +0.283 | last term per bin +0.28 | data-fit term per bin +0.18
LLEFIT2 j3cal3_zband8_hdr_deblur_nl step 4 mode zband8 n=512: overall +0.002 +0.016 +0.606 +0.189 +0.182 | last term per bin +0.20 +0.19 +0.18 +0.17 +0.18 +0.20 +0.20 +0.13 | data-fit term per bin +0.20 +0.20 +0.20 +0.20 +0.20 +0.18 +0.11 +0.11
LLEFIT2 j3cal3_scalar_quant_deblur_nl step 4 mode scalar n=512: scalar solution +0.002 +0.012 +0.644 +0.335 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_quant_deblur_nl step 4 mode band8 n=512: overall +0.007 -0.135 +0.855 +0.265 | last term per bin +0.26 +0.27 +0.27 +0.27 +0.28 +0.28 +0.28 +0.23
LLEFIT2 j3cal3_gate_quant_deblur_nl step 4 mode gate n=512: overall +0.001 +0.009 +0.646 +0.335 | last term per bin +0.33 +0.33 +0.34 +0.34 +0.33 +0.31
LLEFIT2 j3cal3_zscalar_quant_deblur_nl step 4 mode zscalar n=512: overall +0.026 -0.047 +0.844 -0.166 +0.333 | last term per bin +0.33 | data-fit term per bin -0.17
LLEFIT2 j3cal3_zband8_quant_deblur_nl step 4 mode zband8 n=512: overall +0.023 -0.166 +1.046 -0.172 +0.262 | last term per bin +0.26 +0.26 +0.27 +0.27 +0.29 +0.29 +0.28 +0.22 | data-fit term per bin -0.17 -0.17 -0.17 -0.19 -0.23 -0.26 -0.15 -0.11
LLEFIT2 j3cal3_scalar_onebit_deblur_nl step 4 mode scalar n=512: scalar solution +0.000 +0.048 +0.372 +0.567 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_onebit_deblur_nl step 4 mode band8 n=512: overall -0.010 -0.047 +0.714 +0.333 | last term per bin +0.33 +0.33 +0.34 +0.38 +0.46 +0.51 +0.47 +0.15
LLEFIT2 j3cal3_gate_onebit_deblur_nl step 4 mode gate n=512: overall +0.001 +0.038 +0.380 +0.568 | last term per bin +0.56 +0.57 +0.57 +0.58 +0.56 +0.47
LLEFIT2 j3cal3_zscalar_onebit_deblur_nl step 4 mode zscalar n=512: overall +0.009 +0.111 +0.229 +0.095 +0.545 | last term per bin +0.55 | data-fit term per bin +0.09
LLEFIT2 j3cal3_zband8_onebit_deblur_nl step 4 mode zband8 n=512: overall +0.004 +0.001 +0.593 +0.068 +0.327 | last term per bin +0.32 +0.32 +0.33 +0.37 +0.44 +0.50 +0.45 +0.16 | data-fit term per bin +0.07 +0.07 +0.07 +0.08 +0.08 +0.05 +0.06 +0.03
LLEFIT2 j3cal3_scalar_prmask_phase_retrieval step 4 mode scalar n=512: scalar solution +0.058 -0.002 +0.532 +0.401 | spatial std of the last weight 0.000
LLEFIT2 j3cal3_band8_prmask_phase_retrieval step 4 mode band8 n=512: overall +0.136 -2.559 +4.270 -0.867 | last term per bin -0.89 -0.88 -0.88 -0.88 -0.84 -0.83 -0.33 -0.31
LLEFIT2 j3cal3_gate_prmask_phase_retrieval step 4 mode gate n=512: overall +0.036 +0.056 +0.528 +0.371 | last term per bin +0.37 +0.37 +0.42 +0.59 -0.31 +0.37
LLEFIT2 j3cal3_zscalar_prmask_phase_retrieval step 4 mode zscalar n=512: overall +0.036 +0.017 +1.142 -0.198 -0.002 | last term per bin -0.00 | data-fit term per bin -0.20
LLEFIT2 j3cal3_zband8_prmask_phase_retrieval step 4 mode zband8 n=512: overall +0.015 -0.846 +2.749 -0.126 -0.793 | last term per bin -0.80 -0.80 -0.80 -0.80 -0.79 -0.72 -0.24 -0.24 | data-fit term per bin -0.12 -0.12 -0.12 -0.12 -0.12 -0.15 -0.19 -0.20
```

# Best configuration per task + structured combinations (2026-11-21)

128 generated calibration images, 107 test images, 4 calls, 81 fits, no failures. Base = each task's best configuration (frequency-weighted data-fit where used; HDR first-step sigma 3.0).
The masked phase-retrieval row is NOT valid: the fit did not align the channel signs of the calibration targets (fixed afterwards, rerun pending).
| Task | Scalar (9 numbers) | 8 frequency bands | 8 bands + data-fit term |
|---|---|---|---|
| sr_bicubic | 27.96/0.285 | 28.08/0.301 (+0.12) | 28.12/0.303 (+0.16) |
| deblur_gauss | 29.50/0.249 | 29.67/0.255 (+0.17) | 29.67/0.253 (+0.17) |
| inpainting | 29.88/0.199 | 30.22/0.198 (+0.34) | 30.23/0.198 (+0.35) |
| jpeg | 26.78/0.352 | 26.94/0.341 (+0.16) | 27.02/0.338 (+0.24) |
| deblur_nl | 26.34/0.343 | 26.41/0.333 (+0.07) | 26.43/0.332 (+0.08) |
| hdr | 25.88/0.282 | 26.09/0.276 (+0.21) | 26.32/0.269 (+0.45) |
| quant | 30.83/0.218 | 30.99/0.218 (+0.16) | 31.05/0.209 (+0.22) |
| onebit | 29.44/0.233 | 30.23/0.214 (+0.79) | 30.30/0.213 (+0.86) |
| prmask | 23.99/0.335 | 24.10/0.337 (+0.10) | 24.17/0.332 (+0.18) |

# Noise-schedule tuning (2026-11-21), no extrapolation, PSNR on 24 real selection images

| Task | Current | Full search (112 runs) | Coordinate search (19 runs) | Best error-proportional rule (c) |
|---|---|---|---|---|
| HDR | 22.44 | 24.75 | 23.69 | 23.44 (c=3) |
| One-bit | 26.85 | 27.78 | 28.00 | 27.83 (c=1.5) |
| Quantisation | 28.31 | 28.96 | 28.77 | 28.70 (c=3) |
| Inpainting | 28.50 | 28.79 | 28.57 | 27.81 (c=1) |
| SR | 27.06 | 27.15 | 27.08 | 27.05 (c=1.5) |
| Gaussian deblur | 28.36 | 28.44 | 28.36 | 28.02 (c=1) |

Scripts: sched_search.py, sched_cd.py, sched_rule.py; schedules in sched_search_<task>.json / sched_cd_<task>.json. Masked phase retrieval with sign-aligned fit: scalar 27.48/0.300, band8 27.87/0.276, zband8 27.93/0.271.

# Schedule tuned WITH the combination in the objective, for 4 / 3 / 2 calls (2026-11-22)

sched_cd2.py (19 / 15 / 11 runs per task on generated images), then in-loop zband8 weights (128 generated images) and the 107 test images. PSNR / LPIPS.

| Task | Previous best, 4 calls | Tuned, 4 calls | Tuned, 3 calls | Tuned, 2 calls |
|---|---|---|---|---|
| hdr | 26.32/0.263 | 26.42/0.268 | 25.61/0.289 | 24.55/0.285 |
| quant | 31.46/0.177 | 31.31/0.182 | 31.14/0.185 | 30.94/0.199 |
| onebit | 30.30/0.213 | 30.30/0.213 | 29.76/0.220 | 29.18/0.249 |
| sr_bicubic | 28.12/0.303 | 28.28/0.297 | 28.18/0.305 | 28.11/0.308 |
| inpainting | 30.23/0.198 | 30.29/0.207 | 29.79/0.221 | 29.19/0.260 |
| deblur_gauss | 29.67/0.253 | 29.76/0.263 | 29.44/0.274 | 29.02/0.276 |

# CT (2026-11-23)

Linear CT: data-fit in closed form from a precomputed decomposition of the Radon operator (`ct_svd.py`, `CT_SVD=1`): 29.20/0.255 (30 views), 31.50/0.200 (60 views), within 0.002 dB of the conjugate-gradient version on every test image; 0.21 s per image.

Nonlinear CT, y = 1 - exp(-s) + noise 0.01 (`NEWOP=ctnl`), 107 test images, PSNR / LPIPS. Ours: penalty, schedule and combination weights all chosen on model-generated images (`ctnl_full.py`).

| Method | Calls | 30 views | 60 views |
|---|---|---|---|
| Logarithm, then linear closed form | 4 | 24.20/0.421 | 25.53/0.405 |
| PnP-CM, learning rate tuned | 4 | 23.93/0.355 | 25.24/0.326 |
| Ours, untuned | 4 | 25.99/0.356 | 26.93/0.351 |
| Ours, tuned, scalar extrapolation | 4 | 27.01/0.279 | 28.15/0.249 |
| Ours, tuned, 8 bands + data-fit term | 4 | 27.62/0.278 | 28.87/0.246 |
| DPS, CelebA-HQ prior | 1000 | 24.15/0.278 | 24.80/0.270 |
| DAPS, CelebA-HQ prior | ~1000 | 27.65/0.264 | 28.55/0.254 |

Statistical ideas (`three_ideas.py`, tuned on generated images): expected-value update on blur-then-clip 22.49/0.446 -> 23.62/0.433; on nonlinear CT no effect; eigenface regression start for HDR negative; Poisson CT (1000 photons, 30 views) Lambert-W update 25.33/0.363 vs logarithm of counts 24.77/0.372.
Hessian commutator (relative): linear CT 0.0000, nonlinear CT 0.017 (Gaussian loss), 0.056 (Poisson loss).

Nonlinear CT, number of alternations inside the data-fit (tuned config, zband8 refitted on generated images, 107 test, PSNR/LPIPS; `CTNL_N`, `CTNL_MU`):
| Data-fit | 30 views | 60 views |
|---|---|---|
| 1 pass (no alternation, coupling weight 2) | 26.94/0.322 | 28.45/0.279 |
| 4 passes | 27.58/0.280 | 28.88/0.246 |
| 8 passes | 27.62/0.278 | 28.87/0.246 |

# Round 3 (2026-11-23), `round3.py`; tuning on generated images, 107 test images, PSNR/LPIPS

Nonlinear CT with NO alternation in the data-fit (one per-ray solve + one linear formula per step; penalty 0.03, coupling weight 1, sigma 0.90,0.45,0.59,0.17, told x1.5):
scalar 26.66/0.295 (30 views), 27.93/0.251 (60 views); 8 bands + data-fit term **27.47/0.292**, **28.73/0.254**. (4-pass version 27.58/0.280, 28.88/0.246; DAPS 27.65/0.264, 28.55/0.254.)

Coded-diffraction phase retrieval, 2 random phase masks (`NEWOP=prcdp`), start = mean face + 50 magnitude-fit passes, penalty 0.3, sigma 0.15,0.14,0.18,0.09, told x1.5:
ours scalar 33.72/0.132, 8 bands + data-fit term **34.45/0.126**; PnP-CM gradient solver (learning rate chosen on generated images, its own schedule) 28.65/0.186.

Blur then clip, data-fit variants: 8-pass split 22.49/0.446, expected-value split 23.62/0.433, active set (predicted clipped set + quadratic solve) 21.30/0.472.
Unpadded Fourier magnitudes (square unitary transform, exact data-fit), 24 selection images: 13.33 dB (fails: the phase is not determined).

# LSUN bedroom (2026-11-23), `bedroom.py`; 58 test images, PSNR/LPIPS, 4 calls

Consistency model cd_bedroom256_lpips. Ours: every task's CelebA-HQ configuration UNCHANGED; only the combination weights refitted on 128 images generated by the bedroom model. PnP-CM: in-framework (exact linear step / its gradient solver), CelebA-HQ settings (none are published for bedroom). Masked phase retrieval scored with the sign fixed by the truth for all methods.

| Task | PnP-CM | Ours, scalar extrapolation | Ours, 8 bands + data-fit term |
|---|---|---|---|
| sr_bicubic | 23.89/0.375 | 24.59/0.360 | 24.72/0.367 |
| deblur_gauss | 25.83/0.308 | 26.14/0.298 | 26.44/0.291 |
| inpainting | 25.77/0.264 | 26.20/0.254 | 26.58/0.255 |
| jpeg | 23.80/0.403 | 25.04/0.366 | 25.12/0.358 |
| deblur_nl | 23.53/0.356 | 24.15/0.380 | 24.31/0.373 |
| hdr | 22.93/0.301 | 25.28/0.260 | 25.78/0.245 |
| quant | 25.71/0.283 | 29.90/0.210 | 29.98/0.207 |
| onebit | 16.05/0.653 | 27.78/0.270 | 28.50/0.234 |
| prmask | 21.97/0.453 | 24.50/0.405 | 24.74/0.386 |
| ct30 | n/a | 25.14/0.366 | 25.52/0.346 |
| ct60 | n/a | 28.09/0.242 | 28.42/0.226 |
| ctnl30 | 20.91/0.488 | 23.74/0.399 | 23.96/0.394 |
| ctnl60 | 22.21/0.438 | 25.04/0.347 | 25.37/0.335 |
| gamma | 25.35/0.234 | 30.26/0.205 | 30.67/0.191 |
| blurq | 22.47/0.474 | 23.06/0.466 | 23.53/0.428 |
| blurclip | 21.37/0.467 | 22.61/0.479 | 22.70/0.445 |

# Unmasked phase retrieval, CLEAN PROTOCOL (2026-11-24, `pr_clean.py`)

All choices made on 24 model-generated images (classical loop 80 passes with offset; first noise level 1.0 for 4 calls, 1.5 for 8 calls; predictor radius 48), then 107 test images x 3 measurement-noise draws, PSNR/LPIPS:
training-free 23.62/0.369 (4 calls), 24.38/0.336 (8 calls), 0.9% below 14 dB; learned phase predictor 24.07/0.356 (4), 24.78/0.325 (8), 0.0% below 14 dB.
(Previous numbers, with settings chosen on test images: 23.14/0.387, 24.07/0.344; 23.75, 24.48.)

# LSUN bedroom, complete table (2026-11-24); 58 test images, PSNR/LPIPS

Ours = CelebA-HQ settings unchanged, combination weights refitted on generated bedroom images, 4 calls; nonlinear CT = no alternation. PnP-CM (+ scalar extrapolation fitted on generated bedroom images), 4 calls. DPS / DAPS with google/ddpm-ema-bedroom-256, ~1000 calls. Masked phase retrieval: sign fixed by the truth for all.

| Task | PnP-CM | PnP-CM + extrapolation | DPS | DAPS | Ours |
|---|---|---|---|---|---|
| SR x4 | 23.89/0.375 | 24.35/0.368 | 21.22/0.429 | 22.07/0.542 | 24.72/0.367 |
| Gaussian deblur | 25.83/0.308 | 25.85/0.305 | 21.98/0.372 | 22.84/0.505 | 26.44/0.291 |
| Inpainting | 25.77/0.264 | 25.86/0.264 | 24.54/0.330 | 25.67/0.318 | 26.58/0.255 |
| JPEG | 23.80/0.403 | 24.61/0.384 | 20.73/0.451 | 26.23/0.313 | 25.12/0.358 |
| Nonlinear deblur | 23.53/0.356 | 23.65/0.366 | 21.45/0.411 | 25.18/0.328 | 24.31/0.373 |
| HDR | 22.93/0.301 | 25.26/0.236 | 15.05/0.521 | 25.49/0.260 | 25.78/0.245 |
| Quantisation | 25.71/0.283 | 29.67/0.209 | 25.01/0.338 | 25.13/0.372 | 29.98/0.207 |
| One-bit | 16.05/0.653 | 19.99/0.572 | 26.34/0.261 | 19.92/0.560 | 28.50/0.234 |
| Masked phase retrieval | 21.97/0.453 | 21.63/0.463 | 22.19/0.418 | 24.52/0.383 | 24.74/0.386 |
| Linear CT 60 views | - | - | 23.54/0.352 | 28.32/0.257 | 28.42/0.226 |
| Linear CT 30 views | - | - | 22.42/0.375 | - | 25.52/0.346 |
| Nonlinear CT 60 views | 22.21/0.438 | 22.44/0.438 | 19.53/0.464 | 25.05/0.354 | 25.46/0.319 |
| Nonlinear CT 30 views | 20.91/0.488 | 21.12/0.488 | 19.32/0.470 | 23.85/0.403 | 24.10/0.380 |
| Tone curve | 25.35/0.234 | 27.47/0.210 | 23.81/0.351 | 28.50/0.282 | 30.67/0.191 |
| Blur then quantise | 22.47/0.474 | 22.66/0.475 | 21.45/0.403 | 21.75/0.562 | 23.53/0.428 |
| Blur then clip | 21.37/0.467 | 21.56/0.486 | 12.28/0.614 | 24.50/0.373 | 22.70/0.445 |
| Unmasked phase retrieval | - | - | 9.98/0.740 | 20.06/0.457 | not run |

# Black-box pointwise data-fit (2026-11-24, `GENERIC=1`, `blackbox_pointwise_prox`)

No formula for the operator: it is evaluated once on 257 constant images, giving a per-pixel table; the data-fit is the exact grid minimiser. 107 test images, 4 calls, no combination step, PSNR/LPIPS, hand-derived formula vs black-box:
HDR 23.18/0.357 vs 23.21/0.356; quantisation 28.37/0.268 vs 28.41/0.266; one-bit (nearest-value version) 23.88/0.358 vs 23.84/0.358; tone curve 28.28/0.235 vs 28.28/0.235; wrap-around 9.47/0.707 vs 9.47/0.707 (fails either way).

# Ambiguity check for coordinate-wise measurement functions (2026-11-24, `ambiguity.py`)

Share of coordinates for which the plausible values (objective within 4 sigma_y^2 of the best) form 2+ separate pieces, when the current estimate is off by 0.5 / 0.15 of the half-range:
HDR 0.3% / 0.1%; quantisation 2.8% / 2.1%; one-bit 0.0% / 0.0%; tone curve 0.0% / 0.0%; exponential attenuation (CT ray) 0.0% / 0.0%; wrap-around 86.9% / 0.6%; magnitude with the sign lost 49.5% / 3.8%.
The two operators flagged (wrap-around, magnitude) are the two on which the method fails without a starting-point search.

# CLEAN PROTOCOL, CelebA-HQ (2026-11-24, `clean_protocol.py`)

Every per-task choice (data-fit variant, noise schedule, told-level factor) made on 48 model-generated images with one rule (one pass of coordinate search, combination in the score, best score adopted); in-loop weights (8 bands + data-fit term) fitted on 128 generated images; 107 test images once. PSNR/LPIPS.

| Task | Chosen on generated images | Clean protocol, test | Previous number |
|---|---|---|---|
| sr_bicubic | plain; sigma 0.26 0.44 0.17 0.09; told x1.0 | 28.28/0.297 | 28.28/0.297 |
| deblur_gauss | fw; sigma 0.33 0.24 0.09 0.17; told x1.0 | 29.98/0.253 | 29.76/0.263 |
| inpainting | fw; sigma 0.33 0.24 0.01 0.01; told x1.0 | 30.29/0.207 | 30.29/0.207 |
| jpeg | softfw; sigma 2.29 1.03 0.35 0.01; told x1.2 | 27.19/0.336 | 27.02/0.338 |
| deblur_nl | fw; sigma 2.29 0.35 0.31 0.25; told x1.2 | 26.35/0.333 | 26.43/0.332 |
| hdr | plain; sigma 1.25 2.10 0.31 0.14; told x1.5 | 26.42/0.268 | 26.42/0.268 |
| quant | fw; sigma 0.21 0.19 0.31 0.25; told x1.5 | 31.31/0.182 | 31.46/0.177 |
| onebit | evfw; sigma 0.69 0.64 0.56 0.46; told x1.0 | 30.30/0.213 | 30.30/0.213 |
| prmask | fw; sigma 0.33 0.24 0.03 0.03; told x1.2 | 28.20/0.273 | 27.93/0.271 |
| blurclip | split; sigma 1.25 2.10 0.17 0.14; told x1.0 | 24.67/0.387 | 23.62/0.433 (no combination) |
| blurq | split; sigma 0.21 2.10 0.31 0.25; told x1.0 | 26.62/0.351 | 25.52/0.413 (no combination) |
| gamma | plain; sigma 0.21 0.19 0.31 0.25; told x1.5 | 33.22/0.147 | 29.21/0.217 (no combination) |
| ct30 | r1; sigma 0.90 0.45 0.33 0.17; told x1.5 | 30.03/0.223 | 29.20/0.255 (no combination) |
| ct60 | r1; sigma 0.28 0.25 0.33 0.17; told x1.5 | 32.25/0.171 | 31.50/0.200 (no combination) |

# NON-ITERATIVE unmasked phase retrieval (2026-11-24, `pr_direct.py`, `PRD_INIT=netdirect PRD_TV=0`)

One pass of the phase predictor -> hypothesis with the best low-frequency magnitude match -> coarse image = inverse transform of (measured magnitude x predicted phase) -> 4 or 8 model calls with the per-coefficient magnitude fit. No fit, no multi-start, no classical loop. First noise level chosen on 24 generated images (0.7 / 1.0). 107 test images x 3 noise draws, PSNR/LPIPS:
4 calls 22.87/0.385, 8 calls 23.72/0.345; 0.0% below 14 dB (5th percentile 18.1 / 18.7 dB).
Iterative versions for comparison: training-free 23.62/0.369, 24.38/0.336 (0.9% failures); with the predictor inside the fit 24.07/0.356, 24.78/0.325 (0.0%). DAPS 26.70/0.308.
On generated images the non-iterative version matched the training-free iterative one (24.55 vs 24.37 at 4 calls); on real test images it is 0.7 dB lower.

# ATTRIBUTION ABLATION and generic data-fit in the full pipeline (2026-11-24, `attribution.py`)

Same pipeline in every arm (schedule, noise tilt, 4 calls, 8-band + data-fit combination refitted on 128 generated images for that arm); ONLY the data step differs. Gradient solver = PnP-CM's, learning rate (4 values) and iterations (100/400) chosen on generated images. 107 test images; PSNR/LPIPS, time per image (shared GPUs).

| Task | Ours (closed form) | Gradient solver, tuned | Generic table, minimiser | Generic table, mean |
|---|---|---|---|---|
| hdr | 26.32/0.269, 0.30s | 26.17/0.263, 0.47s (lr 0.005, 100 it) | 26.33/0.269, 0.21s | 25.57/0.289, 0.30s |
| quant | 30.84/0.216, 0.33s | 31.08/0.196, 1.08s (lr 0.02, 400 it) | 30.89/0.214, 1.05s | 30.79/0.203, 0.27s |
| onebit | 29.49/0.241, 0.22s | 28.90/0.255, 3.58s (lr 0.05, 400 it) | 25.89/0.340, 1.79s | 27.90/0.295, 0.72s |
| gamma | 32.04/0.173, 0.32s | 32.00/0.173, 1.27s (lr 0.005, 400 it) | 32.04/0.173, 0.30s | 31.18/0.175, 0.35s |
| blurclip | 24.33/0.400, 0.28s | 23.90/0.406, 4.18s (lr 0.005, 400 it) | - | - |
| ctnl30 | 27.47/0.292, 0.56s | 25.64/0.378, 3.85s (lr 0.02, 400 it) | - | - |

Nonlinear CT row: the gradient arm inherits our penalty (0.03), which suits our data step; tuned separately with its own penalty it reached 23.93 without the combination. Gradient-solver sensitivity on generated images (worst / best setting): HDR 17.1 / 25.6, one-bit 14.0 / 22.3, tone curve 25.3 / 29.3, blur then clip 21.2 / 25.7, quantisation 26.7 / 27.8 dB.

# Mean face rebuilt from generated images (2026-11-24, `meanface_rerun.py`)

`mean_face01.pt` was the mean of 100 REAL images (two of them test images). With `mean_face_gen.pt` (mean of 512 generated images, now the default), 107 test images:
masked phase retrieval (attempt 1, clean config) 28.38/0.270, channel signs right 98.1% (was 28.20/0.273); coded diffraction 34.45/0.126 (unchanged).

# Real MRI on a second dataset: M4Raw (2026-11-24, `m4raw_convert.py`, `m4raw_run.sh`)

Public brain k-space (Zenodo 8056074): 0.3 T, 4 coils, T2, repetitions averaged; 40 slices (5 central slices of 8 validation subjects), padded 256 -> 320, ESPIRiT coil maps.
PnP-CM's own real-MRI pipeline with its fastMRI BRAIN consistency model (trained at 3 T: a real domain shift), knee hyperparameters, 4 calls. PSNR ± std / SSIM:

| Undersampling | PnP-CM | PnP-CM + noise tilt 0.5 |
|---|---|---|
| R = 4 | 24.55 ± 5.74 / 0.730 | 24.69 ± 5.65 / 0.733 |
| R = 8 | 23.46 ± 4.98 / 0.703 | 23.76 ± 4.87 / 0.709 |

Only the noise tilt is tested here (the combination step is not wired into the real-MRI pipeline). Absolute values are low and spread widely across slices, as expected under the field-strength shift.

# Unmasked phase retrieval (iterative start) with the shared components (2026-11-24, `pr_today.py`)

Noise tilt 0.5, schedule tuned on generated images (4 calls: 1.80, 0.31, 0.17, 0.09), in-loop 8-band + data-fit combination fitted on 128 generated images. 107 test images x 3 noise draws, PSNR/LPIPS:

| Version | 4 calls | 8 calls | Below 14 dB | Before these components |
|---|---|---|---|---|
| Training-free start | 24.18/0.371 | 25.18/0.328 | 0.6% / 0.9% | 23.62/0.369, 24.38/0.336 |
| Predictor inside the fit | 24.63/0.362 | 25.69/0.317 | 0.0% | 24.07/0.356, 24.78/0.325 |

DAPS (about 1000 calls): 26.70/0.308.

# Attempt 2 results (2026-11-24, `attempt2.py`); choices on generated images; test set once

Non-iterative unmasked phase retrieval (predictor -> one inverse transform -> model calls) with noise tilt 0.5, tuned schedule (0.70, 0.44, 0.15, 0.02) and the 8-band + data-fit combination, 107 x 3 noise draws:
4 calls 23.63/0.377, 8 calls 25.01/0.336, 0.0% below 14 dB (without these components 22.87/0.385, 23.72/0.345). Iterative start with the same components: 24.18/0.371, 25.18/0.328 (training-free); 24.63/0.362, 25.69/0.317 (predictor inside the fit).

Masked phase retrieval inside the operator class (two-piece data step with the true operator, `PR2=1`, coupling 0.3, no frequency-weighted arm), 107 test images, as produced:
28.11/0.268 (2.8% of images below 14 dB, i.e. a wrong channel sign) | attempt 1 (reduction to inpainting, frequency-weighted, generated mean face) 28.38/0.270.

# Overnight queue, 24 November 2026 (`overnight.sh`); raw output

## 1_masked_pr_attempt2

P2 tuning on generated images: p2_0.1_plain: 28.82 -> 28.98 | p2_0.1_fw: 28.92 -> 29.26 | p2_0.3_plain: 28.83 -> 28.85 | p2_0.3_fw: 28.97 -> 29.06
P2 chosen: prmask__p2_0.1_fw
P2 TEST masked phase retrieval, attempt 2 (p2_0.1_fw), as produced: 28.57/0.270 (n=107) | attempt 1 (reduction to inpainting, generated mean face) 28.38/0.270

## 2_new_modes

| Task | 8 bands + last data-fit image (current) | 8 bands + all data-fit images | 8 bands x measurement region |
|---|---|---|---|
| hdr | 26.42/0.268 | 26.57/0.267 | 26.77/0.255 |
| inpainting | 30.29/0.207 | 30.31/0.206 | 30.32/0.208 |
| blurclip | 24.67/0.387 | 24.84/0.387 | 24.91/0.377 |
| sr_bicubic | 28.28/0.297 | 28.32/0.297 | - |
| quant | 31.31/0.182 | 31.34/0.180 | - |
| onebit | 30.30/0.213 | 30.31/0.211 | - |
| jpeg | 27.19/0.336 | 27.22/0.339 | - |
| deblur_gauss | 29.98/0.253 | 29.98/0.251 | - |
| gamma | 33.22/0.147 | 33.25/0.147 | - |

## 3_mri_celeba

CHOICE mri4: r1: 30.57->31.10 | r3: 30.60->30.77 || chosen r1, sigma 0.900 0.250 0.180 0.165, told x1.2
CHOICE mri8: r1: 27.36->28.12 | r3: 27.38->27.87 || chosen r1, sigma 1.650 0.825 0.330 0.165, told x1.2
| Task | Chosen on generated images | Clean protocol, test | Previous number |
|---|---|---|---|
| mri4 | r1; sigma 0.90 0.25 0.18 0.17; told x1.2 | 31.42/0.189 | - |
| mri8 | r1; sigma 1.65 0.82 0.33 0.17; told x1.2 | 27.89/0.293 | - |

## 4_bedroom_clean

CHOICE sr_bicubic: plain: 27.51->27.63 | fw: 27.62->27.67 || chosen fw, sigma 0.465 0.245 0.165 0.165, told x1.5
CHOICE deblur_gauss: plain: 29.37->29.39 | fw: 29.54->29.59 || chosen fw, sigma 0.327 0.238 0.010 0.165, told x1.5
CHOICE inpainting: plain: 29.48->29.86 | fw: 29.82->30.23 || chosen fw, sigma 0.589 0.238 0.010 0.028, told x1.0
CHOICE jpeg: soft: 26.21->26.46 | softfw: 26.49->26.79 | true: 26.49->26.77 || chosen softfw, sigma 2.290 1.028 0.351 0.015, told x1.5
CHOICE deblur_nl: plain: 26.21->26.40 | fw: 26.57->26.69 || chosen fw, sigma 2.290 0.191 0.560 0.252, told x1.5
CHOICE hdr: plain: 26.87->28.18 | rx2: 26.89->27.64 || chosen plain, sigma 0.208 0.191 0.308 0.252, told x1.0
CHOICE quant: plain: 31.52->32.64 | fw: 31.77->32.53 || chosen plain, sigma 0.208 0.191 0.560 0.138, told x1.0
CHOICE onebit: nearest: 26.50->26.88 | ev: 29.76->30.07 | evfw: 30.44->30.61 || chosen evfw, sigma 0.382 1.143 0.560 0.459, told x1.0
CHOICE blurclip: split: 24.02->24.77 | ev: 25.15->25.45 || chosen ev, sigma 2.290 1.143 1.848 0.252, told x1.0
CHOICE blurq: split: 25.83->26.03 || chosen split, sigma 0.208 2.095 0.560 0.252, told x1.5
CHOICE gamma: plain: 32.73->33.90 || chosen plain, sigma 0.208 0.349 0.308 0.252, told x1.0
CHOICE ct30: r1: 27.58->29.18 | r3: 27.74->28.63 || chosen r1, sigma 0.900 0.825 0.330 0.165, told x1.0
CHOICE ct60: r1: 31.15->32.21 | r3: 31.45->31.58 || chosen r1, sigma 0.500 0.450 0.330 0.165, told x1.2
CHOICE mri4: r1: 30.55->31.23 | r3: 30.60->30.80 || chosen r1, sigma 0.900 0.450 0.330 0.165, told x1.2
CHOICE mri8: r1: 27.02->27.81 | r3: 27.05->27.62 || chosen r1, sigma 1.650 0.825 0.330 0.165, told x1.5
| Task | Chosen on generated images | Clean protocol, test | Previous number |
|---|---|---|---|
| sr_bicubic | fw; sigma 0.47 0.24 0.17 0.17; told x1.5 | 24.81/0.362 | - |
| deblur_gauss | fw; sigma 0.33 0.24 0.01 0.17; told x1.5 | 26.71/0.283 | - |
| inpainting | fw; sigma 0.59 0.24 0.01 0.03; told x1.0 | 27.08/0.244 | - |
| jpeg | softfw; sigma 2.29 1.03 0.35 0.01; told x1.5 | 25.21/0.355 | - |
| deblur_nl | fw; sigma 2.29 0.19 0.56 0.25; told x1.5 | 24.08/0.392 | - |
| hdr | plain; sigma 0.21 0.19 0.31 0.25; told x1.0 | 26.03/0.231 | - |
| quant | plain; sigma 0.21 0.19 0.56 0.14; told x1.0 | 31.17/0.166 | - |
| onebit | evfw; sigma 0.38 1.14 0.56 0.46; told x1.0 | 28.41/0.236 | - |
| blurclip | ev; sigma 2.29 1.14 1.85 0.25; told x1.0 | 22.60/0.442 | - |
| blurq | split; sigma 0.21 2.10 0.56 0.25; told x1.5 | 23.78/0.412 | - |
| gamma | plain; sigma 0.21 0.35 0.31 0.25; told x1.0 | 31.92/0.173 | - |
| ct30 | r1; sigma 0.90 0.82 0.33 0.17; told x1.0 | 26.34/0.298 | - |
| ct60 | r1; sigma 0.50 0.45 0.33 0.17; told x1.2 | 28.85/0.198 | - |
| mri4 | r1; sigma 0.90 0.45 0.33 0.17; told x1.2 | 28.60/0.218 | - |
| mri8 | r1; sigma 1.65 0.82 0.33 0.17; told x1.5 | 25.19/0.331 | - |

## 5_mri_pnp

MRIB PnP-CM, celeba, MRI-type sampling R=4: 28.44/0.252 (n=107)
MRIB PnP-CM, celeba, MRI-type sampling R=8: 26.13/0.302 (n=107)
MRIB PnP-CM, bedroom, MRI-type sampling R=4: 26.52/0.254 (n=58)
MRIB PnP-CM, bedroom, MRI-type sampling R=8: 24.05/0.334 (n=58)

## 6_timing

| Configuration | Seconds per image (median of 10) |
|---|---|
| sr_bicubic | 0.19 |
| deblur_gauss | 0.19 |
| inpainting | 0.19 |
| jpeg | 0.22 |
| deblur_nl | 0.27 |
| hdr | 0.19 |
| quant | 0.19 |
| onebit | 0.19 |
| prmask | 1.26 |
| blurclip | 0.20 |
| blurq | 0.19 |
| gamma | 0.20 |
| ct30 | 0.22 |
| ct60 | 0.26 |
| ctnl30 (no alternation) | 0.24 |
| ctnl60 (no alternation) | 0.30 |
| unmasked PR, non-iterative, 4 calls | 1.05 |
| unmasked PR, iterative training-free, 4 calls | 2.23 |
| PnP-CM gradient solver, HDR | 0.42 |
| PnP-CM gradient solver, JPEG | 3.52 |
| PnP-CM gradient solver, nonlinear deblur | 4.10 |
| PnP-CM, SR (exact linear step) | 0.18 |

# Spectrum of the injected noise: four versions (2026-11-24, `noise_arms.py`)

Each task's clean-protocol configuration (same data step, schedule, told level, 8-band combination refitted per arm on 128 generated images); 107 test images once.
White | tilt 0.5 (current) | matched = spectrum from the measured error per radial band so that error + noise is white (`NOISE=shape`, tables measured on
generated images) | fitted = one power gain per octave band (`NBG`), one round of coordinate search from the tilt's profile on 48 generated images.
Schedules were tuned with the tilt on (favours the tilt over white and matched).

| Task | White | Tilt 0.5 (current) | Matched to measured error | Fitted band gains |
|---|---|---|---|---|
| sr_bicubic | 27.69/0.306 | 28.28/0.297 | 28.30/0.292 | 28.34/0.300 |
| deblur_gauss | 29.47/0.242 | 29.98/0.253 | 29.87/0.244 | 30.11/0.264 |
| inpainting | 30.03/0.205 | 30.29/0.207 | 30.12/0.203 | 30.41/0.212 |
| jpeg | 26.63/0.335 | 27.19/0.336 | 26.94/0.327 | 27.25/0.342 |
| deblur_nl | 25.56/0.355 | 26.35/0.333 | 25.87/0.332 | 26.45/0.341 |
| quant | 30.76/0.188 | 31.31/0.182 | 31.03/0.181 | 31.43/0.189 |
| onebit | 29.28/0.237 | 30.30/0.213 | 29.77/0.212 | 30.51/0.231 |
| gamma | 32.63/0.156 | 33.22/0.147 | 32.67/0.155 | 33.45/0.147 |
| blurclip | 23.89/0.399 | 24.67/0.387 | 24.32/0.381 | 24.82/0.393 |
| blurq | 25.77/0.363 | 26.62/0.351 | 26.31/0.345 | 26.78/0.362 |
| ct30 | 28.34/0.290 | 30.03/0.223 | 29.12/0.240 | 30.37/0.238 |
| ct60 | 31.31/0.199 | 32.25/0.171 | 31.79/0.174 | 32.57/0.182 |
| hdr | 25.51/0.277 | 26.42/0.268 | 26.06/0.274 | 26.55/0.268 |

Fitted profiles are nearly identical across tasks: the tilt's profile with band 4 (or 5) lowered by x0.4. Literature and next test (operator-domain coloured renoising, FIRE arXiv 2501.17468; residual-based variance): see session notes.

# Coloured renoising in the operator's coordinates, after FIRE (2026-11-24, `fire_arms.py`, `NOISE=fire`)

Error of the model input tabulated per coordinate group on generated images (singular-value bins for linear operators, measurement-value bins for
pointwise operators); injected noise variance per group chosen so that error + noise is white. Same data step, schedule and band combination
(refitted per arm); 107 test images once. "Same power": injected power as in the schedule, told level unchanged. "Total = told": FIRE's rule.

| Task | White | Tilt 0.5 (current) | Operator-domain renoising, same injected power | Operator-domain renoising, total = told level |
|---|---|---|---|---|
| sr_bicubic | 27.69/0.306 | 28.28/0.297 | 28.23/0.290 | 28.16/0.283 |
| deblur_gauss | 29.47/0.242 | 29.98/0.253 | 29.72/0.239 | 29.59/0.241 |
| inpainting | 30.03/0.205 | 30.29/0.207 | 30.03/0.205 | 29.51/0.224 |
| ct30 | 28.34/0.290 | 30.03/0.223 | 28.56/0.276 | 28.45/0.283 |
| ct60 | 31.31/0.199 | 32.25/0.171 | 31.62/0.181 | 31.76/0.177 |
| hdr | 25.51/0.277 | 26.42/0.268 | 25.54/0.271 | 25.56/0.274 |
| quant | 30.76/0.188 | 31.31/0.182 | 30.76/0.188 | 31.04/0.183 |
| onebit | 29.28/0.237 | 30.30/0.213 | 29.28/0.237 | 29.62/0.222 |
| gamma | 32.63/0.156 | 33.22/0.147 | 32.84/0.148 | 34.24/0.118 |

Measured: on inpainting, quantisation and one-bit the input error is nearly uniform across the operator's coordinates (e.g. one-bit 0.32-0.35 rms per
group), so this noise is practically white there (results equal the white arm). It varies strongly only on deblur (0.06-0.39), HDR step 1 and CT.
Not supported as a replacement for the tilt: below the tilt in PSNR on all 9 tasks (same power). Exception to follow up: tone curve with total = told
level, 34.24/0.118 (+1.0 dB) - a level effect (less injected noise), not a colouring effect (same-power arm 32.84).
JPEG, nonlinear deblur, blur+clip, blur+quantise not run (composite coordinates).

# JPEG: exact data step (2026-11-24, `jpeg_exact.py`, `JEV`)

Check (16 generated images): re-encoding the noisy measurement recovers every coefficient's quantisation interval exactly - projecting the TRUE image
onto the recovered intervals changes it by 0.00000. So the data term is a hard constraint. New step (`JEV=use`): per-coefficient posterior mean = mean of
N(c, s_k^2) truncated to the interval, s_k tabulated per DCT position and step on generated images (x `JEVS`); one closed-form update per step, no
frequency weighting; final image projected into the intervals (`JFINAL=1`). Same schedule as the clean protocol. Variants on generated images (128:176):

JX belief std of luma coefficients (0..255 scale), step 2: DC 179.5, first AC 70.2, highest AC 4.5 | luma quantisation steps: DC 160, highest 255
JX generated images: soft_fw (current): 27.57/0.341 (n=48)
JX generated images: soft_fw + final projection: 27.58/0.341 (n=48)
JX generated images: hard_fw + final projection: 27.56/0.330 (n=48)
JX generated images: hard + final projection: 27.37/0.332 (n=48)
JX generated images: posterior mean: 27.48/0.332 (n=48)
JX generated images: posterior mean + final projection: 27.49/0.332 (n=48)
JX generated images: posterior mean x0.5 + final projection: 27.69/0.325 (n=48)
JX chosen on generated images: posterior mean x0.5 + final projection
JX TEST posterior mean x0.5 + final projection: 27.40/0.324 (n=107) | current 27.19/0.336 | DAPS 28.15/0.259 | PnP-CM 26.05/0.358
JY width factor on generated images: x0.15: 27.55/0.329 | x0.25: 27.66/0.325 | x0.35: 27.70/0.323 | x0.5: 27.69/0.325 | x0.7: 27.60/0.329
JY chosen width x0.35; schedule tuning on generated images: 27.38 -> 27.52, sigma 1.260 1.028 1.158 0.028 told x1.2
JY generated images, tuned schedule: 27.76/0.330 (old schedule 27.70/0.323)
JY TEST posterior mean x0.35, tuned schedule: 27.45/0.338 (n=107) | first exact version 27.40/0.324 | previous 27.19/0.336 | DAPS 28.15/0.259
JZ TEST posterior mean x0.35, unchanged schedule: 27.38/0.324 (n=107)

Test (107 images): previous soft+fw 27.19/0.336 | posterior mean x0.5 27.40/0.324 | x0.35 27.38/0.324 | x0.35 + retuned schedule 27.45/0.338.
Reading: the exact step gives about +0.2 dB and -0.012 LPIPS with ONE closed-form update per step (was 7); width factor is flat between 0.25 and 0.5;
schedule retuning (PSNR criterion) buys +0.05 dB and loses the LPIPS gain - not adopted. DAPS 28.15/0.259 still ahead.

# Blur then 3-bit quantisation: posterior mean and no alternation (2026-11-26, `blurq_exact.py`, `SPLIT_EV`, `SPLIT_N`)

Half a quantisation step (0.125) is close to the noise level (0.1): the level is NOT recoverable exactly (unlike JPEG). Tested: per-coordinate posterior
mean over the 8 levels in place of the nearest level, and one per-coordinate update + one linear solve in place of 8 alternations. Same schedule.
Two shards ran out of GPU memory (GPUs shared): the "T x0.3" variant has 24 of 48 images, and one step's weights of "posterior mean, 8 alternations" were fitted on 64 images.

BQ generated images: nearest level, 8 alternations (current): 27.29/0.342 (n=48)
BQ generated images: posterior mean, 8 alternations: 27.35/0.356 (n=48)
BQ generated images: posterior mean (T x0.3), 8 alternations: 27.52/0.340 (n=24)
BQ generated images: posterior mean, no alternation, coupling 2: 26.84/0.371 (n=48)
BQ generated images: posterior mean, no alternation, coupling 8: 26.85/0.360 (n=48)
BQ generated images: nearest level, no alternation, coupling 2: 26.77/0.361 (n=48)
BQ generated images: nearest level, no alternation, coupling 8: 26.80/0.359 (n=48)
BQ chosen on generated images: posterior mean, 8 alternations | best without alternation: posterior mean, no alternation, coupling 8
BQ TEST posterior mean, 8 alternations: 26.82/0.364 (n=107) | current 26.62/0.351 | DAPS 24.76/0.388 | DPS 24.63/0.276
BQ TEST posterior mean, no alternation, coupling 8: 26.25/0.369 (n=107) | current 26.62/0.351 | DAPS 24.76/0.388 | DPS 24.63/0.276

Rerun without memory failures (`blurq_rerun.py`):
BQR generated images: posterior mean, 8 alternations: 27.36/0.356 (n=48) | current 27.29/0.342
BQR generated images: posterior mean (T x0.3), 8 alternations: 27.48/0.340 (n=48) | current 27.29/0.342
BQR TEST posterior mean (T x0.3), 8 alternations: 26.90/0.349 (n=107) | current 26.62/0.351
Adopted candidate: posterior mean with belief factor 0.3 (SPLIT_EV=0.3), 8 alternations: 26.90/0.349 vs 26.62/0.351. Without alternation: 26.25/0.369 (not adopted).

# Real MRI (M4Raw T2, 40 slices) with our pipeline (2026-11-26, `mri_ours.py`, `mri_ours_run.sh`, `mri_exact2.sh`, `mri_exact3.sh`)

Inside PnP-CM's own MRI code (brain consistency model, shipped schedule, 4 calls). Ours = noise tilt 0.5 + in-loop 8-band combination with the data-fit
image as a term, weights fitted step by step on 80 GENERATED slices (2-step model samples, k-space simulated with the coil maps of 4 subjects that are
not in the test set). Exact data step (`MRIEXACT=1`): the mask depends on one axis only, so after an inverse FFT along the fully sampled axis the
problem splits into one W x W system per image row, solved directly (checked: residual 2e-7; 100 CG iterations converge to it within 5e-6; PnP-CM's
10 iterations are 15% away from the minimiser at the first step's penalty). Penalty factor chosen on generated slices.

| Undersampling | PnP-CM | PnP-CM + tilt | Ours, 10-iteration solver | Ours, exact row-wise step |
|---|---|---|---|---|
| R = 4 | 24.55/0.730 | 24.69/0.733 | 25.05/0.741 | 26.94/0.783 (penalty x3; generated: x1 34.84, x3 35.29, x10 34.01, x30 32.99) |
| R = 8 | 23.46/0.703 | 23.76/0.709 | 24.80/0.720 | 24.23/0.707 (penalty x1; generated: x1 31.43, x3 31.40, x10 30.60) |

Generated-slice PSNR of the 10-iteration version: 34.74 (R=4), 31.24 (R=8). Time per slice about 1.8 s for both data steps (GPUs shared).

# Filling the empty table cells (2026-11-26, `fill_cells.py`; memory-safe rerun, no failed batches)

PnP-CM = same loop, its own gradient solver (exact linear step for linear CT and MRI-type sampling), no tilt, shipped schedule. Scalar extrapolation weights fitted on generated images of the same dataset. Unmasked phase retrieval scored with the better of the two 180-degree flips.

| | Dataset | Task | Method | PSNR/LPIPS |
|---|---|---|---|---|
FILL | celeba | gamma | PnP-CM + scalar extrapolation | 28.83/0.187 |
FILL | celeba | blurq | PnP-CM + scalar extrapolation | 25.34/0.362 |
FILL | celeba | blurclip | PnP-CM + scalar extrapolation | 23.18/0.423 |
FILL | celeba | ct60 | PnP-CM + scalar extrapolation | 30.57/0.198 |
FILL | celeba | ct30 | PnP-CM + scalar extrapolation | 28.32/0.261 |
FILL | celeba | ctnl60 | PnP-CM + scalar extrapolation | 25.68/0.310 |
FILL | celeba | ctnl30 | PnP-CM + scalar extrapolation | 24.06/0.349 |
FILL | celeba | mri4 | PnP-CM + scalar extrapolation | 29.40/0.224 |
FILL | celeba | mri8 | PnP-CM + scalar extrapolation | 26.46/0.292 |
FILL | celeba | cdp2 | PnP-CM + scalar extrapolation | 31.36/0.176 |
FILL | celeba | pru | PnP-CM + scalar extrapolation | 13.77/0.758 |
FILL | celeba | ct60 | PnP-CM | 28.45/0.245 |
FILL | celeba | ct30 | PnP-CM | 27.45/0.278 |
FILL | celeba | pru | PnP-CM | 13.49/0.795 |
FILL | bedroom | ct60 | PnP-CM + scalar extrapolation | 27.29/0.257 |
FILL | bedroom | ct30 | PnP-CM + scalar extrapolation | 24.63/0.373 |
FILL | bedroom | mri4 | PnP-CM + scalar extrapolation | 27.01/0.249 |
FILL | bedroom | mri8 | PnP-CM + scalar extrapolation | 24.28/0.340 |
FILL | bedroom | cdp2 | PnP-CM + scalar extrapolation | 30.68/0.176 |
FILL | bedroom | pru | PnP-CM + scalar extrapolation | 14.02/0.729 |
FILL | bedroom | ct60 | PnP-CM | 26.57/0.261 |
FILL | bedroom | ct30 | PnP-CM | 24.45/0.362 |
FILL | bedroom | cdp2 | PnP-CM | 28.18/0.186 |
FILL | bedroom | pru | PnP-CM | 13.65/0.765 |
FILL | bedroom | jpeg | Ours | 25.35/0.359 |
FILL | bedroom | blurq | Ours | 23.90/0.410 |
FILL | bedroom | cdp2 | Ours | 34.92/0.102 |

# Real MRI: k-space interpolation map and regular sampling (2026-11-26/27, `mri_ours.py` MRIDATA=grappa|sense, `mri_maps.sh`)

grappa: PnP-CM's random-line pattern; missing lines predicted from the nearest acquired line on each side (all coils, 5 taps), weights fitted on the scan's own centre lines; then one division per pixel. sense: every R-th line, no centre block; exact R x R system per alias group (checked: operator share outside the groups <= 1e-7). Penalty factor chosen on generated slices among x1, x3, x10 (grappa best at the upper edge, sense at the lower edge).

generated slices, gaussian1d R=4, grappa step, penalty x1: PSNR 26.44
generated slices, gaussian1d R=4, grappa step, penalty x3: PSNR 31.38
generated slices, gaussian1d R=4, grappa step, penalty x10: PSNR 33.71
M4RAW T2, gaussian1d R=4, ours with the grappa data step, penalty x10: PSNR (mean ± std): 25.25 ± 1.50;SSIM (mean ± std): 0.748 ± 0.066; data steps 323.4 ms |  lines left empty 0.0 of 240 missing on average; interpolation alone PSNR 19.57 
generated slices, gaussian1d R=8, grappa step, penalty x1: PSNR 18.84
generated slices, gaussian1d R=8, grappa step, penalty x3: PSNR 22.66
generated slices, gaussian1d R=8, grappa step, penalty x10: PSNR 27.98
M4RAW T2, gaussian1d R=8, ours with the grappa data step, penalty x10: PSNR (mean ± std): 24.24 ± 1.41;SSIM (mean ± std): 0.683 ± 0.082; data steps 152.0 ms |  lines left empty 58.0 of 280 missing on average; interpolation alone PSNR 16.48 
M4RAW T2, regular1d R=4, PnP-CM (10 solver iterations, no tilt, no combination): PSNR (mean ± std): 21.98 ± 5.04;SSIM (mean ± std): 0.701 ± 0.119; data steps 38.2 ms
generated slices, regular1d R=4, sense step, penalty x1: PSNR 32.34
generated slices, regular1d R=4, sense step, penalty x3: PSNR 29.63
generated slices, regular1d R=4, sense step, penalty x10: PSNR 26.81
M4RAW T2, regular1d R=4, ours with the sense data step, penalty x1: PSNR (mean ± std): 22.87 ± 4.17;SSIM (mean ± std): 0.710 ± 0.104; data steps 37.3 ms | MRISENSE R=4: systems of size 4, 25600 per slice; share of the operator outside the alias groups 9.5e-08  
M4RAW T2, regular1d R=8, PnP-CM (10 solver iterations, no tilt, no combination): PSNR (mean ± std): 19.61 ± 3.90;SSIM (mean ± std): 0.648 ± 0.107; data steps 28.6 ms
generated slices, regular1d R=8, sense step, penalty x1: PSNR 24.33
generated slices, regular1d R=8, sense step, penalty x3: PSNR 23.33
generated slices, regular1d R=8, sense step, penalty x10: PSNR 22.23
M4RAW T2, regular1d R=8, ours with the sense data step, penalty x1: PSNR (mean ± std): 21.62 ± 2.55;SSIM (mean ± std): 0.668 ± 0.088; data steps 38.6 ms | MRISENSE R=8: systems of size 8, 12800 per slice; share of the operator outside the alias groups 0.0e+00  

[exited with code 0]

# Real MRI, selection and weights on NOISE-MATCHED generated slices (2026-11-27, `mri_noisy.sh`, MRINOISE=1)

Wider penalty sweeps on noise-free generated slices picked settings that failed on real scans at R=8 (interpolation x100: 23.37/0.674; regular x0.3: 18.29/0.612). Fix: complex Gaussian noise added to the simulated k-space at the level read from the outer k-space corners of the 4 calibration subjects (std 0.043 per sample, image max 1). All weights and penalty factors refitted on these 80 slices; 40 test slices once per data step. These replace the earlier real-MRI numbers of our method. PnP-CM: 24.55/0.730 (R=4), 23.46/0.703 (R=8) random lines; 21.98/0.701, 19.61/0.648 regular lines.

noisy generated slices: 80; noise std per k-space sample, mean over calibration slices: 0.0430
generated slices, gaussian1d R=4, cg step, penalty x1: PSNR 28.78
M4RAW T2, gaussian1d R=4, ours with the cg data step, penalty x1: PSNR (mean ± std): 29.26 ± 2.69;SSIM (mean ± std): 0.827 ± 0.074;
generated slices, gaussian1d R=4, exact step, penalty x1: PSNR 28.88
generated slices, gaussian1d R=4, exact step, penalty x3: PSNR 31.70
generated slices, gaussian1d R=4, exact step, penalty x10: PSNR 31.08
generated slices, gaussian1d R=4, exact step, penalty x30: PSNR 30.58
M4RAW T2, gaussian1d R=4, ours with the exact data step, penalty x3: PSNR (mean ± std): 29.55 ± 2.67;SSIM (mean ± std): 0.833 ± 0.068;
generated slices, gaussian1d R=4, grappa step, penalty x3: PSNR 18.81
generated slices, gaussian1d R=4, grappa step, penalty x10: PSNR 26.71
generated slices, gaussian1d R=4, grappa step, penalty x30: PSNR 28.97
generated slices, gaussian1d R=4, grappa step, penalty x100: PSNR 29.01
M4RAW T2, gaussian1d R=4, ours with the grappa data step, penalty x100: PSNR (mean ± std): 26.64 ± 2.33;SSIM (mean ± std): 0.715 ± 0.091;
generated slices, gaussian1d R=8, cg step, penalty x1: PSNR 26.79
M4RAW T2, gaussian1d R=8, ours with the cg data step, penalty x1: PSNR (mean ± std): 27.38 ± 1.93;SSIM (mean ± std): 0.775 ± 0.081;
generated slices, gaussian1d R=8, exact step, penalty x1: PSNR 26.91
generated slices, gaussian1d R=8, exact step, penalty x3: PSNR 29.43
generated slices, gaussian1d R=8, exact step, penalty x10: PSNR 28.90
generated slices, gaussian1d R=8, exact step, penalty x30: PSNR 28.40
M4RAW T2, gaussian1d R=8, ours with the exact data step, penalty x3: PSNR (mean ± std): 27.50 ± 1.87;SSIM (mean ± std): 0.778 ± 0.077;
generated slices, gaussian1d R=8, grappa step, penalty x3: PSNR 13.67
generated slices, gaussian1d R=8, grappa step, penalty x10: PSNR 21.49
generated slices, gaussian1d R=8, grappa step, penalty x30: PSNR 26.16
generated slices, gaussian1d R=8, grappa step, penalty x100: PSNR 26.46
M4RAW T2, gaussian1d R=8, ours with the grappa data step, penalty x100: PSNR (mean ± std): 24.46 ± 1.46;SSIM (mean ± std): 0.658 ± 0.087;
generated slices, regular1d R=4, sense step, penalty x0.3: PSNR 21.36
generated slices, regular1d R=4, sense step, penalty x1: PSNR 27.08
generated slices, regular1d R=4, sense step, penalty x3: PSNR 28.36
generated slices, regular1d R=4, sense step, penalty x10: PSNR 26.62
M4RAW T2, regular1d R=4, ours with the sense data step, penalty x3: PSNR (mean ± std): 26.96 ± 2.52;SSIM (mean ± std): 0.802 ± 0.075;
generated slices, regular1d R=8, sense step, penalty x0.3: PSNR 19.81
generated slices, regular1d R=8, sense step, penalty x1: PSNR 22.85
generated slices, regular1d R=8, sense step, penalty x3: PSNR 23.44
generated slices, regular1d R=8, sense step, penalty x10: PSNR 22.45
M4RAW T2, regular1d R=8, ours with the sense data step, penalty x3: PSNR (mean ± std): 23.88 ± 1.39;SSIM (mean ± std): 0.723 ± 0.069;

[exited with code 0]

# LSUN bedroom, unmasked phase retrieval (2026-11-27, agent run, scripts `bedpr_*.py`, files `*_bed.pt`)

Start stage rebuilt from generated bedroom images only (eigen-images, regression, offset, phase predictor trained on 65k model samples for 8k steps - a
shorter run than for faces). Schedules tuned on generated bedroom images; 58 test images x 3 noise draws, scored as produced (no flip allowance).

| Start | 4 calls | 8 calls | Below 14 dB |
|---|---|---|---|
| Non-iterative | 16.79/0.626 | 16.83/0.602 | 17.8% / 16.1% |
| Training-free iterative | 16.58/0.612 | 16.61/0.588 | 21.3% / 20.7% |
| Predictor inside the fit | 16.85/0.594 | 16.96/0.567 | 20.7% / 20.7% |

DAPS 20.06/0.457 (32.8% below 14 dB), DPS 9.98/0.740, PnP-CM 13.65/0.765, PnP-CM + scalar extrapolation 14.02/0.729.
The start image is the bottleneck: about 16.1 dB on test for all three starts; the bedroom predictor reaches 18.1 dB on held-out model samples (faces 22.9),
512 eigen-images reach 22.3 dB. `unified.py`: `_bed` files read when DSET=bedroom; optional start-stage cache `PRD_W0CACHE`.

# DPS / DAPS on the remaining operators (2026-11-27, `score_base.py`)

celeba: mri4 DPS 27.00/0.249, DAPS 30.04/0.251; mri8 DPS 25.70/0.257, DAPS 28.76/0.267; cdp2 DPS 31.28/0.193, DAPS 26.73/0.318; ct30 DAPS with lr 3e-6: 29.67/0.230.
bedroom: mri4 DPS 24.54/0.330, DAPS 28.47/0.256; mri8 DPS 23.18/0.343, DAPS 26.44/0.291; cdp2 DPS 30.02/0.201, DAPS 26.86/0.302; ct30 DAPS with lr 3e-6: 26.97/0.276; phase_retrieval DPS 9.98/0.740, DAPS 20.06/0.457.
Complete tables: FINAL_TABLES.md.

# One data-step solve per model call (2026-11-30)

### T9 One data-step solve per model call (30 November, `one_solve.py`; CelebA-HQ, each variant with its own schedule tuned on generated images and refitted weights)

| Task | One solve per step | Final configuration |
|---|---|---|
| deblur_gauss | 29.69/0.273 | 29.98/0.253 (7 solves) |
| inpainting | 29.98/0.205 | 30.29/0.207 (7 solves) |
| deblur_nl | 26.25/0.337 | 26.35/0.333 (7 solves) |
| quant | 31.33/0.177 | 31.31/0.182 (7 solves) |
| onebit | 29.56/0.227 | 30.30/0.213 (7 solves) |
| prmask | 28.19/0.276 | 28.57/0.270 (7 solves) |
| blurclip | 23.22/0.428 | 24.67/0.387 (8 passes) |

Blur then quantise with one pass: 26.25/0.369 (final 26.90/0.349). The frequency-weighted refinement (7 solves) buys 0.0 to 0.74 dB; the alternation on the blur tasks buys 0.65 and 1.45 dB.

# Nonlinear CT: certified global per-ray solver (2026-11-30, `CTNL_SOLVER=exact`)

g'' is a quadratic in t = exp(-s), so g' has at most three monotone pieces; the roots on the two increasing pieces are isolated by bisection (50 halvings, float64)
and the better one is returned. 2M random rays: objective within 1e-14 of brute force; two local minima on 19.7% of rays (mu = 1); the old grid + Newton routine was
worse by more than 1e-4 on 0.009% of rays (worst 0.055). Test results identical to the old routine: CelebA-HQ 27.47/0.292 (30 views), 28.73/0.254 (60);
bedroom 24.10/0.380, 25.46/0.319. Time per image 0.27 / 0.33 s with either routine (idle GPU, same session).

# Ablations on the final configurations (2026-12-01)

### T10 Component ablation on the final one-solve configurations (1 December, `ablate_components.py`; CelebA-HQ, 107 images)

Each arm changes one component; schedule kept; combination weights refitted on 128 generated images for the arm.

| Task | Full (ours) | White noise (no tilt) | No combination | Scalar weights (LLE) | 8 bands, no data-fit term |
|---|---|---|---|---|---|
| sr_bicubic | 28.28/0.297 | 27.69/0.306 | 27.47/0.334 | 28.06/0.324 | 28.21/0.306 |
| deblur_gauss | 29.69/0.273 | 29.25/0.258 | 29.01/0.311 | 29.42/0.286 | 29.64/0.281 |
| inpainting | 29.98/0.205 | 29.66/0.204 | 29.29/0.225 | 29.55/0.220 | 29.97/0.208 |
| deblur_nl | 26.25/0.337 | 25.66/0.331 | 26.04/0.373 | 26.01/0.357 | 26.22/0.338 |
| hdr | 26.42/0.268 | 25.51/0.277 | 23.69/0.404 | 26.03/0.283 | 26.24/0.271 |
| quant | 31.33/0.177 | 30.72/0.189 | 29.51/0.214 | 30.84/0.184 | 31.31/0.176 |
| onebit | 29.56/0.227 | 28.43/0.261 | 26.70/0.283 | 27.76/0.278 | 29.45/0.231 |
| gamma | 33.22/0.147 | 32.63/0.156 | 29.39/0.178 | 31.82/0.178 | 33.09/0.149 |
| blurclip | 24.67/0.387 | 23.89/0.399 | 24.32/0.404 | 24.44/0.413 | 24.56/0.390 |
| ct30 | 30.03/0.223 | 28.34/0.290 | 29.47/0.213 | 29.46/0.228 | 29.98/0.228 |
| ct60 | 32.25/0.171 | 31.31/0.199 | 30.69/0.160 | 31.78/0.165 | 32.19/0.175 |
| jpeg | 27.38/0.324 | 26.57/0.335 | 25.41/0.407 | 27.15/0.335 | 27.32/0.334 |
| blurq | 26.90/0.349 | 25.93/0.365 | 25.41/0.400 | 26.34/0.390 | 26.88/0.349 |
| mri4 | 31.42/0.189 | 29.94/0.232 | 30.42/0.180 | 30.66/0.187 | 31.31/0.187 |
| mri8 | 27.89/0.293 | 26.65/0.303 | 27.37/0.289 | 27.42/0.296 | 27.77/0.294 |
| ctnl30 | 27.47/0.292 | 26.20/0.320 | 27.03/0.282 | 26.66/0.295 | 27.42/0.296 |
| ctnl60 | 28.73/0.254 | 27.51/0.289 | 27.68/0.244 | 27.93/0.251 | 28.59/0.253 |
| prmask | 28.19/0.276 | 27.84/0.282 | 27.67/0.298 | 27.59/0.316 | 28.11/0.281 |
| cdp2 | 34.45/0.126 | 33.96/0.126 | 32.57/0.144 | 33.72/0.132 | 34.48/0.122 |
| pr_unmasked_noniter_4 | 23.63/0.377 | 22.82/0.404 | 23.08/0.381 | 23.30/0.377 | 23.63/0.374 |

Gain of the full method (PSNR): over white noise 0.32 to 1.69 dB (all 20 rows); over no combination 0.21 to 3.83 dB (all 20 rows; LPIPS is better WITHOUT the
combination on the CT and MRI-type rows); over scalar weights 0.22 to 1.80 dB (all 20 rows); over bands without the data-fit term -0.03 to 0.18 dB.
**The data-fit term adds at most 0.18 dB; almost all of the combination's gain over scalar weights comes from the frequency bands.**

### T11 Statistical view: per-coordinate posterior mean against the minimiser (1 December, `ablate_pm.py`)

Belief-width factor chosen on generated images (scores of the four candidates, generated images 128:176):
PMSEL hdr: x0.03: 27.01/0.247 | x0.1: 27.37/0.240 | x0.3: 27.67/0.230 | x1: 27.45/0.232 || chosen x0.3
PMSEL quant: x0.03: 31.59/0.187 | x0.1: 31.87/0.177 | x0.3: 31.86/0.176 | x1: 31.38/0.194 || chosen x0.1
PMSEL gamma: x0.03: 32.28/0.169 | x0.1: 32.49/0.152 | x0.3: 32.46/0.146 | x1: 31.93/0.147 || chosen x0.1
PMSEL blurclip: x0.03: 25.80/0.364 | x0.1: 26.15/0.355 | x0.3: 26.39/0.351 | x1: 26.38/0.352 || chosen x0.3
PMSEL ctnl30: x0.03: 27.01/0.327 | x0.1: 27.55/0.305 | x0.3: 27.75/0.295 | x1: 27.82/0.287 || chosen x1
PMSEL ctnl60: x0.03: 28.45/0.281 | x0.1: 28.80/0.256 | x0.3: 28.84/0.252 | x1: 28.84/0.248 || chosen x1

| Task | Minimiser / nearest point | Posterior mean | Final method uses |
|---|---|---|---|
| hdr | 26.42/0.268 | 25.61/0.292 (width x0.3) | minimiser |
| quant | 31.33/0.177 | 31.12/0.202 (width x0.1) | minimiser |
| gamma | 33.22/0.147 | 33.12/0.151 (width x0.1) | minimiser |
| blurclip | 24.67/0.387 | 24.64/0.388 (width x0.3) | minimiser |
| ctnl30 | 27.47/0.292 | 27.41/0.295 (width x1) | minimiser |
| ctnl60 | 28.73/0.254 | 28.68/0.257 (width x1) | minimiser |
| onebit | 27.61/0.296 | 29.56/0.227 | posterior mean |
| jpeg | 27.01/0.332 | 27.38/0.324 | posterior mean |
| blurq | 26.62/0.351 | 26.90/0.349 | posterior mean |

The posterior mean helps where the measurement is coarse (one-bit +1.95 dB, JPEG +0.37, blur then quantise +0.28) and does not help where the minimiser is
already informative (HDR -0.81, quantisation -0.21, tone curve -0.10, blur then clip, nonlinear CT within 0.06 dB). The final method's choices agree with this on
all nine tasks. Not covered: magnitude measurements (no posterior-mean formula implemented); linear tasks (minimiser = posterior mean).

### T12 Data-step ablation on the final configurations (1 December, `ablate_grad.py`; CelebA-HQ, 107 images)

Our structured step replaced by PnP-CM's gradient solver on the true operator, inside our pipeline (same schedule, tilt, 4 calls; band combination refitted).
Learning rate (0.005, 0.02, 0.05, 0.15) and iterations (100, 400) chosen on 24 generated images; nonlinear CT also chooses the penalty scale. This replaces T6.

| Task | Structured step (ours) | Gradient solver, tuned | Chosen setting | Gradient-solver time per image (shared GPUs) | Ours, idle GPU |
|---|---|---|---|---|---|
| hdr | 26.42/0.268 | 26.89/0.257 | lr 0.02, 400 it | 1.36 s | 0.19 s |
| quant | 31.33/0.177 | 30.48/0.213 | lr 0.005, 400 it | 1.58 s | 0.18 s |
| onebit | 29.56/0.227 | 27.93/0.310 | lr 0.05, 400 it | 1.26 s | 0.18 s |
| gamma | 33.22/0.147 | 32.99/0.147 | lr 0.005, 400 it | 2.47 s | 0.20 s |
| blurclip | 24.67/0.387 | 24.69/0.390 | lr 0.02, 400 it | 2.40 s | 0.20 s |
| blurq | 26.90/0.349 | 26.59/0.355 | lr 0.005, 400 it | 2.32 s | 0.20 s |
| jpeg | 27.38/0.324 | 25.58/0.407 | lr 0.05, 400 it | 12.74 s | 0.20 s |
| deblur_nl | 26.25/0.337 | 26.23/0.337 | lr 0.05, 400 it | 22.89 s | 0.20 s |
| ctnl30 | 27.47/0.292 | 25.40/0.363 | lr 0.05, 400 it, penalty x1 | 3.01 s | 0.24 s |
| cdp2 | 34.45/0.126 | 32.75/0.178 | lr 0.05, 400 it | 3.80 s | 0.20 s |

Sensitivity of the gradient solver on generated images:
GRADSEL hdr: worst 17.27, best 24.04 dB over 8 settings || chosen lr 0.02, 400 iterations
GRADSEL quant: worst 26.63, best 27.61 dB over 8 settings || chosen lr 0.005, 400 iterations
GRADSEL onebit: worst 13.63, best 20.92 dB over 8 settings || chosen lr 0.05, 400 iterations
GRADSEL gamma: worst 26.17, best 29.81 dB over 8 settings || chosen lr 0.005, 400 iterations
GRADSEL blurclip: worst 20.16, best 26.42 dB over 8 settings || chosen lr 0.02, 400 iterations
GRADSEL blurq: worst 24.13, best 26.20 dB over 8 settings || chosen lr 0.005, 400 iterations
GRADSEL jpeg: worst 22.97, best 25.74 dB over 8 settings || chosen lr 0.05, 400 iterations
GRADSEL deblur_nl: worst 24.90, best 25.60 dB over 8 settings || chosen lr 0.05, 400 iterations
GRADSEL ctnl30: worst 17.05, best 25.14 dB over 16 settings || chosen lr 0.05, 400 iterations, penalty x1
GRADSEL cdp2: worst 22.16, best 22.62 dB over 8 settings || chosen lr 0.05, 400 iterations

Structured minus gradient solver (PSNR): HDR -0.47, quantisation +0.85, one-bit +1.63, tone curve +0.23, blur then clip -0.02, blur then quantise +0.31, JPEG +1.80,
nonlinear deblur +0.02, nonlinear CT +2.07, coded diffraction +1.70; mean +0.81 dB; within 0.05 dB on two tasks; the gradient solver is better on HDR.
The gradient solver always chose 400 iterations and is 7 to 114 times slower (its times on shared GPUs, ours on an idle GPU).

# Posterior mean with the belief width measured on generated images: HDR, quantisation, tone curve (2026-12-01, `pm_cal.py`)

Exact truncated-Gaussian posterior mean (HDR, quantisation) or quadrature (tone curve); width = measured rms error of the anchor per step x factor; HDR also per saturated / unsaturated class.

PMCAL hdr: rms error of the anchor per step 0.148 0.214 0.184 0.165 | HDR saturated / unsaturated pixels 0.210/0.064 0.170/0.243 0.169/0.194 0.136/0.185
PMCAL quant: rms error of the anchor per step 0.123 0.151 0.132 0.114
PMCAL gamma: rms error of the anchor per step 0.159 0.179 0.178 0.167
PMCSEL hdr: minimiser 28.30/0.208 | global x0.35: 27.18/0.234 | global x0.5: 27.65/0.215 | global x0.7: 27.82/0.223 | global x1: 27.91/0.221 | global x1.4: 27.68/0.230 | per class x0.35: 27.35/0.226 | per class x0.5: 27.78/0.217 | per class x0.7: 27.93/0.222 | per class x1: 27.94/0.221 | per class x1.4: 27.72/0.229 || best posterior mean: per class x1
PMCSEL quant: minimiser 32.34/0.149 | global x0.35: 31.57/0.188 | global x0.5: 31.59/0.191 | global x0.7: 31.62/0.188 | global x1: 31.70/0.183 | global x1.4: 31.44/0.190 || best posterior mean: global x1
PMCSEL gamma: minimiser 32.59/0.145 | global x0.35: 31.89/0.179 | global x0.5: 32.10/0.168 | global x0.7: 32.32/0.149 | global x1: 32.05/0.154 | global x1.4: 31.22/0.192 || best posterior mean: global x0.7
| Task | Minimiser (final method) | Posterior mean, width from generated images | Variant |
|---|---|---|---|
| hdr | 26.42/0.268 | 25.83/0.282 | per class x1 |
| quant | 31.33/0.177 | 30.87/0.213 | global x1 |
| gamma | 33.22/0.147 | 32.98/0.145 | global x0.7 |

[exited with code 0]

Still below the minimiser on all three, on generated images as well as on the test set; the best factor is about 1, so the width was not the problem.

### T13 Posterior mean with uncertainty taken from generated images, pointwise tasks (1 December, `pm_cal.py`, `pm_tab.py`)

(a) Gaussian belief with the width MEASURED on generated images (exact truncated-Gaussian posterior mean for HDR and quantisation):
PMCAL hdr: rms error of the anchor per step 0.148 0.214 0.184 0.165 | HDR saturated / unsaturated pixels 0.210/0.064 0.170/0.243 0.169/0.194 0.136/0.185
PMCAL quant: rms error of the anchor per step 0.123 0.151 0.132 0.114
PMCAL gamma: rms error of the anchor per step 0.159 0.179 0.178 0.167
| Task | Minimiser (final method) | Posterior mean, width from generated images | Variant |
|---|---|---|---|
| hdr | 26.42/0.268 | 25.83/0.282 | per class x1 |
| quant | 31.33/0.177 | 30.87/0.213 | global x1 |
| gamma | 33.22/0.147 | 32.98/0.145 | global x0.7 |
On generated images the minimiser is also ahead (HDR 28.30 vs 27.94, quantisation 32.34 vs 31.70, tone curve 32.59 vs 32.32); best width factor about 1.

(b) EMPIRICAL posterior mean, no Gaussian assumption: E[x | anchor value, measured value] tabulated per step on generated images (96 x 64 bins, built step by step):
PTSEL hdr on generated images: final method 28.30/0.208 | empirical posterior mean 28.75/0.204
PTSEL quant on generated images: final method 32.34/0.149 | empirical posterior mean 32.15/0.161
PTSEL gamma on generated images: final method 32.59/0.145 | empirical posterior mean 32.67/0.143
PTSEL onebit on generated images: final method 29.81/0.211 | empirical posterior mean 28.68/0.275
| Task | Final method | Empirical posterior mean (table from generated images) |
|---|---|---|
| hdr | 26.42/0.268 (minimiser) | 26.91/0.263 |
| quant | 31.33/0.177 (minimiser) | 31.22/0.197 |
| gamma | 33.22/0.147 (minimiser) | 33.24/0.149 |
| onebit | 29.56/0.227 (Gaussian posterior mean) | 28.35/0.291 |

Reading: with a Gaussian belief the posterior mean loses on HDR, quantisation and tone curve even at the measured width; the empirical table wins on HDR (+0.49 dB, predicted
by the generated images), ties on tone curve, loses slightly on quantisation and clearly on one-bit. The main tables are unchanged (decision pending for HDR).

### T14 Which belief width makes the posterior mean work? (1 December, `pm_onebit_st.py`, `pm_onebit_rule.py`)

One-bit with the MEASURED s_t (rms error of the anchor per step) against the fixed fractions of the noise level used by the method:
OBST measured s_t per step: 0.469 0.363 0.275 0.191 | widths used by the final method (fraction x noise level): 0.694 0.175 0.050 0.051
OBST generated images: final method 29.81/0.211 | measured s_t x0.5: 28.32/0.268 | x0.7: 28.90/0.249 | x1: 28.97/0.261 | x1.4: 28.49/0.288 | x2: 27.81/0.317 || best x1
OBST TEST one-bit, measured s_t x1: 28.75/0.273 | final method (fixed fractions) 29.56/0.227

[exited with code 0]

The one-bit rule (truncated-Gaussian posterior mean, width = (1.0, 0.5, 0.3, 0.2) x noise level of the step, x overall factor chosen on generated images) on the other pointwise tasks:
ORSEL hdr on generated images: minimiser 28.30/0.208 | one-bit rule x0.5: 26.09/0.298 | x1: 25.64/0.321 | x2: 25.60/0.320 || best x0.5
ORSEL quant on generated images: minimiser 32.34/0.149 | one-bit rule x0.5: 31.49/0.184 | x1: 31.69/0.177 | x2: 31.62/0.182 || best x1
ORSEL gamma on generated images: minimiser 32.59/0.145 | one-bit rule x0.5: 31.83/0.176 | x1: 31.86/0.159 | x2: 32.02/0.149 || best x2
| Task | Minimiser (final method) | One-bit rule (fractions of the noise level) | Factor |
|---|---|---|---|
| hdr | 26.42/0.268 | 24.18/0.361 | x0.5 |
| quant | 31.33/0.177 | 30.83/0.206 | x1 |
| gamma | 33.22/0.147 | 32.46/0.151 | x2 |

[exited with code 0]

Summary (test PSNR): HDR - minimiser 26.42, measured s_t 25.83, one-bit rule 24.18, empirical table 26.91. Quantisation - 31.33, 30.87, 30.83, 31.22.
Tone curve - 33.22, 32.98, 32.46, 33.24. One-bit - nearest point 27.61, measured s_t 28.75, fixed fractions 29.56, empirical table 28.35.
A Gaussian posterior mean does not help HDR, quantisation or tone curve under any of the three width rules; on one-bit it helps under both, most with the fixed fractions.

# Unmasked phase retrieval: start quality, and randomised starts judged by the model (2026-12-04)

Diagnosis from the stored CelebA-HQ test runs: start image -> output: predictor in the fit 22.65 -> 24.59 (4 calls), 22.59 -> 25.59 (8 calls); non-iterative 20.89 -> 23.65.
Correlation of output PSNR with start PSNR 0.96-0.99; best-start third reaches 28.8 dB at 8 calls, worst third 21.6; flipped output never closer to the truth.

Randomised starts judged by the model (`PRD_CMSEL=M`, `PRD_CMSEL_SIG`): M noisy copies of the start, one model call each, keep the output with the smallest magnitude misfit.
Non-iterative start, 48 held-out generated images, no combination:
no selection (4 calls) 24.60 | M=8, noise 0.3 (12 calls) 24.53 | M=8, noise 0.5 (12 calls) 24.48 | M=32, noise 0.5 (36 calls) 24.50.
Candidates: start 22.15 dB; chosen 22.6-22.8; best candidate 22.7-22.8; worst 22.4-22.7. The model's outputs from different noise draws differ by about 0.1-0.3 dB:
there is no diversity to select from. Not supported.
Literature note: DPS / DAPS report phase retrieval as the best of 4 runs chosen with the ground truth (SITCOM arXiv 2410.04479; PC-DAPS arXiv 2610.31592); our DAPS number (26.70) is a single run.

# Unmasked phase retrieval: is the Fourier phase smooth or predictable? restricted phase sets (2026-12-05)

512 generated faces, grey, padded 256 -> 384, centred FFT. Per radial band: share of energy | agreement of the phase across images | agreement of NEIGHBOURING phases | closeness to 0-or-pi:
0-2: 72.9% | 0.96 | 0.41 | 0.96;  2-4: 11.3% | 0.52 | 0.12 | 0.72;  4-8: 8.5% | 0.49 | 0.18 | 0.70;  8-16: 3.9% | 0.34 | 0.23 | 0.67;  16-32: 1.9% | 0.26 | 0.28 | 0.66;
32-64: 0.9% | 0.20 | 0.31 | 0.65;  64-128: 0.5% | 0.15 | 0.33 | 0.64;  128-192: 0.2% | 0.14 | 0.31 | 0.63.  White noise on the same support: neighbour agreement 0.33.
=> No phase smoothness beyond what the support constraint already implies; the phase is PREDICTABLE across aligned faces only at the lowest frequencies.

Quick tests, non-iterative start, 48 held-out generated images, 4 calls, no combination (baseline 24.60 dB):
coarse-to-fine magnitude fitting (PRD_BAND=1) 24.95; first noise 1.5: 24.34; noise 3.0, 0.7: 23.71; that + coarse-to-fine 24.55; data step 10x tighter 23.49; 10x looser 23.10.
Phase confined to an arc around the predictor's phase inside a low-frequency disc (PRD_ARC, closed form per coefficient): +-0.5 rad r32: 23.93; +-1.0: 24.31; +-1.5: 24.49;
+-0.5 widening x1.6 per step: 24.37; r16 +-0.5: 24.39; r16 +-1.0: 24.53.  All below the unrestricted 24.60: the model's own phases are better than the predictor's.

# Phase retrieval: literature scan of usable mathematics / physics, with checks on our data (2026-12-05)

Checks on 256-512 generated faces (grey, padded to 384): oversampling 1.5x per dimension, 2.25x in total (autocorrelation would need 511 samples per dimension: it is aliased);
triplet (closure) phase phi(h)+phi(k)-phi(h+k): mean cosine 0.09 (offsets <= 4 cycles) falling to 0.00 (magnitude-weighted 0.31 -> about 0.1): no usable triplet relation;
Sayre / tangent relation phase(F[x]) vs phase(F[x^2]): mean cosine 0.86-0.92 at all radii, but it holds for any non-negative image.
Tangent-formula phase update inside the data step (PRD_SAYRE, 48 generated images, baseline 24.60): weight 0.2 -> 22.07, 0.5 -> 17.50, 1.0 -> 13.59 dB. Not supported.
Sources: OSS arXiv 1211.4519; GPS arXiv 1803.05610; holographic phase retrieval arXiv 1901.06453, 1902.02492; Bendory-Beinert-Eldar survey arXiv 1705.09590; overview arXiv 1510.07713;
Marchesini benchmark arXiv physics/0603201; Hilbert-transform (minimum-phase) retrieval, Shenoy-Mulleti-Seelamantula IEEE TSP 2018; direct methods (Sayre 1952; Karle-Hauptman tangent formula);
bispectrum arXiv 1812.05152.

# Unmasked phase retrieval: classical start-stage loops after the predictor (2026-12-05, `classic_loop`, PRD_CLASSIC)

48 held-out generated images, 4 calls, no combination. Start image PSNR -> after 4 model calls (images below 20 dB):
predictor only 22.15 -> 24.60 (0) | + 80 magnitude + total-variation passes (our iterative starts) 24.10 -> 25.78 (0) | + 50 plain alternating passes 21.65 -> 26.35 (0) |
+ 200 plain 21.53 -> 26.54 (0) | + 500 plain 21.40 -> 26.51 | + 1000 plain 21.33 -> 26.46 | + 200 plain noise-aware 21.88 -> 26.47 |
+ 200 feedback (HIO, hard magnitudes) 17.07 -> 19.23 (28) | + 200 feedback noise-aware 21.67 -> 26.32 | 20 feedback : 1 plain, hard 20.00 -> 24.46 (4); noise-aware 21.67 -> 26.32 |
+ 200 feedback + smoothing outside the support (OSS), hard 20.37 -> 25.18 (5); noise-aware 21.76 -> 26.35 | + 200 plain then coarse-to-fine data step 21.53 -> 25.44 |
+ 200 plain + 80 TV passes 24.43 -> 26.22 | mean image + 500 plain passes, no predictor 14.88 -> 15.81 (45) | mean image + 500 feedback noise-aware 14.93 -> 15.77 (45).
Reading: plain alternating passes after the predictor give +1.9 dB over the predictor alone and +0.8 dB over our TV-based loop, although they LOWER the start image's PSNR;
feedback and outside-support smoothing add nothing over plain passes; without the predictor the classical loops fail.

# LSUN bedroom, unmasked phase retrieval: plain alternating passes after the predictor (2026-12-05), 48 generated bedroom images, 4 calls, no combination
start image -> after 4 calls (below 14 dB): predictor only, bedroom-tuned schedule 16.59 -> 17.44 (10) | + 200 plain passes 16.23 -> 18.72 (8) | lower-noise schedule: predictor only 17.12 (10),
+ 50 passes 17.74 (12), + 200 passes 17.90 (12), + 1000 passes 17.91 (11), + 200 feedback noise-aware 17.85 (10) | intermediate schedule + 200 passes 18.34 (8).

# Unmasked phase retrieval, coarse-to-fine data step, full protocol (2026-12-05, `pr_band.py`)

| Version | Coarse-to-fine: generated images | Coarse-to-fine: test (one noise draw) | Current method: test (one noise draw) |
|---|---|---|---|
| non-iterative start, 4 calls | 26.44/0.381 | 24.91/0.411 | 23.65 |
| non-iterative start, 8 calls | 26.93/0.367 | 25.48/0.401 | about 25.0 (3 draws) |
| predictor in the fit, 4 calls | 26.40/0.380 | 25.29/0.390 | 24.59 |
| predictor in the fit, 8 calls | 27.02/0.358 | 25.95/0.371 | 25.59 |

Current method, same single noise draw, PSNR/LPIPS: non-iterative 4 calls 23.65/0.377; predictor in the fit 24.59/0.362 (4 calls), 25.59/0.317 (8 calls). Coarse-to-fine raises PSNR by 0.4-1.3 dB and worsens LPIPS by 0.03-0.05.

# Unmasked phase retrieval with the plain-passes start, full protocol (2026-12-05, `pr_er.py`, `pr_er_bed.py`)

CelebA-HQ:
| Version | Generated images (48) | Test (107, one noise draw) | Previous test result (one draw) | Test time per image |
|---|---|---|---|---|
| predictor + 200 plain passes, 4 calls | 26.84/0.307 | 25.54/0.335 | 23.65 (predictor only) | 1.66 s (shared GPU) |
| predictor + 200 plain passes, 8 calls | 27.80/0.276 | 26.63/0.299 | about 25.0 (predictor only, 3 draws) | 1.55 s (shared GPU) |
| predictor in the fit + 200 plain passes, 4 calls | 25.86/0.353 | 24.39/0.368 | 24.59 (with the TV loop) | 9.37 s (shared GPU) |
| predictor in the fit + 200 plain passes, 8 calls | 26.80/0.299 | 25.48/0.321 | 25.59 (with the TV loop) | 8.46 s (shared GPU) |

LSUN bedroom:
| Version | Generated bedroom images (48) | Test (58, one noise draw) | Previous test result |
|---|---|---|---|
| predictor + 200 plain passes, 4 calls | 18.28/0.566 | 17.44/0.599 | 16.79 (predictor only, 3 draws) |
| predictor + 200 plain passes, 8 calls | 18.38/0.537 | 17.56/0.573 | 16.83 |
| predictor in the fit + 200 plain passes, 4 calls | 17.90/0.579 | 16.60/0.619 | 16.85 (with the TV loop) |

Repeating the 4-call schedule (faces, predictor in the fit, TV loop; test, one draw): once 24.57/0.363; twice 25.13/0.329; + 4 low-noise steps 25.17/0.323; smooth 8-call schedule 25.59/0.317.

# Unmasked phase retrieval without a trained network; averaging runs; posterior mean for magnitudes (2026-12-05), 48 generated faces, 4 calls, no combination

Network-free starts: mean image + 200 plain passes with 16 model calls 16.91, with 32 calls 17.11 (35-39 of 48 below 20 dB) | regression + ONE eigen-image fit + 200 plain passes 21.56 |
regression + 16 fits + TV loop (earlier network-free start) 24.39 | regression + 16 fits + 200 plain passes 24.26 (32 of 48 images). Predictor + 200 plain passes: 26.55.
Averaging runs with different noise: network-free start, one run 24.26, mean of 2 / 4 / 8 runs 24.75 / 24.83 / 24.97 (run-to-run spread 0.55 dB: the fits use random restarts);
predictor start, one run 26.55, mean of 2 / 4 / 8 runs 26.72 / 26.83 / 26.87 (spread 0.06 dB).
Posterior mean for the magnitude step (PRD_PM; von Mises on the circle: magnitude a I1(k)/I0(k), k = 2a|p|/s^2, s = factor x noise level / 2): predictor + plain passes: current step 26.54;
factor 0.25: 24.72; 0.5: 24.01; 1: 23.37; 2: 23.13; 4: 22.53.  Predictor only: 24.60 -> 23.17 / 22.72 / 22.62 / 22.15.  Not supported.

# Unmasked phase retrieval: statistics of phase given magnitudes, closed-form statistical start and phase fusion (2026-12-05, `pr_phase_stat.py`, PRD_INIT=stat, PRD_STAT)

Phase agreement on 336 generated faces, regression-given-magnitudes | unconditional, by band (cycles per frame): 0-2: 0.97 | 0.96; 2-4: 0.73 | 0.51; 4-8: 0.65 | 0.48;
8-16: 0.50 | 0.34; 16-32: 0.36 | 0.26; 32-64: 0.21 | 0.20; 64-192: 0.13 | 0.14.  Regression image itself: 16.7 dB.
48 held-out generated faces, no trained network: regression image only, 4 calls 18.08 | + 200 plain passes 19.86 (25 of 48 below 20 dB); 8 calls 20.27 |
+ von Mises phase fusion (statistical phase with measured per-frequency concentration x current image's phase), weight 0.3 / 1 / 3 / 10: 19.82 / 19.70 / 19.42 / 18.82;
halving per step 19.76 (w=1), 19.61 (w=3); wider / narrower belief in the current image 19.30 / 19.83; 8 calls with fusion 19.82.
Predictor start + plain passes (26.55) + fusion 0.3 / 1: 26.13 / 25.61.  Fusion is not supported: it lowers the result monotonically with its weight.

# Unmasked phase retrieval: statistical circular intervals and image-space coarse-to-fine search (2026-12-05; `pr_phase_arcs.py`, PRD_IVL, `pr_pyramid.py`)

Interval constraint (phase clipped into the measured arc around the statistical phase where the arc is narrower than a limit), 48 generated faces, 4 calls.
Tag = start (s closed-form statistical, r regression + 16 fits, n predictor) + coverage + limit in degrees; b = also in every data step:
IV s0: start 17.35 | result 19.86 | below 20 dB 25 of 48
IV s80_60: start 16.88 | result 19.14 | below 20 dB 30 of 48
IV s80_90: start 16.82 | result 19.05 | below 20 dB 32 of 48
IV s80_130: start 16.84 | result 19.04 | below 20 dB 31 of 48
IV s90_60: start 17.16 | result 19.59 | below 20 dB 26 of 48
IV s90_90: start 17.09 | result 19.47 | below 20 dB 27 of 48
IV s90_130: start 17.05 | result 19.41 | below 20 dB 27 of 48
IV s95_90: start 17.28 | result 19.76 | below 20 dB 25 of 48
IV s99_130: start 17.35 | result 19.86 | below 20 dB 25 of 48
IV s80_90b: start 16.82 | result 18.74 | below 20 dB 33 of 48
IV s90_90b: start 17.09 | result 19.36 | below 20 dB 27 of 48
IV r0: start 20.12 | result 24.30 | below 20 dB 3 of 48
IV r80_90: start 17.92 | result 21.03 | below 20 dB 20 of 48
IV r90_90: start 18.88 | result 22.53 | below 20 dB 12 of 48
IV r95_90: start 19.73 | result 23.74 | below 20 dB 6 of 48
IV n90_90: start 19.73 | result 23.26 | below 20 dB 10 of 48
IV n99_130: start 21.49 | result 26.48 | below 20 dB 0 of 48

Image-space pyramid from random starts (start image quality, flip resolved by the truth):
PYR K=4096 T=8 N0=16 IT0=800 up=erx100: start image, flip by truth 15.60 dB (below 18 dB: 43 of 48; above 22: 0) | flip by mean face 14.77 dB | 1.74 s per image
PYR K=1024 T=8 N0=16 IT0=400 up=hiox100: start image, flip by truth 16.78 dB (below 18 dB: 32 of 48; above 22: 0) | flip by mean face 16.07 dB | 0.78 s per image
PYR K=1024 T=8 N0=32 IT0=400 up=erx100: start image, flip by truth 16.44 dB (below 18 dB: 38 of 48; above 22: 0) | flip by mean face 15.77 dB | 1.06 s per image
PYR K=1024 T=8 N0=8 IT0=400 up=erx100: start image, flip by truth 14.64 dB (below 18 dB: 47 of 48; above 22: 0) | flip by mean face 13.83 dB | 0.63 s per image
PYR K=256 T=8 N0=64 IT0=1000 up=erx100: start image, flip by truth 16.97 dB (below 18 dB: 33 of 48; above 22: 0) | flip by mean face 16.20 dB | 2.27 s per image
PYR K=1024 T=8 N0=16 IT0=400 up=erx100: start image, flip by truth 15.61 dB (below 18 dB: 44 of 48; above 22: 0) | flip by mean face 14.60 dB | 0.67 s per image
Not supported: intervals lower the result monotonically with tightness; the pyramid reaches 15-17 dB.

# Unmasked phase retrieval: phase search inside the data step (2026-12-05, PRD_INNER), 48 generated faces, 4 calls

Data step solved over the phase too: K exact passes z <- (crop F^-1[a phase(F P z)] + rho v)/(1+rho), phase from the current iterate (K=1 is the usual step).
Predictor + 200 plain passes (one pass: 26.55): K=3 26.67 | K=10 26.73 | K=30 26.74 | K=10 weaker tie to v (x0.3) 26.42 | K=30 x0.3 26.40 | K=30 x0.1 24.77 | K=30 x3 25.98 | K=10 over-relaxed 26.51.
Predictor only (one pass: 24.60): K=10 25.19 | K=30 25.20 | K=30 x0.3 25.73 | K=100 x0.1 24.65.
Closed-form statistical start + plain passes (one pass: 19.86): K=10 19.94 | K=30 19.94 | K=30 x0.3 19.87 | over-relaxed 19.83 | K=100 x0.1 19.24.

# Unmasked phase retrieval, network-free fitted start: schedules, 8 calls, selection among restarts (2026-12-05, `pr_nonet.sh`), 48 generated faces

NN fitted start, high-noise schedule (as before), 4 calls: 24.39 dB (n=48; below 20 dB: 2)
NN fitted start, middle schedule, 4 calls: 24.17 dB (n=48; below 20 dB: 3)
NN fitted start, low-noise schedule, 4 calls: 24.29 dB (n=48; below 20 dB: 4)
NN fitted start, low-noise schedule, plain passes in place of the smoothing loop, 4 calls: 23.87 dB (n=48; below 20 dB: 6)
NN fitted start, high-noise schedule, 8 calls: 23.95 dB (n=48; below 20 dB: 3)
NN fitted start, low-noise schedule, 8 calls: 24.46 dB (n=48; below 20 dB: 5)
NN fitted start, low-noise schedule, plain passes, 8 calls: 23.80 dB (n=48; below 20 dB: 7)
NN selection, high-noise schedule (n=48): one run 24.44 | best magnitude fit of 2 runs 24.68 (below 20 dB: 1) | average of 2 24.87 | best of 2 by the truth 24.78 | best magnitude fit of 4 runs 24.72 (below 20 dB: 2) | average of 4 24.95 | best of 4 by the truth 24.90
NN selection, low-noise schedule (n=48): one run 24.35 | best magnitude fit of 2 runs 24.65 (below 20 dB: 4) | average of 2 24.82 | best of 2 by the truth 24.73 | best magnitude fit of 4 runs 24.69 (below 20 dB: 4) | average of 4 24.90 | best of 4 by the truth 24.83

# Unmasked phase retrieval (2026-12-05): longer schedules (`pr_refeed.py`, predictor-in-the-fit start), start diagnostic by frequency, 64x64 eigen-image fit (`pr_pca64.py`)

| Schedule | Generated images (48) | Test images (107, one noise draw) |
|---|---|---|
| 4 calls (table row) | 25.65/0.357 | 24.57/0.363 |
| 8 calls: the 4-call schedule twice | 26.27/0.329 | 25.13/0.329 |
| 8 calls: 4-call schedule, then 4 low-noise refinements | 26.27/0.318 | 25.17/0.323 |
| 8 calls: geometric 1.5 -> 0.03 (table row) | 26.63/0.307 | 25.70/0.317 |
| 12 calls: the 4-call schedule three times | 26.73/0.312 | 25.71/0.310 |
| 16 calls: geometric 1.5 -> 0.03 | 27.45/0.278 | 26.48/0.287 |

Start diagnostic (24 generated faces): fitted start 22.60 dB -> 23.99 after 4 calls; 47% of its error below 16 cycles; phase agreement 8-16 / 16-32 cycles 0.94 / 0.85.
Predictor + plain passes 21.51 -> 26.51; 13% of its error below 16 cycles, 45% above 64; agreement 0.97 / 0.88.  The model repairs high-frequency error, not low/mid-frequency phase error.

64x64 eigen-image model (128k samples, up to 4096 components), fit to the low-frequency magnitudes, 48 generated faces:
P64 f K=2048 R=64: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 f   fitted start 19.78 dB (64px: 21.51; below 18 dB: 7) [0-4: 0.992 | 4-8: 0.945 | 8-16: 0.872 | 16-32: 0.783 | 32-192: 0.625] | + plain passes 19.13 dB [0-4: 0.992 | 4-8: 0.949 | 8-16: 0.886 | 16-32: 0.794 | 32-192: 0.537] | 5.7 s per image
P64 h K=4096 R=64: truth projected on the components 24.92 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.985 | 32-192: 0.812]
P64 h   fitted start 20.66 dB (64px: 22.52; below 18 dB: 3) [0-4: 0.997 | 4-8: 0.975 | 8-16: 0.903 | 16-32: 0.800 | 32-192: 0.634] | + plain passes 19.94 dB [0-4: 0.998 | 4-8: 0.980 | 8-16: 0.919 | 16-32: 0.819 | 32-192: 0.547] | 2.3 s per image
P64 i K=2048 R=256: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 i   fitted start 20.01 dB (64px: 21.80; below 18 dB: 10) [0-4: 0.997 | 4-8: 0.948 | 8-16: 0.885 | 16-32: 0.800 | 32-192: 0.645] | + plain passes 19.27 dB [0-4: 0.998 | 4-8: 0.951 | 8-16: 0.892 | 16-32: 0.800 | 32-192: 0.541] | 2.2 s per image
P64 b K=2048 R=128: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 b   fitted start 20.54 dB (64px: 22.48; below 18 dB: 5) [0-4: 0.998 | 4-8: 0.972 | 8-16: 0.909 | 16-32: 0.801 | 32-192: 0.632] | + plain passes 19.84 dB [0-4: 0.998 | 4-8: 0.978 | 8-16: 0.923 | 16-32: 0.817 | 32-192: 0.544] | 2.3 s per image
P64 d K=2048 R=64: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 d   fitted start 20.46 dB (64px: 22.45; below 18 dB: 5) [0-4: 0.998 | 4-8: 0.965 | 8-16: 0.906 | 16-32: 0.804 | 32-192: 0.646] | + plain passes 19.73 dB [0-4: 0.998 | 4-8: 0.971 | 8-16: 0.917 | 16-32: 0.808 | 32-192: 0.543] | 1.3 s per image
P64 a K=2048 R=32: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 a   fitted start 20.49 dB (64px: 22.44; below 18 dB: 4) [0-4: 0.997 | 4-8: 0.972 | 8-16: 0.902 | 16-32: 0.798 | 32-192: 0.633] | + plain passes 19.82 dB [0-4: 0.997 | 4-8: 0.978 | 8-16: 0.919 | 16-32: 0.815 | 32-192: 0.545] | 1.8 s per image
P64 c K=2048 R=128: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 c   fitted start 20.81 dB (64px: 22.87; below 18 dB: 3) [0-4: 0.999 | 4-8: 0.975 | 8-16: 0.910 | 16-32: 0.800 | 32-192: 0.632] | + plain passes 20.11 dB [0-4: 0.999 | 4-8: 0.980 | 8-16: 0.927 | 16-32: 0.817 | 32-192: 0.545] | 7.8 s per image

64x64 eigen-image fit, last two variants (e: prior 1e-2; g: 1024 components, prior 1e-3):
P64 g K=1024 R=64: truth projected on the components 23.78 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.994 | 16-32: 0.963 | 32-192: 0.710]
P64 g   fitted start 20.17 dB (64px: 22.01; below 18 dB: 7) [0-4: 0.997 | 4-8: 0.964 | 8-16: 0.897 | 16-32: 0.803 | 32-192: 0.650] | + plain passes 19.57 dB [0-4: 0.998 | 4-8: 0.970 | 8-16: 0.910 | 16-32: 0.799 | 32-192: 0.539] | 32.7 s per image
P64 e K=2048 R=64: truth projected on the components 24.48 dB [0-4: 1.000 | 4-8: 0.999 | 8-16: 0.996 | 16-32: 0.980 | 32-192: 0.768]
P64 e   fitted start 18.82 dB (64px: 20.17; below 18 dB: 16) [0-4: 0.993 | 4-8: 0.926 | 8-16: 0.856 | 16-32: 0.804 | 32-192: 0.646] | + plain passes 18.53 dB [0-4: 0.994 | 4-8: 0.930 | 8-16: 0.863 | 16-32: 0.765 | 32-192: 0.528] | 41.6 s per image

# Bedroom unmasked phase retrieval with the predictor retrained on 256k generated bedrooms (2026-12-05, `bedpr_more.sh`, `pr_er_bed3.py`; held-out predictor quality 19.49 dB vs 18.1)

| Version | Generated bedroom images (48) | Test (58, one noise draw) | Previous test result |
|---|---|---|---|
| predictor + 200 plain passes, 4 calls | 21.16/0.490 | 19.54/0.538 | 16.79 (predictor only, 3 draws) |
| predictor + 200 plain passes, 8 calls | 21.52/0.444 | 19.77/0.492 | 16.83 |

# Faces phase predictor trained three times longer (2026-12-05, phase_net_v3k8.pt, 48 epochs; held-out 23.32 dB vs 22.90)

48 generated faces, predictor + 200 plain passes, 4 calls, no combination: old predictor 26.54 (start 21.53) | new 27.30 (start 22.04) | new + phase search in the data step (PRD_INNER=10) 27.50.

# Faces unmasked phase retrieval with the longer-trained predictor, full protocol (2026-12-05, `pr_er3.py`)

| Version | Generated images (48) | Test (107, one noise draw) | Previous test result (one draw) | Test time per image |
|---|---|---|---|---|
| longer-trained predictor + 200 plain passes, 4 calls | 27.70/0.288 | 25.66/0.333 | 25.54/0.335 | 1.29 s (shared GPU) |
| the same, 8 calls | 28.37/0.265 | 26.68/0.298 | 26.63/0.299 | 1.61 s (shared GPU) |
| + phase search in the data step (10 passes), 4 calls | 27.91/0.283 | 25.86/0.329 | 25.54/0.335 | 1.29 s (shared GPU) |
| + phase search in the data step, 8 calls | 28.78/0.258 | 27.15/0.286 | 26.63/0.299 | 2.27 s (shared GPU) |

# Unmasked phase retrieval: noise shaped toward the bands where the start's phases are wrong (2026-12-05), generated faces, 4 calls, no combination

Octave-band power gains (low -> high), total power fixed.  Predictor + plain passes (48 images) | fitted start, low-noise schedule (24) | fitted start, high-noise schedule (24):
white 25.59 | 23.59 | 23.54;  tilt 0.5 (current) 26.54 | 23.99 | 24.16;  tilt 1.0 26.61 | 24.01 | 24.17;  tilt -0.5 21.33 | 20.48 | 19.38;
mid bands x4 (1,1,1,4,4,4,1,1) 22.30 | 21.23 | 20.42;  mid x8 (1,1,4,8,8,4,1,1) 21.48 | 20.59 | 19.61;  low x4 (4,4,4,2,1,1,1,1) 24.61 | 22.98 | 22.08;
mid x4 with high bands cut 20.37 | 19.66 | 18.26.  Noise in the low / middle bands destroys correct phases faster than the model repairs wrong ones.

# Unmasked phase retrieval: several model outputs per step combined into one phase estimate (2026-12-05, ENS, PRD_ENSR), 48 generated faces, predictor + plain passes, no combination

Per coefficient: phase = direction of the resultant of K model outputs (= phase of the averaged image), agreement R = |sum c_k| / sum |c_k|, next magnitude step targets a R^gamma.
One output per step: 4 calls 26.54 | 8 calls 26.77 (8 calls from noise 1.0: 26.37).
K=2 every step (8 calls): average only 26.69 | gamma 0.5 / 1 / 2: 26.73 / 26.75 / 26.77.   K=4 every step (16 calls): 26.77 | gamma 0.5 / 1: 26.83 / 26.86.   K=8 (32 calls), gamma 1: 26.92.
K=4 at the first step only (7 calls) 26.58 | with gamma 1 26.59 | K=5 first step (8 calls) 26.59 | K=3 at the first two steps (8 calls) 26.65 | K=5 at the last step (8 calls) 26.58.

# DATA OVERLAP (found 2026-12-05): data_gen512 (generated faces for tuning / scoring) = part 30 of bank64k, the phase predictor's training data.
Generated-face scores of predictor variants are inflated; test-set scores are valid; bedroom is clean.  Fix: predictor retrained without part 30 (phase_net_v4k8.pt, SKIPPARTS=30).

# Look-up start (nearest bank images by low-frequency log-magnitudes, `pr_knn.py`), tuning faces excluded from the bank, 48 generated faces, start image after 200 plain passes

KNN bank 256000 block 32: nearest + 200 plain passes: start 15.28 dB (below 18: 40) | phase agreement 0-4: 0.975 | 4-8: 0.805 | 8-16: 0.689 | 16-32: 0.616 | 32-192: 0.522
KNN bank 256000 block 32: mean of 8 + 200 plain passes: start 16.27 dB (below 18: 33) | phase agreement 0-4: 0.982 | 4-8: 0.864 | 8-16: 0.756 | 16-32: 0.687 | 32-192: 0.542
KNN bank 256000 block 32: mean of 64 + 200 plain passes: start 16.76 dB (below 18: 33) | phase agreement 0-4: 0.986 | 4-8: 0.879 | 8-16: 0.788 | 16-32: 0.716 | 32-192: 0.555
KNN bank 256000 block 32: best of 16 after passes + 200 plain passes: start 17.07 dB (below 18: 31) | phase agreement 0-4: 0.991 | 4-8: 0.897 | 8-16: 0.779 | 16-32: 0.676 | 32-192: 0.545
KNN bank 256000 block 32: best of 64 after passes + 200 plain passes: start 17.64 dB (below 18: 26) | phase agreement 0-4: 0.995 | 4-8: 0.923 | 8-16: 0.784 | 16-32: 0.686 | 32-192: 0.549
KNN time per image (look-up + passes for the first three variants): 0.20 s
(With the tuning faces left in the bank the look-up returns the image itself: 23.09 dB, agreement 0.995 / 0.973 - meaningless.)

Network-free fitted start with the phase search / several outputs per step (24 generated faces): 4 calls 23.99 | 8 calls 24.11 | phase search 4 calls 24.29, 8 calls 24.50 | 2 / 4 / 8 outputs per step with agreement 24.09 / 24.14 / 24.16.

# Unmasked phase retrieval with wavelet sparsity in the passes (2026-12-05, `pr_wavelet.py`), 48 generated faces, start image quality

WAV regression start, plain passes, wavelet threshold 0.0: 17.23 dB (above 20: 7 of 48) | phase agreement 4-8: 0.90 | 8-16: 0.81 | 16-32: 0.75
WAV regression start, plain passes, wavelet threshold 0.05: 17.84 dB (above 20: 10 of 48) | phase agreement 4-8: 0.91 | 8-16: 0.84 | 16-32: 0.80
WAV regression start, plain passes, wavelet threshold 0.15: 17.72 dB (above 20: 11 of 48) | phase agreement 4-8: 0.91 | 8-16: 0.84 | 16-32: 0.77
WAV regression start, plain passes, wavelet threshold 0.4: 16.80 dB (above 20: 2 of 48) | phase agreement 4-8: 0.89 | 8-16: 0.77 | 16-32: 0.69
WAV regression start, feedback passes, wavelet threshold 0.0: 17.30 dB (above 20: 5 of 48) | phase agreement 4-8: 0.89 | 8-16: 0.80 | 16-32: 0.71
WAV regression start, feedback passes, wavelet threshold 0.05: 17.40 dB (above 20: 4 of 48) | phase agreement 4-8: 0.90 | 8-16: 0.81 | 16-32: 0.72
WAV regression start, feedback passes, wavelet threshold 0.15: 17.33 dB (above 20: 6 of 48) | phase agreement 4-8: 0.90 | 8-16: 0.80 | 16-32: 0.72
WAV random start, feedback passes, wavelet threshold 0.0: 13.86 dB (above 20: 0 of 48) | phase agreement 4-8: 0.72 | 8-16: 0.63 | 16-32: 0.60
WAV random start, feedback passes, wavelet threshold 0.05: 14.02 dB (above 20: 0 of 48) | phase agreement 4-8: 0.73 | 8-16: 0.65 | 16-32: 0.63
WAV random start, feedback passes, wavelet threshold 0.15: 14.22 dB (above 20: 0 of 48) | phase agreement 4-8: 0.74 | 8-16: 0.66 | 16-32: 0.62
WAV random start, feedback passes, wavelet threshold 0.4: 13.96 dB (above 20: 0 of 48) | phase agreement 4-8: 0.73 | 8-16: 0.65 | 16-32: 0.61

# Re-scoring on FRESH generated faces (data_genclean, seed 90777, in no bank; `pr_clean.sh`), 48 images, 4 calls, no combination

CLEAN predictor (16 passes) + plain passes: fresh generated faces 26.43 dB (start 21.39; below 20 dB: 1; n=48) | old generated set 26.54
CLEAN same + phase search: fresh generated faces 26.63 dB (start 21.39; below 20 dB: 1; n=48) | old generated set 26.74
CLEAN predictor (48 passes) + plain passes: fresh generated faces 26.49 dB (start 21.48; below 20 dB: 1; n=48) | old generated set 27.30
CLEAN same + phase search: fresh generated faces 26.69 dB (start 21.48; below 20 dB: 1; n=48) | old generated set 27.50
CLEAN fitted start (no network): fresh generated faces 24.61 dB (start 22.97; below 20 dB: 2; n=48) | old generated set 24.39
CLEAN fitted start + phase search, low-noise schedule: fresh generated faces 24.75 dB (start 22.97; below 20 dB: 5; n=48) | old generated set 24.29 (24 images)
KNN bank 256000 block 32: nearest + 200 plain passes: start 15.29 dB (below 18: 39) | phase agreement 0-4: 0.974 | 4-8: 0.830 | 8-16: 0.734 | 16-32: 0.676 | 32-192: 0.563
KNN bank 256000 block 32: mean of 8 + 200 plain passes: start 17.33 dB (below 18: 26) | phase agreement 0-4: 0.987 | 4-8: 0.922 | 8-16: 0.836 | 16-32: 0.744 | 32-192: 0.600
KNN bank 256000 block 32: mean of 64 + 200 plain passes: start 17.46 dB (below 18: 23) | phase agreement 0-4: 0.986 | 4-8: 0.914 | 8-16: 0.855 | 16-32: 0.766 | 32-192: 0.606
KNN bank 256000 block 32: best of 16 after passes + 200 plain passes: start 17.33 dB (below 18: 21) | phase agreement 0-4: 0.986 | 4-8: 0.920 | 8-16: 0.819 | 16-32: 0.715 | 32-192: 0.594
KNN bank 256000 block 32: best of 64 after passes + 200 plain passes: start 17.91 dB (below 18: 16) | phase agreement 0-4: 0.995 | 4-8: 0.932 | 8-16: 0.836 | 16-32: 0.721 | 32-192: 0.598
KNN time per image (look-up + passes for the first three variants): 0.20 s

# Faces unmasked phase retrieval with the predictor retrained WITHOUT the tuning faces (phase_net_v4k8.pt, held-out 22.87 dB), full protocol (2026-12-05, `pr_er4.py`)

| Version | Generated images (48) | Test (107, one noise draw) | Previous test result (one draw) | Test time per image |
|---|---|---|---|---|
| retrained predictor (tuning faces excluded) + 200 plain passes, 4 calls | 25.78/0.339 | 25.52/0.335 | 25.54/0.335 | 1.24 s (shared GPU) |
| the same, 8 calls | 26.62/0.303 | 26.55/0.299 | 26.63/0.299 | 2.24 s (shared GPU) |
| + phase search in the data step (10 passes), 4 calls | 25.96/0.334 | 25.74/0.330 | 25.54/0.335 | 1.34 s (shared GPU) |
| + phase search in the data step, 8 calls | 27.08/0.293 | 27.10/0.285 | 26.63/0.299 | 1.39 s (shared GPU) |

# Unmasked phase retrieval: diverse chains and their combination (2026-12-06, `pr_diverse.sh`), 48 tuning faces, predictor v4k8, 4 calls per chain, phase search, no combination

DV low noise (current schedule), different noise (n=48): one chain 25.71 (first 25.69) | spread 0.05 dB | 2 chains: average 25.85 | best magnitude fit 25.70 | best by truth 25.73 | 4 chains: average 25.95 | best magnitude fit 25.73 | best by truth 25.77
DV higher noise, different noise (n=48): one chain 25.63 (first 25.60) | spread 0.07 dB | 2 chains: average 25.78 | best magnitude fit 25.62 | best by truth 25.66 | 4 chains: average 25.87 | best magnitude fit 25.66 | best by truth 25.71
DV much higher noise, different noise (n=48): one chain 25.06 (first 25.04) | spread 0.08 dB | 2 chains: average 25.21 | best magnitude fit 25.06 | best by truth 25.10 | 4 chains: average 25.30 | best magnitude fit 25.09 | best by truth 25.15
DV higher noise, stronger tie to the model output (n=48): one chain 24.90 (first 24.88) | spread 0.06 dB | 2 chains: average 25.03 | best magnitude fit 24.89 | best by truth 24.93 | 4 chains: average 25.11 | best magnitude fit 24.93 | best by truth 24.97
DV different predictor candidates (best, 2nd, 3rd, 4th) (n=48): one chain 25.62 (first 25.69) | spread 0.22 dB | 2 chains: average 25.76 | best magnitude fit 25.74 | best by truth 25.80 | 4 chains: average 25.80 | best magnitude fit 25.74 | best by truth 25.88
DV current schedule, tie to the model output x2: 25.33 dB (n=48)
DV current schedule, tie x4: 24.91 dB (n=48)
DV much higher noise, tie x4: 22.79 dB (n=48)

# Bedroom unmasked phase retrieval with the phase search in the update (2026-12-06, `pr_er_bed5.py`, predictor v3k8_bed)

| Version | Generated bedroom images (48) | Test (58, one noise draw) | Previous test result |
|---|---|---|---|
| predictor + 200 plain passes, 4 calls | 21.33/0.489 | 19.68/0.538 | 16.79 (predictor only, 3 draws) |
| predictor + 200 plain passes, 8 calls | 22.04/0.428 | 20.15/0.477 | 16.83 |

# Ceiling of the loop for unmasked phase retrieval (2026-12-06), 48 tuning faces, phase search, no combination: start -> result at 4 / 8 calls
True image as the start: 29.91 / 29.72.  True image projected on the 512 eigen-images (start 24.17 dB): 27.48 / 28.09.  Predictor v4k8 + plain passes (start 21.0): 25.69 / 25.91.

# 64x64 eigen-image fit with frequency continuation / balanced losses (2026-12-06; fa amp loss, fl log, fs sqrt, *2 finer radii, *R 128 restarts pruned, ks/kl no continuation, fsk more components)

P64 fsk   fitted start 16.96 dB (64px: 17.73; below 18 dB: 30) [0-4: 0.987 | 4-8: 0.879 | 8-16: 0.742 | 16-32: 0.668 | 32-192: 0.588] | + plain passes 16.85 dB [0-4: 0.989 | 4-8: 0.890 | 8-16: 0.764 | 16-32: 0.696 | 32-192: 0.520] | 115.3 s per image
P64 ks   fitted start 16.51 dB (64px: 17.16; below 18 dB: 36) [0-4: 0.984 | 4-8: 0.860 | 8-16: 0.733 | 16-32: 0.697 | 32-192: 0.598] | + plain passes 16.86 dB [0-4: 0.988 | 4-8: 0.882 | 8-16: 0.759 | 16-32: 0.722 | 32-192: 0.521] | 12.2 s per image
P64 fl   fitted start 13.81 dB (64px: 14.00; below 18 dB: 47) [0-4: 0.961 | 4-8: 0.746 | 8-16: 0.615 | 16-32: 0.530 | 32-192: 0.531] | + plain passes 15.36 dB [0-4: 0.976 | 4-8: 0.819 | 8-16: 0.724 | 16-32: 0.639 | 32-192: 0.506] | 15.7 s per image
P64 fsR   fitted start 16.86 dB (64px: 17.70; below 18 dB: 30) [0-4: 0.979 | 4-8: 0.860 | 8-16: 0.762 | 16-32: 0.665 | 32-192: 0.576] | + plain passes 16.81 dB [0-4: 0.981 | 4-8: 0.869 | 8-16: 0.789 | 16-32: 0.692 | 32-192: 0.511] | 6.0 s per image
P64 fs   fitted start 17.30 dB (64px: 18.18; below 18 dB: 28) [0-4: 0.985 | 4-8: 0.874 | 8-16: 0.785 | 16-32: 0.702 | 32-192: 0.592] | + plain passes 17.17 dB [0-4: 0.987 | 4-8: 0.881 | 8-16: 0.803 | 16-32: 0.731 | 32-192: 0.520] | 19.9 s per image
P64 kl   fitted start 10.68 dB (64px: 10.16; below 18 dB: 48) [0-4: 0.894 | 4-8: 0.539 | 8-16: 0.520 | 16-32: 0.557 | 32-192: 0.529] | + plain passes 13.73 dB [0-4: 0.953 | 4-8: 0.716 | 8-16: 0.660 | 16-32: 0.661 | 32-192: 0.516] | 13.0 s per image
P64 fa   fitted start 18.16 dB (64px: 19.42; below 18 dB: 23) [0-4: 0.985 | 4-8: 0.891 | 8-16: 0.809 | 16-32: 0.755 | 32-192: 0.624] | + plain passes 17.56 dB [0-4: 0.986 | 4-8: 0.892 | 8-16: 0.817 | 16-32: 0.762 | 32-192: 0.534] | 4.9 s per image
P64 flR   fitted start 13.86 dB (64px: 14.08; below 18 dB: 46) [0-4: 0.962 | 4-8: 0.741 | 8-16: 0.581 | 16-32: 0.550 | 32-192: 0.517] | + plain passes 15.29 dB [0-4: 0.975 | 4-8: 0.807 | 8-16: 0.686 | 16-32: 0.634 | 32-192: 0.494] | 21.6 s per image
P64 fs2   fitted start 16.95 dB (64px: 17.76; below 18 dB: 30) [0-4: 0.983 | 4-8: 0.858 | 8-16: 0.780 | 16-32: 0.709 | 32-192: 0.597] | + plain passes 16.82 dB [0-4: 0.985 | 4-8: 0.869 | 8-16: 0.800 | 16-32: 0.732 | 32-192: 0.519] | 190.4 s per image
P64 fl2   fitted start 14.59 dB (64px: 14.91; below 18 dB: 43) [0-4: 0.967 | 4-8: 0.782 | 8-16: 0.644 | 16-32: 0.575 | 32-192: 0.525] | + plain passes 15.92 dB [0-4: 0.978 | 4-8: 0.833 | 8-16: 0.728 | 16-32: 0.666 | 32-192: 0.507] | 15.3 s per image

# Would a better start image help the other tasks? (2026-12-06, `start_ceiling.py`, STARTX=truth diagnostic), 48 tuning faces, final configuration without band combination, 4 calls
PSNR from the usual start -> from the true image as the start (schedules NOT retuned for the new start):
SR 27.96 -> 27.97 | deblur 29.36 -> 29.83 | inpainting 30.04 -> 31.62 | JPEG 25.74 -> 25.34 | NL deblur 26.16 -> 27.79 | HDR 24.55 -> 23.23 | quant 30.30 -> 30.69 |
one-bit 27.35 -> 25.41 | tone 29.52 -> 29.69 | blur+quant 26.27 -> 27.17 | blur+clip 26.30 -> 25.14 | CT60 30.71 -> 30.46 | CT30 29.69 -> 29.45 | nlCT60 27.76 -> 26.96 |
nlCT30 27.44 -> 27.19 | MRI4 30.41 -> 30.40 | MRI8 27.76 -> 28.50 | masked PR 28.38 -> 31.17 | coded diffraction 32.26 -> 32.57.   (Unmasked PR: about 26 -> 29.9.)

# ABLATION: a trained start model for every task (2026-12-06, `start_ablation.py`, `start_train.py`, `start_net.py`; STARTX=net)

One small residual U-Net per task (about 15M parameters), input = image after our first closed-form data step, trained on 8000 model samples (bank part 0), L1 loss, 8 epochs.
'Network alone' = its output on the 107 test faces.  'Trained start + ours' = network output replaces the first data-step image, data step repeated, 4 model calls, band-combination weights refitted, schedule scale chosen on tuning faces; one noise draw.

| Task | Tuning faces, no combination: ours | + trained start (schedule x1 / x0.5 / x0.25) | TEST: network alone | TEST: trained start + ours (full protocol) | schedule used |
|---|---|---|---|---|---|
| sr_bicubic | 27.96 | 23.61 / 24.50 / 23.59 | 28.64/0.294 (input 21.42) | 28.23/0.318 | x0.5 |
| deblur_gauss | 29.36 | 29.38 / 29.41 / 23.45 | 30.26/0.252 (input 18.92) | 30.14/0.229 | x0.5 |
| inpainting | 30.04 | 30.75 / 30.53 / 29.34 | 31.22/0.197 (input 25.93) | 31.24/0.190 | x1 |
| jpeg | 25.74 | 25.06 / 26.05 / 26.73 | 27.87/0.336 (input 23.65) | 27.93/0.318 | x0.25 |
| deblur_nl | 26.16 | 26.93 / 27.19 / 26.56 | 28.18/0.287 (input 21.87) | 27.93/0.291 | x0.5 |
| hdr | 24.55 | 22.93 / 24.49 / 26.02 | 29.26/0.224 (input 20.16) | 28.96/0.221 | x0.25 |
| quant | 30.30 | 30.48 / 30.62 / 28.89 | 32.67/0.180 (input 24.29) | 32.20/0.162 | x0.5 |
| onebit | 27.35 | 24.71 / 27.77 / 21.11 | 28.99/0.272 (input 13.70) | 29.93/0.220 | x0.5 |
| gamma | 29.52 | 29.68 / 28.22 / 25.31 | 35.02/0.130 (input 22.76) | 33.73/0.138 | x1 |
| blurq | 26.27 | 26.80 / 27.74 / 27.36 | 28.19/0.319 (input 21.94) | 28.36/0.315 | x0.5 |
| blurclip | 26.30 | 24.74 / 25.71 / 26.81 | 27.15/0.353 (input 19.33) | 27.35/0.335 | x0.25 |
| ct60 | 30.71 | 30.60 / 29.87 / 28.83 | 32.54/0.198 (input 26.10) | 32.79/0.173 | x1 |
| ct30 | 29.69 | 29.53 / 29.63 / 29.00 | 29.88/0.250 (input 25.33) | 30.79/0.204 | x0.5 |
| ctnl60 | 27.76 | 27.03 / 24.48 / 21.04 | 29.24/0.269 (input 20.66) | 29.10/0.256 | x1 |
| ctnl30 | 27.44 | 27.02 / 26.31 / 23.55 | 27.59/0.309 (input 21.16) | 27.91/0.293 | x1 |
| mri4 | 30.41 | 30.39 / 29.96 / 29.03 | 32.50/0.191 (input 26.45) | 32.21/0.185 | x1 |
| mri8 | 27.76 | 28.24 / 28.29 / 28.15 | 29.20/0.257 (input 25.12) | 29.38/0.269 | x0.5 |
| prmask | 28.38 | 29.27 / 28.77 / 27.98 | 28.13/0.303 (input 23.86) | 28.80/0.258 | x1 |
| cdp2 | 32.26 | 32.46 / 32.33 / 30.54 | 35.34/0.132 (input 24.43) | 35.06/0.132 | x1 |

Ours without any trained model (final tables, test): SR 28.28/0.297 | deblur 29.69/0.273 | inpainting 29.98/0.205 | JPEG 27.38/0.324 | NL deblur 26.25/0.337 | HDR 26.42/0.268 | quant 31.33/0.177 | one-bit 29.56/0.227 | tone 33.22/0.147 | blur+quant 26.90/0.349 | blur+clip 24.67/0.387 | CT60 32.25/0.171 | CT30 30.03/0.223 | nlCT60 28.73/0.254 | nlCT30 27.47/0.292 | MRI4 31.42/0.189 | MRI8 27.89/0.293 | masked PR 28.19/0.276 | cdp 34.45/0.126.

# Faces unmasked phase retrieval with the predictor trained on twice the data (phase_net_v5k8.pt, 504k faces, tuning faces excluded, held-out 23.54 dB), full protocol (2026-12-06, `pr_er5.py`)

| Version | Generated images (48) | Test (107, one noise draw) | Previous test result (one draw) | Test time per image |
|---|---|---|---|---|
| predictor on twice the data + 200 plain passes, 4 calls | 26.39/0.319 | 26.13/0.319 | 25.54/0.335 | 1.43 s (shared GPU) |
| the same, 8 calls | 27.26/0.287 | 27.14/0.287 | 26.63/0.299 | 1.44 s (shared GPU) |
| + phase search in the data step (10 passes), 4 calls | 26.59/0.314 | 26.36/0.315 | 25.54/0.335 | 1.26 s (shared GPU) |
| + phase search in the data step, 8 calls | 27.73/0.277 | 27.66/0.274 | 26.63/0.299 | 1.47 s (shared GPU) |

# How small can the per-task start model be? (2026-12-06, `start_small.py`) network ALONE on the 107 test faces; 4000 training pairs, 12 epochs (23M: 8000 pairs, 8 epochs)

| Task | Ours, no trained model | Linear filter (closed form) | U-Net 0.04M | 0.16M | 0.64M | 2.6M | 10M | 23M (ablation) |
|---|---|---|---|---|---|---|---|---|
| sr_bicubic | 28.28/0.297 | 25.72/0.492 | 25.09/0.518 | 26.01/0.468 | 27.51/0.360 | 28.19/0.313 | 28.42/0.302 | 28.64/0.294 |
| inpainting | 29.98/0.205 | 27.99/0.375 | 26.89/0.430 | 28.35/0.363 | 28.97/0.305 | 30.13/0.221 | 30.78/0.205 | 31.22/0.197 |
| hdr | 26.42/0.268 | 23.17/0.347 | 23.91/0.355 | 25.24/0.331 | 26.06/0.311 | 27.76/0.267 | 28.56/0.244 | 29.26/0.224 |
| blurclip | 24.67/0.387 | 21.53/0.516 | 22.20/0.532 | 23.16/0.512 | 24.17/0.470 | 25.83/0.400 | 26.64/0.368 | 27.15/0.353 |
| ct30 | 30.03/0.223 | 26.51/0.450 | 26.42/0.403 | 27.75/0.353 | 28.53/0.309 | 29.10/0.282 | 29.47/0.260 | 29.88/0.250 |
| mri8 | 27.89/0.293 | 25.60/0.451 | 26.44/0.451 | 26.98/0.419 | 27.82/0.319 | 28.38/0.287 | 28.70/0.270 | 29.20/0.257 |

Forward time per image: 0.04M 3.7 ms | 0.16M 3.9 | 0.64M 4.9 | 2.6M 6.6 | 10M 11.0 | 23M 19.5 ms (shared GPU).

# Unmasked phase retrieval, final configuration, three noise draws (2026-12-06, `pr_final3.py`)

| faces, calls | draw 0 | draw 1 | draw 2 | mean of three draws | time per image |
|---|---|---|---|---|---|
| 4 | 26.36/0.315 | 26.32/0.315 | 26.31/0.315 | 26.33/0.315 | 1.27 s |
| 8 | 27.66/0.274 | 27.67/0.274 | 27.63/0.275 | 27.65/0.275 | 2.29 s |
| bed, calls | draw 0 | draw 1 | draw 2 | mean of three draws | time per image |
|---|---|---|---|---|---|
| 4 | 19.67/0.538 | 19.95/0.533 | 19.91/0.533 | 19.85/0.535 | 0.90 s |
| 8 | 20.15/0.478 | 20.45/0.473 | 20.42/0.472 | 20.34/0.474 | 1.34 s |

# One data-step pass per model call on the last three rows (2026-12-07, `one_pass_blur.py`, `pr_final3.py <set> one`)

| faces ONE PASS, calls | draw 0 | draw 1 | draw 2 | mean of three draws | time per image |
|---|---|---|---|---|---|
| 4 | 26.13/0.319 | 26.10/0.320 | 26.09/0.320 | 26.10/0.320 | 1.88 s |
| 8 | 27.14/0.287 | 27.13/0.288 | 27.12/0.288 | 27.13/0.287 | 2.27 s |
| bed ONE PASS, calls | draw 0 | draw 1 | draw 2 | mean of three draws | time per image |
|---|---|---|---|---|---|
| 4 | 19.54/0.538 | 19.80/0.533 | 19.77/0.533 | 19.70/0.534 | 1.39 s |
| 8 | 19.77/0.491 | 20.03/0.488 | 20.02/0.487 | 19.94/0.489 | 1.05 s |
| Row | One pass per model call | 8 passes (previous table row) |
|---|---|---|
| CelebA-HQ, blur then quantise | 26.20/0.368 | 26.90/0.349 |
| CelebA-HQ, blur then clip | 23.22/0.428 | 24.67/0.387 |
| bedroom, blur then quantise | 23.39/0.436 | 23.90/0.410 |
| bedroom, blur then clip | 21.57/0.475 | 22.60/0.442 |

# Training-free counterparts of the trained start (2026-12-07, `free_predictor.py`; STARTX=cmavg / cmavgonly, ENS), 48 tuning faces, final configurations, no band combination, PSNR/LPIPS

| Task | Ours (4 calls) | CM mean alone, K=4 (4 calls) | K=8, half noise (8) | CM mean as start + ours (8 calls) | same, half noise (8) | average 4 at last step (7) | average 8 at last step (11) | average 2 every step (8) | average 4 every step (16) |
|---|---|---|---|---|---|---|---|---|---|
| sr_bicubic | 27.96/0.322 | 24.12/0.339 | 23.20/0.518 | 24.75/0.323 | 24.88/0.319 | 28.09/0.335 | 28.12/0.341 | 28.15/0.326 | 28.25/0.335 |
| deblur_gauss | 29.36/0.291 | 28.29/0.354 | 29.45/0.263 | 29.42/0.284 | 29.49/0.279 | 29.68/0.289 | 29.74/0.300 | 29.65/0.287 | 29.79/0.289 |
| inpainting | 30.04/0.238 | 28.85/0.334 | 29.64/0.254 | 29.97/0.238 | 30.07/0.234 | 30.07/0.241 | 30.08/0.242 | 30.31/0.243 | 30.44/0.245 |
| jpeg | 25.74/0.429 | 25.69/0.410 | 26.41/0.370 | 25.19/0.438 | 25.32/0.433 | 25.75/0.430 | 25.75/0.430 | 25.94/0.430 | 26.04/0.429 |
| deblur_nl | 26.16/0.366 | 23.97/0.377 | 24.77/0.362 | 26.26/0.360 | 26.29/0.358 | 26.41/0.345 | 26.45/0.345 | 26.37/0.353 | 26.38/0.345 |
| hdr | 24.55/0.388 | 24.43/0.373 | 24.93/0.356 | 24.08/0.380 | 24.34/0.381 | 25.51/0.358 | 25.69/0.353 | 25.70/0.359 | 26.35/0.344 |
| quant | 30.30/0.199 | 31.17/0.178 | 28.95/0.283 | 30.19/0.212 | 30.28/0.205 | 31.64/0.202 | 31.91/0.206 | 31.09/0.199 | 31.43/0.209 |
| onebit | 27.35/0.276 | 20.76/0.370 | 19.45/0.521 | 26.58/0.297 | 25.60/0.342 | 28.55/0.251 | 28.78/0.247 | 29.02/0.242 | 29.67/0.240 |
| gamma | 29.52/0.181 | 29.34/0.274 | 25.91/0.366 | 29.59/0.183 | 29.56/0.182 | 31.16/0.166 | 31.51/0.166 | 30.66/0.169 | 31.34/0.166 |
| blurq | 26.27/0.386 | 25.30/0.473 | 24.26/0.552 | 26.32/0.382 | 26.33/0.383 | 26.47/0.374 | 26.50/0.377 | 26.56/0.379 | 26.68/0.375 |
| blurclip | 26.30/0.341 | 23.74/0.421 | 23.83/0.443 | 25.75/0.350 | 26.20/0.343 | 26.46/0.339 | 26.49/0.347 | 26.58/0.344 | 26.68/0.346 |
| ct60 | 30.71/0.173 | 29.62/0.227 | 30.33/0.277 | 30.77/0.176 | 30.74/0.175 | 31.75/0.180 | 31.95/0.184 | 31.71/0.177 | 32.19/0.185 |
| ct30 | 29.69/0.221 | 24.44/0.334 | 27.88/0.321 | 29.77/0.219 | 29.77/0.220 | 30.25/0.235 | 30.35/0.239 | 30.28/0.230 | 30.54/0.240 |
| ctnl60 | 27.76/0.247 | 25.24/0.323 | 27.09/0.287 | 27.03/0.254 | 27.54/0.246 | 28.39/0.248 | 28.50/0.251 | 28.42/0.247 | 28.70/0.255 |
| ctnl30 | 27.44/0.294 | 24.44/0.365 | 24.76/0.369 | 27.09/0.297 | 27.49/0.291 | 27.72/0.306 | 27.77/0.309 | 27.72/0.303 | 27.85/0.311 |
| mri4 | 30.41/0.195 | 24.69/0.321 | 28.75/0.292 | 30.48/0.198 | 30.50/0.198 | 31.31/0.202 | 31.48/0.205 | 31.20/0.201 | 31.57/0.208 |
| mri8 | 27.76/0.294 | 23.78/0.381 | 26.19/0.364 | 27.81/0.288 | 27.80/0.289 | 28.11/0.306 | 28.17/0.310 | 28.14/0.303 | 28.30/0.310 |
| prmask | 28.38/0.289 | 27.52/0.383 | 27.74/0.345 | 28.63/0.295 | 28.79/0.284 | 28.42/0.290 | 28.42/0.290 | 28.50/0.291 | 28.55/0.292 |
| cdp2 | 32.26/0.134 | 31.42/0.179 | 28.24/0.294 | 32.37/0.134 | 32.33/0.133 | 33.52/0.129 | 33.77/0.132 | 33.32/0.125 | 33.90/0.129 |

# Last-step averaging on top of the FULL method (band combination, final weights), 48 tuning faces (2026-12-07, `free_predictor2.py`)

| Task | Full method (4 calls) | + average of 2 at the last step (5 calls) | + average of 4 at the last step (7 calls) |
|---|---|---|---|
| sr_bicubic | 28.74/0.293 | 28.74/0.295 | 28.74/0.296 |
| deblur_gauss | 30.00/0.261 | 30.01/0.261 | 30.02/0.262 |
| inpainting | 30.53/0.213 | 30.55/0.214 | 30.56/0.215 |
| jpeg | 27.70/0.323 | 27.70/0.323 | 27.70/0.323 |
| deblur_nl | 26.40/0.328 | 26.42/0.329 | 26.43/0.330 |
| hdr | 28.30/0.208 | 28.32/0.206 | 28.33/0.205 |
| quant | 32.34/0.149 | 32.40/0.149 | 32.44/0.149 |
| onebit | 29.81/0.211 | 29.93/0.210 | 29.99/0.209 |
| gamma | 32.59/0.145 | 32.70/0.144 | 32.76/0.143 |
| blurq | 27.48/0.340 | 27.50/0.344 | 27.51/0.346 |
| blurclip | 26.39/0.352 | 26.41/0.355 | 26.41/0.357 |
| ct60 | 32.06/0.173 | 32.12/0.175 | 32.15/0.176 |
| ct30 | 30.20/0.220 | 30.24/0.221 | 30.26/0.223 |
| ctnl60 | 28.87/0.246 | 28.89/0.249 | 28.90/0.250 |
| ctnl30 | 27.85/0.285 | 27.87/0.287 | 27.88/0.288 |
| mri4 | 31.26/0.194 | 31.33/0.195 | 31.36/0.196 |
| mri8 | 28.22/0.298 | 28.25/0.301 | 28.26/0.303 |
| prmask | 28.99/0.270 | 29.00/0.270 | 29.01/0.270 |
| cdp2 | 33.72/0.118 | 33.81/0.118 | 33.85/0.118 |

# Two-piece tasks with 10 passes per model call, both datasets, and timing 1 vs 10 passes (2026-12-07, `ten_pass.py`; PR2_N, MEC_N added)

| Dataset | Task | 10 passes of the two pieces | Table row |
|---|---|---|---|
| CelebA-HQ | blurq | 26.94/0.347 | 26.90/0.349 (8 passes) |
| CelebA-HQ | blurclip | 24.72/0.386 | 24.67/0.387 (8 passes) |
| CelebA-HQ | ctnl30 | 27.53/0.286 | 27.47/0.292 (1 pass) |
| CelebA-HQ | ctnl60 | 28.42/0.276 | 28.73/0.254 (1 pass) |
| CelebA-HQ | prmask | 28.02/0.299 | 28.19/0.276 (1 pass) |
| CelebA-HQ | deblur_nl | 26.21/0.346 | 26.25/0.337 (1 pass) |
| bedroom | blurq | 23.93/0.407 | 23.90/0.410 (8 passes) |
| bedroom | blurclip | 22.65/0.440 | 22.60/0.442 (8 passes) |
| bedroom | ctnl30 | 23.88/0.408 | 24.10/0.380 (1 pass) |
| bedroom | ctnl60 | 24.86/0.378 | 25.46/0.319 (1 pass) |
| bedroom | prmask | 19.03/0.491 | 25.37/0.346 (1 pass, signs fixed by the truth) |
| bedroom | deblur_nl | 24.02/0.401 | 24.00/0.400 (1 pass) |
| Task (CelebA-HQ) | 1 pass: total s / image (loop only) | 10 passes: total s / image (loop only) | GPU 7, other load before the run |
|---|---|---|---|
| blurq | 0.23 (0.23) | 0.25 (0.25) | 29% |
| blurclip | 0.23 (0.23) | 0.24 (0.24) | 66% |
| ctnl30 | 0.33 (0.31) | 0.95 (0.93) | 33% |
| ctnl60 | 0.40 (0.37) | 1.53 (1.49) | 68% |
| prmask | 1.26 (0.22) | 1.30 (0.24) | 73% |
| deblur_nl | 0.26 (0.24) | 0.37 (0.36) | 36% |
| unmasked PR, 4 calls | 1.25 (0.24) | 1.25 (0.24) | 47% |
| unmasked PR, 8 calls | 1.51 (0.48) | 1.53 (0.50) | 41% |
(bedroom masked PR is scored as produced here: 19.03 against 19.06 as produced with one pass.)
Predictor alone for unmasked PR (start image after 200 plain passes, test sets): faces 21.12 dB, bedroom 16.78 dB.

# Are the band-combination weights task-specific? (2026-12-07, `shared_weights.py`), 48 tuning faces

step 1: spread of the weights across tasks (std / mean absolute value): 0.52
step 2: spread of the weights across tasks (std / mean absolute value): 0.72
step 3: spread of the weights across tasks (std / mean absolute value): 1.27
| Task | No combination | Own weights | ONE shared set (average of all tasks) | Super-resolution's weights |
|---|---|---|---|---|
| sr_bicubic | 27.96/0.322 | 28.74/0.293 | 27.99/0.323 | 28.74/0.293 |
| deblur_gauss | 29.36/0.291 | 30.00/0.261 | 29.17/0.295 | 28.52/0.356 |
| inpainting | 30.04/0.238 | 30.53/0.213 | 29.52/0.245 | 27.55/0.296 |
| jpeg | 25.74/0.429 | 27.70/0.323 | 26.31/0.399 | 23.71/0.543 |
| deblur_nl | 26.16/0.366 | 26.40/0.328 | 26.28/0.332 | 20.41/0.561 |
| hdr | 24.55/0.388 | 28.30/0.208 | 25.74/0.293 | 18.47/0.526 |
| quant | 30.30/0.199 | 32.34/0.149 | 31.38/0.156 | 23.37/0.419 |
| onebit | 27.35/0.276 | 29.81/0.211 | 26.91/0.273 | 20.52/0.542 |
| gamma | 29.52/0.181 | 32.59/0.145 | 30.88/0.186 | 24.47/0.381 |
| blurq | 26.27/0.386 | 27.48/0.340 | 26.49/0.376 | 24.83/0.482 |
| blurclip | 26.30/0.341 | 26.39/0.352 | 25.98/0.366 | 22.91/0.490 |
| ct60 | 30.71/0.173 | 32.06/0.173 | 31.56/0.181 | 26.66/0.312 |
| ct30 | 29.69/0.221 | 30.20/0.220 | 29.27/0.244 | 21.67/0.382 |
| ctnl60 | 27.76/0.247 | 28.87/0.246 | 28.20/0.242 | 21.57/0.494 |
| ctnl30 | 27.44/0.294 | 27.85/0.285 | 27.19/0.304 | 22.18/0.461 |
| mri4 | 30.41/0.195 | 31.26/0.194 | 30.90/0.197 | 22.41/0.360 |
| mri8 | 27.76/0.294 | 28.22/0.298 | 27.91/0.303 | 21.99/0.390 |
| prmask | 28.38/0.289 | 28.99/0.270 | 28.64/0.287 | 25.31/0.491 |
| cdp2 | 32.26/0.134 | 33.72/0.118 | 33.20/0.129 | 28.52/0.260 |
| mean gain over no combination | - | +1.24 dB | +0.29 dB | -4.43 dB |

# Nonlinear CT: cost of one data-step pass (2026-12-07, CTPROF=1, idle GPU)
30 views: projection 1.1 ms | per-ray exact solve (2 x 50 bisections, float64) 8.2 ms | linear solve (dense decomposition, 3 products) 10.4 ms = about 20 ms per pass.
60 views: 2.1 | 8.2 | 20.7 = about 31 ms per pass.  With V'v reused across passes and CTNL_BIS=12 (+4 Newton steps): per-ray 3.8-4.2 ms, linear 8.5 / 17.9 ms;
loop time 10 passes 0.76 -> 0.67 s (30 views), 1.22 -> 1.11 s (60 views); 1 pass unchanged (0.29, 0.33-0.35 s).  CTNL_BIS default left at 50 (table results unchanged).

# Existing predictors of the two blur tasks used with ONE pass per data step, no retraining (2026-12-07, `pred_onepass.py`), 107 CelebA-HQ test faces
| Task | Ours, one pass, no predictor | Existing predictor alone (one-pass input) | Existing predictor as the start + ours, ONE pass | Same with 8 passes |
|---|---|---|---|---|
| blurq | 26.20/0.368 | 27.31/0.329 | 27.98/0.324 | 28.36/0.315 |
| blurclip | 23.22/0.428 | 23.82/0.387 | 25.81/0.358 | 27.35/0.335 |

# Blur tasks: predictor RETRAINED on one-pass inputs, used as the start with one pass (2026-12-07, start_ablation.py TASKS='blurq1 blurclip1')

| Task | Tuning faces, no combination: ours | + trained start (schedule x1 / x0.5 / x0.25) | TEST: network alone | TEST: trained start + ours (full protocol) | schedule used |
|---|---|---|---|---|---|
| blurq1 | nan | 23.95 / 26.53 / 26.26 | 28.03/0.322 (input 21.65) | 28.16/0.320 | x0.5 |
| blurclip1 | nan | 22.35 / 23.87 / 25.45 | 27.03/0.353 (input 19.26) | 27.22/0.337 | x0.25 |

# Predictor as the start + 8 passes per data step, remaining two-piece tasks (2026-12-07, `pred_8pass.py`), 107 CelebA-HQ test faces

| Task | Ours, one pass, no predictor | Predictor + ours, one pass | Predictor + ours, 8 passes |
|---|---|---|---|
| ctnl30 | 27.47/0.292 | 27.91/0.293 | 27.87/0.280 |
| ctnl60 | 28.73/0.254 | 29.10/0.256 | 28.76/0.266 |
| prmask | 28.19/0.276 | 28.80/0.258 | 28.87/0.271 |
| deblur_nl | 26.25/0.337 | 27.93/0.291 | 27.67/0.306 |

# LSUN bedroom: predictors for blur then quantise / blur then clip (2026-12-07, `start_ablation_bed.py`; b<task>1 = one pass, b<task>8 = 8 passes), 58 test images

dumps: {'bblurq1': 8000, 'bblurclip1': 8000, 'bblurq8': 8000, 'bblurclip8': 8000}
| Task | Tuning faces, no combination: ours | + trained start (schedule x1 / x0.5 / x0.25) | TEST: network alone | TEST: trained start + ours (full protocol) | schedule used |
|---|---|---|---|---|---|
| bblurq1 | nan | 24.95 / 26.66 / 27.50 | 24.74/0.398 (input 20.28) | 24.86/0.382 | x0.25 |
| bblurclip1 | nan | 23.93 / 25.94 / 27.17 | 24.50/0.409 (input 19.50) | 24.67/0.376 | x0.25 |
| bblurq8 | nan | 26.63 / 27.52 / 27.87 | 24.83/0.396 (input 20.54) | 25.00/0.378 | x0.25 |
| bblurclip8 | nan | 25.58 / 26.79 / 27.51 | 24.45/0.409 (input 19.92) | 24.69/0.367 | x0.25 |

# Inpainting start image (checked 2026-12-09)
Start = PnP-CM's own median fill (`functions/median_inpainting.py`, run in the wrapper before our timer starts): every missing pixel takes the median of the measured pixels in the
smallest window around it that contains any.  On one test face: 28.14 dB against the truth; 0.5 s (CPU) to 1.0 s (GPU) per image, a Python loop over the 45,960 missing pixels.
This time is NOT in the 0.19 s reported for inpainting (nor in PnP-CM's time, which uses the same wrapper).  All other linear tasks start from zeros.

# Inpainting: zero start and vectorised fill (2026-12-09, LINSTART=zeros|nblur), 48 tuning faces, no band combination

ZS median (current): 30.04 / 0.238
ZS zeros, same schedule: 16.05 / 0.654
ZS zeros, 1.2,0.4,0.12,0.02: 20.10 / 0.514
ZS zeros, 2.0,0.6,0.15,0.02: 20.42 / 0.469
ZS zeros, 3.0,1.0,0.2,0.02: 20.91 / 0.544
ZS zeros, 0.7,0.25,0.05,0.01: 18.28 / 0.578
ZS zeros, 5.0,1.5,0.3,0.03: 20.41 / 0.584
ZS vectorised fill, same schedule: 30.51 / 0.228
ZS vectorised fill, 0.5,0.2,0.03,0.01: 29.98 / 0.279

# Inpainting with the vectorised fill start, full protocol (2026-12-09, `inp_fill.py`)

| Dataset | Median fill (table) | Vectorised fill |
|---|---|---|
| CelebA-HQ | 29.98/0.205 | 30.56/0.195 |
| LSUN bedroom | 26.82/0.263 | 27.29/0.253 |

# Unmasked phase retrieval: calibrated distribution around the anchor in the data step (2026-12-09, `pr_belief.py`; PRD_RCAL=map|box), 48 tuning faces, 4 calls, no band combination

calibrated error (std) per step at radial bins ~2, 8, 30, 120 cycles: [[0.69, 0.329, 0.137, 0.04], [1.208, 0.354, 0.159, 0.043], [0.966, 0.297, 0.109, 0.023], [0.756, 0.266, 0.09, 0.022]] | images per step: 128
RC final (scalar rho), 10 passes: 26.29 dB (n=48)
RC final (scalar rho), 1 pass: 26.11 dB (n=48)
RC map x0.25, 10 passes: 25.20 dB (n=48)
RC map x0.5, 10 passes: 25.83 dB (n=48)
RC map x1, 10 passes: 26.30 dB (n=48)
RC map x2, 10 passes: 26.53 dB (n=48)
RC map x4, 10 passes: 26.49 dB (n=48)
RC map x0.5, 1 pass: 26.14 dB (n=48)
RC map x1, 1 pass: 26.30 dB (n=48)
RC map x2, 1 pass: 26.32 dB (n=48)
RC box +-0.5 s, 10 passes: 25.89 dB (n=48)
RC box +-1 s, 10 passes: 24.75 dB (n=48)
RC box +-2 s, 10 passes: 23.40 dB (n=48)
RC box +-3 s, 10 passes: 22.94 dB (n=48)

# Unmasked phase retrieval: search over phase-perturbed candidates around the start, selected by magnitude fit (2026-12-09, `pr_search.py`)

SRCH images 48, 64 candidates each, 150 plain passes; start quality in dB
SRCH band 4-32 cycles, phase noise 0.3 rad: base 21.15 | chosen by magnitude fit 21.13 | by low-frequency fit 21.15 | best by truth 21.20 | mean of 4 best fits 21.38 | corr(fit, quality) -0.27
SRCH band 4-32 cycles, phase noise 0.7 rad: base 21.15 | chosen by magnitude fit 21.08 | by low-frequency fit 21.12 | best by truth 21.19 | mean of 4 best fits 21.55 | corr(fit, quality) -0.67
SRCH band 4-32 cycles, phase noise 1.2 rad: base 21.15 | chosen by magnitude fit 21.15 | by low-frequency fit 21.15 | best by truth 21.16 | mean of 4 best fits 21.60 | corr(fit, quality) -0.80
SRCH band 2-16 cycles, phase noise 0.3 rad: base 21.15 | chosen by magnitude fit 21.12 | by low-frequency fit 21.14 | best by truth 21.21 | mean of 4 best fits 21.39 | corr(fit, quality) -0.37
SRCH band 2-16 cycles, phase noise 0.7 rad: base 21.15 | chosen by magnitude fit 21.09 | by low-frequency fit 21.14 | best by truth 21.20 | mean of 4 best fits 21.54 | corr(fit, quality) -0.75
SRCH band 2-16 cycles, phase noise 1.2 rad: base 21.15 | chosen by magnitude fit 21.14 | by low-frequency fit 21.14 | best by truth 21.15 | mean of 4 best fits 21.42 | corr(fit, quality) -0.80
SRCH band 8-48 cycles, phase noise 0.3 rad: base 21.15 | chosen by magnitude fit 21.14 | by low-frequency fit 21.15 | best by truth 21.19 | mean of 4 best fits 21.37 | corr(fit, quality) -0.12
SRCH band 8-48 cycles, phase noise 0.7 rad: base 21.15 | chosen by magnitude fit 21.09 | by low-frequency fit 21.10 | best by truth 21.18 | mean of 4 best fits 21.55 | corr(fit, quality) -0.41
SRCH band 8-48 cycles, phase noise 1.2 rad: base 21.15 | chosen by magnitude fit 21.14 | by low-frequency fit 21.13 | best by truth 21.15 | mean of 4 best fits 21.70 | corr(fit, quality) -0.75

# Unmasked phase retrieval: calibrated-belief data step (PRD_RCAL=map, x2), full protocol on the test set (2026-12-09, `pr_belief2.py`)

| Version | Test (107, one noise draw) | Scalar rho, same passes and calls (one draw) |
|---|---|---|
| calibrated belief, 10 passes, 4 calls | 26.53/0.336 | 26.36/0.315 |
| calibrated belief, 10 passes, 8 calls | 27.70/0.298 | 27.66/0.274 |
| calibrated belief, 1 pass, 4 calls | 26.21/0.334 | 26.13/0.319 |
| calibrated belief, 1 pass, 8 calls | 27.14/0.302 | 27.14/0.287 |

# Unmasked phase retrieval: swarm of anchors from the loop's history, evidence-weighted per coefficient, no extra model calls (2026-12-09, `pr_swarm.py`, PRD_SWARM), 48 tuning faces, 4 calls, no band combination

SW final (reference): 26.28 dB (n=48)
SW swarm, temperature 0.25, last 3 images: 23.12 dB (n=48)
SW swarm, temperature 1, last 3 images: 22.47 dB (n=48)
SW swarm, temperature 4, last 3 images: 20.72 dB (n=48)
SW swarm, temperature 16, last 3 images: 18.55 dB (n=48)
SW swarm, temperature 1, last 1 images: 25.49 dB (n=48)
SW swarm, temperature 1, last 2 images: 23.16 dB (n=48)
SW swarm, temperature 1, last 6 images: 20.22 dB (n=48)
SW swarm 1 + calibrated belief x2: 23.28 dB (n=48)
SW calibrated belief x2 (reference): 26.53 dB (n=48)

# Unmasked phase retrieval: ORACLE per-coordinate uncertainty in the data step (2026-12-10, PRD_RCAL=orc|orcm; diagnostic, uses the truth), 48 tuning faces, 4 calls, no combination
Reference (scalar rho) 26.29 | calibrated per band x2 26.53 (earlier run) | true squared error of every coefficient x1 / x2 / x4: 26.70 / 26.78 / 26.64 |
true squared MAGNITUDE error x1 / x2 / x4: 26.56 / 26.65 / 26.57 | magnitude error x2 half blended with the band value 26.65.
So a perfect per-coefficient uncertainty is worth at most +0.5 dB over the scalar rho and +0.25 dB over the per-band calibration.

# Calibrated normal belief in the exact linear data step: CT and MRI (2026-12-10, `lin_belief.py`, LINRCAL), 48 tuning faces, no band combination

LB ct30: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[0.118, 0.208, 0.144, 0.109], [0.152, 0.293, 0.234, 0.37], [0.097, 0.196, 0.237, 0.31], [0.085, 0.125, 0.198, 0.269]] | images 128 | noise 0.1
LB ct60: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[0.07, 0.219, 0.143, 0.109], [0.094, 0.267, 0.188, 0.192], [0.089, 0.15, 0.196, 0.202], [0.089, 0.117, 0.19, 0.226]] | images 128 | noise 0.1
LB mri4: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[0.151, 0.0, 0.101, 0.098], [14.21, 0.0, 1.152, 0.179], [3.261, 0.0, 0.335, 0.144], [0.676, 0.0, 0.17, 0.128]] | images 128 | noise 0.1
LB mri8: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[0.15, 0.0, 0.103, 0.105], [13.743, 0.0, 1.245, 0.158], [1.993, 0.0, 0.593, 0.157], [0.77, 0.0, 0.314, 0.143]] | images 128 | noise 0.1
| Task | Scalar rho (current) | belief x0.25 | belief x0.5 | belief x1 | belief x2 | belief x4 | belief x8 |
|---|---|---|---|---|---|---|---|
| ct30 | 29.69/0.221 | 24.71/0.424 | 26.17/0.370 | 27.77/0.292 | 29.09/0.242 | 29.45/0.249 | 28.95/0.274 |
| ct60 | 30.71/0.173 | 23.81/0.453 | 25.77/0.384 | 28.57/0.258 | 30.72/0.181 | 30.84/0.208 | 29.90/0.256 |
| mri4 | 30.41/0.195 | 30.15/0.179 | 30.50/0.196 | 30.47/0.210 | 30.05/0.239 | 29.43/0.273 | 28.78/0.301 |
| mri8 | 27.76/0.294 | 26.82/0.418 | 27.28/0.375 | 27.59/0.339 | 27.68/0.313 | 27.59/0.309 | 27.37/0.324 |

# Calibrated normal belief in the exact linear data step: SR, deblur, inpainting (2026-12-10, `lin_belief.py`)

LB sr_bicubic: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[7.226, 0.106, 0.056, 0.06], [0.538, 0.119, 0.088, 0.091], [0.647, 0.113, 0.087, 0.09], [0.584, 0.104, 0.072, 0.076]] | images 128 | noise 0.1
LB deblur_gauss: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[6.679, 0.201, 0.066, 0.062], [1.636, 0.448, 0.38, 0.12], [0.21, 0.112, 0.081, 0.079], [0.147, 0.102, 0.07, 0.07]] | images 128 | noise 0.1
LB inpainting: calibrated error (std) per step at component bins 0, 32, 96, 200 of 256: [[0.099, 0.1, 0.081, 0.086], [0.206, 0.21, 0.137, 0.14], [0.142, 0.143, 0.084, 0.089], [0.052, 0.054, 0.061, 0.068]] | images 128 | noise 0.1
| Task | Scalar rho (current) | belief x0.25 | belief x0.5 | belief x1 | belief x2 | belief x4 | belief x8 |
|---|---|---|---|---|---|---|---|
| sr_bicubic | 27.96/0.322 | 23.83/0.599 | 25.90/0.512 | 27.76/0.385 | 27.83/0.350 | 26.70/0.355 | 25.00/0.390 |
| deblur_gauss | 29.36/0.291 | 21.10/0.606 | 25.09/0.469 | 28.78/0.266 | 28.43/0.302 | 27.53/0.340 | 26.61/0.372 |
| inpainting | 30.51/0.228 | 25.84/0.386 | 25.93/0.389 | 26.84/0.367 | 28.71/0.314 | 30.40/0.238 | 30.36/0.263 |

# START-MEMORY PROBE on the real system (2026-12-10, `start_probe.py`, STARTPROBE=1): data-step gain a_b and model gain d_b per octave band (0 = below 1.5 cycles, then octaves), 8 tuning faces per task, final configurations
First-step gains a (8 bands) | d (8 bands) | Gamma = product over the 4 steps | start share | measured gain from the true image as start:
sr_bicubic   a .23 .23 .23 .23 .29 .80 1.0 1.0 | d .95 .85 .73 .57 .38 .19 .13 .11 | Gamma .13 .09 .05 .02 0 0 0 0 | 0.010 | +0.01
deblur_gauss a .04 .04 .05 .05 .11 .55 .84 .84 | d .89 .70 .57 .41 .26 .13 .07 .05 | Gamma ~0 | 0.000 | +0.47
jpeg         a .46 .48 .58 .79 .92 .98 1.0 1.0 | d .79 .60 .45 .28 .14 .05 .02 .01 | Gamma .15 .08 .06 .03 .01 0 0 0 | 0.012 | -0.40
hdr          a .43 (flat)                      | d .90 .66 .52 .36 .19 .09 .04 .04 | Gamma .46 .24 .11 .04 .01 0 0 0 | 0.081 | -1.32
quant        a .96 (flat)                      | d .98 .92 .82 .67 .47 .32 .22 .23 | Gamma 1.0 1.0 .68 .30 .08 .01 0 0 | 0.027 | +0.39
onebit       a .54 (flat)                      | d .92 .72 .59 .41 .25 .13 .09 .09 | Gamma .26 .16 .08 .03 .01 0 0 0 | 0.038 | -1.94
prmask       a .91 (flat)                      | d .92 .82 .66 .50 .32 .19 .14 .11 | Gamma .67 .55 .38 .22 .08 .01 0 0 | 0.020 | +2.79
pr_unmasked  a .63 (flat)                      | d .93 .77 .66 .49 .27 .10 .04 .04 | Gamma .28 .20 .13 .06 .02 0 0 0 | 0.003 | +3.6
CT, MRI, nonlinear CT, blur tasks, tone, nonlinear deblur, coded diffraction: Gamma below 0.2 in every band, start share 0.000-0.001.
Rank correlation of the measured true-start gain with the start share: -0.14 (n = 19).  The linear, small-perturbation memory does NOT predict which tasks depend on their start.
Model gain d is well below the Gaussian-model value in the middle bands (0.4-0.6 at 6-12 cycles in the first step, against 0.9 predicted).
Level check: total error of the first data-step image / first noise power is 0.00-0.68 on every task (the schedules cover the error in total), but far above 1 in the lowest bands, where the tilted noise has almost no power.

# START-TRANSFER CURVES and wrong-solution test (2026-12-10, `start_curve.py`, STARTX=mix|neg|rot), 48 tuning faces, final configurations, no band combination

| Task | s = 0 (truth) | 0.25 | 0.5 | 0.75 | 1 (usual start) | 1.5 | spread over s (dB) |
|---|---|---|---|---|---|---|---|

# START-TRANSFER CURVES and wrong-solution test (2026-12-10, `start_curve.py`; STARTX=mix|neg|rot), 48 tuning faces, final configurations, no band combination
Start = truth + s x (usual start - truth).  Final PSNR at s = 0 / 0.25 / 0.5 / 0.75 / 1 / 1.5:
unmasked PR 29.91 29.57 28.54 27.18 26.29 24.79 | masked PR 31.17 30.70 29.64 28.55 27.64 25.93 | nonlinear deblur 27.79 27.67 27.27 26.69 26.16 25.21 |
inpainting 31.62 31.47 31.22 30.89 30.51 29.52 | blur+quant 27.17 27.14 26.98 26.70 26.27 25.10 | MRI8 28.50 28.59 28.49 28.19 27.76 26.63 |
deblur 29.83 29.82 29.72 29.55 29.36 28.82 | quant 30.69 30.67 30.61 30.49 30.30 29.95 | cdp 32.57 32.51 32.45 32.37 32.26 31.88 | tone 29.69 29.65 29.61 29.56 29.52 29.44 |
SR 27.97 28.27 28.26 28.10 27.96 27.45 | MRI4 30.40 30.60 30.68 30.61 30.41 29.65 | CT60 30.46 30.63 30.71 30.74 30.71 30.42 | CT30 29.45 29.78 29.90 29.85 29.69 - |
nlCT60 26.96 27.36 27.61 27.73 27.76 27.64 | nlCT30 27.19 27.70 27.86 27.73 27.44 26.73 | JPEG 25.34 25.59 25.73 25.78 25.76 25.57 | HDR 23.23 23.98 24.68 24.84 24.55 24.34 |
blur+clip 25.14 26.10 27.08 26.85 26.30 25.77 | one-bit 25.41 26.76 27.59 27.84 27.35 24.01.
Wrong-solution test (PSNR against the truth | against the transformed truth):
masked PR from the sign-flipped truth 6.54 | 29.73 (stays on the copy) | unmasked PR from the truth rotated by 180 degrees 10.48 | 29.48 (stays on the copy) |
controls: SR from -truth 25.89 | 6.77, from rotated truth 27.26 | 10.67 (returns to the truth); quantisation from -truth 29.72 | 6.89; MRI8 from rotated truth 26.53 | 10.72 (return to the truth) |
inpainting from the rotated truth 12.48 | 14.74 (neither: the null-space content of the start is wrong and out of reach) | unmasked PR from -truth 8.78 | 11.93 (not a consistent image).
