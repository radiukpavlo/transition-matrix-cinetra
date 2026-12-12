> Public edition of `docs/V607_EXPLORATORY_RECORD_2026-12-08.md` of the authors' development repository (commit `06c25673e41f`); operational details are replaced as listed in [EDITIONS.md](../protocol/registration/EDITIONS.md).

# protocol-v6.0.7 exploratory record (B38, 8 December 2026)

One descriptive analysis of what drives the leave-one-vendor-out folds of B35 (owner decision RD-140 of 7 December 2026, taken after the B35 result). The result is exploratory and post hoc (`EXPLORATORY_POST_HOC`); it has no registered reading, is reported whatever it shows (D62), fits nothing, and changes no recorded value. Values are copied from the evidence pack `manuscript/article/tables/v607/` and rounded half-up (BLD-1).

## 1. Identification

| Item | Value |
|---|---|
| Run root | `v6-postfreeze-20261208-1150` (Docker volume `artifacts`), outputs under `postfreeze/B38/` |
| Source runs | `v6-replication-20261003-1241` (frozen) and `v6-postfreeze-20261207-2231`, of which only B35 is read (fold transitions, nulls and tables), each file checked against the SHA-256 in the B35 provenance record |
| Protocol | `protocol-v6.0.7`: an annotated tag (object `a691861fc7`) signed by the owner on 8 December 2026 at 11:49:01 (+0200) on commit `e87d46ff4c2fa8329de013448b41b9001e713601`, key `SHA256:c9dOTnKGvYWK6Sm1EazEB+5zVb9UfPXRHqVVWvwn+q8` (the key of `protocol-v6.0.2` and `protocol-v6.0.6`); `SPECIFICATION.md` 6.0.7, Section 0.9 (D60 to D64) and Section 13.11; amendment row of 7 December 2026 |
| Lock | `protocol_frozen`, `working_tree_equal_to_tag` true and `code_dirty` false; code commit `e87d46f`; 11 tests of the v6.0.7 lane on synthetic data passed before the tag |
| Command | `docker compose run --rm tmmri python -m tmmri.cli run-postfreeze --analysis B38 --source-run v6-replication-20261003-1241 --run-id v6-postfreeze-20261208-1150`, from 11:50:25 to 11:51:42 on 8 December 2026; exit code 0; run once. Cut-off under D62: 15 December 2026, 23:59 (UTC+2) |
| Reproduction check | Before anything else B38 recomputed the B35 values from the recorded transitions: 532 compared entries (fold counts, point estimates of ρ, ρ for volumes and mass, ρ for the ejection fractions and ρ per target, and the interval bounds), all reproduced; the largest absolute difference is 0 |
| Evidence pack | 11 files with `SHA256SUMS`, written by `manuscript/scripts/export_v607_evidence_pack.py` on 8 December 2026; the identifier scan checked 1,358 identifiers: 0 matches, 0 identifier columns |
| Archive | `<local path>` with `v6-postfreeze-20261208-1150.SHA256SUMS` (9 files, verified after copying on 8 December 2026) |

Folds, rows, arms, nulls and scales are those of B35: `mms_external` without the critical-QC case (319 cases); the standardized error of a case and target is the absolute error divided by the SD of the training vendors of the fold (D61).

## 2. Results

### 2.1 Error concentration

Family of the seven primary targets. ρ is the recorded B35 value; the median-based ρ replaces the mean of the per-case errors by their median, for the model and for the null. The shares are the parts of the summed standardized error carried by the 1, 5 and 10 cases with the largest error.

| Held-out vendor (cases) | Arm | ρ | Median-based ρ | Share of the worst case | Worst 5 | Worst 10 | Largest standardized error |
|---|---|---|---|---|---|---|---|
| A, Siemens (94) | 57 descriptors | −4.102 | −2.431 | 0.254 | 0.389 | 0.484 | 94.1 |
| A, Siemens (94) | 57 + 3 geometry | −1.397 | 0.373 | 0.505 | 0.613 | 0.692 | 93.8 |
| A, Siemens (94) | frozen bundle (context) | 0.004 | 0.316 | 0.268 | 0.357 | 0.451 | 20.7 |
| B, Philips (125) | 57 descriptors | 0.369 | 0.392 | 0.045 | 0.134 | 0.205 | 2.6 |
| B, Philips (125) | 57 + 3 geometry | 0.548 | 0.592 | 0.043 | 0.139 | 0.209 | 1.8 |
| B, Philips (125) | frozen bundle (context) | 0.212 | 0.216 | 0.030 | 0.104 | 0.180 | 2.6 |
| C, GE (50) | 57 descriptors | 0.377 | 0.484 | 0.061 | 0.247 | 0.432 | 1.4 |
| C, GE (50) | 57 + 3 geometry | 0.552 | 0.606 | 0.058 | 0.246 | 0.413 | 0.9 |
| C, GE (50) | frozen bundle (context) | 0.325 | 0.466 | 0.050 | 0.208 | 0.362 | 1.5 |
| D, Canon (50) | 57 descriptors | 0.340 | 0.391 | 0.057 | 0.247 | 0.402 | 1.4 |
| D, Canon (50) | 57 + 3 geometry | 0.531 | 0.518 | 0.069 | 0.256 | 0.407 | 1.2 |
| D, Canon (50) | frozen bundle (context) | 0.276 | 0.349 | 0.054 | 0.212 | 0.357 | 1.8 |

The same for the two sub-families, vendor A: 57 descriptors, ejection fractions: ρ 0.492, median-based 0.468, worst case 0.034; 57 descriptors, volumes and mass: ρ −5.940, median-based −3.591, worst case 0.264; 57 + 3 geometry, ejection fractions: ρ 0.423, median-based 0.362, worst case 0.028; 57 + 3 geometry, volumes and mass: ρ −2.125, median-based 0.377, worst case 0.552; frozen bundle (context), ejection fractions: ρ 0.563, median-based 0.527, worst case 0.034; frozen bundle (context), volumes and mass: ρ −0.220, median-based 0.232, worst case 0.312.

Vendor A by target:

| Arm | Target | ρ per target | Median-based | Share of the worst case | Worst 10 |
|---|---|---|---|---|---|
| 57 descriptors | `lv_edv_ml` | −6.352 | −4.634 | 0.261 | 0.488 |
| 57 descriptors | `lv_esv_ml` | −7.045 | −1.718 | 0.651 | 0.804 |
| 57 descriptors | `lv_ef_percent` | 0.615 | 0.542 | 0.033 | 0.243 |
| 57 descriptors | `rv_edv_ml` | −4.648 | −4.197 | 0.047 | 0.299 |
| 57 descriptors | `rv_esv_ml` | −5.492 | −2.785 | 0.124 | 0.449 |
| 57 descriptors | `rv_ef_percent` | 0.368 | 0.394 | 0.036 | 0.299 |
| 57 descriptors | `lv_myocardial_mass_ed_g` | −6.162 | −4.620 | 0.196 | 0.433 |
| 57 + 3 geometry | `lv_edv_ml` | −0.438 | 0.387 | 0.366 | 0.645 |
| 57 + 3 geometry | `lv_esv_ml` | −7.963 | 0.575 | 0.828 | 0.942 |
| 57 + 3 geometry | `lv_ef_percent` | 0.492 | 0.305 | 0.023 | 0.202 |
| 57 + 3 geometry | `rv_edv_ml` | −0.387 | 0.101 | 0.067 | 0.428 |
| 57 + 3 geometry | `rv_esv_ml` | −1.011 | 0.436 | 0.140 | 0.561 |
| 57 + 3 geometry | `rv_ef_percent` | 0.354 | 0.419 | 0.036 | 0.302 |
| 57 + 3 geometry | `lv_myocardial_mass_ed_g` | −0.824 | 0.385 | 0.188 | 0.593 |
| frozen bundle (context) | `lv_edv_ml` | −0.244 | 0.080 | 0.278 | 0.487 |
| frozen bundle (context) | `lv_esv_ml` | −0.753 | 0.633 | 0.699 | 0.829 |
| frozen bundle (context) | `lv_ef_percent` | 0.601 | 0.539 | 0.028 | 0.218 |
| frozen bundle (context) | `rv_edv_ml` | −0.147 | 0.013 | 0.045 | 0.315 |
| frozen bundle (context) | `rv_esv_ml` | −0.017 | 0.227 | 0.041 | 0.318 |
| frozen bundle (context) | `rv_ef_percent` | 0.525 | 0.515 | 0.041 | 0.257 |
| frozen bundle (context) | `lv_myocardial_mass_ed_g` | 0.061 | 0.206 | 0.143 | 0.399 |

### 2.2 Predictions outside the plausibility bounds (D49) and clipped ρ

| Held-out vendor | Arm | Cases with a prediction outside the bounds | Cells clipped | ρ unclipped | ρ clipped | Difference |
|---|---|---|---|---|---|---|
| A, Siemens | 57 descriptors | 27 of 94 (0.287 [0.206, 0.386]) | 59 | −4.102 [−6.708, −2.459] | −2.317 [−2.876, −1.888] | 1.785 [0.338, 4.357] |
| A, Siemens | 57 + 3 geometry | 10 of 94 (0.106 [0.059, 0.185]) | 18 | −1.397 [−3.868, −0.071] | −0.120 [−0.337, 0.057] | 1.276 [0.058, 3.719] |
| A, Siemens | frozen bundle (context) | 2 of 94 (0.021 [0.006, 0.074]) | 5 | 0.004 [−0.514, 0.313] | 0.223 [0.095, 0.326] | 0.219 [0.000, 0.668] |
| B, Philips | 57 descriptors | 0 of 125 (0.000 [0.000, 0.030]) | 0 | 0.369 [0.325, 0.413] | 0.369 [0.325, 0.413] | 0.000 [0.000, 0.000] |
| B, Philips | 57 + 3 geometry | 0 of 125 (0.000 [0.000, 0.030]) | 0 | 0.548 [0.509, 0.586] | 0.548 [0.509, 0.586] | 0.000 [0.000, 0.000] |
| B, Philips | frozen bundle (context) | 0 of 125 (0.000 [0.000, 0.030]) | 0 | 0.212 [0.116, 0.296] | 0.212 [0.116, 0.296] | 0.000 [0.000, 0.000] |
| C, GE | 57 descriptors | 0 of 50 (0.000 [0.000, 0.071]) | 0 | 0.377 [0.277, 0.462] | 0.377 [0.277, 0.462] | 0.000 [0.000, 0.000] |
| C, GE | 57 + 3 geometry | 0 of 50 (0.000 [0.000, 0.071]) | 0 | 0.552 [0.509, 0.594] | 0.552 [0.509, 0.594] | 0.000 [0.000, 0.000] |
| C, GE | frozen bundle (context) | 0 of 50 (0.000 [0.000, 0.071]) | 0 | 0.325 [0.167, 0.441] | 0.325 [0.167, 0.441] | 0.000 [0.000, 0.000] |
| D, Canon | 57 descriptors | 0 of 50 (0.000 [0.000, 0.071]) | 0 | 0.340 [0.256, 0.417] | 0.340 [0.256, 0.417] | 0.000 [0.000, 0.000] |
| D, Canon | 57 + 3 geometry | 0 of 50 (0.000 [0.000, 0.071]) | 0 | 0.531 [0.486, 0.574] | 0.531 [0.486, 0.574] | 0.000 [0.000, 0.000] |
| D, Canon | frozen bundle (context) | 0 of 50 (0.000 [0.000, 0.071]) | 0 | 0.276 [0.137, 0.392] | 0.276 [0.137, 0.392] | 0.000 [0.000, 0.000] |

### 2.3 Inputs outside the range of the training vendors

| Held-out vendor | Group | Cases with at least one input outside | Median count per case | Largest count |
|---|---|---|---|---|
| A, Siemens | 57 descriptors | 92 of 94 (0.979 [0.926, 0.994]) | 9.0 | 32 |
| A, Siemens | 3 geometry covariates | 47 of 94 (0.500 [0.401, 0.599]) | 0.5 | 2 |
| B, Philips | 57 descriptors | 52 of 125 (0.416 [0.333, 0.504]) | 0.0 | 10 |
| B, Philips | 3 geometry covariates | 1 of 125 (0.008 [0.001, 0.044]) | 0.0 | 1 |
| C, GE | 57 descriptors | 16 of 50 (0.320 [0.208, 0.458]) | 0.0 | 7 |
| C, GE | 3 geometry covariates | 7 of 50 (0.140 [0.070, 0.262]) | 0.0 | 1 |
| D, Canon | 57 descriptors | 2 of 50 (0.040 [0.011, 0.135]) | 0.0 | 6 |
| D, Canon | 3 geometry covariates | 2 of 50 (0.040 [0.011, 0.135]) | 0.0 | 1 |

Inputs with the largest proportion of held-out cases outside the training range (at most five per group; below, above):

| Held-out vendor | Group | Input | Cases outside | Below | Above |
|---|---|---|---|---|---|
| A, Siemens | 57 descriptors | `fd_ed_l2_p75` | 57 of 94 (0.606) | 57 | 0 |
| A, Siemens | 57 descriptors | `fd_ed_l2_median` | 54 of 94 (0.574) | 54 | 0 |
| A, Siemens | 57 descriptors | `fd_ed_l0_label_voxel_fraction` | 48 of 94 (0.511) | 48 | 0 |
| A, Siemens | 57 descriptors | `fd_ed_l1_p75` | 47 of 94 (0.500) | 47 | 0 |
| A, Siemens | 57 descriptors | `fd_l2_fraction_ed_minus_es` | 47 of 94 (0.500) | 0 | 47 |
| A, Siemens | 3 geometry covariates | `log_imaged_volume_ml` | 47 of 94 (0.500) | 47 | 0 |
| A, Siemens | 3 geometry covariates | `log_slice_count` | 3 of 94 (0.032) | 3 | 0 |
| B, Philips | 57 descriptors | `fd_ed_l1_median` | 26 of 125 (0.208) | 0 | 26 |
| B, Philips | 57 descriptors | `fd_ed_l1_p25` | 25 of 125 (0.200) | 0 | 25 |
| B, Philips | 57 descriptors | `fd_ed_l1_mean` | 20 of 125 (0.160) | 0 | 20 |
| B, Philips | 57 descriptors | `fd_es_l1_median` | 12 of 125 (0.096) | 0 | 12 |
| B, Philips | 57 descriptors | `fd_ed_l0_p75` | 10 of 125 (0.080) | 2 | 8 |
| B, Philips | 3 geometry covariates | `log_slice_count` | 1 of 125 (0.008) | 0 | 1 |
| C, GE | 57 descriptors | `fd_ed_l2_label_voxel_fraction` | 4 of 50 (0.080) | 4 | 0 |
| C, GE | 57 descriptors | `fd_es_l2_mean` | 4 of 50 (0.080) | 0 | 4 |
| C, GE | 57 descriptors | `fd_es_l2_p25` | 4 of 50 (0.080) | 0 | 4 |
| C, GE | 57 descriptors | `fd_l2_fraction_ed` | 4 of 50 (0.080) | 4 | 0 |
| C, GE | 57 descriptors | `fd_ed_l2_mean` | 2 of 50 (0.040) | 0 | 2 |
| C, GE | 3 geometry covariates | `log_voxel_volume_ml` | 7 of 50 (0.140) | 7 | 0 |
| D, Canon | 57 descriptors | `fd_ed_l0_label_voxel_fraction` | 1 of 50 (0.020) | 0 | 1 |
| D, Canon | 57 descriptors | `fd_ed_l1_label_voxel_fraction` | 1 of 50 (0.020) | 1 | 0 |
| D, Canon | 57 descriptors | `fd_ed_l3_mean` | 1 of 50 (0.020) | 0 | 1 |
| D, Canon | 57 descriptors | `fd_ed_l3_median` | 1 of 50 (0.020) | 0 | 1 |
| D, Canon | 57 descriptors | `fd_ed_l3_p25` | 1 of 50 (0.020) | 0 | 1 |
| D, Canon | 3 geometry covariates | `log_voxel_volume_ml` | 1 of 50 (0.020) | 0 | 1 |
| D, Canon | 3 geometry covariates | `log_imaged_volume_ml` | 1 of 50 (0.020) | 0 | 1 |

### 2.4 Geometry by vendor

The three geometry covariates (natural logarithms, as in B12); in brackets the exponential of the median, minimum and maximum, as a reading aid.

| Group (rows) | Covariate | Median | Minimum | Maximum |
|---|---|---|---|---|
| A, Siemens (94) | log voxel volume | −4.100 (0.0166 mL) | −4.653 (0.0095 mL) | −3.891 (0.0204 mL) |
| A, Siemens (94) | log imaged volume | 9.190 (9,800 mL) | 8.110 (3,328 mL) | 9.523 (13,677 mL) |
| A, Siemens (94) | log slice count | 2.485 (12 slices) | 1.609 (5 slices) | 2.773 (16 slices) |
| B, Philips (125) | log voxel volume | −4.243 (0.0144 mL) | −5.016 (0.0066 mL) | −3.815 (0.0220 mL) |
| B, Philips (125) | log imaged volume | 9.652 (15,552 mL) | 9.188 (9,779 mL) | 10.195 (26,763 mL) |
| B, Philips (125) | log slice count | 2.303 (10 slices) | 2.079 (8 slices) | 2.996 (20 slices) |
| C, GE (50) | log voxel volume | −3.815 (0.0220 mL) | −5.366 (0.0047 mL) | −3.656 (0.0258 mL) |
| C, GE (50) | log imaged volume | 9.760 (17,329 mL) | 9.329 (11,264 mL) | 10.207 (27,086 mL) |
| C, GE (50) | log slice count | 2.485 (12 slices) | 2.079 (8 slices) | 2.773 (16 slices) |
| D, Canon (50) | log voxel volume | −5.063 (0.0063 mL) | −5.063 (0.0063 mL) | −3.404 (0.0332 mL) |
| D, Canon (50) | log imaged volume | 9.827 (18,532 mL) | 9.565 (14,256 mL) | 10.290 (29,444 mL) |
| D, Canon (50) | log slice count | 2.565 (13 slices) | 2.303 (10 slices) | 2.708 (15 slices) |
| `acdc_dev` fit rows (98) | log voxel volume | −3.869 (0.0209 mL) | −5.310 (0.0049 mL) | −3.348 (0.0352 mL) |
| `acdc_dev` fit rows (98) | log imaged volume | 9.236 (10,259 mL) | 8.542 (5,124 mL) | 9.913 (20,187 mL) |
| `acdc_dev` fit rows (98) | log slice count | 2.197 (9 slices) | 1.792 (6 slices) | 2.890 (18 slices) |

## 3. What the tables show (descriptive; no registered reading)

1. **The Siemens fold is an extrapolation.** With Siemens held out, 92 of 94 cases have at least one descriptor outside the range of the three training vendors (median 9 of 57 descriptors), against 52 of 125, 16 of 50 and 2 of 50 in the other folds (median 0). Half of the Siemens cases (47 of 94) have an imaged volume below every training case; the Siemens median is about 9,800 mL against about 15,600 to 18,500 mL for the other vendors and about 10,300 mL on the `acdc_dev` fit rows.
2. **Without geometry the failure is general.** For the 57 descriptors the median-based ρ of the Siemens fold is −2.431 beside the mean-based −4.102; clipping the 59 implausible cells leaves ρ at −2.317. The typical case is reconstructed worse than by the null.
3. **With the geometry covariates a few cases carry it.** The median-based ρ is 0.373 beside the mean-based −1.397; one case carries 0.505 of the summed error and ten cases 0.692; with clipping ρ is −0.120 [−0.337, 0.057]. In the other three folds the median-based values are 0.518 to 0.606.
4. **Implausible predictions occur only in the Siemens fold:** 27 of 94 cases (57 descriptors), 10 of 94 (with geometry) and 2 of 94 (frozen bundle); none in the other folds for any arm.
5. **The frozen bundle on the Siemens cases** has ρ 0.004 but a median-based value of 0.316 and, with clipping, 0.223 [0.095, 0.326]; for `lv_esv_ml` one case carries 0.699 of the error.
6. **The ejection fractions are not affected:** in the Siemens fold their ρ is 0.492 and 0.423 (median-based 0.468 and 0.362), and no case dominates (worst case 0.034 and 0.028).

## 4. Notes

1. **One run.** B38 ran once under the tag; nothing was rerun, tuned or selected. Under D64 the B32 to B37 lane refuses after this tag; its run stands as recorded.
2. **Not exported.** No per-case row leaves the run root; the pack holds aggregates only.
