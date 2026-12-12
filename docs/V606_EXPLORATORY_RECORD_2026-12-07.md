> Public edition of `docs/V606_EXPLORATORY_RECORD_2026-12-07.md` of the authors' development repository (commit `06c25673e41f`); operational details are replaced as listed in [EDITIONS.md](../protocol/registration/EDITIONS.md).

# protocol-v6.0.6 exploratory record (B32 to B37, 7 December 2026)

The post-freeze block of revision 6: six analyses that answer comments of the round-1 reviewer reports on BDCC-4651236 (owner decisions RD-105 to RD-111 and RD-135, RD-136). Every result is exploratory and post hoc (`EXPLORATORY_POST_HOC`); no analysis has a registered reading, every analysis is reported whatever its result (D57), and nothing here changes a recorded v6.0.1 result. Values are copied from the evidence pack `manuscript/article/tables/v606/` and rounded half-up (BLD-1).

## 1. Identification

| Item | Value |
|---|---|
| Run root | `v6-postfreeze-20261207-2231` (Docker volume `artifacts`), outputs under `postfreeze/B32/` to `postfreeze/B37/` |
| Source runs | `v6-replication-20261003-1241` (frozen) and `v6-postfreeze-20261028-0201` (B10 to B22; the recorded B17 values that B37 reproduces), read only. Checked on 7 December 2026 before the tag: both present in the volume; all 887 files of `v6-postfreeze-20261028-0201` equal to the archive's `SHA256SUMS`; `staging_MMS.json` equal to the hash in the frozen build-semantics record |
| Protocol | `protocol-v6.0.6`: an annotated tag (object `180ccb0da7`) signed by the owner on 7 December 2026 at 22:29:05 (+0200) on commit `86af73021ec27ec0147d57e50445ab26b453187f`, key `SHA256:c9dOTnKGvYWK6Sm1EazEB+5zVb9UfPXRHqVVWvwn+q8` (the key of `protocol-v6.0.2` and `protocol-v6.0.5`); `SPECIFICATION.md` 6.0.6, Section 0.8 (D54 to D59) and Section 13.10; amendment row of 6 December 2026 |
| Lock | Every analysis recorded `protocol_frozen`, `working_tree_equal_to_tag` true and `code_dirty` false; the lane configuration `configs/exploratory_postfreeze_v606.yaml` and `src/` equal to the tag |
| Code | Commit `86af730` and one code-tree SHA-256 (`756652ce…`) for all six analyses; 15 tests of the v6.0.6 lane on synthetic data passed before the tag |
| Commands | In the order B37, B32, B35, B34, B33, B36, from 22:31 on 7 December 2026: `docker compose run --rm tmmri python -m tmmri.cli run-postfreeze --analysis B<k> --source-run v6-replication-20261003-1241 --run-id v6-postfreeze-20261207-2231` (B33 and B36 with `--n-jobs 8`); every exit code 0; each analysis ran once |
| Wall times | From the run log: B37 ended before 22:31:25; B32 22:31:25 to 22:31:45; B35 to 22:32:33; B34 to 22:32:52; B33 to 22:37:35; B36 to 22:52:38. All within the D57 cut-off (14 December 2026, 23:59, UTC+2) |
| Reproduction checks | B37 reproduced the recorded B17 AUROC of all three partitions (`acdc_test` 0.340, n = 50, `mms_external` 0.410, n = 319, `mms2_external` 0.377, n = 180). B34 reproduced the recorded cross-fitted decisions on every held-out fold and the registered discovery (`discovery_reproduced` true). B33 recomputed the frozen estimates beside the refits (`acdc_test` 0.553, `mms_external` 0.183 on 319 cases, `mms2_external` 0.311) |
| Evidence pack | 25 files with `SHA256SUMS`, written by `manuscript/scripts/export_v606_evidence_pack.py` on 7 December 2026; the identifier scan checked 1,358 identifiers: 0 matches, 0 identifier columns; no analysis is listed as registered and not run |
| Archive | `<local path>` with `v6-postfreeze-20261207-2231.SHA256SUMS` (55 files, verified after copying on 7 December 2026) |

As in every post-freeze block, `mms_external` is scored on 319 cases (the critical-QC case is excluded); the recorded H2 value 0.192 on 320 cases stays the reference.

## 2. Results

### 2.1 B32: a proxy of the published ACDC criteria on the concepts (R2.3)

The proxy (D56, RD-135): DCM|MINF if LVEF < 40 %; HCM if the LV mass index > 110 g/m² and LVEF > 55 % (no wall-thickness criterion); ARV if the RV EDV index > 110 mL/m² or RVEF < 40 %; otherwise NOR. DCM and MINF form one class, because the concepts hold no regional wall motion. ACDC only (BSA exists only there). Proportion in the same class with Wilson intervals (counts in brackets) and Cohen's κ with cluster-bootstrap intervals, on the merged four-class scale.

| Partition | Compared | Same class | κ |
|---|---|---|---|
| `acdc_dev_oof` | proxy on measured concepts vs proxy on reconstructed concepts | 0.939 [0.873, 0.972] (92/98) | 0.907 [0.833, 0.969] |
| `acdc_dev_oof` | proxy on measured concepts vs `d_model` | 0.745 [0.650, 0.821] (73/98) | 0.646 [0.531, 0.753] |
| `acdc_dev_oof` | proxy on reconstructed concepts vs `d_model` | 0.714 [0.618, 0.794] (70/98) | 0.604 [0.490, 0.716] |
| `acdc_dev_oof` | proxy on measured concepts vs dataset label | 0.765 [0.672, 0.838] (75/98) | 0.678 [0.571, 0.781] |
| `acdc_dev_oof` | proxy on reconstructed concepts vs dataset label | 0.745 [0.650, 0.821] (73/98) | 0.651 [0.548, 0.756] |
| `acdc_dev_oof` | `d_model` vs dataset label | 0.908 [0.835, 0.951] (89/98) | 0.873 [0.791, 0.943] |
| `acdc_test` | proxy on measured concepts vs proxy on reconstructed concepts | 0.960 [0.865, 0.989] (48/50) | 0.939 [0.845, 1.000] |
| `acdc_test` | proxy on measured concepts vs `d_model` | 0.800 [0.670, 0.888] (40/50) | 0.720 [0.579, 0.855] |
| `acdc_test` | proxy on reconstructed concepts vs `d_model` | 0.760 [0.626, 0.857] (38/50) | 0.663 [0.510, 0.807] |
| `acdc_test` | proxy on measured concepts vs dataset label | 0.780 [0.648, 0.872] (39/50) | 0.698 [0.555, 0.831] |
| `acdc_test` | proxy on reconstructed concepts vs dataset label | 0.740 [0.604, 0.841] (37/50) | 0.643 [0.493, 0.793] |
| `acdc_test` | `d_model` vs dataset label | 0.900 [0.786, 0.957] (45/50) | 0.860 [0.737, 0.970] |

Class counts (no case was not classifiable or missing):

| Partition | Source | n | DCM or MINF | HCM | ARV | NOR |
|---|---|---|---|---|---|---|
| `acdc_dev_oof` | proxy on measured concepts | 98 | 36 | 3 | 19 | 40 |
| `acdc_dev_oof` | proxy on reconstructed concepts | 98 | 35 | 3 | 17 | 43 |
| `acdc_dev_oof` | `d_model` | 98 | 38 | 19 | 18 | 23 |
| `acdc_dev_oof` | dataset label | 98 | 39 | 20 | 20 | 19 |
| `acdc_test` | proxy on measured concepts | 50 | 18 | 1 | 10 | 21 |
| `acdc_test` | proxy on reconstructed concepts | 50 | 18 | 1 | 10 | 21 |
| `acdc_test` | `d_model` | 50 | 21 | 8 | 10 | 11 |
| `acdc_test` | dataset label | 50 | 20 | 10 | 10 | 10 |

### 2.2 B33: refit variability of ρ (R2.5)

(i) The five recorded outer-fold transitions, each evaluated on the full partition, beside the frozen final transition.

| Partition | Quantity | Frozen | Fold minimum | Fold maximum | Fold mean | Fold SD |
|---|---|---|---|---|---|---|
| `acdc_test` | ρ | 0.553 | 0.502 | 0.541 | 0.527 | 0.015 |
| `acdc_test` | ρ, ejection fractions | 0.681 | 0.621 | 0.685 | 0.657 | 0.024 |
| `acdc_test` | ρ, volumes and mass | 0.501 | 0.455 | 0.490 | 0.475 | 0.013 |
| `mms_external` | ρ | 0.183 | 0.108 | 0.257 | 0.188 | 0.072 |
| `mms_external` | ρ, ejection fractions | 0.561 | 0.519 | 0.573 | 0.551 | 0.021 |
| `mms_external` | ρ, volumes and mass | 0.032 | −0.068 | 0.130 | 0.043 | 0.095 |
| `mms2_external` | ρ | 0.311 | 0.254 | 0.352 | 0.302 | 0.045 |
| `mms2_external` | ρ, ejection fractions | 0.606 | 0.547 | 0.625 | 0.586 | 0.033 |
| `mms2_external` | ρ, volumes and mass | 0.193 | 0.116 | 0.243 | 0.189 | 0.059 |

(ii) 2,000 refits on cluster-bootstrap draws of `acdc_dev` (seed 20261206): evaluated on the full partition (refit only) and on an independent cluster-bootstrap draw of the partition (nested); percentile intervals, with the median first. All 2,000 replicates were valid in every cell.

| Partition | Quantity | Frozen, evaluation-only interval | Refit only | Nested |
|---|---|---|---|---|
| `acdc_test` | ρ | 0.553 [0.473, 0.619] | 0.506 [0.434, 0.565] | 0.505 [0.396, 0.596] |
| `acdc_test` | ρ, ejection fractions | 0.681 [0.595, 0.742] | 0.630 [0.508, 0.701] | 0.628 [0.462, 0.730] |
| `acdc_test` | ρ, volumes and mass | 0.501 [0.396, 0.591] | 0.459 [0.365, 0.536] | 0.459 [0.317, 0.574] |
| `mms_external` | ρ | 0.183 [0.021, 0.290] | 0.167 [−0.083, 0.328] | 0.173 [−0.142, 0.361] |
| `mms_external` | ρ, ejection fractions | 0.561 [0.531, 0.589] | 0.526 [0.369, 0.623] | 0.527 [0.361, 0.628] |
| `mms_external` | ρ, volumes and mass | 0.032 [−0.199, 0.183] | 0.026 [−0.320, 0.256] | 0.037 [−0.394, 0.292] |
| `mms2_external` | ρ | 0.311 [0.233, 0.382] | 0.267 [0.080, 0.380] | 0.268 [0.063, 0.402] |
| `mms2_external` | ρ, ejection fractions | 0.606 [0.564, 0.646] | 0.549 [0.386, 0.637] | 0.548 [0.376, 0.646] |
| `mms2_external` | ρ, volumes and mass | 0.193 [0.088, 0.290] | 0.161 [−0.093, 0.313] | 0.158 [−0.111, 0.334] |

### 2.3 B34: rule discovery with the out-of-fold decisions as consequent (R2.6)

The out-of-fold decisions agree with the final predictor's decisions on 85 of 98 development cases (0.867). With them as consequent the rulebook is again empty.

| Quantity | Registered (final predictor) | Out-of-fold consequent |
|---|---|---|
| Eligible concepts | 3 (`lv_esv_ml`, `rv_ef_percent`, `lv_myocardial_mass_ed_g`) | 1 (`lv_esv_ml`) |
| Induced rules | 6 | 0 |
| Admitted rules | 0 | 0 |

The 3 candidates of the out-of-fold run all failed the granule-confidence condition (minimum 0.90): `lv_esv_ml=b0of3 -> NOR` 0.408 (20/49); `lv_esv_ml=b1of3 -> MINF` 0.421 (8/19); `lv_esv_ml=b2of3 -> DCM` 0.633 (19/30). Eight of the nine concepts were ineligible for an unstable cut. None of the six registered induced rules reappeared.

### 2.4 B35: leave-one-vendor-out transitions inside M&Ms-1 (R2.8; D55)

Each transition is fitted on three vendors of `mms_external` and evaluated on the fourth, against the mean of the training vendors; the frozen bundle on the same held-out cases is given as context. This is the declared deviation from D37.

| Held-out vendor (cases; training cases) | Arm | ρ | ρ, ejection fractions | ρ, volumes and mass |
|---|---|---|---|---|
| A, Siemens (94; 225) | 57 descriptors | −4.102 [−6.708, −2.459] | 0.492 [0.422, 0.550] | −5.940 [−9.581, −3.648] |
| A, Siemens (94; 225) | 57 descriptors + 3 geometry covariates | −1.397 [−3.868, −0.071] | 0.423 [0.345, 0.489] | −2.125 [−5.577, −0.261] |
| A, Siemens (94; 225) | frozen bundle (context) | 0.004 [−0.514, 0.313] | 0.563 [0.481, 0.628] | −0.220 [−0.945, 0.209] |
| B, Philips (125; 194) | 57 descriptors | 0.369 [0.325, 0.413] | 0.468 [0.398, 0.531] | 0.330 [0.277, 0.383] |
| B, Philips (125; 194) | 57 descriptors + 3 geometry covariates | 0.548 [0.509, 0.586] | 0.450 [0.377, 0.515] | 0.588 [0.545, 0.631] |
| B, Philips (125; 194) | frozen bundle (context) | 0.212 [0.116, 0.296] | 0.627 [0.589, 0.664] | 0.045 [−0.085, 0.166] |
| C, GE (50; 269) | 57 descriptors | 0.377 [0.277, 0.462] | 0.437 [0.386, 0.491] | 0.352 [0.210, 0.474] |
| C, GE (50; 269) | 57 descriptors + 3 geometry covariates | 0.552 [0.509, 0.594] | 0.437 [0.381, 0.493] | 0.599 [0.539, 0.653] |
| C, GE (50; 269) | frozen bundle (context) | 0.325 [0.167, 0.441] | 0.424 [0.359, 0.479] | 0.286 [0.058, 0.448] |
| D, Canon (50; 269) | 57 descriptors | 0.340 [0.256, 0.417] | 0.492 [0.433, 0.542] | 0.280 [0.157, 0.391] |
| D, Canon (50; 269) | 57 descriptors + 3 geometry covariates | 0.531 [0.486, 0.574] | 0.471 [0.408, 0.523] | 0.554 [0.499, 0.609] |
| D, Canon (50; 269) | frozen bundle (context) | 0.276 [0.137, 0.392] | 0.520 [0.462, 0.576] | 0.178 [−0.012, 0.343] |

Difference of the geometry-aware arm from the 57-descriptor arm (paired cluster bootstrap), ρ: A 2.705 [2.268, 3.346]; B 0.179 [0.154, 0.204]; C 0.176 [0.096, 0.267]; D 0.190 [0.128, 0.262].

Vendor A by target (ρ per target): 57 descriptors: `lv_edv_ml` −6.352, `lv_esv_ml` −7.045, `lv_ef_percent` 0.615, `rv_edv_ml` −4.648, `rv_esv_ml` −5.492, `rv_ef_percent` 0.368, `lv_myocardial_mass_ed_g` −6.162; 57 descriptors + 3 geometry covariates: `lv_edv_ml` −0.438, `lv_esv_ml` −7.963, `lv_ef_percent` 0.492, `rv_edv_ml` −0.387, `rv_esv_ml` −1.011, `rv_ef_percent` 0.354, `lv_myocardial_mass_ed_g` −0.824; frozen bundle (context): `lv_edv_ml` −0.244, `lv_esv_ml` −0.753, `lv_ef_percent` 0.601, `rv_edv_ml` −0.147, `rv_esv_ml` −0.017, `rv_ef_percent` 0.525, `lv_myocardial_mass_ed_g` 0.061.

### 2.5 B36: planted-rule positive control of the rule layer (R3.3)

Four rules (P1 low LVEF; P2 high RV EDV; P3 high LV EDV and low LVEF; P4 high LV mass and high wall thickness) were planted in the 98 development rows as a sixth decision class at supports 0.10, 0.20 and 0.30 with 0, 10 and 20 % flipped labels (one replicate without noise, ten with; seed 20261207), and the registered rule pipeline was run unchanged on measured concepts and on the recorded reconstructions: 252 scenarios per arm, 504 fits.

| Arm | Noise | Scenarios | Planted concepts eligible | Planted rule recovered | Partial | False admission | Scenarios with an admitted background rule |
|---|---|---|---|---|---|---|---|
| measured | 0 % | 12 | 1 | 1 | 0 | 0 | 0 |
| measured | 10 % | 120 | 16 | 0 | 0 | 0 | 4 |
| measured | 20 % | 120 | 17 | 0 | 0 | 0 | 3 |
| measured | all | 252 | 34 | 1 | 0 | 0 | 7 |
| reconstructed | 0 % | 12 | 0 | 0 | 0 | 0 | 3 |
| reconstructed | 10 % | 120 | 0 | 0 | 0 | 0 | 7 |
| reconstructed | 20 % | 120 | 0 | 0 | 0 | 0 | 2 |
| reconstructed | all | 252 | 0 | 0 | 0 | 0 | 12 |

The one recovery: P1, support 0.20, noise 0.00, measured arm, Jaccard index 1.00. By rule, the planted concepts were eligible in the measured arm in P1 32 of 63, P2 0 of 63, P3 2 of 63, P4 0 of 63 scenarios and in the reconstructed arm in none. Eligible concepts per scenario (any concept): measured 0: 71, 1: 162, 2: 17, 3: 2; reconstructed 0: 79, 1: 111, 2: 50, 3: 12.

### 2.6 B37: uncertainty against large concept errors by stratum (R3.6a)

AUROC of the uncertainty (1 − maximum softmax probability) for a large primary-target error, within the decided class and within the size tertile of each partition; cluster-bootstrap intervals. NE: not estimable under the registered minimum stratum size (the point value is shown without an interval).

| Partition | Stratum | AUROC | n (large errors) |
|---|---|---|---|
| `acdc_test` | all cases | 0.340 [0.177, 0.514] | 50 (18) |
| `acdc_test` | decided DCM | 0.056 (NE) | 9 (6) |
| `acdc_test` | decided HCM | 0.600 (NE) | 8 (3) |
| `acdc_test` | decided MINF | 0.111 (NE) | 12 (3) |
| `acdc_test` | decided NOR | 0.556 (NE) | 11 (2) |
| `acdc_test` | decided RV | 0.542 (NE) | 10 (4) |
| `acdc_test` | size tertile, lower | 0.404 (NE) | 17 (4) |
| `acdc_test` | size tertile, middle | 0.417 (NE) | 16 (4) |
| `acdc_test` | size tertile, upper | 0.443 (NE) | 17 (10) |
| `mms_external` | all cases | 0.410 [0.350, 0.477] | 319 (207) |
| `mms_external` | decided DCM | 0.328 [0.074, 0.613] | 24 (17) |
| `mms_external` | decided HCM | 0.449 [0.298, 0.602] | 62 (39) |
| `mms_external` | decided MINF | 0.495 [0.279, 0.702] | 34 (21) |
| `mms_external` | decided NOR | 0.388 [0.306, 0.473] | 186 (122) |
| `mms_external` | decided RV | 0.400 (NE) | 13 (8) |
| `mms_external` | size tertile, lower | 0.449 [0.338, 0.566] | 107 (62) |
| `mms_external` | size tertile, middle | 0.426 [0.320, 0.537] | 106 (58) |
| `mms_external` | size tertile, upper | 0.347 [0.211, 0.493] | 106 (87) |
| `mms2_external` | all cases | 0.377 [0.299, 0.457] | 180 (80) |
| `mms2_external` | decided DCM | 0.287 [0.093, 0.522] | 24 (11) |
| `mms2_external` | decided HCM | 0.321 (NE) | 19 (7) |
| `mms2_external` | decided MINF | 0.375 [0.147, 0.633] | 21 (5) |
| `mms2_external` | decided NOR | 0.531 [0.394, 0.656] | 71 (37) |
| `mms2_external` | decided RV | 0.274 [0.122, 0.437] | 45 (20) |
| `mms2_external` | size tertile, lower | 0.324 [0.198, 0.467] | 60 (24) |
| `mms2_external` | size tertile, middle | 0.404 [0.256, 0.550] | 60 (27) |
| `mms2_external` | size tertile, upper | 0.389 [0.249, 0.535] | 60 (29) |

Mechanism check: the Spearman correlation of classifier confidence with the distance of the measured concepts from the development mean, and the AUROC of that distance for a large error.

| Partition | Spearman, confidence vs distance | AUROC, distance for a large error |
|---|---|---|
| `acdc_test` | 0.588 [0.353, 0.761] | 0.792 [0.657, 0.907] |
| `mms_external` | 0.228 [0.119, 0.329] | 0.604 [0.540, 0.667] |
| `mms2_external` | 0.433 [0.305, 0.551] | 0.565 [0.478, 0.651] |

## 3. What the tables show (descriptive; no registered reading)

1. **B32.** The proxy gives nearly the same class on measured and on reconstructed concepts (0.939 and 0.960). It agrees with the dataset label on 0.765 and 0.780 of the cases, and with `d_model` on 0.745 and 0.800; `d_model` agrees with the label on 0.908 and 0.900. The proxy assigns HCM to 3 of 98 and 1 of 50 cases (labels: 20 and 10) and NOR to 40 and 21 (labels: 19 and 10); it has no wall-thickness criterion.
2. **B33.** On `acdc_test` the nested interval of ρ stays above 0.10 (0.396 to 0.596). On `mms2_external` the refit-only and nested lower bounds of ρ are 0.080 and 0.063, below the value 0.10 of the H3 criterion; for the ejection fractions they are 0.386 and 0.376. The recorded H3 verdict is conditional on the frozen bundle, as registered, and is unchanged. In every partition and quantity the frozen estimate lies above the median of the refits. The spread over the five fold transitions is largest on `mms_external` (ρ from 0.108 to 0.257).
3. **B34.** The rulebook stays empty with the out-of-fold consequent; fewer concepts are eligible (1 against 3) and no rule is induced (0 against 6).
4. **B35.** With Philips, GE or Canon held out, the transitions fitted inside M&Ms-1 reach ρ from 0.340 to 0.377 on the 57 descriptors and from 0.531 to 0.552 with the three geometry covariates. With Siemens held out both fail (ρ −4.102 and −1.397), through the volumes and mass; the ejection fractions keep 0.492 and 0.423. The frozen bundle is also weakest on the Siemens cases (0.004).
5. **B36.** The rule layer recovered the planted rule in 1 of 252 scenarios on measured concepts and in none of 252 on reconstructed concepts, also without label noise. The planted concepts passed the eligibility screen in 34 of 252 scenarios on measured concepts and in none on reconstructed concepts. No planted-class rule was admitted falsely; a background rule was admitted in 7 and 12 scenarios.
6. **B37.** The recorded AUROC values are reproduced exactly. The AUROC stays below 0.5 in every size tertile of both external cohorts and in most decided classes; the intervals exclude 0.5 for decided NOR on `mms_external`, decided RV on `mms2_external`, the upper tertile of `mms_external` and the lower tertile of `mms2_external`. No stratum of `acdc_test` is estimable. Confidence rises with the distance from the development mean in all three partitions, and that distance ranks large errors above chance on `acdc_test` and `mms_external` (0.792 and 0.604); on `mms2_external` the interval includes 0.5.

## 4. Notes

1. **One run.** Each analysis ran once under the tag; nothing was rerun, tuned or selected. A further analysis of any of these questions needs a new dated amendment.
2. **Warnings.** B35 printed pandas performance warnings (a fragmented data frame); they do not concern the values.
3. **Not exported.** Per-case files, fitted models (B34, B35), cut files and the empty rulebook stay in the run root.
