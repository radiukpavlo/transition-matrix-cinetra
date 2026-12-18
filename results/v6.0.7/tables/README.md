> Public edition of `manuscript/article/tables/v607/README.md` of the authors' development repository (commit `a2cf3810d981`); operational details are replaced as listed in [EDITIONS.md](../../../protocol/registration/EDITIONS.md).

# Evidence pack: post-freeze exploratory block B38 (v6.0.7)

This folder holds the aggregate outputs of run `v6-postfreeze-20261208-1150`, the post-freeze block B38: what drives the leave-one-vendor-out folds of B35. B38 is exploratory, post hoc and descriptive (label `EXPLORATORY_POST_HOC`): it ran under the signed amendment tag `protocol-v6.0.7` (code commit `e87d46f`, clean tree), fitted nothing, and read the frozen run `v6-replication-20261003-1241` and the B35 outputs of `v6-postfreeze-20261207-2231` read-only, after reproducing the recorded B35 values from its fold transitions. It does not replace or change the recorded results of the v6.0.1 freeze in `../v601/` or the packs [`../v602/`](../../v6.0.2/tables/README.md), [`../v603/`](../../v6.0.3/tables/README.md), [`../v604/`](../../v6.0.4/tables/README.md) and [`../v606/`](../../v6.0.6/tables/README.md); nothing here is confirmatory, and B38 has no reading.
- Written on 2026-12-08 by `manuscript/scripts/export_v607_evidence_pack.py` from the run root `artifacts/v6-postfreeze-20261208-1150/postfreeze/` (Docker volume `artifacts`).
- `provenance.json` gives, for every file, its run-relative source path(s) and their SHA-256, the code commit and `code_dirty`, and the identifier-scan result.
- `SHA256SUMS` lists every file; `sha256sum -c SHA256SUMS` run here must report every file OK.

**Contents** (rows in brackets). Tables are verbatim CSV copies of the run's parquet tables (same columns and rows, full float precision, empty cell = not recorded). `summaries.json` holds the `summary.json` without its lists of rows, which repeat the tables.
- **B38**: what drives the leave-one-vendor-out folds of B35.
  - `b38_reproduction_table.csv` (532): the recorded B35 fold counts, point estimates (rho, rho_volumes, rho_EF, rho_j) and interval bounds beside the values recomputed from the recorded B35 fold transitions, with the absolute difference (tolerance 1e-12).
  - `b38_error_concentration.csv` (120): per held-out vendor, arm, primary target and family: the share of the summed standardized error carried by the 1, 5 and 10 cases with the largest error, the mean, median and maximum standardized error of model and null, rho and the median ratio.
  - `b38_out_of_range_counts.csv` (96): per held-out vendor and arm: the cases with a prediction outside the D49 bounds, per primary target and in any primary target (Wilson interval).
  - `b38_clipped_rho_table.csv` (108): per held-out vendor and arm: rho, rho_volumes and rho_EF unclipped and with the predictions clipped to the D49 bounds, with paired cluster-bootstrap intervals and the difference clipped minus unclipped.
  - `b38_extrapolation_summary.csv` (8): per held-out vendor and input group (57 descriptors, 3 geometry covariates): the median and maximum number of inputs outside the range of the training vendors and the proportion of cases with at least one (Wilson interval).
  - `b38_extrapolation_inputs.csv` (26): per held-out vendor and input group: at most five inputs with the largest proportion of cases outside the range of the training vendors (names, counts and proportions).
  - `b38_geometry_by_vendor.csv` (15): median, minimum and maximum of the three geometry covariates per vendor of mms_external and on the acdc_dev fit rows.

**Identifier scan.** Before writing, all 11 files of this pack were checked against all 1358 case, patient and cluster identifiers of the frozen run's contracts (ACDC, M&Ms-1 and M&Ms-2), as whole tokens, ignoring case: no identifier occurs, and no file has an identifier column.

**Rules:**
- **Never edit these files.** They are evidence, not manuscript text. They change only by rerunning the script on the recorded run; a new run needs an owner decision.
- **Exploratory, post hoc.** Every number from this pack is reported as exploratory post hoc evidence (`EXPLORATORY_POST_HOC`) beside, never instead of, the v6.0.1 results.
- **Aggregates only.** No per-case file, fitted model or B35 input is exported, nor the per-analysis `provenance.json`.
- Copy each value exactly as recorded and record its source file in `source_map.md`.

**Regenerate** (from the repository root; in Git Bash prefix `MSYS_NO_PATHCONV=1`):

```
docker compose run --rm -T tmmri python manuscript/scripts/export_v607_evidence_pack.py --run-id v6-postfreeze-20261208-1150
```
