> Public edition of `manuscript/article/tables/v606/README.md` of the authors' development repository (commit `a2cf3810d981`); operational details are replaced as listed in [EDITIONS.md](../../../protocol/registration/EDITIONS.md).

# Evidence pack: post-freeze exploratory block B32–B37 (v6.0.6)

This folder holds the aggregate outputs of run `v6-postfreeze-20261207-2231`, the post-freeze block B32–B37. The block is exploratory and post hoc (label `EXPLORATORY_POST_HOC`): it ran under the signed amendment tag `protocol-v6.0.6` (code commit `86af730`, clean tree) and read the frozen run `v6-replication-20261003-1241` and the B10–B22 run `v6-postfreeze-20261028-0201` read-only. It does not replace or change the recorded results of the v6.0.1 freeze in `../v601/` or the packs [`../v602/`](../../v6.0.2/tables/README.md), [`../v603/`](../../v6.0.3/tables/README.md) and [`../v604/`](../../v6.0.4/tables/README.md); nothing here is confirmatory, and no analysis has a reading.
- Written on 2026-12-07 by `manuscript/scripts/export_v606_evidence_pack.py` from the run root `artifacts/v6-postfreeze-20261207-2231/postfreeze/` (Docker volume `artifacts`).
- `provenance.json` gives, for every file, its run-relative source path(s) and their SHA-256, the code commit and `code_dirty` of each analysis, and the identifier-scan result.
- `SHA256SUMS` lists every file; `sha256sum -c SHA256SUMS` run here must report every file OK.

**Contents** (rows in brackets). Tables are verbatim CSV copies of the run's parquet tables (same columns and rows, full float precision, empty cell = not recorded). `summaries.json` holds each `summary.json` without its lists of rows, which repeat the tables.
- **B32**: a proxy of the published ACDC diagnostic criteria on measured and reconstructed concepts.
  - `b32_proxy_class_counts.csv` (8): class counts of rule(B), rule(B-hat), d_model and the dataset label on the merged four-class scale (DCM|MINF, HCM, ARV, NOR) per partition, with the cases not classifiable and the cases missing.
  - `b32_proxy_crosstab.csv` (192): cross-tabulation of each pair of sources on the merged four-class scale per partition (scored cases).
  - `b32_proxy_agreement.csv` (12): proportion of cases in the same class (Wilson interval) and Cohen's kappa (cluster-bootstrap interval) per pair of sources and partition, with the cases not scored.
- **B33**: refit variability of rho.
  - `b33_fold_rho_table.csv` (99): rho, rho_volumes and rho_EF of the frozen final transition and of each of the five recorded outer-fold transitions per partition, with paired cluster-bootstrap intervals and differences from the frozen final transition.
  - `b33_fold_rho_spread.csv` (9): minimum, maximum, mean and SD of the five outer-fold estimates per partition and family.
  - `b33_refit_bootstrap_table.csv` (9): the nested bootstrap: percentile intervals of the refit-only and of the refit-crossed-with-evaluation estimates per partition and family, beside the frozen estimate and its evaluation-only interval.
  - `b33_refit_replicates.csv` (18000): the estimates of every replicate of the nested bootstrap (refit only and crossed) per partition and family.
- **B34**: rule discovery and admission with the out-of-fold decisions as consequent.
  - `b34_candidate_ledger.csv` (3): every candidate rule of the rule layer with the out-of-fold decisions as consequent, with the conditions it met and the first condition it failed.
  - `b34_rejection_counts_by_reason.csv` (1): the number of candidates per first failed condition.
  - `b34_rule_comparison.csv` (6): every rule identity induced or admitted by the registered d_model rulebook or by the out-of-fold-consequent rule layer, with its status in each (no anchors).
  - `b34_cuts_comparison.csv` (9): the cuts of each candidate concept, registered against out-of-fold consequent.
  - `b34_eligibility_comparison.csv` (9): the semantic eligibility of each candidate concept, registered against out-of-fold consequent, with the eligibility statistics.
- **B35**: leave-one-vendor-out transitions inside M&Ms-1.
  - `b35_vendor_folds.csv` (4): the four vendor folds of mms_external with their training and held-out counts and whether each was evaluated (a held-out vendor with fewer than 20 clusters is not reported).
  - `b35_lovo_rho_table.csv` (60): rho, rho_volumes and rho_EF per held-out vendor for the formal-57 and the 57 + 3 leave-one-vendor-out transitions and the frozen bundle, with paired cluster-bootstrap intervals and differences from the formal-57 arm.
  - `b35_lovo_rho_targets.csv` (84): the per-target ratios rho_j per held-out vendor and arm.
- **B36**: planted-rule positive control of the rule layer.
  - `b36_planted_thresholds.csv` (18): the thresholds of each planted rule and support on the measured B of the gate rows, with the number of planted rows.
  - `b36_scenario_table.csv` (504): per planted rule, support, noise, replicate and arm: recovery, partial recovery, false and background admissions and the Jaccard index of the covered rows.
  - `b36_recovery_summary.csv` (72): per planted rule, support, noise and arm: the recovery proportion (Wilson interval) and the proportion of replicates with any false admission.
- **B37**: uncertainty against large concept errors, by stratum.
  - `b37_stratum_auroc_table.csv` (27): AUROC of uncertainty for any large primary-target error per partition, overall, by decided class and by size tertile, with cluster-bootstrap intervals (a point estimate only below 20 cases).
  - `b37_mechanism_table.csv` (6): Spearman correlation of classifier confidence with the distance from the development mean, and the AUROC of that distance for any large error, per partition, with cluster-bootstrap intervals.
  - `b37_reproduction_table.csv` (3): the reproduced B17 development thresholds and unstratified AUROC beside the recorded ones.

**Identifier scan.** Before writing, all 25 files of this pack were checked against all 1358 case, patient and cluster identifiers of the frozen run's contracts (ACDC, M&Ms-1 and M&Ms-2) and the anchors of the rulebook frozen by B34, as whole tokens, ignoring case: no identifier occurs, and no file has an identifier column.

**Rules:**
- **Never edit these files.** They are evidence, not manuscript text. They change only by rerunning the script on the recorded run; a new run needs an owner decision.
- **Exploratory, post hoc.** Every number from this pack is reported as exploratory post hoc evidence (`EXPLORATORY_POST_HOC`) beside, never instead of, the v6.0.1 results.
- **Aggregates only.** No per-case file, fitted model, cut file or rulebook is exported, nor any per-analysis `provenance.json`.
- Copy each value exactly as recorded and record its source file in `source_map.md`.

**Regenerate** (from the repository root; in Git Bash prefix `MSYS_NO_PATHCONV=1`):

```
docker compose run --rm -T tmmri python manuscript/scripts/export_v606_evidence_pack.py --run-id v6-postfreeze-20261207-2231
```
