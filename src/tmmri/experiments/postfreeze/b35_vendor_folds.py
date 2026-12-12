"""B35: leave-one-vendor-out transitions inside M&Ms-1 (``configs/exploratory_postfreeze_v606.yaml`` analyses.B35;
SPECIFICATION.md 6.0.6 Section 13.10; Decision D55, which supersedes D37 for B35 only; no reading).

* **Folds.**  The non-critical-QC ``mms_external`` rows with a recorded vendor (``contracts/cohort_MMS.parquet``) form one
  fold per vendor: fitted on the other vendors, evaluated on the held-out vendor.  Rows without a vendor are counted
  and left out.
* **Fits** (``statistics.b35_leave_one_vendor_out``).  ``ridge_typed_formal57_lovo`` (the 57 formal descriptors) and
  ``ridge_typed_formal57_plus_geometry3_lovo`` (plus the three B12 geometry covariates from the staging manifest,
  hash-checked against ``build-semantics:MMS``), each with :func:`tmmri.transition_fit.fit_transition_v6` and the frozen
  ``configs/transition.yaml`` on the training vendors' rows: typed transforms, winsorization and standardization fitted
  on them, lambda per target by cross-validation over inner folds assigned by the SHA-256 of the salt and the
  ``cluster_id``.  The null is the training vendors' mean per target and s_j their SD.  Every fold model and null is
  written and hashed (``FROZEN.json``) before any held-out vendor is evaluated, and the evaluation reads them back from
  the hashed files.
* **Estimates.**  Per held-out vendor: rho, rho_volumes and rho_EF of both arms and of the frozen bundle on the same
  rows (recorded B-hat against the development-mean null, as context), with the paired cluster bootstrap of the lane and
  differences from ``ridge_typed_formal57_lovo``; rho_j per target.  A held-out vendor with fewer than
  ``min_clusters`` clusters is not reported (counts only).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .b12_geometry import COVARIATES, geometry, staging_geometry
from .b25_pooled_admission import fold_assignment
from .common import COMMAND, clean, formal_a, included_partitions, load_partition, write_json
from .estimates import families, paired_rho, rho_rows
from .lane_v603 import check_frozen, freeze
from .lane_v604 import identifier_tokens, write_checked_json, write_checked_table
from .lane_v606 import require_registered

ANALYSIS = "B35"
FORMAL = "ridge_typed_formal57_lovo"
GEOMETRY = "ridge_typed_formal57_plus_geometry3_lovo"
BUNDLE = "frozen_bundle"
NOT_REPORTED = "NOT_REPORTED_BELOW_MIN_CLUSTERS"


def inner_folds(clusters: pd.Series, salt: str, n_folds: int) -> np.ndarray:
    """Inner-fold label of every row: its cluster's fold under :func:`fold_assignment` (salt + cluster_id)."""

    assignment = fold_assignment(clusters.astype(str).tolist(), salt, n_folds)
    return np.array([assignment[str(c)] for c in clusters], dtype=int)


def run(pctx: Any) -> dict[str, Any]:
    from ...formal_features import formal_descriptor_names
    from ...transition_fit import TransitionModel, fit_transition_v6
    from .common import dev_reference

    acfg = pctx.analysis_cfg(ANALYSIS)
    out = pctx.out_dir(ANALYSIS)
    study = pctx.study
    require_registered(pctx, ANALYSIS, [FORMAL, GEOMETRY])
    if [str(p) for p in acfg["partitions"]] != ["mms_external"]:
        raise ValueError(f"{ANALYSIS}: the folds lie inside mms_external only (D55), got {acfg['partitions']}")
    stats = pctx.lane_cfg["statistics"]
    cfg = dict(stats["b35_leave_one_vendor_out"])
    min_cases, min_clusters = int(stats["min_cases_per_stratum"]), int(cfg["min_clusters"])
    fams = families(pctx.lane_cfg)
    targets = fams["rho"]
    splits, skipped = included_partitions(pctx, ["mms_external"], f"{COMMAND} {ANALYSIS}")
    fold_rows, rho_frames, target_rows, frozen_records, files, tokens = [], [], [], {}, [], set()
    n_without_vendor = 0
    if splits:
        part = load_partition(pctx, "mms_external")
        tokens |= identifier_tokens(part.ids)
        cohort = pctx.read_parquet("contracts/cohort_MMS.parquet").set_index("sample_id")
        cohort.index = cohort.index.astype(str)
        vendor = cohort[str(cfg["group"])].reindex(part.ids)
        vendor_name = cohort["vendor_name"].reindex(part.ids) if "vendor_name" in cohort.columns else vendor
        has_vendor = vendor.notna().to_numpy()
        n_without_vendor = int((~has_vendor).sum())
        ids = [s for s, ok in zip(part.ids, has_vendor) if ok]
        vendor = vendor.loc[ids].astype(str)
        names = formal_descriptor_names()
        a = formal_a(pctx, "MMS").reindex(ids)[names].to_numpy(dtype=float)
        b_raw = pctx.read_parquet("semantics/B_MMS.parquet").set_index("sample_id")
        b_raw.index = b_raw.index.astype(str)
        geo = geometry(b_raw, staging_geometry(pctx, "MMS"), ids)[list(COVARIATES)].to_numpy(dtype=float)
        designs = {FORMAL: a, GEOMETRY: np.column_stack([a, geo])}
        columns = {FORMAL: list(names), GEOMETRY: [*names, *COVARIATES]}
        all_targets = study.transition_targets()
        clusters = part.clusters.reindex(ids).astype(str)
        _, dev_mean = dev_reference(pctx)
        vendors = sorted(vendor.unique())
        # 1. Fit and freeze every fold model and null before any held-out vendor is evaluated.
        for v in vendors:
            train = np.flatnonzero(vendor.to_numpy() != v)
            tr_ids = [ids[i] for i in train]
            folds = inner_folds(clusters.iloc[train], str(cfg["inner_fold_salt"]), int(cfg["inner_folds"]))
            b_rows = b_raw.loc[tr_ids].reset_index()
            numeric = b_rows[targets].apply(pd.to_numeric, errors="coerce")
            null = {"mean": numeric.mean().to_dict(), "sd": numeric.std(ddof=1).to_dict()}
            mdir = out / "models" / f"vendor_{v}"
            mdir.mkdir(parents=True, exist_ok=True)
            written, lambdas = [write_json(null, mdir / "null.json", pctx)], {}
            for est, x in designs.items():
                model = fit_transition_v6(x[train], b_rows, all_targets, study.transition, study.registry, folds, representation=est)
                written.append(write_json(model.to_dict(), mdir / f"{est}.json", pctx))
                lambdas[est] = {"lambdas": dict(model.lambdas), "excluded": dict(model.excluded), "n_fit_rows": int(model.n_fit_rows)}
            frozen_records[v] = freeze(pctx, mdir, written, {"held_out_vendor": v, "fit": "mms_external, training vendors (D55)",
                                                             "n_train_rows": len(tr_ids), "n_train_clusters": int(clusters.iloc[train].nunique()),
                                                             "inner_fold_sizes": {int(k): int(n) for k, n in zip(*np.unique(folds, return_counts=True))},
                                                             "columns": columns, "fits": lambdas})
            files += [*written, mdir / "FROZEN.json"]
        # 2. Evaluate each held-out vendor once, from the hashed files.
        for v in vendors:
            test = np.flatnonzero(vendor.to_numpy() == v)
            te_ids = [ids[i] for i in test]
            n_clusters = int(clusters.iloc[test].nunique())
            base = {"held_out_vendor": v, "vendor_name": str(vendor_name.loc[te_ids[0]]) if te_ids else None, "n_train_rows": len(ids) - len(te_ids),
                    "n_test_rows": len(te_ids), "n_test_clusters": n_clusters}
            if n_clusters < min_clusters:
                fold_rows.append({**base, "status": NOT_REPORTED, "reason": f"fewer than {min_clusters} clusters"})
                continue
            mdir = out / "models" / f"vendor_{v}"
            check_frozen(mdir, frozen_records[v])
            null = json.loads((mdir / "null.json").read_text(encoding="utf-8"))
            index = pd.Index(te_ids)
            null_lovo = pd.DataFrame([pd.Series(null["mean"])[targets]] * len(te_ids), index=index)
            null_dev = pd.DataFrame([dev_mean[targets]] * len(te_ids), index=index)
            arms = {}
            for est, x in designs.items():
                model = TransitionModel.from_dict(json.loads((mdir / f"{est}.json").read_text(encoding="utf-8")))
                arms[est] = (model.predict(x[test], index=index), null_lovo)
            arms[BUNDLE] = (part.bhat.reindex(te_ids), null_dev)
            result = paired_rho(part.observed(targets).reindex(te_ids), arms, pd.Series(null["sd"]), fams, units=part.units, clusters=part.clusters,
                                boot=pctx.boot, study=study, min_cases=min_cases, reference=FORMAL)
            fold_rows.append({**base, "status": "EVALUATED", "reason": None})
            rho_frames.append(rho_rows(result, held_out_vendor=v))
            for arm, entry in result["arms"].items():
                for t in targets:
                    r = entry["rho_j"][t]
                    target_rows.append({"held_out_vendor": v, "arm": arm, "target": t, "rho_j": r.get("estimate"), "ci_lower": r.get("ci_lower"),
                                        "ci_upper": r.get("ci_upper"), "status": r.get("status"), "n_scored": entry["n_scored"][t]})
    paths = {"folds": out / "vendor_folds.parquet", "rho": out / "lovo_rho_table.parquet", "targets": out / "lovo_rho_targets.parquet",
             "summary": out / "summary.json"}
    write_checked_table(pd.DataFrame(fold_rows), paths["folds"], pctx, tokens)
    write_checked_table(pd.concat(rho_frames, ignore_index=True) if rho_frames else pd.DataFrame(), paths["rho"], pctx, tokens)
    write_checked_table(pd.DataFrame(target_rows), paths["targets"], pctx, tokens)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "decision": "D55", "folds": acfg["folds"],
                     "estimators": acfg["estimators"], "reference_arm": acfg["reference_arm"], "settings": cfg, "n_without_vendor": n_without_vendor,
                     "frozen": {v: {k: r for k, r in rec.items() if k != "files"} for v, rec in frozen_records.items()}, "included": splits,
                     "not_executed": skipped, "rows": fold_rows})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), [*files, *paths.values()],
                          {"included": splits, "not_executed": skipped, "n_folds": len(frozen_records), "reading": None})
    return {"included": splits, "not_executed": skipped, "n_folds": len(frozen_records)}
