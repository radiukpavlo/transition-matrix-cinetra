"""B38: what drives the leave-one-vendor-out folds of B35 (``configs/exploratory_postfreeze_v607.yaml`` analyses.B38;
SPECIFICATION.md 6.0.7 Section 13.11; Decisions D60-D63; descriptive, no reading).

* **Source** (D60).  B38 fits nothing.  It reads the B35 fold transitions and nulls of the B32-B37 run
  (``postfreeze/B35/models/vendor_<v>/``) through the lane's hash check, and rebuilds the folds, rows and designs
  exactly as B35 does (non-critical-QC ``mms_external`` rows with a recorded vendor; the 57 formal descriptors and the
  three B12 geometry covariates).  The bootstrap, the target families and the fold settings of the lane must equal those
  in the B35 provenance record.
* **Reproduction** (D60).  Before any diagnostic: the fold counts equal ``vendor_folds``, and per evaluated fold and arm
  the point estimates of rho, rho_volumes, rho_EF and rho_j lie within ``statistics.reproduction_tolerance`` of
  ``lovo_rho_table`` and ``lovo_rho_targets``; after the bootstrap of (b), the unclipped interval bounds as well.  Any
  difference refuses (BundleError, exit 7) before anything is written.
* **(a) Error concentration** (D61).  Standardized error |B-hat - B| / s_j (s_j: the training vendors' SD of the fold, as
  B35) on the cells scored by rho_j; per case (each patient once) and, for a family, the mean over its scored targets.
  Per target and family: the share of the summed error carried by the 1, 5 and 10 cases with the largest error, the
  mean, median and maximum error of model and null, rho as recomputed and the median ratio
  1 - median(model) / median(null) (family: the mean over its targets with the estimability rule of rho).
* **(b) Out-of-range predictions** (D61).  The D49 bounds (inclusive): the cases with any primary target outside them and
  the counts per target (:func:`tmmri.experiments.postfreeze.b31_plausibility.bounds_rows`); rho, rho_volumes and
  rho_EF with every prediction clipped to them (:func:`~tmmri.experiments.postfreeze.b31_plausibility.clip`), beside the
  unclipped values, with the paired cluster bootstrap of B35 and the difference clipped minus unclipped.
* **(c) Extrapolation** (D61).  Range of an input: minimum and maximum of its finite values on the training vendors'
  rows of the fold.  Per held-out case the number of descriptors and, separately, of geometry covariates outside it;
  per fold the median and maximum count, the proportion of cases with at least one (Wilson) and the at most
  ``statistics.top_inputs`` inputs per group with the largest proportion above zero.
* **(d) Geometry** (D61).  Median, minimum and maximum of the three geometry covariates per vendor and on the
  ``acdc_dev`` fit rows (frozen B and the hash-checked staging manifest, as B12; a manifest that is not held is reported
  as not held).

Aggregates only: no output carries a case or subject identifier or a per-case row.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

from ...metrics import _cluster_codes
from .b12_geometry import COVARIATES, geometry, staging_geometry
from .b31_plausibility import bounds_rows, clip
from .b35_vendor_folds import BUNDLE, FORMAL, GEOMETRY, NOT_REPORTED
from .common import COMMAND, clean, dev_reference, formal_a, included_partitions, load_partition
from .estimates import families, min_estimable, paired_rho
from .lane_v603 import check_frozen
from .lane_v604 import half_up, identifier_tokens, proportion, write_checked_json, write_checked_table

ANALYSIS = "B38"
SOURCE = "B35"
ARMS = (FORMAL, GEOMETRY, BUNDLE)
DESCRIPTORS = "descriptors57"
GEOMETRY_GROUP = "geometry3"
DEVELOPMENT = "acdc_dev"
NOT_HELD = "NOT_HELD"
SAME_STATISTICS = ("bootstrap", "min_cases_per_stratum", "primary_targets", "ef_targets", "volume_targets")
POINT_ONLY = 2 ** 62                    # min_cases of paired_rho for point estimates only: no row set reaches it, so no replicate is drawn


# ----------------------------------------------------------------------------------------------- pure helpers


def unit_means(values: np.ndarray, units: np.ndarray) -> np.ndarray:
    """Per weighting unit (patient, in the order of :func:`tmmri.metrics._cluster_codes`) the mean of the finite
    entries of ``values``; NaN for a unit without one."""

    codes, n = _cluster_codes(units, len(values))
    ok = np.isfinite(values)
    sums = np.bincount(codes[ok], weights=values[ok], minlength=n)
    counts = np.bincount(codes[ok], minlength=n)
    out = np.full(n, np.nan)
    out[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return out


def top_shares(errors: np.ndarray, top: Iterable[int]) -> dict[str, float | None]:
    """Share of the summed finite ``errors`` carried by the k largest, for each k of ``top`` (all of them when fewer
    than k); None without a positive sum."""

    v = np.sort(np.asarray(errors, dtype=float)[np.isfinite(errors)])[::-1]
    total = float(v.sum())
    return {f"share_top{int(k)}": (float(v[: int(k)].sum() / total) if v.size and total > 0 else None) for k in top}


def median_ratio(err_model: np.ndarray, err_null: np.ndarray) -> float:
    """1 - median(model error) / median(null error) over the entries where both are finite (NaN when the null median is
    not above zero or nothing is scored)."""

    both = np.isfinite(err_model) & np.isfinite(err_null)
    if not both.any():
        return float("nan")
    z = float(np.median(err_null[both]))
    return 1.0 - float(np.median(err_model[both])) / z if z > 0 else float("nan")


def _stat(values: np.ndarray, fn: Any) -> float | None:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    return float(fn(v)) if v.size else None


def _family_mean(values: Iterable[float], need: int) -> float | None:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return float(v.mean()) if v.size >= need and v.size else None


def standardized_errors(y_true: pd.DataFrame, pred: pd.DataFrame, null: pd.DataFrame, sd: pd.Series, targets: list[str],
                        units: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """(model, null) standardized errors |B-hat - B| / s_j per unit (rows) and target (columns) on the cells scored by
    rho_j (prediction, null and measured value finite); NaN elsewhere and for a target without a positive s_j."""

    idx = y_true.index
    t = y_true.reindex(columns=targets).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    p = pred.reindex(index=idx, columns=targets).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    z = null.reindex(index=idx, columns=targets).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    s = np.array([float(sd.get(c, np.nan)) for c in targets])
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    em, en = np.abs(p - t), np.abs(z - t)
    both = np.isfinite(em) & np.isfinite(en)
    em, en = np.where(both, em / s, np.nan), np.where(both, en / s, np.nan)
    u = units.reindex(idx).to_numpy(dtype=object)
    return (np.column_stack([unit_means(em[:, j], u) for j in range(len(targets))]),
            np.column_stack([unit_means(en[:, j], u) for j in range(len(targets))]))


def concentration_rows(um: np.ndarray, un: np.ndarray, targets: list[str], fams: Mapping[str, list[str]], need: Mapping[str, int],
                       arm_result: Mapping[str, Any], top: Iterable[int]) -> list[dict[str, Any]]:
    """(a) per target and family: shares of the k largest model errors, mean, median and maximum error of model and null,
    rho (from ``arm_result``) and the median ratio."""

    top = [int(k) for k in top]
    rows, ratio = [], {}

    def row(level: str, name: str, m: np.ndarray, z: np.ndarray, rho: Any, rho_median: Any, n_estimable: Any) -> dict[str, Any]:
        scored = np.isfinite(m) & np.isfinite(z)
        return {"level": level, "name": name, "n_scored": int(scored.sum()), "mean_error": _stat(m[scored], np.mean),
                "mean_error_null": _stat(z[scored], np.mean), "median_error": _stat(m[scored], np.median),
                "median_error_null": _stat(z[scored], np.median), "max_error": _stat(m[scored], np.max), **top_shares(m[scored], top),
                "rho": rho, "rho_median": rho_median, "n_estimable": n_estimable}

    for j, t in enumerate(targets):
        ratio[t] = median_ratio(um[:, j], un[:, j])
        rows.append(row("target", t, um[:, j], un[:, j], (arm_result["rho_j"].get(t) or {}).get("estimate"),
                        ratio[t] if np.isfinite(ratio[t]) else None, None))
    for f, fam in fams.items():
        cols = [targets.index(c) for c in fam]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)          # a case without a scored target of the family
            fm, fz = np.nanmean(um[:, cols], axis=1), np.nanmean(un[:, cols], axis=1)
        fm, fz = np.where(np.isfinite(fz), fm, np.nan), np.where(np.isfinite(fm), fz, np.nan)
        rho_median = _family_mean([ratio[c] for c in fam], need[f])
        rows.append(row("family", f, fm, fz, (arm_result["rho"].get(f) or {}).get("estimate"), rho_median,
                        int(sum(np.isfinite(ratio[c]) for c in fam))))
    return rows


def input_ranges(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Minimum and maximum of the finite values of each column (NaN for a column without one)."""

    x = np.asarray(x_train, dtype=float)
    finite = np.isfinite(x)
    lo = np.where(finite, x, np.inf).min(axis=0, initial=np.inf)
    hi = np.where(finite, x, -np.inf).max(axis=0, initial=-np.inf)
    has = finite.any(axis=0)
    return np.where(has, lo, np.nan), np.where(has, hi, np.nan)


def extrapolation(x_train: np.ndarray, x_test: np.ndarray, names: list[str]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """(c) per held-out row the number of inputs outside [min, max] of the finite training values (a non-finite value or
    an input without a finite training value is not counted), and per input the counts."""

    lo, hi = input_ranges(x_train)
    x = np.asarray(x_test, dtype=float)
    finite = np.isfinite(x)
    known = np.isfinite(lo) & np.isfinite(hi)
    below = finite & known & (x < np.where(known, lo, 0.0))
    above = finite & known & (x > np.where(known, hi, 0.0))
    outside = below | above
    per_input = [{"input": n, "n_finite": int(finite[:, j].sum()), "n_below": int(below[:, j].sum()), "n_above": int(above[:, j].sum()),
                  "n_outside": int(outside[:, j].sum()), "training_range_known": bool(known[j])} for j, n in enumerate(names)]
    return outside.sum(axis=1).astype(int), per_input


def extrapolation_rows(per_case: np.ndarray, per_input: list[dict[str, Any]], top_inputs: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Per fold and group: the median and maximum count, the proportion of cases with at least one input outside the
    range, and the at most ``top_inputs`` inputs with the largest proportion above zero (ties by input order)."""

    n = int(per_case.size)
    summary = {"n_cases": n, "n_inputs": len(per_input), "n_inputs_without_training_range": int(sum(not r["training_range_known"] for r in per_input)),
               "median_count": float(np.median(per_case)) if n else None, "max_count": int(per_case.max()) if n else None,
               **proportion("with_any_outside", int((per_case > 0).sum()), n)}
    ranked = sorted((r for r in per_input if r["n_outside"] > 0 and r["n_finite"] > 0),
                    key=lambda r: (-r["n_outside"] / r["n_finite"], [p["input"] for p in per_input].index(r["input"])))
    top = [{"rank": k + 1, "input": r["input"], "n_outside": r["n_outside"], "n_below": r["n_below"], "n_above": r["n_above"], "n_finite": r["n_finite"],
            "fraction": r["n_outside"] / r["n_finite"], "fraction_half_up": half_up(r["n_outside"], r["n_finite"])}
           for k, r in enumerate(ranked[: int(top_inputs)])]
    return summary, top


def geometry_rows(geo: pd.DataFrame, group: str, label: str | None) -> list[dict[str, Any]]:
    """(d) median, minimum and maximum of each geometry covariate over the rows of ``geo``."""

    rows = []
    for c in COVARIATES:
        v = pd.to_numeric(geo[c], errors="coerce").to_numpy(dtype=float) if c in geo.columns else np.full(len(geo), np.nan)
        rows.append({"group": group, "vendor_name": label, "covariate": c, "n_rows": int(len(geo)), "n_finite": int(np.isfinite(v).sum()),
                     "median": _stat(v, np.median), "minimum": _stat(v, np.min), "maximum": _stat(v, np.max)})
    return rows


def _same(a: Any, b: Any, tol: float) -> bool:
    na, nb = a is None or pd.isna(a), b is None or pd.isna(b)
    if na or nb:
        return na and nb
    return abs(float(a) - float(b)) <= tol


def _float(value: Any) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _normalized(value: Any) -> Any:
    return json.loads(json.dumps(clean(value), sort_keys=True))


# ----------------------------------------------------------------------------------------------- source checks


def require_b35_settings(pctx: Any, record: Mapping[str, Any]) -> dict[str, Any]:
    """The bootstrap, the target families, the stratum minimum and the fold settings of this lane must equal those of
    the B35 provenance record (D63); returns the recorded B35 fold settings."""

    from ...stages import BundleError

    stats = pctx.lane_cfg["statistics"]
    recorded = (record.get("config") or {}).get("statistics") or {}
    differ = [k for k in SAME_STATISTICS if _normalized(stats.get(k)) != _normalized(recorded.get(k))]
    lovo, rec_lovo = dict(stats["b35_leave_one_vendor_out"]), dict(recorded.get("b35_leave_one_vendor_out") or {})
    differ += [f"b35_leave_one_vendor_out.{k}" for k in lovo if _normalized(lovo[k]) != _normalized(rec_lovo.get(k))]
    if differ:
        raise BundleError(f"{COMMAND} {ANALYSIS}: statistics {differ} of the lane differ from the B35 provenance record; B38 uses the "
                          "settings of B35 (D63); refused")
    return rec_lovo


def _refuse(rows: list[dict[str, Any]], tol: float, what: str) -> None:
    from ...stages import BundleError

    bad = [r for r in rows if not r["reproduced"]]
    if bad:
        first = bad[0]
        raise BundleError(f"{COMMAND} {ANALYSIS}: the recorded B35 {what} does not reproduce from its fold transitions ({len(bad)} of {len(rows)} "
                          f"values differ by more than {tol:g}; first: vendor {first['held_out_vendor']}, {first['arm']}, {first['quantity']} "
                          f"{first['value']}); refused, nothing written")


def _repro(v: str, arm: str, quantity: str, value: str, recorded: Any, recomputed: Any, tol: float, step: str) -> dict[str, Any]:
    rec, new = _float(recorded), _float(recomputed)
    return {"step": step, "held_out_vendor": v, "arm": arm, "quantity": quantity, "value": value, "recorded": rec, "recomputed": new,
            "abs_difference": abs(rec - new) if rec is not None and new is not None else None, "reproduced": _same(rec, new, tol)}


# ----------------------------------------------------------------------------------------------- the analysis


def run(pctx: Any) -> dict[str, Any]:
    from ...formal_features import formal_descriptor_names
    from ...stages import BundleError
    from ...transition_fit import TransitionModel

    acfg = pctx.analysis_cfg(ANALYSIS)
    study = pctx.study
    if [str(p) for p in acfg["partitions"]] != ["mms_external"]:
        raise ValueError(f"{ANALYSIS}: the B35 folds lie inside mms_external only (D60), got {acfg['partitions']}")
    if [str(a) for a in acfg["arms"]] != list(ARMS):
        raise ValueError(f"{ANALYSIS}: the arms are those of B35, {list(ARMS)} (D61), got {acfg['arms']}")
    stats = pctx.lane_cfg["statistics"]
    tol = float(stats["reproduction_tolerance"])
    top, top_inputs = [int(k) for k in stats["concentration_top"]], int(stats["top_inputs"])
    min_cases = int(stats["min_cases_per_stratum"])
    fams = families(pctx.lane_cfg)
    targets = fams["rho"]
    need = {f: min_estimable(study, fam) for f, fam in fams.items()}
    primary = [str(t) for t in stats["primary_targets"]]
    bounds = {str(t): (float(v[0]), float(v[1])) for t, v in stats["plausibility_bounds"].items()}
    if sorted(bounds) != sorted(primary) or any(lo >= hi for lo, hi in bounds.values()):
        raise ValueError(f"{ANALYSIS}: statistics.plausibility_bounds must name the seven primary targets with lower < upper (D49)")
    boot = pctx.boot

    # 0. The B35 record of the B32-B37 run and its settings (D60, D63).
    record = pctx.block_record(SOURCE)
    lovo = require_b35_settings(pctx, record)
    group, min_clusters = str(lovo["group"]), int(lovo["min_clusters"])
    base = f"postfreeze/{SOURCE}"
    rec_folds = pctx.read_block_parquet(f"{base}/vendor_folds.parquet")
    rec_rho = pctx.read_block_parquet(f"{base}/lovo_rho_table.parquet")
    rec_targets = pctx.read_block_parquet(f"{base}/lovo_rho_targets.parquet")
    rec_summary = pctx.read_block_json(f"{base}/summary.json")

    splits, skipped = included_partitions(pctx, ["mms_external"], f"{COMMAND} {ANALYSIS}")
    tables: dict[str, list[dict[str, Any]]] = {k: [] for k in ("reproduction", "concentration", "range", "clipped", "extra_summary", "extra_inputs",
                                                                "geometry")}
    fold_rows, tokens, n_without_vendor, dev_geometry = [], set(), 0, {"status": "NOT_EXECUTED", "reason": "mms_external not included"}
    if splits:
        # 1. The rows, folds and designs of B35.
        part = load_partition(pctx, "mms_external")
        tokens |= identifier_tokens(part.ids)
        cohort = pctx.read_parquet("contracts/cohort_MMS.parquet").set_index("sample_id")
        cohort.index = cohort.index.astype(str)
        vendor = cohort[group].reindex(part.ids)
        vendor_name = cohort["vendor_name"].reindex(part.ids) if "vendor_name" in cohort.columns else vendor
        has_vendor = vendor.notna().to_numpy()
        n_without_vendor = int((~has_vendor).sum())
        ids = [s for s, ok in zip(part.ids, has_vendor) if ok]
        vendor = vendor.loc[ids].astype(str)
        names = formal_descriptor_names()
        a = formal_a(pctx, "MMS").reindex(ids)[names].to_numpy(dtype=float)
        b_raw = pctx.read_parquet("semantics/B_MMS.parquet").set_index("sample_id")
        b_raw.index = b_raw.index.astype(str)
        geo_frame = geometry(b_raw, staging_geometry(pctx, "MMS"), ids)
        geo = geo_frame[list(COVARIATES)].to_numpy(dtype=float)
        designs = {FORMAL: a, GEOMETRY: np.column_stack([a, geo])}
        clusters = part.clusters.reindex(ids).astype(str)
        _, dev_mean = dev_reference(pctx)
        vendors = sorted(vendor.unique())
        y_all = part.observed(targets)

        # 2. Folds against vendor_folds.
        recorded_folds = {str(r["held_out_vendor"]): r for r in rec_folds.to_dict("records")}
        rows = []
        for v in vendors:
            test = vendor.to_numpy() == v
            n_clusters = int(clusters[test].nunique())
            fold = {"held_out_vendor": v, "vendor_name": str(vendor_name.loc[ids[int(np.flatnonzero(test)[0])]]), "n_train_rows": int((~test).sum()),
                    "n_test_rows": int(test.sum()), "n_test_clusters": n_clusters, "status": "EVALUATED" if n_clusters >= min_clusters else NOT_REPORTED}
            fold_rows.append(fold)
            rec = recorded_folds.get(v) or {}
            for key in ("n_train_rows", "n_test_rows", "n_test_clusters"):
                rows.append(_repro(v, "-", "fold", key, rec.get(key), fold[key], 0.0, "folds"))
            rows.append({**_repro(v, "-", "fold", "status", None, None, 0.0, "folds"), "reproduced": rec.get("status") == fold["status"]})
        if sorted(recorded_folds) != vendors or int(rec_summary.get("n_without_vendor", -1)) != n_without_vendor:
            raise BundleError(f"{COMMAND} {ANALYSIS}: the vendors of mms_external ({vendors}, {n_without_vendor} without a vendor) differ from "
                              f"the recorded B35 folds ({sorted(recorded_folds)}, {rec_summary.get('n_without_vendor')}); refused, nothing written")
        _refuse(rows, 0.0, "fold table")
        tables["reproduction"] += rows

        # 3. Predictions of the recorded fold transitions and the point reproduction (before any diagnostic).
        evaluated = [f["held_out_vendor"] for f in fold_rows if f["status"] == "EVALUATED"]
        folds: dict[str, dict[str, Any]] = {}
        rows = []
        for v in evaluated:
            mrel = f"{base}/models/vendor_{v}"
            frozen = pctx.read_block_json(f"{mrel}/FROZEN.json")
            for name in ("null.json", f"{FORMAL}.json", f"{GEOMETRY}.json"):
                pctx.block_file(f"{mrel}/{name}")
            check_frozen(pctx.block_root / mrel, {"files": {k: s for k, s in frozen["files"].items() if k in ("null.json", f"{FORMAL}.json", f"{GEOMETRY}.json")}})
            null = pctx.read_block_json(f"{mrel}/null.json")
            test = np.flatnonzero(vendor.to_numpy() == v)
            te_ids = [ids[i] for i in test]
            index = pd.Index(te_ids)
            null_lovo = pd.DataFrame([pd.Series(null["mean"])[targets]] * len(te_ids), index=index)
            null_dev = pd.DataFrame([dev_mean[targets]] * len(te_ids), index=index)
            preds = {est: TransitionModel.from_dict(pctx.read_block_json(f"{mrel}/{est}.json")).predict(designs[est][test], index=index)
                     for est in (FORMAL, GEOMETRY)}
            preds[BUNDLE] = part.bhat.reindex(te_ids)
            nulls = {FORMAL: null_lovo, GEOMETRY: null_lovo, BUNDLE: null_dev}
            sd = pd.Series(null["sd"])
            y = y_all.reindex(te_ids)
            point = paired_rho(y, {arm: (preds[arm], nulls[arm]) for arm in ARMS}, sd, fams, units=part.units, clusters=part.clusters,
                               boot=boot, study=study, min_cases=POINT_ONLY)
            for arm in ARMS:
                rec = rec_rho[(rec_rho["held_out_vendor"].astype(str) == v) & (rec_rho["arm"] == arm) & (rec_rho["kind"] == "estimate")].set_index("quantity")
                for f in fams:
                    rows.append(_repro(v, arm, f, "estimate", rec["estimate"].get(f) if f in rec.index else None, point["arms"][arm]["rho"][f]["estimate"], tol,
                                       "point"))
                    rows.append({**_repro(v, arm, f, "n_cases", rec["n_cases"].get(f) if f in rec.index else None, point["n_cases"], 0.0, "point")})
                rect = rec_targets[(rec_targets["held_out_vendor"].astype(str) == v) & (rec_targets["arm"] == arm)].set_index("target")
                for t in targets:
                    rows.append(_repro(v, arm, f"rho_j:{t}", "estimate", rect["rho_j"].get(t) if t in rect.index else None,
                                       point["arms"][arm]["rho_j"][t]["estimate"], tol, "point"))
                    rows.append(_repro(v, arm, f"rho_j:{t}", "n_scored", rect["n_scored"].get(t) if t in rect.index else None,
                                       point["arms"][arm]["n_scored"][t], 0.0, "point"))
            folds[v] = {"test": test, "te_ids": te_ids, "preds": preds, "nulls": nulls, "sd": sd, "y": y}
        _refuse(rows, tol, "rho values")
        tables["reproduction"] += rows

        # 4. The diagnostics; the unclipped intervals of (b) are checked against the record before anything is written.
        rows = []
        for v in evaluated:
            fd = folds[v]
            for arm in ARMS:
                pred, null = fd["preds"][arm], fd["nulls"][arm]
                clipped_name = f"{arm}_clipped"
                clipped = clip(pred.reindex(columns=list(dict.fromkeys([*pred.columns, *primary]))), bounds)
                res = paired_rho(fd["y"], {arm: (pred, null), clipped_name: (clipped, null)}, fd["sd"], fams, units=part.units, clusters=part.clusters,
                                 boot=boot, study=study, min_cases=min_cases, reference=arm)
                # (a)
                um, un = standardized_errors(fd["y"], pred, null, fd["sd"], targets, part.units.reindex(fd["te_ids"]))
                tables["concentration"] += [{"held_out_vendor": v, "arm": arm, **r}
                                            for r in concentration_rows(um, un, targets, fams, need, res["arms"][arm], top)]
                # (b)
                values = pred.reindex(columns=primary).apply(pd.to_numeric, errors="coerce")
                tables["range"] += [{"held_out_vendor": v, "arm": arm, "n_cases": len(fd["te_ids"]), **r} for r in bounds_rows(values, bounds)]
                for f, fam in fams.items():
                    finite = values.reindex(columns=fam).notna().to_numpy() & np.isfinite(values.reindex(columns=fam).to_numpy(dtype=float))
                    changed = finite & (values.reindex(columns=fam).to_numpy(dtype=float) != clipped.reindex(columns=fam).to_numpy(dtype=float))
                    for label, entry in (("unclipped", res["arms"][arm]["rho"][f]), ("clipped", res["arms"][clipped_name]["rho"][f]),
                                         ("clipped_minus_unclipped", res["differences"][clipped_name]["rho"][f])):
                        tables["clipped"].append({"held_out_vendor": v, "arm": arm, "quantity": f, "predictions": label,
                                                  **{k: entry.get(k) for k in ("estimate", "ci_lower", "ci_upper", "status", "reason")},
                                                  "n_cases": res["n_cases"], "n_clusters": res["n_clusters"], "n_cells_clipped": int(changed.sum())})
                rec = rec_rho[(rec_rho["held_out_vendor"].astype(str) == v) & (rec_rho["arm"] == arm) & (rec_rho["kind"] == "estimate")].set_index("quantity")
                for f in fams:
                    entry = res["arms"][arm]["rho"][f]
                    for key in ("ci_lower", "ci_upper"):
                        rows.append(_repro(v, arm, f, key, rec[key].get(f) if f in rec.index else None, entry.get(key), tol, "interval"))
                    rows.append({**_repro(v, arm, f, "status", None, None, tol, "interval"),
                                 "reproduced": (rec["status"].get(f) if f in rec.index else None) == entry.get("status")})
                rect = rec_targets[(rec_targets["held_out_vendor"].astype(str) == v) & (rec_targets["arm"] == arm)].set_index("target")
                for t in targets:
                    entry = res["arms"][arm]["rho_j"][t]
                    for key in ("ci_lower", "ci_upper"):
                        rows.append(_repro(v, arm, f"rho_j:{t}", key, rect[key].get(t) if t in rect.index else None, entry.get(key), tol, "interval"))
            # (c)
            train = vendor.to_numpy() != v
            for grp, cols, names_g in ((DESCRIPTORS, slice(0, a.shape[1]), list(names)), (GEOMETRY_GROUP, slice(a.shape[1], None), list(COVARIATES))):
                x = designs[GEOMETRY][:, cols]
                per_case, per_input = extrapolation(x[train], x[fd["test"]], names_g)
                summary, top_rows = extrapolation_rows(per_case, per_input, top_inputs)
                tables["extra_summary"].append({"held_out_vendor": v, "group": grp, **summary})
                tables["extra_inputs"] += [{"held_out_vendor": v, "group": grp, **r} for r in top_rows]
        _refuse(rows, tol, "rho intervals")
        tables["reproduction"] += rows

        # (d) geometry per vendor and on the acdc_dev fit rows.
        for v in vendors:
            mask = vendor.to_numpy() == v
            tables["geometry"] += geometry_rows(geo_frame.loc[[ids[i] for i in np.flatnonzero(mask)]], v,
                                                str(vendor_name.loc[ids[int(np.flatnonzero(mask)[0])]]))
        dev_geometry = development_geometry(pctx, tokens, tables["geometry"])

    out = pctx.out_dir(ANALYSIS)
    paths = {"reproduction": out / "reproduction_table.parquet", "concentration": out / "error_concentration.parquet",
             "range": out / "out_of_range_counts.parquet", "clipped": out / "clipped_rho_table.parquet",
             "extra_summary": out / "extrapolation_summary.parquet", "extra_inputs": out / "extrapolation_inputs.parquet",
             "geometry": out / "geometry_by_vendor.parquet", "summary": out / "summary.json"}
    for key, rows in tables.items():
        write_checked_table(pd.DataFrame(rows), paths[key], pctx, tokens)
    n_compared = sum(1 for r in tables["reproduction"] if r["step"] in ("point", "interval"))
    max_diff = max((r["abs_difference"] for r in tables["reproduction"] if r["abs_difference"] is not None), default=None)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "decisions": ["D60", "D61", "D62", "D63"],
                     "source": {"run_id": pctx.block_root.name, "analysis": SOURCE, "fits": "none: the recorded B35 fold transitions and nulls"},
                     "arms": list(ARMS), "settings": {"b35_leave_one_vendor_out": lovo, "bootstrap": boot, "min_cases_per_stratum": min_cases,
                                                      "plausibility_bounds": bounds, "concentration_top": top, "top_inputs": top_inputs},
                     "reproduction": {"tolerance": tol, "n_values_compared": n_compared, "max_abs_difference": max_diff,
                                      "reproduced": all(r["reproduced"] for r in tables["reproduction"])},
                     "definitions": {key: acfg[key] for key in ("concentration", "out_of_range", "extrapolation", "geometry")},
                     "acdc_dev_geometry": dev_geometry, "n_without_vendor": n_without_vendor, "included": splits, "not_executed": skipped,
                     "rows": fold_rows})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), list(paths.values()),
                          {"included": splits, "not_executed": skipped, "n_folds_evaluated": len([f for f in fold_rows if f["status"] == "EVALUATED"]),
                           "reproduced": summary["reproduction"]["reproduced"], "reading": None})
    return {"included": splits, "not_executed": skipped, "n_folds": len(fold_rows)}


def development_geometry(pctx: Any, tokens: set[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """(d) on the ``acdc_dev`` fit rows: the geometry of B12 from the frozen B and the ACDC staging manifest (hash-checked
    against ``build-semantics:ACDC``), appended to ``rows``; a manifest that is not held is reported as not held."""

    from ...ingest.staging import manifest_path_for
    from .transition_variants import dev_design

    try:
        path = manifest_path_for(pctx.stage_ctx.manifests_dir, "ACDC")
    except (KeyError, ValueError):
        path = pctx.stage_ctx.manifests_dir / "staging_ACDC.json"
    if not path.is_file():
        return {"status": NOT_HELD, "reason": "the ACDC staging manifest is not in the staged data root; not derived from raw data"}
    ids, _, b, _, _ = dev_design(pctx)
    dev_ids = ids["sample_id"].astype(str).tolist()
    tokens |= identifier_tokens(dev_ids)
    geo = geometry(b.set_index("sample_id"), staging_geometry(pctx, "ACDC"), dev_ids)
    new = geometry_rows(geo, DEVELOPMENT, None)
    rows += new
    missing = [r["covariate"] for r in new if r["n_finite"] == 0]
    return {"status": "EVALUATED" if not missing else "PARTLY_NOT_HELD", "rows": "the acdc_dev fit rows (critical QC removed), as B12",
            "source": "frozen semantics/B_ACDC.parquet and the ACDC staging manifest, hash-checked against build-semantics:ACDC",
            "covariates_not_held": missing}
