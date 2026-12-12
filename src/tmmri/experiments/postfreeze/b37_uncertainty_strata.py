"""B37: uncertainty against large concept errors, by stratum (``configs/exploratory_postfreeze_v606.yaml`` analyses.B37;
SPECIFICATION.md 6.0.6 Section 13.10; Decision D56; no reading).

The B17 code path (:mod:`tmmri.experiments.postfreeze.b17_concept_reliability`): the error |B-hat - B| / s_j of each
primary target (raw recorded reconstruction, OBSERVED cells, non-critical-QC rows), ``any_large`` above the acdc_dev
out-of-fold 90th percentile in at least one primary target, and the uncertainty 1 - maximum softmax probability of the
audited predictor.  Before any stratum is computed, the development thresholds and, per partition, the unstratified
AUROC of uncertainty for ``any_large`` must reproduce the recorded B17 outputs of the B10-B22 run (else the analysis
refuses).

Prespecified strata (``analyses.B37.strata``), per partition: the recorded ``d_model`` decision, and tertiles of the
size index (the mean over the volume targets of (B - development mean) / s_j, OBSERVED cells, at least three of five)
cut within the partition at its 1/3 and 2/3 quantiles.  In each stratum: the AUROC of uncertainty for ``any_large``
with the cluster bootstrap of the lane (fewer than ``min_cases_per_stratum`` cases: point estimate, NE interval).
Mechanism: the distance from the development mean (root mean square over the primary targets of (B - development
mean) / s_j, OBSERVED cells, at least five of seven); the Spearman correlation of classifier confidence with distance
and the AUROC of distance for ``any_large``, each with a cluster-bootstrap interval.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .b17_concept_reliability import large_error_labels, normalized_abs_error
from .b27_fold_spread import auroc_row, spearman_ci
from .common import COMMAND, clean, included_partitions, load_partition
from .lane_v604 import identifier_tokens, write_checked_json, write_checked_table

ANALYSIS = "B37"
TOLERANCE = 1e-12
TERTILES = ("lower", "middle", "upper")
MIN_SIZE_TARGETS = 3
MIN_DISTANCE_TARGETS = 5


def standardized(observed: pd.DataFrame, mean: pd.Series, sd: pd.Series, targets: list[str]) -> pd.DataFrame:
    return (observed[targets] - mean.reindex(targets)) / sd.reindex(targets)


def size_index(z: pd.DataFrame, min_finite: int = MIN_SIZE_TARGETS) -> pd.Series:
    """Mean of the standardized volume targets; NaN with fewer than ``min_finite`` finite values."""

    return z.mean(axis=1, skipna=True).where(z.notna().sum(axis=1) >= int(min_finite))


def distance(z: pd.DataFrame, min_finite: int = MIN_DISTANCE_TARGETS) -> pd.Series:
    """Root mean square of the standardized primary targets; NaN with fewer than ``min_finite`` finite values."""

    return np.sqrt((z ** 2).mean(axis=1, skipna=True)).where(z.notna().sum(axis=1) >= int(min_finite))


def tertiles(values: pd.Series) -> tuple[pd.Series, list[float | None]]:
    """Tertile label of every finite value (lower <= q1 < middle <= q2 < upper; numpy linear quantiles of the finite
    values of the partition) and the two cut points."""

    finite = values.dropna().to_numpy(dtype=float)
    if not finite.size:
        return pd.Series(None, index=values.index, dtype=object), [None, None]
    q1, q2 = (float(np.quantile(finite, q)) for q in (1 / 3, 2 / 3))
    lab = np.where(values <= q1, TERTILES[0], np.where(values <= q2, TERTILES[1], TERTILES[2])).astype(object)
    return pd.Series(np.where(values.notna(), lab, None), index=values.index, dtype=object), [q1, q2]


def run(pctx: Any) -> dict[str, Any]:
    from ...stages import BundleError
    from ..trust.selective import max_softmax
    from .common import dev_reference

    acfg = pctx.analysis_cfg(ANALYSIS)
    out = pctx.out_dir(ANALYSIS)
    stats = pctx.lane_cfg["statistics"]
    targets = [str(t) for t in stats["primary_targets"]]
    volumes = [str(t) for t in stats["volume_targets"]]
    min_cases = int(stats["min_cases_per_stratum"])
    sd, mean = dev_reference(pctx)
    # Reproduction of B17 (thresholds, then the unstratified AUROC per partition) before any stratum.
    b17 = pctx.read_second_json("postfreeze/B17/summary.json")
    recorded_thresholds = pd.Series({t: float(b17["development_thresholds"][t]) for t in targets})
    dev = load_partition(pctx, "acdc_dev")
    thresholds = normalized_abs_error(dev.observed(targets), dev.bhat, sd, targets).quantile(0.90, interpolation="linear")
    if not np.allclose(thresholds.reindex(targets).to_numpy(dtype=float), recorded_thresholds.to_numpy(dtype=float), rtol=0, atol=TOLERANCE):
        raise BundleError(f"{COMMAND} {ANALYSIS}: the B17 development thresholds recomputed from the recorded development out-of-fold B-hat differ "
                          f"from postfreeze/B17/summary.json of the second source run by more than {TOLERANCE:g}; refused")
    recorded = pctx.read_second_parquet("postfreeze/B17/signal_auroc_table.parquet")
    recorded = recorded[(recorded["signal"] == "uncertainty") & (recorded["indicator"] == "any_large")].set_index("partition")
    splits, skipped = included_partitions(pctx, [str(p) for p in acfg["partitions"]], f"{COMMAND} {ANALYSIS}")
    prepared, reproduction, tokens = {}, [], set()
    for split in splits:
        part = load_partition(pctx, split)
        tokens |= identifier_tokens(part.ids)
        clusters = part.clusters.reindex(part.ids)
        labels = large_error_labels(normalized_abs_error(part.observed(targets), part.bhat, sd, targets), thresholds)
        pred = pctx.read_parquet(f"inference/audited_predictor/{split}/predictions.parquet").set_index("sample_id")
        pred.index = pred.index.astype(str)
        probs = pred[[c for c in pred.columns if str(c).startswith("prob_")]].reindex(part.ids)
        confidence = pd.Series(max_softmax(probs.to_numpy(dtype=float)), index=part.ids)
        uncertainty = 1.0 - confidence
        row = auroc_row(uncertainty, labels["any_large"], clusters, pctx.boot, min_cases, partition=split, stratum_kind="all", stratum="all")
        rec = recorded.loc[split] if split in recorded.index else None
        same = rec is not None and all(int(rec[k]) == int(row[k]) for k in ("n", "n_positive", "n_negative")) and (
            (rec["auroc"] is None or pd.isna(rec["auroc"])) == (row["auroc"] is None)
            and (row["auroc"] is None or abs(float(rec["auroc"]) - float(row["auroc"])) <= TOLERANCE))
        reproduction.append({"partition": split, "recomputed_auroc": row["auroc"], "recorded_auroc": None if rec is None else rec["auroc"],
                             "recomputed_n": row["n"], "recorded_n": None if rec is None else int(rec["n"]), "reproduced": bool(same)})
        if not same:
            raise BundleError(f"{COMMAND} {ANALYSIS}: the unstratified AUROC of uncertainty for any_large on {split} does not reproduce "
                              "postfreeze/B17/signal_auroc_table.parquet of the second source run; refused")
        decision = pctx.read_parquet(f"inference/d_model_{split}.parquet").set_index("sample_id")["d_model"]
        decision.index = decision.index.astype(str)
        observed = part.observed(targets)
        prepared[split] = (part, clusters, labels, confidence, uncertainty, decision.reindex(part.ids).astype(object), observed, row)
    strata_rows, mechanism_rows, cut_points = [], [], {}
    for split, (part, clusters, labels, confidence, uncertainty, decision, observed, overall) in prepared.items():
        y = labels["any_large"]
        strata_rows.append(overall)
        for c in sorted(decision.dropna().astype(str).unique()):
            rows = decision.astype(str) == c
            strata_rows.append(auroc_row(uncertainty[rows], y[rows], clusters, pctx.boot, min_cases, partition=split, stratum_kind="decided_class", stratum=c))
        z_vol = standardized(observed, mean, sd, volumes)
        size, cuts = tertiles(size_index(z_vol))
        cut_points[split] = {"q1": cuts[0], "q2": cuts[1], "n_without_size_index": int(size.isna().sum())}
        for t in TERTILES:
            rows = size.astype(object) == t
            strata_rows.append(auroc_row(uncertainty[rows], y[rows], clusters, pctx.boot, min_cases, partition=split, stratum_kind="size_tertile", stratum=t))
        dist = distance(standardized(observed, mean, sd, targets))
        r = spearman_ci(confidence, dist, clusters, pctx.boot, min_cases)
        mechanism_rows.append({"partition": split, "quantity": "spearman_confidence_distance", **r})
        a = auroc_row(dist, y, clusters, pctx.boot, min_cases, partition=split)
        mechanism_rows.append({"partition": split, "quantity": "auroc_distance_any_large", "n": a["n"], "estimate": a["auroc"], "ci_lower": a["ci_lower"],
                               "ci_upper": a["ci_upper"], "status": a["status"], "reason": a["reason"], "n_positive": a["n_positive"],
                               "n_negative": a["n_negative"]})
    paths = {"strata": out / "stratum_auroc_table.parquet", "mechanism": out / "mechanism_table.parquet", "reproduction": out / "reproduction_table.parquet",
             "summary": out / "summary.json"}
    write_checked_table(pd.DataFrame(strata_rows), paths["strata"], pctx, tokens)
    write_checked_table(pd.DataFrame(mechanism_rows), paths["mechanism"], pctx, tokens)
    write_checked_table(pd.DataFrame(reproduction), paths["reproduction"], pctx, tokens)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "signal": acfg["signal"], "indicator": acfg["indicator"],
                     "strata": acfg["strata"], "mechanism": acfg["mechanism"], "development_thresholds": thresholds.to_dict(),
                     "size_tertile_cut_points": cut_points, "reproduction": reproduction, "included": splits, "not_executed": skipped,
                     "rows": strata_rows})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), list(paths.values()),
                          {"included": splits, "not_executed": skipped, "reproduced": all(r["reproduced"] for r in reproduction), "reading": None})
    return {"included": splits, "not_executed": skipped}
