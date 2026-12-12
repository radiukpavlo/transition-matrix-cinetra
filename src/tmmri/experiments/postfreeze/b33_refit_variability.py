"""B33: refit variability of rho (``configs/exploratory_postfreeze_v606.yaml`` analyses.B33; SPECIFICATION.md 6.0.6
Section 13.10; Decision D58; no reading).

(i) **Recorded outer-fold transitions.**  The five recorded fold transitions (``transitions/fold_models/``, raw
predictions in original units) on each evaluated partition, against the development-mean null of the lane (the mean
and SD of the acdc_dev fit rows, as the recorded rho), with the paired cluster bootstrap of the lane and the paired
difference from the frozen final transition (the recorded B-hat).  Per partition and family: the five estimates and
their minimum, maximum, mean and SD (ddof 1).

(ii) **Nested bootstrap** (``statistics.b33_refit_bootstrap``).  Replicate r draws the acdc_dev fit-row clusters with
replacement (each drawn row keeps its recorded outer fold), refits the typed transition with the frozen configuration
(lambda per target by cross-validation over those folds) and the development-mean null on the drawn rows, and
evaluates the refit once on every evaluated partition: on all of its rows (refit-only) and on one cluster-bootstrap
draw of its clusters from an independent stream (nested: training and evaluation resampling crossed).  Reported per
partition and family: the frozen estimate with its evaluation-only interval from (i), and the percentile intervals,
median and SD of the refit-only and nested replicates, with the number of valid replicates.  Every replicate is drawn
from its own seeded stream, so the results do not depend on the order of evaluation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ...metrics import _cluster_codes, _cluster_draw_weights, _resampling_clusters
from .common import COMMAND, EVALUATED, clean, formal_a, included_partitions, load_partition
from .estimates import _aggregate, _terms, families, interval_from_draws, min_estimable, paired_rho, rho_rows
from .lane_v604 import identifier_tokens, write_checked_json, write_checked_table
from .lane_v606 import require_registered

ANALYSIS = "B33"
ESTIMATOR = "ridge_typed_formal57_refit_bootstrap"
FROZEN = "frozen_final"
N_FOLDS = 5


def fold_rows(result: dict[str, Any], partition: str) -> pd.DataFrame:
    return rho_rows(result, partition=partition)


def spread_rows(result: dict[str, Any], partition: str, fold_arms: list[str]) -> list[dict[str, Any]]:
    """Minimum, maximum, mean and SD (ddof 1) of the fold estimates per family (finite estimates only)."""

    rows = []
    for fam in result["arms"][FROZEN]["rho"]:
        values = np.array([result["arms"][a]["rho"][fam]["estimate"] if result["arms"][a]["rho"][fam]["estimate"] is not None else np.nan
                           for a in fold_arms], dtype=float)
        ok = values[np.isfinite(values)]
        rows.append({"partition": partition, "quantity": fam, "n_folds_estimable": int(ok.size),
                     **{f"fold{k + 1}": float(v) if np.isfinite(v) else None for k, v in enumerate(values)},
                     "minimum": float(ok.min()) if ok.size else None, "maximum": float(ok.max()) if ok.size else None,
                     "mean": float(ok.mean()) if ok.size else None, "sd": float(ok.std(ddof=1)) if ok.size > 1 else None,
                     "frozen_final": result["arms"][FROZEN]["rho"][fam]["estimate"]})
    return rows


class EvaluationRows:
    """One evaluated partition prepared for the replicate loop: measured B (OBSERVED cells), formal A, the cluster
    structure of :func:`tmmri.experiments.postfreeze.estimates.paired_rho` and the bootstrap stream of the partition."""

    def __init__(self, part: Any, a: np.ndarray, targets: list[str], sd: pd.Series, stream: int) -> None:
        idx = pd.Index(part.ids)
        self.part, self.a, self.index, self.targets, self.stream = part, a, idx, targets, int(stream)
        self.y = part.observed(targets).reindex(idx).apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        self.sd = np.array([float(sd.get(t, np.nan)) for t in targets])
        self.codes, self.n_units = _cluster_codes(part.units.reindex(idx).to_numpy(dtype=object), len(idx))
        self.unit_cluster, self.n_resample = _resampling_clusters(self.codes, self.n_units, part.clusters.reindex(idx).to_numpy(dtype=object))

    def rho(self, pred: np.ndarray, null: np.ndarray, weights: np.ndarray | None, cols: dict[str, list[int]], need: dict[str, int]) -> dict[str, float]:
        em, en = np.abs(pred - self.y), np.abs(null[None, :] - self.y)
        _, _, rho_j = _terms(em, en, self.sd, self.codes, self.n_units, weights)
        return {f: _aggregate(rho_j, c, need[f]) for f, c in cols.items()}


def refit_replicate(r: int, *, a_dev: np.ndarray, b_dev: pd.DataFrame, folds: np.ndarray, dev_clusters: np.ndarray, study: Any,
                    rows: dict[str, EvaluationRows], cols: dict[str, list[int]], need: dict[str, int], targets: list[str], cfg: dict[str, Any]
                    ) -> list[dict[str, Any]]:
    """One nested-bootstrap replicate (pure function of ``r`` and the inputs)."""

    from ...transition_fit import fit_transition_v6

    seed, n_rep = int(cfg["seed"]), int(cfg["replicates"])
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(n_rep)[r])
    unique, codes = np.unique(dev_clusters, return_inverse=True)
    members = [np.flatnonzero(codes == k) for k in range(len(unique))]
    drawn = rng.integers(0, len(unique), size=len(unique))
    take = np.concatenate([members[k] for k in drawn])
    b_rows = b_dev.iloc[take].reset_index(drop=True)
    model = fit_transition_v6(a_dev[take], b_rows, study.transition_targets(), study.transition, study.registry, folds[take],
                              representation=ESTIMATOR)
    null = b_rows[targets].apply(pd.to_numeric, errors="coerce").mean().reindex(targets).to_numpy(dtype=float)
    out = []
    for label, ev in rows.items():
        pred = model.predict(ev.a, index=ev.index).reindex(columns=targets).to_numpy(dtype=float)
        ss = np.random.SeedSequence(seed, spawn_key=(ev.stream,)).spawn(n_rep)[r]
        w = _cluster_draw_weights(np.random.default_rng(ss), ev.unit_cluster, ev.n_resample)
        fixed, nested = ev.rho(pred, null, None, cols, need), ev.rho(pred, null, w, cols, need)
        out.extend({"replicate": int(r), "partition": label, "quantity": f, "rho_refit_only": fixed[f], "rho_nested": nested[f],
                    "n_drawn_clusters_development": int(len(unique))} for f in cols)
    return out


def run(pctx: Any) -> dict[str, Any]:
    from ...formal_features import formal_descriptor_names
    from ...stages import _cluster_ids, fold_model_paths, load_fold_models
    from .common import dev_reference
    from .transition_variants import dev_design

    acfg = pctx.analysis_cfg(ANALYSIS)
    out = pctx.out_dir(ANALYSIS)
    study = pctx.study
    require_registered(pctx, ANALYSIS, [ESTIMATOR])
    stats = pctx.lane_cfg["statistics"]
    cfg = dict(stats["b33_refit_bootstrap"])
    min_cases = int(stats["min_cases_per_stratum"])
    fams = families(pctx.lane_cfg)
    targets = fams["rho"]
    names = formal_descriptor_names()
    sd, mean = dev_reference(pctx)
    paths_rel = [p.relative_to(pctx.source_root).as_posix() for p in fold_model_paths(pctx.stage_ctx, pctx.stage_ctx.run)]
    if len(paths_rel) != N_FOLDS:
        raise ValueError(f"{ANALYSIS}: {len(paths_rel)} recorded outer-fold transitions, expected {N_FOLDS}")
    for rel in paths_rel:
        pctx.source_file(rel)
    fold_models = load_fold_models(pctx.stage_ctx, pctx.stage_ctx.run)
    fold_arms = [f"fold{k}" for k in range(1, N_FOLDS + 1)]
    splits, skipped = included_partitions(pctx, [str(p) for p in acfg["partitions"]], f"{COMMAND} {ANALYSIS}")
    tokens: set[str] = set()
    fold_frames, spread, frozen_rho, eval_rows = [], [], {}, {}
    for split in splits:
        part = load_partition(pctx, split)
        tokens |= identifier_tokens(part.ids)
        a_p = formal_a(pctx, part.dataset).reindex(part.ids)[names].to_numpy(dtype=float)
        index = pd.Index(part.ids)
        null = pd.DataFrame([mean[targets]] * len(part.ids), index=index)
        arms = {FROZEN: (part.bhat, null), **{arm: (m.predict(a_p, index=index), null) for arm, m in zip(fold_arms, fold_models)}}
        result = paired_rho(part.observed(targets), arms, sd, fams, units=part.units, clusters=part.clusters, boot=pctx.boot, study=study,
                            min_cases=min_cases, reference=FROZEN)
        fold_frames.append(fold_rows(result, split))
        spread.extend(spread_rows(result, split, fold_arms))
        frozen_rho[split] = result["arms"][FROZEN]["rho"]
        eval_rows[split] = EvaluationRows(part, a_p, targets, sd, EVALUATED.index(split) + 1)
    # (ii) nested bootstrap: refit on acdc_dev cluster draws, each refit evaluated once per partition.
    ids, a_dev, b_dev, folds, _ = dev_design(pctx)
    dev_ids = ids["sample_id"].astype(str).tolist()
    dev_clusters = _cluster_ids(pctx.stage_ctx, dev_ids).to_numpy(dtype=object).astype(str)
    cols = {f: [targets.index(c) for c in fam] for f, fam in fams.items()}
    need = {f: min_estimable(study, fam) for f, fam in fams.items()}
    replicates: list[dict[str, Any]] = []
    if eval_rows:
        kwargs = dict(a_dev=a_dev, b_dev=b_dev, folds=np.asarray(folds, dtype=int), dev_clusters=dev_clusters, study=study, rows=eval_rows,
                      cols=cols, need=need, targets=targets, cfg=cfg)
        jobs = pctx.jobs
        if jobs > 1:
            from joblib import Parallel, delayed

            chunks = Parallel(n_jobs=jobs, prefer="processes")(delayed(refit_replicate)(r, **kwargs) for r in range(int(cfg["replicates"])))
        else:
            chunks = [refit_replicate(r, **kwargs) for r in range(int(cfg["replicates"]))]
        replicates = [row for chunk in chunks for row in chunk]
    reps = pd.DataFrame(replicates, columns=["replicate", "partition", "quantity", "rho_refit_only", "rho_nested", "n_drawn_clusters_development"])
    level = float(pctx.boot.get("level", 0.95))
    table = []
    for split in eval_rows:
        for fam in cols:
            r = reps[(reps["partition"] == split) & (reps["quantity"] == fam)]
            frozen = frozen_rho[split][fam]
            row = {"partition": split, "quantity": fam, "frozen_estimate": frozen.get("estimate"), "evaluation_only_ci_lower": frozen.get("ci_lower"),
                   "evaluation_only_ci_upper": frozen.get("ci_upper"), "evaluation_only_status": frozen.get("status"), "replicates": int(len(r))}
            for kind in ("refit_only", "nested"):
                draws = r[f"rho_{kind}"].to_numpy(dtype=float)
                ok = draws[np.isfinite(draws)]
                point = float(np.median(ok)) if ok.size else float("nan")
                iv = interval_from_draws(point, draws, level)
                row.update({f"{kind}_median": iv.get("estimate"), f"{kind}_ci_lower": iv.get("ci_lower"), f"{kind}_ci_upper": iv.get("ci_upper"),
                            f"{kind}_sd": float(ok.std(ddof=1)) if ok.size > 1 else None, f"{kind}_n_valid": int(ok.size),
                            f"{kind}_status": iv.get("status")})
            table.append(row)
    paths = {"folds": out / "fold_rho_table.parquet", "spread": out / "fold_rho_spread.parquet", "table": out / "refit_bootstrap_table.parquet",
             "replicates": out / "refit_replicates.parquet", "summary": out / "summary.json"}
    write_checked_table(pd.concat(fold_frames, ignore_index=True) if fold_frames else pd.DataFrame(), paths["folds"], pctx, tokens)
    write_checked_table(pd.DataFrame(spread), paths["spread"], pctx, tokens)
    write_checked_table(pd.DataFrame(table), paths["table"], pctx, tokens)
    write_checked_table(reps, paths["replicates"], pctx, tokens)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "estimator": ESTIMATOR,
                     "fold_transitions": acfg["fold_transitions"], "nested_bootstrap": acfg["nested_bootstrap"], "settings": cfg,
                     "development_rows": int(len(dev_ids)), "development_clusters": int(len(set(dev_clusters))), "included": splits,
                     "not_executed": skipped, "rows": table, "spread": spread})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), list(paths.values()),
                          {"included": splits, "not_executed": skipped, "replicates": int(cfg["replicates"]), "reading": None})
    return {"included": splits, "not_executed": skipped, "replicates": int(cfg["replicates"])}
