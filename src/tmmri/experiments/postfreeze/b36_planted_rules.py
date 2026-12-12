"""B36: planted-rule positive control of the rule layer (``configs/exploratory_postfreeze_v606.yaml`` analyses.B36;
SPECIFICATION.md 6.0.6 Section 13.10; Decision D56; no reading; acdc_dev only).

The scenario grid is fixed in the amendment (``analyses.B36``): planted rules (concepts and directions), supports,
flip noise, replicates and seeds.  For each scenario:

* **Planted rule.**  Thresholds on the measured B (OBSERVED cells) of the frozen gate rows by ``threshold_rule``; a row
  meeting every literal is planted (a row with a missing planted concept is not).
* **Planted predictor.**  Deterministic: planted rows decide ``PLANTED``, the others keep the registered consequent
  (the final ``d_model``).  Flip noise moves k = round half up of noise x n_planted planted rows to their background
  decision and k unplanted rows to ``PLANTED``, drawn from the seeded stream of the scenario and replicate (the same
  draws for both arms).  The planted labels are the decisions in every gate fold.
* **Rule layer.**  :func:`tmmri.rule_pipeline.fit_rulebook` with the frozen configuration: WEDD cuts, cut-stability
  eligibility, discovery and the cross-fitted gate.  Arm ``measured``: measured B in every fold (as the registered
  measured-B oracle rulebook); arm ``reconstructed``: the recorded nested out-of-fold B-hat with the recorded nested
  inner out-of-fold substrate of the frozen gate (as the registered ``d_model`` rulebook).
* **Scoring.**  An admitted rule with consequent ``PLANTED`` and the planted concept set recovers the planted rule;
  with an overlapping concept set it is partial; with a disjoint concept set it is a false admission; an admitted rule
  with another consequent is a background admission.  Also the Jaccard index between the rows covered by the best
  admitted ``PLANTED`` rule (fit states) and the planted rows.  Per cell (rule, support, noise, arm): recovery over the
  replicates with Wilson intervals and the false admissions.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from .common import COMMAND, clean, split_manifest
from .lane_v604 import identifier_tokens, proportion, write_checked_json, write_checked_table
from .lane_v606 import require_registered

ANALYSIS = "B36"
ESTIMATOR = "rulebook_planted_control"
ARMS = ("measured", "reconstructed")
DIRECTIONS = ("low", "high")


def half_up_count(x: float) -> int:
    return int(np.floor(float(x) + 0.5))


def quantile_grid(step: float) -> list[float]:
    n = int(round(1.0 / float(step)))
    return [round(k * float(step), 10) for k in range(1, n + 1)]


def planted_rows(measured: pd.DataFrame, literals: Sequence[Sequence[str]], support: float, step: float) -> tuple[np.ndarray, list[dict[str, Any]], int]:
    """(planted mask, thresholds, m) by ``threshold_rule``: m = round half up of support x n; one literal: the m-th
    value in its direction; two or more: the smallest grid q whose joint count at the q-quantiles reaches m."""

    n = len(measured)
    m = max(1, half_up_count(float(support) * n))
    values = {str(c): pd.to_numeric(measured[str(c)], errors="coerce").to_numpy(dtype=float) for c, _ in literals}
    for c, d in literals:
        if str(d) not in DIRECTIONS:
            raise ValueError(f"{ANALYSIS}: literal direction must be one of {DIRECTIONS}, got {d}")
    if len(literals) == 1:
        c, d = str(literals[0][0]), str(literals[0][1])
        v = values[c]
        finite = np.isfinite(v)
        if not finite.any():
            return np.zeros(n, dtype=bool), [{"concept": c, "direction": d, "threshold": None, "q": None}], m
        ordered = np.sort(v[finite])
        k = min(m, int(finite.sum())) - 1
        threshold = float(ordered[k] if d == "low" else ordered[::-1][k])
        mask = finite & ((v <= threshold) if d == "low" else (v >= threshold))
        return mask, [{"concept": c, "direction": d, "threshold": threshold, "q": None}], m
    for q in quantile_grid(step):
        mask, rows = np.ones(n, dtype=bool), []
        for c, d in literals:
            c, d = str(c), str(d)
            v = values[c]
            finite = np.isfinite(v)
            threshold = float(np.quantile(v[finite], q if d == "low" else 1.0 - q)) if finite.any() else np.nan
            mask &= finite & ((v <= threshold) if d == "low" else (v >= threshold))
            rows.append({"concept": c, "direction": d, "threshold": threshold if np.isfinite(threshold) else None, "q": q})
        if int(mask.sum()) >= m:
            return mask, rows, m
    return mask, rows, m


def noisy_labels(planted: np.ndarray, background: np.ndarray, noise: float, rng: np.random.Generator | None, label: str) -> tuple[np.ndarray, int]:
    """Planted labels with flip noise: k planted rows take their background decision, k unplanted rows take the planted
    label (planted rows drawn first, then unplanted rows, both without replacement)."""

    labels = np.where(planted, label, np.asarray(background, dtype=object)).astype(object)
    k = half_up_count(float(noise) * int(planted.sum()))
    if k and rng is not None:
        pos, neg = np.flatnonzero(planted), np.flatnonzero(~planted)
        out_rows = rng.choice(pos, size=min(k, pos.size), replace=False)
        in_rows = rng.choice(neg, size=min(k, neg.size), replace=False)
        labels[out_rows] = np.asarray(background, dtype=object)[out_rows]
        labels[in_rows] = label
    return labels, k


def score(fit: dict[str, Any], planted_concepts: set[str], planted: np.ndarray, label: str) -> dict[str, Any]:
    """Recovery, partial, false and background admissions, and the best Jaccard index of an admitted planted rule."""

    from ...rough_sets import ELIGIBLE

    admitted = [r for r in fit["gated"].rules if r.eligibility == ELIGIBLE]
    states = fit["states"]
    kinds = {"recovered": 0, "partial": 0, "false": 0, "background": 0}
    best = None
    for r in admitted:
        feats = {str(f) for f, _ in r.antecedent}
        if str(r.consequent) != label:
            kinds["background"] += 1
            continue
        kind = "recovered" if feats == planted_concepts else "partial" if feats & planted_concepts else "false"
        kinds[kind] += 1
        covered = np.ones(len(states), dtype=bool)
        for f, s in r.antecedent:
            covered &= (states[f].astype(str) == str(s)).to_numpy() if f in states.columns else False
        union = int((covered | planted).sum())
        jaccard = int((covered & planted).sum()) / union if union else None
        if jaccard is not None and (best is None or jaccard > best):
            best = jaccard
    return {"n_eligible_concepts": len(fit["attributes"]), "planted_concepts_eligible": planted_concepts <= set(fit["attributes"]),
            "n_induced": len(fit["induced"].rules), "n_admitted": len(admitted), "recovered": kinds["recovered"] > 0,
            "n_recovered_rules": kinds["recovered"], "n_partial": kinds["partial"], "n_false": kinds["false"], "n_background": kinds["background"],
            "best_jaccard": best}


def run(pctx: Any) -> dict[str, Any]:
    from ..exploratory.common import observed
    from ...rule_pipeline import fit_rulebook
    from ...stages import BundleError, _cluster_ids
    from ...wedd import CutSet
    from .b25_pooled_admission import frozen_gate_parts

    acfg = pctx.analysis_cfg(ANALYSIS)
    out = pctx.out_dir(ANALYSIS)
    study = pctx.study
    require_registered(pctx, ANALYSIS, [ESTIMATOR])
    if list(acfg.get("partitions") or []):
        raise ValueError(f"{ANALYSIS}: acdc_dev only; analyses.B36.partitions must be empty")
    label = str(acfg["planted_label"])
    rules = {str(k): [[str(c), str(d)] for c, d in v] for k, v in acfg["rules"].items()}
    supports, noises = [float(s) for s in acfg["supports"]], [float(x) for x in acfg["noise"]]
    reps_cfg, seed, step = dict(acfg["replicates"]), int(acfg["seed"]), float(acfg["quantile_step"])
    arms = [str(a) for a in acfg["arms"]]
    if set(arms) - set(ARMS):
        raise ValueError(f"{ANALYSIS}: arms must be among {ARMS}, got {arms}")
    policy = dict(study.rule_policy)
    profile = str(study.wedd["primary_profile"])
    n_folds = int(policy["validation_gate"]["folds"])
    cuts = CutSet.from_dict(pctx.read_json(f"thresholds/d_model_{profile}.json"))
    candidates = [c for c in study.rule_candidates() if c in cuts.features]
    unknown = sorted({c for lits in rules.values() for c, _ in lits} - set(candidates))
    if unknown:
        raise ValueError(f"{ANALYSIS}: planted concepts {unknown} are not rule candidates {candidates}")
    try:
        dev, _, substrate = frozen_gate_parts(pctx, candidates, n_folds)
    except (BundleError, ValueError) as exc:
        raise type(exc)(f"{COMMAND} {ANALYSIS}: the rows and substrate of the frozen gate: {exc}") from exc
    gate_ids = [str(s) for s in dev.index]
    tokens = identifier_tokens(gate_ids)
    folds = dev["fold"].to_numpy(dtype=int)
    background = dev["decision"].astype(str).to_numpy(dtype=object)
    b_all = pctx.read_parquet("semantics/B_ACDC.parquet").set_index("sample_id")
    b_all.index = b_all.index.astype(str)
    measured = pd.DataFrame({c: observed(b_all.loc[gate_ids], c) for c in candidates}, index=gate_ids)
    oof = pctx.read_parquet("oof/bhat_oof_ACDC_dev.parquet").set_index("sample_id")
    oof.index = oof.index.astype(str)
    mean_oof = pctx.read_parquet("transitions/comparator_mean.parquet").set_index("sample_id")
    manifest = split_manifest(pctx, "acdc_dev")
    members = [s for s in manifest.loc[manifest["partition"].astype(str) == "acdc_dev", "sample_id"].astype(str) if s in b_all.index]
    anchors = pd.Series([s.split(":", 1)[1] for s in gate_ids], index=gate_ids)
    clusters = _cluster_ids(manifest, gate_ids)
    arm_inputs = {"measured": {"rulebook_id": "measured_oracle", "values": measured, "substrate_fn": None, "oof": None, "mean_oof": None},
                  "reconstructed": {"rulebook_id": "d_model", "values": oof.loc[gate_ids, candidates], "substrate_fn": substrate,
                                    "oof": oof.loc[gate_ids], "mean_oof": mean_oof.reindex(gate_ids)}}
    threshold_rows, scenario_rows = [], []
    for i_rule, (rule_id, literals) in enumerate(rules.items()):
        concepts = {c for c, _ in literals}
        for i_sup, support in enumerate(supports):
            planted, thresholds, m = planted_rows(measured, literals, support, step)
            threshold_rows.extend({"rule": rule_id, "support": support, "m_target": m, "n_planted": int(planted.sum()), "n_rows": len(gate_ids), **t}
                                  for t in thresholds)
            for i_noise, noise in enumerate(noises):
                n_rep = int(reps_cfg["zero_noise"] if noise == 0 else reps_cfg["nonzero_noise"])
                streams = np.random.SeedSequence(seed, spawn_key=(i_rule, i_sup, i_noise)).spawn(n_rep)
                for r in range(n_rep):
                    labels, k = noisy_labels(planted, background, noise, np.random.default_rng(streams[r]), label)
                    decision = pd.Series(labels, index=gate_ids, dtype=object).astype(str)

                    def decision_fn(train: np.ndarray, target: np.ndarray, _labels: np.ndarray = labels) -> np.ndarray:
                        return _labels[np.asarray(target, dtype=int)]

                    for arm in arms:
                        spec = arm_inputs[arm]
                        fit = fit_rulebook(rulebook_id=spec["rulebook_id"], values=spec["values"], decision=decision, anchors=anchors, folds=folds,
                                           profile=profile, study=study, decision_fn=decision_fn, substrate_fn=spec["substrate_fn"],
                                           reference=b_all.loc[gate_ids], oof=spec["oof"], mean_oof=spec["mean_oof"],
                                           availability=b_all.loc[members], n_jobs=pctx.jobs, clusters=clusters)
                        scenario_rows.append({"rule": rule_id, "literals": " AND ".join(f"{c} {d}" for c, d in literals), "n_literals": len(literals),
                                              "support": support, "m_target": m, "n_planted": int(planted.sum()), "noise": noise, "k_flipped": k,
                                              "replicate": r, "arm": arm, "n_rows": len(gate_ids), **score(fit, concepts, planted, label)})
    scen = pd.DataFrame(scenario_rows)
    summary_rows = []
    if len(scen):
        for (rule_id, support, noise, arm), g in scen.groupby(["rule", "support", "noise", "arm"], sort=False):
            jac = pd.to_numeric(g["best_jaccard"], errors="coerce")
            summary_rows.append({"rule": rule_id, "literals": g["literals"].iloc[0], "support": support, "noise": noise, "arm": arm,
                                 "n_replicates": int(len(g)), **proportion("recovered", int(g["recovered"].sum()), int(len(g))),
                                 **proportion("any_false_admission", int((g["n_false"] > 0).sum()), int(len(g))),
                                 "mean_n_false": float(g["n_false"].mean()), "mean_n_partial": float(g["n_partial"].mean()),
                                 "mean_n_background": float(g["n_background"].mean()),
                                 "planted_concepts_eligible_k": int(g["planted_concepts_eligible"].sum()),
                                 "mean_best_jaccard": float(jac.mean()) if jac.notna().any() else None})
    paths = {"thresholds": out / "planted_thresholds.parquet", "scenarios": out / "scenario_table.parquet", "summary_table": out / "recovery_summary.parquet",
             "summary": out / "summary.json"}
    write_checked_table(pd.DataFrame(threshold_rows), paths["thresholds"], pctx, tokens)
    write_checked_table(scen, paths["scenarios"], pctx, tokens)
    write_checked_table(pd.DataFrame(summary_rows), paths["summary_table"], pctx, tokens)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "estimator": ESTIMATOR, "planted_label": label, "rules": rules,
                     "supports": supports, "noise": noises, "replicates": reps_cfg, "seed": seed, "threshold_rule": acfg["threshold_rule"],
                     "noise_rule": acfg["noise_rule"], "arms": acfg["arms"], "scoring": acfg["scoring"], "n_rows": len(gate_ids),
                     "n_fits": int(len(scen)), "rows": summary_rows})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), list(paths.values()), {"n_rows": len(gate_ids), "n_fits": int(len(scen)), "reading": None})
    return {"n_rows": len(gate_ids), "n_fits": int(len(scen))}
