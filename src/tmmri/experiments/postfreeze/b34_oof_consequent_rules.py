"""B34: rule discovery and admission with the out-of-fold decisions as consequent (``configs/exploratory_postfreeze_v606.yaml``
analyses.B34; SPECIFICATION.md 6.0.6 Section 13.10; no reading; acdc_dev only).

* **Rows, substrate and fold predictors.**  As the frozen Section 11.6 gate of the ``d_model`` rulebook
  (:func:`tmmri.experiments.postfreeze.b25_pooled_admission.frozen_gate_parts`): the non-critical-QC acdc_dev gate rows
  in their recorded outer folds, the recorded nested out-of-fold B-hat, the recorded nested inner out-of-fold substrate
  of the gate (never refitted), and the audited predictor refitted without each outer fold, which must reproduce the
  recorded cross-fitted decisions on every held-out fold (else the analysis refuses).
* **Consequent.**  The recorded cross-fitted decisions (``formal/d_model_crossfit_ACDC_dev.parquet``) instead of the
  final in-sample ``d_model`` of the registered rule layer.  In gate fold f the held-out rows keep the decisions of the
  predictor refitted without fold f (as registered), and the training rows take out-of-fold decisions within the
  training folds: for each training fold g, the predictor refitted on the training folds without g.
* **Rule layer.**  :func:`tmmri.rule_pipeline.fit_rulebook` exactly as the registered ``d_model`` call: WEDD cuts
  supervised by the consequent, the cut-stability bootstrap, semantic eligibility, variable-precision discovery and the
  cross-fitted gate, with the frozen ``configs/wedd.yaml``, ``configs/rule_policy.yaml`` and threshold bootstrap.  The
  fitted objects are written and hashed (``FROZEN.json``) before the ledger and the comparison are computed.
* **Reported.**  The candidate ledger (as B15/B25) and the admitted rulebook, beside the registered ``d_model``
  rulebook: cuts, eligible concepts, induced and admitted rules (by rule identity).  No evaluated partition is read.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from .candidate_ledger import ledger
from .common import COMMAND, clean, split_manifest, write_json, write_table
from .lane_v603 import check_frozen, freeze
from .lane_v604 import identifier_tokens, write_checked_json, write_checked_table
from .lane_v606 import require_registered

ANALYSIS = "B34"
ESTIMATOR = "rulebook_oof_consequent_d_model"
RULEBOOK = "d_model"


def oof_decision_fn(fold_predictor: Any, folds: np.ndarray) -> Any:
    """``decision_fn(train, target)`` of the gate: out of fold within ``train`` when ``target`` is ``train`` itself
    (each training fold g from the predictor refitted on the training folds without g), else the predictor refitted on
    ``train``."""

    folds = np.asarray(folds, dtype=int)

    def decision_fn(train: np.ndarray, target: np.ndarray) -> np.ndarray:
        train, target = np.asarray(train, dtype=int), np.asarray(target, dtype=int)
        if target.size == train.size and np.array_equal(np.sort(target), np.sort(train)):
            out = np.empty(target.size, dtype=object)
            for g in sorted({int(v) for v in folds[train]}):
                rows = folds[target] == g
                out[rows] = fold_predictor(train[folds[train] != g], target[rows])
            return out
        return np.asarray(fold_predictor(train, target), dtype=object)

    return decision_fn


def record_identity(record: dict[str, Any]) -> str:
    from ...rough_sets import rule_identity

    return rule_identity([(str(a["feature"]), str(a["state"])) for a in record.get("antecedents", [])], str(record["consequent"]))


def signature(record: dict[str, Any]) -> str:
    return " AND ".join(f"{a['feature']}={a['state']}" for a in record.get("antecedents", [])) + f" -> {record['consequent']}"


def comparison(registered_induced: list[dict[str, Any]], registered_admitted: list[dict[str, Any]], induced: list[dict[str, Any]],
               admitted: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per rule identity in any of the four rule sets (no anchors)."""

    sets = {"registered_induced": registered_induced, "registered_admitted": registered_admitted, "oof_induced": induced, "oof_admitted": admitted}
    keyed = {name: {record_identity(r): r for r in rows} for name, rows in sets.items()}
    order = list(dict.fromkeys(k for rows in keyed.values() for k in rows))
    out = []
    for key in order:
        first = next(rows[key] for rows in keyed.values() if key in rows)
        own = keyed["oof_induced"].get(key) or {}
        out.append({"signature": signature(first), "consequent": first["consequent"], "length": len(first.get("antecedents", [])),
                    **{f"in_{name}": key in rows for name, rows in keyed.items()},
                    "oof_fit_antecedent_n_patients": own.get("fit_antecedent_n_patients"), "oof_fit_joint_n_patients": own.get("fit_joint_n_patients"),
                    "oof_fit_confidence": own.get("fit_confidence"),
                    "oof_crossfit_matched_n_patients": (keyed["oof_admitted"].get(key) or {}).get("crossfit_matched_n_patients"),
                    "oof_crossfit_wilson_lower": (keyed["oof_admitted"].get(key) or {}).get("crossfit_wilson_lower")})
    return pd.DataFrame(out, columns=["signature", "consequent", "length", *[f"in_{n}" for n in sets], "oof_fit_antecedent_n_patients",
                                      "oof_fit_joint_n_patients", "oof_fit_confidence", "oof_crossfit_matched_n_patients", "oof_crossfit_wilson_lower"])


def run(pctx: Any) -> dict[str, Any]:
    from ...rough_sets import ELIGIBLE
    from ...rule_pipeline import fit_rulebook, gate_and_apply, rulebook_payload
    from ...stages import BundleError, _cluster_ids
    from ...wedd import CutSet
    from .b25_pooled_admission import frozen_gate_parts

    acfg = pctx.analysis_cfg(ANALYSIS)
    out = pctx.out_dir(ANALYSIS)
    study = pctx.study
    require_registered(pctx, ANALYSIS, [ESTIMATOR])
    if list(acfg.get("partitions") or []):
        raise ValueError(f"{ANALYSIS}: acdc_dev only; analyses.B34.partitions must be empty")
    policy = dict(study.rule_policy)
    profile = str(study.wedd["primary_profile"])
    n_folds = int(policy["validation_gate"]["folds"])
    cuts_rel = f"thresholds/d_model_{profile}.json"
    registered_cuts = CutSet.from_dict(pctx.read_json(cuts_rel))
    candidates = [c for c in study.rule_candidates() if c in registered_cuts.features]
    try:
        dev, fold_predictor, substrate = frozen_gate_parts(pctx, candidates, n_folds)
    except (BundleError, ValueError) as exc:
        raise type(exc)(f"{COMMAND} {ANALYSIS}: the rows, substrate and fold predictors of the frozen gate: {exc}") from exc
    gate_ids = [str(s) for s in dev.index]
    tokens = identifier_tokens(gate_ids)
    folds = dev["fold"].to_numpy(dtype=int)
    cross = pctx.read_parquet("formal/d_model_crossfit_ACDC_dev.parquet").set_index("sample_id")
    cross.index = cross.index.astype(str)
    decision = cross["d_model_crossfit"].reindex(gate_ids).astype(str)
    oof = pctx.read_parquet("oof/bhat_oof_ACDC_dev.parquet").set_index("sample_id")
    oof.index = oof.index.astype(str)
    values = oof.loc[gate_ids, candidates]
    b_all = pctx.read_parquet("semantics/B_ACDC.parquet").set_index("sample_id")
    mean_oof = pctx.read_parquet("transitions/comparator_mean.parquet").set_index("sample_id")
    manifest = split_manifest(pctx, "acdc_dev")
    members = [s for s in manifest.loc[manifest["partition"].astype(str) == "acdc_dev", "sample_id"].astype(str) if s in b_all.index]
    anchors = pd.Series([s.split(":", 1)[1] for s in gate_ids], index=gate_ids)
    decision_fn = oof_decision_fn(fold_predictor, folds)
    fit = fit_rulebook(rulebook_id=RULEBOOK, values=values, decision=decision, anchors=anchors, folds=folds, profile=profile, study=study,
                       decision_fn=decision_fn, substrate_fn=substrate, reference=b_all.loc[gate_ids], oof=oof.loc[gate_ids],
                       mean_oof=mean_oof.reindex(gate_ids), availability=b_all.loc[members], n_jobs=pctx.jobs, clusters=_cluster_ids(manifest, gate_ids))
    provenance = {"analysis": ANALYSIS, "estimator_id": ESTIMATOR, "consequent": "recorded cross-fitted decisions (out of fold)",
                  "gate_consequent": "held-out: predictor without fold f; training: out of fold within the training folds",
                  "gate_substrate": "recorded nested inner out-of-fold B-hat (frozen gate)"}
    name, payload = rulebook_payload(RULEBOOK, fit["gated"], fit["gate"], provenance)   # its anchors stay in the run root (models/)
    mdir = out / "models" / ESTIMATOR
    mdir.mkdir(parents=True, exist_ok=True)
    written = [write_json(fit["cuts"].to_dict(), mdir / f"cuts_{profile}.json", pctx), write_table(fit["stability"], mdir / "stability.parquet", pctx),
               write_table(fit["eligibility"], mdir / "eligibility.parquet", pctx), write_table(fit["gate"], mdir / "gate.parquet", pctx),
               write_json(payload, mdir / name, pctx)]
    frozen = freeze(pctx, mdir, written, {"estimator_id": ESTIMATOR, "fit_partition": "acdc_dev", "rulebook_file": name, "n_rows": len(gate_ids),
                                          "attributes": list(fit["attributes"]), "n_eligible_rules": len(payload.get("records", [])), **provenance})
    check_frozen(mdir, frozen)

    def gate_fn(book: Any) -> pd.DataFrame:
        return gate_and_apply(values=values, decision_fn=decision_fn, folds=folds, rule_policy=policy, book=book, profile=profile, wedd_cfg=study.wedd,
                              anchors=anchors.to_numpy(dtype=object), substrate_fn=substrate, registry=study.registry, rulebook_id=RULEBOOK,
                              attributes=list(fit["attributes"]))[0]

    table, ledger_summary = ledger(rulebook="d_model_oof_consequent", states=fit["states"], decision=decision, attributes=list(fit["attributes"]),
                                   book=fit["induced"], gate_table=fit["gate"], gate_fn=gate_fn, policy=policy, registry=study.registry, cuts=fit["cuts"],
                                   stability=fit["stability"], agreement_reference="the predictor refitted without the held-out fold (as registered)")
    # The registered d_model rulebook, read from the frozen run.
    reg_induced = list(pctx.read_json(f"rules/{RULEBOOK}/rulebook_induced.json").get("records", []))
    reg_admitted = list(pctx.read_json(f"rules/{RULEBOOK}/rulebook.json").get("records", [])) if pctx.exists(f"rules/{RULEBOOK}/rulebook.json") else []
    reg_eligible = [str(a) for a in pctx.read_json("rules/semantic_eligibility.json")["rulebooks"][RULEBOOK]["eligible_features"]]
    own_induced = fit["induced"].to_records()
    own_admitted = [r.to_record(RULEBOOK) for r in fit["gated"].rules if r.eligibility == ELIGIBLE]
    rules = comparison(reg_induced, reg_admitted, own_induced, own_admitted)
    reg_cuts, own_cuts = registered_cuts.cuts(), fit["cuts"].cuts()
    cut_rows = [{"concept": c, "registered_cuts": json.dumps(reg_cuts.get(c, [])), "oof_consequent_cuts": json.dumps(own_cuts.get(c, [])),
                 "registered_n_cuts": len(reg_cuts.get(c, [])), "oof_consequent_n_cuts": len(own_cuts.get(c, []))} for c in candidates]
    elig = fit["eligibility"].set_index("feature")
    elig_rows = [{"concept": c, "registered_eligible": c in reg_eligible, "oof_consequent_eligible": c in fit["attributes"],
                  **{k: elig.at[c, k] for k in elig.columns if k not in ("rulebook",) and c in elig.index and not isinstance(elig.at[c, k], (list, dict))}}
                 for c in candidates]
    counts = {"n_rows": len(gate_ids), "consequent_counts": {str(k): int(v) for k, v in decision.value_counts().sort_index().items()},
              "n_eligible_concepts": len(fit["attributes"]), "n_induced": len(own_induced), "n_admitted": len(own_admitted),
              "registered_n_eligible_concepts": len(reg_eligible), "registered_n_induced": len(reg_induced), "registered_n_admitted": len(reg_admitted),
              "agreement_of_consequent_with_final_d_model": float((decision.to_numpy() == dev["decision"].astype(str).to_numpy()).mean())}
    paths = {"ledger": out / "candidate_ledger.parquet", "rejections": out / "rejection_counts_by_reason.parquet", "rules": out / "rule_comparison.parquet",
             "cuts": out / "cuts_comparison.parquet", "eligibility": out / "eligibility_comparison.parquet", "summary": out / "summary.json"}
    write_checked_table(table, paths["ledger"], pctx, tokens)
    write_checked_table(pd.DataFrame(ledger_summary["rejection_counts"], columns=["rulebook", "first_failed_condition", "n_candidates"]),
                        paths["rejections"], pctx, tokens)
    write_checked_table(rules, paths["rules"], pctx, tokens)
    write_checked_table(pd.DataFrame(cut_rows), paths["cuts"], pctx, tokens)
    write_checked_table(pd.DataFrame(elig_rows), paths["eligibility"], pctx, tokens)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "estimator": ESTIMATOR, "consequent": acfg["consequent"],
                     "gate_consequent": acfg["gate_consequent"], "rule_layer": acfg["rule_layer"], "frozen": {k: v for k, v in frozen.items() if k != "files"},
                     "frozen_files": frozen["files"], "counts": counts, "ledger": {k: v for k, v in ledger_summary.items() if k != "rejection_counts"},
                     "empty_rulebook": not own_admitted, "registered_empty_rulebook": not reg_admitted})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), [*written, mdir / "FROZEN.json", *paths.values()],
                          {"n_rows": len(gate_ids), "n_admitted": len(own_admitted), "registered_n_admitted": len(reg_admitted), "reading": None})
    return {"n_rows": len(gate_ids), "n_admitted": len(own_admitted), "registered_n_admitted": len(reg_admitted)}
