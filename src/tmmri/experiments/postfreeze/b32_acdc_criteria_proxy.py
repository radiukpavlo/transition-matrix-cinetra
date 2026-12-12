"""B32: a proxy of the published ACDC diagnostic criteria on measured and reconstructed concepts
(``configs/exploratory_postfreeze_v606.yaml`` analyses.B32; SPECIFICATION.md 6.0.6 Section 13.10; Decision D56; no
reading).

The criteria of ``analyses.B32.criteria`` are fixed in the amendment before any computation: the published ACDC
thresholds as read on the organisers' pages, confirmed by the owner on 2026-12-06 (DCM|MINF: LVEF < 40 %; HCM: LV mass
index > 110 g/m2 and LVEF > 55 %; ARV: RV EDV index > 110 mL/m2 or RVEF < 40 %).  The proxy is not the organisers'
diagnostic procedure: it omits regional wall motion, segmental wall thickness (the concepts hold only the global mean
end-diastolic thickness) and the guidance for borderline cases.  The classes are applied in the order of ``analyses.B32.classes`` (the first class
whose criteria hold; the last class, NOR, is the remainder) with three-valued logic: a criterion with a missing input
is unknown; a class is assigned when its criteria hold (``all``: every criterion true; ``any``: one true), excluded
when they fail (``all``: one false; ``any``: every criterion false), and otherwise the case is not classifiable
(counted, not scored).  Indexed concepts divide the volume or mass by the measured BSA of the case, also for B-hat.

B holds no regional wall motion or scar, so the proxy cannot separate MINF from DCM: both form one class DCM|MINF,
and the dataset label and the ``d_model`` decisions are mapped onto the same four classes (``class_map``) before any
comparison.  Per partition (``acdc_dev_oof``: recorded nested out-of-fold B-hat and the recorded cross-fitted
decisions; ``acdc_test``: frozen-bundle B-hat and the recorded decisions): the class counts of every source, the
cross-tabulation of every pair, and the proportion in the same class (Wilson) and Cohen's kappa (cluster bootstrap)
of rule(B) against rule(B-hat), of each against ``d_model`` and against the dataset label, and of ``d_model``
against the label.  No output carries a case or subject identifier.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .common import COMMAND, clean, load_partition, reference_labels
from .lane_v604 import block_partitions, identifier_tokens, kappa_row, proportion, write_checked_json, write_checked_table

ANALYSIS = "B32"
OPS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal}
NOT_CLASSIFIABLE = "NOT_CLASSIFIABLE"
SOURCES = ("rule_measured", "rule_reconstructed", "d_model", "dataset_label")
PAIRS = (("rule_measured", "rule_reconstructed"), ("rule_measured", "d_model"), ("rule_reconstructed", "d_model"),
         ("rule_measured", "dataset_label"), ("rule_reconstructed", "dataset_label"), ("d_model", "dataset_label"))


def parse_criteria(acfg: Mapping[str, Any]) -> tuple[list[str], dict[str, tuple[str, list[dict[str, Any]]]]]:
    """(classes in order, {class: (mode, criteria)}) after checking the criteria: every class but the last has criteria
    under exactly one of ``all`` or ``any``, the last (the remainder) has none, every criterion names a concept, an
    operator of ``OPS`` and a finite numeric value; anything else refuses before any output."""

    classes = [str(c) for c in acfg["classes"]]
    raw = dict(acfg.get("criteria") or {})
    if len(set(classes)) != len(classes) or len(classes) < 2:
        raise ValueError(f"{ANALYSIS}: analyses.B32.classes must list at least two distinct classes, got {classes}")
    if set(raw) != set(classes[:-1]):
        raise ValueError(f"{ANALYSIS}: analyses.B32.criteria must cover exactly the classes before the remainder {classes[-1]}, got {sorted(raw)}")
    parsed = {}
    for c in classes[:-1]:
        entry = dict(raw[c] or {})
        modes = [m for m in ("all", "any") if m in entry]
        if len(modes) != 1 or set(entry) != set(modes) or not entry[modes[0]]:
            raise ValueError(f"{ANALYSIS}: the criteria of {c} need exactly one non-empty list under 'all' or 'any'")
        rows = []
        for crit in entry[modes[0]]:
            crit = dict(crit)
            if str(crit.get("op")) not in OPS or not crit.get("concept"):
                raise ValueError(f"{ANALYSIS}: criterion {crit} of {c} needs a concept and an operator in {sorted(OPS)}")
            value = crit.get("value")
            if value is None or isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(float(value)):
                raise ValueError(f"{ANALYSIS}: criterion {crit['concept']} {crit['op']} of {c} needs a finite numeric value in "
                                 f"configs/exploratory_postfreeze_v606.yaml analyses.B32.criteria, got {value!r}")
            rows.append({"concept": str(crit["concept"]), "op": str(crit["op"]), "value": float(value), "source": crit.get("source")})
        parsed[c] = (modes[0], rows)
    return classes, parsed


def concept_frame(values: pd.DataFrame, bsa: pd.Series, indexed: Mapping[str, str], concepts: Sequence[str]) -> pd.DataFrame:
    """The criterion inputs per case: a concept of ``indexed`` is its base value divided by the BSA (positive BSA
    only), any other concept is read as is; NaN where an input is missing."""

    out = {}
    b = pd.to_numeric(bsa, errors="coerce").reindex(values.index)
    for c in concepts:
        base = indexed.get(c)
        if base is not None:
            v = pd.to_numeric(values[base], errors="coerce") if base in values.columns else pd.Series(np.nan, index=values.index)
            out[c] = (v / b.where(b > 0)).astype(float)
        else:
            out[c] = pd.to_numeric(values[c], errors="coerce").astype(float) if c in values.columns else pd.Series(np.nan, index=values.index)
    return pd.DataFrame(out, index=values.index)


def apply_proxy(frame: pd.DataFrame, classes: Sequence[str], criteria: Mapping[str, tuple[str, list[dict[str, Any]]]]) -> pd.Series:
    """The proxy class of every row (three-valued logic; ``NOT_CLASSIFIABLE`` when a class can be neither assigned nor
    excluded before a class is assigned)."""

    n = len(frame)
    label = np.full(n, None, dtype=object)
    open_rows = np.ones(n, dtype=bool)
    for c in classes[:-1]:
        mode, rows = criteria[c]
        known = np.column_stack([frame[r["concept"]].notna().to_numpy() for r in rows])
        truth = np.column_stack([OPS[r["op"]](frame[r["concept"]].to_numpy(dtype=float), r["value"]) & frame[r["concept"]].notna().to_numpy()
                                 for r in rows])
        false = known & ~truth
        if mode == "all":
            is_true, is_false = truth.all(axis=1), false.any(axis=1)
        else:
            is_true, is_false = truth.any(axis=1), false.all(axis=1)
        label[open_rows & is_true] = c
        label[open_rows & ~is_true & ~is_false] = NOT_CLASSIFIABLE
        open_rows &= is_false
    label[open_rows] = classes[-1]
    return pd.Series(label, index=frame.index, dtype=object)


def mapped(labels: pd.Series, class_map: Mapping[str, str]) -> pd.Series:
    """Labels on the proxy scale (``class_map``); a label outside the map or missing is None."""

    return pd.Series([class_map.get(str(v)) if isinstance(v, str) else None for v in labels.tolist()], index=labels.index, dtype=object)


def scored(labels: pd.Series) -> pd.Series:
    return labels.where(labels.notna() & (labels.astype(str) != NOT_CLASSIFIABLE))


def run(pctx: Any) -> dict[str, Any]:
    from ..exploratory.common import observed

    acfg = pctx.analysis_cfg(ANALYSIS)
    classes, criteria = parse_criteria(acfg)                    # refuses a malformed criterion before any output
    class_map = {str(k): str(v) for k, v in acfg["class_map"].items()}
    if set(class_map.values()) - set(classes):
        raise ValueError(f"{ANALYSIS}: analyses.B32.class_map maps onto classes outside {classes}")
    indexed = {str(k): str(v) for k, v in acfg["indexed"].items()}
    concepts = sorted({r["concept"] for _, rows in criteria.values() for r in rows})
    out = pctx.out_dir(ANALYSIS)
    included, skipped = block_partitions(pctx, [str(p) for p in acfg["partitions"]], f"{COMMAND} {ANALYSIS}")
    count_rows, cross_rows, agree_rows, tokens = [], [], [], set()
    for label, split in included:
        part = load_partition(pctx, split)
        tokens |= identifier_tokens(part.ids)
        bases = sorted({indexed.get(c, c) for c in concepts})
        measured = part.observed(bases)
        bsa = observed(part.b, "bsa_m2")
        recon = part.bhat.reindex(index=part.ids, columns=bases).apply(pd.to_numeric, errors="coerce")
        if split == "acdc_dev":
            dec = pctx.read_parquet("formal/d_model_crossfit_ACDC_dev.parquet").set_index("sample_id")["d_model_crossfit"]
        else:
            dec = pctx.read_parquet(f"inference/d_model_{split}.parquet").set_index("sample_id")["d_model"]
        dec.index = dec.index.astype(str)
        sources = {"rule_measured": apply_proxy(concept_frame(measured, bsa, indexed, concepts), classes, criteria),
                   "rule_reconstructed": apply_proxy(concept_frame(recon, bsa, indexed, concepts), classes, criteria),
                   "d_model": mapped(dec.reindex(part.ids), class_map),
                   "dataset_label": mapped(reference_labels(pctx, split).reindex(part.ids), class_map)}
        for name, lab in sources.items():
            values = lab.astype(object)
            count_rows.append({"partition": label, "source": name, "n_cases": len(part.ids),
                               **{f"n_{c}": int((values == c).sum()) for c in classes},
                               "n_not_classifiable": int((values == NOT_CLASSIFIABLE).sum()), "n_missing": int(values.isna().sum())})
        for a, b in PAIRS:
            sa, sb = scored(sources[a]), scored(sources[b])
            both = sa.notna() & sb.notna()
            cross_rows.extend({"partition": label, "row_source": a, "column_source": b, "row_class": x, "column_class": y,
                               "n": int(((sa == x) & (sb == y) & both).sum())} for x in classes for y in classes)
            k = int((sa[both].astype(str) == sb[both].astype(str)).sum())
            agree_rows.append({"partition": label, "row_source": a, "column_source": b, "n_cases": len(part.ids),
                               "n_not_scored": int((~both).sum()), **proportion("same_class", k, int(both.sum())),
                               **kappa_row(sa.where(both), sb.where(both), part.clusters, pctx.boot)})
    paths = {"counts": out / "proxy_class_counts.parquet", "crosstab": out / "proxy_crosstab.parquet", "agreement": out / "proxy_agreement.parquet",
             "summary": out / "summary.json"}
    write_checked_table(pd.DataFrame(count_rows), paths["counts"], pctx, tokens)
    write_checked_table(pd.DataFrame(cross_rows, columns=["partition", "row_source", "column_source", "row_class", "column_class", "n"]),
                        paths["crosstab"], pctx, tokens)
    write_checked_table(pd.DataFrame(agree_rows), paths["agreement"], pctx, tokens)
    summary = clean({"analysis": ANALYSIS, "label": "EXPLORATORY_POST_HOC", "reading": None, "method": acfg["method"], "classes": classes,
                     "criteria": {c: {"mode": m, "criteria": rows} for c, (m, rows) in criteria.items()}, "class_map": class_map,
                     "merged_classes": acfg["merged_classes"], "indexing": acfg["indexing"], "missing": acfg["missing"],
                     "sources": acfg["sources"], "confirmed": acfg["confirmed"], "omitted": acfg["omitted"], "limits": acfg["limits"],
                     "decisions": acfg["decisions"], "not_computed": acfg["not_computed"], "included": [lab for lab, _ in included],
                     "not_executed": skipped, "rows": agree_rows})
    write_checked_json(summary, paths["summary"], pctx, tokens)
    pctx.write_provenance(ANALYSIS, dict(pctx.verified_log), list(paths.values()),
                          {"included": [lab for lab, _ in included], "not_executed": skipped, "reading": None})
    return {"included": [lab for lab, _ in included], "not_executed": skipped}
