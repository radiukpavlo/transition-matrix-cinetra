"""Fourth post-freeze exploratory block B32-B37 (protocol-v6.0.6) on the synthetic frozen v6 run and the synthetic B10-B22
run of ``test_postfreeze_v603.py`` (algorithm controls only; never cohort results): the protocol-v6.0.6 lock with the
D47 specification check and the D57 cut-off, the owner-confirmed B32 criteria, the three-valued proxy, the planted-rule thresholds and flip
noise, the out-of-fold gate consequent, the vendor folds, the B37 strata and its B17 reproduction refusal, the purity of
a B33 replicate, the identifier policy and that nothing is written outside the new run root; every analysis through
the CLI in the run order of D57.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_postfreeze_v603 import SECOND, SOURCE, _main, _postfreeze, _tree, lane  # noqa: F401  (lane is the module fixture)
from test_v6_cli import _edit_yaml
from tmmri import cli, stages
from tmmri import manuscript_tables as mt
from tmmri.experiments.postfreeze import b32_acdc_criteria_proxy as b32
from tmmri.experiments.postfreeze import b33_refit_variability as b33
from tmmri.experiments.postfreeze import b34_oof_consequent_rules as b34
from tmmri.experiments.postfreeze import b35_vendor_folds as b35
from tmmri.experiments.postfreeze import b36_planted_rules as b36
from tmmri.experiments.postfreeze import b37_uncertainty_strata as b37
from tmmri.experiments.postfreeze import lane_v606 as v606
from tmmri.runs import hash_path

RUN = "v6-postfreeze-20261206-1300"
ORDER = ("B37", "B32", "B35", "B34", "B33", "B36")            # D57 run order
OUTPUTS = {"B32": ("proxy_class_counts", "proxy_crosstab", "proxy_agreement"),
           "B33": ("fold_rho_table", "fold_rho_spread", "refit_bootstrap_table", "refit_replicates"),
           "B34": ("candidate_ledger", "rejection_counts_by_reason", "rule_comparison", "cuts_comparison", "eligibility_comparison"),
           "B35": ("vendor_folds", "lovo_rho_table", "lovo_rho_targets"),
           "B36": ("planted_thresholds", "scenario_table", "recovery_summary"),
           "B37": ("stratum_auroc_table", "mechanism_table", "reproduction_table")}
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "exploratory_postfreeze_v606.yaml"
def _fast(d: dict) -> None:
    d["statistics"]["bootstrap"]["replicates"] = 40
    d["statistics"]["b33_refit_bootstrap"]["replicates"] = 4
    d["statistics"]["b35_leave_one_vendor_out"]["min_clusters"] = 2
    d["analyses"]["B36"].update(rules={"P1": [["lv_ef_percent", "low"]], "P3": [["lv_edv_ml", "high"], ["lv_ef_percent", "low"]]},
                                supports=[0.2], noise=[0.0, 0.2], replicates={"zero_noise": 1, "nonzero_noise": 2})


@pytest.fixture(scope="module")
def block(lane):  # noqa: F811
    """The synthetic runs of the v6.0.3 tests with a fast copy of the v6.0.6 lane (the owner-confirmed B32 criteria)."""

    _edit_yaml(lane.study.parent / "exploratory_postfreeze_v606.yaml", _fast)
    return lane


@pytest.fixture(scope="module")
def outputs(block):
    """B32-B37 through the CLI in the run order of D57, with the trees of both source runs before and after."""

    before = {name: _tree(block.artifacts / name) for name in (SOURCE, SECOND)}
    data_before = _tree(block.data)
    for analysis in ORDER:
        _main(["run-postfreeze", "--analysis", analysis, *block.args, "--run-id", RUN, "--allow-unfrozen-synthetic"])
    return SimpleNamespace(before=before, after={name: _tree(block.artifacts / name) for name in (SOURCE, SECOND)}, data_before=data_before,
                           data_after=_tree(block.data), root=block.artifacts / RUN / "postfreeze")


def _ctx(block, artifacts=None, run_id: str = "v6-postfreeze-20261206-1900", synthetic: bool = True):
    return v606.make_v606_context(block.study, SOURCE, run_id, artifact_root=artifacts or block.artifacts, data_root=block.data,
                                  allow_unfrozen_synthetic=synthetic)


# ----------------------------------------------------------------------------------------------- unit checks


def test_lane_file_holds_the_owner_confirmed_b32_criteria_and_cut_off_rule():
    import yaml

    text = CONFIG.read_text(encoding="utf-8")
    assert "OWNER TO CONFIRM" not in text and "open_items" not in text
    cfg = yaml.safe_load(text)
    assert cfg["specification_version"] == "6.0.6" and cfg["label"] == "EXPLORATORY_POST_HOC"
    assert cfg["output"]["run_order"] == list(ORDER)
    classes, criteria = b32.parse_criteria(cfg["analyses"]["B32"])
    assert classes == ["DCM|MINF", "HCM", "ARV", "NOR"]
    assert {c: (mode, [(r["concept"], r["op"], r["value"]) for r in rows]) for c, (mode, rows) in criteria.items()} == {
        "DCM|MINF": ("all", [("lv_ef_percent", "<", 40.0)]),
        "HCM": ("all", [("lv_myocardial_mass_indexed_ed_g_m2", ">", 110.0), ("lv_ef_percent", ">", 55.0)]),
        "ARV": ("any", [("rv_edv_indexed_ml_m2", ">", 110.0), ("rv_ef_percent", "<", 40.0)])}
    assert set(cfg["analyses"]["B32"]["indexed"]) == {"rv_edv_indexed_ml_m2", "lv_myocardial_mass_indexed_ed_g_m2"}
    assert cfg["policy"]["cut_off_rule"] == {"tag": "protocol-v6.0.6", "days_after_tagger_date": 7, "time": "23:59", "utc_offset": "+02:00"}
    assert cfg["analyses"]["B36"]["supports"] == [0.1, 0.2, 0.3] and cfg["analyses"]["B36"]["noise"] == [0.0, 0.1, 0.2]


def test_d57_cut_off_is_resolved_from_the_tagger_date():
    from datetime import datetime, timedelta, timezone

    rule = {"tag": "protocol-v6.0.6", "days_after_tagger_date": 7, "time": "23:59", "utc_offset": "+02:00"}
    plus2 = timezone(timedelta(hours=2))
    assert v606.resolve_cut_off(rule, None) is None
    assert v606.resolve_cut_off(rule, datetime(2026, 12, 7, 10, 3, tzinfo=plus2)) == datetime(2026, 12, 14, 23, 59, tzinfo=plus2)
    # 23:30 UTC is already the next calendar day in UTC+2
    assert v606.resolve_cut_off(rule, datetime(2026, 12, 7, 23, 30, tzinfo=timezone.utc)) == datetime(2026, 12, 15, 23, 59, tzinfo=plus2)


def test_b32_three_valued_proxy_and_indexing():
    classes = ["DCM|MINF", "HCM", "ARV", "NOR"]
    criteria = {"DCM|MINF": ("all", [{"concept": "lv_ef_percent", "op": "<", "value": 40.0}]),
                "HCM": ("all", [{"concept": "mass_i", "op": ">", "value": 100.0}, {"concept": "lv_ef_percent", "op": ">=", "value": 50.0}]),
                "ARV": ("any", [{"concept": "rv_i", "op": ">", "value": 100.0}, {"concept": "rv_ef_percent", "op": "<", "value": 40.0}])}
    values = pd.DataFrame({"lv_ef_percent": [30, 60, 55, 55, np.nan, 55, 45, 55],
                           "mass": [100, 240, 100, 100, 100, np.nan, 100, 100],
                           "rv_edv_ml": [100, 100, 260, 100, 100, 100, 100, 100],
                           "rv_ef_percent": [50, 50, 50, 50, 50, 50, 50, np.nan]},
                          index=[f"c{i}" for i in range(8)])
    bsa = pd.Series(2.0, index=values.index)
    frame = b32.concept_frame(values, bsa, {"mass_i": "mass", "rv_i": "rv_edv_ml"}, ["lv_ef_percent", "mass_i", "rv_i", "rv_ef_percent"])
    assert frame.loc["c1", "mass_i"] == 120.0 and frame.loc["c2", "rv_i"] == 130.0
    out = b32.apply_proxy(frame, classes, criteria)
    assert out.tolist() == ["DCM|MINF", "HCM", "ARV", "NOR", b32.NOT_CLASSIFIABLE, b32.NOT_CLASSIFIABLE, "NOR", b32.NOT_CLASSIFIABLE]
    # c5: mass unknown and EF >= 50 true -> HCM neither assigned nor excluded; c7: RV index false and RVEF unknown -> ARV undecided
    zero = b32.concept_frame(values, pd.Series(0.0, index=values.index), {"mass_i": "mass"}, ["mass_i"])
    assert zero["mass_i"].isna().all()                                         # a BSA of zero gives no indexed value
    mapped = b32.mapped(pd.Series(["MINF", "DCM", "RV", "NOR", None, "X"]), {"DCM": "DCM|MINF", "MINF": "DCM|MINF", "RV": "ARV", "NOR": "NOR"})
    assert mapped.tolist() == ["DCM|MINF", "DCM|MINF", "ARV", "NOR", None, None]


def test_b36_planted_thresholds_and_flip_noise():
    measured = pd.DataFrame({"a": np.arange(20, dtype=float), "b": np.arange(20, dtype=float)[::-1]})
    measured.loc[3, "a"] = np.nan
    mask, rows, m = b36.planted_rows(measured, [["a", "low"]], 0.2, 0.01)
    assert m == 4 and mask.sum() == 4 and rows[0]["threshold"] == 4.0 and not mask[3]       # the missing row is never planted
    mask, rows, m = b36.planted_rows(measured, [["a", "high"]], 0.25, 0.01)
    assert m == 5 and mask.sum() == 5 and rows[0]["threshold"] == 15.0
    mask, rows, m = b36.planted_rows(measured, [["a", "high"], ["b", "low"]], 0.2, 0.01)
    assert mask.sum() >= m == 4 and all(r["q"] == rows[0]["q"] for r in rows)
    q_prev = round(rows[0]["q"] - 0.01, 10)                                    # the grid value below reaches fewer than m rows
    a, b = measured["a"].to_numpy(), measured["b"].to_numpy()
    fa, fb = np.isfinite(a), np.isfinite(b)
    joint = fa & fb & (a >= np.quantile(a[fa], 1 - q_prev)) & (b <= np.quantile(b[fb], q_prev))
    assert q_prev <= 0 or joint.sum() < m
    planted = np.zeros(20, dtype=bool)
    planted[:10] = True
    background = np.array(["NOR"] * 20, dtype=object)
    labels, k = b36.noisy_labels(planted, background, 0.2, np.random.default_rng(np.random.SeedSequence(1)), "PLANTED")
    assert k == 2 and (labels == "PLANTED").sum() == 10 and (labels[:10] == "PLANTED").sum() == 8
    again, _ = b36.noisy_labels(planted, background, 0.2, np.random.default_rng(np.random.SeedSequence(1)), "PLANTED")
    assert (again == labels).all()
    clean_labels, k0 = b36.noisy_labels(planted, background, 0.0, None, "PLANTED")
    assert k0 == 0 and (clean_labels[:10] == "PLANTED").all() and (clean_labels[10:] == "NOR").all()


def test_b36_scoring_kinds():
    from tmmri.rough_sets import ELIGIBLE

    def rule(antecedent, consequent, eligible=True):
        return SimpleNamespace(antecedent=tuple(antecedent), consequent=consequent, eligibility=ELIGIBLE if eligible else "CANDIDATE")

    states = pd.DataFrame({"a": ["s0", "s0", "s1", "s1"], "b": ["t0", "t1", "t0", "t1"]})
    planted = np.array([True, True, False, False])
    fit = {"gated": SimpleNamespace(rules=[rule([("a", "s0")], "PLANTED"), rule([("a", "s0"), ("b", "t0")], "PLANTED"), rule([("b", "t1")], "PLANTED"),
                                           rule([("b", "t0")], "NOR"), rule([("a", "s1")], "PLANTED", eligible=False)]),
           "states": states, "attributes": ["a", "b"], "induced": SimpleNamespace(rules=[1, 2, 3, 4, 5])}
    s = b36.score(fit, {"a"}, planted, "PLANTED")
    assert s["recovered"] and s["n_recovered_rules"] == 1 and s["n_partial"] == 1 and s["n_false"] == 1 and s["n_background"] == 1
    assert s["n_admitted"] == 4 and s["best_jaccard"] == 1.0 and s["planted_concepts_eligible"]


def test_b34_gate_consequent_is_out_of_fold_within_the_training_folds():
    folds = np.array([1, 1, 2, 2, 3, 3])
    calls = []

    def predictor(train, target):
        calls.append((tuple(int(i) for i in train), tuple(int(i) for i in target)))
        return np.array([f"fit{''.join(str(int(folds[i])) for i in sorted(set(folds[train])))}" for _ in target], dtype=object)

    fn = b34.oof_decision_fn(predictor, folds)
    train, held = np.array([0, 1, 2, 3]), np.array([4, 5])
    assert fn(train, held).tolist() == ["fit12", "fit12"]                                   # held-out: the predictor without fold 3
    assert fn(train, train).tolist() == ["fit2", "fit2", "fit1", "fit1"]                    # training rows: out of fold within folds 1-2
    assert ((2, 3), (0, 1)) in calls and ((0, 1), (2, 3)) in calls


def test_b35_inner_folds_and_b37_strata():
    clusters = pd.Series([f"MMS:c{i:02d}" for i in range(23)])
    folds = b35.inner_folds(clusters, "protocol-v6.0.6/B35", 5)
    assert sorted(np.unique(folds, return_counts=True)[1].tolist()) == [4, 4, 5, 5, 5]
    assert (b35.inner_folds(clusters, "protocol-v6.0.6/B35", 5) == folds).all()
    values = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan])
    lab, cuts = b37.tertiles(values)
    assert lab.tolist() == ["lower", "lower", "middle", "middle", "upper", "upper", None] and cuts == pytest.approx([8 / 3, 13 / 3])
    z = pd.DataFrame({"a": [1.0, np.nan, 3.0], "b": [3.0, np.nan, np.nan], "c": [2.0, 1.0, np.nan]})
    assert b37.size_index(z, 2).tolist()[0] == 2.0 and np.isnan(b37.size_index(z, 2).tolist()[1])
    assert b37.distance(z, 3).iloc[0] == pytest.approx(np.sqrt((1 + 9 + 4) / 3)) and b37.distance(z, 3).iloc[1:].isna().all()


def test_working_tree_check_pins_the_v606_lane(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false",
                        "-c", "tag.gpgsign=false", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "configs").mkdir()
    (tmp_path / "src").mkdir()
    lane_file = tmp_path / "configs" / f"{v606.CONFIG_KEY}.yaml"
    lane_file.write_text("label: x\n", encoding="utf-8")
    (tmp_path / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "c")
    git("tag", "protocol-v6.0.6")
    assert v606.working_tree_check("protocol-v6.0.6", tmp_path)["equal"] is True
    lane_file.write_text("label: y\n", encoding="utf-8")
    check = v606.working_tree_check("protocol-v6.0.6", tmp_path)
    assert check["equal"] is False and check["paths"] == list(v606.TAG_PINNED)


# ----------------------------------------------------------------------------------------------- lock and sources


def test_v606_lock_tag_and_specification_check(block, capsys, monkeypatch):
    """The fixed source runs, the signed protocol-v6.0.6 tag and the D47 specification check against it (D59)."""

    code, out = _postfreeze(block, "B37", "v6-other-20261206-1300", capsys)
    assert code == cli.EXIT_USAGE_OR_INPUT and "must match" in out
    code, out = _postfreeze(block, "B37", SECOND, capsys)
    assert code == cli.EXIT_USAGE_OR_INPUT and "new run root" in out
    code, out = _postfreeze(block, "B37", RUN.replace("1300", "1310"), capsys, synthetic=False)
    assert code == cli.EXIT_PROTOCOL_NOT_FROZEN and "source run is fixed" in out
    assert not (block.artifacts / RUN.replace("1300", "1310")).exists()
    pctx = _ctx(block, synthetic=False)
    pctx.lane_cfg["source_runs"]["frozen"]["run_id"] = SOURCE
    with pytest.raises(stages.ProtocolFreezeError, match="before the owner signs protocol-v6.0.6"):
        v606.require_v606_unlocked(pctx)
    monkeypatch.setattr(stages, "protocol_frozen", lambda tag, *a, **k: tag == "protocol-v6.0.6")
    for newest, same in (("protocol-v6.0.6", False), ("protocol-v6.0.5", True), (None, True)):
        monkeypatch.setattr(mt, "specification_tag", lambda root, newest=newest: newest)
        monkeypatch.setattr(mt, "spec_matches_tag", lambda path, tag, same=same: same)
        with pytest.raises(stages.ProtocolFreezeError, match="specification check of D47"):
            v606.require_v606_unlocked(pctx)
        assert pctx.specification_check is None
    monkeypatch.setattr(mt, "specification_tag", lambda root: "protocol-v6.0.6")
    monkeypatch.setattr(mt, "spec_matches_tag", lambda path, tag: tag == "protocol-v6.0.6")
    monkeypatch.setattr(v606, "working_tree_check", lambda tag: {"tag": tag, "paths": list(v606.TAG_PINNED), "equal": False,
                                                                  "differs_from_tag": True, "n_untracked": 0})
    with pytest.raises(stages.ProtocolFreezeError, match="src/ must equal their copies at protocol-v6.0.6"):
        v606.require_v606_unlocked(pctx)
    monkeypatch.setattr(v606, "working_tree_check", lambda tag: {"tag": tag, "paths": list(v606.TAG_PINNED), "equal": True,
                                                                  "differs_from_tag": False, "n_untracked": 0})
    with pytest.raises(stages.ProtocolFreezeError, match="--study must lie inside the project root"):
        v606.require_v606_unlocked(pctx)
    monkeypatch.setattr(v606, "PROJECT_ROOT", block.study.parent.parent)
    from datetime import datetime, timedelta, timezone

    monkeypatch.setattr(v606, "tag_tagger_date", lambda tag, root=None: None)
    with pytest.raises(stages.ProtocolFreezeError, match="cut-off of D57 cannot be resolved"):
        v606.require_v606_unlocked(pctx)
    monkeypatch.setattr(v606, "tag_tagger_date", lambda tag, root=None: datetime.now(timezone.utc) - timedelta(days=9))
    with pytest.raises(stages.ProtocolFreezeError, match="cut-off of D57 .* has passed"):
        v606.require_v606_unlocked(pctx)
    assert pctx.specification_check is None
    signed = datetime.now(timezone.utc) - timedelta(days=1)
    monkeypatch.setattr(v606, "tag_tagger_date", lambda tag, root=None: signed)
    assert v606.require_v606_unlocked(pctx) == "protocol_frozen"
    assert pctx.cut_off["resolved"] == v606.resolve_cut_off(pctx.lane_cfg["policy"]["cut_off_rule"], signed).isoformat()
    assert pctx._provenance_extra()["cut_off"]["written_before_cut_off"] is True
    assert pctx.specification_check["passed"] and pctx.specification_check["compared_tag"] == "protocol-v6.0.6"
    pctx.second_root = block.artifacts / "elsewhere"
    with pytest.raises(stages.ProtocolFreezeError, match="second source run is fixed"):
        v606.require_v606_unlocked(pctx)
    good = _ctx(block)
    for target in (block.second / "x.json", block.source / "x.json", block.artifacts / "x" / "y.json"):
        with pytest.raises(PermissionError):
            good.require_new_output(target)


def test_b32_refuses_a_malformed_criterion_before_any_output(block, capsys):
    path = block.study.parent / "exploratory_postfreeze_v606.yaml"
    original = path.read_bytes()
    _edit_yaml(path, lambda d: d["analyses"]["B32"]["criteria"]["ARV"]["any"][1].update(value=None))
    run_id = "v6-postfreeze-20261206-1500"
    try:
        code, out = _postfreeze(block, "B32", run_id, capsys)
    finally:
        path.write_bytes(original)
    assert code == cli.EXIT_USAGE_OR_INPUT and "finite numeric value" in out and "rv_ef_percent" in out
    assert not (block.artifacts / run_id / "postfreeze" / "B32").exists()


def test_b37_refuses_when_b17_is_not_reproduced(block, capsys):
    tampered = block.tmp / "tampered_b17"
    for run_id in (SOURCE, SECOND):
        shutil.copytree(block.artifacts / run_id, tampered / run_id)
    args = [a if a != str(block.artifacts) else str(tampered) for a in block.args]
    rel = "postfreeze/B17/signal_auroc_table.parquet"
    table = pd.read_parquet(tampered / SECOND / rel)
    row = table.index[(table["signal"] == "uncertainty") & (table["indicator"] == "any_large") & table["auroc"].notna()][0]
    table.loc[row, "auroc"] = float(table.loc[row, "auroc"]) * 0.5 + 0.01
    table.to_parquet(tampered / SECOND / rel, index=False)
    prov_path = tampered / SECOND / "postfreeze" / "B17" / "provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["outputs"][f"run:{rel}"] = hash_path(tampered / SECOND / rel)
    prov_path.write_text(json.dumps(prov), encoding="utf-8")
    code, out = _postfreeze(block, "B37", RUN, capsys, args=args)
    assert code == cli.EXIT_BUNDLE and "does not reproduce" in out
    assert not (tampered / RUN / "postfreeze" / "B37" / "stratum_auroc_table.parquet").exists()


def test_b33_replicate_is_a_pure_function_of_its_index(block):
    from tmmri.experiments.postfreeze.common import dev_reference, formal_a, load_partition
    from tmmri.experiments.postfreeze.estimates import families, min_estimable
    from tmmri.experiments.postfreeze.transition_variants import dev_design
    from tmmri.formal_features import formal_descriptor_names
    from tmmri.stages import _cluster_ids

    pctx = _ctx(block)
    pctx.tag_state = "synthetic_override"
    fams = families(pctx.lane_cfg)
    targets = fams["rho"]
    sd, _ = dev_reference(pctx)
    part = load_partition(pctx, "acdc_test")
    rows = {"acdc_test": b33.EvaluationRows(part, formal_a(pctx, "ACDC").reindex(part.ids)[formal_descriptor_names()].to_numpy(dtype=float),
                                            targets, sd, 1)}
    ids, a, b, folds, _ = dev_design(pctx)
    kwargs = dict(a_dev=a, b_dev=b, folds=np.asarray(folds, dtype=int), study=pctx.study, rows=rows,
                  dev_clusters=_cluster_ids(pctx.stage_ctx, ids["sample_id"].astype(str)).to_numpy(dtype=object).astype(str),
                  cols={f: [targets.index(c) for c in fam] for f, fam in fams.items()}, need={f: min_estimable(pctx.study, fam) for f, fam in fams.items()},
                  targets=targets, cfg={"seed": 20261206, "replicates": 3})
    first, again, other = (pd.DataFrame(b33.refit_replicate(r, **kwargs)) for r in (1, 1, 2))
    pd.testing.assert_frame_equal(first, again)
    assert not first[["rho_refit_only", "rho_nested"]].equals(other[["rho_refit_only", "rho_nested"]])


# ----------------------------------------------------------------------------------------------- the block through the CLI


def test_block_outputs_provenance_and_read_only_sources(outputs):
    assert outputs.before == outputs.after and outputs.data_before == outputs.data_after
    for analysis, names in OUTPUTS.items():
        adir = outputs.root / analysis
        for name in names:
            assert (adir / f"{name}.parquet").is_file(), f"{analysis}/{name}"
        prov = json.loads((adir / "provenance.json").read_text(encoding="utf-8"))
        assert prov["label"] == "EXPLORATORY_POST_HOC" and prov["specification_version"] == "6.0.6"
        assert prov["protocol_tag"] == "protocol-v6.0.6" and prov["protocol_tag_state"] == "synthetic_override"
        assert prov["source_run"]["run_id"] == SOURCE and prov["source_runs"]["postfreeze_v602"]["run_id"] == SECOND
        assert prov["source_runs"]["postfreeze_v602"]["read"] is (analysis == "B37")
        assert prov["config"]["file"] == "configs/exploratory_postfreeze_v606.yaml" and not prov["repeat"]


def test_block_tables_on_the_synthetic_run(outputs):
    agree = pd.read_parquet(outputs.root / "B32" / "proxy_agreement.parquet")
    assert set(agree["partition"]) == {"acdc_dev_oof", "acdc_test"} and len(agree) == 2 * len(b32.PAIRS)
    counts = pd.read_parquet(outputs.root / "B32" / "proxy_class_counts.parquet")
    assert (counts[[c for c in counts.columns if c.startswith("n_") and c != "n_cases"]].sum(axis=1) == counts["n_cases"]).all()
    spread = pd.read_parquet(outputs.root / "B33" / "fold_rho_spread.parquet")
    assert set(spread["quantity"]) == {"rho", "rho_ef", "rho_volumes"} and set(spread["partition"]) == {"acdc_test", "mms_external"}
    reps = pd.read_parquet(outputs.root / "B33" / "refit_replicates.parquet")
    assert len(reps) == 4 * 2 * 3 and set(reps["replicate"]) == {0, 1, 2, 3}
    table = pd.read_parquet(outputs.root / "B33" / "refit_bootstrap_table.parquet")
    assert (table["replicates"] == 4).all()
    folds = pd.read_parquet(outputs.root / "B35" / "vendor_folds.parquet")
    assert set(folds["held_out_vendor"]) == {"A", "B", "C", "D"} and (folds["n_train_rows"] + folds["n_test_rows"]).nunique() == 1
    for v in folds["held_out_vendor"]:
        assert (outputs.root / "B35" / "models" / f"vendor_{v}" / "FROZEN.json").is_file()
    rho = pd.read_parquet(outputs.root / "B35" / "lovo_rho_table.parquet")
    assert {b35.FORMAL, b35.GEOMETRY, b35.BUNDLE} <= set(rho["arm"])
    rules = pd.read_parquet(outputs.root / "B34" / "rule_comparison.parquet")
    assert "signature" in rules.columns and "anchors" not in rules.columns
    assert (outputs.root / "B34" / "models" / b34.ESTIMATOR / "FROZEN.json").is_file()
    scen = pd.read_parquet(outputs.root / "B36" / "scenario_table.parquet")
    assert len(scen) == 2 * 1 * (1 + 2) * 2 and set(scen["arm"]) == set(b36.ARMS)
    assert (scen.loc[scen["noise"] == 0.2, "k_flipped"] > 0).all()
    strata = pd.read_parquet(outputs.root / "B37" / "stratum_auroc_table.parquet")
    assert {"all", "decided_class", "size_tertile"} == set(strata["stratum_kind"])
    assert pd.read_parquet(outputs.root / "B37" / "reproduction_table.parquet")["reproduced"].all()


def test_no_output_carries_an_identifier(block, outputs):
    manifest = pd.read_parquet(block.source / "contracts" / "split_manifest.parquet")
    ids = {str(s) for s in manifest["sample_id"]} | {str(s).split(":", 1)[-1] for s in manifest["sample_id"]}
    for path in outputs.root.glob("*/*"):
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
            assert not set(frame.columns) & {"sample_id", "case_id", "patient_id", "subject_id", "cluster_id", "anchor"}, path
            text = frame.astype(str).to_numpy().ravel().tolist()
        elif path.suffix == ".json":
            text = [path.read_text(encoding="utf-8")]
        else:
            continue
        assert not any(t in ids for t in text if path.suffix == ".parquet"), path
        if path.suffix == ".json":
            assert not any(f'"{i}"' in text[0] for i in ids), path
