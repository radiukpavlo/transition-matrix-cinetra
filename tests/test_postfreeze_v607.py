"""Fifth post-freeze exploratory block B38 (protocol-v6.0.7) on the synthetic frozen v6 run and the synthetic B10-B22 run
of ``test_postfreeze_v603.py`` and a synthetic B32-B37 run that holds B35 (algorithm controls only; never cohort
results): the lane settings, the concentration, median-ratio and extrapolation helpers, the protocol-v6.0.7 lock with
the D47 specification check and the D62 cut-off, the new-run-root rule, the refusals when B35 is not reproduced, when a
B35 file changed or when the settings differ from B35, the identifier policy and that nothing is written outside the
new run root; B38 through the CLI.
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
from tmmri.experiments.postfreeze import b35_vendor_folds as b35
from tmmri.experiments.postfreeze import b38_vendor_fold_diagnostics as b38
from tmmri.experiments.postfreeze import lane_v607 as v607
from tmmri.runs import hash_path

BLOCK_RUN = "v6-postfreeze-20261207-2231"       # the lane's B32-B37 source run id, rebuilt synthetically (B35 only)
RUN = "v6-postfreeze-20261208-1000"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
OUTPUTS = ("reproduction_table", "error_concentration", "out_of_range_counts", "clipped_rho_table", "extrapolation_summary",
           "extrapolation_inputs", "geometry_by_vendor")


def _fast(d: dict) -> None:
    d["statistics"]["bootstrap"]["replicates"] = 40
    d["statistics"]["min_cases_per_stratum"] = 2                 # small synthetic folds still get intervals, so their reproduction is checked
    d["statistics"]["b35_leave_one_vendor_out"]["min_clusters"] = 2


@pytest.fixture(scope="module")
def block(lane):  # noqa: F811
    """The synthetic runs of the v6.0.3 tests, a synthetic B32-B37 run with B35 (fast copy of the v6.0.6 lane) and a fast
    copy of the v6.0.7 lane with the same settings."""

    _edit_yaml(lane.study.parent / "exploratory_postfreeze_v606.yaml", _fast)
    _edit_yaml(lane.study.parent / "exploratory_postfreeze_v607.yaml", _fast)
    _main(["run-postfreeze", "--analysis", "B35", *lane.args, "--run-id", BLOCK_RUN, "--allow-unfrozen-synthetic"])
    return SimpleNamespace(**vars(lane), block=lane.artifacts / BLOCK_RUN)


@pytest.fixture(scope="module")
def outputs(block):
    """B38 through the CLI, with the trees of the source runs and the data root before and after."""

    names = (SOURCE, SECOND, BLOCK_RUN)
    before, data_before = {n: _tree(block.artifacts / n) for n in names}, _tree(block.data)
    _main(["run-postfreeze", "--analysis", "B38", *block.args, "--run-id", RUN, "--allow-unfrozen-synthetic"])
    return SimpleNamespace(before=before, after={n: _tree(block.artifacts / n) for n in names}, data_before=data_before,
                           data_after=_tree(block.data), root=block.artifacts / RUN / "postfreeze" / "B38")


def _ctx(block, artifacts=None, run_id: str = "v6-postfreeze-20261208-1900", synthetic: bool = True):
    return v607.make_v607_context(block.study, SOURCE, run_id, artifact_root=artifacts or block.artifacts, data_root=block.data,
                                  allow_unfrozen_synthetic=synthetic)


def _tampered(block, name: str) -> tuple[Path, list[str]]:
    root = block.tmp / name
    for run_id in (SOURCE, BLOCK_RUN):
        shutil.copytree(block.artifacts / run_id, root / run_id)
    return root, [a if a != str(block.artifacts) else str(root) for a in block.args]


# ----------------------------------------------------------------------------------------------- unit checks


def test_lane_file_holds_the_b38_settings():
    import yaml

    cfg = yaml.safe_load((CONFIGS / "exploratory_postfreeze_v607.yaml").read_text(encoding="utf-8"))
    v606 = yaml.safe_load((CONFIGS / "exploratory_postfreeze_v606.yaml").read_text(encoding="utf-8"))
    v604 = yaml.safe_load((CONFIGS / "exploratory_postfreeze_v604.yaml").read_text(encoding="utf-8"))
    assert cfg["specification_version"] == "6.0.7" and cfg["label"] == "EXPLORATORY_POST_HOC" and cfg["estimators"] == []
    assert cfg["output"]["run_order"] == ["B38"]
    assert cfg["policy"]["cut_off_rule"] == {"tag": "protocol-v6.0.7", "days_after_tagger_date": 7, "time": "23:59", "utc_offset": "+02:00"}
    assert cfg["source_runs"]["frozen"] == v606["source_runs"]["frozen"]
    assert cfg["source_runs"]["postfreeze_v606"]["run_id"] == BLOCK_RUN and cfg["source_runs"]["postfreeze_v606"]["analyses"] == ["B35"]
    for key in b38.SAME_STATISTICS:                                             # D63: the settings of B35
        assert cfg["statistics"][key] == v606["statistics"][key], key
    lovo = v606["statistics"]["b35_leave_one_vendor_out"]
    assert cfg["statistics"]["b35_leave_one_vendor_out"] == {"group": lovo["group"], "min_clusters": lovo["min_clusters"]}
    assert cfg["statistics"]["plausibility_bounds"] == v604["statistics"]["plausibility_bounds"]   # D49
    assert cfg["statistics"]["reproduction_tolerance"] == 1e-12 and cfg["statistics"]["concentration_top"] == [1, 5, 10]
    assert cfg["analyses"]["B38"]["arms"] == list(b38.ARMS) and cfg["analyses"]["B38"]["partitions"] == ["mms_external"]


def test_concentration_and_median_ratio_helpers():
    assert b38.top_shares(np.array([1.0, 4.0, np.nan, 3.0, 2.0]), [1, 2, 10]) == pytest.approx({"share_top1": 0.4, "share_top2": 0.7, "share_top10": 1.0})
    assert b38.top_shares(np.array([0.0, 0.0]), [1]) == {"share_top1": None}
    assert b38.median_ratio(np.array([1.0, 2.0, 3.0, np.nan]), np.array([2.0, 4.0, 6.0, 1.0])) == pytest.approx(0.5)
    assert np.isnan(b38.median_ratio(np.array([1.0]), np.array([0.0])))
    assert b38.unit_means(np.array([1.0, 3.0, 5.0, np.nan]), np.array(["b", "b", "a", "c"], dtype=object)).tolist()[:2] == [5.0, 2.0]
    # standardized errors on the cells scored by rho_j, per unit; a family error is the mean over its scored targets
    idx = pd.Index(["MMS:c1", "MMS:c2", "MMS:c3"])
    y = pd.DataFrame({"t1": [10.0, 20.0, 30.0], "t2": [1.0, 2.0, np.nan]}, index=idx)
    pred = pd.DataFrame({"t1": [12.0, 20.0, 36.0], "t2": [2.0, 2.0, 3.0]}, index=idx)
    null = pd.DataFrame({"t1": [20.0] * 3, "t2": [2.0] * 3}, index=idx)
    units = pd.Series(["c1", "c2", "c3"], index=idx, dtype=object)
    um, un = b38.standardized_errors(y, pred, null, pd.Series({"t1": 2.0, "t2": 1.0}), ["t1", "t2"], units)
    assert um[:, 0].tolist() == [1.0, 0.0, 3.0] and un[:, 0].tolist() == [5.0, 0.0, 5.0] and np.isnan(um[2, 1])
    result = {"rho_j": {"t1": {"estimate": 0.6}, "t2": {"estimate": 0.0}}, "rho": {"fam": {"estimate": 0.3}}}
    rows = {(r["level"], r["name"]): r for r in b38.concentration_rows(um, un, ["t1", "t2"], {"fam": ["t1", "t2"]}, {"fam": 2}, result, [1, 5])}
    t1 = rows[("target", "t1")]
    assert t1["n_scored"] == 3 and t1["share_top1"] == pytest.approx(0.75) and t1["share_top5"] == 1.0 and t1["rho"] == 0.6
    assert t1["rho_median"] == pytest.approx(1 - 1.0 / 5.0) and t1["max_error"] == 3.0
    fam = rows[("family", "fam")]
    # case errors: c1 (1 + 1) / 2 = 1, c2 (0 + 0) / 2 = 0, c3 3 (t2 not scored); t2 median ratio 1 - 0.5 / 0.5 = 0
    assert fam["n_scored"] == 3 and fam["share_top1"] == pytest.approx(0.75) and fam["rho_median"] == pytest.approx((0.8 + 0.0) / 2)
    assert fam["n_estimable"] == 2 and fam["rho"] == 0.3


def test_extrapolation_counts_and_ranking():
    train = np.array([[0.0, 1.0, np.nan], [2.0, np.nan, np.nan], [1.0, 3.0, np.nan]])
    test = np.array([[-1.0, 2.0, 5.0], [3.0, 4.0, 1.0], [np.nan, 0.5, 2.0], [1.0, 2.0, 0.0]])
    lo, hi = b38.input_ranges(train)
    assert lo[:2].tolist() == [0.0, 1.0] and hi[:2].tolist() == [2.0, 3.0] and np.isnan(lo[2]) and np.isnan(hi[2])
    per_case, per_input = b38.extrapolation(train, test, ["a", "b", "c"])
    assert per_case.tolist() == [1, 2, 1, 0]                                   # a missing value and an input without a training range are not counted
    assert [(r["n_below"], r["n_above"], r["n_finite"]) for r in per_input] == [(1, 1, 3), (1, 1, 4), (0, 0, 4)]
    summary, top = b38.extrapolation_rows(per_case, per_input, 5)
    assert summary["median_count"] == 1.0 and summary["max_count"] == 2 and summary["with_any_outside_k"] == 3
    assert summary["with_any_outside_n"] == 4 and summary["n_inputs_without_training_range"] == 1
    assert [r["input"] for r in top] == ["a", "b"] and top[0]["fraction"] == pytest.approx(2 / 3) and top[0]["fraction_half_up"] == "0.667"
    assert b38.extrapolation_rows(per_case, per_input, 1)[1][0]["rank"] == 1 and len(b38.extrapolation_rows(per_case, per_input, 1)[1]) == 1


def test_working_tree_check_pins_the_v607_lane(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false",
                        "-c", "tag.gpgsign=false", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "configs").mkdir()
    (tmp_path / "src").mkdir()
    lane_file = tmp_path / "configs" / f"{v607.CONFIG_KEY}.yaml"
    lane_file.write_text("label: x\n", encoding="utf-8")
    (tmp_path / "src" / "a.py").write_text("A = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "c")
    git("tag", "protocol-v6.0.7")
    assert v607.working_tree_check("protocol-v6.0.7", tmp_path)["equal"] is True
    (tmp_path / "src" / "b.py").write_text("B = 1\n", encoding="utf-8")
    check = v607.working_tree_check("protocol-v6.0.7", tmp_path)
    assert check["equal"] is False and check["n_untracked"] == 1 and check["paths"] == list(v607.TAG_PINNED)


# ----------------------------------------------------------------------------------------------- lock and sources


def test_v607_lock_tag_specification_check_and_cut_off(block, capsys, monkeypatch):
    """The fixed source runs, the signed protocol-v6.0.7 tag, the D47 specification check against it (D64) and the D62
    cut-off."""

    code, out = _postfreeze(block, "B38", "v6-other-20261208-1000", capsys)
    assert code == cli.EXIT_USAGE_OR_INPUT and "must match" in out
    code, out = _postfreeze(block, "B38", BLOCK_RUN, capsys)
    assert code == cli.EXIT_USAGE_OR_INPUT and "new run root" in out
    code, out = _postfreeze(block, "B38", RUN.replace("1000", "1010"), capsys, synthetic=False)
    assert code == cli.EXIT_PROTOCOL_NOT_FROZEN and "source run is fixed" in out
    assert not (block.artifacts / RUN.replace("1000", "1010")).exists()
    pctx = _ctx(block, synthetic=False)
    pctx.lane_cfg["source_runs"]["frozen"]["run_id"] = SOURCE
    with pytest.raises(stages.ProtocolFreezeError, match="before the owner signs protocol-v6.0.7"):
        v607.require_v607_unlocked(pctx)
    monkeypatch.setattr(stages, "protocol_frozen", lambda tag, *a, **k: tag == "protocol-v6.0.7")
    for newest, same in (("protocol-v6.0.7", False), ("protocol-v6.0.6", True), (None, True)):
        monkeypatch.setattr(mt, "specification_tag", lambda root, newest=newest: newest)
        monkeypatch.setattr(mt, "spec_matches_tag", lambda path, tag, same=same: same)
        with pytest.raises(stages.ProtocolFreezeError, match="specification check of D47"):
            v607.require_v607_unlocked(pctx)
        assert pctx.specification_check is None
    monkeypatch.setattr(mt, "specification_tag", lambda root: "protocol-v6.0.7")
    monkeypatch.setattr(mt, "spec_matches_tag", lambda path, tag: tag == "protocol-v6.0.7")
    monkeypatch.setattr(v607, "working_tree_check", lambda tag: {"tag": tag, "paths": list(v607.TAG_PINNED), "equal": False,
                                                                  "differs_from_tag": True, "n_untracked": 0})
    with pytest.raises(stages.ProtocolFreezeError, match="src/ must equal their copies at protocol-v6.0.7"):
        v607.require_v607_unlocked(pctx)
    monkeypatch.setattr(v607, "working_tree_check", lambda tag: {"tag": tag, "paths": list(v607.TAG_PINNED), "equal": True,
                                                                  "differs_from_tag": False, "n_untracked": 0})
    with pytest.raises(stages.ProtocolFreezeError, match="--study must lie inside the project root"):
        v607.require_v607_unlocked(pctx)
    monkeypatch.setattr(v607, "PROJECT_ROOT", block.study.parent.parent)
    from datetime import datetime, timedelta, timezone

    monkeypatch.setattr(v607, "tag_tagger_date", lambda tag, root=None: None)
    with pytest.raises(stages.ProtocolFreezeError, match="cut-off of D62 cannot be resolved"):
        v607.require_v607_unlocked(pctx)
    monkeypatch.setattr(v607, "tag_tagger_date", lambda tag, root=None: datetime.now(timezone.utc) - timedelta(days=9))
    with pytest.raises(stages.ProtocolFreezeError, match="cut-off of D62 .* has passed"):
        v607.require_v607_unlocked(pctx)
    assert pctx.specification_check is None
    signed = datetime.now(timezone.utc) - timedelta(days=1)
    monkeypatch.setattr(v607, "tag_tagger_date", lambda tag, root=None: signed)
    assert v607.require_v607_unlocked(pctx) == "protocol_frozen"
    assert pctx.cut_off["resolved"] == v607.resolve_cut_off(pctx.lane_cfg["policy"]["cut_off_rule"], signed).isoformat()
    assert pctx._provenance_extra()["cut_off"]["written_before_cut_off"] is True
    assert pctx.specification_check["passed"] and pctx.specification_check["compared_tag"] == "protocol-v6.0.7"
    pctx.block_root = block.artifacts / "elsewhere"
    with pytest.raises(stages.ProtocolFreezeError, match="B32-B37 source run is fixed"):
        v607.require_v607_unlocked(pctx)
    good = _ctx(block)
    for target in (block.block / "x.json", block.source / "x.json", block.artifacts / "x" / "y.json"):
        with pytest.raises(PermissionError):
            good.require_new_output(target)


def test_an_existing_run_root_is_refused(block, capsys):
    run_id = "v6-postfreeze-20261208-1100"
    (block.artifacts / run_id).mkdir()
    code, out = _postfreeze(block, "B38", run_id, capsys)
    assert code == cli.EXIT_USAGE_OR_INPUT and "exists" in out and "new run root" in out
    assert not any((block.artifacts / run_id).iterdir())


def test_b38_refuses_when_b35_is_not_reproduced_or_changed(block, capsys):
    rel = "postfreeze/B35/lovo_rho_table.parquet"
    root, args = _tampered(block, "tampered_b35_rho")
    table = pd.read_parquet(root / BLOCK_RUN / rel)
    row = table.index[(table["arm"] == b35.FORMAL) & (table["kind"] == "estimate") & (table["quantity"] == "rho_volumes") & table["estimate"].notna()][0]
    table.loc[row, "estimate"] = float(table.loc[row, "estimate"]) + 1e-9
    table.to_parquet(root / BLOCK_RUN / rel, index=False)
    prov_path = root / BLOCK_RUN / "postfreeze" / "B35" / "provenance.json"
    prov = json.loads(prov_path.read_text(encoding="utf-8"))
    prov["outputs"][f"run:{rel}"] = hash_path(root / BLOCK_RUN / rel)
    prov_path.write_text(json.dumps(prov), encoding="utf-8")
    code, out = _postfreeze(block, "B38", RUN, capsys, args=args)
    assert code == cli.EXIT_BUNDLE and "does not reproduce" in out and "rho_volumes" in out
    assert not (root / RUN).exists()                                            # nothing is written
    root, args = _tampered(block, "tampered_b35_model")
    model = next((root / BLOCK_RUN / "postfreeze" / "B35" / "models").glob(f"vendor_*/{b35.GEOMETRY}.json"))
    payload = json.loads(model.read_text(encoding="utf-8"))
    payload["intercept"] = [float(v) + 1.0 for v in payload["intercept"]]
    model.write_text(json.dumps(payload), encoding="utf-8")
    code, out = _postfreeze(block, "B38", RUN, capsys, args=args)
    assert code == cli.EXIT_BUNDLE and "differs from the SHA-256" in out
    assert not (root / RUN).exists()


def test_b38_refuses_when_its_settings_differ_from_b35(block, capsys):
    path = block.study.parent / "exploratory_postfreeze_v607.yaml"
    original = path.read_bytes()
    _edit_yaml(path, lambda d: d["statistics"]["bootstrap"].update(seed=1))
    run_id = "v6-postfreeze-20261208-1200"
    try:
        code, out = _postfreeze(block, "B38", run_id, capsys)
    finally:
        path.write_bytes(original)
    assert code == cli.EXIT_BUNDLE and "differ from the B35 provenance record" in out and "bootstrap" in out
    assert not (block.artifacts / run_id).exists()


# ----------------------------------------------------------------------------------------------- B38 through the CLI


def test_b38_outputs_provenance_and_read_only_sources(outputs):
    assert outputs.before == outputs.after and outputs.data_before == outputs.data_after
    for name in OUTPUTS:
        assert (outputs.root / f"{name}.parquet").is_file(), name
    prov = json.loads((outputs.root / "provenance.json").read_text(encoding="utf-8"))
    assert prov["label"] == "EXPLORATORY_POST_HOC" and prov["specification_version"] == "6.0.7" and not prov["repeat"]
    assert prov["protocol_tag"] == "protocol-v6.0.7" and prov["protocol_tag_state"] == "synthetic_override"
    assert prov["source_run"]["run_id"] == SOURCE and prov["source_runs"]["postfreeze_v606"]["run_id"] == BLOCK_RUN
    assert prov["source_runs"]["postfreeze_v606"]["read"] is True and list(prov["source_runs"]["postfreeze_v606"]["provenance_sha256"]) == ["B35"]
    assert prov["config"]["file"] == "configs/exploratory_postfreeze_v607.yaml"
    assert any(k.startswith("postfreeze_v606:postfreeze/B35/models/") for k in prov["inputs"])
    summary = json.loads((outputs.root / "summary.json").read_text(encoding="utf-8"))
    assert summary["reproduction"]["reproduced"] is True and summary["acdc_dev_geometry"]["status"] == "EVALUATED"


def test_b38_tables_on_the_synthetic_run(block, outputs):
    repro = pd.read_parquet(outputs.root / "reproduction_table.parquet")
    assert repro["reproduced"].all() and set(repro["step"]) == {"folds", "point", "interval"}
    assert repro.loc[repro["step"] == "interval", "recorded"].notna().sum() > 0           # recorded interval bounds were compared
    folds = pd.read_parquet(block.block / "postfreeze" / "B35" / "vendor_folds.parquet")
    vendors = set(folds.loc[folds["status"] == "EVALUATED", "held_out_vendor"])
    assert vendors == {"A", "B", "C", "D"}
    conc = pd.read_parquet(outputs.root / "error_concentration.parquet")
    assert set(conc["held_out_vendor"]) == vendors and set(conc["arm"]) == set(b38.ARMS) and set(conc["level"]) == {"target", "family"}
    assert len(conc) == 4 * 3 * (7 + 3)
    shares = conc[["share_top1", "share_top5", "share_top10"]].dropna()
    assert ((shares["share_top1"] <= shares["share_top5"]) & (shares["share_top5"] <= shares["share_top10"]) & (shares["share_top10"] <= 1 + 1e-12)).all()
    clipped = pd.read_parquet(outputs.root / "clipped_rho_table.parquet")
    assert len(clipped) == 4 * 3 * 3 * 3 and set(clipped["predictions"]) == {"unclipped", "clipped", "clipped_minus_unclipped"}
    rec = pd.read_parquet(block.block / "postfreeze" / "B35" / "lovo_rho_table.parquet")
    rec = rec[rec["kind"] == "estimate"].set_index(["held_out_vendor", "arm", "quantity"])["estimate"]
    mine = clipped[clipped["predictions"] == "unclipped"].set_index(["held_out_vendor", "arm", "quantity"])["estimate"]
    assert np.allclose(mine.sort_index().to_numpy(dtype=float), rec.reindex(mine.sort_index().index).to_numpy(dtype=float), atol=1e-12, rtol=0, equal_nan=True)
    ranges = pd.read_parquet(outputs.root / "out_of_range_counts.parquet")
    assert (ranges["target"] == "any primary target").sum() == 4 * 3
    extra = pd.read_parquet(outputs.root / "extrapolation_summary.parquet")
    assert set(zip(extra["held_out_vendor"], extra["group"])) == {(v, g) for v in vendors for g in (b38.DESCRIPTORS, b38.GEOMETRY_GROUP)}
    inputs = pd.read_parquet(outputs.root / "extrapolation_inputs.parquet")
    assert inputs.empty or (inputs.groupby(["held_out_vendor", "group"])["rank"].max() <= 5).all()
    geo = pd.read_parquet(outputs.root / "geometry_by_vendor.parquet")
    assert set(geo["group"]) == vendors | {"acdc_dev"} and len(geo) == 5 * 3
    assert (geo["minimum"] <= geo["median"]).all() and (geo["median"] <= geo["maximum"]).all()


def test_b38_outputs_carry_no_identifier(block, outputs):
    ids = set()
    for name in ("split_manifest.parquet", "cohort_MMS.parquet"):
        frame = pd.read_parquet(block.source / "contracts" / name)
        ids |= {str(s) for s in frame["sample_id"]} | {str(s).split(":", 1)[-1] for s in frame["sample_id"]}
    for path in outputs.root.glob("*"):
        if path.suffix == ".parquet":
            frame = pd.read_parquet(path)
            assert not set(frame.columns) & {"sample_id", "case_id", "patient_id", "subject_id", "cluster_id", "anchor"}, path
            assert not set(frame.astype(str).to_numpy().ravel().tolist()) & ids, path
        elif path.suffix == ".json":
            text = path.read_text(encoding="utf-8")
            assert not any(f'"{i}"' in text for i in ids), path
