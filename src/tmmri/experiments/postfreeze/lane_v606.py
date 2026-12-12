"""The fourth post-freeze exploratory block B32-B37 (protocol-v6.0.6 amendment; SPECIFICATION.md 6.0.6, Sections 0.8
(D54-D59) and 13.10; ``configs/exploratory_postfreeze_v606.yaml``).

``run-postfreeze --analysis B32..B37 --source-run v6-replication-20261003-1241 --run-id v6-postfreeze-<YYYYMMDD>-<HHMM>``
runs one analysis in a new run root with :class:`PostfreezeV606Context`: the context of B23-B27 (``lane_v603.py``,
whose second read-only source run is the B10-B22 run ``v6-postfreeze-20261028-0201``) with

* its own lane file, ``exploratory_postfreeze_v606.yaml`` (``specification_version`` 6.0.6, else refused);
* its own lock (D54, D59), built as the lock of B28-B31: the signed annotated tag ``protocol-v6.0.6`` contained in
  HEAD, the specification check of D47 against that tag (it must be the newest signed protocol tag HEAD descends from
  and ``SPECIFICATION.md`` must equal its blob), the lane file and ``src/`` equal to their copies at the tag (no
  untracked file below them), ``--study`` inside the project root with the project's own lane file, and the source runs
  named in the lane (``source_runs``); ``--allow-unfrozen-synthetic`` admits synthetic fixtures only;
* the identifier check of every output and of the provenance record (``policy.identifiers``);
* the cut-off of D57 (``policy.cut_off_rule``): 23:59 (UTC+2) on the seventh day after the tagger date of the signed
  tag, resolved from the tag; no analysis starts after it, and every provenance record states the resolved moment and
  whether it was written before it.

The B10-B22 run is read by B37 only (the recorded B17 thresholds and AUROC it must reproduce); every file read from it
is checked against the provenance record of the analysis that wrote it.  Nothing is written below any source run.
"""

from __future__ import annotations

import importlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping

from ...paths import ARTIFACT_ROOT, DATA_ROOT, PROJECT_ROOT
from ...runs import RunRoot
from ...secondary_stages import lane_config, lane_config_path
from .common import COMMAND, LABEL, OUTPUT_ROOT, PostfreezeContext, _inside, _string_keys, amendment_tag, run_id_pattern, synthetic_source
from .lane_v603 import SECOND, PostfreezeV603Context
from .lane_v604 import require_no_identifiers
from .lane_v604 import specification_check as _specification_check
from .lane_v604 import working_tree_check as _working_tree_check

CONFIG_KEY = "exploratory_postfreeze_v606"
SPECIFICATION_VERSION = "6.0.6"
ANALYSES = ("B32", "B33", "B34", "B35", "B36", "B37")
MODULES = {"B32": "b32_acdc_criteria_proxy", "B33": "b33_refit_variability", "B34": "b34_oof_consequent_rules", "B35": "b35_vendor_folds",
           "B36": "b36_planted_rules", "B37": "b37_uncertainty_strata"}
DECLARED = ("protocol-v6.0.6 amendment (SPECIFICATION.md 6.0.6 Section 13.10, Decisions D54-D59): fourth post-freeze exploratory block "
            "B32-B37, declared post hoc (designed after the B10-B31 results and the round-1 reviewer reports; no analysis has a reading; "
            "changes no recorded decision)")
TAG_PINNED = (f"configs/{CONFIG_KEY}.yaml", "src/")    # must equal their copies at the tag under protocol_frozen


def config(study: Any) -> dict[str, Any]:
    cfg = _string_keys(lane_config(study, CONFIG_KEY))
    if str(cfg.get("label")) != LABEL:
        raise ValueError(f"configs/{CONFIG_KEY}.yaml label must be {LABEL}")
    if str(cfg.get("specification_version")) != SPECIFICATION_VERSION:
        raise ValueError(f"configs/{CONFIG_KEY}.yaml specification_version must be {SPECIFICATION_VERSION}")
    return cfg


@dataclass
class PostfreezeV606Context(PostfreezeV603Context):
    """The context of B23-B27 (second read-only source run: B10-B22) with the v6.0.6 lane, its lock and the identifier
    check of every output."""

    study_path: Path | None = None
    specification_check: dict[str, Any] | None = None
    identifier_tokens: set[str] = field(default_factory=set, repr=False)    # every case id an output of this call was checked against
    cut_off: dict[str, Any] | None = None                                   # D57, resolved by the lock
    config_key: ClassVar[str] = CONFIG_KEY
    analyses: ClassVar[tuple[str, ...]] = ANALYSES
    declared: ClassVar[str] = DECLARED

    def require_unlocked(self) -> str:
        return require_v606_unlocked(self)

    def runner(self, analysis: str) -> Callable[[PostfreezeContext], dict[str, Any]]:
        return importlib.import_module(f"{__package__}.{MODULES[analysis]}").run

    def write_provenance(self, analysis: str, inputs: Mapping[str, Path], outputs: list[Path], summary: Mapping[str, Any]) -> Path:
        """The provenance record of the shared context, checked for case and subject identifiers before it is written
        (inputs, outputs, summary) and as written (the whole record)."""

        what = f"{OUTPUT_ROOT}/{str(analysis).upper()}/provenance.json"
        require_no_identifiers({"inputs": {k: self.portable(p) for k, p in inputs.items()}, "outputs": [self.portable(p) for p in outputs],
                                "summary": dict(summary)}, self.identifier_tokens, what)
        path = super().write_provenance(analysis, inputs, outputs, summary)
        require_no_identifiers(json.loads(path.read_text(encoding="utf-8")), self.identifier_tokens, what)
        return path

    def _provenance_extra(self) -> dict[str, Any]:
        extra = super()._provenance_extra()
        extra["source_runs"][SECOND]["used_by"] = self.lane_cfg["source_runs"][SECOND].get("used_by")
        extra["source_runs"][SECOND]["read"] = bool(self._second_records)
        cut = dict(self.cut_off or {})
        if cut.get("resolved"):
            written = _now()
            cut.update(provenance_written=written.isoformat(timespec="seconds"),
                       written_before_cut_off=bool(written <= datetime.fromisoformat(cut["resolved"])))
        return {**extra, "specification_check": self.specification_check, "cut_off": cut or None}


def make_v606_context(study_path: str | Path, source_run: str, run_id: str, *, artifact_root: str | Path | None = None,
                      data_root: str | Path | None = None, n_jobs: int | None = None, allow_unfrozen_synthetic: bool = False,
                      sources: Mapping[str, Path] | None = None) -> PostfreezeV606Context:
    """The context of one ``run-postfreeze --analysis B32..B37`` call (nothing is created yet)."""

    from ...config import load_study
    from ...stages import StageContext

    study = load_study(study_path)
    lane = config(study)
    if not run_id_pattern(lane).fullmatch(str(run_id)):
        raise ValueError(f"{COMMAND} --run-id {run_id!r} must match {lane['output']['run_id_template']} (configs/{CONFIG_KEY}.yaml output)")
    second_id = str(lane["source_runs"][SECOND]["run_id"])
    if str(run_id) in (str(source_run), second_id):
        raise ValueError(f"{COMMAND}: --run-id must be a new run root, not a source run ({source_run}, {second_id})")
    artifacts = Path(artifact_root) if artifact_root is not None else ARTIFACT_ROOT
    source = RunRoot(str(source_run), artifacts, create=False)
    if not source.path.is_dir() or not source.stages_dir.is_dir():
        raise FileNotFoundError(f"{COMMAND}: source run {source.path} not found (no .stages/)")
    second = artifacts / second_id
    if not (second / OUTPUT_ROOT).is_dir():
        raise FileNotFoundError(f"{COMMAND}: second source run {second} not found (no {OUTPUT_ROOT}/; configs/{CONFIG_KEY}.yaml source_runs)")
    run_root = artifacts / str(run_id)
    if _inside(run_root, source.path) or _inside(run_root, second):
        raise ValueError(f"{COMMAND}: the new run root may not lie below a source run")
    data = Path(data_root) if data_root is not None else DATA_ROOT
    stage_ctx = StageContext(study=study, run=source, data_root=data, n_jobs=n_jobs, allow_unfrozen_synthetic=allow_unfrozen_synthetic,
                             sources=dict(sources or {}))
    return PostfreezeV606Context(source_root=source.path, run_root=run_root, staged_data_root=data, study=study, lane_cfg=lane,
                                 stage_ctx=stage_ctx, n_jobs=n_jobs, second_root=second, study_path=Path(study_path))


def specification_check(tag: str, root: Path | None = None) -> dict[str, Any]:
    """The specification check of D47 against ``tag`` (D59; :func:`tmmri.experiments.postfreeze.lane_v604.specification_check`)."""

    check = _specification_check(tag, root)
    return {**check, "rule": "D47 (D59): SPECIFICATION.md equals the newest signed protocol tag HEAD descends from, which must be the tag of this block"}


def working_tree_check(tag: str, root: Path | None = None) -> dict[str, Any]:
    """The lane file and ``src/`` against their copies at ``tag`` (:func:`tmmri.experiments.postfreeze.lane_v604.working_tree_check`)."""

    return _working_tree_check(tag, root, TAG_PINNED)


def study_check(pctx: PostfreezeV606Context, root: Path | None = None) -> dict[str, Any]:
    """``--study`` must lie inside the project root, and the lane file it resolves must be the project's own
    ``configs/exploratory_postfreeze_v606.yaml`` (the file the tag pins)."""

    root = Path(root) if root is not None else PROJECT_ROOT
    lane_file = Path(lane_config_path(pctx.study, CONFIG_KEY))
    inside = pctx.study_path is not None and _inside(Path(pctx.study_path), root)
    own = lane_file.resolve() == (root / "configs" / f"{CONFIG_KEY}.yaml").resolve()
    return {"study_inside_project_root": bool(inside), "lane_file_is_project_file": bool(own), "passed": bool(inside and own)}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def tag_tagger_date(tag: str, root: Path | None = None) -> datetime | None:
    """The tagger date of the annotated tag ``tag`` (None when the tag or its tagger date is absent)."""

    try:
        out = subprocess.run(["git", "for-each-ref", "--format=%(taggerdate:iso-strict)", f"refs/tags/{tag}"],
                             cwd=str(Path(root) if root is not None else PROJECT_ROOT), capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return datetime.fromisoformat(out) if out else None


def resolve_cut_off(rule: Mapping[str, Any], tagger_date: datetime | None) -> datetime | None:
    """D57: ``rule['time']`` at ``rule['utc_offset']`` on the ``rule['days_after_tagger_date']``-th day after the
    calendar date of the tagger date read at that offset (None without a tagger date)."""

    if tagger_date is None:
        return None
    sign = -1 if str(rule["utc_offset"]).startswith("-") else 1
    hours, minutes = (int(x) for x in str(rule["utc_offset"]).lstrip("+-").split(":"))
    tz = timezone(sign * timedelta(hours=hours, minutes=minutes))
    day = tagger_date.astimezone(tz).date() + timedelta(days=int(rule["days_after_tagger_date"]))
    hh, mm = (int(x) for x in str(rule["time"]).split(":"))
    return datetime(day.year, day.month, day.day, hh, mm, tzinfo=tz)


def cut_off_record(pctx: PostfreezeV606Context, tag: str, tagger_date: datetime | None) -> dict[str, Any]:
    rule = dict(pctx.lane_cfg["policy"]["cut_off_rule"])
    if str(rule.get("tag")) != tag:
        raise ValueError(f"configs/{CONFIG_KEY}.yaml policy.cut_off_rule.tag must be {tag}")
    resolved = resolve_cut_off(rule, tagger_date)
    return {"rule": pctx.lane_cfg["policy"]["cut_off"], "cut_off_rule": rule, "tag": tag,
            "tagger_date": tagger_date.isoformat() if tagger_date is not None else None,
            "resolved": resolved.isoformat() if resolved is not None else None}


def require_registered(pctx: PostfreezeContext, analysis: str, estimator_ids: list[str]) -> None:
    """Every estimator an analysis fits must be registered for it in the lane's ``estimators``."""

    registry = {str(e["id"]): e for e in pctx.lane_cfg["estimators"]}
    missing = [e for e in estimator_ids if e not in registry or str(registry[e].get("analysis")) != analysis]
    if missing:
        raise ValueError(f"{analysis}: estimators {missing} are not registered for {analysis} in configs/{CONFIG_KEY}.yaml estimators")


def require_v606_unlocked(pctx: PostfreezeV606Context) -> str:
    """The lock of B32-B37 (Decisions D54 and D59): the signed annotated tag ``protocol-v6.0.6`` contained in HEAD, the
    specification check of D47 against it, the lane file and ``src/`` equal to their copies at the tag, ``--study``
    inside the project root, the source runs named in ``configs/exploratory_postfreeze_v606.yaml``, and a start before
    the cut-off of D57 resolved from the tagger date of the tag; ``--allow-unfrozen-synthetic`` admits synthetic
    fixtures only (no tag, so no cut-off).  Refuses with ProtocolFreezeError (exit 3)."""

    from ...stages import ProtocolFreezeError, protocol_frozen

    tag = amendment_tag(pctx.lane_cfg)
    runs = pctx.lane_cfg["source_runs"]
    frozen, second = str(runs["frozen"]["run_id"]), str(runs[SECOND]["run_id"])
    if pctx.stage_ctx.allow_unfrozen_synthetic:
        if synthetic_source(pctx):
            pctx.cut_off = {**cut_off_record(pctx, tag, None), "state": "synthetic_override: no tag, so no cut-off"}
            return "synthetic_override"
        raise ProtocolFreezeError(f"{COMMAND}: --allow-unfrozen-synthetic is accepted only for a synthetic source run (release_manifest.json "
                                  "synthetic_fixture and a synthetic ACDC staging manifest)")
    if pctx.source_root.name != frozen:
        raise ProtocolFreezeError(f"{COMMAND}: the source run is fixed to {frozen} (configs/{CONFIG_KEY}.yaml source_runs.frozen); "
                                  f"got {pctx.source_root.name}")
    if pctx.second_root is None or pctx.second_root.name != second:
        raise ProtocolFreezeError(f"{COMMAND}: the second source run is fixed to {second} (configs/{CONFIG_KEY}.yaml source_runs.{SECOND})")
    if not protocol_frozen(tag, signed=True):
        raise ProtocolFreezeError(f"{COMMAND}: nothing in the block B32-B37 runs on cohort data before the owner signs {tag} (signed "
                                  "annotated tag absent, unsigned, or HEAD does not descend from it)")
    check = specification_check(tag)
    if not check["passed"]:
        raise ProtocolFreezeError(f"{COMMAND}: the specification check of D47 does not pass against {tag} (newest signed protocol tag "
                                  f"{check['compared_tag']}, SPECIFICATION.md equal to its blob: {check['matches']}); refused")
    tree = working_tree_check(tag)
    if tree["equal"] is not True:
        raise ProtocolFreezeError(f"{COMMAND}: {' and '.join(tree['paths'])} must equal their copies at {tag} (differs from the tag: "
                                  f"{tree['differs_from_tag']}, untracked files: {tree['n_untracked']}); refused")
    study = study_check(pctx)
    if not study["passed"]:
        raise ProtocolFreezeError(f"{COMMAND}: --study must lie inside the project root {PROJECT_ROOT} and resolve its own "
                                  f"configs/{CONFIG_KEY}.yaml ({study}); refused")
    cut = cut_off_record(pctx, tag, tag_tagger_date(tag))
    if cut["resolved"] is None:
        raise ProtocolFreezeError(f"{COMMAND}: the cut-off of D57 cannot be resolved: {tag} has no tagger date; refused")
    if _now() > datetime.fromisoformat(cut["resolved"]):
        raise ProtocolFreezeError(f"{COMMAND}: the cut-off of D57 ({cut['resolved']}, seven days after the tagger date {cut['tagger_date']} of "
                                  f"{tag}) has passed; an analysis not finished by then is reported as registered, not run; refused")
    pctx.cut_off = {**cut, "state": "resolved from the tagger date"}
    pctx.specification_check = {**check, "working_tree": tree, "study": study, "passed": True}
    return "protocol_frozen"
