"""The fifth post-freeze exploratory block, B38 (protocol-v6.0.7 amendment; SPECIFICATION.md 6.0.7, Sections 0.9
(D60-D64) and 13.11; ``configs/exploratory_postfreeze_v607.yaml``).

``run-postfreeze --analysis B38 --source-run v6-replication-20261003-1241 --run-id v6-postfreeze-<YYYYMMDD>-<HHMM>``
runs B38 in a new run root with :class:`PostfreezeV607Context`: the context of B10-B22 (``common.py``) with

* its own lane file, ``exploratory_postfreeze_v607.yaml`` (``specification_version`` 6.0.7, else refused);
* its own lock (D60, D64), built as the lock of B32-B37 (``lane_v606.py``): the signed annotated tag
  ``protocol-v6.0.7`` contained in HEAD, the specification check of D47 against that tag (it must be the newest signed
  protocol tag HEAD descends from and ``SPECIFICATION.md`` must equal its blob), the lane file and ``src/`` equal to
  their copies at the tag (no untracked file below them), ``--study`` inside the project root with the project's own
  lane file, the source runs named in the lane (``source_runs``), and a start before the cut-off of D62
  (``policy.cut_off_rule``) resolved from the tagger date of the tag; ``--allow-unfrozen-synthetic`` admits synthetic
  fixtures only (no tag, so no cut-off);
* a new run root (D60): the run root of ``--run-id`` must not exist when the call starts;
* a second read-only source run, the B32-B37 run ``v6-postfreeze-20261207-2231``, of which only the analyses listed in
  ``source_runs.postfreeze_v606.analyses`` (B35) are read.  Every file read from it is checked against the SHA-256 in
  the provenance record of the analysis that wrote it (``postfreeze/<B#>/provenance.json``), directly or through a
  ``FROZEN.json`` that the record lists and that is verified first; that record must carry the EXPLORATORY_POST_HOC
  label, specification version 6.0.6, the tag ``protocol-v6.0.6``, its own run id, the frozen source run with the
  SHA-256 of its ``release_manifest.json`` and, under the signed tag, ``protocol_tag_state`` protocol_frozen;
* the identifier check of every output and of the provenance record (``policy.identifiers``).

Nothing is written below any source run.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, ClassVar, Mapping

import pandas as pd

from ...paths import ARTIFACT_ROOT, DATA_ROOT, PROJECT_ROOT
from ...runs import RunRoot, hash_path
from ...secondary_stages import lane_config, lane_config_path
from .common import COMMAND, LABEL, OUTPUT_ROOT, PostfreezeContext, _inside, _string_keys, amendment_tag, run_id_pattern, synthetic_source
from .lane_v604 import require_no_identifiers
from .lane_v604 import specification_check as _specification_check
from .lane_v604 import working_tree_check as _working_tree_check
from .lane_v606 import resolve_cut_off
from .lane_v606 import tag_tagger_date as _tag_tagger_date

CONFIG_KEY = "exploratory_postfreeze_v607"
SPECIFICATION_VERSION = "6.0.7"
ANALYSES = ("B38",)
MODULES = {"B38": "b38_vendor_fold_diagnostics"}
BLOCK = "postfreeze_v606"                       # lane key of the B32-B37 source run (v6-postfreeze-20261207-2231)
BLOCK_SPECIFICATION_VERSION = "6.0.6"
BLOCK_TAG = "protocol-v6.0.6"
DECLARED = ("protocol-v6.0.7 amendment (SPECIFICATION.md 6.0.7 Section 13.11, Decisions D60-D64): fifth post-freeze exploratory block "
            "B38, declared post hoc (descriptive; designed after the B32-B37 results; fits nothing; no reading; changes no recorded "
            "decision)")
TAG_PINNED = (f"configs/{CONFIG_KEY}.yaml", "src/")    # must equal their copies at the tag under protocol_frozen


def config(study: Any) -> dict[str, Any]:
    cfg = _string_keys(lane_config(study, CONFIG_KEY))
    if str(cfg.get("label")) != LABEL:
        raise ValueError(f"configs/{CONFIG_KEY}.yaml label must be {LABEL}")
    if str(cfg.get("specification_version")) != SPECIFICATION_VERSION:
        raise ValueError(f"configs/{CONFIG_KEY}.yaml specification_version must be {SPECIFICATION_VERSION}")
    return cfg


@dataclass
class PostfreezeV607Context(PostfreezeContext):
    """The context of B10-B22 with the v6.0.7 lane, its lock, the B32-B37 run as a read-only source and the identifier
    check of every output."""

    block_root: Path | None = None
    study_path: Path | None = None
    specification_check: dict[str, Any] | None = None
    identifier_tokens: set[str] = field(default_factory=set, repr=False)    # every case id an output of this call was checked against
    cut_off: dict[str, Any] | None = None                                   # D62, resolved by the lock
    _block_records: dict[str, dict[str, Any]] = field(default_factory=dict, repr=False)
    config_key: ClassVar[str] = CONFIG_KEY
    analyses: ClassVar[tuple[str, ...]] = ANALYSES
    declared: ClassVar[str] = DECLARED

    def require_unlocked(self) -> str:
        return require_v607_unlocked(self)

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

    # ------------------------------------------------------------------------------------------------ B32-B37 source run
    def block_record(self, analysis: str) -> dict[str, Any]:
        """The provenance record ``postfreeze/<analysis>/provenance.json`` of the B32-B37 run after checking that it
        belongs to B32-B37 over the frozen source run (BundleError, exit 7, otherwise)."""

        from ...stages import BundleError

        analysis = str(analysis).upper()
        allowed = [str(a) for a in self.lane_cfg["source_runs"][BLOCK].get("analyses") or []]
        if analysis not in allowed:
            raise BundleError(f"{COMMAND}: {BLOCK}:{OUTPUT_ROOT}/{analysis} is not read by this block (configs/{CONFIG_KEY}.yaml "
                              f"source_runs.{BLOCK}.analyses: {allowed})")
        if analysis not in self._block_records:
            path = self.block_root / OUTPUT_ROOT / analysis / "provenance.json"
            if not path.is_file():
                raise FileNotFoundError(f"{COMMAND}: {BLOCK}:{OUTPUT_ROOT}/{analysis}/provenance.json not found in {self.block_root}")
            record = json.loads(path.read_text(encoding="utf-8"))
            source = record.get("source_run") or {}
            checks = {"label": record.get("label") == LABEL, "analysis": record.get("analysis") == analysis,
                      "specification_version": str(record.get("specification_version")) == BLOCK_SPECIFICATION_VERSION,
                      "protocol_tag": record.get("protocol_tag") == BLOCK_TAG, "run_id": record.get("run_id") == self.block_root.name,
                      "source_run": source.get("run_id") == self.source_root.name,
                      "release_manifest_sha256": source.get("release_manifest_sha256") == hash_path(self.source_root / "release_manifest.json")}
            if self.tag_state == "protocol_frozen":
                checks["protocol_tag_state"] = record.get("protocol_tag_state") == "protocol_frozen"
            failed = [k for k, ok in checks.items() if not ok]
            if failed:
                raise BundleError(f"{COMMAND}: {BLOCK}:{OUTPUT_ROOT}/{analysis}/provenance.json of {self.block_root.name} does not belong to "
                                  f"B32-B37 over {self.source_root.name} ({', '.join(failed)}); refused")
            self._block_records[analysis] = record
            self.verified_log[f"{BLOCK}:{OUTPUT_ROOT}/{analysis}/provenance.json"] = path
        return self._block_records[analysis]

    def block_file(self, rel: str) -> Path:
        """The B32-B37 run file ``rel`` (``postfreeze/<B#>/...``) after checking its SHA-256 against the provenance record
        of ``<B#>`` or a ``FROZEN.json`` listed there; an unrecorded or changed file refuses (BundleError, exit 7)."""

        from ...stages import BundleError

        parts = str(rel).split("/")
        if len(parts) < 3 or parts[0] != OUTPUT_ROOT:
            raise BundleError(f"{COMMAND}: {BLOCK}:{rel} is not an output of a post-freeze analysis")
        outputs = self.block_record(parts[1]).get("outputs") or {}
        expected, anchor = outputs.get(f"run:{rel}"), f"{OUTPUT_ROOT}/{parts[1]}/provenance.json"
        if expected is None:
            expected, anchor = self._frozen_anchor(parts, outputs)
        if expected is None:
            raise BundleError(f"{COMMAND}: {BLOCK}:{rel} is recorded neither in {OUTPUT_ROOT}/{parts[1]}/provenance.json of {self.block_root.name} "
                              "nor in a FROZEN.json listed there; an unrecorded input is refused")
        path = self.block_root / rel
        key = path.resolve().as_posix()
        if key not in self._hashes:
            self._hashes[key] = hash_path(path) if path.is_file() else None
        if self._hashes[key] != expected:
            raise BundleError(f"{COMMAND}: {BLOCK}:{rel} differs from the SHA-256 recorded in {anchor} of {self.block_root.name}; refused")
        self.verified_log[f"{BLOCK}:{rel}"] = path
        return path

    def _frozen_anchor(self, parts: list[str], outputs: Mapping[str, Any]) -> tuple[str | None, str | None]:
        """(SHA-256, anchor) of a file listed in the ``files`` of the ``FROZEN.json`` of an enclosing directory that the
        provenance record lists and that is verified first."""

        for depth in range(len(parts) - 1, 1, -1):
            frozen_rel = "/".join([*parts[:depth], "FROZEN.json"])
            if f"run:{frozen_rel}" not in outputs:
                continue
            files = json.loads(self.block_file(frozen_rel).read_text(encoding="utf-8")).get("files") or {}
            name = "/".join(parts[depth:])
            if name in files:
                return str(files[name]), f"{frozen_rel} (listed in {OUTPUT_ROOT}/{parts[1]}/provenance.json)"
        return None, None

    def read_block_parquet(self, rel: str) -> pd.DataFrame:
        return pd.read_parquet(self.block_file(rel))

    def read_block_json(self, rel: str) -> Any:
        return json.loads(self.block_file(rel).read_text(encoding="utf-8"))

    def portable(self, path: str | Path) -> str:
        if self.block_root is not None and _inside(Path(path), self.block_root):
            return f"{BLOCK}:{Path(path).resolve().relative_to(self.block_root.resolve()).as_posix()}"
        return super().portable(path)

    def _read_only_roots(self) -> list[Path]:
        return [self.source_root, *([self.block_root] if self.block_root is not None else [])]

    def _provenance_extra(self) -> dict[str, Any]:
        block = {"run_id": self.block_root.name, "used_by": self.lane_cfg["source_runs"][BLOCK].get("used_by"), "read": bool(self._block_records),
                 "provenance_sha256": {a: hash_path(self.block_root / OUTPUT_ROOT / a / "provenance.json") for a in sorted(self._block_records)}}
        cut = dict(self.cut_off or {})
        if cut.get("resolved"):
            written = _now()
            cut.update(provenance_written=written.isoformat(timespec="seconds"),
                       written_before_cut_off=bool(written <= datetime.fromisoformat(cut["resolved"])))
        return {"source_runs": {"frozen": self._source_record(), BLOCK: block}, "specification_check": self.specification_check,
                "cut_off": cut or None}


def make_v607_context(study_path: str | Path, source_run: str, run_id: str, *, artifact_root: str | Path | None = None,
                      data_root: str | Path | None = None, n_jobs: int | None = None, allow_unfrozen_synthetic: bool = False,
                      sources: Mapping[str, Path] | None = None) -> PostfreezeV607Context:
    """The context of one ``run-postfreeze --analysis B38`` call (nothing is created yet; the run root must not exist)."""

    from ...config import load_study
    from ...stages import StageContext

    study = load_study(study_path)
    lane = config(study)
    if not run_id_pattern(lane).fullmatch(str(run_id)):
        raise ValueError(f"{COMMAND} --run-id {run_id!r} must match {lane['output']['run_id_template']} (configs/{CONFIG_KEY}.yaml output)")
    block_id = str(lane["source_runs"][BLOCK]["run_id"])
    if str(run_id) in (str(source_run), block_id):
        raise ValueError(f"{COMMAND}: --run-id must be a new run root, not a source run ({source_run}, {block_id})")
    artifacts = Path(artifact_root) if artifact_root is not None else ARTIFACT_ROOT
    source = RunRoot(str(source_run), artifacts, create=False)
    if not source.path.is_dir() or not source.stages_dir.is_dir():
        raise FileNotFoundError(f"{COMMAND}: source run {source.path} not found (no .stages/)")
    block = artifacts / block_id
    if not (block / OUTPUT_ROOT).is_dir():
        raise FileNotFoundError(f"{COMMAND}: B32-B37 source run {block} not found (no {OUTPUT_ROOT}/; configs/{CONFIG_KEY}.yaml source_runs)")
    run_root = artifacts / str(run_id)
    if _inside(run_root, source.path) or _inside(run_root, block):
        raise ValueError(f"{COMMAND}: the new run root may not lie below a source run")
    if run_root.exists():
        raise ValueError(f"{COMMAND}: the run root {run_root.name} exists; B38 writes only into a new run root (D60), so give a new --run-id")
    data = Path(data_root) if data_root is not None else DATA_ROOT
    stage_ctx = StageContext(study=study, run=source, data_root=data, n_jobs=n_jobs, allow_unfrozen_synthetic=allow_unfrozen_synthetic,
                             sources=dict(sources or {}))
    return PostfreezeV607Context(source_root=source.path, run_root=run_root, staged_data_root=data, study=study, lane_cfg=lane,
                                 stage_ctx=stage_ctx, n_jobs=n_jobs, block_root=block, study_path=Path(study_path))


def specification_check(tag: str, root: Path | None = None) -> dict[str, Any]:
    """The specification check of D47 against ``tag`` (D64; :func:`tmmri.experiments.postfreeze.lane_v604.specification_check`)."""

    check = _specification_check(tag, root)
    return {**check, "rule": "D47 (D64): SPECIFICATION.md equals the newest signed protocol tag HEAD descends from, which must be the tag of this block"}


def working_tree_check(tag: str, root: Path | None = None) -> dict[str, Any]:
    """The lane file and ``src/`` against their copies at ``tag`` (:func:`tmmri.experiments.postfreeze.lane_v604.working_tree_check`)."""

    return _working_tree_check(tag, root, TAG_PINNED)


def study_check(pctx: PostfreezeV607Context, root: Path | None = None) -> dict[str, Any]:
    """``--study`` must lie inside the project root, and the lane file it resolves must be the project's own
    ``configs/exploratory_postfreeze_v607.yaml`` (the file the tag pins)."""

    root = Path(root) if root is not None else PROJECT_ROOT
    lane_file = Path(lane_config_path(pctx.study, CONFIG_KEY))
    inside = pctx.study_path is not None and _inside(Path(pctx.study_path), root)
    own = lane_file.resolve() == (root / "configs" / f"{CONFIG_KEY}.yaml").resolve()
    return {"study_inside_project_root": bool(inside), "lane_file_is_project_file": bool(own), "passed": bool(inside and own)}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def tag_tagger_date(tag: str, root: Path | None = None) -> datetime | None:
    """The tagger date of the annotated tag ``tag`` (:func:`tmmri.experiments.postfreeze.lane_v606.tag_tagger_date`)."""

    return _tag_tagger_date(tag, root)


def cut_off_record(pctx: PostfreezeV607Context, tag: str, tagger_date: datetime | None) -> dict[str, Any]:
    rule = dict(pctx.lane_cfg["policy"]["cut_off_rule"])
    if str(rule.get("tag")) != tag:
        raise ValueError(f"configs/{CONFIG_KEY}.yaml policy.cut_off_rule.tag must be {tag}")
    resolved = resolve_cut_off(rule, tagger_date)
    return {"rule": pctx.lane_cfg["policy"]["cut_off"], "cut_off_rule": rule, "tag": tag,
            "tagger_date": tagger_date.isoformat() if tagger_date is not None else None,
            "resolved": resolved.isoformat() if resolved is not None else None}


def require_v607_unlocked(pctx: PostfreezeV607Context) -> str:
    """The lock of B38 (Decisions D60 and D64): the signed annotated tag ``protocol-v6.0.7`` contained in HEAD, the
    specification check of D47 against it, the lane file and ``src/`` equal to their copies at the tag, ``--study``
    inside the project root, the source runs named in ``configs/exploratory_postfreeze_v607.yaml``, and a start before
    the cut-off of D62 resolved from the tagger date of the tag; ``--allow-unfrozen-synthetic`` admits synthetic
    fixtures only (no tag, so no cut-off).  Refuses with ProtocolFreezeError (exit 3)."""

    from ...stages import ProtocolFreezeError, protocol_frozen

    tag = amendment_tag(pctx.lane_cfg)
    runs = pctx.lane_cfg["source_runs"]
    frozen, block = str(runs["frozen"]["run_id"]), str(runs[BLOCK]["run_id"])
    if pctx.stage_ctx.allow_unfrozen_synthetic:
        if synthetic_source(pctx):
            pctx.cut_off = {**cut_off_record(pctx, tag, None), "state": "synthetic_override: no tag, so no cut-off"}
            return "synthetic_override"
        raise ProtocolFreezeError(f"{COMMAND}: --allow-unfrozen-synthetic is accepted only for a synthetic source run (release_manifest.json "
                                  "synthetic_fixture and a synthetic ACDC staging manifest)")
    if pctx.source_root.name != frozen:
        raise ProtocolFreezeError(f"{COMMAND}: the source run is fixed to {frozen} (configs/{CONFIG_KEY}.yaml source_runs.frozen); "
                                  f"got {pctx.source_root.name}")
    if pctx.block_root is None or pctx.block_root.name != block:
        raise ProtocolFreezeError(f"{COMMAND}: the B32-B37 source run is fixed to {block} (configs/{CONFIG_KEY}.yaml source_runs.{BLOCK})")
    if not protocol_frozen(tag, signed=True):
        raise ProtocolFreezeError(f"{COMMAND}: nothing in the block B38 runs on cohort data before the owner signs {tag} (signed "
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
        raise ProtocolFreezeError(f"{COMMAND}: the cut-off of D62 cannot be resolved: {tag} has no tagger date; refused")
    if _now() > datetime.fromisoformat(cut["resolved"]):
        raise ProtocolFreezeError(f"{COMMAND}: the cut-off of D62 ({cut['resolved']}, seven days after the tagger date {cut['tagger_date']} of "
                                  f"{tag}) has passed; an analysis not finished by then is reported as registered, not run; refused")
    pctx.cut_off = {**cut, "state": "resolved from the tagger date"}
    pctx.specification_check = {**check, "working_tree": tree, "study": study, "passed": True}
    return "protocol_frozen"
