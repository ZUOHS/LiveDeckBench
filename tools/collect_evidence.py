#!/usr/bin/env python3


from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "vendor", ROOT, ROOT / "tools"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from livedeckbench.evidence.media import (
    TEMPORAL_EVIDENCE_SCHEMA_VERSION,
    TEMPORAL_MEDIA_POLICY_VERSION,
)
from livedeckbench.env import load_local_env
from livedeckbench.source_snapshot import capture_source_snapshot
from livedeckbench.source_snapshot import (
    EVIDENCE_BATCH_SCHEMA_VERSION,
    sha256_file,
    sha256_json,
    sha256_tree,
)
from livedeckbench.runtime import (
    load_evaluation_runtime_profile,
    validate_evaluation_runtime_sidecar,
)

DEFAULT_RUNTIME_PROFILE = ROOT / "configs" / "runtime" / "evaluation.yaml"
FAILURE_SCHEMA_VERSION = "novapptbench_v12_evidence_batch_failures_v1"
IDENTITY_SCHEMA_VERSION = "novapptbench_v12_evidence_batch_identity_map_v1"
ORCHESTRATOR_VERSION = "novapptbench_v12_evidence_batch_orchestrator_v2"
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
_SHA256_RE = re.compile(r"[0-9a-f]{64}")

Runner = Callable[..., "subprocess.CompletedProcess[str]"]


class BatchValidationError(ValueError):
    pass


class BatchExecutionError(RuntimeError):


    def __init__(self, message: str, failure_manifest: Path):
        super().__init__(message)
        self.failure_manifest = failure_manifest


@dataclass(frozen=True)
class BatchConfig:
    source_manifest: Path
    run_id: str
    run_root: Path
    output_manifest: Path
    cases: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    blind: bool = False
    case_workers: int = 4
    parallel_cases: bool = False
    runtime_profile: Path = DEFAULT_RUNTIME_PROFILE
    probe_role: str = "all"
    degrade_incomplete: bool = False


@dataclass(frozen=True)
class SourceArtifact:
    case_id: str
    model_id: str
    deck_path: Path
    deck_sha256: str
    case_root: Path
    source: Mapping[str, Any]


@dataclass(frozen=True)
class CaseUnit:
    case_id: str
    case_root: Path
    artifacts: tuple[SourceArtifact, ...]
    model_ids: tuple[str, ...]
    command: tuple[str, ...]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BatchValidationError(f"could not read {label} {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise BatchValidationError(f"{label} must be a JSON object: {path}")
    return value


def _write_json_exclusive(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise BatchValidationError(f"immutable output already exists: {path}") from exc


def _sidecar_path(output_manifest: Path, label: str) -> Path:
    suffix = output_manifest.suffix or ".json"
    stem = output_manifest.stem if output_manifest.suffix else output_manifest.name
    return output_manifest.with_name(f"{stem}.{label}{suffix}")


def stable_blind_id(model_id: str) -> str:
    payload = f"novapptbench-v12-evidence-blind-v1\0{model_id}".encode("utf-8")
    return f"B-{hashlib.sha256(payload).hexdigest()[:12].upper()}"


def _safe_id(value: Any, *, label: str) -> str:
    identity = str(value or "")
    if not _SAFE_ID_RE.fullmatch(identity) or identity in {".", ".."}:
        raise BatchValidationError(f"invalid {label}: {identity!r}")
    return identity


def _deck_path(manifest_path: Path, value: Any) -> Path:
    if not isinstance(value, str) or not value:
        raise BatchValidationError("source artifact deck_path is missing")
    path = Path(value).expanduser()
    if not path.is_absolute():
        repository_relative = ROOT / path
        path = repository_relative if repository_relative.exists() else manifest_path.parent / path
    return path.resolve()


def _case_root(manifest_path: Path, row: Mapping[str, Any], case_id: str) -> Path:
    value = row.get("case_root")
    if value:
        path = Path(str(value)).expanduser()
    else:
        candidates = [
            candidate
            for candidate in (ROOT / "cases" / case_id, ROOT / "cases-hard" / case_id)
            if candidate.is_dir()
        ]
        if len(candidates) != 1:
            raise BatchValidationError(
                f"source artifact must resolve exactly one case root for {case_id}; "
                f"found {len(candidates)}"
            )
        path = candidates[0]
    if value and not path.is_absolute():
        path = manifest_path.parent / path
    path = path.resolve()
    if path.name != case_id:
        raise BatchValidationError(f"case_root basename must match case_id {case_id}: {path}")
    if not path.is_dir():
        raise FileNotFoundError(f"case root is missing: {path}")
    return path


def _load_source_artifacts(
    manifest_path: Path,
    *,
    case_filters: Sequence[str],
    model_filters: Sequence[str],
) -> tuple[dict[str, Any], list[SourceArtifact]]:
    source = _read_object(manifest_path, label="source manifest")
    rows = source.get("artifacts")
    if not isinstance(rows, list) or not rows:
        raise BatchValidationError("source manifest has no artifacts")

    artifacts: list[SourceArtifact] = []
    identities: set[tuple[str, str]] = set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, Mapping):
            raise BatchValidationError(f"source artifact {index} is not an object")
        case_id = _safe_id(raw.get("case_id"), label=f"artifact {index} case_id")
        model_id = _safe_id(raw.get("model_id"), label=f"artifact {index} model_id")
        identity = (case_id, model_id)
        if identity in identities:
            raise BatchValidationError(f"duplicate case/model artifact: {case_id}/{model_id}")
        identities.add(identity)
        expected_sha = str(raw.get("deck_sha256") or "").lower()
        if not _SHA256_RE.fullmatch(expected_sha):
            raise BatchValidationError(f"invalid deck SHA256: {case_id}/{model_id}")
        deck_path = _deck_path(manifest_path, raw.get("deck_path"))
        if not deck_path.is_file():
            raise FileNotFoundError(f"input deck is missing: {deck_path}")
        actual_sha = sha256_file(deck_path)
        if actual_sha != expected_sha:
            raise BatchValidationError(
                f"input deck SHA drift: {case_id}/{model_id}: expected {expected_sha}, got {actual_sha}"
            )
        artifacts.append(
            SourceArtifact(
                case_id=case_id,
                model_id=model_id,
                deck_path=deck_path,
                deck_sha256=expected_sha,
                case_root=_case_root(manifest_path, raw, case_id),
                source=dict(raw),
            )
        )
    if source.get("artifact_count") is not None and source.get("artifact_count") != len(rows):
        raise BatchValidationError("source manifest artifact_count mismatch")

    available_cases = {row.case_id for row in artifacts}
    available_models = {row.model_id for row in artifacts}
    requested_cases = {_safe_id(value, label="--case") for value in case_filters}
    requested_models = {_safe_id(value, label="--model") for value in model_filters}
    if requested_cases - available_cases:
        raise BatchValidationError(f"unknown --case values: {sorted(requested_cases - available_cases)}")
    if requested_models - available_models:
        raise BatchValidationError(f"unknown --model values: {sorted(requested_models - available_models)}")
    selected = [
        row
        for row in artifacts
        if (not requested_cases or row.case_id in requested_cases)
        and (not requested_models or row.model_id in requested_models)
    ]
    if not selected:
        raise BatchValidationError("case/model filters selected no artifacts")
    selected.sort(key=lambda row: (row.case_id, row.model_id))
    return source, selected


def _runtime_env(*, resource_cache_root: Path | None = None) -> dict[str, str]:
    roots = (ROOT / "src", ROOT / "vendor", ROOT, ROOT / "tools")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(path) for path in roots)}
    new_gemini_key = str(env.get("NEW_GEMINI_API_KEY") or "").strip()
    if new_gemini_key:
        env["GEMINI_API_KEY"] = new_gemini_key
    if resource_cache_root is not None:
        env["DYNAMIC_EVAL_RESOURCE_CACHE_ROOT"] = str(resource_cache_root.resolve())
    return env


def _python_executable() -> Path:
    configured = str(os.environ.get("NOVAPPT_PYTHON") or "").strip()
    if configured:
        return Path(configured).expanduser().absolute()
    local = ROOT / ".venv" / "bin" / "python"


    return local.absolute() if local.is_file() else Path(sys.executable).absolute()


def _build_units(
    artifacts: Sequence[SourceArtifact],
    *,
    config: BatchConfig,
    model_map: Mapping[str, str],
) -> list[CaseUnit]:
    grouped: dict[str, list[SourceArtifact]] = defaultdict(list)
    for artifact in artifacts:
        grouped[artifact.case_id].append(artifact)
    python = _python_executable()
    units: list[CaseUnit] = []
    for case_id in sorted(grouped):
        rows = sorted(grouped[case_id], key=lambda row: model_map[row.model_id])
        case_roots = {row.case_root for row in rows}
        if len(case_roots) != 1:
            raise BatchValidationError(f"case has conflicting case_root values: {case_id}")
        model_ids = tuple(model_map[row.model_id] for row in rows)
        if len(model_ids) != len(set(model_ids)):
            raise BatchValidationError(f"blind model identity collision in case: {case_id}")
        command = [
            str(python),
            "-m",
            "livedeckbench.cli",
            "collect-evidence",
            "--case",
            str(rows[0].case_root),
            "--definitions",
            str((ROOT / "definitions").resolve()),
            "--models",
            ",".join(model_ids),
            "--run-id",
            config.run_id,
            "--run-root",
            str(config.run_root),
            "--runtime-profile",
            str(config.runtime_profile),
            "--probe-role",
            config.probe_role,
        ]
        for row in rows:
            command.extend(["--deck", f"{model_map[row.model_id]}={row.deck_path}"])
        units.append(
            CaseUnit(
                case_id=case_id,
                case_root=rows[0].case_root,
                artifacts=tuple(rows),
                model_ids=model_ids,
                command=tuple(command),
            )
        )
    return units


def _assert_output_paths(config: BatchConfig, units: Sequence[CaseUnit]) -> None:
    outputs = [config.output_manifest, _sidecar_path(config.output_manifest, "failures")]
    if config.blind:
        outputs.append(_sidecar_path(config.output_manifest, "identity-map"))
    for path in outputs:
        if path.exists():
            raise BatchValidationError(f"immutable output already exists: {path}")
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise BatchValidationError("output manifest and sidecar paths conflict")
    for unit in units:
        case_output = config.run_root / unit.case_root.name / config.run_id
        if case_output.exists():
            raise BatchValidationError(f"immutable case output already exists: {case_output}")
        for path in outputs:
            try:
                path.resolve().relative_to(case_output.resolve())
            except ValueError:
                continue
            raise BatchValidationError(f"manifest path conflicts with case output: {path}")


def _verify_case(
    unit: CaseUnit,
    *,
    config: BatchConfig,
    model_map: Mapping[str, str],
    runtime_profile: Any,
    require_exact_model_set: bool = True,
) -> list[dict[str, Any]]:
    execution_root = config.run_root / unit.case_root.name / config.run_id
    staged_run = execution_root / "evidence-staging" / "results" / config.run_id
    if staged_run.is_dir():
        evidence_root = staged_run
    elif not require_exact_model_set:

        evidence_root = execution_root
    else:
        raise RuntimeError(f"case staging directory is missing: {staged_run}")
    known_models = set(model_map.values())
    actual_models = {
        path.name
        for path in evidence_root.iterdir()
        if path.is_dir() and path.name in known_models
    }
    expected_models = set(unit.model_ids)
    if (
        require_exact_model_set and actual_models != expected_models
    ) or (
        not require_exact_model_set and not expected_models.issubset(actual_models)
    ):
        raise RuntimeError(f"case staging model set mismatch: {unit.case_id}: {sorted(actual_models)}")

    verified: list[dict[str, Any]] = []
    for source in unit.artifacts:
        effective_model = model_map[source.model_id]


        model_dir = evidence_root / effective_model
        deck_path = model_dir / "deck.html"
        runtime_path = model_dir / "evaluation-runtime-profile.json"
        worker_path = execution_root / effective_model / "probe-worker-result.json"
        if not model_dir.is_dir() or not deck_path.is_file():
            raise RuntimeError(f"incomplete evidence model directory: {model_dir}")
        staged_deck_sha = sha256_file(deck_path)
        if staged_deck_sha != source.deck_sha256:
            raise RuntimeError(f"staged deck SHA drift: {unit.case_id}/{effective_model}")
        runtime_sidecar = validate_evaluation_runtime_sidecar(runtime_profile, runtime_path)
        worker = _read_object(worker_path, label="probe-worker-result")
        if worker.get("ok") is not True:
            raise RuntimeError(
                f"probe worker failed: {unit.case_id}/{effective_model}: "
                f"{str(worker.get('error') or 'unknown worker failure')[:300]}"
            )
        if config.probe_role != "all" and worker.get("probe_role") != config.probe_role:
            raise RuntimeError(
                f"probe worker did not execute explicit {config.probe_role} role: "
                f"{unit.case_id}/{effective_model}"
            )
        runtime_profile_id = str(
            runtime_sidecar.get("profile_id") or runtime_sidecar.get("runtime_profile_id") or ""
        )
        if not runtime_profile_id:
            raise RuntimeError(f"runtime sidecar has no profile identity: {unit.case_id}/{effective_model}")
        artifact = {
            "artifact_id": f"{unit.case_id}--{effective_model}",
            "case_id": unit.case_id,
            "model_id": effective_model,
            "blind_id": effective_model if config.blind else None,
            "run_id": config.run_id,
            "judge_mode": (
                f"{config.probe_role}_refresh_source_not_for_judge"
                if config.probe_role != "all"
                else "full_judge_new_evidence"
            ),
            "probe_role": config.probe_role,
            "case_root": str(unit.case_root),
            "case_sha256": sha256_tree(unit.case_root),
            "evidence_model_dir": str(model_dir),
            "evidence_sha256": sha256_tree(model_dir),
            "deck_path": str(deck_path),
            "deck_sha256": staged_deck_sha,
            "runtime_path": str(runtime_path),
            "runtime_sha256": sha256_file(runtime_path),
            "runtime_profile_id": runtime_profile_id,
            "probe_worker_result_path": str(worker_path),
            "probe_worker_result_sha256": sha256_file(worker_path),
            "evidence_contract_version": (
                f"{TEMPORAL_EVIDENCE_SCHEMA_VERSION}+{TEMPORAL_MEDIA_POLICY_VERSION}"
            ),
        }
        if source.source.get("query_sha256") is not None:
            artifact["query_sha256"] = source.source["query_sha256"]
        verified.append(artifact)
    return verified


def _verify_retained_case_artifacts(
    unit: CaseUnit,
    *,
    config: BatchConfig,
    model_map: Mapping[str, str],
    runtime_profile: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:

    artifacts: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for source in unit.artifacts:
        effective_model = model_map[source.model_id]
        single = CaseUnit(
            case_id=unit.case_id,
            case_root=unit.case_root,
            artifacts=(source,),
            model_ids=(effective_model,),
            command=unit.command,
        )
        try:
            artifacts.extend(
                _verify_case(
                    single,
                    config=config,
                    model_map=model_map,
                    runtime_profile=runtime_profile,
                    require_exact_model_set=False,
                )
            )
        except Exception as exc:
            errors.append(
                {
                    "case_id": unit.case_id,
                    "model_id": effective_model,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    return artifacts, errors


def _restore_partial_probe_evidence(model_dir: Path) -> list[str]:


    partial_root = model_dir / "probe-timeout-partial"
    restored: list[str] = []
    if not partial_root.is_dir():
        return restored
    import shutil

    for name in ("screenshots", "probes"):
        source = partial_root / name
        if not source.is_dir():
            continue
        destination = model_dir / name
        if destination.exists():
            shutil.rmtree(destination)
        shutil.move(str(source), str(destination))
        restored.append(name)


    if restored and not any(partial_root.iterdir()):
        partial_root.rmdir()
    return restored


def _degraded_case_artifacts(
    unit: CaseUnit,
    *,
    config: BatchConfig,
    model_map: Mapping[str, str],
    runtime_profile: Any,
    failure_reason: str,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:


    artifacts: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    execution_root = config.run_root / unit.case_root.name / config.run_id
    for source in unit.artifacts:
        effective_model = model_map[source.model_id]
        model_dir = execution_root / effective_model
        deck_path = model_dir / "deck.html"
        runtime_path = model_dir / "evaluation-runtime-profile.json"
        worker_path = model_dir / "probe-worker-result.json"
        try:
            if not model_dir.is_dir() or not deck_path.is_file():
                raise RuntimeError(
                    f"incomplete evidence has no deck to degrade: {model_dir}"
                )
            staged_deck_sha = sha256_file(deck_path)
            if staged_deck_sha != source.deck_sha256:
                raise RuntimeError(
                    f"degraded deck SHA drift: {unit.case_id}/{effective_model}"
                )
            if not runtime_path.is_file():
                raise RuntimeError(
                    f"degraded case has no runtime sidecar: {unit.case_id}/{effective_model}"
                )
            runtime_sidecar = validate_evaluation_runtime_sidecar(
                runtime_profile, runtime_path
            )
            runtime_profile_id = str(
                runtime_sidecar.get("profile_id")
                or runtime_sidecar.get("runtime_profile_id")
                or ""
            )
            if not runtime_profile_id:
                raise RuntimeError(
                    f"degraded runtime sidecar has no profile identity: "
                    f"{unit.case_id}/{effective_model}"
                )


            worker_reason = failure_reason
            if worker_path.is_file():
                try:
                    worker_obj = json.loads(worker_path.read_text(encoding="utf-8"))
                    worker_error = str(worker_obj.get("error") or "").strip()
                    if worker_error:
                        worker_reason = worker_error
                except (OSError, json.JSONDecodeError):
                    pass
            restored = _restore_partial_probe_evidence(model_dir)


            try:
                from dynamic_eval.probe.state_evidence import (
                    backfill_degraded_probe_evidence,
                )

                backfilled = backfill_degraded_probe_evidence(
                    model_dir,
                    deck_sha256=staged_deck_sha,
                    query_sha256=str(source.source.get("query_sha256") or ""),
                )
            except Exception as backfill_exc:
                backfilled = []
                errors.append(
                    {
                        "case_id": unit.case_id,
                        "model_id": effective_model,
                        "error": (
                            f"degrade_backfill_warning: "
                            f"{type(backfill_exc).__name__}: {backfill_exc}"
                        ),
                    }
                )
            artifact = {
                "artifact_id": f"{unit.case_id}--{effective_model}",
                "case_id": unit.case_id,
                "model_id": effective_model,
                "blind_id": effective_model if config.blind else None,
                "run_id": config.run_id,
                "judge_mode": "degraded_incomplete",
                "degraded": True,
                "degraded_reason": worker_reason[:300],
                "degraded_restored_evidence": restored,
                "degraded_backfilled_evidence": backfilled,
                "probe_role": config.probe_role,
                "case_root": str(unit.case_root),
                "case_sha256": sha256_tree(unit.case_root),
                "evidence_model_dir": str(model_dir),
                "evidence_sha256": sha256_tree(model_dir),
                "deck_path": str(deck_path),
                "deck_sha256": staged_deck_sha,
                "runtime_path": str(runtime_path),
                "runtime_sha256": sha256_file(runtime_path),
                "runtime_profile_id": runtime_profile_id,
                "probe_worker_result_path": str(worker_path),
                "probe_worker_result_sha256": (
                    sha256_file(worker_path) if worker_path.is_file() else ""
                ),
                "evidence_contract_version": (
                    f"{TEMPORAL_EVIDENCE_SCHEMA_VERSION}+{TEMPORAL_MEDIA_POLICY_VERSION}"
                ),
            }
            if source.source.get("query_sha256") is not None:
                artifact["query_sha256"] = source.source["query_sha256"]
            artifacts.append(artifact)
        except Exception as exc:
            errors.append(
                {
                    "case_id": unit.case_id,
                    "model_id": effective_model,
                    "error": f"degrade_failed: {type(exc).__name__}: {exc}",
                }
            )
    return artifacts, errors


def _run_case(
    unit: CaseUnit,
    *,
    config: BatchConfig,
    model_map: Mapping[str, str],
    runtime_profile: Any,
    runner: Runner,
) -> dict[str, Any]:
    started = time.monotonic()
    try:
        completed = runner(
            list(unit.command),
            cwd=ROOT,
            env=_runtime_env(
                resource_cache_root=config.run_root
                / "_render-resource-cache"
                / config.run_id
            ),
            text=True,
            capture_output=True,
            check=False,
        )
        returncode = int(completed.returncode)
        stdout = str(completed.stdout or "")[-4000:]
        stderr = str(completed.stderr or "")[-4000:]
        if returncode:
            artifacts, artifact_errors = _verify_retained_case_artifacts(
                unit,
                config=config,
                model_map=model_map,
                runtime_profile=runtime_profile,
            )


            expected_models = {model_map[s.model_id] for s in unit.artifacts}
            verified_models = {str(a.get("model_id")) for a in artifacts}
            if config.degrade_incomplete and verified_models != expected_models:
                failure_reason = (
                    (stderr.strip() or stdout.strip() or "collect-evidence subprocess failed")
                )
                missing_unit = CaseUnit(
                    case_id=unit.case_id,
                    case_root=unit.case_root,
                    artifacts=tuple(
                        s
                        for s in unit.artifacts
                        if model_map[s.model_id] not in verified_models
                    ),
                    model_ids=tuple(
                        m for m in unit.model_ids if m not in verified_models
                    ),
                    command=unit.command,
                )
                degraded, degrade_errors = _degraded_case_artifacts(
                    missing_unit,
                    config=config,
                    model_map=model_map,
                    runtime_profile=runtime_profile,
                    failure_reason=failure_reason,
                )
                artifacts = artifacts + degraded
                artifact_errors = artifact_errors + degrade_errors
                verified_models = {str(a.get("model_id")) for a in artifacts}
                if verified_models == expected_models:
                    return {
                        "case_id": unit.case_id,
                        "state": "degraded",
                        "returncode": returncode,
                        "error": "collect-evidence incomplete; degraded from retained evidence",
                        "stdout": stdout,
                        "stderr": stderr,
                        "artifacts": artifacts,
                        "artifact_errors": artifact_errors,
                        "elapsed_seconds": round(time.monotonic() - started, 3),
                    }
            return {
                "case_id": unit.case_id,
                "state": "failed",
                "returncode": returncode,
                "error": "collect-evidence subprocess failed",
                "stdout": stdout,
                "stderr": stderr,
                "artifacts": artifacts,
                "artifact_errors": artifact_errors,
                "elapsed_seconds": round(time.monotonic() - started, 3),
            }
        artifacts = _verify_case(
            unit,
            config=config,
            model_map=model_map,
            runtime_profile=runtime_profile,
        )
        return {
            "case_id": unit.case_id,
            "state": "complete",
            "returncode": 0,
            "artifacts": artifacts,
            "stdout": stdout,
            "stderr": stderr,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
    except Exception as exc:
        return {
            "case_id": unit.case_id,
            "state": "failed",
            "returncode": 3,
            "error": f"{type(exc).__name__}: {exc}",
            "stdout": "",
            "stderr": "",
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }


def run_batch(config: BatchConfig, *, runner: Runner = subprocess.run) -> dict[str, Any]:
    source_manifest = config.source_manifest.expanduser().resolve()


    run_root = config.run_root.expanduser().absolute()
    output_manifest = config.output_manifest.expanduser().resolve()
    runtime_profile_path = config.runtime_profile.expanduser().resolve()
    config = BatchConfig(
        source_manifest=source_manifest,
        run_id=_safe_id(config.run_id, label="--run-id"),
        run_root=run_root,
        output_manifest=output_manifest,
        cases=config.cases,
        models=config.models,
        blind=config.blind,
        case_workers=config.case_workers,
        parallel_cases=config.parallel_cases,
        runtime_profile=runtime_profile_path,
        probe_role=config.probe_role,
        degrade_incomplete=config.degrade_incomplete,
    )
    if config.case_workers < 1:
        raise BatchValidationError("--case-workers must be at least 1")
    if config.probe_role not in {"all", "entry", "sustained"}:
        raise BatchValidationError(f"unsupported probe role: {config.probe_role}")
    if not source_manifest.is_file():
        raise FileNotFoundError(f"source manifest is missing: {source_manifest}")
    if not runtime_profile_path.is_file():
        raise FileNotFoundError(f"runtime profile is missing: {runtime_profile_path}")

    _source, artifacts = _load_source_artifacts(
        source_manifest,
        case_filters=config.cases,
        model_filters=config.models,
    )
    source_manifest_ref = {"path": str(source_manifest), "sha256": sha256_file(source_manifest)}
    model_map = {
        model_id: stable_blind_id(model_id) if config.blind else model_id
        for model_id in sorted({row.model_id for row in artifacts})
    }
    units = _build_units(artifacts, config=config, model_map=model_map)
    _assert_output_paths(config, units)

    loaded_env = load_local_env(ROOT / ".env.local")
    runtime_profile = load_evaluation_runtime_profile(runtime_profile_path)
    source_snapshot = capture_source_snapshot(ROOT)
    orchestrator_path = Path(__file__).resolve()
    started_at = _utc_now()
    provenance = {
        "orchestrator": {
            "version": ORCHESTRATOR_VERSION,
            "path": str(orchestrator_path.relative_to(ROOT)),
            "sha256": sha256_file(orchestrator_path),
        },
        "source_manifest": source_manifest_ref,
        "repo_source": source_snapshot,
        "python": str(_python_executable()),
        "runtime_profile": {
            "path": str(runtime_profile_path),
            "sha256": sha256_file(runtime_profile_path),
            "profile_id": runtime_profile.profile_id,
        },
        "env_file": str(loaded_env) if loaded_env is not None else None,
        "run_id": config.run_id,
        "run_root": str(run_root),
        "case_workers": config.case_workers,
        "parallel_cases": config.parallel_cases,
        "probe_role": config.probe_role,
        "blind": config.blind,
        "case_filters": list(config.cases),
        "model_filters": [model_map[value] for value in config.models] if config.blind else list(config.models),
        "started_at": started_at,
    }

    identity_path: Path | None = None
    if config.blind:
        identity_path = _sidecar_path(output_manifest, "identity-map")
        identity = {
            "schema_version": IDENTITY_SCHEMA_VERSION,
            "scope": "identity_only_not_for_judge",
            "source_manifest": source_manifest_ref,
            "run_id": config.run_id,
            "models": [
                {"blind_id": model_map[model_id], "model_id": model_id}
                for model_id in sorted(model_map, key=lambda value: model_map[value])
            ],
        }
        _write_json_exclusive(identity_path, identity)

    results: list[dict[str, Any]] = []
    worker_count = min(config.case_workers, len(units)) if config.parallel_cases else 1
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as pool:
        futures = [
            pool.submit(
                _run_case,
                unit,
                config=config,
                model_map=model_map,
                runtime_profile=runtime_profile,
                runner=runner,
            )
            for unit in units
        ]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda row: str(row["case_id"]))


    acceptable_states = {"complete", "degraded"}
    failures = [row for row in results if row["state"] not in acceptable_states]
    if failures:
        completed_artifacts = [
            artifact
            for row in results
            for artifact in row.get("artifacts") or []
        ]
        completed_artifacts.sort(
            key=lambda row: (str(row["case_id"]), str(row["model_id"]))
        )
        failure_path = _sidecar_path(output_manifest, "failures")
        failure_payload = {
            "schema_version": FAILURE_SCHEMA_VERSION,
            "state": "failed",
            "run_id": config.run_id,
            "source_manifest": source_manifest_ref,
            "identity_map": str(identity_path) if identity_path is not None else None,
            "run_provenance": {**provenance, "completed_at": _utc_now()},
            "case_count": len(units),
            "completed_case_count": len(results) - len(failures),
            "failed_case_count": len(failures),
            "completed_artifact_count": len(completed_artifacts),
            "completed_artifacts": completed_artifacts,
            "failures": failures,
            "case_results": results,
        }
        _write_json_exclusive(failure_path, failure_payload)
        raise BatchExecutionError(
            f"{len(failures)} evidence case(s) failed; outputs retained: {failure_path}",
            failure_path,
        )

    output_artifacts = [
        artifact for row in results for artifact in row.get("artifacts") or []
    ]
    output_artifacts.sort(key=lambda row: (str(row["case_id"]), str(row["model_id"])))
    degraded_case_count = sum(1 for row in results if row["state"] == "degraded")
    evidence_version = f"{TEMPORAL_EVIDENCE_SCHEMA_VERSION}+{TEMPORAL_MEDIA_POLICY_VERSION}"
    artifact_tuple_sha = sha256_json(output_artifacts)
    batch_tuple = {
        "run_id": config.run_id,
        "source_manifest_sha256": source_manifest_ref["sha256"],
        "source_tuple_sha256": source_snapshot["source_tuple_sha256"],
        "runtime_profile_id": runtime_profile.profile_id,
        "runtime_profile_sha256": provenance["runtime_profile"]["sha256"],
        "evidence_version": evidence_version,
        "artifact_tuple_sha256": artifact_tuple_sha,
        "blind": config.blind,
        "probe_role": config.probe_role,
    }
    batch_tuple_sha = sha256_json(batch_tuple)
    manifest = {
        "schema_version": EVIDENCE_BATCH_SCHEMA_VERSION,
        "state": "frozen",
        "batch_id": f"v12-evidence-{batch_tuple_sha[:20]}",
        "batch_tuple": batch_tuple,
        "batch_tuple_sha256": batch_tuple_sha,
        "source_manifest": source_manifest_ref,
        "repo_source": source_snapshot,
        "run_id": config.run_id,
        "run_provenance": {**provenance, "completed_at": _utc_now()},
        "blind": config.blind,
        "identity_map": str(identity_path) if identity_path is not None else None,
        "evidence_contract": {
            "schema_version": TEMPORAL_EVIDENCE_SCHEMA_VERSION,
            "media_policy_version": TEMPORAL_MEDIA_POLICY_VERSION,
            "version": evidence_version,
        },
        "probe_role": config.probe_role,
        "evidence_version": evidence_version,
        "case_count": len({row["case_id"] for row in output_artifacts}),
        "model_count": len({row["model_id"] for row in output_artifacts}),
        "artifact_count": len(output_artifacts),
        "degraded_case_count": degraded_case_count,
        "cases": sorted({str(row["case_id"]) for row in output_artifacts}),
        "models": sorted({str(row["model_id"]) for row in output_artifacts}),
        "artifact_tuple_sha256": artifact_tuple_sha,
        "case_results": [
            {
                "case_id": row["case_id"],
                "state": row["state"],
                "returncode": row["returncode"],
                "elapsed_seconds": row["elapsed_seconds"],
            }
            for row in results
        ],
        "artifacts": output_artifacts,
    }
    _write_json_exclusive(output_manifest, manifest)
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect browser evidence"
    )
    parser.add_argument("--source-manifest", "--manifest", dest="source_manifest", required=True)
    parser.add_argument("--case", action="append", default=[], help="repeatable source case_id filter")
    parser.add_argument("--model", action="append", default=[], help="repeatable source model_id filter")
    parser.add_argument("--blind", action="store_true", help="collect under stable blind model IDs")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--case-workers", type=int, default=4)
    parser.add_argument(
        "--parallel-cases",
        action="store_true",
        help="run independent case collectors concurrently, bounded by --case-workers",
    )
    parser.add_argument("--runtime-profile", default=str(DEFAULT_RUNTIME_PROFILE))
    parser.add_argument(
        "--probe-role",
        choices=("all", "entry", "sustained"),
        default="all",
        help="explicit collector role; entry and sustained emit refresh-only evidence and are not Judge-ready",
    )
    parser.add_argument(
        "--degrade-incomplete",
        action="store_true",
        help=(
            "when a case times out mid-probe but retains its deck, runtime, and "
            "partial evidence, restore that evidence and emit a judge-ready "
            "artifact tagged judge_mode=degraded_incomplete instead of failing "
            "the batch. Off by default."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None, *, runner: Runner = subprocess.run) -> int:
    args = build_parser().parse_args(argv)
    config = BatchConfig(
        source_manifest=Path(args.source_manifest),
        run_id=args.run_id,
        run_root=Path(args.run_root),
        output_manifest=Path(args.output_manifest),
        cases=tuple(args.case),
        models=tuple(args.model),
        blind=bool(args.blind),
        case_workers=args.case_workers,
        parallel_cases=bool(args.parallel_cases),
        runtime_profile=Path(args.runtime_profile),
        probe_role=args.probe_role,
        degrade_incomplete=bool(args.degrade_incomplete),
    )
    try:
        manifest = run_batch(config, runner=runner)
    except (BatchValidationError, BatchExecutionError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(config.output_manifest.expanduser().resolve())
    print(f"Collected {manifest['artifact_count']} evidence artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
