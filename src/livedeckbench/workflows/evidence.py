from __future__ import annotations

import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..case import CaseSpec
from ..evidence.runner import run_engine
from ..runtime import (
    load_evaluation_runtime_profile,
    validate_evaluation_runtime_sidecar,
    write_evaluation_runtime_manifest,
)
from ..trace.provenance import carry_generation_provenance


@dataclass(frozen=True)
class EvidenceCollectionRequest:
    case_root: Path
    definitions_root: Path
    models: tuple[str, ...]
    run_id: str
    run_root: Path
    decks: tuple[str, ...] = ()
    development_conformance: bool = False
    runtime_profile_config: Path | None = None
    probe_role: str = "all"

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ValueError("run_id is required")
        if not self.models:
            raise ValueError("at least one model is required")
        if self.probe_role not in {"all", "entry", "sustained"}:
            raise ValueError(f"unsupported probe role: {self.probe_role}")

    @property
    def staging_root(self) -> Path:
        return self.run_root.resolve() / self.case_root.resolve().name / self.run_id / "evidence-staging"


@contextmanager
def _runtime_environment(values: dict[str, str]):
    previous = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@dataclass(frozen=True)
class EvidenceCollectionResult:
    state: str
    returncode: int
    staging_root: Path

    @property
    def message(self) -> str:
        if self.state == "evidence_staged":
            return f"Browser evidence staged (not yet scored): {self.staging_root}"
        if self.state == "engine_failed":
            return f"evidence collection failed; staging retained for diagnosis: {self.staging_root}"
        return ""


def run_evidence_collection(request: EvidenceCollectionRequest) -> EvidenceCollectionResult:
    CaseSpec.load(
        request.case_root,
        request.definitions_root,
        allow_unadmitted_development=request.development_conformance,
    )
    staged_run = request.staging_root / "results" / request.run_id
    existing_models = {path.name for path in staged_run.iterdir() if path.is_dir()} if staged_run.is_dir() else set()
    omitted_models = existing_models - set(request.models)
    if omitted_models:
        raise ValueError(
            "evidence recollection replaces the complete staging snapshot; "
            f"requested models omit existing results: {sorted(omitted_models)}"
        )

    shutil.rmtree(request.staging_root, ignore_errors=True)
    profile = load_evaluation_runtime_profile(request.runtime_profile_config)
    execution_root = request.run_root.resolve() / request.case_root.resolve().name / request.run_id
    runtime_root = request.staging_root / "runtime"
    runtime_manifest_path = runtime_root / "evaluation-runtime-profile-request.json"
    write_evaluation_runtime_manifest(profile, runtime_manifest_path)
    runtime_env = {
        "DYNAMIC_PPT_CHROMIUM_EXECUTABLE": str(profile.chromium_executable),
        "FONTCONFIG_FILE": str(runtime_manifest_path.parent / profile.fontconfig_output_name),
        "TZ": profile.timezone,
        "DYNAMIC_EVAL_RUNTIME_PROFILE_MANIFEST": str(runtime_manifest_path),
        "DYNAMIC_EVAL_RUNTIME_OUTPUT_ROOT": str(execution_root),
        "DYNAMIC_EVAL_TEMPORAL_VIDEO_FPS": "6",
        "DYNAMIC_EVAL_INTERACTION_VIDEO_FPS": "6",
        "DYNAMIC_EVAL_GEMINI_VIDEO_FPS": "6",
    }
    with _runtime_environment(runtime_env):
        code = run_engine(
            action="evaluate",
            case_root=request.case_root,
            models=list(request.models),
            run_id=request.run_id,
            run_root=request.run_root,
            site_root=request.staging_root,
            decks=request.decks,
            write_staging_site=True,
            probe_role=request.probe_role,
        )
    if code:
        return EvidenceCollectionResult("engine_failed", code, request.staging_root)

    worker_failures: list[str] = []
    for model in request.models:
        result_path = execution_root / model / "probe-worker-result.json"
        try:
            worker_result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            worker_failures.append(f"{model}: unreadable probe-worker-result: {exc}")
            continue
        if worker_result.get("ok") is not True:
            worker_failures.append(
                f"{model}: {str(worker_result.get('error') or 'probe worker failed')[:240]}"
            )
    if worker_failures:
        return EvidenceCollectionResult("engine_failed", 3, request.staging_root)

    for model in request.models:
        source_sidecar = execution_root / model / "evaluation-runtime-profile.json"
        validate_evaluation_runtime_sidecar(profile, source_sidecar)
        staged_sidecar = staged_run / model / "evaluation-runtime-profile.json"
        staged_sidecar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_sidecar, staged_sidecar)
        validate_evaluation_runtime_sidecar(profile, staged_sidecar)
    carry_generation_provenance(deck_mappings=request.decks, staged_run=staged_run)
    return EvidenceCollectionResult("evidence_staged", 0, request.staging_root)
