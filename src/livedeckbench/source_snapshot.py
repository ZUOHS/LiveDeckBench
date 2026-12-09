from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from .case import SELECTION_SCHEMA_VERSION
from .evidence.media import TEMPORAL_EVIDENCE_SCHEMA_VERSION, TEMPORAL_MEDIA_POLICY_VERSION
from .judge.hard_client import CLIENT_VERSION
from .judge.projection import PROJECTION_SCHEMA_VERSION
from .judge.result_schema import SCHEMA_VERSION
from .scoring.aggregate import SCORE_VERSION
from .workflows.hard_scoring import WORKFLOW_VERSION
from .source_control import git_object_id

EVIDENCE_BATCH_SCHEMA_VERSION = "novapptbench_v12_evidence_batch_v1"
_IGNORED_SOURCE_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}


class SourceSnapshotError(ValueError):
    pass


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def sha256_tree(root: Path) -> str:
    if not root.is_dir():
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        data = path.read_bytes()
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _source_files(repo_root: Path, sources: Sequence[str]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for source in sources:
        root = repo_root / source
        if not root.exists():
            raise SourceSnapshotError(f"release component source is missing: {source}")
        paths: Iterable[Path] = (root,) if root.is_file() else root.rglob("*")
        for path in sorted(item for item in paths if item.is_file()):
            relative = path.relative_to(repo_root)
            if any(part in _IGNORED_SOURCE_PARTS for part in relative.parts) or path.suffix in {".pyc", ".pyo"}:
                continue
            rows.append(
                {
                    "path": relative.as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    if not rows:
        raise SourceSnapshotError("release component has no source files")
    return rows


def _component_specs() -> dict[str, tuple[str, tuple[str, ...]]]:
    return {
        "cases": (SELECTION_SCHEMA_VERSION, ("src/livedeckbench/case.py", "definitions")),
        "evidence": (
            f"{TEMPORAL_EVIDENCE_SCHEMA_VERSION}+{TEMPORAL_MEDIA_POLICY_VERSION}",
            ("src/livedeckbench/evidence", "vendor/dynamic_eval/probe", "vendor/dynamic_eval/evidence_runner.py", "tools/collect_evidence.py"),
        ),
        "judge": (
            f"{CLIENT_VERSION}+{SCHEMA_VERSION}+{PROJECTION_SCHEMA_VERSION}",
            ("src/livedeckbench/judge", "prompts"),
        ),
        "scorer": (SCORE_VERSION, ("src/livedeckbench/scoring",)),
        "workflow": (
            WORKFLOW_VERSION,
            ("src/livedeckbench/workflows", "src/livedeckbench/runtime", "tools/run_hard_scoring_batch.py"),
        ),
        "source": (
            EVIDENCE_BATCH_SCHEMA_VERSION,
            ("src/livedeckbench/source_snapshot.py", "src/livedeckbench/source_control.py"),
        ),
    }


def capture_source_snapshot(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    components: dict[str, dict[str, Any]] = {}
    for name, (version, sources) in _component_specs().items():
        files = _source_files(repo_root, sources)
        components[name] = {
            "version": version,
            "sources": list(sources),
            "tree_sha256": sha256_json(files),
            "files": files,
        }
    component_identity = sha256_json(components)
    identity = {
        "git_commit_sha": git_object_id(
            repo_root,
            "rev-parse",
            "HEAD",
            fallback=component_identity,
        ),
        "git_tree_sha": git_object_id(
            repo_root,
            "rev-parse",
            "HEAD^{tree}",
            fallback=component_identity,
        ),
        "components": components,
    }
    return {**identity, "source_tuple_sha256": sha256_json(identity)}
