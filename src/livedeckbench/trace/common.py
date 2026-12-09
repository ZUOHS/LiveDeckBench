from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
from pathlib import Path
from typing import Any

SCHEMA_GENERATION = "novapptbench_generation_trace_v1"
SCHEMA_EVALUATION = "novapptbench_evaluation_trace_v1"
REDACTION_VERSION = "trace_public_allowlist_v1"

_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{12,}"),
    re.compile(r"(?i)(authorization|api[_-]?key|cookie)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"(?i)https?://[^\s/]*(?:tokenhub|internal|[.]feishu[.]cn)[^\s]*"),
)
_ABS_PATH = re.compile(r"(?<![\w.-])/(?:root|mnt|home|builds|tmp)/[^\s\"'<>]+")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def redact_text(value: Any, *, limit: int = 4000) -> str:
    text = str(value or "")
    text = _ABS_PATH.sub("[source-path]", text)
    for pattern in _SECRET_PATTERNS:
        text = pattern.sub("[redacted]", text)
    if len(text) > limit:
        return text[:limit].rstrip() + "\n... [truncated]"
    return text


def public_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): public_json(item)
            for key, item in value.items()
            if str(key).lower() not in {"system_prompt", "thinking", "signature", "authorization", "cookie"}
        }
    if isinstance(value, list):
        return [public_json(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def asset_record(path: Path, *, ref: str, role: str) -> dict[str, Any]:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return {
        "ref": ref,
        "role": role,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "mime": mime,
    }


def copy_asset(source: Path, destination_root: Path, *, stem: str, role: str) -> dict[str, Any]:
    suffix = source.suffix.lower() or ".bin"
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", stem).strip("-") or "asset"
    target = destination_root / "assets" / f"{safe_stem}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or sha256_file(target) != sha256_file(source):
        shutil.copy2(source, target)
    return asset_record(target, ref=f"assets/{target.name}", role=role)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def assert_public_tree(root: Path) -> None:
    forbidden = (
        "/" + "root/",
        "/mnt" + "/afs/",
        "authorization:",
        "api_key",
        "system_prompt",
    )
    secret_token = re.compile(r"sk-[A-Za-z0-9_-]{12,}", re.I)
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in {
            ".json",
            ".html",
            ".txt",
            ".md",
            ".css",
            ".js",
        }:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        hit = next((token for token in forbidden if token.lower() in text), None)
        if hit or secret_token.search(text):
            label = hit or "secret-token"
            raise ValueError(f"public trace contains forbidden token {label!r}: {path}")
