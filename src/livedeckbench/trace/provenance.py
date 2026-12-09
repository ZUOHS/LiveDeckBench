from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from .catalog import detect_source_adapter
from .common import sha256_file, write_json

PROVENANCE_FILENAME = "trace-provenance.json"
_MEDIA_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
_MOJIBAKE_MARKERS = ("\ufffd", "\u00e6\u00b5", "\u00e5\u00ad", "\u00c3", "\u00c2")


def resolve_generation_deck(published_deck: Path, candidates: list[Path]) -> dict[str, Any]:
    if not published_deck.is_file():
        return {"status": "invalid", "reason": "published deck is missing", "matches": []}
    try:
        target = sha256_file(published_deck)
        valid = [path for path in candidates if path.is_file()]
        candidate_hashes = [(path, sha256_file(path)) for path in valid]
    except OSError as error:
        return {"status": "invalid", "reason": f"deck cannot be hashed: {error}", "matches": []}
    matches = [path for path, digest in candidate_hashes if digest == target]
    if len(matches) == 1:
        return {
            "status": "matched",
            "reason": "exactly one generation sample has the published deck SHA",
            "matches": matches,
            "deck_sha256": target,
        }
    if not matches:
        return {
            "status": "unavailable",
            "reason": "no generation sample matches the published deck SHA",
            "matches": [],
            "deck_sha256": target,
        }
    return {
        "status": "ambiguous",
        "reason": "multiple generation samples match the published deck SHA",
        "matches": matches,
        "deck_sha256": target,
    }


def _file_record(path: Path, root: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def _source_files(sample_root: Path) -> list[dict[str, Any]]:
    candidates = (
        "deck.html",
        "events.jsonl",
        "messages.json",
        "meta.json",
        "generation_meta.json",
        "plan.md",
        "_trace/agent/tool_log.json",
        "_trace/agent/messages.json",
        "_trace/generation-font-observation.json",
        "_accept_shots/contact_sheet.png",
        "shots/contact_sheet.png",
    )
    return [
        _file_record(sample_root / relative, sample_root)
        for relative in candidates
        if (sample_root / relative).is_file()
    ]


def _refinement_media(sample_root: Path) -> list[dict[str, Any]]:
    roots = ("_accept_shots", "shots", "_trace/agent/images")
    paths = sorted(
        {
            path
            for relative in roots
            for path in (sample_root / relative).rglob("*")
            if path.is_file() and path.suffix.lower() in _MEDIA_SUFFIXES
        }
    )
    return [_file_record(path, sample_root) for path in paths]


def _read_json(path: Path) -> Mapping[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, Mapping) else {}


def _usage_telemetry(sample_root: Path) -> dict[str, Any]:
    meta = _read_json(sample_root / "generation_meta.json")
    summary = meta.get("usage_summary")
    if isinstance(summary, Mapping):
        return {"status": "recorded", "source": "generation_meta.json", "summary": dict(summary)}
    totals: dict[str, int] = {}
    events_path = sample_root / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("kind") != "model_usage" or not isinstance(row.get("usage"), Mapping):
                continue
            for key, value in row["usage"].items():
                if isinstance(value, int) and not isinstance(value, bool):
                    totals[key] = totals.get(key, 0) + value
    if totals:
        totals["calls"] = sum(
            1
            for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines()
            if '"kind": "model_usage"' in line
        )
        return {"status": "recorded", "source": "events.jsonl", "summary": totals}
    return {"status": "unavailable", "reason": "provider did not emit usage telemetry"}


def _html_integrity(deck: Path) -> dict[str, Any]:
    raw = deck.read_bytes()
    try:
        text = raw.decode("utf-8")
        strict_utf8 = True
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        strict_utf8 = False
    marker_counts = {marker.encode("unicode_escape").decode("ascii"): text.count(marker) for marker in _MOJIBAKE_MARKERS}
    return {
        "strict_utf8": strict_utf8,
        "replacement_character_count": text.count("\ufffd"),
        "mojibake_marker_counts": marker_counts,
        "status": "pass" if strict_utf8 and not any(marker_counts.values()) else "suspect",
    }


def _runtime_identity(manifest_path: Path | None) -> dict[str, Any]:
    if manifest_path is None:
        return {"status": "unavailable", "reason": "generation runtime profile was not bound"}
    manifest = _read_json(manifest_path)
    if not manifest:
        raise ValueError(f"invalid generation runtime profile manifest: {manifest_path}")
    chromium = manifest.get("chromium") if isinstance(manifest.get("chromium"), Mapping) else {}
    fontconfig = manifest.get("fontconfig") if isinstance(manifest.get("fontconfig"), Mapping) else {}
    fonts = manifest.get("fonts") if isinstance(manifest.get("fonts"), Mapping) else {}
    files = fonts.get("files") if isinstance(fonts.get("files"), list) else []
    return {
        "status": "bound",
        "profile_id": manifest.get("profile_id"),
        "profile_name": manifest.get("profile_name"),
        "profile_fingerprint_sha256": manifest.get("profile_fingerprint_sha256"),
        "chromium": {"version": chromium.get("version"), "sha256": chromium.get("sha256")},
        "viewport": manifest.get("viewport"),
        "device_scale_factor": manifest.get("device_scale_factor"),
        "locale": manifest.get("locale"),
        "timezone": manifest.get("timezone"),
        "fontconfig": {
            "sha256": fontconfig.get("sha256"),
            "template_sha256": fontconfig.get("template_sha256"),
        },
        "fonts": [
            {"path": item.get("path"), "sha256": item.get("sha256"), "license": item.get("license")}
            for item in files
            if isinstance(item, Mapping)
        ],
    }


def write_generation_provenance(
    sample_root: Path,
    *,
    case_id: str,
    run_id: str,
    model_id: str,
    generation_root: Path | None = None,
    runtime_profile_manifest: Path | None = None,
) -> Path:

    deck = sample_root / "deck.html"
    if not deck.is_file():
        raise FileNotFoundError(deck)
    adapter = detect_source_adapter(sample_root)
    artifact_path = (
        sample_root.resolve().relative_to(generation_root.resolve()).as_posix()
        if generation_root is not None
        else sample_root.name
    )
    payload = {
        "schema_version": "novapptbench_generation_provenance_v2",
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "case_id": case_id,
        "run_id": run_id,
        "model_id": model_id,
        "sample_id": sample_root.name,
        "generation_artifact_path": artifact_path,
        "source_adapter": adapter,
        "deck_sha256": sha256_file(deck),
        "source_html_integrity": _html_integrity(deck),
        "runtime_profile": _runtime_identity(runtime_profile_manifest),
        "usage_telemetry": _usage_telemetry(sample_root),
        "font_observation": dict(_read_json(sample_root / "_trace" / "generation-font-observation.json"))
        or {"status": "unavailable"},
        "refinement_media": _refinement_media(sample_root),
        "source_files": _source_files(sample_root),
    }
    target = sample_root / PROVENANCE_FILENAME
    write_json(target, payload)
    return target


def record_generation_tree(
    *,
    generation_root: Path,
    case_id: str,
    run_id: str,
    models: Iterable[str],
    runtime_profile_manifest: Path | None = None,
) -> list[Path]:
    execution_root = generation_root.resolve()
    written: list[Path] = []
    for model_id in models:
        samples_root = execution_root / model_id / "samples"
        sample_roots = sorted({path.parent for path in samples_root.glob("*/deck.html")})
        if len(sample_roots) > 1:
            raise ValueError(
                f"multiple generated decks found for {model_id!r}; provenance is ambiguous: "
                + ", ".join(path.name for path in sample_roots)
            )
        if not sample_roots:
            continue
        written.append(
            write_generation_provenance(
                sample_roots[0],
                case_id=case_id,
                run_id=run_id,
                model_id=model_id,
                generation_root=execution_root,
                runtime_profile_manifest=runtime_profile_manifest,
            )
        )
    return written


def load_generation_provenance(sample_root: Path) -> dict[str, Any] | None:
    path = sample_root / PROVENANCE_FILENAME
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    deck = sample_root / "deck.html"
    if not deck.is_file() or payload.get("deck_sha256") != sha256_file(deck):
        raise ValueError(f"stale generation provenance: {path}")
    return payload


def carry_generation_provenance(*, deck_mappings: Iterable[str], staged_run: Path) -> list[Path]:
    copied: list[Path] = []
    for mapping in deck_mappings:
        if "=" not in mapping:
            continue
        model_id, raw_deck = mapping.split("=", 1)
        deck = Path(raw_deck).expanduser().resolve()
        payload = load_generation_provenance(deck.parent)
        if payload is None:
            continue
        if payload.get("deck_sha256") != sha256_file(deck):
            raise ValueError(f"generation provenance does not match evaluation deck: {deck}")
        destination = staged_run / model_id.strip() / "generation-provenance.json"
        write_json(destination, payload)
        copied.append(destination)
    return copied
