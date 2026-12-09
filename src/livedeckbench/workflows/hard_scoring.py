from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Mapping

from ..case import CaseSpec
from ..judge.domain import (
    DOMAIN_CALL_ID,
    DOMAIN_ITEMS,
    domain_contract,
    domain_judge_instruction,
    project_domain_evidence,
)
from ..judge.hard_client import CLIENT_VERSION, HardJudgeClient, HardJudgeResponseError
from ..judge.result_schema import (
    DYNAMIC_ROLES,
    ENTRY_ITEMS,
    SCHEMA_VERSION,
    STATIC_ITEMS,
    _aggregate_parent_score,
    hard_judge_instruction,
    validate_hard_judgement,
)
from ..judge.case_contracts import compile_contract_manifest
from ..judge.projection import (
    SCOREABLE,
    project_dynamic_checklist_evidence,
    project_dynamic_rubric_evidence,
    project_static_checklist_evidence,
    project_static_rubric_evidence,
)
from ..scoring.aggregate import SCORE_VERSION, aggregate_hard_case
from ..runtime import BINDING_SCHEMA_VERSION

WORKFLOW_VERSION = (
    "hard_query_scoring_v23_binary_children_strict_parent_"
    "objective_dynamic_evidence_operation_state_grouped_media"
)
RECOVERY_POLICY_VERSION = "v23_clean_independent_retry_no_raw_response_repair"


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_sha256(value: Any) -> str:
    serialized = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _runtime_profile_id(model_dir: Path) -> tuple[str, str]:
    path = model_dir / "evaluation-runtime-profile.json"
    value = _read(path)
    profile_id = str(value.get("profile_id") or "")
    if not profile_id:
        raise ValueError(f"missing profile_id in {path}")
    chromium = value.get("chromium")
    viewport = value.get("viewport")
    fontconfig = value.get("fontconfig")
    binding = value.get("runtime_binding")
    if not all(isinstance(row, Mapping) for row in (chromium, viewport, fontconfig, binding)):
        raise ValueError(f"runtime sidecar is not a bound Playwright receipt: {path}")
    if binding.get("schema_version") != BINDING_SCHEMA_VERSION or binding.get("state") != "bound":
        raise ValueError(f"runtime sidecar has no bound Playwright context: {path}")
    expected_context = {
        "viewport": dict(viewport),
        "device_scale_factor": value.get("device_scale_factor"),
        "locale": value.get("locale"),
        "timezone_id": value.get("timezone"),
    }
    if binding.get("browser_context_options") != expected_context:
        raise ValueError(f"runtime sidecar browser context disagrees with its profile: {path}")
    expected_launch = {
        "headless": True,
        "executable_path": chromium.get("executable"),
    }
    if binding.get("browser_launch_options") != expected_launch:
        raise ValueError(f"runtime sidecar browser launch disagrees with its profile: {path}")
    if binding.get("browser_version") != chromium.get("version"):
        raise ValueError(f"runtime sidecar browser version disagrees with its profile: {path}")
    bound_fontconfig = binding.get("fontconfig")
    if not isinstance(bound_fontconfig, Mapping) or bound_fontconfig.get("sha256") != fontconfig.get("sha256"):
        raise ValueError(f"runtime sidecar fontconfig disagrees with its profile: {path}")
    expected_media = {
        "DYNAMIC_EVAL_TEMPORAL_VIDEO_FPS": 6,
        "DYNAMIC_EVAL_INTERACTION_VIDEO_FPS": 6,
        "DYNAMIC_EVAL_GEMINI_VIDEO_FPS": 6,
    }
    if binding.get("runtime_environment") != expected_media:
        raise ValueError(f"runtime sidecar media settings are not the formal 6 FPS profile: {path}")
    return profile_id, _sha256(path)


def _projection_media(root: Path, projection: Mapping[str, Any]) -> list[tuple[str, Path]]:
    media: list[tuple[str, Path]] = []
    for index, item in enumerate(projection.get("media") or []):
        if not isinstance(item, Mapping):
            raise ValueError("projection media rows must be objects")
        relative = str(item.get("path") or "")
        path = (root / relative).resolve()
        path.relative_to(root.resolve())
        kind = str(item.get("kind") or item.get("media_type") or path.suffix.lstrip(".") or "media")
        label = str(item.get("label") or f"{kind}-{index + 1}")
        media.append((label, path))
    return media


def _probe_file_snapshot(model_dir: Path) -> list[dict[str, str]]:
    return [
        {
            "path": str(path.relative_to(model_dir)),
            "sha256": _sha256(path),
        }
        for path in sorted((model_dir / "probes").glob("*.json"))
    ]


def _referenced_raw_media_snapshot(
    model_dir: Path,
    probe_files: list[dict[str, str]],
) -> list[dict[str, str]]:
    referenced: set[Path] = set()

    def visit(value: Any, field: str = "") -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                visit(child, str(key))
            return
        if isinstance(value, list):
            for child in value:
                visit(child, field)
            return
        if field not in {"file", "path", "ref", "screenshot"} or not isinstance(value, str):
            return
        raw = value.strip()
        if not raw:
            return
        source = Path(raw)
        if source.is_absolute():
            candidate = source.resolve()
        elif len(source.parts) == 1:
            candidate = (model_dir / "screenshots" / source).resolve()
        else:
            candidate = (model_dir / source).resolve()
        try:
            candidate.relative_to(model_dir)
        except ValueError:
            return
        if candidate.is_file():
            referenced.add(candidate)

    for row in probe_files:
        probe_path = model_dir / row["path"]
        visit(json.loads(probe_path.read_text(encoding="utf-8")))
    return [
        {
            "path": str(path.relative_to(model_dir)),
            "sha256": _sha256(path),
        }
        for path in sorted(referenced)
    ]


def _raw_artifact_snapshot(model_dir: Path) -> dict[str, Any]:
    root = model_dir.resolve()
    probe_files = _probe_file_snapshot(root)
    deck_path = root / "deck.html"
    return {
        "artifact_root": str(root),
        "deck_sha256": _sha256(deck_path) if deck_path.is_file() else None,
        "probe_files": probe_files,
        "referenced_media": _referenced_raw_media_snapshot(root, probe_files),
    }


def _artifact_scoring_input_sha256(
    *,
    case_root: Path,
    model_dir: Path,
    plan: Mapping[str, Any],
    manifest: Mapping[str, Any],
    runtime_sha256: str,
    selection: Mapping[str, Any] | None = None,
    raw_artifact: Mapping[str, Any] | None = None,
    deck_domain_contract: Mapping[str, Any] | None = None,
) -> str:
    selected = selection or _read(case_root / "requirements.json")
    raw_snapshot = raw_artifact or _raw_artifact_snapshot(model_dir)
    return _json_sha256(
        {
            "workflow_version": WORKFLOW_VERSION,
            "judge_client_version": CLIENT_VERSION,
            "judge_schema_version": SCHEMA_VERSION,
            "score_version": SCORE_VERSION,
            "case_selection_sha256": _json_sha256(selected),
            "hard_plan_sha256": _json_sha256(plan),
            "compiled_contract_manifest": manifest,
            "plan": plan,
            "runtime_sha256": runtime_sha256,
            "raw_artifact": raw_snapshot,
            "deck_domain_contract": dict(deck_domain_contract or {}),
        }
    )


def _preserve_invalid_checkpoint(output_dir: Path) -> None:
    score_path = output_dir / "score.json"
    if not score_path.is_file():
        return
    score = _read(score_path)
    if score.get("state") != "evaluator_invalid":
        return
    archive = output_dir / "retry-history" / _sha256(score_path)
    archive.mkdir(parents=True, exist_ok=True)
    for name in ("score.json", "execution.json"):
        source = output_dir / name
        target = archive / name
        if source.is_file() and not target.exists():
            shutil.copy2(source, target)
    for row in score.get("invalid_calls") or []:
        if not isinstance(row, Mapping):
            continue
        call_id = str(row.get("call_id") or "").strip()
        if not call_id:
            continue
        source = output_dir / "calls" / f"{call_id}.json"
        target = archive / "calls" / f"{call_id}.json"
        if source.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(source, target)
            source.unlink()


def _machine_observations(evidence: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    diagnostic_terms = (
        "changed",
        "change",
        "delta",
        "observed",
        "delivered",
        "transform",
        "motion",
        "pixel",
        "action",
        "event",
    )

    def walk(value: Any, path: str) -> None:
        if len(rows) >= 80:
            return
        if isinstance(value, Mapping):
            for key, child in value.items():
                walk(child, f"{path}.{key}" if path else str(key))
            return
        if isinstance(value, list):
            for index, child in enumerate(value[:24]):
                walk(child, f"{path}[{index}]")
            return
        key = path.rsplit(".", 1)[-1].lower()
        if any(term in key for term in diagnostic_terms) and value not in (
            None,
            False,
            "",
            0,
            0.0,
        ):
            rows.append({"path": path, "value": value})

    walk(evidence, "")
    return rows


def _content_judge_items(group: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    items = [dict(row) for row in group.get("anchors") or []]
    for row in group.get("constraints") or []:
        constraint_id = str(row.get("constraint_id") or "")
        text = str(row.get("text") or row.get("source_span") or "")
        if not constraint_id or not text:
            continue
        items.append(
            {
                "anchor_id": f"constraint:{constraint_id}",
                "anchor_type": "negative_constraint",
                "criticality": "critical",
                "claim": text,
                "expected_observation": "终态画面不得违反该冻结约束",
                "acceptable_variants": [],
                "source_or_reference": "query_constraint",
                "source_span": str(row.get("source_span") or text),
            }
        )
    return tuple(items)


def _declared_dynamic_judge_evidence(
    evidence: Mapping[str, Any],
    contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:


    english = str((contract or {}).get("language") or "zh") == "en"

    semantic_machine_fields = {
        "accepted_response",
        "responded",
        "in_page_responded",
        "local_responded",
        "response_accepted",
        "checkpoint_state_reached",
        "alternate_checkpoint_state_reached",
        "semantic_state_reached",
        "machine_active_hint",
        "machine_response_hint",
        "machine_state_hint",
        "initial_state_observed",
        "initial_state_semantic_attribution",
        "default_state_satisfied",
        "requires_action_response_evidence",
        "requires_incremental_change",
        "success_threshold_reached",
        "machine_action_threshold_reached",
        "accepted_unit_ids",
        "failed_unit_ids",
        "machine_failed_unit_ids",
        "machine_no_incremental_response_unit_ids",
        "missing_unit_ids",
        "collector_missing_unit_ids",
        "default_state_satisfied_unit_ids",
        "observed_satisfied_unit_ids",
        "redundant_action_recovered_unit_ids",
        "per_response_channel_outcomes",
        "gemini_temporal_pair_observations",
        "evidence_state",
        "evaluator_invalid_reasons",
        "projection_normalizations",
        "coverage_diagnostics",
        "target_identity_verified",
        "target_binding_confidence",
        "terminal_status",
        "binding_status",
        "resolution_status",
        "confidence",
    }

    def objective_copy(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): objective_copy(child)
                for key, child in value.items()
                if str(key) not in semantic_machine_fields
            }
        if isinstance(value, list):
            return [objective_copy(child) for child in value]
        return value

    def allowed_fields(value: Any, fields: tuple[str, ...]) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            return {}
        return {
            field: objective_copy(value[field])
            for field in fields
            if value.get(field) is not None
        }

    raw_judge_media = evidence.get("judge_media")
    raw_temporal_video = evidence.get("temporal_video")
    raw_segments = (
        raw_judge_media.get("segment_map") or []
        if isinstance(raw_judge_media, Mapping)
        else []
    )
    segment_map = [
        allowed_fields(
            row,
            (
                "segment_id",
                "unit_id",
                "unit_label",
                "atom_id",
                "operation_id",
                "episode_id",
                "operation_identity",
                "declared_action",
                "checkpoint_role",
                "action_sample_role",
                "state_ids",
                "diagnostic_role",
                "requested_source_range_s",
                "source_range_s",
                "judge_range_s",
                "boundary_frame_snapped",
            ),
        )
        for row in raw_segments
        if isinstance(row, Mapping)
    ]
    judge_media = allowed_fields(
        raw_judge_media,
        (
            "source",
            "sha256",
            "source_full_capture_sha256",
            "duration_s",
            "fps",
            "keyframe_count",
            "state_frame_source",
            "attachment_label",
        ),
    )
    if segment_map:
        judge_media["segment_map"] = segment_map
    temporal_video = allowed_fields(
        raw_temporal_video,
        (
            "available",
            "width",
            "height",
            "fps",
            "codec",
            "duration_s",
            "sample_count",
            "source_frame_count",
            "origin",
            "sha256",
            "attachment_label",
            "complete_episode",
            "requested_times_s",
            "source_times_s",
            "source_crop",
        ),
    )

    raw_unit_evidence = evidence.get("unit_evidence")
    unit_evidence = (
        objective_copy(raw_unit_evidence)
        if isinstance(raw_unit_evidence, Mapping)
        else None
    )
    if isinstance(unit_evidence, dict):
        declared = [str(value) for value in unit_evidence.get("declared_unit_ids") or []]
        attempted = [str(value) for value in unit_evidence.get("attempted_unit_ids") or []]
        attempted_set = set(attempted)
        unit_evidence["unattempted_unit_ids"] = [
            unit_id for unit_id in declared if unit_id not in attempted_set
        ]
        unit_evidence["interpretation"] = (
            "attempted only means Playwright issued the recorded action; "
            "it does not mean the query-required state or response succeeded"
        )

    raw_state_evidence = evidence.get("state_evidence")
    state_evidence: dict[str, Any] | None = None
    if isinstance(raw_state_evidence, Mapping):
        state_evidence = {
            key: objective_copy(raw_state_evidence.get(key))
            for key in ("schema_version", "contract_id")
            if raw_state_evidence.get(key) is not None
        }
        state_evidence["states"] = [
            {
                key: objective_copy(row.get(key))
                for key in (
                    "state_id",
                    "role",
                    "unit_id",
                    "operation_id",
                    "label",
                    "runtime_valid",
                    "attachment_label",
                    "attachment_sha256",
                )
                if row.get(key) is not None
            }
            for row in raw_state_evidence.get("states") or []
            if isinstance(row, Mapping)
        ]
        for projected, raw in zip(
            state_evidence["states"],
            (
                row
                for row in raw_state_evidence.get("states") or []
                if isinstance(row, Mapping)
            ),
        ):
            labels = raw.get("state_attachment_labels")
            if isinstance(labels, Mapping):
                projected["state_attachment_labels"] = {
                    phase: str(labels[phase])
                    for phase in (
                        "before",
                        "mid",
                        "after",
                        "settled",
                        "toggle_return",
                    )
                    if labels.get(phase)
                }
        state_evidence["interpretation"] = (
            "state labels are query requirements and attachment indexes, not proof that a state was reached"
        )

    action_frames = [
        {
            key: row.get(key)
            for key in (
                "run_index",
                "operation_id",
                "state_id",
                "unit_id",
                "phase",
                "attachment_label",
                "action",
                "declared_target",
                "target",
                "action_delivery_verified",
                "runtime_valid",
                "page_identity",
            )
            if row.get(key) is not None
        }
        for row in evidence.get("action_aligned_frames") or []
        if isinstance(row, Mapping)
    ]
    keyframes = [
        {
            key: row.get(key)
            for key in (
                "attachment_label",
                "checkpoint_roles",
                "requested_time_s",
                "source_time_s",
            )
            if row.get(key) is not None
        }
        for row in evidence.get("keyframes") or []
        if isinstance(row, Mapping)
    ]


    _continuous_move_events = {
        "pointermove",
        "mousemove",
        "touchmove",
        "pointerrawupdate",
        "drag",
        "dragover",
    }

    def _timeline_row_kept(row: Mapping[str, Any]) -> bool:
        phase = str(row.get("phase") or "")
        if phase not in {
            "target_resolution",
            "baseline",
            "action_start",
            "trusted_event",
            "checkpoint_during_drag",
            "action_end",
            "feedback_observation",
            "page_identity",
            "runtime",
            "settled_state",
            "episode_end",
        }:
            return False
        if phase == "trusted_event" and str(
            row.get("event_type") or ""
        ) in _continuous_move_events:
            return False
        return True

    timeline = [
        {
            key: row.get(key)
            for key in (
                "phase",
                "t_rel_s",
                "run_index",
                "operation_id",
                "state_id",
                "unit_id",
                "action",
                "event_type",
                "checkpoint",
                "control_value",
                "target_bbox",
                "hit_test",
                "runtime_errors",
                "runtime_valid",
                "expected_page",
                "matches",
            )
            if row.get(key) is not None
        }
        for row in evidence.get("timeline") or []
        if isinstance(row, Mapping) and _timeline_row_kept(row)
    ]

    unit_rows = (
        [
            row
            for row in raw_unit_evidence.get("per_unit_evidence") or []
            if isinstance(row, Mapping)
        ]
        if isinstance(raw_unit_evidence, Mapping)
        else []
    )
    if not unit_rows:
        unit_rows = [
            row
            for row in evidence.get("per_unit_evidence") or []
            if isinstance(row, Mapping)
        ]
    frozen_contract = contract if isinstance(contract, Mapping) else {}
    frozen_units = [
        row
        for row in frozen_contract.get("declared_units") or []
        if isinstance(row, Mapping)
    ]
    frozen_unit_by_id = {
        str(row.get("unit_id") or row.get("id") or ""): row
        for row in frozen_units
        if str(row.get("unit_id") or row.get("id") or "")
    }
    declared_unit_ids = (
        [
            str(value)
            for value in raw_unit_evidence.get("declared_unit_ids") or []
            if str(value)
        ]
        if isinstance(raw_unit_evidence, Mapping)
        else []
    )
    if not declared_unit_ids:
        declared_unit_ids = [
            str(row.get("unit_id") or row.get("id") or "")
            for row in frozen_units
            if str(row.get("unit_id") or row.get("id") or "")
        ]
    if not declared_unit_ids:
        declared_unit_ids = [
            str(row.get("unit_id") or "")
            for row in unit_rows
            if row.get("unit_id")
        ]

    indexed_units = list(enumerate(unit_rows))
    indexed_units.sort(
        key=lambda pair: (
            int(pair[1].get("ordinal"))
            if isinstance(pair[1].get("ordinal"), int)
            and not isinstance(pair[1].get("ordinal"), bool)
            else pair[0] + 1,
            pair[0],
        )
    )
    operations: list[dict[str, Any]] = []
    used_operation_ids: set[str] = set()
    segment_operation_ids_by_unit: dict[str, list[str]] = {}
    for segment in segment_map:
        unit_id = str(segment.get("unit_id") or "")
        operation_id = str(segment.get("operation_id") or "")
        if (
            unit_id
            and operation_id
            and operation_id not in segment_operation_ids_by_unit.setdefault(unit_id, [])
        ):
            segment_operation_ids_by_unit[unit_id].append(operation_id)
    for source_index, unit in indexed_units:
        unit_id = str(unit.get("unit_id") or "")
        operation_id = str(unit.get("operation_id") or "")
        if not operation_id:
            operation_id = next(
                (
                    candidate
                    for candidate in segment_operation_ids_by_unit.get(unit_id, [])
                    if candidate not in used_operation_ids
                ),
                "",
            )
        if not operation_id:
            operation_id = f"operation-{len(operations) + 1}"
        used_operation_ids.add(operation_id)
        operations.append(
            {
                "operation_id": operation_id,
                "unit_id": unit_id,
                "source_index": source_index,
                "unit": unit,
            }
        )
    for segment in segment_map:
        operation_id = str(segment.get("operation_id") or "")
        if not operation_id or operation_id in used_operation_ids:
            continue
        used_operation_ids.add(operation_id)
        operations.append(
            {
                "operation_id": operation_id,
                "unit_id": str(segment.get("unit_id") or ""),
                "source_index": len(operations),
                "unit": {},
            }
        )
    if not operations:
        for unit_id in declared_unit_ids:
            operations.append(
                {
                    "operation_id": f"operation-{len(operations) + 1}",
                    "unit_id": unit_id,
                    "source_index": len(operations),
                    "unit": frozen_unit_by_id.get(unit_id, {}),
                }
            )
    for index, operation in enumerate(operations, start=1):
        operation["operation_sequence"] = index

    operation_by_id = {
        str(row["operation_id"]): row for row in operations
    }
    operations_by_unit: dict[str, list[dict[str, Any]]] = {}
    for operation in operations:
        operations_by_unit.setdefault(str(operation.get("unit_id") or ""), []).append(
            operation
        )

    frames_by_operation: dict[str, list[dict[str, Any]]] = {
        operation_id: [] for operation_id in operation_by_id
    }
    unassigned_frames: list[dict[str, Any]] = []
    for frame_index, frame in enumerate(action_frames, start=1):
        operation_id = str(frame.get("operation_id") or "")
        association = "operation_id"
        if operation_id not in operation_by_id:
            operation_id = ""
            run_index = frame.get("run_index")
            if (
                isinstance(run_index, int)
                and not isinstance(run_index, bool)
                and 0 < run_index <= len(operations)
            ):
                operation_id = str(operations[run_index - 1]["operation_id"])
                association = "run_index"
        if not operation_id:
            candidates = operations_by_unit.get(str(frame.get("unit_id") or ""), [])
            if len(candidates) == 1:
                operation_id = str(candidates[0]["operation_id"])
                association = "unique_unit_operation"
        projected_frame = {
            **frame,
            "frame_sequence": frame_index,
        }
        if operation_id:
            projected_frame["operation_id"] = operation_id
            projected_frame["operation_association"] = association
            frames_by_operation[operation_id].append(projected_frame)
        else:
            projected_frame["operation_association"] = "unresolved"
            unassigned_frames.append(projected_frame)

    segments_by_operation: dict[str, list[dict[str, Any]]] = {
        operation_id: [] for operation_id in operation_by_id
    }
    unassigned_segments: list[dict[str, Any]] = []
    for segment in segment_map:
        operation_id = str(segment.get("operation_id") or "")
        if operation_id in segments_by_operation:
            segments_by_operation[operation_id].append(segment)
            continue
        candidates = operations_by_unit.get(str(segment.get("unit_id") or ""), [])
        if len(candidates) == 1:
            segments_by_operation[str(candidates[0]["operation_id"])].append(segment)
        else:
            unassigned_segments.append(segment)

    plan = frozen_contract.get("state_evidence_plan")
    plan = plan if isinstance(plan, Mapping) else {}
    raw_plan_states = [
        row for row in plan.get("states") or [] if isinstance(row, Mapping)
    ]
    state_order = [str(value) for value in plan.get("state_order") or [] if str(value)]
    frozen_states: list[dict[str, Any]] = []
    for state_id in state_order:
        frozen_states.extend(
            dict(row)
            for row in raw_plan_states
            if str(row.get("state_id") or "") == state_id
        )
    frozen_states.extend(
        dict(row)
        for row in raw_plan_states
        if str(row.get("state_id") or "") not in state_order
    )
    observed_states = (
        list(state_evidence.get("states") or [])
        if isinstance(state_evidence, Mapping)
        else []
    )
    if not frozen_states:
        frozen_states = [dict(row) for row in observed_states]
    frozen_state_ids = {
        str(row.get("state_id") or "") for row in frozen_states
    }
    frozen_states.extend(
        dict(row)
        for row in observed_states
        if str(row.get("state_id") or "") not in frozen_state_ids
    )

    states: list[dict[str, Any]] = []
    for index, frozen_state in enumerate(frozen_states, start=1):
        state_id = str(frozen_state.get("state_id") or "")
        observed_state = (
            next(
                (
                    row
                    for row in observed_states
                    if str(row.get("state_id") or "") == state_id
                ),
                {},
            )
            if state_id
            else (
                observed_states[index - 1]
                if index <= len(observed_states)
                else {}
            )
        )
        states.append(
            {
                **frozen_state,
                **observed_state,
                "state_id": state_id,
                "state_sequence": index,
                "frozen": any(
                    str(row.get("state_id") or "") == state_id
                    for row in raw_plan_states
                ),
            }
        )

    def operation_ids_for_state(state: Mapping[str, Any]) -> list[str]:
        state_id = str(state.get("state_id") or "")
        explicit = [
            str(segment.get("operation_id") or "")
            for segment in segment_map
            if state_id and state_id in [str(value) for value in segment.get("state_ids") or []]
            and str(segment.get("operation_id") or "") in operation_by_id
        ]
        direct = str(state.get("operation_id") or "")
        if direct in operation_by_id:
            explicit.append(direct)
        ordered_explicit = [
            operation_id
            for operation_id in operation_by_id
            if operation_id in explicit
        ]
        if ordered_explicit:
            return ordered_explicit
        unit_id = str(state.get("unit_id") or "")
        candidates = operations_by_unit.get(unit_id, []) if unit_id else []
        if candidates:
            return [str(row["operation_id"]) for row in candidates]
        if len(operations) == 1:
            return [str(operations[0]["operation_id"])]
        return []

    state_operation_pairs: list[tuple[str | None, dict[str, Any] | None]] = []
    paired_operations: set[str] = set()
    for state in states:
        operation_ids = operation_ids_for_state(state)
        if not operation_ids:
            state_operation_pairs.append((None, state))
        for operation_id in operation_ids:
            paired_operations.add(operation_id)
            state_operation_pairs.append((operation_id, state))
    for operation_id in operation_by_id:
        if operation_id not in paired_operations:
            state_operation_pairs.append((operation_id, None))
    state_operation_pairs.sort(
        key=lambda pair: (
            int(operation_by_id[pair[0]]["operation_sequence"])
            if pair[0] in operation_by_id
            else len(operations) + 1,
            int(pair[1].get("state_sequence") or 0) if pair[1] else 0,
        )
    )

    phase_order = {
        "before": 0,
        "baseline": 0,
        "mid": 1,
        "action": 1,
        "after": 2,
        "toggle_return": 2,
        "settled": 3,
        "declared_state": 4,
    }

    def video_interval(segments: list[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {
            "attachment_label": str(temporal_video.get("attachment_label") or "video-1")
        }
        for field in ("judge_range_s", "source_range_s"):
            ranges = [
                row.get(field)
                for row in segments
                if isinstance(row.get(field), list) and len(row[field]) == 2
            ]
            if ranges:
                result[field] = [
                    min(float(value[0]) for value in ranges),
                    max(float(value[1]) for value in ranges),
                ]
        return result

    state_groups: list[dict[str, Any]] = []
    for group_index, (operation_id, state) in enumerate(
        state_operation_pairs, start=1
    ):
        operation = operation_by_id.get(str(operation_id or ""), {})
        unit = operation.get("unit") if isinstance(operation.get("unit"), Mapping) else {}
        unit_id = str(operation.get("unit_id") or (state or {}).get("unit_id") or "")
        frozen_unit = frozen_unit_by_id.get(unit_id, {})
        state_id = str((state or {}).get("state_id") or "")
        operation_frames = [
            dict(row) for row in frames_by_operation.get(str(operation_id or ""), [])
        ]
        frame_rows: list[dict[str, Any]] = operation_frames
        existing_frame_keys = {
            (str(row.get("phase") or ""), str(row.get("attachment_label") or ""))
            for row in frame_rows
        }
        existing_frame_labels = {
            str(row.get("attachment_label") or "")
            for row in frame_rows
            if row.get("attachment_label")
        }
        state_labels = (state or {}).get("state_attachment_labels")
        if isinstance(state_labels, Mapping):
            for phase, label in state_labels.items():
                key = (str(phase), str(label))
                if (
                    label
                    and key not in existing_frame_keys
                    and str(label) not in existing_frame_labels
                ):
                    frame_rows.append(
                        {
                            "phase": str(phase),
                            "attachment_label": str(label),
                            "state_id": state_id,
                            "source": "frozen_state_attachment",
                        }
                    )
                    existing_frame_keys.add(key)
                    existing_frame_labels.add(str(label))
        state_attachment = str((state or {}).get("attachment_label") or "")
        state_phase = str((state or {}).get("role") or "declared_state")
        state_key = (state_phase, state_attachment)
        if (
            state_attachment
            and state_key not in existing_frame_keys
            and state_attachment not in existing_frame_labels
        ):
            frame_rows.append(
                {
                    "phase": state_phase,
                    "attachment_label": state_attachment,
                    "state_id": state_id,
                    "attachment_sha256": (state or {}).get("attachment_sha256"),
                    "source": "frozen_state_attachment",
                }
            )
        frame_rows.sort(
            key=lambda row: (
                phase_order.get(str(row.get("phase") or ""), 99),
                int(row.get("frame_sequence") or 0),
                str(row.get("attachment_label") or ""),
            )
        )
        operation_segments = [
            dict(row)
            for row in segments_by_operation.get(str(operation_id or ""), [])
        ]
        operation_timeline = [
            row
            for row in timeline
            if (
                str(row.get("operation_id") or "") == str(operation_id or "")
                and operation_id is not None
            )
            or (
                not row.get("operation_id")
                and len(operations_by_unit.get(str(row.get("unit_id") or ""), [])) == 1
                and str(row.get("unit_id") or "") == unit_id
            )
        ]
        state_groups.append(
            {
                "sequence": group_index,
                "operation_sequence": operation.get("operation_sequence"),
                "state_sequence": (state or {}).get("state_sequence"),
                "operation_id": operation_id,
                "state_id": state_id or None,
                "unit_id": unit_id or None,
                "query_required_state": {
                    **allowed_fields(
                        frozen_unit,
                        (
                            "unit_id",
                            "unit_kind",
                            "label",
                            "ordinal",
                            "trigger",
                            "expected_response_channels",
                        ),
                    ),
                    **allowed_fields(
                        state,
                        ("state_id", "role", "required", "unit_id", "label"),
                    ),
                    **allowed_fields(
                        unit,
                        (
                            "declared_label",
                            "operation_source_target",
                            "operation_destination_target",
                            "operation_checkpoint",
                        ),
                    ),
                },
                "browser_action": allowed_fields(
                    unit,
                    (
                        "attempted",
                        "operation_id",
                        "operation_identity",
                        "operation_strategy_id",
                        "episode_ids",
                        "actual_target",
                        "target_bbox",
                        "time_range_ms",
                        "runtime_valid",
                    ),
                ),
                "video_interval": video_interval(operation_segments),
                "video_segments": operation_segments,
                "full_page_frames": frame_rows,
                "action_timeline": operation_timeline,
                "judge_task": (
                    "Judge only this frozen operation/state group. Inspect the video-1 interval in "
                    "video_interval and video_segments, then every full-page frame in "
                    "before→mid→after/settled order. Do not substitute evidence from another group."
                    if english
                    else "只判断本组冻结 operation/state。先看 video_interval 与 video_segments 标出的"
                    " video-1 区间，再按本组 full_page_frames 的 before→mid→after/settled 顺序检查；"
                    "同 phase 的多张图全部保留且都要查看，不得用其他 operation/state 代替。"
                ),
            }
        )
    result = {
        key: evidence.get(key)
        for key in (
            "schema_version",
            "evidence_type",
            "role",
            "page",
            "strategy_id",
            "declared_action",
            "process_contract_type",
        )
        if evidence.get(key) is not None
    }
    if judge_media:
        result["judge_media"] = judge_media
    if temporal_video:
        result["temporal_video"] = temporal_video
    window = allowed_fields(
        evidence.get("window"),
        ("baseline_s", "feedback_s", "duration_s", "maximum_s"),
    )
    if window:
        result["window"] = window
    target_binding = allowed_fields(
        evidence.get("target_binding"),
        ("mode", "binding_mode", "carrier_type", "target_labels", "spatial_hint", "selector", "bbox"),
    )
    if target_binding:
        result["target_binding_context"] = target_binding
    target_resolution = evidence.get("target_resolution")
    if isinstance(target_resolution, Mapping):
        locator = allowed_fields(
            target_resolution,
            ("strategy_id", "contract_location", "candidate_count"),
        )
        chosen = allowed_fields(
            target_resolution.get("chosen_target"),
            (
                "type", "tag", "input_type", "role", "text", "name", "context",
                "listener_types", "eval_id", "bbox", "cursor", "hit_test",
                "covered_by", "semantic_root_bbox",
            ),
        )
        if chosen:
            locator["chosen_target"] = chosen
        if locator:
            result["target_locator_observation"] = locator
    trigger_observation = allowed_fields(
        evidence.get("trigger_observation"),
        ("mode", "declared_action", "observed_action"),
    )
    if trigger_observation:
        result["browser_trigger_record"] = trigger_observation
    if unit_evidence is not None:
        result["operation_coverage"] = {
            key: unit_evidence.get(key)
            for key in (
                "schema_version",
                "declared_unit_ids",
                "attempted_unit_ids",
                "unattempted_unit_ids",
                "interpretation",
            )
            if unit_evidence.get(key) is not None
        }
    if state_evidence is not None:
        result["visual_state_attachments"] = state_evidence
    result["media_chronology"] = {
        "primary_video": {
            "attachment_label": str(
                temporal_video.get("attachment_label") or "video-1"
            ),
            "meaning": (
                "Full-page before-action-after evidence aligned to the declared operation"
                if english
                else "按声明操作裁出的完整页面 before-action-after 时间证据"
            ),
        },
        "video_keyframes": keyframes,
        "state_groups": state_groups,
        "reading_order": (
            "Judge groups in operation_sequence, state_sequence, and sequence order. For each group, "
            "inspect its objective video-1 interval and every full-page before→mid→after/settled image. "
            "The action record proves only what the browser did; use that group's media to judge state and feedback."
            if english
            else "严格按 operation_sequence、state_sequence 和 sequence 逐组判断；每组先看 video-1"
            " 标出的客观时间段，再按 full_page_frames 的 before→mid→after/settled 顺序查看全部"
            "整页图片。动作记录只证明浏览器做了什么；状态是否到达、反馈是否正确必须由该组媒体判断。"
        ),
    }
    if unassigned_frames or unassigned_segments:
        result["media_chronology"]["unassigned_objective_media"] = {
            "full_page_frames": unassigned_frames,
            "video_segments": unassigned_segments,
            "meaning": (
                "These objective media have no unique frozen operation/state binding. Use them only as "
                "supplementary context, never as a substitute for a declared state's grouped evidence."
                if english
                else "这些客观媒体没有唯一的冻结 operation/state 关联，只作补充观察，"
                "不得替代任一声明状态的成组证据。"
            ),
        }
    if timeline:
        result["action_timeline"] = timeline
    return result


def _declared_dynamic_projection_media(
    model_dir: Path,
    projection: Mapping[str, Any],
    contract: Mapping[str, Any] | None = None,
) -> list[tuple[str, Path]]:


    media = _projection_media(model_dir, projection)
    evidence = projection.get("evidence")
    if not isinstance(evidence, Mapping) or str(evidence.get("role") or "") != "interaction":
        return media
    grouped = _declared_dynamic_judge_evidence(evidence, contract)
    state_groups = (grouped.get("media_chronology") or {}).get("state_groups") or []
    by_label = {label: (label, path) for label, path in media}
    ordered_labels: list[str] = []
    for group in state_groups:
        if not isinstance(group, Mapping):
            continue
        frames = group.get("full_page_frames")
        if not isinstance(frames, list):
            continue
        for frame in frames:
            if not isinstance(frame, Mapping):
                continue
            label = str(frame.get("attachment_label") or "")
            if label and label in by_label and label not in ordered_labels:
                ordered_labels.append(label)
    videos = [
        row for row in media if row[1].suffix.lower() in {".mp4", ".webm", ".mov"}
    ]
    ordered = [by_label[label] for label in ordered_labels]
    used = {label for label, _ in videos + ordered}
    return videos + ordered + [row for row in media if row[0] not in used]


def _target_attention(evidence: Mapping[str, Any]) -> dict[str, Any] | None:
    binding = evidence.get("target_binding")
    if not isinstance(binding, Mapping):
        return None
    labels = [
        str(value).strip()
        for value in binding.get("target_labels") or []
        if str(value).strip()
    ]
    bbox = binding.get("bbox")
    if not labels and not isinstance(bbox, list):
        return None
    summary: dict[str, Any] = {
        "declared_target_labels": labels,
        "binding_mode": binding.get("binding_mode"),
        "carrier_type": binding.get("carrier_type"),
        "full_page_bbox_xywh": bbox,
        "selector": binding.get("selector"),
        "instruction": (
            "在完整 1280×720 页面视频中先定位该声明载体，再沿时间观察其位移、透明度、"
            "脉冲或形态变化。bbox 只是整页搜索范围，不能单独证明目标存在或在动；"
            "评分必须来自完整页面视频中可见且可归因到点名载体的变化。"
        ),
    }
    return summary


def _judge_contract(axis: str, contract: Mapping[str, Any]) -> dict[str, Any]:
    fields = {
        "content_anchors": (
            "language",
            "group_id",
            "page",
            "axis",
            "template_id",
            "strategy_id",
            "source_spans",
            "anchors",
            "constraints",
        ),
        "declared_dynamic": (
            "language",
            "group_id",
            "origin_contract_id",
            "contract_role",
            "page",
            "axis",
            "template_id",
            "strategy_id",
            "source_span",
            "target",
            "carrier_scope",
            "semantic_variable",
            "trigger",
            "unit_quantifier",
            "minimum_successes",
            "declared_units",
            "required_states",
            "required_response_channels",
            "declared_channels",
            "required_relations",
            "closure_catalog",
            "completion_condition",
            "semantic_purpose",
            "judge_roles",
        ),
        "fixed_static": ("language", "group_id", "page", "applicability", "children"),
        "fixed_entry": ("language", "group_id", "page", "applicability", "children"),
        "deck_domain": (
            "contract_version",
            "group_id",
            "label",
            "language",
            "query",
            "frozen_domain",
            "taxonomy_card",
            "children",
            "ownership_exclusions",
        ),
    }.get(axis)
    if fields is None:
        raise ValueError(f"unsupported judge contract axis: {axis}")
    return {key: contract[key] for key in fields if contract.get(key) is not None}


def _prompt(axis: str, contract: Mapping[str, Any], evidence: Mapping[str, Any]) -> str:
    english = str(contract.get("language") or "zh") == "en"
    safe_contract = _judge_contract(axis, contract)
    judge_evidence = (
        _declared_dynamic_judge_evidence(evidence, contract)
        if axis == "declared_dynamic"
        else dict(evidence)
    )
    prompt = (
        domain_judge_instruction(contract)
        if axis == "deck_domain"
        else hard_judge_instruction(axis, str(contract.get("language") or "zh"))
    )
    if axis == "deck_domain":
        prompt = prompt.replace(
            "如果任何页面截图缺失、页码不一致或不属于当前演示，返回 evaluator_invalid，不要把评测器问题记成模型 0 分。",
            "只有已经到达目标页但截图损坏、页码证据自相矛盾或媒体属于其他演示时，才返回 evaluator_invalid。若标准浏览器翻页无法到达目标页且 page_identity.matches=false，这是作品缺页，应作为负面证据正常评分，不能返回 evaluator_invalid。",
        ).replace(
            "If any page screenshot is missing, has a mismatched page identity, or does not belong to the current deck, return evaluator_invalid instead of assigning a model score of 0.",
            "Return evaluator_invalid only when a reached target page has corrupt media, contradictory page identity evidence, or media from another deck. If standard browser navigation cannot reach a requested page and page_identity.matches=false, that is a missing-page failure of the submission and must be scored as negative evidence, not evaluator_invalid.",
        )
    evidence_type = str(judge_evidence.get("evidence_type") or "")
    if evidence_type == "degraded_page_no_evidence":
        prompt += (
            "\n\nThis requested page has no surviving evidence after incomplete capture. "
            "This does not prove model omission. Apply the explicit incomplete-evidence "
            "scoring policy: return status=valid, retain every required binary item and "
            "assign score=0 because no evidence supports credit; do not return evaluator_invalid."
            if english else
            "\n\n采证中断后，该目标页没有任何留存证据；这不等于已证明模型缺页。"
            "按不完整证据评分规则，保留全部要求的二值小项，因无证据支持得分而全部记 0，"
            "返回 status=valid，不得仅因这项已标明的采证缺失返回 evaluator_invalid。"
        )
    if axis == "deck_domain" and any(
        isinstance(page, Mapping) and page.get("capture_source") == "degraded_capture_missing_page"
        for page in judge_evidence.get("pages") or []
    ):
        prompt += (
            "\n\nSome requested pages have no retained evidence after incomplete capture; "
            "this does not establish model omission. Judge from all available pages, award "
            "no credit for unsupported claims, retain the full rubric, and return status=valid. "
            "If no page evidence exists, all required binary items receive score=0."
            if english else
            "\n\n部分目标页因采证中断没有留存证据，不能据此断言模型缺页。"
            "请基于所有可用页面据实评分，未被证据支持的内容不得分，保留完整量表并返回 status=valid；"
            "若完全没有页面证据，全部要求的二值小项记 0。"
        )
    if evidence_type in {"confirmed_page_absence", "confirmed_page_unreachable"}:
        if english:
            prompt += (
                "\n\nPlaywright has objectively confirmed that the delivered work does not provide "
                "the requested page through standard browser navigation. This is scoreable negative "
                "submission evidence, not an evaluator failure. Return status=valid and all required "
                "binary items for this axis with score 0; do not return evaluator_invalid because the "
                "target-page screenshot or video is unavailable."
            )
        else:
            prompt += (
                "\n\nPlaywright 已客观确认交付物无法通过标准浏览器翻页提供目标页。"
                "这是可评分的作品失败，不是评测器缺证据。必须返回 status=valid，"
                "并完整返回本轴要求的全部二值小项且 score=0；不得因为没有目标页截图或视频"
                "而返回 evaluator_invalid。"
            )
    if axis == "deck_domain" and any(
        isinstance(page, Mapping)
        and isinstance(page.get("page_identity"), Mapping)
        and page["page_identity"].get("matches") is False
        for page in judge_evidence.get("pages") or []
    ):
        prompt += (
            "\n\nSome requested pages could not be reached through standard browser navigation. "
            "Their page_identity.matches=false entries are objective negative evidence about the "
            "delivered deck, not evaluator failures. Judge the three domain items from all available "
            "pages plus these missing-page facts and return status=valid; do not return evaluator_invalid "
            "solely because a requested page is unreachable."
            if english
            else "\n\n部分目标页无法通过标准浏览器翻页到达。page_identity.matches=false 是"
            "交付物的客观负面证据，不是评测器故障。请结合其余页面和这些缺页事实判断三个 Domain "
            "小项并返回 status=valid；不得仅因目标页不可达而返回 evaluator_invalid。"
        )
    if axis == "declared_dynamic":
        attention = _target_attention(evidence)
        if attention is not None:
            if english:
                attention["instruction"] = (
                    "Locate the declared carrier in the full 1280×720 page video, then inspect its "
                    "position, opacity, pulse, or shape over time. A bbox is only a search region and "
                    "does not by itself prove that the target exists or moves."
                )
            prompt += (
                (
                    "\n\nFull-page video viewing guide (not extra evidence and not a verdict):\n"
                    if english
                    else "\n\n本合同的整页视频观察指引（不是额外证据，也不直接决定分数）：\n"
                )
                + json.dumps(attention, ensure_ascii=False, indent=2)
            )
    prompt += (
        ("\n\nFrozen contract:\n" if english else "\n\n冻结合同：\n")
        + json.dumps(safe_contract, ensure_ascii=False, indent=2)
        + ("\n\nStructured evidence summary:\n" if english else "\n\n结构化采证摘要：\n")
        + json.dumps(judge_evidence, ensure_ascii=False, indent=2)
    )
    if axis not in {"declared_dynamic", "deck_domain"}:
        prompt += (
            (
                "\n\nGeneric machine-observed changes (diagnostic only; they cannot override the frozen declared_channels):\n"
                if english
                else "\n\n机器观察到的通用变化（仅诊断，不能覆盖冻结合同的 declared_channels）：\n"
            )
            + json.dumps(_machine_observations(evidence), ensure_ascii=False, indent=2)
        )
    return prompt


def _temporal_pair_observations(
    client: HardJudgeClient,
    *,
    model_dir: Path,
    projection: Mapping[str, Any],
) -> list[dict[str, Any]]:
    evidence = projection.get("evidence")
    if not isinstance(evidence, Mapping):
        return []
    frames = [
        row
        for row in evidence.get("action_aligned_frames") or []
        if isinstance(row, Mapping)
    ]
    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    for row in frames:
        unit_id = str(row.get("unit_id") or "")
        phase = str(row.get("phase") or "")
        if unit_id and phase in {"before", "after", "toggle_return"}:
            grouped.setdefault(unit_id, {})[phase] = row
    media_by_label = dict(_projection_media(model_dir, projection))
    target_binding = evidence.get("target_binding")
    target_bbox = (
        target_binding.get("bbox")
        if isinstance(target_binding, Mapping)
        and isinstance(target_binding.get("bbox"), list)
        else None
    )
    observations: list[dict[str, Any]] = []
    for unit_id, phases in grouped.items():
        before = phases.get("before")
        after = phases.get("after") or phases.get("toggle_return")
        if not before or not after:
            continue
        before_label = str(before.get("attachment_label") or "")
        after_label = str(after.get("attachment_label") or "")
        if before_label not in media_by_label or after_label not in media_by_label:
            continue
        if before_label == after_label:
            continue
        record = client.observe_temporal_pair(
            unit_id=unit_id,
            declared_target=str(after.get("declared_target") or before.get("declared_target") or ""),
            before_label=before_label,
            before_path=media_by_label[before_label],
            after_label=after_label,
            after_path=media_by_label[after_label],
            target_bbox=target_bbox,
        )
        observations.append(
            {
                "unit_id": unit_id,
                "before_attachment": before_label,
                "after_attachment": after_label,
                "verdict": dict(record["verdict"]),
                "record": record,
            }
        )
    if str(evidence.get("role") or "") == "sustained":
        target_diagnostic = evidence.get("target_media_diagnostic")
        full_keyframes = [
            row
            for row in evidence.get("keyframes") or []
            if isinstance(row, Mapping)
        ]
        if isinstance(target_diagnostic, Mapping):
            pair = target_diagnostic.get("strongest_adjacent_pair")
            if isinstance(pair, Mapping):
                full_by_time = {
                    round(float(row.get("requested_time_s") or 0.0), 4): row
                    for row in full_keyframes
                }
                before_time = pair.get("before_time_s")
                after_time = pair.get("after_time_s")
                before = (
                    full_by_time.get(round(float(before_time), 4))
                    if before_time is not None
                    else None
                )
                after = (
                    full_by_time.get(round(float(after_time), 4))
                    if after_time is not None
                    else None
                )
                before_label = str((before or {}).get("attachment_label") or "")
                after_label = str((after or {}).get("attachment_label") or "")
                if (
                    before_label
                    and after_label
                    and before_label != after_label
                    and before_label in media_by_label
                    and after_label in media_by_label
                ):
                    units = [
                        row
                        for row in (
                            (evidence.get("unit_evidence") or {}).get(
                                "per_unit_evidence"
                            )
                            or []
                        )
                        if isinstance(row, Mapping)
                    ]
                    unit = units[0] if units else {}
                    record = client.observe_temporal_pair(
                        unit_id=str(unit.get("unit_id") or "sustained"),
                        declared_target=str(
                            unit.get("label")
                            or "声明的持续动画目标"
                        ),
                        before_label=before_label,
                        before_path=media_by_label[before_label],
                        after_label=after_label,
                        after_path=media_by_label[after_label],
                        target_bbox=target_bbox,
                    )
                    observations.append(
                        {
                            "unit_id": str(unit.get("unit_id") or "sustained"),
                            "before_attachment": before_label,
                            "after_attachment": after_label,
                            "selection": "target_region_strongest_pair_mapped_to_full_page_frames",
                            "verdict": dict(record["verdict"]),
                            "record": record,
                        }
                    )
        if not observations and len(full_keyframes) >= 3:
            units = [
                row
                for row in (
                    (evidence.get("unit_evidence") or {}).get("per_unit_evidence")
                    or []
                )
                if isinstance(row, Mapping)
            ]
            unit = units[0] if units else {}
            candidate_pairs = [
                (full_keyframes[0], full_keyframes[len(full_keyframes) // 2]),
                (full_keyframes[1], full_keyframes[-2]),
            ]
            seen_labels: set[tuple[str, str]] = set()
            for before, after in candidate_pairs:
                before_label = str(before.get("attachment_label") or "")
                after_label = str(after.get("attachment_label") or "")
                labels = (before_label, after_label)
                if (
                    not before_label
                    or not after_label
                    or before_label == after_label
                    or labels in seen_labels
                    or before_label not in media_by_label
                    or after_label not in media_by_label
                ):
                    continue
                seen_labels.add(labels)
                record = client.observe_temporal_pair(
                    unit_id=str(unit.get("unit_id") or "sustained"),
                    declared_target=str(unit.get("label") or "声明的持续动画目标"),
                    before_label=before_label,
                    before_path=media_by_label[before_label],
                    after_label=after_label,
                    after_path=media_by_label[after_label],
                    target_bbox=target_bbox,
                )
                observations.append(
                    {
                        "unit_id": str(unit.get("unit_id") or "sustained"),
                        "before_attachment": before_label,
                        "after_attachment": after_label,
                        "selection": "full_page_sustained_keyframe_crosscheck",
                        "verdict": dict(record["verdict"]),
                        "record": record,
                    }
                )
    return observations


def _declared_dynamic_consistency_review_reasons(
    record: Mapping[str, Any],
    evidence: Mapping[str, Any],
    temporal_observations: list[Mapping[str, Any]],
) -> list[str]:


    validated = record.get("validated") or {}
    item_scores = validated.get("item_scores") or {}
    parent_score = validated.get("parent_score")
    reasons: list[str] = []
    pair_changed = any(
        (row.get("verdict") or {}).get("changed") is True
        for row in temporal_observations
    )
    pair_target_missing = any(
        str((row.get("verdict") or {}).get("target_identifiable") or "").lower()
        not in {"yes", "true"}
        for row in temporal_observations
    )
    if pair_changed and any(
        float(item_scores.get(item_id, 1.0)) == 0.0
        for item_id in (
            "target_state",
            "semantic_response",
            "completeness_and_synchronization",
        )
    ):
        reasons.append("independent_temporal_pair_changed_but_initial_verdict_denied_motion")

    binding = evidence.get("target_binding") or {}
    attribution_uncertain = bool(
        binding.get("attribution_requires_visual_judge")
        or str(binding.get("binding_mode") or "")
        == "multimodal_full_page_attribution"
    )
    if (
        attribution_uncertain
        and parent_score is not None
        and float(parent_score) > 0.0
    ):
        reasons.append("initial_positive_requires_named_carrier_attribution_review")
    if (
        pair_target_missing
        and parent_score is not None
        and float(parent_score) > 0.0
    ):
        reasons.append("initial_positive_conflicts_with_unidentified_temporal_carrier")
    if (
        evidence.get("collection_complete") is False
        or evidence.get("coverage_complete") is False
    ) and str(validated.get("status") or "") == "valid":
        reasons.append("numeric_verdict_returned_from_incomplete_evidence_coverage")
    return reasons


def _declared_dynamic_consistency_review_prompt(
    *,
    base_prompt: str,
    initial_record: Mapping[str, Any],
    reasons: list[str],
    temporal_observations: list[Mapping[str, Any]],
) -> str:
    initial_validated = initial_record.get("validated") or {}
    initial_child_verdict = {
        key: initial_validated.get(key)
        for key in ("axis", "status", "item_scores", "reason", "closure_scores")
        if initial_validated.get(key) is not None
    }
    return (
        base_prompt
        + "\n\n证据一致性复核（最终生效）：\n"
        + json.dumps(
            {
                "review_triggers": reasons,
                "initial_child_verdict": initial_child_verdict,
                "independent_temporal_observations": [
                    {
                        "unit_id": row.get("unit_id"),
                        "before_attachment": row.get("before_attachment"),
                        "after_attachment": row.get("after_attachment"),
                        "selection": row.get("selection"),
                        "verdict": row.get("verdict"),
                    }
                    for row in temporal_observations
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n请重新查看同一份完整全页视频和全部同源关键帧。"
        "独立时间帧观察只证明它实际看见的局部变化，不直接证明合同语义；"
        "你必须明确说明该变化是否属于 Query 点名载体。"
        "若点名载体清楚可辨且连续视频显示它在动，不得再称完全静止；"
        "若 Query 没有明确规定最小时长、幅度或循环次数，只要具名载体出现可辨认且语义正确的变化，"
        "不得以变化轻微、短暂、速度快或不够复杂为由判为未实现。"
        "若页面初始状态已经正确呈现某个声明状态，且 Query 没有要求重复触发、重播或切回该状态，"
        "该状态应视为已到达；不能只因再次操作没有产生新增变化而扣分。"
        "同一个 unit 的局部缺口只能按四个角色各自职责归因：动作是否送达归 trigger，已经到达的状态"
        "是否正确归 target，已经出现的反馈含义是否正确归 semantic，全部 unit 是否完成归 completeness。"
        "unit 缺失或未到达但没有出现错误状态/错误含义时，只直接影响 completeness，不得机械复制成多个"
        "没有独立证据的失败。"
        "若正式媒体可读且页码正确，但合同要求的完整循环或多个状态没有在证据中出现，"
        "应按未证明实现对相应小项判 0，不得因此返回 evaluator_invalid。"
        "若只看到通用背景、光点、Canvas 或无法归因的变化，不得把它想象成点名对象。"
        "若 review_triggers 包含 independent_temporal_pair_changed_but_initial_verdict_denied_motion，"
        "最终 reason 必须先明确承认 independent observer 列出的 visible_changes；即使最终仍判"
        "合同未兑现，也只能解释这些变化为何不属于点名载体或为何表达了错误的语义，"
        "不得再写“完全静止”“没有任何变化”或同义结论。"
        "返回完整的新 verdict；该 verdict 将作为最终结果，初判仅保留在审计链中。"
    )


def _apply_sustained_observer_target_state_override(
    *,
    record: dict[str, Any],
    temporal_observations: list[Mapping[str, Any]],
) -> dict[str, Any] | None:


    validated = record.get("validated")
    if not isinstance(validated, Mapping):
        return None
    if str(validated.get("status") or "") != "valid":
        return None
    item_scores = validated.get("item_scores")
    if not isinstance(item_scores, Mapping):
        return None
    if float(item_scores.get("target_state", 1.0)) != 0.0:
        return None

    supporting: list[dict[str, Any]] = []
    for row in temporal_observations:
        verdict = row.get("verdict") if isinstance(row, Mapping) else None
        if not isinstance(verdict, Mapping):
            continue
        if verdict.get("changed") is not True:
            continue
        identifiable = str(verdict.get("target_identifiable") or "").lower()
        if identifiable != "yes":
            continue
        supporting.append(
            {
                "unit_id": row.get("unit_id"),
                "before_attachment": row.get("before_attachment"),
                "after_attachment": row.get("after_attachment"),
                "selection": row.get("selection"),
                "visible_changes": list(verdict.get("visible_changes") or []),
                "observed_carrier": verdict.get("observed_carrier"),
            }
        )
    if not supporting:
        return None

    new_item_scores = dict(item_scores)
    new_item_scores["target_state"] = 1.0
    override = {
        "field": "target_state",
        "reason": (
            "observer_changed_true_with_target_identifiable_yes_"
            "contradicts_zero_target_state"
        ),
        "previous_item_scores": dict(item_scores),
        "supporting_observations": supporting,
    }
    new_parent = _aggregate_parent_score(new_item_scores)
    override["previous_parent_score"] = validated.get("parent_score")
    override["new_parent_score"] = new_parent

    new_validated = dict(validated)
    new_validated["item_scores"] = new_item_scores
    new_validated["parent_score"] = new_parent
    protocol_diag = list(new_validated.get("protocol_diagnostics") or [])
    protocol_diag.append(
        "sustained observer confirmed visible change on identifiable target; "
        "python reconciled target_state from 0 to 1 while leaving "
        "semantic_response and completeness_and_synchronization to Gemini"
    )
    new_validated["protocol_diagnostics"] = protocol_diag
    record["validated"] = new_validated
    return override


def bind_hard_dynamic_group(
    group: Mapping[str, Any],
    compiled_parents: list[Mapping[str, Any]],
) -> Mapping[str, Any] | None:


    expected_page = int(group.get("page") or 0)
    expected_template = str(group.get("template_id") or "")
    expected_strategy = str(group.get("strategy_id") or "")
    expected_source = " ".join(str(group.get("source_span") or "").split())
    expected_origin = str(
        group.get("origin_contract_id") or group.get("group_id") or ""
    ).strip()
    origin_matches = [
        parent
        for parent in compiled_parents
        if expected_origin
        and int(parent.get("page") or 0) == expected_page
        and str(
            parent.get("origin_contract_id")
            or (parent.get("bindings") or {}).get("origin_contract_id")
            or ""
        ).strip()
        == expected_origin
    ]
    if len(origin_matches) == 1:
        parent = dict(origin_matches[0])
        bindings = dict(parent.get("bindings") or {})
        bindings["origin_contract_id"] = expected_origin
        for key in (
            "trigger",
            "target",
            "response",
            "checkpoints",
            "action_params",
            "expectations",
            "evidence_requirements",
            "unit_quantifier",
            "minimum_successes",
            "declared_units",
        ):
            if group.get(key) is not None:
                bindings[key] = group[key]
        contract = dict(parent.get("contract") or {})
        contract_evidence = dict(contract.get("evidence") or {})
        if expected_strategy:
            contract_evidence["strategy_id"] = expected_strategy
            contract["evidence"] = contract_evidence
        if group.get("trigger") is not None:
            contract_trigger = dict(contract.get("trigger") or {})
            contract_trigger["declared"] = group["trigger"]
            contract["trigger"] = contract_trigger
        return {
            **parent,
            "origin_contract_id": expected_origin,
            "template_id": expected_template or parent.get("template_id"),
            "strategy_id": expected_strategy or parent.get("strategy_id"),
            "bindings": bindings,
            "contract": contract,
        }
    if len(origin_matches) > 1:
        return None
    matches = [
        parent
        for parent in compiled_parents
        if int(parent.get("page") or 0) == expected_page
        and str(parent.get("strategy_id") or "") == expected_strategy
        and " ".join(str(parent.get("source_span") or "").split()) == expected_source
    ]
    return matches[0] if len(matches) == 1 else None


def _judge(
    client: HardJudgeClient,
    *,
    model_dir: Path,
    axis: str,
    call_id: str,
    contract: Mapping[str, Any],
    projection: Mapping[str, Any],
    expected_ids: tuple[str, ...],
    output_dir: Path,
    anchors: tuple[Mapping[str, Any], ...] = (),
) -> dict[str, Any]:
    if projection.get("state") != SCOREABLE:
        return {
            "call_id": call_id,
            "axis": axis,
            "status": "evaluator_invalid",
            "invalid_reasons": list(projection.get("invalid_reasons") or []),
            "projection": dict(projection),
        }
    effective_projection = dict(projection)
    call_path = output_dir / "calls" / f"{call_id}.json"
    evidence = dict(effective_projection.get("evidence") or {})
    prompt = _prompt(axis, contract, evidence)
    english = str(contract.get("language") or "zh") == "en"
    if axis == "declared_dynamic" and effective_projection.get("state") == SCOREABLE:
        prompt += (
            "\n\nThe script supplies only objective action records and media, not semantic success verdicts. "
            "Inspect the full-page video first, then each unit's before/mid/after frames. attempted means "
            "only that Playwright issued an action, and a control value is only a browser observation. "
            "Return evaluator_invalid only for corrupt or wrong-page media, cross-deck evidence, or an API/transport "
            "failure. Missing action records, an unlocated target, an incomplete action, a missing response, or an "
            "unobserved required state remain scoreable: return valid and score the corresponding unproven items 0."
            if english
            else "\n\n脚本只提供客观操作记录和媒体，不提供语义成败结论。请先看完整全页视频，再按每个 unit 的"
            "before/mid/after 关键帧判断状态和反馈。attempted 只表示 Playwright 发出了动作，控件值只表示"
            "浏览器记录到的值；两者都不等于已满足 Query。只有媒体损坏、错页、跨 deck 证据或 API/传输"
            "失败时才返回 evaluator_invalid。动作记录缺失、目标未定位、动作未完成、反馈缺失或声明状态"
            "未观察到时仍须返回 status=valid，并将对应未证明小项判 0。"
        )
    call_input_sha256 = _json_sha256(
        {
            "workflow_version": WORKFLOW_VERSION,
            "recovery_policy_version": RECOVERY_POLICY_VERSION,
            "judge_client_version": CLIENT_VERSION,
            "judge_schema_version": SCHEMA_VERSION,
            "axis": axis,
            "contract": contract,
            "projection": effective_projection,
            "prompt": prompt,
            "expected_ids": expected_ids,
            "anchors": anchors,
            "sustained_consistency_review_version": (
                "full_page_temporal_pair_v1"
                if axis == "declared_dynamic"
                and str(evidence.get("role") or "") == "sustained"
                else None
            ),
        }
    )
    if call_path.is_file():
        cached = _read(call_path)
        if cached.get("input_sha256") == call_input_sha256:
            return cached
    closure_catalog = contract.get("closure_catalog") or {}
    expected_unit_ids = tuple(
        str(row.get("id") or "") for row in closure_catalog.get("units") or []
    )
    expected_state_ids = tuple(
        str(row.get("id") or "") for row in closure_catalog.get("states") or []
    )
    expected_channel_ids = tuple(
        str(row.get("id") or "")
        for row in closure_catalog.get("response_channels") or []
    )
    expected_relation_ids = tuple(
        str(row.get("id") or "") for row in closure_catalog.get("relations") or []
    )
    unit_quantifier = str(contract.get("unit_quantifier") or "all")
    minimum_raw = contract.get("minimum_successes")
    minimum_successes = int(minimum_raw) if minimum_raw is not None else None
    last_error: Exception | None = None
    for attempt in range(1, 4):
        attempt_prompt = prompt
        if attempt == 2 and last_error is not None:
            if axis == "deck_domain":
                attempt_prompt += (
                    "\n\nThe previous response did not match the fixed JSON schema. Judge independently again. "
                    "Return only axis, status, reason, and items; give the three items in frozen order with "
                    "0/1 scores, real page labels, and concise reasons."
                    if english
                    else "\n\n上一轮响应不符合固定 JSON schema。请重新独立判断。"
                    "只返回 axis、status、reason、items；"
                    "三个 items 必须按冻结顺序给出 0/1、真实页面标签和简短理由。"
                )
            else:
                attempt_prompt += (
                    "\n\nThe previous response did not match the fixed JSON schema. Judge independently again. "
                    "For status=valid return every frozen item; for status=evaluator_invalid, items and all "
                    "closure results must be empty."
                    if english
                    else "\n\n上一轮响应不符合固定 JSON schema。请重新独立判断。"
                    "若 status=valid，必须完整返回全部冻结 item；"
                    "若 status=evaluator_invalid，items 与所有 closure result 必须为空。"
                )
        elif attempt == 3:
            if axis == "deck_domain":
                attempt_prompt += (
                    "\n\nThis is an independent re-judgement of the same frozen evidence. Re-evaluate the three "
                    "Domain items across all pages and return only axis, status, reason, and items from the "
                    "fixed JSON schema."
                    if english
                    else "\n\n这是同一冻结证据的一次独立重判。按全部页面重新判断三个 Domain 小项。"
                    "只返回固定 JSON schema 中的 axis、status、reason、items。"
                )
            else:
                attempt_prompt += (
                    "\n\nThis is an independent re-judgement of the same frozen evidence. Do not reuse or infer the "
                    "previous response. Recheck every item and closure result. All scored items and closure "
                    "facts must be binary 0/1. Return only the fixed schema's items, evidence, and reasons; "
                    "score strictly from evidence."
                    if english
                    else "\n\n这是同一冻结证据的一次独立重判。不要沿用或猜测此前响应。"
                    "请重新检查每个 item 与 closure result。"
                    "所有正式可见小项及 closure fact 只能使用二值 0/1。"
                    "只返回固定 schema 要求的小项、证据和理由。"
                    "不要为了结构一致抬高子项；按证据如实给分。"
                )
        if (
            axis == "declared_dynamic"
            and attempt > 1
            and effective_projection.get("state") == SCOREABLE
        ):
            attempt_prompt += (
                "\n\nMechanical checks establish only that formal media are readable and belong to the target page. "
                "If the declared action produced no response, the target could not be located, the action was "
                "not completed, or required states were not observed, return valid and score the corresponding "
                "submission items as 0. Return evaluator_invalid only for corrupt or wrong-page media, "
                "cross-deck evidence, or an API/transport failure."
                if english
                else "\n\n机械检查只确认正式媒体可读且属于目标页。若正确目标上的声明动作已完整执行而无响应，"
                "目标未能可靠定位、动作未完成或声明状态未出现，都请返回 status=valid，并对对应的小项判 0。"
                "只有媒体损坏、错页、跨 deck 证据或 API/传输失败时才返回 evaluator_invalid。"
            )
        try:
            record = client.judge(
                axis=axis,
                prompt=attempt_prompt,
                media=(
                    _declared_dynamic_projection_media(
                        model_dir,
                        effective_projection,
                        contract,
                    )
                    if axis == "declared_dynamic"
                    else _projection_media(model_dir, effective_projection)
                ),
                expected_ids=expected_ids,
                content_anchors=anchors,
                expected_unit_ids=expected_unit_ids,
                expected_state_ids=expected_state_ids,
                expected_channel_ids=expected_channel_ids,
                expected_relation_ids=expected_relation_ids,
                expected_unit_quantifier=unit_quantifier,
                expected_minimum_successes=minimum_successes,
            )
            validated_status = str((record.get("validated") or {}).get("status") or "")
            if (
                axis == "declared_dynamic"
                and effective_projection.get("state") == SCOREABLE
                and validated_status == "evaluator_invalid"
            ):
                raise HardJudgeResponseError(
                    "scoreable declared_dynamic call returned evaluator_invalid",
                    record=record,
                )
            initial_record = None
            temporal_observations: list[dict[str, Any]] = []
            review_reasons: list[str] = []
            final_prompt = attempt_prompt
            if (
                axis == "declared_dynamic"
                and str(evidence.get("role") or "") == "sustained"
                and validated_status == "valid"
            ):
                temporal_observations = _temporal_pair_observations(
                    client,
                    model_dir=model_dir,
                    projection=effective_projection,
                )
                review_reasons = _declared_dynamic_consistency_review_reasons(
                    record,
                    evidence,
                    temporal_observations,
                )
                if review_reasons:
                    initial_record = record
                    final_prompt = _declared_dynamic_consistency_review_prompt(
                        base_prompt=attempt_prompt,
                        initial_record=initial_record,
                        reasons=review_reasons,
                        temporal_observations=temporal_observations,
                    )
                    record = client.judge(
                        axis=axis,
                        prompt=final_prompt,
                        media=_declared_dynamic_projection_media(
                            model_dir,
                            effective_projection,
                            contract,
                        ),
                        expected_ids=expected_ids,
                        content_anchors=anchors,
                        expected_unit_ids=expected_unit_ids,
                        expected_state_ids=expected_state_ids,
                        expected_channel_ids=expected_channel_ids,
                        expected_relation_ids=expected_relation_ids,
                        expected_unit_quantifier=unit_quantifier,
                        expected_minimum_successes=minimum_successes,
                    )
                    validated_status = str(
                        (record.get("validated") or {}).get("status") or ""
                    )
                    if validated_status != "valid":
                        raise HardJudgeResponseError(
                            "scoreable sustained consistency review returned evaluator_invalid",
                            record=record,
                        )
            observer_override = None
            if (
                axis == "declared_dynamic"
                and str(evidence.get("role") or "") == "sustained"
                and validated_status == "valid"
                and temporal_observations
            ):
                observer_override = _apply_sustained_observer_target_state_override(
                    record=record,
                    temporal_observations=temporal_observations,
                )
            result = {
                "call_id": call_id,
                "axis": axis,
                "status": validated_status,
                "attempt": attempt,
                "contract": dict(contract),
                "projection": dict(effective_projection),
                "prompt": final_prompt,
                "record": record,
                "input_sha256": call_input_sha256,
            }
            if initial_record is not None:
                result["consistency_review"] = {
                    "reasons": review_reasons,
                    "temporal_observations": temporal_observations,
                    "initial_record": initial_record,
                }
            if observer_override is not None:
                result["observer_target_state_override"] = observer_override
            _write(call_path, result)
            return result
        except Exception as exc:
            last_error = exc
            response_record = exc.record if isinstance(exc, HardJudgeResponseError) else None
            verdict = (response_record or {}).get("verdict")
            if (
                axis == "declared_dynamic"
                and effective_projection.get("state") == SCOREABLE
                and isinstance(verdict, Mapping)
                and verdict.get("status") == "evaluator_invalid"
                and isinstance(verdict.get("items"), list)
                and verdict.get("items")
            ):
                normalized = dict(verdict)
                normalized["status"] = "valid"
                try:
                    validated = validate_hard_judgement(
                        normalized,
                        axis=axis,
                        expected_content_anchors=anchors,
                        expected_unit_ids=expected_unit_ids,
                        expected_state_ids=expected_state_ids,
                        expected_channel_ids=expected_channel_ids,
                        expected_relation_ids=expected_relation_ids,
                        expected_unit_quantifier=unit_quantifier,
                        expected_minimum_successes=minimum_successes,
                    )
                except ValueError:
                    pass
                else:
                    normalized_record = dict(response_record)
                    normalized_record["validated"] = {
                        "axis": validated.axis,
                        "status": validated.status,
                        "item_scores": validated.item_scores,
                        "parent_score": validated.parent_score,
                        "reason": validated.reason,
                        "closure_scores": validated.closure_scores,
                    }
                    normalized_record["protocol_diagnostics"] = [
                        "scoreable projection returned evaluator_invalid with complete numeric judgement; normalized to valid"
                    ]
                    result = {
                        "call_id": call_id,
                        "axis": axis,
                        "status": "valid",
                        "attempt": attempt,
                        "contract": dict(contract),
                        "projection": dict(effective_projection),
                        "prompt": attempt_prompt,
                        "record": normalized_record,
                        "input_sha256": call_input_sha256,
                    }
                    _write(call_path, result)
                    return result
            _write(
                output_dir / "failed-attempts" / f"{call_id}-attempt-{attempt}.json",
                {
                    "call_id": call_id,
                    "axis": axis,
                    "attempt": attempt,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "record": response_record,
                },
            )
    assert last_error is not None
    return {
        "call_id": call_id,
        "axis": axis,
        "status": "evaluator_invalid",
        "invalid_reasons": [f"judge_failed:{type(last_error).__name__}:{last_error}"],
        "projection": dict(projection),
    }


def score_hard_artifact(
    *,
    case_root: Path,
    definitions_root: Path,
    model_dir: Path,
    output_dir: Path,
    retry_evaluator_invalid: bool = False,
) -> dict[str, Any]:


    case = CaseSpec.load(case_root, definitions_root)
    judge_language = str(
        case.metadata.get("language") or case.metadata.get("lang") or "zh"
    )
    plan = _read(case.root / "evaluation-plan.json")
    manifest = compile_contract_manifest(case)
    raw_artifact = _raw_artifact_snapshot(model_dir)
    runtime_profile_id, runtime_sha = _runtime_profile_id(model_dir)
    deck_domain_contract = domain_contract(
        query=case.query,
        metadata=case.metadata,
        definitions_root=case.definitions_root,
    )
    score_input_sha256 = _artifact_scoring_input_sha256(
        case_root=case.root,
        model_dir=model_dir,
        plan=plan,
        manifest=manifest,
        runtime_sha256=runtime_sha,
        selection=case.selection,
        raw_artifact=raw_artifact,
        deck_domain_contract=deck_domain_contract,
    )
    if output_dir.exists() and (output_dir / "score.json").is_file():
        existing = _read(output_dir / "score.json")
        input_is_current = (
            existing.get("score_input_sha256") == score_input_sha256
        )
        if input_is_current and (
            existing.get("state") != "evaluator_invalid"
            or not retry_evaluator_invalid
        ):
            return existing
        if existing.get("state") == "evaluator_invalid":
            _preserve_invalid_checkpoint(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


    consistency_path = model_dir / "probes" / "cross_strategy_surface_consistency.json"
    cross_strategy_surface_consistency = (
        _read(consistency_path) if consistency_path.is_file() else None
    )

    static_by_page = {int(row["page"]): row for row in manifest["static_checklist_parents"]}
    compiled_dynamic = list(manifest["dynamic_checklist_parents"])
    client = HardJudgeClient()
    calls: list[dict[str, Any]] = []
    content_results: list[dict[str, Any]] = []
    dynamic_results: list[dict[str, Any]] = []
    static_results: list[dict[str, Any]] = []
    entry_results: list[dict[str, Any]] = []
    domain_result: dict[str, Any] | None = None

    for group in plan["content_groups"]:
        page = int(group["page"])
        content_parent = {
            **dict(static_by_page[page]),
            "state_evidence_plan": dict(group.get("state_evidence_plan") or {}),
        }
        projection = project_static_checklist_evidence(
            model_dir,
            content_parent,
            runtime_profile_id=runtime_profile_id,
        )
        anchors = _content_judge_items(group)
        call = _judge(
            client,
            model_dir=model_dir,
            axis="content_anchors",
            call_id=str(group["group_id"]),
            contract={**group, "language": judge_language},
            projection=projection,
            expected_ids=tuple(str(row["anchor_id"]) for row in anchors),
            anchors=anchors,
            output_dir=output_dir,
        )
        calls.append(call)
        if call["status"] == "valid":
            content_results.append(
                {
                    "page": page,
                    "score": call["record"]["validated"]["parent_score"],
                    "call_id": call["call_id"],
                }
            )

    for group in plan["dynamic_groups"]:
        contract_id = str(group["origin_contract_id"])
        compiled_parent = bind_hard_dynamic_group(group, compiled_dynamic)
        if compiled_parent is None:
            calls.append(
                {
                    "call_id": str(group["group_id"]),
                    "axis": "declared_dynamic",
                    "status": "evaluator_invalid",
                    "invalid_reasons": [f"compiled_dynamic_parent_missing:{contract_id}"],
                }
            )
            continue
        parent = {
            **dict(compiled_parent),
            "state_evidence_plan": dict(group.get("state_evidence_plan") or {}),
        }
        projection = project_dynamic_checklist_evidence(
            model_dir,
            parent,
            runtime_profile_id=runtime_profile_id,
        )
        call = _judge(
            client,
            model_dir=model_dir,
            axis="declared_dynamic",
            call_id=str(group["group_id"]),
            contract={**group, "language": judge_language},
            projection=projection,
            expected_ids=DYNAMIC_ROLES,
            output_dir=output_dir,
        )
        calls.append(call)
        if call["status"] == "valid":
            dynamic_results.append(
                {
                    "contract_id": str(group["group_id"]),
                    "page": int(group["page"]),
                    "score": call["record"]["validated"]["parent_score"],
                    "call_id": call["call_id"],
                }
            )

    for page in range(1, case.page_count + 1):
        page_state_plans = [
            {
                **dict(row["state_evidence_plan"]),
                "states": [
                    state
                    for state in row["state_evidence_plan"].get("states") or []
                    if str(state.get("role") or "")
                    in {"baseline", "after", "stage", "settled", "return"}
                ],
            }
            for row in plan["dynamic_groups"]
            if int(row["page"]) == page
            and isinstance(row.get("state_evidence_plan"), Mapping)
        ]
        static_projection = project_static_rubric_evidence(
            model_dir,
            page,
            runtime_profile_id=runtime_profile_id,
            state_evidence_plans=page_state_plans,
        )
        static_contract = {
            "language": judge_language,
            "group_id": f"P{page}-FIXED-STATIC",
            "page": page,
            **plan["fixed_static"],
        }
        static_call = _judge(
            client,
            model_dir=model_dir,
            axis="fixed_static",
            call_id=f"P{page}-FIXED-STATIC",
            contract=static_contract,
            projection=static_projection,
            expected_ids=STATIC_ITEMS,
            output_dir=output_dir,
        )
        calls.append(static_call)
        if static_call["status"] == "valid":
            static_results.append(
                {
                    "page": page,
                    "score": static_call["record"]["validated"]["parent_score"],
                    "call_id": static_call["call_id"],
                }
            )

        entry_projection = project_dynamic_rubric_evidence(
            model_dir,
            page,
            runtime_profile_id=runtime_profile_id,
        )
        entry_contract = {
            "language": judge_language,
            "group_id": f"P{page}-FIXED-ENTRY",
            "page": page,
            **plan["fixed_entry"],
        }
        entry_call = _judge(
            client,
            model_dir=model_dir,
            axis="fixed_entry",
            call_id=f"P{page}-FIXED-ENTRY",
            contract=entry_contract,
            projection=entry_projection,
            expected_ids=ENTRY_ITEMS,
            output_dir=output_dir,
        )
        calls.append(entry_call)
        if entry_call["status"] == "valid":
            entry_results.append(
                {
                    "page": page,
                    "score": entry_call["record"]["validated"]["parent_score"],
                    "call_id": entry_call["call_id"],
                }
            )

    deck_domain_projection = project_domain_evidence(
        query=case.query,
        metadata=case.metadata,
        page_count=case.page_count,
        definitions_root=case.definitions_root,
        model_dir=model_dir,
        runtime_profile_id=runtime_profile_id,
    )
    deck_domain_call = _judge(
        client,
        model_dir=model_dir,
        axis="deck_domain",
        call_id=DOMAIN_CALL_ID,
        contract=deck_domain_contract,
        projection=deck_domain_projection,
        expected_ids=DOMAIN_ITEMS,
        output_dir=output_dir,
    )
    calls.append(deck_domain_call)
    if deck_domain_call["status"] == "valid":
        domain_result = {
            "parent_id": DOMAIN_CALL_ID,
            "score": deck_domain_call["record"]["validated"]["parent_score"],
            "children": deck_domain_call["record"]["validated"]["item_scores"],
            "call_id": deck_domain_call["call_id"],
        }

    invalid = [row for row in calls if row.get("status") != "valid"]
    if invalid:
        score = {
            "state": "evaluator_invalid",
            "workflow_version": WORKFLOW_VERSION,
            "score_input_sha256": score_input_sha256,
            "invalid_calls": [
                {
                    "call_id": row.get("call_id"),
                    "axis": row.get("axis"),
                    "invalid_reasons": row.get("invalid_reasons") or [],
                }
                for row in invalid
            ],
            "call_count": len(calls),
            "valid_call_count": len(calls) - len(invalid),
            "runtime_profile_sha256": runtime_sha,
        }
    else:
        expected_dynamic = [
            {"contract_id": str(row["group_id"]), "page": int(row["page"])}
            for row in plan["dynamic_groups"]
        ]
        aggregate = aggregate_hard_case(
            page_count=case.page_count,
            expected_dynamic_contract_ids=expected_dynamic,
            content_results=content_results,
            dynamic_results=dynamic_results,
            static_results=static_results,
            entry_results=entry_results,
            domain_result=domain_result,
        )
        score = {
            "state": "valid",
            "workflow_version": WORKFLOW_VERSION,
            "score_input_sha256": score_input_sha256,
            **aggregate.as_dict(),
            "cross_strategy_surface_consistency": cross_strategy_surface_consistency,
            "calls": {
                "content": content_results,
                "dynamic": dynamic_results,
                "fixed_static": static_results,
                "fixed_entry": entry_results,
                "domain": [domain_result],
            },
            "domain_rubric": domain_result,
            "call_count": len(calls),
            "runtime_profile_sha256": runtime_sha,
            "judge_ownership": (
                "Playwright records objective actions and full-page media; Gemini returns only binary "
                "child judgements; Python validates the response shape and deterministically aggregates "
                "the parent score without semantic rescoring."
            ),
        }
    _write(
        output_dir / "execution.json",
        {
            "workflow_version": WORKFLOW_VERSION,
            "score_input_sha256": score_input_sha256,
            "calls": calls,
        },
    )
    _write(output_dir / "score.json", score)
    return score
