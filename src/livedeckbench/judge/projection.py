from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, UnidentifiedImageError

from livedeckbench.evidence.media import (
    VIEWPORT,
    static_evidence_payload,
    temporal_evidence_payload,
    validate_temporal_evidence,
)

PROJECTION_SCHEMA_VERSION = (
    "novapptbench_v12_evidence_projection_v12_interaction_compact_fail_closed"
)
SCOREABLE = "scoreable"
EVALUATOR_INVALID = "evaluator_invalid"

_UNIT_QUANTIFIERS = frozenset({"all", "any", "at_least"})
_UNIT_CLOSURE_FIELDS = (
    "declared_unit_ids",
    "attempted_unit_ids",
    "accepted_unit_ids",
    "failed_unit_ids",
    "missing_unit_ids",
    "collection_complete",
    "per_unit_evidence",
    "per_response_channel_outcomes",
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LAYOUT_SCHEMA_VERSION = "static_layout_probe_v2_content_geometry"

_LAYOUT_SCALAR_FIELDS = (
    "schema_version",
    "occupied_grid_ratio",
    "whitespace_grid_ratio",
    "element_count",
    "small_text_count",
    "under_12_text_count",
    "under_10_text_count",
    "long_text_under_12_count",
    "body_text_under_12_count",
    "under_12_text_ratio",
    "overflow_count",
    "container_overflow_count",
    "content_surface_count",
    "content_surface_edge_count",
    "media_overflow_count",
    "center_covered_count",
)
_LAYOUT_ROW_SCALAR_FIELDS = (
    "tag",
    "text_role",
    "text",
    "font_px",
    "line_height",
    "font_weight",
    "letter_spacing",
    "font_face_ready",
    "overflow_viewport",
    "center_covered",
)
_LAYOUT_ROW_COLLECTIONS = (
    "issues",
    "container_issues",
    "content_surface_edge_issues",
    "content_surfaces",
    "media_issues",
    "media_elements",
    "elements",
)
_VIDEO_SCALAR_FIELDS = (
    "available",
    "width",
    "height",
    "fps",
    "codec",
    "duration_s",
    "duration",
    "sample_count",
    "source_frame_count",
    "origin",
    "file",
    "sha256",
    "attachment_label",
    "isolated_target_layer",
    "complete_episode",
    "evidence_valid",
    "page_identity_matches",
    "model_caused_misnavigation",
)
_TIMELINE_SCALAR_FIELDS = (
    "phase",
    "t_rel_s",
    "t_rel_ms",
    "animation_count",
    "active_animation_count",
    "evidence_access_fallback",
    "page_identity_verified",
    "expected_page",
    "matches",
    "runtime_errors",
    "runtime_valid",
    "action",
    "event_type",
    "accepted_response",
    "responded",
    "accepted",
    "changed",
    "distinct_state",
    "step_index",
    "checkpoint",
    "control_value",
    "resolution_status",
    "action_precondition_failure",
    "model_caused_page_drift",
    "all_units_page_drift_negative",
    "marker_role",
    "confidence",
    "declared_target_absent",
    "candidate_count",
    "search_exhaustive",
    "unknown_visual_surface_present",
    "source_behavior_present",
    "reset_observed",
    "progressed_again",
    "outcome",
    "failure",
    "derived_from",
    "run_index",
    "sample_index",
    "baseline_kind",
    "baseline_page_identity",
    "baseline_page_identity_reliable",
    "pre_entry_preparation_verified",
    "activation_kind",
    "completed",
    "state_signature",
    "observed_page_identity",
    "trusted_input_event_count",
    "zero_input",
    "unit_id",
    "checkpoint_role",
)
_TARGET_SCALAR_FIELDS = ("tag", "role", "text", "name", "hit_test")
_TARGET_VISUAL_SCALAR_FIELDS = (
    "tag",
    "text",
    "opacity",
    "transform",
    "color",
    "background_color",
    "border_color",
    "border_width",
    "box_shadow",
    "filter",
    "visibility",
)
_DIAGNOSTIC_DETAIL_FIELDS = (
    "page",
    "strategy_id",
    "group_id",
    "selection_id",
    "path",
    "expected",
    "actual",
    "entry",
    "episode",
    "width",
    "height",
    "disposition",
    "unit_quantifier",
    "minimum_successes",
    "declared_unit_count",
    "attempted_unit_count",
    "accepted_unit_count",
    "failed_unit_count",
    "missing_unit_count",
    "reason",
    "compact_policy",
    "raw_duration_s",
    "action_episode_count",
)


class _ProjectionError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        field: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.field = field
        self.details = dict(details or {})


def _allowed_scalars(value: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Any]:

    return {
        field: value[field]
        for field in fields
        if field in value and (value[field] is None or isinstance(value[field], (str, int, float, bool)))
    }


def _number_list(value: Any, *, length: int | None = None) -> list[int | float] | None:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return None
    projected = [item for item in value if isinstance(item, (int, float)) and not isinstance(item, bool)]
    if len(projected) != len(value) or (length is not None and len(projected) != length):
        return None
    return projected


def _box(value: Any) -> list[int | float] | None:
    return _number_list(value, length=4)


def _font_fact(value: Mapping[str, Any]) -> dict[str, Any]:
    return _allowed_scalars(value, ("family", "glyph_count", "custom"))


def _font_facts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [_font_fact(row) for row in value if isinstance(row, Mapping)]


def _layout_row(value: Mapping[str, Any]) -> dict[str, Any]:
    row = _allowed_scalars(value, _LAYOUT_ROW_SCALAR_FIELDS)
    if "text" in row:
        explicit_truncation = value.get("text_excerpt_truncated")
        if not isinstance(explicit_truncation, bool):
            explicit_truncation = value.get("text_truncated")
        row["text_evidence_kind"] = "dom_text_excerpt_summary"
        row["text_excerpt_truncated"] = (
            explicit_truncation if isinstance(explicit_truncation, bool) else None
        )
        row["visual_clipping_evidence"] = False
    bbox = _box(value.get("bbox"))
    if bbox is not None:
        row["bbox"] = bbox
    edge_gaps = value.get("edge_gaps")
    if isinstance(edge_gaps, Mapping):
        row["edge_gaps"] = _allowed_scalars(edge_gaps, ("top", "right", "bottom", "left"))
    near_edges = value.get("near_edges")
    if isinstance(near_edges, Sequence) and not isinstance(near_edges, (str, bytes, bytearray)):
        row["near_edges"] = [edge for edge in near_edges if edge in {"top", "right", "bottom", "left"}]
    covered_by = value.get("covered_by")
    if isinstance(covered_by, Mapping):
        row["covered_by"] = _allowed_scalars(covered_by, ("tag",))
    if isinstance(value.get("actual_glyph_fonts"), Sequence):
        row["actual_glyph_fonts"] = _font_facts(value.get("actual_glyph_fonts"))
    return row


def _layout_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    projected = _allowed_scalars(value, _LAYOUT_SCALAR_FIELDS)
    viewport = value.get("viewport")
    if isinstance(viewport, Mapping):
        projected["viewport"] = _allowed_scalars(viewport, ("width", "height"))
    for field in ("safe_margin", "content_bounds"):
        child = value.get(field)
        if isinstance(child, Mapping):
            projected[field] = _allowed_scalars(child, ("top", "right", "bottom", "left"))
    for field in ("quadrant_density", "visual_centroid", "visual_centroid_offset"):
        numbers = _number_list(value.get(field))
        if numbers is not None:
            projected[field] = numbers
    for field in _LAYOUT_ROW_COLLECTIONS:
        rows = value.get(field)
        if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
            projected[field] = [_layout_row(row) for row in rows if isinstance(row, Mapping)]
    font_resolution = value.get("font_resolution")
    if isinstance(font_resolution, Mapping):
        samples = font_resolution.get("samples")
        projected_samples = []
        if isinstance(samples, Sequence) and not isinstance(samples, (str, bytes, bytearray)):
            for sample in samples:
                if not isinstance(sample, Mapping):
                    continue
                projected_samples.append(
                    {
                        **_allowed_scalars(sample, ("font_face_ready",)),
                        "actual_glyph_fonts": _font_facts(sample.get("actual_glyph_fonts")),
                    }
                )
        raw_sample_count = font_resolution.get("sample_count")
        sample_count = (
            raw_sample_count
            if isinstance(raw_sample_count, int) and not isinstance(raw_sample_count, bool) and raw_sample_count >= 0
            else len(projected_samples)
        )
        projected["font_resolution"] = {
            "probe_succeeded": not bool(font_resolution.get("probe_error")),
            "sample_count": sample_count,
            "samples": projected_samples,
        }
    return projected


def _target_projection(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    target = _allowed_scalars(value, _TARGET_SCALAR_FIELDS)
    bbox = _box(value.get("bbox"))
    if bbox is not None:
        target["bbox"] = bbox
    return target


def _target_visual_state_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    state = _allowed_scalars(value, _TARGET_VISUAL_SCALAR_FIELDS)
    bbox = _box(value.get("bbox"))
    if bbox is not None:
        state["bbox"] = bbox
    return state


def _target_visibility_projection(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    rows = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        row = _allowed_scalars(item, ("target", "located", "visible", "opacity", "text"))
        bbox = _box(item.get("bbox"))
        if bbox is not None:
            row["bbox"] = bbox
        rows.append(row)
    return rows


def _timeline_projection(episode: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = episode.get("action_timeline")
    if isinstance(value, Mapping):
        value = value.get("events")
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    events = []
    for item in value:
        if not isinstance(item, Mapping):
            continue
        event = _allowed_scalars(item, _TIMELINE_SCALAR_FIELDS)
        bbox = _box(item.get("target_bbox"))
        if bbox is not None:
            event["target_bbox"] = bbox
        if isinstance(item.get("hit_test"), bool):
            event["hit_test"] = item["hit_test"]
        target = _target_projection(item.get("target"))
        if target is not None:
            event["target"] = target
        if "target_visibility" in item:
            event["target_visibility"] = _target_visibility_projection(item.get("target_visibility"))
        active_target_ids = item.get("active_target_ids")
        if isinstance(active_target_ids, Sequence) and not isinstance(
            active_target_ids, (str, bytes, bytearray)
        ):
            event["active_target_ids"] = [
                str(target_id) for target_id in active_target_ids if str(target_id)
            ]
        if item.get("action_error") is not None:
            event["action_error_present"] = True
        events.append(event)

    raw_video = episode.get("temporal_video")
    duration = (
        raw_video.get("duration_s") or raw_video.get("duration")
        if isinstance(raw_video, Mapping)
        else None
    )
    if isinstance(duration, (int, float)) and duration > 0:
        cutoff = float(duration) + 0.35
        sampled_phases = {"motion_sample", "checkpoint"}
        in_window_samples = {
            str(event.get("phase") or "")
            for event in events
            if str(event.get("phase") or "") in sampled_phases
            and isinstance(event.get("t_rel_s"), (int, float))
            and float(event["t_rel_s"]) <= cutoff
        }
        events = [
            event
            for event in events
            if not (
                str(event.get("phase") or "") in in_window_samples
                and isinstance(event.get("t_rel_s"), (int, float))
                and float(event["t_rel_s"]) > cutoff
            )
        ]
    return sorted(
        events,
        key=lambda event: (
            float(event.get("t_rel_s"))
            if isinstance(event.get("t_rel_s"), (int, float))
            else float("inf")
        ),
    )


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [str(item) for item in value if str(item)]


def _string_matrix(value: Any) -> list[list[str]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        return []
    return [
        _string_list(row)
        for row in value
        if isinstance(row, Sequence) and not isinstance(row, (str, bytes))
    ]


def _json_clone(value: Any, *, field: str) -> Any:


    try:
        return json.loads(json.dumps(value, ensure_ascii=False))
    except (TypeError, ValueError) as exc:
        raise _ProjectionError(
            "invalid_unit_evidence",
            f"{field} must be JSON-serializable",
            field=field,
            details={"disposition": "needs_recollect"},
        ) from exc


def _unique_unit_ids(value: Any, *, field: str, nonempty: bool = False) -> list[str]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise _ProjectionError(
            "invalid_unit_evidence",
            f"{field} must be an array of unit ids",
            field=field,
            details={"disposition": "needs_recollect"},
        )
    unit_ids = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise _ProjectionError(
                "invalid_unit_evidence",
                f"{field}[{index}] must be a non-empty unit id",
                field=f"{field}[{index}]",
                details={"disposition": "needs_recollect"},
            )
        unit_id = item.strip()
        unit_ids.append(unit_id)
    if nonempty and not unit_ids:
        raise _ProjectionError(
            "invalid_unit_evidence",
            f"{field} must not be empty",
            field=field,
            details={"disposition": "needs_recollect"},
        )
    if len(unit_ids) != len(set(unit_ids)):
        raise _ProjectionError(
            "invalid_unit_evidence",
            f"{field} contains duplicate unit ids",
            field=field,
            details={"disposition": "needs_recollect"},
        )
    return unit_ids


def _unit_contract_sources(selection: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    sources: list[Mapping[str, Any]] = [selection]
    for field in ("bindings", "contract"):
        child = selection.get(field)
        if isinstance(child, Mapping):
            sources.append(child)
            nested = child.get("unit_contract")
            if isinstance(nested, Mapping):
                sources.append(nested)
    nested = selection.get("unit_contract")
    if isinstance(nested, Mapping):
        sources.append(nested)
    return sources


def _consistent_contract_value(
    sources: Sequence[Mapping[str, Any]], field: str
) -> Any:
    values = [source[field] for source in sources if field in source]
    if not values:
        return None
    canonical = [json.dumps(value, ensure_ascii=False, sort_keys=True) for value in values]
    if len(set(canonical)) != 1:
        raise _ProjectionError(
            "unit_contract_mismatch",
            f"compiled selection has conflicting {field} values",
            field=field,
            details={"disposition": "needs_recollect"},
        )
    return values[0]


def _selection_unit_contract(selection: Mapping[str, Any]) -> dict[str, Any]:
    sources = _unit_contract_sources(selection)
    quantifier = str(_consistent_contract_value(sources, "unit_quantifier") or "").strip()
    if quantifier not in _UNIT_QUANTIFIERS:
        raise _ProjectionError(
            "missing_unit_contract",
            "dynamic selection requires unit_quantifier=all|any|at_least",
            field="unit_quantifier",
            details={"disposition": "needs_recollect"},
        )

    declared_units = _consistent_contract_value(sources, "declared_units")
    direct_ids = _consistent_contract_value(sources, "declared_unit_ids")
    unit_rows: list[dict[str, Any]] = []
    row_ids: list[str] = []
    if declared_units is not None:
        if not isinstance(declared_units, Sequence) or isinstance(
            declared_units, (str, bytes, bytearray)
        ):
            raise _ProjectionError(
                "invalid_unit_contract",
                "declared_units must be an array",
                field="declared_units",
                details={"disposition": "needs_recollect"},
            )
        for index, unit in enumerate(declared_units):
            if not isinstance(unit, Mapping):
                raise _ProjectionError(
                    "invalid_unit_contract",
                    f"declared_units[{index}] must be an object",
                    field=f"declared_units[{index}]",
                    details={"disposition": "needs_recollect"},
                )
            raw_unit_id = unit.get("unit_id") or unit.get("id")
            if not isinstance(raw_unit_id, str) or not raw_unit_id.strip():
                raise _ProjectionError(
                    "invalid_unit_contract",
                    f"declared_units[{index}] requires unit_id",
                    field=f"declared_units[{index}].unit_id",
                    details={"disposition": "needs_recollect"},
                )
            unit_id = raw_unit_id.strip()
            row_ids.append(unit_id)
            unit_rows.append(_json_clone(unit, field=f"declared_units[{index}]"))
        if len(row_ids) != len(set(row_ids)):
            raise _ProjectionError(
                "invalid_unit_contract",
                "declared_units contains duplicate unit ids",
                field="declared_units",
                details={"disposition": "needs_recollect"},
            )
    declared_ids = (
        _unique_unit_ids(direct_ids, field="declared_unit_ids", nonempty=True)
        if direct_ids is not None
        else row_ids
    )
    if not declared_ids:
        raise _ProjectionError(
            "missing_unit_contract",
            "dynamic selection requires at least one declared unit",
            field="declared_units",
            details={"disposition": "needs_recollect"},
        )
    if row_ids and declared_ids != row_ids:
        raise _ProjectionError(
            "unit_contract_mismatch",
            "declared_unit_ids must exactly match declared_units order",
            field="declared_unit_ids",
            details={"disposition": "needs_recollect"},
        )

    raw_minimum = _consistent_contract_value(sources, "minimum_successes")
    if isinstance(raw_minimum, bool) or not isinstance(raw_minimum, int):
        raise _ProjectionError(
            "invalid_unit_contract",
            "minimum_successes must be an integer",
            field="minimum_successes",
            details={"disposition": "needs_recollect"},
        )
    minimum = int(raw_minimum)
    expected_minimum = len(declared_ids) if quantifier == "all" else 1
    if quantifier in {"all", "any"} and minimum != expected_minimum:
        raise _ProjectionError(
            "invalid_unit_contract",
            f"{quantifier} requires minimum_successes={expected_minimum}",
            field="minimum_successes",
            details={"disposition": "needs_recollect"},
        )
    if quantifier == "at_least" and not 1 <= minimum <= len(declared_ids):
        raise _ProjectionError(
            "invalid_unit_contract",
            "at_least minimum_successes must be within the declared unit count",
            field="minimum_successes",
            details={"disposition": "needs_recollect"},
        )
    return {
        "unit_quantifier": quantifier,
        "minimum_successes": minimum,
        "declared_unit_ids": declared_ids,
        "declared_units": unit_rows,
    }


def _unit_index_ids(value: Any, *, field: str) -> set[str]:
    if isinstance(value, Mapping):
        if any(not isinstance(unit_id, str) or not unit_id.strip() for unit_id in value):
            raise _ProjectionError(
                "invalid_unit_evidence",
                f"{field} keys must be non-empty unit ids",
                field=field,
                details={"disposition": "needs_recollect"},
            )
        return {unit_id.strip() for unit_id in value}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        unit_ids: set[str] = set()
        for index, row in enumerate(value):
            if not isinstance(row, Mapping):
                raise _ProjectionError(
                    "invalid_unit_evidence",
                    f"{field}[{index}] must be an object",
                    field=f"{field}[{index}]",
                    details={"disposition": "needs_recollect"},
                )
            raw_unit_id = row.get("unit_id") or row.get("id")
            if not isinstance(raw_unit_id, str) or not raw_unit_id.strip():
                raise _ProjectionError(
                    "invalid_unit_evidence",
                    f"{field}[{index}] requires unit_id",
                    field=f"{field}[{index}].unit_id",
                    details={"disposition": "needs_recollect"},
                )
            unit_id = raw_unit_id.strip()
            if unit_id in unit_ids:
                raise _ProjectionError(
                    "invalid_unit_evidence",
                    f"{field} contains duplicate unit ids",
                    field=field,
                    details={"disposition": "needs_recollect"},
                )
            unit_ids.add(unit_id)
        return unit_ids
    raise _ProjectionError(
        "invalid_unit_evidence",
        f"{field} must be an object or array indexed by unit_id",
        field=field,
        details={"disposition": "needs_recollect"},
    )


def _episode_unit_closure(
    episode: Mapping[str, Any], contract: Mapping[str, Any]
) -> dict[str, Any]:
    nested = (
        episode.get("unit_evidence")
        or episode.get("collection")
        or episode.get("unit_evidence_closure")
    )
    raw_source = nested if isinstance(nested, Mapping) else episode
    source = dict(raw_source)
    expected_declared = list(contract["declared_unit_ids"])
    expected_set = set(expected_declared)


    source["unit_quantifier"] = contract["unit_quantifier"]
    source["minimum_successes"] = contract["minimum_successes"]
    source["declared_unit_ids"] = expected_declared

    def normalized_ids(field: str) -> list[str]:
        value = source.get(field)
        if not isinstance(value, Sequence) or isinstance(
            value, (str, bytes, bytearray)
        ):
            return []
        return list(
            dict.fromkeys(
                str(item)
                for item in value
                if str(item) in expected_set
            )
        )

    accepted_ids = normalized_ids("accepted_unit_ids")
    failed_ids = [
        unit_id
        for unit_id in normalized_ids("failed_unit_ids")
        if unit_id not in accepted_ids
    ]
    attempted_ids = list(
        dict.fromkeys(
            [*normalized_ids("attempted_unit_ids"), *accepted_ids, *failed_ids]
        )
    )
    missing_ids = [
        unit_id
        for unit_id in expected_declared
        if unit_id not in accepted_ids and unit_id not in failed_ids
    ]
    source.update(
        {
            "attempted_unit_ids": attempted_ids,
            "accepted_unit_ids": accepted_ids,
            "failed_unit_ids": failed_ids,
            "missing_unit_ids": missing_ids,
            "collection_complete": bool(source.get("collection_complete")),
            "per_unit_evidence": source.get("per_unit_evidence") or [],
            "per_response_channel_outcomes": source.get(
                "per_response_channel_outcomes"
            )
            or [],
        }
    )

    declared = _unique_unit_ids(
        source["declared_unit_ids"], field="declared_unit_ids", nonempty=True
    )
    attempted = _unique_unit_ids(source["attempted_unit_ids"], field="attempted_unit_ids")
    accepted = _unique_unit_ids(source["accepted_unit_ids"], field="accepted_unit_ids")
    failed = _unique_unit_ids(source["failed_unit_ids"], field="failed_unit_ids")
    missing = _unique_unit_ids(source["missing_unit_ids"], field="missing_unit_ids")
    declared_set = set(declared)
    attempted_set = set(attempted)
    accepted_set = set(accepted)
    failed_set = set(failed)
    missing_set = set(missing)
    valid_partition = (
        attempted_set <= declared_set
        and accepted_set <= attempted_set
        and accepted_set.isdisjoint(failed_set)
        and accepted_set.isdisjoint(missing_set)
        and failed_set.isdisjoint(missing_set)
        and accepted_set | failed_set | missing_set == declared_set
    )
    if not valid_partition:
        raise _ProjectionError(
            "unit_evidence_needs_recollect",
            "accepted/failed/missing unit ids do not form an exact declared-unit partition",
            field="attempted_unit_ids",
            details={"disposition": "needs_recollect"},
        )
    operation_budget = source.get("operation_budget")
    invalid_reasons = source.get("evaluator_invalid_reasons")
    stale_zero_budget = (
        source["collection_complete"] is False
        and attempted_set == declared_set
        and accepted_set == declared_set
        and not failed_set
        and not missing_set
        and isinstance(operation_budget, Mapping)
        and operation_budget.get("maximum_action_episode_count") == 0
        and operation_budget.get("observed_action_episode_count") == len(declared)
        and isinstance(invalid_reasons, Sequence)
        and not isinstance(invalid_reasons, (str, bytes, bytearray))
        and bool(invalid_reasons)
        and all(
            isinstance(reason, str)
            and re.fullmatch(r"interaction_operation_budget_exceeded:\d+>\d+", reason)
            for reason in invalid_reasons
        )
    )
    verified_page_drift_negative = (
        episode.get("page_drift_classification")
        == "model_caused_pre_action_drift_scoreable_negative"
        and source.get("evidence_state") == "scoreable_negative"
        and attempted_set == declared_set
        and failed_set == declared_set
        and not accepted_set
        and not missing_set
    )
    minimum = int(contract["minimum_successes"])

    per_unit = _unit_evidence_projection(
        {"per_unit_evidence": source["per_unit_evidence"]},
        field="unit_evidence",
    )["per_unit_evidence"]
    operation_metadata = _operation_metadata_by_unit(episode)
    per_channel = _json_clone(
        source["per_response_channel_outcomes"], field="per_response_channel_outcomes"
    )
    per_unit_ids = _unit_index_ids(per_unit, field="per_unit_evidence")
    per_channel_ids = _unit_index_ids(
        per_channel, field="per_response_channel_outcomes"
    )
    for unit_id in declared:
        if unit_id not in per_unit_ids:
            per_unit.append(
                {
                    "unit_id": unit_id,
                    "attempted": unit_id in attempted_set,
                    "runtime_valid": None,
                    "evidence_state": "judge_required",
                    "checkpoint_frames": {},
                }
            )
        if unit_id not in per_channel_ids:
            per_channel.append({"unit_id": unit_id, "channels": []})
    per_unit_by_id = {
        str(row.get("unit_id") or ""): row
        for row in per_unit
        if isinstance(row, Mapping) and str(row.get("unit_id") or "")
    }

    def has_checkpoint_media(row: Mapping[str, Any]) -> bool:
        frames = row.get("checkpoint_frames")
        return isinstance(frames, Mapping) and any(
            str(frames.get(phase) or "").strip()
            for phase in ("before", "mid", "after", "settled")
        )

    verified_initial_state_ids = {
        unit_id
        for unit_id, row in per_unit_by_id.items()
        if unit_id in declared_set
        and row.get("initial_state_observed") is True
        and row.get("runtime_valid") is not False
        and has_checkpoint_media(row)
    }
    redundant_action_recovered_ids = {
        unit_id
        for unit_id, row in per_unit_by_id.items()
        if unit_id in missing_set
        and row.get("attempted") is True
        and row.get("response_accepted") is True
        and row.get("runtime_valid") is not False
        and has_checkpoint_media(row)
    }

    def recovered_metadata_reason(value: Any) -> bool:
        reason = str(value or "")
        if re.fullmatch(r"interaction_operation_budget_exceeded:\d+>\d+", reason):
            return bool(redundant_action_recovered_ids)
        unit_id, separator, suffix = reason.partition(":")
        if not separator:
            return False
        if (
            suffix == "declared_action_evidence_missing"
            and unit_id in verified_initial_state_ids
        ):
            return True
        return (
            suffix == "multiple_action_episodes_for_declared_unit"
            and unit_id in redundant_action_recovered_ids
        )

    normalized_missing_set = (
        missing_set - verified_initial_state_ids - redundant_action_recovered_ids
    )
    normalized_accepted_set = accepted_set | redundant_action_recovered_ids
    invalid_reason_rows = (
        list(invalid_reasons)
        if isinstance(invalid_reasons, Sequence)
        and not isinstance(invalid_reasons, (str, bytes, bytearray))
        else []
    )
    recovered_metadata_only = bool(
        (verified_initial_state_ids or redundant_action_recovered_ids)
        and not normalized_missing_set
        and all(recovered_metadata_reason(reason) for reason in invalid_reason_rows)
    )
    threshold_reached = (
        len(normalized_accepted_set | verified_initial_state_ids) >= minimum
    )
    machine_action_threshold_reached = len(normalized_accepted_set) >= minimum
    all_units_resolved = not normalized_missing_set
    judge_required_ids: list[str] = []
    default_state_satisfied_ids: list[str] = []
    action_response_required_ids: list[str] = []
    recovered_default_state_ids: list[str] = []
    for row in per_unit:
        unit_id = str(row.get("unit_id") or "")
        if unit_id in operation_metadata:
            row.update(operation_metadata[unit_id])
        trigger = str(row.get("trigger") or "").lower()
        strategy = " ".join(
            str(value or "").lower()
            for value in (
                episode.get("strategy_id"),
                row.get("operation_strategy_id"),
                trigger,
            )
        )
        explicit_replay = any(
            token in strategy for token in ("toggle", "replay", "reset")
        )
        collector_initial_state = row.get("initial_state_observed") is True
        projected_initial_state = bool(
            not explicit_replay
            and (
                collector_initial_state
                or _verified_active_target_initial_state(row)
            )
        )
        if projected_initial_state and not collector_initial_state:
            recovered_default_state_ids.append(unit_id)
        row["initial_state_observed"] = True if projected_initial_state else None
        row["initial_state_semantic_attribution"] = (
            "machine_confirmed" if projected_initial_state else "judge_required"
        )
        row["default_state_satisfied"] = projected_initial_state
        row["default_state_evidence_source"] = (
            "collector_initial_state"
            if collector_initial_state and projected_initial_state
            else "verified_active_target_marker"
            if projected_initial_state
            else None
        )
        row["requires_action_response_evidence"] = not projected_initial_state
        row["requires_incremental_change"] = not projected_initial_state
        if projected_initial_state:
            default_state_satisfied_ids.append(unit_id)
            if unit_id in missing_set:
                row["machine_response_hint"] = (
                    "state_observed_without_declared_action"
                )
                row["evidence_state"] = "judge_required"
        else:
            action_response_required_ids.append(unit_id)
        if unit_id in redundant_action_recovered_ids:
            row["machine_response_hint"] = (
                "terminal_state_observed_before_redundant_extra_action"
            )
            row["evidence_state"] = "judge_required"
        idempotent_action = trigger in {
            "click",
            "double_click",
            "hover",
            "mousemove",
        }
        if (
            idempotent_action
            and not explicit_replay
            and row.get("attempted") is True
            and row.get("runtime_valid") is not False
            and row.get("response_accepted") is False
        ):
            judge_required_ids.append(unit_id)
            row["machine_response_hint"] = "no_incremental_response"
            row["response_accepted"] = None
            row["evidence_state"] = "judge_required"
    for row in per_channel:
        if not isinstance(row, Mapping) or str(row.get("unit_id") or "") not in judge_required_ids:
            continue
        channels = row.get("channels")
        if not isinstance(channels, list):
            continue
        for channel in channels:
            if not isinstance(channel, dict):
                continue
            if channel.get("outcome") == "not_observed_confirmed":
                channel["outcome"] = "machine_no_incremental_response"
                channel["appeared"] = None
                channel["visible"] = None
                channel["semantic_attribution"] = "judge_required"
    return {
        "unit_quantifier": contract["unit_quantifier"],
        "minimum_successes": minimum,
        "declared_unit_ids": _json_clone(source["declared_unit_ids"], field="declared_unit_ids"),
        "attempted_unit_ids": _json_clone(source["attempted_unit_ids"], field="attempted_unit_ids"),
        "accepted_unit_ids": [
            unit_id for unit_id in declared if unit_id in normalized_accepted_set
        ],
        "failed_unit_ids": [
            unit_id for unit_id in failed if unit_id not in judge_required_ids
        ],
        "machine_no_incremental_response_unit_ids": judge_required_ids,
        "default_state_satisfied_unit_ids": default_state_satisfied_ids,
        "action_response_required_unit_ids": action_response_required_ids,
        "machine_failed_unit_ids": _json_clone(
            source["failed_unit_ids"], field="failed_unit_ids"
        ),
        "missing_unit_ids": [
            unit_id for unit_id in declared if unit_id in normalized_missing_set
        ],
        "collector_missing_unit_ids": _json_clone(
            source["missing_unit_ids"], field="missing_unit_ids"
        ),
        "observed_satisfied_unit_ids": [
            unit_id for unit_id in declared if unit_id in verified_initial_state_ids
        ],
        "redundant_action_recovered_unit_ids": [
            unit_id
            for unit_id in declared
            if unit_id in redundant_action_recovered_ids
        ],
        "coverage_complete": all_units_resolved,
        "success_threshold_reached": threshold_reached,
        "machine_action_threshold_reached": machine_action_threshold_reached,
        "collection_complete": (
            True
            if stale_zero_budget
            or verified_page_drift_negative
            or recovered_metadata_only
            else source["collection_complete"]
        ),
        "collector_collection_complete": source["collection_complete"],
        "coverage_diagnostics": {
            "collector_incomplete": source["collection_complete"] is not True,
            "all_declared_units_resolved": all_units_resolved,
            "missing_unit_ids": [
                unit_id for unit_id in declared if unit_id in normalized_missing_set
            ],
            "collector_missing_unit_ids": list(missing),
            "initial_state_observed_without_action": [
                unit_id for unit_id in declared if unit_id in verified_initial_state_ids
            ],
            "terminal_state_recovered_after_redundant_action": [
                unit_id
                for unit_id in declared
                if unit_id in redundant_action_recovered_ids
            ],
        },
        "projection_normalizations": [
            *(
                ["legacy_zero_action_budget_metadata_ignored"]
                if stale_zero_budget
                else []
            ),
            *(
                ["verified_all_unit_page_drift_closed_as_model_negative"]
                if verified_page_drift_negative
                else []
            ),
            *(
                ["archived_active_target_default_state_recovered"]
                if recovered_default_state_ids
                else []
            ),
            *(
                ["archived_initial_state_media_closed_missing_unit"]
                if verified_initial_state_ids & missing_set
                else []
            ),
            *(
                ["archived_redundant_terminal_action_metadata_ignored"]
                if redundant_action_recovered_ids
                else []
            ),
        ],
        "per_unit_evidence": per_unit,
        "per_response_channel_outcomes": per_channel,
    }


def _verified_active_target_initial_state(row: Mapping[str, Any]) -> bool:
    if row.get("attempted") is not True or row.get("runtime_valid") is False:
        return False
    if (
        row.get("target_identity_verified") is not True
        and str(row.get("target_binding_confidence") or "").lower() != "high"
    ):
        return False
    if str(row.get("trigger") or "").lower() not in {
        "click",
        "double_click",
        "hover",
        "mousemove",
    }:
        return False
    target = row.get("actual_target")
    if not isinstance(target, Mapping):
        return False
    parts = [
        part
        for part in re.split(
            r"[\s_-]+",
            " ".join(
                str(target.get(field) or "")
                for field in ("class_name", "name")
            ).lower(),
        )
        if part
    ]
    active = {"active", "selected", "current", "on", "act"}
    negated = {"in", "non", "not"}
    return any(
        part in active and (index == 0 or parts[index - 1] not in negated)
        for index, part in enumerate(parts)
    )


def _operation_metadata_rows(episode: Mapping[str, Any]) -> list[dict[str, Any]]:
    sampling_plan = episode.get("sampling_plan")
    if not isinstance(sampling_plan, Mapping):
        return []
    raw_operations = [
        row
        for key in ("operations", "lifecycle_operations")
        for row in sampling_plan.get(key) or []
        if isinstance(row, Mapping)
    ]
    operations = [
        row
        for row in raw_operations
        if isinstance(row, Mapping) and str(row.get("unit_id") or "").strip()
    ]
    if not operations:
        return []

    strategy_id = str(episode.get("strategy_id") or "").strip()
    sources = [str(row.get("source_target") or "").strip() for row in operations]
    destinations = [
        str(row.get("destination_target") or "").strip() for row in operations
    ]
    checkpoints = [str(row.get("checkpoint") or "").strip() for row in operations]
    actions = [str(row.get("action") or "").strip().lower() for row in operations]
    same_declared_source = bool(sources[0]) and len(set(sources)) == 1
    distinct_destinations = (
        all(destinations) and len(set(destinations)) == len(destinations)
    )
    distinct_checkpoints = (
        all(checkpoints) and len(set(checkpoints)) == len(checkpoints)
    )
    shared_across_units = (
        len(operations) > 1
        and same_declared_source
        and len(set(actions)) == 1
        and (
            (
                strategy_id == "interaction.slider_range_control"
                and distinct_checkpoints
            )
            or (
                actions[0] in {"drag", "scroll"}
                and distinct_destinations
            )
        )
    )
    policy = (
        "shared_across_units" if shared_across_units else "distinct_per_unit"
    )
    result: list[dict[str, Any]] = []
    for row, source_target, destination_target, checkpoint in zip(
        operations, sources, destinations, checkpoints
    ):
        unit_id = str(row.get("unit_id") or "").strip()
        operation_id = str(row.get("operation_id") or unit_id).strip()
        if destination_target:
            identity = f"destination:{destination_target}"
        elif checkpoint:
            identity = f"checkpoint:{checkpoint}"
        else:
            identity = f"operation:{operation_id}"
        result.append(
            {
                "unit_id": unit_id,
                "physical_source_policy": policy,
                "shared_surface_checkpoint": shared_across_units,
                "operation_strategy_id": strategy_id,
                "operation_id": operation_id,
                "operation_identity": identity,
                "operation_source_target": source_target,
                "operation_destination_target": destination_target,
                "operation_checkpoint": checkpoint,
            }
        )
    return result


def _operation_metadata_by_unit(
    episode: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:


    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in _operation_metadata_rows(episode):
        grouped.setdefault(str(row.get("unit_id") or ""), []).append(row)
    return {
        unit_id: dict(rows[0])
        for unit_id, rows in grouped.items()
        if unit_id and len(rows) == 1
    }


def _episode_with_operation_metadata(
    episode: Mapping[str, Any],
) -> dict[str, Any]:


    normalized = _json_clone(episode, field="episode")
    operation_metadata = _operation_metadata_by_unit(normalized)
    if not operation_metadata:
        return normalized
    closure = normalized.get("unit_evidence")
    closure = closure if isinstance(closure, dict) else normalized
    rows = closure.get("per_unit_evidence")
    if not isinstance(rows, list):
        return normalized
    first_unit_by_physical_target: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        unit_id = str(row.get("unit_id") or "")
        metadata = operation_metadata.get(unit_id)
        if not metadata:
            continue
        row.update(metadata)
        physical_target_id = str(row.get("physical_target_id") or "")
        if metadata.get("shared_surface_checkpoint") is not True or not physical_target_id:
            continue
        first_unit_id = first_unit_by_physical_target.setdefault(
            physical_target_id, unit_id
        )
        if first_unit_id != unit_id:
            row["duplicate_physical_target_of"] = first_unit_id
    return normalized


def _episode_with_resolved_page_drift_precondition(
    episode: Mapping[str, Any],
) -> dict[str, Any]:


    normalized = _json_clone(episode, field="episode")
    closure = normalized.get("unit_evidence")
    closure = closure if isinstance(closure, Mapping) else normalized
    declared_ids = {
        str(unit_id)
        for unit_id in closure.get("declared_unit_ids") or []
        if str(unit_id)
    }
    rows = closure.get("per_unit_evidence")
    if (
        closure.get("evidence_state") != "scoreable_negative"
        or not declared_ids
        or not isinstance(rows, Sequence)
        or isinstance(rows, (str, bytes))
        or not rows
    ):
        return normalized
    rows_by_id = {
        str(row.get("unit_id") or ""): row
        for row in rows
        if isinstance(row, Mapping) and str(row.get("unit_id") or "")
    }
    if set(rows_by_id) != declared_ids or not all(
        row.get("terminal_status") == "page_drifted_before_action"
        and row.get("target_identity_verified") is True
        and row.get("runtime_valid") is True
        for row in rows_by_id.values()
    ):
        return normalized
    failures = [
        row
        for row in (
            list(normalized.get("checkpoint_outcomes") or [])
            + [
                failure
                for outcome in normalized.get("per_declared_target_outcomes") or []
                if isinstance(outcome, Mapping)
                for failure in outcome.get("checkpoint_preparation_failures") or []
            ]
        )
        if isinstance(row, Mapping)
        and row.get("terminal_status") == "page_drifted_before_action"
    ]
    verified_receipt_ids = {
        str(row.get("unit_id") or "")
        for row in failures
        if str(row.get("unit_id") or "") in declared_ids
        and (row.get("checkpoint_activation") or {}).get("verified") is True
        and ((row.get("checkpoint_activation") or {}).get(
            "post_settle_page_verification"
        ) or {}).get("matches") is False
        and (row.get("failure_provenance") or {}).get("evaluator_exception") is False
    }
    if verified_receipt_ids != declared_ids:
        return normalized
    if not isinstance(normalized.get("unit_evidence"), Mapping):
        normalized["unit_evidence"] = {
            key: _json_clone(closure[key], field=f"unit_evidence.{key}")
            for key in (
                *_UNIT_CLOSURE_FIELDS,
                "unit_quantifier",
                "minimum_successes",
                "evidence_state",
            )
            if key in closure
        }
    timeline = normalized.get("action_timeline")
    if not isinstance(timeline, dict):
        return normalized
    events = [
        dict(row)
        for row in timeline.get("events") or []
        if isinstance(row, Mapping)
    ]
    events.extend(
        [
            {
                "phase": "target_resolution",
                "t_rel_ms": 0.0,
                "t_rel_s": 0.0,
                "confidence": "high",
                "resolution_status": "all_units_page_drift_negative",
                "all_units_page_drift_negative": True,
                "marker_role": "action_precondition_negative",
            },
            {
                "phase": "feedback_observation",
                "t_rel_ms": 0.0,
                "t_rel_s": 0.0,
                "accepted_response": False,
                "responded": False,
                "failure": "page_drifted_before_action",
                "all_units_page_drift_negative": True,
                "marker_role": "action_precondition_negative",
            },
        ]
    )
    timeline["events"] = events
    normalized["action_timeline"] = timeline
    normalized["page_drift_classification"] = "model_caused_pre_action_drift_scoreable_negative"
    return normalized


def _normalize_fixed_slot_process_evidence(
    episode: Mapping[str, Any],
    contract: Mapping[str, Any],
) -> dict[str, Any]:


    normalized = _json_clone(episode, field="episode")
    if str(normalized.get("strategy_id") or "") != "process.auto_staged_sequence":
        return normalized
    process = normalized.get("process_timeline")
    video = normalized.get("temporal_video")
    if not isinstance(process, dict) or not isinstance(video, dict):
        return normalized
    invalid_reasons = set(process.get("evaluator_invalid_reasons") or [])
    if invalid_reasons != {"insufficient_dense_timeline"}:
        return normalized
    fixed_rows = [
        row
        for row in video.get("declared_stage_keyframes") or []
        if isinstance(row, Mapping) and row.get("unit_id") and row.get("file")
    ]
    declared = list(contract["declared_unit_ids"])
    judge_video = normalized.get("judge_temporal_video")
    if not isinstance(judge_video, Mapping) or judge_video.get("available") is not True:
        return normalized

    source_closure = process.get("unit_evidence")
    if not isinstance(source_closure, Mapping):
        return normalized
    per_unit_by_id = {
        str(row.get("unit_id") or ""): dict(row)
        for row in source_closure.get("per_unit_evidence") or []
        if isinstance(row, Mapping)
    }
    per_channel_by_id = {
        str(row.get("unit_id") or ""): dict(row)
        for row in source_closure.get("per_response_channel_outcomes") or []
        if isinstance(row, Mapping)
    }
    if not all(unit_id in per_unit_by_id and unit_id in per_channel_by_id for unit_id in declared):
        return normalized
    fixed_row_by_id = {
        str(row["unit_id"]): row
        for row in fixed_rows
        if str(row["unit_id"]) in declared
    }

    closure = {
        **dict(source_closure),
        "attempted_unit_ids": declared,
        "accepted_unit_ids": declared,
        "failed_unit_ids": [],
        "missing_unit_ids": [],
        "collection_complete": True,
        "evidence_state": "scoreable",
        "evaluator_invalid_reasons": [],
        "closure_semantics": (
            "the complete formal process video covers the declared observation "
            "window; accepted_unit_ids means evidence availability, not semantic success"
        ),
        "sampling_diagnostics": ["insufficient_dense_timeline"],
        "per_unit_evidence": [
            {
                **per_unit_by_id[unit_id],
                "evidence_state": "scoreable",
                "evaluator_invalid_reasons": [],
                **(
                    {"fixed_slot_file": str(fixed_row_by_id[unit_id]["file"])}
                    if unit_id in fixed_row_by_id
                    else {}
                ),
                "semantic_status": "judge_required",
            }
            for unit_id in declared
        ],
        "per_response_channel_outcomes": [
            {
                **per_channel_by_id[unit_id],
                "channels": [
                    {
                        **dict(channel),
                        "outcome": "captured_for_judge",
                        "appeared": None,
                        "visible": None,
                    }
                    for channel in per_channel_by_id[unit_id].get("channels") or []
                    if isinstance(channel, Mapping)
                ],
            }
            for unit_id in declared
        ],
    }
    process["evidence_state"] = "scoreable_negative"
    process["evaluator_invalid_reasons"] = []
    process["sampling_diagnostics"] = ["insufficient_dense_timeline"]
    process["fixed_slot_unit_ids"] = [
        unit_id for unit_id in declared if unit_id in fixed_row_by_id
    ]
    process["unit_evidence"] = closure
    for run in process.get("runs") or []:
        if not isinstance(run, dict):
            continue
        summary = run.get("summary")
        if not isinstance(summary, dict):
            continue
        if set(summary.get("evaluator_invalid_reasons") or []) != {
            "insufficient_dense_timeline"
        }:
            continue
        summary["evidence_state"] = "scoreable_negative"
        summary["evidence_valid"] = True
        summary["evaluator_invalid_reasons"] = []
        if not summary.get("scoreable_negative_reasons"):
            summary["scoreable_negative_reasons"] = [
                "declared_states_not_bound_in_dense_timeline"
            ]
        summary["sampling_diagnostics"] = ["insufficient_dense_timeline"]
    normalized["unit_evidence"] = closure
    return normalized


def _reject_unresolved_interaction_locator(
    episode: Mapping[str, Any],
    unit_closure: Mapping[str, Any],
) -> None:
    resolution = episode.get("target_resolution_trace")
    resolution = resolution if isinstance(resolution, Mapping) else {}
    status = str(
        resolution.get("resolution_status")
        or episode.get("resolution_status")
        or ""
    )
    search_coverage = resolution.get("search_coverage")
    search_coverage = search_coverage if isinstance(search_coverage, Mapping) else {}
    if (
        status == "confirmed_no_actionable_candidate"
        and resolution.get("confidence") == "high"
        and search_coverage.get("exhaustive_for_confirmed_absence") is True
        and search_coverage.get("unknown_visual_surface_present") is not True
        and search_coverage.get("source_behavior_present") is not True
    ):
        return
    unresolved_statuses = {
        "unresolved_locator_error",
        "locator_unresolved_or_unsupported",
        "unresolved_actionable_candidates",
        "action_delivered_target_binding_ambiguous",


        "action_navigated_off_contract_page",
    }
    declared = {
        str(value)
        for value in unit_closure.get("declared_unit_ids") or []
        if str(value).strip()
    }
    accepted = {
        str(value)
        for value in unit_closure.get("accepted_unit_ids") or []
        if str(value).strip()
    }
    failed = {
        str(value)
        for value in unit_closure.get("failed_unit_ids") or []
        if str(value).strip()
    }
    missing = {
        str(value)
        for value in unit_closure.get("missing_unit_ids") or []
        if str(value).strip()
    }
    unit_rows = unit_closure.get("per_unit_evidence")
    complete_resolved_closure = (
        status not in unresolved_statuses
        and
        unit_closure.get("collection_complete") is True
        and bool(declared)
        and accepted | failed == declared
        and accepted.isdisjoint(failed)
        and not missing
        and isinstance(unit_rows, Sequence)
        and not isinstance(unit_rows, (str, bytes, bytearray))
        and {
            str(row.get("unit_id") or "")
            for row in unit_rows
            if isinstance(row, Mapping)
        }
        == declared
        and all(
            isinstance(row, Mapping)
            and str(row.get("terminal_status") or "") not in unresolved_statuses
            and row.get("evidence_state") != "evaluator_invalid"
            and not row.get("evaluator_invalid_reason")
            and not row.get("evaluator_invalid_reasons")
            for row in unit_rows
        )
    )
    if complete_resolved_closure:
        return
    outcomes = (
        episode.get("per_declared_target_outcomes")
        or resolution.get("per_declared_target_outcomes")
        or []
    )
    closure = episode.get("unit_evidence")
    closure = closure if isinstance(closure, Mapping) else episode
    declared_unit_ids = {
        str(value)
        for value in closure.get("declared_unit_ids") or []
        if str(value).strip()
    }
    failed_unit_ids = {
        str(value)
        for value in closure.get("failed_unit_ids") or []
        if str(value).strip()
    }
    accepted_unit_ids = {
        str(value)
        for value in closure.get("accepted_unit_ids") or []
        if str(value).strip()
    }
    missing_unit_ids = {
        str(value)
        for value in closure.get("missing_unit_ids") or []
        if str(value).strip()
    }
    closure_rows = closure.get("per_unit_evidence")
    complete_confirmed_absence_closure = (
        closure.get("collection_complete") is True
        and bool(declared_unit_ids)
        and failed_unit_ids == declared_unit_ids
        and not accepted_unit_ids
        and not missing_unit_ids
        and isinstance(closure_rows, Sequence)
        and not isinstance(closure_rows, (str, bytes, bytearray))
        and {str(row.get("unit_id") or "") for row in closure_rows if isinstance(row, Mapping)}
        == declared_unit_ids
        and all(
            isinstance(row, Mapping)
            and str(row.get("terminal_status") or "") == "target_absent_confirmed"
            and not row.get("evaluator_invalid_reasons")
            for row in closure_rows
        )
    )
    confirmed_absence_by_unit = bool(outcomes) and all(
        isinstance(row, Mapping)
        and str(row.get("terminal_status") or "") == "target_absent_confirmed"
        and not row.get("evaluator_invalid_reason")
        for row in outcomes
    )
    if (
        confirmed_absence_by_unit
        and (
            complete_confirmed_absence_closure
            or (
                search_coverage.get("page_accessible") is not False
                and search_coverage.get("locator_completed_without_error") is True
                and search_coverage.get("exhaustive_for_confirmed_absence") is True
                and search_coverage.get("unknown_visual_surface_present") is not True
                and search_coverage.get("source_behavior_present") is not True
            )
        )
    ):
        return
    unresolved_targets = [
        str(row.get("unit_id") or row.get("target") or "")
        for row in outcomes
        if isinstance(row, Mapping)
        and str(row.get("terminal_status") or "") in unresolved_statuses
    ]
    if status in unresolved_statuses or unresolved_targets:


        raise _ProjectionError(
            "interaction_media_needs_recollect",
            "declared interaction target could not be resolved or bound; evidence requires recollection",
            field="target_resolution_trace/resolution_status",
            details={
                "disposition": "needs_recollect",
                "resolution_status": status,
                "unresolved_targets": unresolved_targets,
            },
        )


def _confirmed_absence_unit_closure(
    contract: Mapping[str, Any], absence: Mapping[str, Any]
) -> dict[str, Any]:


    unobserved = absence.get("evidence_type") == "degraded_page_no_evidence"
    unit_outcome = "unobserved_incomplete_capture" if unobserved else "failed_confirmed_page_absence"
    channel_outcome = (
        "unobserved_incomplete_capture" if unobserved else "not_renderable_confirmed_page_absence"
    )
    declared = list(contract["declared_unit_ids"])
    unit_rows = {
        str(row.get("unit_id") or row.get("id")): row
        for row in contract.get("declared_units") or []
        if isinstance(row, Mapping)
    }
    return {
        "unit_quantifier": contract["unit_quantifier"],
        "minimum_successes": contract["minimum_successes"],
        "declared_unit_ids": declared,
        "attempted_unit_ids": [] if unobserved else declared,
        "accepted_unit_ids": [],
        "failed_unit_ids": [] if unobserved else declared,
        "missing_unit_ids": declared if unobserved else [],
        "collection_complete": not unobserved,
        "per_unit_evidence": {
            unit_id: {
                "unit_id": unit_id,
                "outcome": unit_outcome,
                "evidence_type": absence.get("evidence_type"),
                "page": absence.get("page"),
                "evidence_ref": "reason" if unobserved else "playwright_navigation.confirmed_total_pages",
            }
            for unit_id in declared
        },
        "per_response_channel_outcomes": {
            unit_id: {
                "unit_id": unit_id,
                "outcome": channel_outcome,
                "channels": [
                    {
                        "channel": str(channel),
                        "outcome": channel_outcome,
                    }
                    for channel in (
                        unit_rows.get(unit_id, {}).get("expected_response_channels") or []
                    )
                ],
            }
            for unit_id in declared
        },
    }


def _process_coverage_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result = _allowed_scalars(value, ("ratio", "complete"))
    result["expected_ids"] = _string_list(value.get("expected_ids"))
    result["observed_ids"] = _string_list(value.get("observed_ids"))
    return result


def _process_stage_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result = _allowed_scalars(value, ("stage_id", "ordinal", "semantic_label", "sample_index"))
    result["target_ids"] = _string_list(value.get("target_ids"))
    return result


def _process_summary_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result = _allowed_scalars(
        value,
        (
            "evidence_state",
            "evidence_valid",
            "sample_count",
            "maximum_sample_gap_ms",
            "maximum_allowed_sample_gap_ms",
            "dense_timeline_valid",
            "unique_state_count",
            "minimum_distinct_states",
            "minimum_distinct_states_met",
            "order_valid",
            "terminal_reached",
            "terminal_stable",
            "longest_terminal_streak_samples",
            "objective_facts_complete",
        ),
    )
    result["evaluator_invalid_reasons"] = _string_list(value.get("evaluator_invalid_reasons"))
    result["scoreable_negative_reasons"] = _string_list(value.get("scoreable_negative_reasons"))
    result["sampling_diagnostics"] = _string_list(value.get("sampling_diagnostics"))
    for field in ("node_coverage", "edge_coverage", "region_coverage"):
        result[field] = _process_coverage_projection(value.get(field))
    path = value.get("path_coverage")
    if isinstance(path, Mapping):
        result["path_coverage"] = {
            **_allowed_scalars(path, ("target_ratio", "complete")),
            "expected_stages": _string_matrix(path.get("expected_stages")),
            "observed_stages": _string_matrix(path.get("observed_stages")),
        }
    result["stage_activation_samples"] = [
        _process_stage_projection(row)
        for row in value.get("stage_activation_samples") or []
        if isinstance(row, Mapping)
    ]
    result["bundled_stage_groups"] = [
        {
            **_allowed_scalars(row, ("sample_index",)),
            "stage_ids": _string_list(row.get("stage_ids")),
            "semantic_labels": _string_list(row.get("semantic_labels")),
        }
        for row in value.get("bundled_stage_groups") or []
        if isinstance(row, Mapping)
    ]
    result["order_violations"] = [
        _allowed_scalars(
            row,
            ("earlier_target", "earlier_sample", "later_target", "later_sample"),
        )
        for row in value.get("order_violations") or []
        if isinstance(row, Mapping)
    ]
    result["terminal_targets"] = _string_list(value.get("terminal_targets"))
    page_identity = value.get("page_identity")
    if isinstance(page_identity, Mapping):
        result["page_identity"] = {
            **_allowed_scalars(page_identity, ("expected", "reliable", "matches")),
            "observed": _string_list(page_identity.get("observed")),
        }
    runtime = value.get("runtime")
    if isinstance(runtime, Mapping):
        result["runtime"] = _allowed_scalars(
            runtime,
            ("observed", "valid", "error_count", "document_navigation_count"),
        )
    zero_input = value.get("zero_input")
    if isinstance(zero_input, Mapping):
        result["zero_input"] = _allowed_scalars(
            zero_input,
            ("observed", "valid", "trusted_input_event_count"),
        )
    observations = value.get("observation_trajectories")
    if isinstance(observations, Mapping):
        result["observation_trajectories"] = {
            str(target_id): {
                **_allowed_scalars(
                    row,
                    (
                        "semantic_label",
                        "response_channel",
                        "response_relation",
                        "sample_count",
                        "visible_sample_count",
                        "position_changed",
                        "transform_changed",
                        "text_changed",
                        "state_changed",
                        "expected_stage_transition_count",
                        "observed_stage_transition_count",
                        "correlated_transition_count",
                        "follows_stage",
                    ),
                ),
                "stage_transition_checks": [
                    _allowed_scalars(
                        check,
                        (
                            "from_stage_index",
                            "to_stage_index",
                            "position_delta_px",
                            "text_changed",
                            "state_changed",
                            "transform_changed",
                            "declared_channel_changed",
                        ),
                    )
                    for check in row.get("stage_transition_checks") or []
                    if isinstance(check, Mapping)
                ],
            }
            for target_id, row in observations.items()
            if isinstance(row, Mapping)
        }
    unit_evidence = value.get("unit_evidence")
    if isinstance(unit_evidence, Mapping):
        result["unit_evidence"] = _json_clone(
            unit_evidence, field="process_summary.unit_evidence"
        )
    return result


def _process_timeline_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    contract = value.get("contract")
    projected = _allowed_scalars(
        value,
        (
            "schema_version",
            "strategy_id",
            "time_origin",
            "sample_interval_ms",
            "timeout_ms",
            "primary_run_index",
            "secondary_run_index",
            "primary_query_owned",
            "secondary_diagnostic_only",
            "media_alignment",
            "evidence_state",
        ),
    )
    projected["evaluator_invalid_reasons"] = _string_list(value.get("evaluator_invalid_reasons"))
    projected["scoreable_negative_reasons"] = _string_list(value.get("scoreable_negative_reasons"))
    projected["sampling_diagnostics"] = _string_list(value.get("sampling_diagnostics"))
    projected["fixed_slot_unit_ids"] = _string_list(value.get("fixed_slot_unit_ids"))
    if isinstance(contract, Mapping):
        projected["contract"] = {
            **_allowed_scalars(contract, ("expected_page_identity", "minimum_distinct_states")),
            "stages": [
                _process_stage_projection(stage)
                for stage in contract.get("stages") or []
                if isinstance(stage, Mapping)
            ],
            "terminal_targets": _string_list(contract.get("terminal_targets")),
        }
    runs = []
    for run in value.get("runs") or []:
        if not isinstance(run, Mapping):
            continue
        preparation = run.get("pre_entry_preparation")
        baseline = run.get("pre_entry_baseline")
        activation = run.get("activation")
        dense_samples = []
        for sample in run.get("dense_samples") or []:
            if not isinstance(sample, Mapping):
                continue
            dense_samples.append(
                {
                    **_allowed_scalars(
                        sample,
                        (
                            "sample_index",
                            "t_rel_s",
                            "state_signature",
                            "page_identity",
                            "page_identity_reliable",
                            "trusted_input_event_count",
                        ),
                    ),
                    "active_target_ids": _string_list(sample.get("active_target_ids")),
                }
            )
        runs.append(
            {
                **_allowed_scalars(run, ("run_index", "role", "time_origin", "run_origin_t_rel_s")),
                "pre_entry_preparation": _allowed_scalars(
                    preparation,
                    (
                        "performed",
                        "verified",
                        "mode",
                        "target_page",
                        "departure_page",
                        "departure_page_identity",
                        "page_reload_performed",
                        "error_present",
                    ),
                )
                if isinstance(preparation, Mapping)
                else {},
                "pre_entry_baseline": {
                    **_allowed_scalars(
                        baseline,
                        ("captured", "t_rel_s", "state_signature", "page_identity", "page_identity_reliable"),
                    ),
                    "active_target_ids": _string_list(baseline.get("active_target_ids")),
                }
                if isinstance(baseline, Mapping)
                else {},
                "activation": _allowed_scalars(
                    activation,
                    ("kind", "completed", "error_present", "t_rel_s"),
                )
                if isinstance(activation, Mapping)
                else {},
                "dense_samples": dense_samples,
                "summary": _process_summary_projection(run.get("summary")),
            }
        )
    projected["runs"] = runs
    unit_evidence = value.get("unit_evidence")
    if isinstance(unit_evidence, Mapping):
        projected["unit_evidence"] = _json_clone(
            unit_evidence, field="process_timeline.unit_evidence"
        )
    return projected


def _process_facts_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {
        **_allowed_scalars(value, ("evidence_state", "repeat_stable", "repeat_is_diagnostic_only")),
        "evaluator_invalid_reasons": _string_list(value.get("evaluator_invalid_reasons")),
        "scoreable_negative_reasons": _string_list(value.get("scoreable_negative_reasons")),
        "primary": _process_summary_projection(value.get("primary")),
        "secondary": _process_summary_projection(value.get("secondary")),
    }


def _interaction_attempt(episode: Mapping[str, Any], action: str) -> Mapping[str, Any] | None:
    attempts = episode.get("episodes")
    if not isinstance(attempts, Sequence) or isinstance(attempts, (str, bytes, bytearray)):
        return None
    for attempt in attempts:
        if isinstance(attempt, Mapping) and str(attempt.get("action") or "") == action:
            return attempt
    return None


def _trigger_observation(
    episode: Mapping[str, Any], timeline: Sequence[Mapping[str, Any]]
) -> dict[str, Any] | None:


    declared = str(episode.get("declared_action") or "").strip().lower()
    if not declared:
        return None
    if declared not in {"drag", "slider"}:
        return None
    attempts = episode.get("episodes")
    alternate_actions: list[str] = []
    if isinstance(attempts, Sequence) and not isinstance(
        attempts, (str, bytes, bytearray)
    ):
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                continue
            alternate = attempt.get("alternate_trigger")
            if not isinstance(alternate, Mapping):
                continue
            observed = str(alternate.get("action") or "").strip().lower()
            if (
                observed
                and observed != declared
                and attempt.get("alternate_checkpoint_state_reached") is True
                and attempt.get("accepted_response") is not True
                and observed not in alternate_actions
            ):
                alternate_actions.append(observed)
    if len(alternate_actions) == 1:
        return {
            "mode": "alternate",
            "declared_action": declared,
            "observed_action": alternate_actions[0],
            "declared_action_observed": False,
        }
    phases = {str(event.get("phase") or "") for event in timeline}
    if {
        "pointerdown",
        "checkpoint_during_drag",
        "pointerup",
    }.issubset(phases):
        return {
            "mode": "declared",
            "declared_action": declared,
            "observed_action": declared,
            "declared_action_observed": True,
        }
    return {
        "mode": "unresolved",
        "declared_action": declared,
        "observed_action": None,
        "declared_action_observed": False,
    }


def _canonical_temporal_timeline(
    episode: Mapping[str, Any], events: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:


    normalized = [dict(event) for event in events]
    action = str(episode.get("declared_action") or "")
    if action not in {"drag", "slider"}:
        return normalized

    attempt = _interaction_attempt(episode, action)
    if attempt is None:
        return normalized
    physical_action = (
        attempt.get("physical_pointer_action") is True
        or attempt.get("action_delivery_verified") is True
    )
    if not physical_action or attempt.get("action_error") is not None:
        return normalized

    phases = {str(event.get("phase") or "") for event in normalized}
    trusted_down = next(
        (
            event
            for event in normalized
            if event.get("phase") == "trusted_event"
            and str(event.get("event_type") or "").lower() in {"pointerdown", "mousedown"}
        ),
        None,
    )
    action_start = next(
        (
            event
            for event in normalized
            if event.get("phase") == "action_start" and event.get("action") == action
        ),
        None,
    )
    action_end = next(
        (
            event
            for event in normalized
            if event.get("phase") == "action_end" and event.get("action") == action
        ),
        None,
    )

    if "pointerdown" not in phases and trusted_down is not None:
        normalized.append(
            {
                "phase": "pointerdown",
                "t_rel_s": trusted_down.get("t_rel_s"),
                "event_type": trusted_down.get("event_type"),
                "derived_from": "trusted_event",
            }
        )

    shots = attempt.get("shots")
    has_mid_capture = isinstance(shots, Mapping) and bool(shots.get("mid"))
    start_time = (
        trusted_down.get("t_rel_s") if trusted_down is not None else None
    ) or (action_start.get("t_rel_s") if action_start is not None else None)
    end_time = action_end.get("t_rel_s") if action_end is not None else None
    if (
        "checkpoint_during_drag" not in phases
        and has_mid_capture
        and isinstance(start_time, (int, float))
        and isinstance(end_time, (int, float))
        and end_time > start_time
    ):
        normalized.append(
            {
                "phase": "checkpoint_during_drag",
                "t_rel_s": round((float(start_time) + float(end_time)) / 2.0, 4),
                "derived_from": "captured_mid_frame",
            }
        )

    if (
        "pointerup" not in phases
        and action_end is not None
        and isinstance(end_time, (int, float))
    ):
        normalized.append(
            {
                "phase": "pointerup",
                "t_rel_s": end_time,
                "derived_from": "successful_action_end",
            }
        )

    return sorted(
        normalized,
        key=lambda event: (
            float(event.get("t_rel_s"))
            if isinstance(event.get("t_rel_s"), (int, float))
            else float("inf")
        ),
    )


def _video_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    video = _allowed_scalars(value, _VIDEO_SCALAR_FIELDS)
    for field in ("requested_times_s", "source_times_s"):
        times = _number_list(value.get(field))
        if times is not None:
            video[field] = times
    source_crop = _box(value.get("source_crop"))
    if source_crop is not None:
        video["source_crop"] = source_crop
    return video


def _keyframe_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    projected = _allowed_scalars(
        value,
        ("file", "requested_time_s", "source_time_s", "sha256", "attachment_label"),
    )
    roles = value.get("checkpoint_roles")
    if isinstance(roles, Sequence) and not isinstance(roles, (str, bytes, bytearray)):
        projected["checkpoint_roles"] = [str(role) for role in roles if str(role)]
    return projected


def _roi_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    roi: dict[str, Any] = {}
    for field in ("target", "reference"):
        bbox = _box(value.get(field))
        if bbox is not None:
            roi[field] = bbox
    labels = value.get("target_labels")
    if isinstance(labels, Sequence) and not isinstance(labels, (str, bytes, bytearray)):
        roi["target_labels"] = [label for label in labels if isinstance(label, str)]
    if isinstance(value.get("attribution"), str):
        roi["attribution"] = value["attribution"]
    return roi


def _content_settle_projection(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return _allowed_scalars(
        value,
        (
            "settled",
            "elapsed_ms",
            "sample_count",
            "remaining_information_bearing_animation_count",
            "bounded_timeout",
            "content_signature_stable",
            "content_signature",
            "policy",
        ),
    )


def _diagnostic_details(value: Mapping[str, Any]) -> dict[str, Any]:
    return _allowed_scalars(value, _DIAGNOSTIC_DETAIL_FIELDS)


def _root(model_dir: str | Path) -> Path:
    root = Path(model_dir).resolve()
    if not root.is_dir():
        raise _ProjectionError("missing_model_artifact", f"model artifact directory does not exist: {root}")
    return root


def _read_json(root: Path, relative: str, *, required: bool = True) -> dict[str, Any]:
    path = root / relative
    if os.environ.get("NOVAPPTBENCH_SUSTAINED_OVERLAY") == "1":
        overlay_path = root / ".sustained-overlay" / relative
        if overlay_path.is_file():
            path = overlay_path
    if not path.is_file():
        if required:
            raise _ProjectionError("missing_trace", f"required vendor trace is missing: {relative}", field=relative)
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise _ProjectionError("invalid_trace_json", f"could not read {relative}: {exc}", field=relative) from exc
    if not isinstance(value, dict):
        raise _ProjectionError("invalid_trace_json", f"vendor trace must be a JSON object: {relative}", field=relative)
    return value


def _positive_page(value: Any) -> int:
    try:
        page = int(value)
    except (TypeError, ValueError):
        raise _ProjectionError("invalid_page", "projection requires a positive page number", field="page") from None
    if page < 1:
        raise _ProjectionError("invalid_page", "projection requires a positive page number", field="page")
    return page


def _selection_page(selection: Mapping[str, Any]) -> int:
    bindings = selection.get("bindings") if isinstance(selection.get("bindings"), Mapping) else {}
    return _positive_page(selection.get("page") or bindings.get("page"))


def _selection_id(selection: Mapping[str, Any]) -> str:
    value = str(selection.get("selection_id") or selection.get("id") or "").strip()
    if not value:
        raise _ProjectionError("invalid_selection", "compiled selection requires selection_id", field="selection_id")
    return value


def _selection_strategy(selection: Mapping[str, Any]) -> str:
    contract = selection.get("contract") if isinstance(selection.get("contract"), Mapping) else {}
    evidence = contract.get("evidence") if isinstance(contract.get("evidence"), Mapping) else {}
    direct = str(selection.get("strategy_id") or "").strip()
    nested = str(evidence.get("strategy_id") or "").strip()
    if not direct or (nested and nested != direct):
        raise _ProjectionError(
            "invalid_selection_strategy",
            "compiled selection strategy is missing or disagrees with contract.evidence.strategy_id",
            field="strategy_id",
        )
    return direct


def _page_trace(root: Path, relative: str, page: int) -> dict[str, Any]:
    trace = _read_json(root, relative)
    pages = trace.get("pages")
    if not isinstance(pages, Mapping) or not isinstance(pages.get(str(page)), Mapping):
        raise _ProjectionError(
            "missing_page_evidence",
            f"{relative} has no evidence for page {page}",
            field=f"{relative}#pages/{page}",
        )
    return dict(pages[str(page)])


def _valid_sha256(value: Any, *, field: str) -> str:
    digest = str(value or "").strip().lower()
    if not _SHA256_RE.fullmatch(digest):
        raise _ProjectionError("invalid_deck_sha256", f"{field} requires a lowercase SHA-256 digest", field=field)
    return digest


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _raw_media_path(value: Any, *, field: str) -> tuple[str, str | None]:
    expected_sha: str | None = None
    if isinstance(value, Mapping):
        raw = value.get("file") or value.get("path") or value.get("ref")
        if value.get("sha256") is not None:
            expected_sha = str(value.get("sha256") or "").lower()
    else:
        raw = value
    raw_text = str(raw or "").strip()
    if not raw_text:
        raise _ProjectionError("missing_media_path", f"{field} has no media path", field=field)
    return raw_text, expected_sha


def _media_ref(root: Path, value: Any, *, field: str, kind: str) -> dict[str, Any]:
    raw, expected_sha = _raw_media_path(value, field=field)
    source = Path(raw)
    if source.is_absolute():
        candidate = source.resolve()
    elif len(source.parts) == 1:
        candidate = (root / "screenshots" / source).resolve()
    else:
        candidate = (root / source).resolve()
    try:
        relative = candidate.relative_to(root)
    except ValueError:
        raise _ProjectionError(
            "media_outside_artifact",
            f"{field} resolves outside the model artifact",
            field=field,
            details={"path": raw},
        ) from None
    if not candidate.is_file():
        raise _ProjectionError(
            "missing_media",
            f"{field} does not resolve to an existing file",
            field=field,
            details={"path": relative.as_posix()},
        )
    digest = _sha256_file(candidate)
    if expected_sha is not None and expected_sha != digest:
        raise _ProjectionError(
            "media_sha256_mismatch",
            f"{field} SHA-256 does not match the recorded digest",
            field=field,
            details={"path": relative.as_posix(), "expected": expected_sha, "actual": digest},
        )
    return {"kind": kind, "path": relative.as_posix(), "sha256": digest}


def _static_image_ref(
    root: Path,
    value: Any,
    *,
    field: str = "settled_screenshot",
) -> dict[str, Any]:
    ref = _media_ref(root, value, field=field, kind="image")
    path = root / ref["path"]
    try:
        with Image.open(path) as image:
            width, height = image.size
            image_format = str(image.format or "").lower()
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise _ProjectionError(
            "invalid_full_page_image",
            f"{field} is not a decodable full-page image: {exc}",
            field=field,
        ) from exc
    if (width, height) != (VIEWPORT["width"], VIEWPORT["height"]):
        raise _ProjectionError(
            "invalid_full_page_image_dimensions",
            f"{field} must be 1280x720",
            field=field,
            details={"width": width, "height": height},
        )
    return {**ref, "width": width, "height": height, "format": image_format}


def _append_unique_media(
    media: list[dict[str, Any]],
    ref: dict[str, Any],
) -> str:
    digest = str(ref.get("sha256") or "")
    for index, existing in enumerate(media):
        if digest and str(existing.get("sha256") or "") == digest:
            kind = str(existing.get("kind") or "media")
            return str(existing.get("label") or f"{kind}-{index + 1}")
    media.append(ref)
    kind = str(ref.get("kind") or "media")
    return str(ref.get("label") or f"{kind}-{len(media)}")


def _settled_frame(entry: Mapping[str, Any]) -> dict[str, Any]:
    frames = [dict(frame) for frame in entry.get("frames") or [] if isinstance(frame, Mapping)]
    candidates = []
    for frame in frames:
        try:
            requested = float(frame.get("requested_time_s"))
        except (TypeError, ValueError):
            continue
        if requested >= 3.95 and frame.get("screenshot"):
            candidates.append((requested, frame))
    if not candidates:
        raise _ProjectionError(
            "missing_settled_frame",
            "entry trace has no explicit 4-second settled screenshot",
            field="probes/entry_reveal_trace.json#frames",
        )
    return max(candidates, key=lambda row: row[0])[1]


def _requested_page_surface_fallback(
    root: Path,
    page: int,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]:

    continuous = _page_trace(root, "probes/continuous_trace.json", page)
    video = continuous.get("temporal_video")
    if not isinstance(video, Mapping) or video.get("available") is not True:
        raise _ProjectionError(
            "missing_requested_page_surface",
            "no full-page browser observation is available for the requested page",
            field=f"probes/continuous_trace.json#pages/{page}/temporal_video",
        )
    if video.get("page_identity_matches") is not True:
        raise _ProjectionError(
            "unverified_requested_page_surface",
            "the fallback full-page browser observation is not the requested page",
            field=f"probes/continuous_trace.json#pages/{page}/temporal_video/page_identity_matches",
        )
    keyframes = [
        row
        for row in video.get("keyframes") or []
        if isinstance(row, Mapping) and row.get("file")
    ]
    if not keyframes:
        raise _ProjectionError(
            "missing_requested_page_surface_frame",
            "the fallback full-page browser observation has no keyframe",
            field=f"probes/continuous_trace.json#pages/{page}/temporal_video/keyframes",
        )
    return continuous, video, keyframes[-1]


def _runtime_profile_id(value: str) -> str:
    profile_id = str(value or "").strip()
    if not profile_id:
        raise _ProjectionError(
            "missing_runtime_profile",
            "evaluation_runtime_profile_id is required for formal evidence",
            field="evaluation_runtime_profile_id",
        )
    return profile_id


def _static_evidence(root: Path, page: int, runtime_profile_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    entry = _page_trace(root, "probes/entry_reveal_trace.json", page)
    entry_verified = entry.get("evidence_page_verified") is True
    deck_sha256 = _valid_sha256(entry.get("deck_sha256"), field="entry.deck_sha256")
    if entry_verified:
        frame = _settled_frame(entry)
        screenshot = _static_image_ref(root, frame.get("screenshot"))
        state = frame.get("state") if isinstance(frame.get("state"), Mapping) else {}
        if "errs" not in state:
            raise _ProjectionError("missing_runtime_state", "settled frame requires explicit runtime error state")
        static_source = "verified_entry_settled_frame"
    else:
        _continuous, _video, fallback_frame = _requested_page_surface_fallback(root, page)
        screenshot = _static_image_ref(root, fallback_frame.get("file"))
        state = {
            "errs": 0,
            "visibleText": str(entry.get("final_visible_text") or ""),
        }
        static_source = "requested_page_full_surface_fallback"
    layout = entry.get("layout_snapshot")
    if not isinstance(layout, Mapping):
        raise _ProjectionError("missing_layout_snapshot", "static evidence requires DOM/bbox/font layout snapshot")
    if layout.get("schema_version") != _LAYOUT_SCHEMA_VERSION:
        raise _ProjectionError("invalid_layout_schema", "static layout snapshot uses an unsupported schema")
    viewport = layout.get("viewport") if isinstance(layout.get("viewport"), Mapping) else {}
    if (int(viewport.get("width") or 0), int(viewport.get("height") or 0)) != (
        VIEWPORT["width"],
        VIEWPORT["height"],
    ):
        raise _ProjectionError("invalid_static_viewport", "static layout snapshot must use the 1280x720 viewport")
    if not isinstance(layout.get("font_resolution"), Mapping):
        raise _ProjectionError("missing_font_evidence", "static evidence requires resolved font facts")
    visible_text = str(state.get("visibleText") or entry.get("final_visible_text") or "")
    summary = {
        "page": page,
        "deck_sha256": deck_sha256,
        "evaluation_runtime_profile_id": runtime_profile_id,
        "settled_screenshot": {
            **_allowed_scalars(screenshot, ("kind", "sha256", "width", "height", "format")),
            "attachment_label": "image-1",
        },
        "visible_dom": {
            "text": visible_text,
            "text_length": len(visible_text),
            "text_evidence_kind": "dom_text_excerpt_summary",
            "text_excerpt_truncated": (
                state.get("visibleTextExcerptTruncated")
                if isinstance(state.get("visibleTextExcerptTruncated"), bool)
                else entry.get("final_visible_text_excerpt_truncated")
                if isinstance(entry.get("final_visible_text_excerpt_truncated"), bool)
                else None
            ),
            "visual_clipping_evidence": False,
        },
        "layout": _layout_projection(layout),
        "runtime": {
            "error_count": int(state.get("errs") or 0),
            "page_identity_verified": entry_verified,
        },
        "capture_source": static_source,
        "capture_diagnostic": (
            None
            if entry_verified
            else "entry navigation missed the requested page; the settled image is the later full-page browser observation of that requested page"
        ),
    }
    payload = static_evidence_payload(summary)
    return {
        "schema_version": payload["schema_version"],
        "evidence_type": payload["evidence_type"],
        "viewport": _allowed_scalars(payload["viewport"], ("width", "height")),
        "settled_capture_time_s": payload["settled_capture_time_s"],
        "summary": summary,
        "media_contract": _allowed_scalars(
            payload["media_contract"],
            ("settled_images", "temporal_video", "other_page_media"),
        ),
    }, [screenshot]


def _state_manifest_page(root: Path, page: int) -> Mapping[str, Any]:
    manifest = _read_json(root, "probes/state_evidence_manifest.json")
    if manifest.get("schema_version") != "dynamic_eval_state_evidence_manifest_v1":
        raise _ProjectionError(
            "invalid_state_evidence_manifest",
            "state evidence manifest uses an unsupported schema",
            field="probes/state_evidence_manifest.json#schema_version",
        )
    pages = manifest.get("pages")
    if not isinstance(pages, Mapping) or not isinstance(pages.get(str(page)), Mapping):
        raise _ProjectionError(
            "missing_state_evidence_page",
            f"state evidence manifest has no page {page}",
            field=f"probes/state_evidence_manifest.json#pages/{page}",
        )
    return pages[str(page)]


def _state_contract(
    page_manifest: Mapping[str, Any],
    plan: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    strategy_id = str(plan.get("strategy_id") or "")
    group_id = str(plan.get("group_id") or "")
    planned_contracts = page_manifest.get("planned_contracts")
    if isinstance(planned_contracts, Sequence) and not isinstance(
        planned_contracts, (str, bytes, bytearray)
    ):
        exact = [
            row
            for row in planned_contracts
            if isinstance(row, Mapping)
            and (
                not group_id
                or str(row.get("origin_contract_id") or row.get("contract_id") or "")
                == group_id
            )
            and (not strategy_id or str(row.get("strategy_id") or "") == strategy_id)
        ]
        if len(exact) > 1:
            raise _ProjectionError(
                "ambiguous_state_evidence_contract",
                "state evidence plan matches more than one planned runtime contract",
                details={"group_id": group_id, "strategy_id": strategy_id},
            )
        if exact:
            return exact[0]
    expected_units = {
        str(row.get("unit_id") or "")
        for row in plan.get("states") or []
        if isinstance(row, Mapping) and str(row.get("unit_id") or "")
    }
    if strategy_id.startswith("animation.sustained"):
        expected_units = set()
    matches = []
    for row in page_manifest.get("contracts") or []:
        if not isinstance(row, Mapping):
            continue
        if group_id and str(row.get("origin_contract_id") or ""):
            if str(row.get("origin_contract_id")) != group_id:
                continue
        if strategy_id and str(row.get("strategy_id") or "") != strategy_id:
            continue
        observed_units = {
            str(state.get("unit_id") or "")
            for state in row.get("states") or []
            if isinstance(state, Mapping) and str(state.get("unit_id") or "")
        }
        if expected_units and not expected_units.issubset(observed_units):
            continue
        matches.append(row)
    if len(matches) > 1:
        raise _ProjectionError(
            "ambiguous_state_evidence_contract",
            "state evidence plan matches more than one runtime contract",
            details={"strategy_id": strategy_id, "expected_units": sorted(expected_units)},
        )
    return matches[0] if matches else None


def _state_media_ref(root: Path, state: Mapping[str, Any]) -> dict[str, Any] | None:
    media = state.get("media")
    if not isinstance(media, Mapping) or not media.get("file"):
        return None
    ref = _static_image_ref(root, media.get("file"))
    expected = str(media.get("sha256") or "")
    if expected and ref["sha256"] != expected:
        raise _ProjectionError(
            "state_media_sha256_mismatch",
            "state screenshot SHA-256 does not match the runtime manifest",
            details={"expected": expected, "actual": ref["sha256"]},
        )
    return ref


def _state_contract_segments(
    contract: Mapping[str, Any] | None,
) -> list[Mapping[str, Any]]:
    if not isinstance(contract, Mapping):
        return []
    judge_media = contract.get("judge_media")
    segments = judge_media.get("segment_map") if isinstance(judge_media, Mapping) else None
    if not isinstance(segments, Sequence) or isinstance(
        segments, (str, bytes, bytearray)
    ):
        return []
    return [row for row in segments if isinstance(row, Mapping)]


def _state_operation_id(
    contract: Mapping[str, Any] | None,
    expected: Mapping[str, Any],
    observed: Mapping[str, Any] | None,
) -> str:
    direct = str(
        expected.get("operation_id") or (observed or {}).get("operation_id") or ""
    ).strip()
    if direct:
        return direct

    state_id = str(expected.get("state_id") or "").strip()
    unit_id = str(expected.get("unit_id") or (observed or {}).get("unit_id") or "").strip()
    segments = _state_contract_segments(contract)
    state_operations = {
        str(segment.get("operation_id") or "").strip()
        for segment in segments
        if state_id
        and state_id in {str(value) for value in segment.get("state_ids") or []}
        and str(segment.get("operation_id") or "").strip()
    }
    if len(state_operations) == 1:
        return next(iter(state_operations))

    unit_operations = {
        str(segment.get("operation_id") or "").strip()
        for segment in segments
        if unit_id
        and str(segment.get("unit_id") or "").strip() == unit_id
        and str(segment.get("operation_id") or "").strip()
    }
    return next(iter(unit_operations)) if len(unit_operations) == 1 else ""


def _observed_state_for_expected(
    states: Sequence[Mapping[str, Any]],
    expected: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    state_id = str(expected.get("state_id") or "").strip()
    operation_id = str(expected.get("operation_id") or "").strip()
    exact = [
        row
        for row in states
        if state_id and str(row.get("state_id") or "").strip() == state_id
    ]
    if operation_id:
        exact = [
            row
            for row in exact
            if str(row.get("operation_id") or "").strip() == operation_id
        ]
    if len(exact) == 1:
        return exact[0]
    if exact:
        exact_operations = {
            str(row.get("operation_id") or "").strip()
            for row in exact
            if str(row.get("operation_id") or "").strip()
        }
        if len(exact_operations) == 1:
            return exact[-1]
        return None

    role = str(expected.get("role") or "")
    unit_id = str(expected.get("unit_id") or "").strip()
    candidates = [
        row
        for row in states
        if (not unit_id or str(row.get("unit_id") or "").strip() == unit_id)
        and (
            str(row.get("role") or "") == role
            or role in {"after", "stage", "settled", "observed"}
            and str(row.get("role") or "") in {"after", "settled", "observed"}
        )
    ]
    if operation_id:
        candidates = [
            row
            for row in candidates
            if str(row.get("operation_id") or "").strip() == operation_id
        ]
    candidate_operations = {
        str(row.get("operation_id") or "").strip()
        for row in candidates
        if str(row.get("operation_id") or "").strip()
    }
    if len(candidates) == 1 or len(candidate_operations) == 1:
        return candidates[-1]
    return None


def _state_observation_page_identity(
    contract: Mapping[str, Any] | None,
    observed: Mapping[str, Any],
) -> bool | None:


    direct = observed.get("page_identity_matches")
    if isinstance(direct, bool):
        return direct
    segments = _state_contract_segments(contract)
    if not segments:
        return None
    operation_id = str(observed.get("operation_id") or "")
    operation_identity = str(observed.get("operation_identity") or "")
    unit_id = str(observed.get("unit_id") or "")
    state_id = str(observed.get("state_id") or "")
    unit_operation_ids = {
        str(segment.get("operation_id") or "")
        for segment in segments
        if unit_id
        and str(segment.get("unit_id") or "") == unit_id
        and str(segment.get("operation_id") or "")
    }
    matches: list[bool] = []
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        if operation_id and str(segment.get("operation_id") or "") != operation_id:
            continue
        if not operation_id and operation_identity and str(
            segment.get("operation_identity") or ""
        ) != operation_identity:
            continue
        if (
            not operation_id
            and not operation_identity
            and unit_id
            and (
                len(unit_operation_ids) != 1
                or str(segment.get("unit_id") or "") != unit_id
            )
        ):
            continue
        segment_state_ids = {
            str(value) for value in segment.get("state_ids") or [] if str(value)
        }
        if state_id and segment_state_ids and state_id not in segment_state_ids:
            continue
        identity = segment.get("after_page_identity")
        if (
            isinstance(identity, Mapping)
            and isinstance(identity.get("matches"), bool)
            and _identity_page_number(
                identity.get("observed_page")
                or identity.get("observed_page_identity")
                or identity.get("actual_page")
            )
            is not None
        ):
            matches.append(identity["matches"])
    if not matches:
        return None
    return all(matches)


def _manifest_state_plans(page_manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    plans: list[dict[str, Any]] = []
    for contract in page_manifest.get("planned_contracts") or []:
        if not isinstance(contract, Mapping):
            continue
        states = [
            {
                "state_id": str(state.get("state_id") or ""),
                "role": str(state.get("role") or ""),
                "unit_id": state.get("unit_id"),
                "operation_id": state.get("operation_id"),
                "label": str(state.get("label") or ""),
            }
            for state in contract.get("states") or []
            if isinstance(state, Mapping)
            and str(state.get("state_id") or "")
            and str(state.get("state_id") or "") != "baseline"
        ]
        if not states:
            continue
        plans.append(
            {
                "group_id": str(
                    contract.get("origin_contract_id")
                    or contract.get("contract_id")
                    or ""
                ),
                "strategy_id": str(contract.get("strategy_id") or ""),
                "states": states,
            }
        )
    return plans


def _selection_state_plan(
    root: Path,
    *,
    page: int,
    selection: Mapping[str, Any],
) -> Mapping[str, Any] | None:
    explicit = selection.get("state_evidence_plan")
    if isinstance(explicit, Mapping):
        return explicit
    if not (root / "probes/state_evidence_manifest.json").exists():
        return None
    page_manifest = _state_manifest_page(root, page)
    plans = _manifest_state_plans(page_manifest)
    bindings = selection.get("bindings")
    bindings = bindings if isinstance(bindings, Mapping) else {}
    group_id = str(
        bindings.get("origin_contract_id")
        or selection.get("origin_contract_id")
        or ""
    )
    strategy_id = str(selection.get("strategy_id") or "")
    matches = [
        plan
        for plan in plans
        if (not group_id or str(plan.get("group_id") or "") == group_id)
        and (not strategy_id or str(plan.get("strategy_id") or "") == strategy_id)
    ]
    if len(matches) > 1:
        raise _ProjectionError(
            "ambiguous_state_evidence_plan",
            "compiled selection matches more than one frozen state plan",
            details={"group_id": group_id, "strategy_id": strategy_id},
        )
    return matches[0] if matches else None


def _state_complete_static_evidence(
    root: Path,
    *,
    page: int,
    runtime_profile_id: str,
    plans: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    evidence, media = _static_evidence(root, page, runtime_profile_id)
    expanded_plans: list[Mapping[str, Any]] = []
    for plan in plans:
        nested = plan.get("contract_plans")
        if isinstance(nested, Sequence) and not isinstance(
            nested, (str, bytes, bytearray)
        ):
            expanded_plans.extend(
                row for row in nested if isinstance(row, Mapping)
            )
        elif plan.get("strategy_id"):
            expanded_plans.append(plan)
    manifest_path = root / "probes/state_evidence_manifest.json"
    if not manifest_path.exists():
        if expanded_plans:
            raise _ProjectionError(
                "missing_state_evidence_manifest",
                "state-complete evidence was requested but the state manifest is missing",
                field="probes/state_evidence_manifest.json",
            )
        return evidence, media
    page_manifest = _state_manifest_page(root, page)
    if not expanded_plans:
        expanded_plans = _manifest_state_plans(page_manifest)
    if not expanded_plans:
        return evidence, media
    baseline = page_manifest.get("baseline")
    if not isinstance(baseline, Mapping) or baseline.get("status") != "reached":
        evidence["state_evidence_diagnostic"] = (
            "no reached interaction baseline was recorded; Judge receives the observed "
            "full-page settled surface without unverified state claims"
        )
        return evidence, media
    projected_states: list[dict[str, Any]] = []
    media_by_sha = {str(row.get("sha256") or ""): row for row in media}

    def append_state(
        expected: Mapping[str, Any],
        observed: Mapping[str, Any] | None,
        *,
        contract: Mapping[str, Any] | None = None,
    ) -> None:
        operation_id = _state_operation_id(contract, expected, observed)
        observed_for_identity = (
            {
                **dict(observed),
                "operation_id": operation_id or observed.get("operation_id"),
                "state_id": expected.get("state_id") or observed.get("state_id"),
            }
            if observed is not None
            else None
        )
        status = str((observed or {}).get("status") or "not_reached")
        page_identity_matches = (
            _state_observation_page_identity(contract, observed_for_identity)
            if observed_for_identity is not None
            else None
        )
        if status == "reached" and page_identity_matches is False:
            status = "not_reached"
        row = {
            "state_id": str(expected.get("state_id") or ""),
            "role": str(expected.get("role") or ""),
            "unit_id": expected.get("unit_id"),
            "operation_id": operation_id or None,
            "operation_identity": (observed or {}).get("operation_identity"),
            "label": str(expected.get("label") or ""),
            "status": status,
            "runtime_valid": (observed or {}).get("runtime_valid"),
            "initial_state_observed": (
                True
                if (observed or {}).get("initial_state_observed") is True
                else None
            ),
            "initial_state_semantic_attribution": (
                "machine_confirmed"
                if (observed or {}).get("initial_state_observed") is True
                else "judge_required"
            ),
        }
        if page_identity_matches is False:
            row["state_page_identity_diagnostic"] = "model_caused_misnavigation"
        if (
            observed is not None
            and status == "reached"
            and page_identity_matches is not False
        ):
            ref = _state_media_ref(root, observed)
            if ref is not None:
                if ref["sha256"] not in media_by_sha:
                    media_by_sha[ref["sha256"]] = ref
                row["attachment_sha256"] = ref["sha256"]
        projected_states.append(row)

    append_state(
        {"state_id": "baseline", "role": "baseline", "unit_id": None, "label": "页面默认稳定状态"},
        baseline,
    )
    seen = {("", "baseline")}
    for plan in expanded_plans:
        contract = _state_contract(page_manifest, plan)
        observed_states = [
            state
            for state in (contract or {}).get("states") or []
            if isinstance(state, Mapping) and str(state.get("state_id") or "")
        ]
        for expected in plan.get("states") or []:
            if not isinstance(expected, Mapping):
                continue
            state_id = str(expected.get("state_id") or "")
            operation_id = str(expected.get("operation_id") or "")
            state_key = (operation_id, state_id)
            if not state_id or state_key in seen:
                continue
            seen.add(state_key)
            observed = _observed_state_for_expected(observed_states, expected)
            append_state(expected, observed, contract=contract)
    evidence["state_evidence"] = {
        "schema_version": "novapptbench_state_evidence_projection_v1",
        "page": page,
        "states": projected_states,
        "coverage": {
            "required": len(projected_states),
            "reached": sum(row["status"] == "reached" for row in projected_states),
        },
        "missing_state_policy": "not_reached_is_visible_and_never_substituted",
    }
    unique_media = list(media_by_sha.values())
    labels_by_sha = {
        str(row.get("sha256") or ""): f"image-{index}"
        for index, row in enumerate(unique_media, start=1)
    }
    for state in projected_states:
        digest = str(state.get("attachment_sha256") or "")
        if digest in labels_by_sha:
            state["attachment_label"] = labels_by_sha[digest]
    evidence["media_contract"]["settled_images"] = len(unique_media)
    return evidence, unique_media


def _dynamic_state_evidence(
    root: Path,
    *,
    page: int,
    plan: Mapping[str, Any],
    media: list[dict[str, Any]],
) -> dict[str, Any]:
    page_manifest = _state_manifest_page(root, page)
    contract = _state_contract(page_manifest, plan)
    observed_states = [
        row
        for row in (contract or {}).get("states") or []
        if isinstance(row, Mapping) and str(row.get("state_id") or "")
    ]
    media_by_sha = {
        str(row.get("sha256") or ""): index
        for index, row in enumerate(media)
        if str(row.get("sha256") or "")
    }
    states: list[dict[str, Any]] = []
    for expected in plan.get("states") or []:
        if not isinstance(expected, Mapping):
            continue
        state_id = str(expected.get("state_id") or "")
        observed = _observed_state_for_expected(observed_states, expected)
        operation_id = _state_operation_id(contract, expected, observed)
        status = str((observed or {}).get("status") or "not_reached")
        row = {
            "state_id": state_id,
            "role": str(expected.get("role") or ""),
            "unit_id": expected.get("unit_id"),
            "operation_id": operation_id or None,
            "operation_identity": (observed or {}).get("operation_identity"),
            "label": str(expected.get("label") or ""),
            "status": status,
            "runtime_valid": (observed or {}).get("runtime_valid"),
            "initial_state_observed": (
                True
                if (observed or {}).get("initial_state_observed") is True
                else None
            ),
            "initial_state_semantic_attribution": (
                "machine_confirmed"
                if (observed or {}).get("initial_state_observed") is True
                else "judge_required"
            ),
        }
        manual_step = str(plan.get("strategy_id") or "") == "process.manual_step_sequence"
        if (
            manual_step
            and str(expected.get("role") or "") != "baseline"
            and str((observed or {}).get("source_evidence_state") or "")
            not in {"scoreable", "scoreable_negative"}
        ):
            row["state_evidence_diagnostic"] = "incomplete_unit_evidence_closure"
        if status == "reached" and observed is not None:
            if manual_step:
                observed_unit_id = str(
                    observed.get("source_unit_id") or observed.get("unit_id") or ""
                )
                episode_ids = [
                    str(value)
                    for value in observed.get("episode_ids") or []
                    if str(value)
                ]
                if (
                    str(expected.get("role") or "") != "baseline"
                    and (
                        not str(expected.get("unit_id") or "")
                        or observed_unit_id != str(expected.get("unit_id") or "")
                        or not episode_ids
                    )
                ):
                    row["state_media_provenance_diagnostic"] = {
                        "status": "same_unit_after_or_settled_episode_unavailable",
                        "expected_unit_id": expected.get("unit_id"),
                        "observed_unit_id": observed_unit_id,
                        "episode_ids": episode_ids,
                    }
            ref = _state_media_ref(root, observed)
            if ref is not None:
                position = media_by_sha.get(ref["sha256"])
                if position is None:
                    position = len(media)
                    media.append(ref)
                    media_by_sha[ref["sha256"]] = position
                kind = str(media[position].get("kind") or "image")
                row["attachment_label"] = f"{kind}-{position + 1}"
                row["attachment_sha256"] = ref["sha256"]
        states.append(row)
    return {
        "schema_version": "novapptbench_dynamic_state_evidence_projection_v1",
        "contract_id": str(
            (contract or {}).get("origin_contract_id")
            or (contract or {}).get("contract_id")
            or plan.get("group_id")
            or ""
        ),
        "binding_status": str(
            (contract or {}).get("binding_status") or "unresolved"
        ),
        "states": states,
        "coverage": {
            "required": len(states),
            "reached": sum(row["status"] == "reached" for row in states),
        },
        "missing_state_policy": "not_reached_is_visible_and_never_substituted",
    }


def _bind_judge_required_unit_states(evidence: dict[str, Any]) -> None:


    declared_unit_ids = [
        str(unit_id)
        for unit_id in evidence.get("declared_unit_ids") or []
        if str(unit_id)
    ]
    unit_ids = set(declared_unit_ids)

    state_evidence = evidence.get("state_evidence")
    if not isinstance(state_evidence, dict):
        return
    states = [
        row
        for row in state_evidence.get("states") or []
        if isinstance(row, dict)
    ]
    per_unit_rows = [
        row for row in evidence.get("per_unit_evidence") or [] if isinstance(row, dict)
    ]
    action_frames = [
        row
        for row in evidence.get("action_aligned_frames") or []
        if isinstance(row, Mapping)
    ]

    operation_ids_by_unit: dict[str, list[str]] = {}

    def register_operation(unit_id: str, operation_id: str) -> None:
        if (
            unit_id
            and operation_id
            and operation_id
            not in operation_ids_by_unit.setdefault(unit_id, [])
        ):
            operation_ids_by_unit[unit_id].append(operation_id)

    for row in [*per_unit_rows, *states, *action_frames]:
        register_operation(
            str(row.get("unit_id") or ""), str(row.get("operation_id") or "")
        )
    judge_media = evidence.get("judge_media")
    if isinstance(judge_media, Mapping):
        for segment in judge_media.get("segment_map") or []:
            if isinstance(segment, Mapping):
                register_operation(
                    str(segment.get("unit_id") or ""),
                    str(segment.get("operation_id") or ""),
                )

    state_ids_by_operation: dict[str, set[str]] = {}
    for row in states:
        operation_id = str(row.get("operation_id") or "")
        unit_id = str(row.get("unit_id") or "")
        if not operation_id and len(operation_ids_by_unit.get(unit_id, [])) == 1:
            operation_id = operation_ids_by_unit[unit_id][0]
            row["operation_id"] = operation_id
        state_id = str(row.get("state_id") or "")
        if operation_id and state_id and str(row.get("role") or "") != "baseline":
            state_ids_by_operation.setdefault(operation_id, set()).add(state_id)

    attachments_by_identity: dict[tuple[str, str, str], list[str]] = {}
    unit_by_identity: dict[tuple[str, str, str], str] = {}
    for frame in action_frames:
        unit_id = str(frame.get("unit_id") or "")
        operation_id = str(frame.get("operation_id") or "")
        if not operation_id and len(operation_ids_by_unit.get(unit_id, [])) == 1:
            operation_id = operation_ids_by_unit[unit_id][0]
        state_id = str(frame.get("state_id") or "")
        if not state_id:
            frame_state_ids = [
                str(value) for value in frame.get("state_ids") or [] if str(value)
            ]
            if len(frame_state_ids) == 1:
                state_id = frame_state_ids[0]
        if (
            not state_id
            and operation_id
            and len(state_ids_by_operation.get(operation_id, set())) == 1
        ):
            state_id = next(iter(state_ids_by_operation[operation_id]))
        phase = str(frame.get("phase") or "")
        attachment = str(frame.get("attachment_label") or "")
        if (
            not unit_id
            or unit_id not in unit_ids
            or not operation_id
            or not state_id
            or not phase
            or not attachment
        ):
            continue
        identity = (operation_id, state_id, phase)
        labels = attachments_by_identity.setdefault(identity, [])
        if attachment not in labels:
            labels.append(attachment)
        unit_by_identity[identity] = unit_id

    formal_groups = [
        {
            "operation_id": operation_id,
            "state_id": state_id,
            "phase": phase,
            "unit_id": unit_by_identity.get((operation_id, state_id, phase)),
            "attachment_labels": list(labels),
        }
        for (operation_id, state_id, phase), labels in attachments_by_identity.items()
    ]
    if formal_groups:
        evidence["state_attachment_groups"] = formal_groups

    initial_by_unit = {
        str(row.get("unit_id") or ""): row.get("initial_state_observed") is True
        for row in per_unit_rows
        if str(row.get("unit_id") or "")
    }
    for row in per_unit_rows:
        unit_id = str(row.get("unit_id") or "")
        unit_groups = [
            dict(group) for group in formal_groups if group.get("unit_id") == unit_id
        ]
        if not unit_groups:
            continue
        row["state_attachment_groups"] = unit_groups
        if len(operation_ids_by_unit.get(unit_id, [])) == 1:
            labels_by_phase: dict[str, list[str]] = {}
            for group in unit_groups:
                phase_labels = labels_by_phase.setdefault(str(group["phase"]), [])
                for label in group["attachment_labels"]:
                    if label not in phase_labels:
                        phase_labels.append(label)
            row["state_attachment_label_lists"] = labels_by_phase
            row["state_attachment_labels"] = {
                phase: labels[0] for phase, labels in labels_by_phase.items() if labels
            }

    for row in states:
        if not isinstance(row, dict):
            continue
        unit_id = str(row.get("unit_id") or "")
        if unit_id not in unit_ids:
            continue
        operation_id = str(row.get("operation_id") or "")
        state_id = str(row.get("state_id") or "")
        if not operation_id:
            state_operations = {
                key[0]
                for key in attachments_by_identity
                if key[1] == state_id and unit_by_identity.get(key) == unit_id
            }
            if len(state_operations) == 1:
                operation_id = next(iter(state_operations))
            elif len(operation_ids_by_unit.get(unit_id, [])) == 1:
                operation_id = operation_ids_by_unit[unit_id][0]
            if operation_id:
                row["operation_id"] = operation_id
        state_groups = [
            {
                "operation_id": key[0],
                "state_id": key[1],
                "phase": key[2],
                "attachment_labels": list(labels),
            }
            for key, labels in attachments_by_identity.items()
            if key[0] == operation_id and key[1] == state_id
        ]
        labels_by_phase = {
            str(group["phase"]): list(group["attachment_labels"])
            for group in state_groups
        }
        previous_status = str(row.get("status") or "not_reached")
        initial_state_observed = (
            (
                initial_by_unit.get(unit_id) is True
                and len(operation_ids_by_unit.get(unit_id, [])) == 1
            )
            or row.get("initial_state_observed") is True
        )
        before_attachments = labels_by_phase.get("before") or []
        post_attachments = [
            label
            for phase in ("after", "settled", "toggle_return", "mid", "before")
            for label in labels_by_phase.get(phase) or []
        ]
        if initial_state_observed and before_attachments:
            row["machine_state_hint"] = previous_status
            row["status"] = "reached"
            row["attachment_label"] = before_attachments[0]
            row["state_media_source"] = "verified_initial_state_before_action"
        elif previous_status != "reached" and post_attachments:
            row["machine_state_hint"] = previous_status
            row["status"] = "judge_required"
            row["attachment_label"] = post_attachments[0]
            row["state_media_source"] = "action_aligned_full_page_state"
        row["initial_state_observed"] = (
            True
            if initial_state_observed
            else None
        )
        row["initial_state_semantic_attribution"] = (
            "machine_confirmed"
            if row.get("initial_state_observed") is True
            else "judge_required"
        )
        if state_groups:
            row["state_attachment_groups"] = state_groups
            row["state_attachment_label_lists"] = labels_by_phase
            row["state_attachment_labels"] = {
                phase: labels[0] for phase, labels in labels_by_phase.items() if labels
            }

    if isinstance(states, list):
        unit_order = {unit_id: index for index, unit_id in enumerate(declared_unit_ids)}
        operation_order = {
            operation_id: index
            for index, operation_id in enumerate(
                operation_id
                for unit_id in declared_unit_ids
                for operation_id in operation_ids_by_unit.get(unit_id, [])
            )
        }
        states.sort(
            key=lambda row: (
                0 if str(row.get("role") or "") == "baseline" else 1,
                unit_order.get(str(row.get("unit_id") or ""), len(unit_order)),
                operation_order.get(
                    str(row.get("operation_id") or ""), len(operation_order)
                ),
                str(row.get("state_id") or ""),
            )
            if isinstance(row, Mapping)
            else (2, len(unit_order), len(operation_order), "")
        )

    coverage = state_evidence.get("coverage")
    if isinstance(coverage, dict):
        coverage["reached"] = sum(row.get("status") == "reached" for row in states)
        coverage["judge_required"] = sum(
            row.get("status") == "judge_required" for row in states
        )
    state_evidence["missing_state_policy"] = (
        "machine_not_reached_is_not_semantic_absence; "
        "judge_uses_bound_full_page_before_after_media"
    )


def _canonical_deck_sha(root: Path, page: int) -> str:
    entry = _page_trace(root, "probes/entry_reveal_trace.json", page)
    return _valid_sha256(entry.get("deck_sha256"), field="entry.deck_sha256")


def _selection_contract_ids(selection: Mapping[str, Any]) -> list[str]:
    ids = [_selection_id(selection)]
    for source in (selection, selection.get("bindings") or {}, selection.get("contract") or {}):
        if not isinstance(source, Mapping):
            continue
        for key in ("contract_group", "contract_group_id", "episode_id"):
            value = str(source.get(key) or "").strip()
            if value and value not in ids:
                ids.append(value)
    return ids


def _episode_index_contract_ids(root: Path, selection: Mapping[str, Any], page: int, strategy: str) -> list[str]:
    ids = _selection_contract_ids(selection)
    index = _read_json(root, "probes/episodes.json", required=False)
    matches = [
        row
        for row in index.get("episodes") or []
        if isinstance(row, Mapping)
        and int(row.get("page") or 0) == page
        and str(row.get("strategy_id") or "") == strategy
    ]
    exact_matches = [
        row
        for row in matches
        if {
            str(row.get("episode_id") or ""),
            str(row.get("contract_id") or ""),
            str(row.get("selection_id") or ""),
        }
        & set(ids)
    ]
    if len(exact_matches) > 1:
        raise _ProjectionError(
            "ambiguous_episode_binding",
            "compiled selection resolves to more than one exact vendor episode",
            details={"page": page, "strategy_id": strategy},
        )
    if exact_matches:
        episode_id = str(exact_matches[0].get("episode_id") or "").strip()
        if episode_id and episode_id not in ids:
            ids.append(episode_id)
    elif len(matches) > 1:
        raise _ProjectionError(
            "ambiguous_episode_binding",
            "compiled page/strategy resolves to more than one vendor episode without an exact identity",
            details={"page": page, "strategy_id": strategy},
        )
    elif matches:
        episode_id = str(matches[0].get("episode_id") or "").strip()
        if episode_id and episode_id not in ids:
            ids.append(episode_id)
    return ids


def _contract_episode(
    root: Path,
    relative: str,
    selection: Mapping[str, Any],
    page: int,
    strategy: str,
) -> dict[str, Any]:
    bucket = _page_trace(root, relative, page)
    contract_ids = _selection_contract_ids(selection)
    contracts = bucket.get("contracts")
    if isinstance(contracts, Mapping):
        exact = [contracts[value] for value in contract_ids if isinstance(contracts.get(value), Mapping)]
        if len(exact) == 1:
            return dict(exact[0])
        if len(exact) > 1:
            raise _ProjectionError(
                "ambiguous_episode_binding",
                "selection does not bind one unique vendor contract episode",
                field=f"{relative}#pages/{page}/contracts",
            )
    contract_ids = _episode_index_contract_ids(root, selection, page, strategy)
    if isinstance(contracts, Mapping):
        exact = [contracts[value] for value in contract_ids if isinstance(contracts.get(value), Mapping)]
        if len(exact) == 1:
            return dict(exact[0])
        if len(exact) > 1:
            raise _ProjectionError(
                "ambiguous_episode_binding",
                "selection does not bind one unique vendor contract episode",
                field=f"{relative}#pages/{page}/contracts",
            )
    bucket_identity = {
        str(bucket.get("contract_id") or ""),
        str(bucket.get("selection_id") or ""),
        str(bucket.get("primary_contract_id") or ""),
    }
    if str(bucket.get("strategy_id") or "") == strategy and bucket_identity & set(contract_ids):
        return bucket
    raise _ProjectionError(
        "missing_bound_episode",
        "compiled selection has no uniquely corresponding vendor episode",
        field=f"{relative}#pages/{page}",
        details={"selection_id": _selection_id(selection), "strategy_id": strategy},
    )


def _verified_auto_process_start_s(
    episode: Mapping[str, Any], page: int
) -> float | None:
    video = episode.get("temporal_video")
    timeline = episode.get("action_timeline")
    if not isinstance(video, Mapping) or not isinstance(timeline, Mapping):
        return None
    video_origin = str(video.get("origin") or "")
    timeline_origin = str(timeline.get("origin") or "")
    if not video_origin or video_origin != timeline_origin:
        return None

    candidates: list[float] = []
    for row in video.get("declared_stage_keyframes") or []:
        if not isinstance(row, Mapping) or row.get("page_identity_matches") is not True:
            continue
        if _identity_page_number(row.get("observed_page_identity")) != page:
            continue
        source_time_s = row.get("source_time_s")
        if isinstance(source_time_s, (int, float)) and not isinstance(source_time_s, bool):
            candidates.append(float(source_time_s))
    for event in timeline.get("events") or []:
        if not isinstance(event, Mapping) or int(event.get("run_index") or 0) != 0:
            continue
        raw_ms = event.get("t_rel_ms")
        if isinstance(raw_ms, bool) or not isinstance(raw_ms, (int, float)):
            continue
        phase = str(event.get("phase") or "")
        observed_page = _identity_page_number(event.get("observed_page_identity"))
        if observed_page == page or (
            phase == "page_identity"
            and event.get("matches") is True
            and _identity_page_number(event.get("expected_page")) == page
        ):
            candidates.append(float(raw_ms) / 1000.0)
    return min(candidates) if candidates else None


def _auto_process_stage_provenance(
    episode: Mapping[str, Any], page: int, raw_duration_s: float
) -> tuple[list[dict[str, Any]], str | None]:
    process = episode.get("process_timeline")
    process = process if isinstance(process, Mapping) else {}
    contract = process.get("contract")
    contract = contract if isinstance(contract, Mapping) else {}
    requirements: list[tuple[str, set[str]]] = []
    for index, stage in enumerate(contract.get("stages") or []):
        if not isinstance(stage, Mapping):
            continue
        stage_id = str(stage.get("stage_id") or f"stage-{index + 1}")
        unit_ids = {
            str(value)
            for value in stage.get("target_ids") or []
            if str(value).strip()
        }
        if not unit_ids and str(stage.get("stage_id") or "").strip():
            unit_ids.add(str(stage["stage_id"]))
        requirements.append((stage_id, unit_ids))
    if not requirements:
        closure = episode.get("unit_evidence")
        closure = closure if isinstance(closure, Mapping) else {}
        requirements = [
            (str(value), {str(value)})
            for value in closure.get("declared_unit_ids") or []
            if str(value).strip()
        ]
    if not requirements or any(not unit_ids for _, unit_ids in requirements):
        return [], "declared_process_stage_contract_missing"

    video = episode.get("temporal_video")
    video = video if isinstance(video, Mapping) else {}
    rows = [
        row
        for row in video.get("declared_stage_keyframes") or []
        if isinstance(row, Mapping)
    ]
    verified: list[dict[str, Any]] = []
    for stage_id, unit_ids in requirements:
        candidates = []
        for row in rows:
            source_time_s = row.get("source_time_s")
            if (
                str(row.get("unit_id") or "") not in unit_ids
                or not str(row.get("file") or "").strip()
                or row.get("page_identity_matches") is not True
                or _identity_page_number(row.get("observed_page_identity")) != page
                or isinstance(source_time_s, bool)
                or not isinstance(source_time_s, (int, float))
                or float(source_time_s) < 0
                or float(source_time_s) > raw_duration_s + 0.35
            ):
                continue
            candidates.append((float(source_time_s), str(row.get("unit_id") or "")))
        if not candidates:
            return [], f"declared_stage_raw_provenance_missing:{stage_id}"
        source_time_s, unit_id = min(candidates)
        verified.append(
            {
                "stage_id": stage_id,
                "unit_id": unit_id,
                "source_time_s": source_time_s,
            }
        )
    return verified, None


def _auto_process_raw_boundary_identities(
    episode: Mapping[str, Any], page: int
) -> tuple[dict[str, Any], dict[str, Any]] | None:


    candidates: list[tuple[float, dict[str, Any]]] = []

    def append_identity(
        source_time_s: Any,
        observed_identity: Any,
        *,
        source: str,
        matches: Any = True,
    ) -> None:
        if (
            isinstance(source_time_s, bool)
            or not isinstance(source_time_s, (int, float))
            or matches is not True
            or _identity_page_number(observed_identity) != page
        ):
            return
        candidates.append(
            (
                float(source_time_s),
                {
                    "expected_page": page,
                    "observed_page": observed_identity,
                    "matches": True,
                    "source_time_s": round(float(source_time_s), 4),
                    "provenance": source,
                },
            )
        )

    video = episode.get("temporal_video")
    if isinstance(video, Mapping):
        for row in video.get("declared_stage_keyframes") or []:
            if isinstance(row, Mapping):
                append_identity(
                    row.get("source_time_s"),
                    row.get("observed_page_identity"),
                    source="raw_declared_stage_keyframe",
                    matches=row.get("page_identity_matches"),
                )
    timeline = episode.get("action_timeline")
    if isinstance(timeline, Mapping):
        for row in timeline.get("events") or []:
            if not isinstance(row, Mapping):
                continue
            source_time_s = row.get("t_rel_s")
            if not isinstance(source_time_s, (int, float)) or isinstance(
                source_time_s, bool
            ):
                raw_ms = row.get("t_rel_ms")
                source_time_s = (
                    float(raw_ms) / 1000.0
                    if isinstance(raw_ms, (int, float))
                    and not isinstance(raw_ms, bool)
                    else None
                )
            append_identity(
                source_time_s,
                row.get("observed_page_identity"),
                source="raw_action_timeline",
                matches=row.get("matches", True),
            )
    if len(candidates) < 2:
        return None
    candidates.sort(key=lambda row: row[0])
    return candidates[0][1], candidates[-1][1]


def _auto_process_compact_with_raw_identities(
    compact: Mapping[str, Any], episode: Mapping[str, Any], page: int
) -> dict[str, Any]:
    normalized = dict(compact)
    segments = [
        dict(row)
        for row in compact.get("segment_map") or []
        if isinstance(row, Mapping)
    ]
    if (
        len(segments) != 1
        or str(compact.get("compact_policy") or "")
        != "contiguous_early_process_window_v2"
    ):
        return normalized
    segment = segments[0]
    if isinstance(segment.get("before_page_identity"), Mapping) and isinstance(
        segment.get("after_page_identity"), Mapping
    ):
        return normalized
    boundaries = _auto_process_raw_boundary_identities(episode, page)
    if boundaries is None:
        return normalized
    before_identity, after_identity = boundaries
    segment.setdefault("before_page_identity", before_identity)
    segment.setdefault("after_page_identity", after_identity)
    normalized["segment_map"] = segments
    normalized["segment_page_identity_verified"] = True
    normalized["page_identity_classification"] = (
        "verified_from_raw_first_last_page_identity"
    )
    return normalized


def _auto_process_compact_segments(
    compact: Mapping[str, Any], page: int
) -> tuple[list[tuple[float, float, Mapping[str, Any]]], str | None]:
    segments: list[tuple[float, float, Mapping[str, Any]]] = []
    for segment in compact.get("segment_map") or []:
        if not isinstance(segment, Mapping):
            return [], "compact_segment_map_invalid"
        source_range = segment.get("source_range_s")
        if (
            not isinstance(source_range, Sequence)
            or isinstance(source_range, (str, bytes, bytearray))
            or len(source_range) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in source_range
            )
        ):
            return [], "compact_source_range_missing"
        start_s, end_s = (float(source_range[0]), float(source_range[1]))
        if start_s < 0 or end_s <= start_s:
            return [], "compact_source_range_invalid"
        for boundary in ("before_page_identity", "after_page_identity"):
            identity = segment.get(boundary)
            if (
                not isinstance(identity, Mapping)
                or identity.get("matches") is not True
                or _identity_page_number(
                    identity.get("observed_page")
                    or identity.get("observed_page_identity")
                    or identity.get("actual_page")
                )
                != page
            ):
                return [], f"compact_{boundary}_missing"
        segments.append((start_s, end_s, segment))
    if not segments:
        return [], "compact_segment_map_missing"
    segments.sort(key=lambda row: row[0])
    return segments, None


def _auto_process_media_disposition(
    episode: Mapping[str, Any], page: int
) -> dict[str, Any]:
    raw = episode.get("temporal_video")
    compact = episode.get("judge_temporal_video")
    raw = raw if isinstance(raw, Mapping) else {}
    compact = compact if isinstance(compact, Mapping) else {}
    if raw.get("available") is not True or not str(raw.get("file") or "").strip():
        return {"disposition": "needs_recollect", "reason": "raw_process_media_missing"}

    raw_duration_s = float(raw.get("duration_s") or raw.get("duration") or 0.0)
    if raw_duration_s <= 0:
        return {
            "disposition": "repackage",
            "reason": "raw_process_duration_missing",
            "raw_duration_s": raw_duration_s,
        }
    stages, stage_error = _auto_process_stage_provenance(
        episode, page, raw_duration_s
    )
    if stage_error is not None:
        return {
            "disposition": "repackage",
            "reason": stage_error,
            "raw_duration_s": raw_duration_s,
        }
    target_start_s = _verified_auto_process_start_s(episode, page)
    if target_start_s is None:
        return {
            "disposition": "repackage",
            "reason": "verified_target_page_raw_window_missing",
            "raw_duration_s": raw_duration_s,
        }

    policy = str(compact.get("compact_policy") or "")
    if (
        compact.get("available") is not True
        or not str(compact.get("file") or "").strip()
        or not policy
    ):
        return {
            "disposition": "repackage",
            "reason": "target_page_compact_missing_or_stale",
            "target_page_start_s": round(target_start_s, 4),
            "raw_duration_s": raw_duration_s,
        }

    compact = _auto_process_compact_with_raw_identities(compact, episode, page)
    segments, segment_error = _auto_process_compact_segments(compact, page)
    if segment_error is not None or compact.get("segment_page_identity_verified") is not True:
        return {
            "disposition": "repackage",
            "reason": segment_error or "compact_page_identity_provenance_missing",
            "target_page_start_s": round(target_start_s, 4),
            "raw_duration_s": raw_duration_s,
        }
    fps = max(1.0, float(raw.get("fps") or 0.0))
    tolerance_s = 1.0 / fps + 0.001
    uncovered_stages = [
        stage
        for stage in stages
        if not any(
            start_s - tolerance_s
            <= float(stage["source_time_s"])
            <= end_s + tolerance_s
            for start_s, end_s, _ in segments
        )
    ]
    if uncovered_stages:
        return {
            "disposition": "repackage",
            "reason": "compact_declared_stage_coverage_incomplete",
            "uncovered_stage_ids": [row["stage_id"] for row in uncovered_stages],
            "raw_duration_s": raw_duration_s,
        }
    return {
        "disposition": "ready",
        "compact_policy": policy,
        "target_page_start_s": round(target_start_s, 4),
        "declared_stage_count": len(stages),
    }


def _artifact_media_file_exists(root: Path, value: Any) -> bool:
    try:
        raw, _ = _raw_media_path(value, field="judge_temporal_video.file")
    except _ProjectionError:
        return False
    source = Path(raw)
    candidate = (
        source.resolve()
        if source.is_absolute()
        else (
            (root / "screenshots" / source).resolve()
            if len(source.parts) == 1
            else (root / source).resolve()
        )
    )
    try:
        candidate.relative_to(root)
    except ValueError:
        return False
    return candidate.is_file()


def _recover_existing_interaction_compact(
    root: Path,
    episode: Mapping[str, Any],
    *,
    page: int,
) -> Mapping[str, Any] | None:
    compact = episode.get("judge_temporal_video")
    if not isinstance(compact, Mapping) or compact.get("available") is True:
        return compact if isinstance(compact, Mapping) else None
    if str(compact.get("compact_policy") or "") != "declared_interaction_windows_v23":
        return compact
    screenshots = root / "screenshots"
    candidates = [
        path
        for path in screenshots.glob(f"page_{page}_*_interaction_judge_6fps.mp4")
        if path.is_file() and path.stat().st_size > 0
    ]
    if len(candidates) != 1:
        return compact
    recovered = dict(compact)
    recovered.update(
        {
            "available": True,
            "file": candidates[0].name,
            "size_bytes": candidates[0].stat().st_size,
            "evidence_valid": True,
            "encoding_fidelity": {
                "status": "valid",
                "reason": "existing_unique_compact_recovered_before_projection",
            },
        }
    )
    recovered.pop("reason", None)
    recovered.pop("invalid_reasons", None)
    if isinstance(episode, dict):
        episode["judge_temporal_video"] = recovered
    return recovered


def _interaction_raw_media_disposition(
    root: Path,
    episode: Mapping[str, Any],
    *,
    compact_reason: str,
) -> dict[str, Any]:
    raw = episode.get("temporal_video")
    raw = raw if isinstance(raw, Mapping) else {}
    compact = episode.get("judge_temporal_video")
    compact = compact if isinstance(compact, Mapping) else {}
    raw_duration_s = float(raw.get("duration_s") or raw.get("duration") or 0.0)
    base = {
        "compact_policy": str(compact.get("compact_policy") or ""),
        "raw_duration_s": round(raw_duration_s, 4),
    }
    if (
        raw.get("available") is not True
        or raw_duration_s <= 0
        or not _artifact_media_file_exists(root, raw.get("file"))
    ):
        return {
            **base,
            "disposition": "needs_recollect",
            "reason": "interaction_raw_media_missing_or_unavailable",
        }

    segments = [
        row for row in compact.get("segment_map") or [] if isinstance(row, Mapping)
    ]
    segment_ranges_complete = bool(segments)
    for segment in segments:
        source_range = segment.get("requested_source_range_s") or segment.get(
            "source_range_s"
        )
        if (
            not isinstance(source_range, Sequence)
            or isinstance(source_range, (str, bytes, bytearray))
            or len(source_range) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, (int, float))
                for value in source_range
            )
        ):
            segment_ranges_complete = False
            break
        start_s, end_s = (float(value) for value in source_range)
        if start_s < 0 or end_s <= start_s or end_s > raw_duration_s + 0.35:
            segment_ranges_complete = False
            break
    segment_atoms_complete = bool(
        compact.get("atom_coverage_complete") is True
        and not compact.get("missing_unit_ids")
        and not compact.get("missing_operation_ids")
        and not compact.get("missing_state_ids")
    )
    segment_identity_usable = not (
        compact.get("segment_page_identity_verified") is False
        and compact.get("model_caused_misnavigation") is not True
    )
    if segment_ranges_complete and segment_atoms_complete and segment_identity_usable:
        return {
            **base,
            "disposition": "repackage",
            "reason": compact_reason or "interaction_compact_file_unavailable",
        }

    declared_unit_ids = _string_list(episode.get("declared_unit_ids"))
    attempted_unit_ids = set(_string_list(episode.get("attempted_unit_ids")))
    complete_units: set[str] = set()
    action_episode_count = 0
    for action_episode in episode.get("episodes") or []:
        if not isinstance(action_episode, Mapping):
            continue
        unit_id = str(
            action_episode.get("declared_unit_id")
            or action_episode.get("unit_id")
            or ""
        )
        timeline = action_episode.get("action_timeline")
        events = (
            timeline.get("events")
            if isinstance(timeline, Mapping)
            and isinstance(timeline.get("events"), Sequence)
            else []
        )
        phases = {
            str(event.get("phase") or "")
            for event in events
            if isinstance(event, Mapping)
        }
        if (
            unit_id
            and "action_start" in phases
            and "action_end" in phases
            and phases
            & {"feedback_observation", "checkpoint", "settled_state"}
        ):
            action_episode_count += 1
            complete_units.add(unit_id)
    action_timeline_complete = bool(
        declared_unit_ids
        and episode.get("collection_complete") is True
        and set(declared_unit_ids) <= attempted_unit_ids
        and set(declared_unit_ids) <= complete_units
    )
    if action_timeline_complete:
        return {
            **base,
            "disposition": "repackage",
            "reason": compact_reason or "interaction_compact_file_unavailable",
            "declared_unit_count": len(declared_unit_ids),
            "attempted_unit_count": len(attempted_unit_ids),
            "action_episode_count": action_episode_count,
        }
    return {
        **base,
        "disposition": "needs_recollect",
        "reason": "interaction_action_timeline_incomplete",
        "declared_unit_count": len(declared_unit_ids),
        "attempted_unit_count": len(attempted_unit_ids),
        "action_episode_count": action_episode_count,
    }


def _interaction_media_disposition(
    root: Path,
    episode: Mapping[str, Any],
    *,
    role: str,
    page: int,
) -> dict[str, Any]:
    compact = _recover_existing_interaction_compact(root, episode, page=page)
    compact = compact if isinstance(compact, Mapping) else {}
    compact_reason = "interaction_compact_missing_or_unavailable"
    if (
        compact.get("available") is True
        and str(compact.get("file") or "").strip()
        and _artifact_media_file_exists(root, compact.get("file"))
    ):
        try:
            _, diagnostic = _validated_compact_or_full_capture(
                compact,
                episode=episode,
                role=role,
                page=page,
            )
        except _ProjectionError as exc:
            compact_reason = str(exc)
        else:
            if diagnostic is None:
                return {
                    "disposition": "ready",
                    "compact_policy": str(compact.get("compact_policy") or ""),
                }
            compact_reason = str(
                diagnostic.get("message") or "interaction_compact_identity_unusable"
            )
    elif compact.get("available") is True:
        compact_reason = "interaction_compact_file_missing"
    elif compact.get("compact_policy"):
        compact_reason = "interaction_compact_encode_unavailable"
    return _interaction_raw_media_disposition(
        root,
        episode,
        compact_reason=compact_reason,
    )


def _require_interaction_compact_media(
    root: Path,
    episode: Mapping[str, Any],
    *,
    role: str,
    page: int,
) -> None:
    media_disposition = _interaction_media_disposition(
        root,
        episode,
        role=role,
        page=page,
    )
    disposition = str(media_disposition["disposition"])
    if disposition == "ready":
        return
    raise _ProjectionError(
        (
            "interaction_media_needs_repackage"
            if disposition == "repackage"
            else "interaction_media_needs_recollect"
        ),
        (
            "interaction compact media must be rebuilt from the complete raw action timeline"
            if disposition == "repackage"
            else "interaction evidence requires recollection because the raw action timeline is incomplete"
        ),
        field=f"probes/interaction_trace.json#pages/{page}/judge_temporal_video",
        details=media_disposition,
    )


def _interaction_media_or_mark_downgrade(
    root: Path,
    episode: dict[str, Any],
    *,
    role: str,
    page: int,
) -> None:


    try:
        _require_interaction_compact_media(root, episode, role=role, page=page)
    except _ProjectionError as exc:
        if exc.code not in _DOWNGRADABLE_INTERACTION_CODES:
            raise
        episode["__downgrade_pending__"] = {
            "code": exc.code,
            "message": str(exc),
            "details": dict(exc.details or {}),
        }


def _auto_process_entry_media_fallback(
    root: Path, episode: Mapping[str, Any], page: int
) -> dict[str, Any] | None:


    entry = _page_trace(root, "probes/entry_reveal_trace.json", page)
    video = entry.get("temporal_video")
    if (
        not isinstance(video, Mapping)
        or video.get("available") is not True
        or not str(video.get("file") or "").strip()
    ):
        return None
    fallback = dict(episode)
    fallback["temporal_video"] = dict(video)
    fallback.pop("judge_temporal_video", None)
    fallback["process_media_source"] = "same_page_full_compositor_entry_capture"
    fallback_origin = str(video.get("origin") or entry.get("time_origin") or "")
    if fallback_origin:
        fallback["time_origin"] = fallback_origin
        action_timeline = dict(fallback.get("action_timeline") or {})
        action_timeline["origin"] = fallback_origin
        fallback["action_timeline"] = action_timeline
        process_timeline = dict(fallback.get("process_timeline") or {})
        process_timeline["time_origin"] = fallback_origin
        fallback["process_timeline"] = process_timeline
    fallback.setdefault("process_timeline", episode.get("action_timeline") or {})
    return fallback


_DOWNGRADABLE_INTERACTION_CODES = frozenset(
    {
        "interaction_media_needs_repackage",
        "interaction_media_needs_recollect",
        "declared_sustained_target_unresolved",
        "declared_target_media_unavailable",
        "sustained_content_settle_unresolved",
        "declared_sustained_evidence_invalid",
        "invalid_temporal_evidence",
    }
)


def _downgraded_interaction_evidence(
    root: Path,
    episode: Mapping[str, Any],
    *,
    page: int,
    reason_code: str,
    reason_message: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]] | None:


    raw_video = episode.get("temporal_video")
    if not isinstance(raw_video, Mapping) or raw_video.get("available") is not True:
        return None
    page_identity_matches = raw_video.get("page_identity_matches") is True
    video = _video_projection(raw_video)
    if (
        int(video.get("width") or 0) != VIEWPORT["width"]
        or int(video.get("height") or 0) != VIEWPORT["height"]
        or float(video.get("fps") or 0.0) < 5.9
        or float(video.get("duration_s") or video.get("duration") or 0.0) <= 0
        or not str(video.get("codec") or "").lower().startswith("h264")
    ):
        return None
    keyframes = [
        row
        for row in raw_video.get("keyframes") or []
        if isinstance(row, Mapping) and row.get("file")
    ]
    if len(keyframes) < 4:
        return None
    try:
        video_ref = _media_ref(
            root, raw_video.get("file"), field="temporal_video.file", kind="video"
        )
    except _ProjectionError:
        return None
    media: list[dict[str, Any]] = [video_ref]
    projected_keyframes: list[dict[str, Any]] = []
    try:
        for index, row in enumerate(keyframes):
            ref = _media_ref(
                root,
                row.get("file"),
                field=f"temporal_video.keyframes[{index}].file",
                kind="image",
            )
            attachment_label = _append_unique_media(media, ref)
            projected_keyframes.append(
                {
                    **_keyframe_projection(row),
                    "attachment_label": attachment_label,
                    "sha256": ref["sha256"],
                }
            )
    except _ProjectionError:
        return None
    raw_duration = float(video.get("duration_s") or video.get("duration") or 0.0)
    video.pop("file", None)
    video["attachment_label"] = "video-1"
    for keyframe in projected_keyframes:
        keyframe.pop("file", None)
    evidence: dict[str, Any] = {
        "schema_version": "novapptbench_downgraded_interaction_full_page_video_v1",
        "evidence_type": "downgraded_interaction_full_page_video",
        "page": page,
        "role": str(episode.get("role") or "interaction"),
        "strategy_id": str(episode.get("strategy_id") or ""),
        "episode_id": episode.get("episode_id"),
        "temporal_video": video,
        "keyframes": projected_keyframes,
        "judge_media": {
            "source": "full_temporal_video",
            "sha256": video_ref["sha256"],
            "duration_s": raw_duration,
            "fps": video.get("fps"),
            "keyframe_count": len(projected_keyframes),
        },


        "evidence_downgraded": True,
        "evidence_downgrade_reason": reason_code,
        "page_identity_matches": page_identity_matches,
        "capture_diagnostic": (
            (
                "interaction evidence was incomplete for collection/packaging reasons "
                f"({reason_message}); the full-page interaction video is provided as objective "
                "WYSIWYG evidence. Score what the video actually shows: unproven or unobserved "
                "declared interactions score 0, not evaluator_invalid."
            )
            if page_identity_matches
            else (
                "the full-page interaction video for the declared page could not be confirmed "
                f"to show that page (page identity did not match; {reason_message}). This is a "
                "missing-page / navigation failure of the submission, not an evaluator problem: "
                "score the declared interaction as negative evidence (0) because the required "
                "page/interaction was not shown, and do not return evaluator_invalid."
            )
        ),
    }
    return evidence, media


def _salvage_interaction_downgrade(
    model_dir: str | Path,
    selection: Mapping[str, Any],
    *,
    page: int,
    exc: "_ProjectionError",
) -> dict[str, Any] | None:


    try:
        root = _root(model_dir)
        selection_id = _selection_id(selection)
    except _ProjectionError:
        return None
    capture_source = "continuous"
    try:
        episode = _page_trace(root, "probes/continuous_trace.json", page)
    except _ProjectionError:
        if exc.code != "missing_page_evidence" or not _probe_navigation_collapsed(root):
            return None
        try:
            episode = _page_trace(root, "probes/entry_reveal_trace.json", page)
            capture_source = "entry_only_no_declared_action_observed"
        except _ProjectionError:
            return None
    if not isinstance(episode, Mapping):
        return None
    episode = dict(episode)
    episode.setdefault("role", "interaction")
    episode.setdefault("strategy_id", str(selection.get("strategy_id") or ""))
    downgraded = _downgraded_interaction_evidence(
        root,
        episode,
        page=page,
        reason_code=str(exc.code or "interaction_media_needs_recollect"),
        reason_message=str(exc),
    )
    if downgraded is None:
        return None
    evidence, media = downgraded
    if capture_source != "continuous":
        evidence["capture_source"] = capture_source
    binding = {
        "strategy_id": str(selection.get("strategy_id") or ""),
        "episode_source": "salvaged_downgraded_interaction_full_page_video",
        "episode_id": evidence.get("episode_id"),
    }
    return _scoreable_result(
        cell="DC",
        page=page,
        selection_id=selection_id,
        evidence=evidence,
        media=media,
        binding=binding,
    )


def _dc_episode(
    root: Path,
    selection: Mapping[str, Any],
    page: int,
    strategy: str,
) -> tuple[str, dict[str, Any], str]:
    if strategy.startswith("animation.entry"):
        return (
            "entry",
            _contract_episode(
                root,
                "probes/entry_reveal_trace.json",
                selection,
                page,
                strategy,
            ),
            "entry",
        )
    if strategy.startswith("animation.continuous") or strategy.startswith("animation.sustained"):
        episode = _page_trace(root, "probes/continuous_trace.json", page)
        if episode.get("declared_contract") is True and episode.get("evidence_valid") is False:
            invalid_reasons = {str(value) for value in episode.get("invalid_reasons") or []}
            target_binding = episode.get("target_binding") or {}
            target_video = episode.get("target_temporal_video") or {}
            full_page_video = episode.get("temporal_video") or {}
            full_page_visual_evidence_valid = bool(
                isinstance(full_page_video, Mapping)
                and full_page_video.get("available") is True
                and str(full_page_video.get("file") or "").strip()
                and int(full_page_video.get("width") or 0) == VIEWPORT["width"]
                and int(full_page_video.get("height") or 0) == VIEWPORT["height"]
                and float(full_page_video.get("fps") or 0.0) >= 5.9
                and float(
                    full_page_video.get("duration_s")
                    or full_page_video.get("duration")
                    or 0.0
                )
                > 0
                and str(full_page_video.get("codec") or "").lower().startswith("h264")
                and full_page_video.get("page_identity_matches") is True
            )
            if "content_settle_unresolved" in invalid_reasons:
                code = "sustained_content_settle_unresolved"
                message = "finite information-bearing content did not settle before sustained capture"
                field = f"probes/continuous_trace.json#pages/{page}/content_settle"
            elif full_page_visual_evidence_valid:
                episode = dict(episode)
                episode["evidence_valid"] = True
                episode["projection_normalizations"] = [
                    *list(episode.get("projection_normalizations") or []),
                    "full_page_sustained_media_preserved_for_visual_judge",
                ]
                episode["target_binding_diagnostic_only"] = True
                code = ""
                message = ""
                field = ""
            elif not target_binding.get("valid"):
                code = "declared_sustained_target_unresolved"
                message = "query-specific sustained motion has no reliably bound target"
                field = f"probes/continuous_trace.json#pages/{page}/target_binding"
            elif not target_video.get("available"):
                code = "declared_target_media_unavailable"
                message = "query-bound sustained target has no complete temporal media"
                field = f"probes/continuous_trace.json#pages/{page}/target_temporal_video"
            else:
                code = "declared_sustained_evidence_invalid"
                message = "query-specific sustained evidence is invalid for an unclassified reason"
                field = f"probes/continuous_trace.json#pages/{page}"
            if code:
                raise _ProjectionError(
                    code,
                    message,
                    field=field,
                    details={
                        "page": page,
                        "strategy_id": strategy,
                        "collector_invalid_reasons": sorted(invalid_reasons),
                    },
                )
        contract_ids = _episode_index_contract_ids(root, selection, page, strategy)
        group_id = str(episode.get("group_id") or "")
        if group_id and group_id not in contract_ids:
            raise _ProjectionError(
                "missing_bound_episode",
                "sustained page episode belongs to a different compiled contract",
                details={"group_id": group_id, "selection_id": _selection_id(selection)},
            )
        return "sustained", episode, "sustained"
    if strategy == "process.manual_step_sequence":
        episode = _contract_episode(
            root,
            "probes/interaction_trace.json",
            selection,
            page,
            strategy,
        )
        _interaction_media_or_mark_downgrade(
            root,
            episode,
            role="process",
            page=page,
        )
        return (
            "process",
            episode,
            "interaction",
        )
    if strategy == "process.auto_staged_sequence":
        episode = _contract_episode(
            root, "probes/process_trace.json", selection, page, strategy
        )
        media_disposition = _auto_process_media_disposition(episode, page)
        if media_disposition["disposition"] != "ready":
            fallback = _auto_process_entry_media_fallback(root, episode, page)
            if fallback is not None:
                return "process", fallback, "process"
            disposition = str(media_disposition["disposition"])
            raise _ProjectionError(
                (
                    "auto_process_media_needs_repackage"
                    if disposition == "repackage"
                    else "auto_process_media_needs_recollect"
                ),
                (
                    "automatic staged process compact media must be rebuilt from its verified target-page raw window"
                    if disposition == "repackage"
                    else "automatic staged process requires a verified target-page raw media window"
                ),
                field=f"probes/process_trace.json#pages/{page}/judge_temporal_video",
                details=media_disposition,
            )
        return "process", episode, "process"
    if strategy.startswith("process."):
        return (
            "process",
            _contract_episode(root, "probes/process_trace.json", selection, page, strategy),
            "process",
        )
    if strategy == "interaction.replay_reset_control":
        episode = _contract_episode(
            root, "probes/process_trace.json", selection, page, strategy
        )
        _interaction_media_or_mark_downgrade(
            root,
            episode,
            role="interaction",
            page=page,
        )
        return ("interaction", episode, "process")
    if strategy.startswith("interaction."):
        episode = _contract_episode(
            root,
            "probes/interaction_trace.json",
            selection,
            page,
            strategy,
        )
        _interaction_media_or_mark_downgrade(
            root,
            episode,
            role="interaction",
            page=page,
        )
        return (
            "interaction",
            episode,
            "interaction",
        )
    raise _ProjectionError(
        "unsupported_dynamic_strategy",
        f"compiled strategy has no v12 temporal projection: {strategy}",
        field="strategy_id",
    )


def _motion_locator_hints(episode: Mapping[str, Any]) -> list[dict[str, Any]]:


    samples = [
        sample
        for sample in episode.get("samples") or []
        if isinstance(sample, Mapping)
    ]
    if not samples:
        return []
    snapshots = (("start", samples[0]), ("end", samples[-1]))
    hints: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for phase, sample in snapshots:
        for animation in sample.get("active_animations") or []:
            if not isinstance(animation, Mapping):
                continue
            effect = animation.get("effect")
            if not isinstance(effect, Mapping):
                continue
            tag = str(effect.get("tag") or "")
            element_id = str(effect.get("id") or "")
            class_name = str(effect.get("cls") or "")
            text = str(effect.get("text") or "")[:120]
            if not (element_id or class_name or text):
                continue
            key = (tag, element_id, class_name, text)
            hint = hints.setdefault(
                key,
                {
                    "tag": tag,
                    "id": element_id,
                    "class": class_name,
                    "text": text,
                    "diagnostic_only": True,
                },
            )
            hint[f"{phase}_bbox"] = _box(effect.get("bbox"))
            hint[f"{phase}_play_state"] = str(animation.get("playState") or "")
            hint[f"{phase}_current_time_ms"] = animation.get("currentTime")
    return list(hints.values())


def _episode_projection(episode: Mapping[str, Any]) -> dict[str, Any]:
    projected = _allowed_scalars(
        episode,
        (
            "episode_id",
            "deck_sha256",
            "time_origin",
            "page",
            "declared_action",
            "strategy_id",
        ),
    )
    full_video = episode.get("temporal_video")
    judge_video = episode.get("judge_temporal_video")
    raw_video = full_video
    compact_only_fallback = False
    if (
        isinstance(judge_video, Mapping)
        and judge_video.get("available") is True
        and str(judge_video.get("file") or "").strip()
        and (
            not isinstance(full_video, Mapping)
            or full_video.get("available") is not True
            or not str(full_video.get("file") or "").strip()
        )
    ):


        raw_video = judge_video
        compact_only_fallback = True
    video = _video_projection(raw_video) if isinstance(raw_video, Mapping) else {}
    raw_keyframes = raw_video.get("keyframes") if isinstance(raw_video, Mapping) else None
    if isinstance(raw_keyframes, Sequence) and not isinstance(raw_keyframes, (str, bytes, bytearray)):
        video["keyframes"] = [_keyframe_projection(row) for row in raw_keyframes if isinstance(row, Mapping)]
    projected["temporal_video"] = video
    if compact_only_fallback:
        projected["compact_only_fallback"] = True
    if isinstance(judge_video, Mapping) and judge_video.get("available") is True:
        projected_judge_video = _video_projection(judge_video)
        projected_judge_video["segment_map"] = [
            dict(row)
            for row in judge_video.get("segment_map") or []
            if isinstance(row, Mapping)
        ]
        projected_judge_video["keyframes"] = [
            _keyframe_projection(row)
            for row in judge_video.get("keyframes") or []
            if isinstance(row, Mapping)
        ]
        projected["judge_temporal_video"] = projected_judge_video
    raw_target_video = episode.get("target_temporal_video")
    if isinstance(raw_target_video, Mapping):
        target_video = _video_projection(raw_target_video)
        target_keyframes = raw_target_video.get("keyframes")
        if isinstance(target_keyframes, Sequence) and not isinstance(
            target_keyframes, (str, bytes, bytearray)
        ):
            target_video["keyframes"] = [
                _keyframe_projection(row)
                for row in target_keyframes
                if isinstance(row, Mapping)
            ]
        pair = raw_target_video.get("strongest_adjacent_pair")
        if isinstance(pair, Mapping):
            target_video["strongest_adjacent_pair"] = _allowed_scalars(
                pair, ("before", "after", "pixel_delta")
            )
        projected["target_temporal_video"] = target_video
    if str(episode.get("target_locator_frame") or ""):
        projected["target_locator_frame"] = str(episode["target_locator_frame"])
    action_timeline = episode.get("action_timeline")
    canonical_timeline = _canonical_temporal_timeline(
        episode, _timeline_projection(episode)
    )
    projected["action_timeline"] = {
        **(_allowed_scalars(action_timeline, ("origin", "clock")) if isinstance(action_timeline, Mapping) else {}),
        "events": canonical_timeline,
    }
    target_resolution = episode.get("target_resolution_trace")
    if isinstance(target_resolution, Mapping):
        projected["target_resolution"] = {
            **_allowed_scalars(
                target_resolution,
                (
                    "strategy_id",
                    "resolution_status",
                    "confidence",
                    "candidate_count",
                    "contract_location",
                ),
            ),
            "chosen_target": _locator_diagnostic_projection(
                target_resolution.get("chosen_target") or {}
            ),
            "search_coverage": _json_clone(
                target_resolution.get("search_coverage") or {},
                field="target_resolution_trace.search_coverage",
            ),
        }
    trigger_observation = _trigger_observation(episode, canonical_timeline)
    if trigger_observation is not None:
        projected["trigger_observation"] = trigger_observation
    process_timeline = episode.get("process_timeline")
    if isinstance(process_timeline, Mapping):
        projected["process_timeline"] = _process_timeline_projection(process_timeline)
    process_facts = episode.get("process_facts")
    if isinstance(process_facts, Mapping):
        projected["process_facts"] = _process_facts_projection(process_facts)
    unit_evidence = episode.get("unit_evidence")
    if isinstance(unit_evidence, Mapping):
        projected["unit_evidence"] = _unit_evidence_projection(
            unit_evidence, field="episode.unit_evidence"
        )
    content_settle = episode.get("content_settle")
    if isinstance(content_settle, Mapping):
        projected["content_settle"] = _content_settle_projection(content_settle)
    fresh_page_session = episode.get("fresh_page_session")
    if isinstance(fresh_page_session, Mapping):
        projected["fresh_page_session"] = _json_clone(
            fresh_page_session,
            field="episode.fresh_page_session",
        )
    motion_locator_hints = _motion_locator_hints(episode)
    if motion_locator_hints:
        projected["motion_locator_hints"] = motion_locator_hints
    projected["roi"] = _roi_projection(episode.get("roi"))
    target_binding = episode.get("target_binding")
    if isinstance(target_binding, Mapping):
        projected["target_binding"] = _locator_diagnostic_projection(
            target_binding
        )
    if episode.get("target_binding_diagnostic_only") is True:
        projected["target_binding_diagnostic_only"] = True
    normalizations = episode.get("projection_normalizations")
    if isinstance(normalizations, Sequence) and not isinstance(
        normalizations, (str, bytes, bytearray)
    ):
        projected["projection_normalizations"] = [
            str(value) for value in normalizations if str(value)
        ]
    return projected


def _locator_diagnostic_projection(value: Any) -> Any:


    if isinstance(value, Mapping):
        return {
            ("locator_rank" if str(key) == "score" else str(key)): _locator_diagnostic_projection(child)
            for key, child in value.items()
            if str(key).lower()
            not in {
                "api_key",
                "authorization",
                "access_token",
                "model",
                "model_id",
                "model_name",
                "model_identity",
                "generator_model",
                "provider",
                "backend",
                "legacy_score",
                "scores",
                "overall_reference_score",
                "headline",
            }
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_locator_diagnostic_projection(child) for child in value]
    return value


def _unit_evidence_projection(value: Mapping[str, Any], *, field: str) -> dict[str, Any]:
    projected = _json_clone(value, field=field)

    def sanitize(node: Any) -> Any:
        if isinstance(node, Mapping):
            return {
                str(key): (
                    _locator_diagnostic_projection(child)
                    if str(key) == "target_binding"
                    else sanitize(child)
                )
                for key, child in node.items()
            }
        if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
            return [sanitize(child) for child in node]
        return node

    return sanitize(projected)


def _temporal_payload_projection(payload: Mapping[str, Any]) -> dict[str, Any]:
    window = payload.get("window")
    video = payload.get("temporal_video")
    keyframes = payload.get("keyframes")
    timeline = payload.get("timeline")
    result = {
        **_allowed_scalars(
            payload,
            (
                "schema_version",
                "evidence_type",
                "role",
                "media_policy_version",
                "episode_id",
                "deck_sha256",
                "time_origin",
                "timeline_origin",
                "timeline_clock",
                "page",
                "declared_action",
                "strategy_id",
                "process_contract_type",
                "evaluation_runtime_profile_id",
                "target_roi_primary",
            ),
        ),
        "window": (
            _allowed_scalars(window, ("baseline_s", "feedback_s", "duration_s", "maximum_s"))
            if isinstance(window, Mapping)
            else {}
        ),
        "temporal_video": _video_projection(video) if isinstance(video, Mapping) else {},
        "keyframes": [_keyframe_projection(row) for row in keyframes if isinstance(row, Mapping)]
        if isinstance(keyframes, Sequence) and not isinstance(keyframes, (str, bytes, bytearray))
        else [],
        "timeline": [dict(row) for row in timeline if isinstance(row, Mapping)]
        if isinstance(timeline, Sequence) and not isinstance(timeline, (str, bytes, bytearray))
        else [],
        "roi": _roi_projection(payload.get("roi")),
    }
    process_timeline = payload.get("process_timeline")
    if isinstance(process_timeline, Mapping):
        result["process_timeline"] = _process_timeline_projection(process_timeline)
    process_facts = payload.get("process_facts")
    if isinstance(process_facts, Mapping):
        result["process_facts"] = _process_facts_projection(process_facts)
    unit_evidence = payload.get("unit_evidence")
    if isinstance(unit_evidence, Mapping):
        result["unit_evidence"] = _json_clone(
            unit_evidence, field="temporal_payload.unit_evidence"
        )
    content_settle = payload.get("content_settle")
    if isinstance(content_settle, Mapping):
        result["content_settle"] = _content_settle_projection(content_settle)
    trigger_observation = payload.get("trigger_observation")
    if isinstance(trigger_observation, Mapping):
        result["trigger_observation"] = _allowed_scalars(
            trigger_observation,
            (
                "mode",
                "declared_action",
                "observed_action",
                "declared_action_observed",
            ),
        )
    action_frames = payload.get("action_aligned_frames")
    if isinstance(action_frames, Sequence) and not isinstance(
        action_frames, (str, bytes, bytearray)
    ):
        result["action_aligned_frames"] = [
            dict(row) for row in action_frames if isinstance(row, Mapping)
        ]
    if isinstance(payload.get("target_resolution"), Mapping):
        result["target_resolution"] = _json_clone(
            payload["target_resolution"], field="temporal_payload.target_resolution"
        )
    if isinstance(payload.get("judge_media"), Mapping):
        result["judge_media"] = dict(payload["judge_media"])
    if isinstance(payload.get("full_capture"), Mapping):
        result["full_capture"] = dict(payload["full_capture"])
    if isinstance(payload.get("full_page_capture"), Mapping):
        result["full_page_capture"] = dict(payload["full_page_capture"])
    if isinstance(payload.get("target_media_diagnostic"), Mapping):
        result["target_media_diagnostic"] = dict(payload["target_media_diagnostic"])
    if isinstance(payload.get("compact_media_diagnostic"), Mapping):
        result["compact_media_diagnostic"] = dict(payload["compact_media_diagnostic"])
    if isinstance(payload.get("finite_entry_process_context"), Mapping):
        result["finite_entry_process_context"] = dict(
            payload["finite_entry_process_context"]
        )
    if isinstance(payload.get("entry_timing_evidence"), Mapping):
        result["entry_timing_evidence"] = _json_clone(
            payload["entry_timing_evidence"],
            field="temporal_payload.entry_timing_evidence",
        )
    if payload.get("target_binding_diagnostic_only") is True:
        result["target_binding_diagnostic_only"] = True
    normalizations = payload.get("projection_normalizations")
    if isinstance(normalizations, Sequence) and not isinstance(
        normalizations, (str, bytes, bytearray)
    ):
        result["projection_normalizations"] = [
            str(value) for value in normalizations if str(value)
        ]
    protocol_diagnostics = payload.get("temporal_protocol_diagnostics")
    if isinstance(protocol_diagnostics, Sequence) and not isinstance(
        protocol_diagnostics, (str, bytes, bytearray)
    ):
        result["temporal_protocol_diagnostics"] = [
            str(value) for value in protocol_diagnostics if str(value)
        ]
    if isinstance(payload.get("target_binding"), Mapping):
        result["target_binding"] = _locator_diagnostic_projection(
            payload["target_binding"]
        )
    return result


def _interaction_action_aligned_media(
    root: Path,
    episode: Mapping[str, Any],
    *,
    first_attachment_index: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:


    rows: list[dict[str, Any]] = []
    media: list[dict[str, Any]] = []
    frame_index = first_attachment_index
    episodes = episode.get("episodes")
    if not isinstance(episodes, Sequence) or isinstance(episodes, (str, bytes, bytearray)):
        return rows, media
    raw_attempts = [
        (index, run)
        for index, run in enumerate(episodes, start=1)
        if isinstance(run, Mapping)
    ]
    closure = episode.get("unit_evidence") or episode.get("collection")
    if not isinstance(closure, Mapping) and "declared_unit_ids" in episode:
        closure = episode
    declared_unit_ids = (
        _string_list(closure.get("declared_unit_ids"))
        if isinstance(closure, Mapping)
        else []
    )

    operation_rows = _operation_metadata_rows(episode)
    operation_by_id = {
        str(row.get("operation_id") or ""): row
        for row in operation_rows
        if str(row.get("operation_id") or "")
    }
    compact = episode.get("judge_temporal_video")
    segments = [
        row
        for row in (compact.get("segment_map") if isinstance(compact, Mapping) else [])
        or []
        if isinstance(row, Mapping)
    ]
    for segment in segments:
        operation_id = str(segment.get("operation_id") or "")
        if operation_id and operation_id not in operation_by_id:
            operation_by_id[operation_id] = {
                "operation_id": operation_id,
                "unit_id": str(segment.get("unit_id") or ""),
                "operation_identity": str(segment.get("operation_identity") or ""),
            }
    for _, run in raw_attempts:
        operation_id = str(run.get("operation_id") or "")
        if operation_id and operation_id not in operation_by_id:
            operation_by_id[operation_id] = {
                "operation_id": operation_id,
                "unit_id": str(
                    run.get("declared_unit_id") or run.get("unit_id") or ""
                ),
                "operation_identity": str(run.get("operation_identity") or ""),
            }
    operation_ids_by_unit: dict[str, list[str]] = {}
    for operation_id, operation in operation_by_id.items():
        unit_id = str(operation.get("unit_id") or "")
        if unit_id and operation_id not in operation_ids_by_unit.setdefault(unit_id, []):
            operation_ids_by_unit[unit_id].append(operation_id)


    inferred_unit_by_run: dict[int, str] = {}
    inferred_operation_by_run: dict[int, str] = {}
    if isinstance(closure, Mapping):
        per_unit = closure.get("per_unit_evidence")
        if isinstance(per_unit, Sequence) and not isinstance(
            per_unit, (str, bytes, bytearray)
        ):
            for unit in per_unit:
                if not isinstance(unit, Mapping):
                    continue
                unit_id = str(unit.get("unit_id") or "")
                if unit_id not in declared_unit_ids:
                    continue
                for episode_id in unit.get("episode_ids") or []:
                    match = re.search(
                        r"(?:^|[_-])ep(?:isode)?[_-]?(\d+)(?:[_-]|$)",
                        str(episode_id),
                        re.IGNORECASE,
                    )
                    if match:
                        inferred_unit_by_run.setdefault(int(match.group(1)), unit_id)
    for segment in segments:
        unit_id = str(segment.get("unit_id") or "")
        operation_id = str(segment.get("operation_id") or "")
        episode_id = str(segment.get("episode_id") or "")
        for run_index, run in raw_attempts:
            run_episode_id = str(run.get("name") or run.get("episode_id") or "")
            if episode_id and run_episode_id == episode_id:
                if unit_id in declared_unit_ids:
                    inferred_unit_by_run.setdefault(run_index, unit_id)
                if operation_id:
                    inferred_operation_by_run.setdefault(run_index, operation_id)
        match = re.search(r"(?:^|[_-])operation[_-]?(\d+)(?:[_-]|$)", operation_id)
        if unit_id in declared_unit_ids and match:
            run_index = int(match.group(1))
            inferred_unit_by_run.setdefault(run_index, unit_id)
            inferred_operation_by_run.setdefault(run_index, operation_id)

    attempts: list[tuple[int, Mapping[str, Any], str, str]] = []
    for index, run in raw_attempts:
        unit_id = str(
            run.get("declared_unit_id")
            or run.get("unit_id")
            or inferred_unit_by_run.get(index)
            or ""
        )
        operation_id = str(
            run.get("operation_id") or inferred_operation_by_run.get(index) or ""
        )
        if not operation_id:
            candidates = operation_ids_by_unit.get(unit_id, [])
            if len(candidates) == 1:
                operation_id = candidates[0]
        attempts.append((index, run, unit_id, operation_id))
    if (
        declared_unit_ids
        and len(attempts) == len(declared_unit_ids)
        and any(not unit_id for _, _, unit_id, _ in attempts)
    ):
        attempts = [
            (index, run, unit_id or declared_unit_ids[position], operation_id)
            for position, (index, run, unit_id, operation_id) in enumerate(attempts)
        ]

    attempts_by_identity: dict[tuple[str, str], list[tuple[int, Mapping[str, Any], str, str]]] = {}
    for attempt in attempts:
        index, _, unit_id, operation_id = attempt
        identity = (
            ("operation", operation_id)
            if operation_id
            else ("unresolved_run", str(index))
        )
        attempts_by_identity.setdefault(identity, []).append(attempt)

    selected: list[tuple[int, Mapping[str, Any], str, str]] = []
    for candidates in attempts_by_identity.values():
        accepted = [
            candidate
            for candidate in candidates
            if candidate[1].get("accepted_response") is True
            and candidate[1].get("action_delivery_verified") is True
            and candidate[1].get("runtime_valid") is not False
        ]
        selected.append((accepted or candidates)[-1])
    selected.sort(key=lambda row: row[0])


    for run_index, run, resolved_unit_id, resolved_operation_id in selected:
        shots = run.get("shots")
        if not isinstance(shots, Mapping):
            continue
        evidence = run.get("evidence") if isinstance(run.get("evidence"), Mapping) else {}
        visual_states = (
            evidence.get("target_visual_states")
            if isinstance(evidence.get("target_visual_states"), Mapping)
            else {}
        )
        target = run.get("target") if isinstance(run.get("target"), Mapping) else {}
        phases = ("before", "mid", "after", "toggle_return")
        for phase in phases:
            source_phase = phase
            if (
                phase == "after"
                and run.get("alternate_checkpoint_state_reached") is True
                and shots.get("alternate_after")
            ):
                source_phase = "alternate_after"
            filename = str(shots.get(source_phase) or "").strip()
            if not filename:
                continue
            relative = filename if "/" in filename else f"screenshots/{filename}"
            ref = _static_image_ref(
                root,
                relative,
                field=f"episodes[{run_index - 1}].shots.{phase}",
            )
            formal_identities = (
                run.get("formal_state_page_identity")
                if isinstance(run.get("formal_state_page_identity"), Mapping)
                else {}
            )
            operation_metadata = operation_by_id.get(resolved_operation_id) or {}
            segment_rows = [
                segment
                for segment in segments
                if (
                    resolved_operation_id
                    and str(segment.get("operation_id") or "")
                    == resolved_operation_id
                )
                or (
                    not resolved_operation_id
                    and resolved_unit_id
                    and len(operation_ids_by_unit.get(resolved_unit_id, [])) == 1
                    and str(segment.get("unit_id") or "") == resolved_unit_id
                )
            ]
            segment_phase = {
                "before": "before",
                "mid": "action",
                "after": "after",
                "toggle_return": "settled",
            }[phase]
            state_ids = [
                str(value)
                for segment in segment_rows
                if str(segment.get("checkpoint_role") or "") == segment_phase
                for value in segment.get("state_ids") or []
                if str(value)
            ]
            phase_state_ids = run.get("state_ids_by_phase")
            if isinstance(phase_state_ids, Mapping):
                state_ids.extend(
                    str(value)
                    for value in phase_state_ids.get(phase) or []
                    if str(value)
                )
            direct_state_id = str(run.get("state_id") or "")
            if direct_state_id:
                state_ids.append(direct_state_id)
            state_ids = list(dict.fromkeys(state_ids))
            operation_identity = str(
                run.get("operation_identity")
                or operation_metadata.get("operation_identity")
                or next(
                    (
                        segment.get("operation_identity")
                        for segment in segment_rows
                        if segment.get("operation_identity")
                    ),
                    "",
                )
                or ""
            )
            for state_id in state_ids or [""]:
                label = f"image-{frame_index}"
                frame_index += 1
                media.append(dict(ref))
                rows.append({
                    "run_index": run_index,
                    "unit_id": resolved_unit_id or None,
                    "operation_id": resolved_operation_id or None,
                    "operation_identity": operation_identity or None,
                    "state_id": state_id or None,
                    "state_ids": list(state_ids),
                    "state_media_identity": {
                        "operation_id": resolved_operation_id or None,
                        "state_id": state_id or None,
                        "phase": phase,
                    },
                    "unit_id_inferred": (
                        True
                        if resolved_unit_id and not str(run.get("unit_id") or "")
                        else None
                    ),
                    "phase": phase,
                    "attachment_label": label,
                    "action": run.get("action"),
                    "observed_trigger": (
                        (run.get("alternate_trigger") or {}).get("action")
                        if source_phase == "alternate_after"
                        else run.get("action")
                    ),
                    "declared_target": run.get("declared_target"),
                    "target": _allowed_scalars(target, _TARGET_SCALAR_FIELDS),
                    "local_pixel_delta": evidence.get("local_pixel_delta"),
                    "mid_local_pixel_delta": evidence.get("mid_local_pixel_delta"),
                    "local_ambient_baseline_delta": evidence.get(
                        "local_ambient_baseline_delta"
                    ),
                    "local_responded": evidence.get("local_responded"),
                    "responded": run.get("responded"),
                    "accepted_response": run.get("accepted_response"),
                    "initial_state_observed": (
                        True
                        if run.get("initial_state_observed") is True
                        or run.get("state_already_active_before_action") is True
                        else None
                    ),
                    "machine_active_hint": (
                        "true"
                        if run.get("initial_state_observed") is True
                        or run.get("state_already_active_before_action") is True
                        else "unknown"
                    ),
                    "initial_state_semantic_attribution": (
                        "machine_confirmed"
                        if run.get("initial_state_observed") is True
                        or run.get("state_already_active_before_action") is True
                        else "judge_required"
                    ),
                    "action_delivery_verified": run.get("action_delivery_verified"),
                    "runtime_valid": run.get("runtime_valid"),
                    "page_identity": dict(formal_identities.get(phase) or {}),
                    "target_visual_state": _target_visual_state_projection(
                        visual_states.get(phase)
                    ),
                })
    return rows, media


def _identity_page_number(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)) and int(value) == value:
        return int(value)
    match = re.search(r"(\d+)\s*$", str(value))
    return int(match.group(1)) if match else None


def _validate_compact_current_raw_identity(
    compact: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    role: str,
    page: int,
) -> None:
    identity = compact.get("page_identity")
    identity = identity if isinstance(identity, Mapping) else {}
    for field, value in (
        ("expected_page", compact.get("expected_page")),
        ("page_identity.expected_page", identity.get("expected_page")),
    ):
        observed = _identity_page_number(value)
        if observed is not None and observed != page:
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge media identity belongs to another page",
                field=f"judge_temporal_video.{field}",
                details={"expected_page": page, "observed_page": observed},
            )


    if role == "entry":
        return

    auto_process = (
        role == "process"
        and str(episode.get("strategy_id") or "")
        == "process.auto_staged_sequence"
    )
    interaction_compact = role == "interaction" or (
        role == "process"
        and str(episode.get("strategy_id") or "")
        == "process.manual_step_sequence"
    )
    if interaction_compact and str(compact.get("compact_policy") or "") not in {
        "declared_interaction_windows_v2",
        "declared_interaction_windows_v23",
    }:
        raise _ProjectionError(
            "invalid_judge_temporal_video",
            "interaction compact media uses a stale packaging policy",
            field="judge_temporal_video.compact_policy",
            details={"disposition": "repackage"},
        )
    if auto_process:
        media_disposition = _auto_process_media_disposition(episode, page)
        if media_disposition["disposition"] != "ready":
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "automatic process compact lacks verified target-page boundaries or declared-stage coverage",
                field="judge_temporal_video.segment_map",
                details=media_disposition,
            )

    closure = episode.get("unit_evidence")
    closure = closure if isinstance(closure, Mapping) else episode
    declared_ids = {
        str(value)
        for value in closure.get("declared_unit_ids") or []
        if str(value).strip()
    }
    covered_segment_unit_ids: set[str] = set()
    segment_rows = [
        row for row in compact.get("segment_map") or [] if isinstance(row, Mapping)
    ]
    if not segment_rows:
        raise _ProjectionError(
            "invalid_judge_temporal_video",
            "compact Judge media has no segment-local first/last page identity",
            field="judge_temporal_video.segment_map",
            details={"disposition": "repackage"},
        )
    for index, segment in enumerate(segment_rows):
        if not isinstance(segment, Mapping):
            continue
        unit_id = str(segment.get("unit_id") or "").strip()
        if unit_id:
            covered_segment_unit_ids.add(unit_id)
        if unit_id and declared_ids and unit_id not in declared_ids:
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge segment does not belong to the current raw unit closure",
                field=f"judge_temporal_video.segment_map[{index}].unit_id",
                details={
                    "unit_id": unit_id,
                    "declared_unit_ids": sorted(declared_ids),
                },
            )
        before = segment.get("before_page_identity")
        if not isinstance(before, Mapping):
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge segment lacks before-action page identity",
                field=f"judge_temporal_video.segment_map[{index}].before_page_identity",
            )
        before_page = _identity_page_number(
            before.get("observed_page")
            or before.get("observed_page_identity")
            or before.get("actual_page")
        )
        if before.get("matches") is not True or before_page != page:
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge segment starts outside the current raw target page",
                field=(
                    "judge_temporal_video."
                    f"segment_map[{index}].before_page_identity"
                ),
            )
        after = segment.get("after_page_identity")
        if not isinstance(after, Mapping):
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge segment lacks after-action page identity",
                field=f"judge_temporal_video.segment_map[{index}].after_page_identity",
            )
        classification = str(segment.get("page_identity_classification") or "")
        after_page = _identity_page_number(
            after.get("observed_page")
            or after.get("observed_page_identity")
            or after.get("actual_page")
        )
        model_misnavigation = (
            classification == "model_caused_misnavigation_scoreable_negative"
        )
        if after_page is None or (
            not model_misnavigation
            and (after.get("matches") is not True or after_page != page)
        ):
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge segment has unverified page contamination",
                field=(
                    "judge_temporal_video."
                    f"segment_map[{index}].after_page_identity"
                ),
            )


    if (
        compact.get("segment_page_identity_verified") is not True
        if auto_process
        else compact.get("segment_page_identity_verified") is False
    ):
        raise _ProjectionError(
            "invalid_judge_temporal_video",
            "compact Judge segment identity was not verified against the current raw",
            field="judge_temporal_video.segment_page_identity_verified",
        )

    if role != "process":
        return
    process = episode.get("process_timeline")
    if not isinstance(process, Mapping):
        return
    contract = process.get("contract")
    contract = contract if isinstance(contract, Mapping) else {}
    expected_identity_page = _identity_page_number(
        contract.get("expected_page_identity")
    )
    if expected_identity_page is not None and expected_identity_page != page:
        raise _ProjectionError(
            "invalid_judge_temporal_video",
            "compact process media is paired with another raw process page identity",
            field="process_timeline.contract.expected_page_identity",
        )
    for run_index, run in enumerate(process.get("runs") or []):
        if not isinstance(run, Mapping):
            continue
        summary = run.get("summary")
        summary = summary if isinstance(summary, Mapping) else {}
        run_identity = summary.get("page_identity")
        if not isinstance(run_identity, Mapping):
            continue
        run_expected_page = _identity_page_number(run_identity.get("expected"))
        if run_expected_page is not None and run_expected_page != page:
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact process media does not match the current raw run identity",
                field=(
                    f"process_timeline.runs[{run_index}]."
                    "summary.page_identity"
                ),
                )


def _validated_compact_or_full_capture(
    compact: Mapping[str, Any],
    *,
    episode: Mapping[str, Any],
    role: str,
    page: int,
) -> tuple[Mapping[str, Any] | None, dict[str, Any] | None]:
    if (
        role == "process"
        and str(episode.get("strategy_id") or "")
        == "process.auto_staged_sequence"
    ):
        compact = _auto_process_compact_with_raw_identities(compact, episode, page)
    try:
        _validate_compact_current_raw_identity(
            compact,
            episode=episode,
            role=role,
            page=page,
        )
    except _ProjectionError as exc:
        if (
            role == "process"
            and str(episode.get("strategy_id") or "")
            == "process.auto_staged_sequence"
        ):
            details = dict(exc.details)
            details.setdefault("disposition", "repackage")
            raise _ProjectionError(
                exc.code,
                str(exc),
                field=exc.field,
                details=details,
            ) from exc
        if exc.code == "invalid_judge_temporal_video" and (
            exc.details.get("disposition") == "repackage"
            or "page_identity" in str(exc.field or "")
            or "segment_map" in str(exc.field or "")
            or "page contamination" in str(exc)
            or "outside the current raw target page" in str(exc)
        ):
            return None, {
                "status": "compact_page_identity_unusable",
                "code": exc.code,
                "message": str(exc),
                "field": exc.field,
                "fallback": "full_page_episode_video",
            }
        raise
    return compact, None


def _temporal_evidence(
    root: Path,
    *,
    episode: Mapping[str, Any],
    role: str,
    page: int,
    runtime_profile_id: str,
    expected_deck_sha256: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    strategy_id = str(episode.get("strategy_id") or "")
    if strategy_id == "interaction.replay_reset_control":
        if episode.get("terminal_handoff_matches") is not True:
            raise _ProjectionError(
                "process_replay_handoff_mismatch",
                "replay episode baseline does not match the preceding process terminal state",
            )
    clean_episode = _episode_projection(episode)
    if (
        clean_episode.get("time_origin")
        and clean_episode.get("timeline_origin") != clean_episode.get("time_origin")
    ):
        clean_episode["timeline_origin"] = clean_episode["time_origin"]
        clean_episode["projection_normalizations"] = [
            *list(clean_episode.get("projection_normalizations") or []),
            "collector_timeline_origin_label_aligned_to_media_origin",
        ]
    if (
        role == "entry"
        and clean_episode.get("time_origin") == "target_page_first_composite_frame"
        and isinstance(clean_episode.get("temporal_video"), dict)
        and clean_episode["temporal_video"].get("origin") == "page_entry_trigger"
        and isinstance(episode.get("nav"), Mapping)
        and isinstance(episode["nav"].get("formal_origin_delay_ms"), (int, float))
    ):


        clean_episode["temporal_video"]["origin"] = clean_episode["time_origin"]
    if _positive_page(clean_episode.get("page")) != page:
        raise _ProjectionError("episode_page_mismatch", "temporal episode page does not match the requested page")
    episode_sha = _valid_sha256(clean_episode.get("deck_sha256"), field="episode.deck_sha256")
    if episode_sha != expected_deck_sha256:
        raise _ProjectionError(
            "deck_sha256_mismatch",
            "temporal episode and canonical entry evidence have different deck SHA-256 values",
            details={"entry": expected_deck_sha256, "episode": episode_sha},
        )
    auto_process = role == "process" and strategy_id == "process.auto_staged_sequence"
    visual_process = episode.get("visual_process_observation")
    if auto_process and isinstance(visual_process, Mapping) and visual_process.get("valid") is True:
        if not all(
            visual_process.get(field) is True
            for field in ("page_identity_valid", "runtime_valid", "zero_input")
        ):
            raise _ProjectionError(
                "invalid_visual_process_observation",
                "passive process observation lacks verified page/runtime/zero-input facts",
            )
        raw_video = clean_episode.get("temporal_video")
        if not isinstance(raw_video, Mapping) or raw_video.get("available") is not True:
            raise _ProjectionError(
                "invalid_visual_process_observation",
                "passive process observation has no complete video",
            )
        video = _video_projection(raw_video)
        if (
            int(video.get("width") or 0) != VIEWPORT["width"]
            or int(video.get("height") or 0) != VIEWPORT["height"]
            or float(video.get("fps") or 0) < 5.9
            or float(video.get("duration_s") or video.get("duration") or 0) <= 0
            or not str(video.get("codec") or "").lower().startswith("h264")
        ):
            raise _ProjectionError(
                "invalid_visual_process_observation",
                "passive process video does not satisfy the frozen media protocol",
            )
        video_ref = _media_ref(
            root,
            raw_video.get("file"),
            field="temporal_video.file",
            kind="video",
        )
        keyframes = [
            row
            for row in raw_video.get("keyframes") or []
            if isinstance(row, Mapping) and row.get("file")
        ]
        if len(keyframes) < 4:
            raise _ProjectionError(
                "invalid_visual_process_observation",
                "passive process observation lacks before/mid/after/settled keyframes",
            )
        media = [video_ref]
        projected_keyframes = []
        for index, row in enumerate(keyframes):
            ref = _media_ref(
                root,
                row.get("file"),
                field=f"temporal_video.keyframes[{index}].file",
                kind="image",
            )
            attachment_label = _append_unique_media(media, ref)
            projected_keyframes.append(
                {
                    **_keyframe_projection(row),
                    "attachment_label": attachment_label,
                    "sha256": ref["sha256"],
                }
            )
        raw_duration = float(
            video.get("duration_s") or video.get("duration") or 0.0
        )
        full_capture = {
            "retained_for_audit": True,
            "attached_to_judge": False,
            "sha256": video_ref["sha256"],
            "duration_s": raw_duration,
            "fps": video.get("fps"),
            "keyframe_count": len(projected_keyframes),
        }
        judge_media = {
            "source": "full_temporal_video",
            "sha256": video_ref["sha256"],
            "duration_s": raw_duration,
            "fps": video.get("fps"),
            "keyframe_count": len(projected_keyframes),
        }
        compact = clean_episode.get("judge_temporal_video")
        pending_compact_diagnostic = None
        if isinstance(compact, Mapping) and compact.get("available") is True:
            raw_compact = episode.get("judge_temporal_video")
            compact, compact_diagnostic = _validated_compact_or_full_capture(
                raw_compact if isinstance(raw_compact, Mapping) else compact,
                episode=episode,
                role=role,
                page=page,
            )

            pending_compact_diagnostic = compact_diagnostic
        if isinstance(compact, Mapping) and compact.get("available") is True:
            if (
                compact.get("page_identity_matches") is False
                and compact.get("model_caused_misnavigation") is not True
            ):
                raise _ProjectionError(
                    "invalid_judge_temporal_video",
                    "compact Judge video does not preserve the declared page identity",
                    details={"page_identity": compact.get("page_identity")},
                )
            if (
                int(compact.get("width") or 0) != VIEWPORT["width"]
                or int(compact.get("height") or 0) != VIEWPORT["height"]
                or float(compact.get("fps") or 0.0) < 5.9
                or float(
                    compact.get("duration_s") or compact.get("duration") or 0.0
                )
                <= 0
                or not str(compact.get("codec") or "").lower().startswith("h264")
            ):
                raise _ProjectionError(
                    "invalid_judge_temporal_video",
                    "compact process video does not satisfy the media protocol",
                )
            compact_ref = _media_ref(
                root,
                compact.get("file"),
                field="judge_temporal_video.file",
                kind="video",
            )
            compact_rows = [
                row
                for row in compact.get("keyframes") or []
                if isinstance(row, Mapping) and row.get("file")
            ]
            if len(compact_rows) < 3:
                raise _ProjectionError(
                    "invalid_judge_temporal_video",
                    "compact process video requires start/process/settled keyframes",
                )
            media = [compact_ref]
            projected_keyframes = []
            for index, row in enumerate(compact_rows):
                ref = _media_ref(
                    root,
                    row.get("file"),
                    field=f"judge_temporal_video.keyframes[{index}].file",
                    kind="image",
                )
                attachment_label = _append_unique_media(media, ref)
                projected_keyframes.append(
                    {
                        **_keyframe_projection(row),
                        "attachment_label": attachment_label,
                        "sha256": ref["sha256"],
                    }
                )
            video = _video_projection(compact)
            video.pop("file", None)
            video["sha256"] = compact_ref["sha256"]
            judge_media = {
                "source": "query_aligned_compact_temporal_video",
                "sha256": compact_ref["sha256"],
                "source_full_capture_sha256": video_ref["sha256"],
                "segment_map": [
                    dict(row)
                    for row in compact.get("segment_map") or []
                    if isinstance(row, Mapping)
                ],
                "duration_s": compact.get("duration_s") or compact.get("duration"),
                "fps": compact.get("fps"),
                "keyframe_count": len(projected_keyframes),
            }
        else:
            video.pop("file", None)
        video["attachment_label"] = "video-1"
        payload = {
            "schema_version": "novapptbench_visual_process_projection_v1",
            "evidence_type": "passive_process_video",
            "role": "process",
            "episode_id": clean_episode.get("episode_id"),
            "deck_sha256": episode_sha,
            "time_origin": clean_episode.get("time_origin"),
            "evaluation_runtime_profile_id": runtime_profile_id,
            "semantic_attribution": "judge_required",
            "machine_timeline_diagnostic_only": True,
            "process_media_origin": (
                "verified_entry_episode"
                if isinstance(episode.get("entry_episode_reuse"), Mapping)
                else "dedicated_process_episode"
            ),
            "temporal_video": video,
            "keyframes": projected_keyframes,
            "judge_media": judge_media,
            "full_capture": full_capture,
            "timeline": _timeline_projection(clean_episode),
            "process_timeline_diagnostic": _process_timeline_projection(
                clean_episode.get("process_timeline")
            ),
        }
        if pending_compact_diagnostic is not None:
            payload["compact_media_diagnostic"] = pending_compact_diagnostic
        return payload, media
    builder_role = "auto_process" if auto_process else role
    try:
        payload = temporal_evidence_payload(
            role=builder_role,
            episode=clean_episode,
            timeline=_canonical_temporal_timeline(
                clean_episode,
                _timeline_projection(clean_episode),
            ),
        )
    except (TypeError, ValueError) as exc:
        raise _ProjectionError("invalid_temporal_evidence", str(exc)) from exc
    if role == "process":
        payload["role"] = "process"
    if clean_episode.get("target_binding_diagnostic_only") is True:
        payload["target_binding_diagnostic_only"] = True
    if clean_episode.get("projection_normalizations"):
        payload["projection_normalizations"] = list(
            clean_episode["projection_normalizations"]
        )
    if isinstance(clean_episode.get("target_binding"), Mapping):
        payload["target_binding"] = _locator_diagnostic_projection(
            clean_episode["target_binding"]
        )
    if isinstance(clean_episode.get("target_resolution"), Mapping):
        payload["target_resolution"] = _json_clone(
            clean_episode["target_resolution"],
            field="episode.target_resolution",
        )

    target_video = clean_episode.get("target_temporal_video")

    video = payload.get("temporal_video")
    if not isinstance(video, dict):
        raise _ProjectionError("invalid_temporal_evidence", "temporal episode has no video metadata")
    video_ref = _media_ref(root, video.get("file"), field="temporal_video.file", kind="video")
    video["file"] = video_ref["path"]
    video["sha256"] = video_ref["sha256"]

    keyframes = payload.get("keyframes")
    if not isinstance(keyframes, list):
        raise _ProjectionError("invalid_temporal_evidence", "temporal episode has no keyframe list")
    media = [video_ref]
    projected_keyframes = []
    for index, row in enumerate(keyframes):
        if not isinstance(row, Mapping):
            raise _ProjectionError("invalid_temporal_evidence", f"keyframe {index} is not an object")
        ref = _static_image_ref(
            root,
            row,
            field=f"keyframes[{index}].file",
        )
        attachment_label = _append_unique_media(media, ref)
        projected_keyframes.append(
            {
                **_keyframe_projection(row),
                "file": ref["path"],
                "sha256": ref["sha256"],
                "attachment_label": attachment_label,
            }
        )
    payload["keyframes"] = projected_keyframes
    payload["evaluation_runtime_profile_id"] = runtime_profile_id
    compact_only_fallback = clean_episode.get("compact_only_fallback") is True
    try:
        if not compact_only_fallback:
            validate_temporal_evidence(payload)
    except (TypeError, ValueError) as exc:
        message = str(exc)
        derived_diagnostics = (
            message.startswith("temporal timeline missing required phases:")
            or message
            in {
                "temporal timeline exceeds the recorded video window",
                "unit evidence closure has inconsistent collection_complete",
                "complete unit evidence cannot be evaluator-invalid",
                "incomplete unit evidence must be evaluator-invalid",
            }
        )
        if derived_diagnostics:
            payload.setdefault("temporal_protocol_diagnostics", []).append(message)
        else:
            raise _ProjectionError("invalid_temporal_evidence", message) from exc

    raw_duration = float(video.get("duration_s") or video.get("duration") or 0.0)
    payload["full_capture"] = {
        "retained_for_audit": not compact_only_fallback,
        "attached_to_judge": False,
        "sha256": video_ref["sha256"],
        "duration_s": raw_duration,
        "fps": video.get("fps"),
        "width": video.get("width"),
        "height": video.get("height"),
        "codec": video.get("codec"),
        "keyframe_count": len(projected_keyframes),
    }
    if compact_only_fallback:
        payload["full_capture"]["source"] = "query_aligned_compact_fallback"
        payload.setdefault("temporal_protocol_diagnostics", []).append(
            "diagnostic long capture unavailable; validated query-aligned compact video is formal evidence"
        )
    judge_video = clean_episode.get("judge_temporal_video")
    if isinstance(judge_video, Mapping) and judge_video.get("available") is True:
        compact = dict(judge_video)
        raw_compact = episode.get("judge_temporal_video")
        validated_compact, compact_diagnostic = _validated_compact_or_full_capture(
            raw_compact if isinstance(raw_compact, Mapping) else compact,
            episode=episode,
            role=role,
            page=page,
        )
        if compact_diagnostic is not None:
            payload["compact_media_diagnostic"] = compact_diagnostic
            judge_video = None
        else:
            compact = dict(validated_compact or compact)
    if isinstance(judge_video, Mapping) and judge_video.get("available") is True:
        if (
            compact.get("page_identity_matches") is False
            and compact.get("model_caused_misnavigation") is not True
        ):
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge video does not preserve the declared page identity",
                details={"page_identity": compact.get("page_identity")},
            )
        compact_duration = float(
            compact.get("duration_s") or compact.get("duration") or 0.0
        )
        compact_fps = float(compact.get("fps") or 0.0)
        if (
            int(compact.get("width") or 0) != VIEWPORT["width"]
            or int(compact.get("height") or 0) != VIEWPORT["height"]
            or compact_fps < 5.9
            or compact_duration <= 0
            or not str(compact.get("codec") or "").lower().startswith("h264")
        ):
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge video does not satisfy the frozen media protocol",
            )
        compact_ref = _media_ref(
            root,
            compact.get("file"),
            field="judge_temporal_video.file",
            kind="video",
        )
        segment_map = [
            dict(row)
            for row in compact.get("segment_map") or []
            if isinstance(row, Mapping)
        ]
        previous_judge_end = 0.0
        for index, segment in enumerate(segment_map):
            source_range = segment.get("source_range_s")
            judge_range = segment.get("judge_range_s")
            if (
                not isinstance(source_range, Sequence)
                or isinstance(source_range, (str, bytes, bytearray))
                or len(source_range) != 2
                or not isinstance(judge_range, Sequence)
                or isinstance(judge_range, (str, bytes, bytearray))
                or len(judge_range) != 2
            ):
                raise _ProjectionError(
                    "invalid_judge_temporal_video",
                    f"compact segment {index} has invalid ranges",
                )
            source_start, source_end = (float(value) for value in source_range)
            judge_start, judge_end = (float(value) for value in judge_range)
            if (
                source_start < 0
                or source_end < source_start
                or judge_start < previous_judge_end - 0.001
                or judge_end < judge_start
                or judge_end > compact_duration + 0.35
            ):
                raise _ProjectionError(
                    "invalid_judge_temporal_video",
                    f"compact segment {index} is outside its media window",
                )
            previous_judge_end = judge_end
        compact_keyframes = [
            row
            for row in compact.get("keyframes") or []
            if isinstance(row, Mapping) and row.get("file")
        ]
        if len(compact_keyframes) < 3:
            raise _ProjectionError(
                "invalid_judge_temporal_video",
                "compact Judge video requires start/process/settled keyframes",
            )
        compact_media = [compact_ref]
        compact_projected_keyframes = []
        for index, row in enumerate(compact_keyframes):
            ref = _static_image_ref(
                root,
                row.get("file"),
                field=f"judge_temporal_video.keyframes[{index}].file",
            )
            attachment_label = _append_unique_media(compact_media, ref)
            compact_projected_keyframes.append(
                {
                    **_keyframe_projection(row),
                    "sha256": ref["sha256"],
                    "attachment_label": attachment_label,
                }
            )
        compact_projection = _video_projection(compact)
        compact_projection.pop("file", None)
        compact_projection["sha256"] = compact_ref["sha256"]
        compact_projection["attachment_label"] = "video-1"
        compact_projection["complete_episode"] = True
        payload["temporal_video"] = compact_projection
        payload["keyframes"] = compact_projected_keyframes
        payload["judge_media"] = {
            "source": "query_aligned_compact_temporal_video",
            "sha256": compact_ref["sha256"],
            "source_full_capture_sha256": video_ref["sha256"],
            "segment_map": segment_map,
            "duration_s": compact_duration,
            "fps": compact.get("fps"),
            "keyframe_count": len(compact_projected_keyframes),
        }
        media = compact_media
    else:
        video.pop("file", None)
        video["attachment_label"] = "video-1"
        for keyframe in projected_keyframes:
            keyframe.pop("file", None)
        payload["judge_media"] = {
            "source": "full_temporal_video",
            "sha256": video_ref["sha256"],
            "duration_s": raw_duration,
            "fps": video.get("fps"),
            "keyframe_count": len(projected_keyframes),
        }
    if isinstance(target_video, Mapping) and target_video.get("available") is True:
        target_ref = _media_ref(
            root,
            target_video.get("file"),
            field="target_temporal_video.file",
            kind="video",
        )
        payload["target_media_diagnostic"] = {
            "retained_for_audit": True,
            "attached_to_judge": False,
            "sha256": target_ref["sha256"],
            "binding": _allowed_scalars(
                target_video,
                (
                    "target_selector",
                    "binding_mode",
                    "isolated_target_layer",
                    "source_crop",
                ),
            ),
        }
        strongest_pair = target_video.get("strongest_adjacent_pair")
        target_keyframes = {
            str(row.get("file") or ""): row
            for row in target_video.get("keyframes") or []
            if isinstance(row, Mapping)
        }
        if isinstance(strongest_pair, Mapping):
            before = target_keyframes.get(str(strongest_pair.get("before") or ""))
            after = target_keyframes.get(str(strongest_pair.get("after") or ""))
            if before and after:
                payload["target_media_diagnostic"]["strongest_adjacent_pair"] = {
                    "before_time_s": before.get("requested_time_s"),
                    "after_time_s": after.get("requested_time_s"),
                    "pixel_delta": strongest_pair.get("pixel_delta"),
                }
    if role == "sustained":
        content_settle = episode.get("content_settle")
        try:
            post_settle_max_delta = float(episode.get("max_delta") or 0.0)
        except (TypeError, ValueError):
            post_settle_max_delta = -1.0
        finite_track_settled_before_capture = bool(
            post_settle_max_delta == 0.0
            and isinstance(content_settle, Mapping)
            and content_settle.get("settled") is True
            and float(content_settle.get("elapsed_ms") or 0.0) >= 500.0
            and int(
                content_settle.get("remaining_information_bearing_animation_count")
                or 0
            )
            == 0
        )
        if finite_track_settled_before_capture:
            entry = _page_trace(root, "probes/entry_reveal_trace.json", page)
            entry_video = entry.get("temporal_video")
            nav = entry.get("nav")
            identity = (
                nav.get("formal_media_page_identity")
                if isinstance(nav, Mapping)
                else None
            )
            verified_entry = bool(
                entry.get("evidence_page_verified") is True
                and entry.get("deck_sha256") == expected_deck_sha256
                and isinstance(identity, Mapping)
                and identity.get("matches") is True
                and isinstance(entry_video, Mapping)
                and entry_video.get("available") is True
                and entry_video.get("page_identity_matches") is True
                and int(entry_video.get("width") or 0) == VIEWPORT["width"]
                and int(entry_video.get("height") or 0) == VIEWPORT["height"]
                and float(entry_video.get("fps") or 0.0) >= 5.9
                and float(
                    entry_video.get("duration_s")
                    or entry_video.get("duration")
                    or 0.0
                )
                > 0
                and str(entry_video.get("codec") or "").lower().startswith("h264")
            )
            if verified_entry:
                entry_ref = _media_ref(
                    root,
                    entry_video.get("file"),
                    field="entry_reveal_trace.temporal_video.file",
                    kind="video",
                )
                entry_label = _append_unique_media(media, entry_ref)
                raw_entry_keyframes = [
                    row
                    for row in entry_video.get("keyframes") or []
                    if isinstance(row, Mapping) and row.get("file")
                ]
                selected_keyframes = []
                if raw_entry_keyframes:
                    indexes = sorted(
                        {0, len(raw_entry_keyframes) // 2, len(raw_entry_keyframes) - 1}
                    )
                    for index in indexes:
                        ref = _static_image_ref(
                            root,
                            raw_entry_keyframes[index],
                            field=f"entry_reveal_trace.temporal_video.keyframes[{index}]",
                        )
                        selected_keyframes.append(
                            {
                                "attachment_label": _append_unique_media(media, ref),
                                "requested_time_s": raw_entry_keyframes[index].get(
                                    "requested_time_s"
                                ),
                            }
                        )
                payload["finite_entry_process_context"] = {
                    "status": "verified",
                    "semantic_attribution": "judge_required",
                    "reason": (
                        "finite information-bearing motion settled before the "
                        "post-settle sustained window"
                    ),
                    "entry_video_attachment_label": entry_label,
                    "entry_duration_s": entry_video.get("duration_s")
                    or entry_video.get("duration"),
                    "entry_keyframes": selected_keyframes,
                    "post_settle_video_attachment_label": payload.get(
                        "temporal_video", {}
                    ).get("attachment_label"),
                    "post_settle_max_delta": post_settle_max_delta,
                }
    locator_frame = clean_episode.get("target_locator_frame")
    if locator_frame:
        locator_ref = _static_image_ref(
            root,
            locator_frame,
            field="target_locator_frame",
        )
        payload["target_locator_frame"] = {
            "attachment_label": _append_unique_media(media, locator_ref),
            "sha256": locator_ref["sha256"],
            "purpose": "full_page_location_context_for_declared_target_binding",
        }
    if role == "interaction":
        action_frames, action_media = _interaction_action_aligned_media(
            root,
            episode,
            first_attachment_index=len(media) + 1,
        )
        if action_frames:
            drag_action_media_primary = payload.get("declared_action") == "drag"
            if drag_action_media_primary:


                media = media[:1]
                media[0]["label"] = "video-full-operation"
                if isinstance(payload.get("temporal_video"), dict):
                    payload["temporal_video"]["attachment_label"] = "video-full-operation"
                payload["keyframes"] = []
                payload.pop("target_locator_frame", None)
                payload["judge_media"]["state_frame_source"] = (
                    "action_aligned_full_page_before_mid_after"
                )
            for frame_index, (frame, ref) in enumerate(
                zip(action_frames, action_media),
                start=1,
            ):
                if drag_action_media_primary:
                    unit_label = re.sub(
                        r"[^a-zA-Z0-9_-]+",
                        "-",
                        str(frame.get("unit_id") or "unit"),
                    ).strip("-")
                    ref["label"] = (
                        f"image-{unit_label}-{frame['phase']}-{frame_index}-full-page"
                    )
                frame["attachment_label"] = _append_unique_media(media, ref)
            payload["action_aligned_frames"] = action_frames
            if drag_action_media_primary:
                payload["keyframes"] = [
                    {
                        "attachment_label": frame["attachment_label"],
                        "requested_time_s": float(index),
                        "source_time_s": float(index),
                        "checkpoint_roles": [str(frame["phase"])],
                    }
                    for index, frame in enumerate(action_frames)
                ]
                payload["keyframes"].append(
                    {
                        "attachment_label": action_frames[-1]["attachment_label"],
                        "requested_time_s": float(len(action_frames)),
                        "source_time_s": float(len(action_frames)),
                        "checkpoint_roles": ["settled"],
                    }
                )
    if role == "entry":


        pass
    return _temporal_payload_projection(payload), media


def _invalid_result(
    *,
    cell: str,
    page: Any,
    selection_id: str | None,
    error: _ProjectionError,
) -> dict[str, Any]:
    reason: dict[str, Any] = {"code": error.code, "message": str(error)}
    if error.field:
        reason["field"] = error.field
    if error.details:
        reason["details"] = _diagnostic_details(error.details)
    return {
        "schema_version": PROJECTION_SCHEMA_VERSION,
        "cell": cell,
        "state": EVALUATOR_INVALID,
        "page": page,
        "selection_id": selection_id,
        "evidence": None,
        "media": [],
        "invalid_reasons": [reason],
    }


def _scoreable_result(
    *,
    cell: str,
    page: int,
    selection_id: str | None,
    evidence: Mapping[str, Any],
    media: Sequence[Mapping[str, Any]],
    binding: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    result = {
        "schema_version": PROJECTION_SCHEMA_VERSION,
        "cell": cell,
        "state": SCOREABLE,
        "page": page,
        "selection_id": selection_id,
        "evidence": dict(evidence),
        "media": [dict(row) for row in media],
        "invalid_reasons": [],
    }
    if binding:
        result["binding"] = _allowed_scalars(
            binding,
            ("strategy_id", "episode_source", "episode_id", "lifecycle_id"),
        )
    return result


def _probe_navigation_collapsed(model_dir: str | Path) -> bool:


    try:
        root = _root(model_dir)
    except _ProjectionError:
        return False
    navigation = _read_json(root, "probes/navigation.json", required=False)
    rows = navigation.get("pages")
    return isinstance(rows, list) and len(rows) == 0


def _confirmed_page_absence(
    root: Path,
    page: int,
    runtime_profile_id: str,
) -> dict[str, Any] | None:
    navigation = _read_json(root, "probes/navigation.json")
    rows = navigation.get("pages")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise _ProjectionError(
            "invalid_navigation_evidence",
            "navigation.pages must be an array",
            field="probes/navigation.json#pages",
        )
    if not rows:


        entry = _read_json(root, "probes/entry_reveal_trace.json", required=False)
        entry_page = (entry.get("pages") or {}).get(str(page))
        if isinstance(entry_page, Mapping):
            nav = entry_page.get("nav")
            if isinstance(nav, Mapping) and nav.get("target_page") == page:
                rows = [nav]
        elif not any(
            isinstance((_read_json(root, relative, required=False).get("pages") or {}).get(str(page)), Mapping)
            for relative in (
                "probes/continuous_trace.json",
                "probes/process_trace.json",
                "probes/interaction_trace.json",
            )
        ):


            info = _read_json(root, "deck_info.json")
            digest = _valid_sha256(info.get("deck_sha256"), field="deck_info.deck_sha256")
            if _sha256_file(root / "deck.html") != digest:
                raise _ProjectionError("deck_sha256_mismatch", "degraded evidence is not bound to the deck")
            return {
                "schema_version": "novapptbench_degraded_page_no_evidence_v1",
                "evidence_type": "degraded_page_no_evidence",
                "page": page,
                "deck_sha256": digest,
                "evaluation_runtime_profile_id": runtime_profile_id,
                "evidence_available": False,
                "reason": "incomplete capture retained no evidence for this requested page",
                "scoring_policy": "no retained evidence receives no credit; keep every requested item",
            }
    target = next(
        (
            row
            for row in rows
            if isinstance(row, Mapping) and row.get("target_page") == page
        ),
        None,
    )
    if target is None:


        if not rows:
            return None
        raise _ProjectionError(
            "missing_navigation_attempt",
            "navigation evidence has no attempt for the requested page",
            details={"page": page},
        )
    if target.get("evidence_page_verified") is True:
        return None

    formal_identity = target.get("formal_media_page_identity")
    formal_identity = formal_identity if isinstance(formal_identity, Mapping) else {}
    observed_page = _identity_page_number(
        formal_identity.get("observed_page")
        or formal_identity.get("actual_page")
    )
    if formal_identity.get("matches") is False and observed_page != page:
        deck_info = _read_json(root, "deck_info.json")
        deck_sha256 = _valid_sha256(
            deck_info.get("deck_sha256"), field="deck_info.deck_sha256"
        )
        if _sha256_file(root / "deck.html") != deck_sha256:
            raise _ProjectionError(
                "deck_sha256_mismatch",
                "confirmed page access failure is not bound to the artifact deck",
            )
        return {
            "schema_version": "novapptbench_confirmed_page_unreachable_v1",
            "evidence_type": "confirmed_page_unreachable",
            "page": page,
            "deck_sha256": deck_sha256,
            "evaluation_runtime_profile_id": runtime_profile_id,
            "playwright_navigation": {
                "target_page": page,
                "observed_page": observed_page,
                "user_navigation_verified": bool(target.get("user_navigation_verified")),
                "evidence_page_verified": False,
                "identity_failure_phase": target.get("identity_failure_phase"),
            },
            "access_fact": (
                "standard browser navigation did not reach or retain the requested page"
            ),
        }

    indicators: list[list[int]] = []
    for value in (
        target.get("actual_ind"),
        (target.get("fallback_navigation") or {}).get("actual_ind")
        if isinstance(target.get("fallback_navigation"), Mapping)
        else None,
    ):
        if (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        ):
            indicators.append(list(value))
    confirmed_totals = sorted({indicator[1] for indicator in indicators})
    if not confirmed_totals or not all(total < page for total in confirmed_totals):
        return None

    deck_info = _read_json(root, "deck_info.json")
    deck_sha256 = _valid_sha256(deck_info.get("deck_sha256"), field="deck_info.deck_sha256")
    if _sha256_file(root / "deck.html") != deck_sha256:
        raise _ProjectionError(
            "deck_sha256_mismatch",
            "confirmed page absence is not bound to the artifact deck",
        )
    return {
        "schema_version": "novapptbench_confirmed_page_absence_v1",
        "evidence_type": "confirmed_page_absence",
        "page": page,
        "deck_sha256": deck_sha256,
        "evaluation_runtime_profile_id": runtime_profile_id,
        "playwright_navigation": {
            "target_page": page,
            "actual_indicators": indicators,
            "confirmed_total_pages": confirmed_totals,
            "user_navigation_verified": bool(target.get("user_navigation_verified")),
            "evidence_page_verified": False,
        },
        "absence_fact": "requested page exceeds every Playwright-confirmed deck total",
    }


def project_static_checklist_evidence(
    model_dir: str | Path,
    selection: Mapping[str, Any],
    *,
    runtime_profile_id: str,
) -> dict[str, Any]:

    page: Any = selection.get("page")
    selection_id = str(selection.get("selection_id") or selection.get("id") or "") or None
    try:
        root = _root(model_dir)
        page = _selection_page(selection)
        selection_id = _selection_id(selection)
        strategy = _selection_strategy(selection)
        if not strategy.startswith("content."):
            raise _ProjectionError("selection_role_mismatch", "SC requires a compiled static content strategy")
        profile_id = _runtime_profile_id(runtime_profile_id)
        absence = _confirmed_page_absence(root, page, profile_id)
        if absence is not None:
            return _scoreable_result(
                cell="SC",
                page=page,
                selection_id=selection_id,
                evidence=absence,
                media=[],
            )
        state_plan = selection.get("state_evidence_plan")
        plans = [state_plan] if isinstance(state_plan, Mapping) else []
        evidence, media = _state_complete_static_evidence(
            root,
            page=page,
            runtime_profile_id=profile_id,
            plans=plans,
        )
        return _scoreable_result(cell="SC", page=page, selection_id=selection_id, evidence=evidence, media=media)
    except _ProjectionError as exc:
        return _invalid_result(cell="SC", page=page, selection_id=selection_id, error=exc)


def project_static_rubric_evidence(
    model_dir: str | Path,
    page: int,
    *,
    runtime_profile_id: str,
    state_evidence_plans: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:

    page_value: Any = page
    try:
        root = _root(model_dir)
        page_value = _positive_page(page)
        profile_id = _runtime_profile_id(runtime_profile_id)
        absence = _confirmed_page_absence(root, page_value, profile_id)
        if absence is not None:
            return _scoreable_result(
                cell="SR",
                page=page_value,
                selection_id=None,
                evidence=absence,
                media=[],
            )
        evidence, media = _state_complete_static_evidence(
            root,
            page=page_value,
            runtime_profile_id=profile_id,
            plans=state_evidence_plans,
        )
        return _scoreable_result(cell="SR", page=page_value, selection_id=None, evidence=evidence, media=media)
    except _ProjectionError as exc:
        return _invalid_result(cell="SR", page=page_value, selection_id=None, error=exc)


def project_dynamic_checklist_evidence(
    model_dir: str | Path,
    selection: Mapping[str, Any],
    *,
    runtime_profile_id: str,
) -> dict[str, Any]:

    page: Any = selection.get("page")
    selection_id = str(selection.get("selection_id") or selection.get("id") or "") or None
    try:
        root = _root(model_dir)
        page = _selection_page(selection)
        selection_id = _selection_id(selection)
        strategy = _selection_strategy(selection)
        unit_contract = _selection_unit_contract(selection)
        profile_id = _runtime_profile_id(runtime_profile_id)
        absence = _confirmed_page_absence(root, page, profile_id)
        if absence is not None:
            return _scoreable_result(
                cell="DC",
                page=page,
                selection_id=selection_id,
                evidence={
                    **absence,
                    **_confirmed_absence_unit_closure(unit_contract, absence),
                },
                media=[],
                binding={
                    "strategy_id": strategy,
                    "episode_source": (
                        "degraded_page_no_evidence"
                        if absence.get("evidence_type") == "degraded_page_no_evidence"
                        else "confirmed_page_absence"
                    ),
                },
            )
        role, episode, source = _dc_episode(root, selection, page, strategy)
        episode = _normalize_fixed_slot_process_evidence(episode, unit_contract)
        if role == "interaction":
            episode = _episode_with_operation_metadata(episode)
            episode = _episode_with_resolved_page_drift_precondition(episode)
        unit_closure = _episode_unit_closure(episode, unit_contract)
        if (
            role == "interaction"
            and episode.get("page_drift_classification")
            == "model_caused_pre_action_drift_scoreable_negative"
            and isinstance(episode.get("unit_evidence"), Mapping)
        ):
            episode = _json_clone(episode, field="episode")
            episode["unit_evidence"].update(unit_closure)
        if role == "interaction":
            try:
                _reject_unresolved_interaction_locator(episode, unit_closure)
            except _ProjectionError as exc:


                if exc.code not in _DOWNGRADABLE_INTERACTION_CODES:
                    raise
                episode = dict(episode)
                episode["__downgrade_pending__"] = {
                    "code": exc.code,
                    "message": str(exc),
                    "details": dict(exc.details or {}),
                }
        downgrade_pending = (
            episode.get("__downgrade_pending__")
            if isinstance(episode, Mapping)
            else None
        )
        if isinstance(downgrade_pending, Mapping):


            downgraded = _downgraded_interaction_evidence(
                root,
                episode,
                page=page,
                reason_code=str(downgrade_pending.get("code") or ""),
                reason_message=str(downgrade_pending.get("message") or ""),
            )
            if downgraded is not None:
                evidence, media = downgraded
                evidence.update(unit_closure)
                binding = {
                    "strategy_id": strategy,
                    "episode_source": "downgraded_interaction_full_page_video",
                    "episode_id": evidence.get("episode_id"),
                }
                return _scoreable_result(
                    cell="DC",
                    page=page,
                    selection_id=selection_id,
                    evidence=evidence,
                    media=media,
                    binding=binding,
                )
            raise _ProjectionError(
                str(downgrade_pending.get("code") or "interaction_media_needs_recollect"),
                str(downgrade_pending.get("message") or "interaction evidence incomplete"),
                field=f"probes/interaction_trace.json#pages/{page}/judge_temporal_video",
                details=dict(downgrade_pending.get("details") or {}),
            )
        evidence, media = _temporal_evidence(
            root,
            episode=episode,
            role=role,
            page=page,
            runtime_profile_id=profile_id,
            expected_deck_sha256=_canonical_deck_sha(root, page),
        )
        evidence.update(unit_closure)
        state_plan = _selection_state_plan(
            root,
            page=page,
            selection=selection,
        )
        if state_plan is not None:
            if strategy == "process.auto_staged_sequence":
                evidence["state_evidence"] = {
                    "schema_version": "novapptbench_dynamic_state_evidence_projection_v1",
                    "contract_id": str(
                        state_plan.get("group_id")
                        or selection.get("origin_contract_id")
                        or selection_id
                    ),
                    "states": [
                        {
                            "state_id": str(row.get("state_id") or ""),
                            "role": str(row.get("role") or ""),
                            "unit_id": row.get("unit_id"),
                            "operation_id": row.get("operation_id"),
                            "label": str(row.get("label") or ""),
                            "status": "judge_from_temporal_process_video",
                        }
                        for row in state_plan.get("states") or []
                        if isinstance(row, Mapping)
                    ],
                    "media_source": "query_aligned_compact_temporal_process_video",
                    "missing_state_policy": (
                        "judge_from_process_video_without_mechanical_stage_frames"
                    ),
                }
            else:
                evidence["state_evidence"] = _dynamic_state_evidence(
                    root,
                    page=page,
                    plan=state_plan,
                    media=media,
                )
                _bind_judge_required_unit_states(evidence)
        binding = {
            "strategy_id": strategy,
            "episode_source": source,
            "episode_id": evidence.get("episode_id"),
        }
        if episode.get("lifecycle_id"):
            binding["lifecycle_id"] = episode.get("lifecycle_id")
        return _scoreable_result(
            cell="DC",
            page=page,
            selection_id=selection_id,
            evidence=evidence,
            media=media,
            binding=binding,
        )
    except _ProjectionError as exc:


        salvageable = exc.code in _DOWNGRADABLE_INTERACTION_CODES or (
            exc.code == "missing_page_evidence"
            and _probe_navigation_collapsed(model_dir)
        )
        if salvageable:
            salvaged = _salvage_interaction_downgrade(
                model_dir, selection, page=page, exc=exc
            )
            if salvaged is not None:
                return salvaged
        return _invalid_result(cell="DC", page=page, selection_id=selection_id, error=exc)


def project_dynamic_rubric_evidence(
    model_dir: str | Path,
    page: int,
    *,
    runtime_profile_id: str,
) -> dict[str, Any]:

    page_value: Any = page
    try:
        root = _root(model_dir)
        page_value = _positive_page(page)
        profile_id = _runtime_profile_id(runtime_profile_id)
        absence = _confirmed_page_absence(root, page_value, profile_id)
        if absence is not None:
            return _scoreable_result(
                cell="DR",
                page=page_value,
                selection_id=None,
                evidence=absence,
                media=[],
            )
        entry = _page_trace(root, "probes/entry_reveal_trace.json", page_value)
        deck_sha256 = _valid_sha256(entry.get("deck_sha256"), field="entry.deck_sha256")
        entry_video = entry.get("temporal_video")
        if (
            entry.get("evidence_page_verified") is True
            and isinstance(entry_video, Mapping)
            and entry_video.get("available") is True
        ):
            evidence, media = _temporal_evidence(
                root,
                episode=entry,
                role="entry",
                page=page_value,
                runtime_profile_id=profile_id,
                expected_deck_sha256=deck_sha256,
            )
        else:
            continuous, video, _frame = _requested_page_surface_fallback(root, page_value)
            continuous_sha256 = _valid_sha256(
                continuous.get("deck_sha256"), field="continuous.deck_sha256"
            )
            if continuous_sha256 != deck_sha256:
                raise _ProjectionError(
                    "deck_sha256_mismatch",
                    "entry fallback surface and entry trace have different deck SHA-256 values",
                )
            video_ref = _media_ref(
                root,
                video.get("file"),
                field="continuous.temporal_video.file",
                kind="video",
            )
            media = [video_ref]
            projected_keyframes = []
            for index, row in enumerate(
                child
                for child in video.get("keyframes") or []
                if isinstance(child, Mapping) and child.get("file")
            ):
                ref = _media_ref(
                    root,
                    row.get("file"),
                    field=f"continuous.temporal_video.keyframes[{index}].file",
                    kind="image",
                )
                projected_keyframes.append(
                    {
                        **_keyframe_projection(row),
                        "attachment_label": _append_unique_media(media, ref),
                        "sha256": ref["sha256"],
                    }
                )
            video_projection = _video_projection(video)
            video_projection.pop("file", None)
            video_projection["sha256"] = video_ref["sha256"]
            video_projection["attachment_label"] = "video-1"
            evidence = {
                "schema_version": "novapptbench_entry_surface_fallback_v1",
                "evidence_type": "requested_page_full_surface_fallback",
                "role": "entry",
                "page": page_value,
                "deck_sha256": deck_sha256,
                "evaluation_runtime_profile_id": profile_id,
                "semantic_attribution": "judge_required",
                "capture_diagnostic": (
                    "the entry navigation missed the requested page; this is the later "
                    "full-page browser observation of the requested page, so only directly "
                    "visible entry behavior may receive credit"
                ),
                "temporal_video": video_projection,
                "keyframes": projected_keyframes,
            }
        return _scoreable_result(cell="DR", page=page_value, selection_id=None, evidence=evidence, media=media)
    except _ProjectionError as exc:
        return _invalid_result(cell="DR", page=page_value, selection_id=None, error=exc)


__all__ = [
    "EVALUATOR_INVALID",
    "PROJECTION_SCHEMA_VERSION",
    "SCOREABLE",
    "project_dynamic_checklist_evidence",
    "project_dynamic_rubric_evidence",
    "project_static_checklist_evidence",
    "project_static_rubric_evidence",
]
