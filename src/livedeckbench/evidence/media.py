from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from livedeckbench.evidence.temporal_process import MAX_TIMEOUT_MS

STATIC_EVIDENCE_SCHEMA_VERSION = "novapptbench_static_evidence_v1"
TEMPORAL_EVIDENCE_SCHEMA_VERSION = (
    "novapptbench_temporal_evidence_v23_objective_state_complete_media"
)
TEMPORAL_MEDIA_POLICY_VERSION = (
    "temporal_media_1280x720_6fps_h264_v23_target_page_browser_clock"
)
SLIDER_ACTOR_POLICY_VERSION = "distance_bounded_pointer_path_v23_release_audited"
VIEWPORT = {"width": 1280, "height": 720}
VIDEO_FPS = 6
VIDEO_CODEC = "h264/yuv420p"
TRANSIENT_ROI_FPS = 12
TRANSIENT_MAX_DECLARED_MS = 350
TRANSIENT_MAX_DURATION_S = 2.0
TIMELINE_CLOCK = "monotonic_relative_milliseconds"
ENTRY_KEYFRAME_TIMES_S = (0.0, 1.0, 2.0, 3.0, 4.0)
CHECKPOINT_ROLES = ("before", "mid", "after", "settled")

EPISODE_WINDOWS = {
    "entry": {"baseline_s": 0.0, "duration_s": 4.0, "maximum_s": 4.0},
    "sustained": {"baseline_s": 0.0, "duration_s": 3.0, "maximum_s": 12.0},
    "auto_process": {"baseline_s": 0.0, "duration_s": 24.0, "maximum_s": 24.0},
    "process": {"baseline_s": 0.0, "duration_s": 24.0, "maximum_s": 24.0},
    "interaction": {
        "baseline_s": 0.5,
        "feedback_s": 1.0,
        "duration_policy": "complete_episode",
        "maximum_s": None,
    },
}


def timeline_with_milliseconds(
    events: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:


    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(events):
        event = dict(raw)
        milliseconds = event.get("t_rel_ms")
        seconds = event.get("t_rel_s")
        if isinstance(milliseconds, bool) or isinstance(seconds, bool):
            raise ValueError(f"temporal timeline event {index} has an invalid timestamp")
        if not isinstance(milliseconds, (int, float)):
            if not isinstance(seconds, (int, float)):
                raise ValueError(f"temporal timeline event {index} requires t_rel_ms or t_rel_s")
            milliseconds = round(float(seconds) * 1000.0, 3)
        milliseconds = round(float(milliseconds), 3)
        if milliseconds < 0:
            raise ValueError("temporal timeline timestamps must be non-negative")
        event["t_rel_ms"] = milliseconds
        event["t_rel_s"] = round(milliseconds / 1000.0, 4)
        normalized.append(event)
    normalized.sort(key=lambda row: float(row["t_rel_ms"]))
    return normalized


def _checkpoint_role_times(
    role: str,
    timeline: Sequence[Mapping[str, Any]],
    *,
    duration_s: float,
) -> dict[str, float]:
    if role == "entry":
        return {"before": 0.0, "mid": 2.0, "after": 3.0, "settled": 4.0}
    if role == "sustained":
        end = max(0.0, float(duration_s))
        return {
            "before": 0.0,
            "mid": round(end * 0.5, 4),
            "after": round(end * 0.75, 4),
            "settled": round(end, 4),
        }

    events = timeline_with_milliseconds(timeline)
    by_phase: dict[str, list[float]] = {}
    for event in events:
        by_phase.setdefault(str(event.get("phase") or ""), []).append(
            float(event["t_rel_ms"]) / 1000.0
        )

    def first(phases: Sequence[str], fallback: float) -> float:
        values = [value for phase in phases for value in by_phase.get(phase, [])]
        return min(values) if values else fallback

    def last(phases: Sequence[str], fallback: float) -> float:
        values = [value for phase in phases for value in by_phase.get(phase, [])]
        return max(values) if values else fallback

    end = max(0.0, float(duration_s))
    before = first(("baseline", "target_resolution", "activation"), 0.0)
    mid = first(
        (
            "checkpoint_during_drag",
            "pointerdown",
            "trusted_event",
            "motion_sample",
            "checkpoint",
            "action_start",
        ),
        min(end, before + max(0.0, end - before) / 2.0),
    )
    after = first(
        ("pointerup", "post_release", "action_end", "feedback_observation"),
        min(end, max(mid, end * 0.75)),
    )
    settled = last(
        ("settled_state", "episode_end", "feedback_observation"),
        end,
    )
    return {
        "before": round(min(end, before), 4),
        "mid": round(min(end, max(before, mid)), 4),
        "after": round(min(end, max(mid, after)), 4),
        "settled": round(min(end, max(after, settled)), 4),
    }


def annotate_checkpoint_keyframes(
    role: str,
    keyframes: Sequence[Mapping[str, Any]],
    timeline: Sequence[Mapping[str, Any]],
    *,
    duration_s: float,
) -> list[dict[str, Any]]:


    rows = [dict(row) for row in keyframes]
    if not rows:
        return rows
    role_times = _checkpoint_role_times(role, timeline, duration_s=duration_s)
    assignments: dict[int, list[str]] = {}
    for checkpoint_role, target in role_times.items():
        nearest = min(
            range(len(rows)),
            key=lambda index: abs(
                float(
                    rows[index].get("requested_time_s")
                    if rows[index].get("requested_time_s") is not None
                    else rows[index].get("source_time_s")
                    or 0.0
                )
                - target
            ),
        )
        assignments.setdefault(nearest, []).append(checkpoint_role)
    for index, row in enumerate(rows):
        row["checkpoint_roles"] = assignments.get(index, [])
    return rows


def validate_unit_evidence_closure(closure: Mapping[str, Any]) -> None:


    quantifier = str(closure.get("unit_quantifier") or "")
    if quantifier not in {"all", "any", "at_least"}:
        raise ValueError("unit evidence closure requires all/any/at_least quantifier")
    declared = [str(value) for value in closure.get("declared_unit_ids") or []]
    if not declared or any(not value for value in declared) or len(declared) != len(set(declared)):
        raise ValueError("unit evidence closure requires unique declared unit IDs")
    minimum = int(closure.get("minimum_successes") or (1 if quantifier != "all" else len(declared)))
    if minimum < 1 or minimum > len(declared):
        raise ValueError("unit evidence closure has an invalid minimum_successes")
    if quantifier == "all" and minimum != len(declared):
        raise ValueError("all-unit evidence closure must require every declared unit")
    if quantifier == "any" and minimum != 1:
        raise ValueError("any-unit evidence closure must require exactly one unit")

    names = ("attempted_unit_ids", "accepted_unit_ids", "failed_unit_ids", "missing_unit_ids")
    values: dict[str, list[str]] = {}
    declared_set = set(declared)
    for name in names:
        rows = [str(value) for value in closure.get(name) or []]
        if len(rows) != len(set(rows)) or not set(rows).issubset(declared_set):
            raise ValueError(f"unit evidence closure has invalid {name}")
        values[name] = rows
    accepted = set(values["accepted_unit_ids"])
    failed = set(values["failed_unit_ids"])
    missing = set(values["missing_unit_ids"])
    attempted = set(values["attempted_unit_ids"])
    if not accepted.issubset(attempted):
        raise ValueError("accepted units must have a real attempted-unit record")
    if accepted & failed or accepted & missing or failed & missing:
        raise ValueError("unit evidence closure outcome sets must be disjoint")
    if accepted | failed | missing != declared_set:
        raise ValueError("unit evidence closure must classify every declared unit")

    per_unit = closure.get("per_unit_evidence")
    if not isinstance(per_unit, Sequence) or isinstance(per_unit, (str, bytes)):
        raise ValueError("unit evidence closure requires per_unit_evidence")
    rows_by_id: dict[str, Mapping[str, Any]] = {}
    physical_targets: dict[str, dict[str, Any]] = {}
    for raw in per_unit:
        if not isinstance(raw, Mapping):
            raise ValueError("per-unit evidence rows must be objects")
        unit_id = str(raw.get("unit_id") or "")
        if unit_id not in declared_set or unit_id in rows_by_id:
            raise ValueError("per-unit evidence must map one row to each declared unit")
        rows_by_id[unit_id] = raw
        state = str(raw.get("evidence_state") or "")
        expected_state = (
            "scoreable"
            if unit_id in accepted
            else "scoreable_negative"
            if unit_id in failed
            else "evaluator_invalid"
        )
        if state != expected_state:
            raise ValueError("per-unit evidence state disagrees with closure outcome")
        if str(raw.get("unit_kind") or "target") == "target" and state != "evaluator_invalid":
            physical_id = str(raw.get("physical_target_id") or "")
            if physical_id:
                existing = physical_targets.get(physical_id)
                trigger = str(raw.get("trigger") or "").strip().lower()
                source_policy = str(
                    raw.get("physical_source_policy") or ""
                ).strip()
                strategy_id = str(raw.get("operation_strategy_id") or "").strip()
                operation_identity = str(
                    raw.get("operation_identity") or ""
                ).strip()
                episode_ids = {
                    str(value)
                    for value in raw.get("episode_ids") or []
                    if str(value).strip()
                }
                time_range = raw.get("time_range_ms")
                valid_time_range = (
                    isinstance(time_range, Sequence)
                    and not isinstance(time_range, (str, bytes))
                    and len(time_range) == 2
                    and all(isinstance(value, (int, float)) for value in time_range)
                    and float(time_range[0]) <= float(time_range[1])
                )
                if existing:
                    existing_range = existing["time_range_ms"]


                    existing["episode_ids"].update(episode_ids)
                    if operation_identity:
                        existing["operation_identities"].add(operation_identity)
                    if valid_time_range:
                        if existing_range is None:
                            existing["time_range_ms"] = list(time_range)
                        else:
                            existing["time_range_ms"] = [
                                min(float(existing_range[0]), float(time_range[0])),
                                max(float(existing_range[1]), float(time_range[1])),
                            ]
                else:
                    physical_targets[physical_id] = {
                        "first_unit_id": unit_id,
                        "trigger": trigger,
                        "shared_surface_checkpoint": raw.get("shared_surface_checkpoint") is True,
                        "episode_ids": episode_ids,
                        "source_policy": source_policy,
                        "strategy_id": strategy_id,
                        "operation_identities": {operation_identity} if operation_identity else set(),
                        "time_range_ms": list(time_range) if valid_time_range else None,
                    }
    if set(rows_by_id) != declared_set:
        raise ValueError("per-unit evidence is incomplete")

    per_channel = closure.get("per_response_channel_outcomes")
    if isinstance(per_channel, Mapping):
        channel_rows = list(per_channel.values())
    elif isinstance(per_channel, Sequence) and not isinstance(per_channel, (str, bytes)):
        channel_rows = list(per_channel)
    else:
        raise ValueError("unit evidence closure requires per_response_channel_outcomes")
    channel_unit_ids: list[str] = []
    for raw in channel_rows:
        if not isinstance(raw, Mapping):
            raise ValueError("per-response-channel outcome rows must be objects")
        unit_id = str(raw.get("unit_id") or "")
        if unit_id not in declared_set or unit_id in channel_unit_ids:
            raise ValueError("response-channel outcomes must map one row to each declared unit")
        channels = raw.get("channels")
        if not isinstance(channels, Sequence) or isinstance(channels, (str, bytes)):
            raise ValueError("per-response-channel outcome rows require a channels list")
        channel_unit_ids.append(unit_id)
    if set(channel_unit_ids) != declared_set:
        raise ValueError("per-response-channel outcomes are incomplete")

    threshold_reached = len(accepted) >= minimum
    all_units_resolved = not missing
    expected_complete = threshold_reached or all_units_resolved
    if closure.get("collection_complete") is not expected_complete:
        raise ValueError("unit evidence closure has inconsistent collection_complete")
    evidence_state = str(closure.get("evidence_state") or "")
    if expected_complete and evidence_state == "evaluator_invalid":
        raise ValueError("complete unit evidence cannot be evaluator-invalid")
    if not expected_complete and evidence_state != "evaluator_invalid":
        raise ValueError("incomplete unit evidence must be evaluator-invalid")


def validate_transient_roi_evidence(transient: Mapping[str, Any]) -> None:
    if not str(transient.get("unit_id") or "").strip():
        raise ValueError("transient ROI requires a declared unit_id")
    declared_ms = transient.get("declared_duration_ms")
    if (
        isinstance(declared_ms, bool)
        or not isinstance(declared_ms, (int, float))
        or not 0 < float(declared_ms) < TRANSIENT_MAX_DECLARED_MS
    ):
        raise ValueError("transient ROI requires a declared duration below 350 ms")
    if not str(transient.get("explanation") or "").strip():
        raise ValueError("transient ROI requires an explanation")
    video = transient.get("temporal_video")
    if not isinstance(video, Mapping) or video.get("available") is not True:
        raise ValueError("transient ROI requires an available video")
    if int(video.get("fps") or 0) != TRANSIENT_ROI_FPS:
        raise ValueError("transient ROI video must be 12 FPS")
    if str(video.get("codec") or "").lower() != VIDEO_CODEC:
        raise ValueError("transient ROI video must use H.264/yuv420p")
    duration = float(video.get("duration_s") or video.get("duration") or 0.0)
    if duration <= 0 or duration > TRANSIENT_MAX_DURATION_S + 0.05:
        raise ValueError("transient ROI video must be at most 2 seconds")
    roi = transient.get("roi")
    if (
        not isinstance(roi, Sequence)
        or isinstance(roi, (str, bytes))
        or len(roi) != 4
        or any(float(value) < 0 for value in roi)
    ):
        raise ValueError("transient ROI video requires a valid ROI")


def slider_pointer_steps(distance_px: float) -> dict[str, Any]:

    distance = max(0.0, float(distance_px))
    steps = max(6, min(32, int(math.ceil(distance / 12.0)))) if distance else 0
    return {
        "policy_version": SLIDER_ACTOR_POLICY_VERSION,
        "distance_px": round(distance, 2),
        "pixels_per_step_target": 12.0,
        "minimum_steps": 6,
        "maximum_steps": 32,
        "actual_steps": steps,
    }


def compact_keyframe_times(duration_s: float, *, count: int = 5) -> list[float]:
    duration = max(0.0, float(duration_s))
    count = max(3, min(5, int(count)))
    if duration <= 0:
        return [0.0] * count
    return [round(duration * index / (count - 1), 3) for index in range(count)]


def bounded_timeline_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    duration_s: float,
    tolerance_s: float = 0.35,
) -> list[dict[str, Any]]:


    duration = max(0.0, float(duration_s))
    tolerance = max(0.0, float(tolerance_s))
    cutoff = duration + tolerance
    return [
        dict(sample)
        for sample in samples
        if isinstance(sample.get("sample_elapsed_s"), (int, float))
        and 0.0 <= float(sample["sample_elapsed_s"]) <= cutoff
    ]


def static_evidence_payload(summary: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": STATIC_EVIDENCE_SCHEMA_VERSION,
        "evidence_type": "static_evidence",
        "viewport": dict(VIEWPORT),
        "settled_capture_time_s": 4.0,
        "summary": dict(summary),
        "media_contract": {
            "settled_images": 1,
            "temporal_video": 0,
            "other_page_media": 0,
        },
    }


def temporal_evidence_payload(
    *,
    role: str,
    episode: Mapping[str, Any],
    timeline: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    window = EPISODE_WINDOWS.get(role)
    if window is None:
        raise ValueError(f"unsupported temporal evidence role: {role}")
    video = dict(episode.get("temporal_video") or {})
    keyframes = list(video.get("keyframes") or [])
    normalized_timeline = timeline_with_milliseconds(timeline)
    video_duration = float(video.get("duration_s") or video.get("duration") or 0.0)
    annotated_keyframes = annotate_checkpoint_keyframes(
        role,
        keyframes[:5],
        normalized_timeline,
        duration_s=video_duration,
    )
    strategy_id = str(episode.get("strategy_id") or "")
    process_contract_type = {
        "process.auto_staged_sequence": "auto_staged",
        "animation.process_path_progression": "process_path",
        "process.manual_step_sequence": "manual_step",
    }.get(strategy_id)
    process_timeline = episode.get("process_timeline")
    window_payload = dict(window)
    if role == "sustained" and video_duration > 0:
        window_payload["duration_s"] = round(video_duration, 3)
    if role == "auto_process" and isinstance(process_timeline, Mapping):
        timeout_ms = process_timeline.get("timeout_ms")
        if isinstance(timeout_ms, (int, float)) and not isinstance(timeout_ms, bool):
            window_payload["duration_s"] = round(float(timeout_ms) / 1000.0, 3)
    collection = episode.get("unit_evidence") or episode.get("collection")
    payload = {
        "schema_version": TEMPORAL_EVIDENCE_SCHEMA_VERSION,
        "evidence_type": "temporal_evidence",
        "role": role,
        "strategy_id": strategy_id or None,
        "process_contract_type": process_contract_type,
        "media_policy_version": TEMPORAL_MEDIA_POLICY_VERSION,
        "episode_id": episode.get("episode_id"),
        "deck_sha256": episode.get("deck_sha256"),
        "time_origin": video.get("origin") or episode.get("time_origin"),
        "timeline_origin": (episode.get("action_timeline") or {}).get("origin")
        if isinstance(episode.get("action_timeline"), Mapping)
        else episode.get("time_origin"),
        "page": episode.get("page"),
        "declared_action": episode.get("declared_action"),
        "trigger_observation": (
            dict(episode.get("trigger_observation") or {})
            if isinstance(episode.get("trigger_observation"), Mapping)
            else None
        ),
        "window": window_payload,
        "temporal_video": {
            **{key: value for key, value in video.items() if key != "keyframes"},
            "complete_episode": bool(
                video_duration > 0
                and normalized_timeline
                and float(normalized_timeline[-1]["t_rel_s"]) <= video_duration + 0.35
            ),
        },
        "keyframes": annotated_keyframes,
        "timeline_clock": TIMELINE_CLOCK,
        "timeline": normalized_timeline,
        "process_timeline": (
            dict(process_timeline) if isinstance(process_timeline, Mapping) else None
        ),
        "process_facts": (
            dict(episode.get("process_facts") or {})
            if isinstance(episode.get("process_facts"), Mapping)
            else None
        ),
        "roi": dict(episode.get("roi") or {}),
        "content_settle": (
            dict(episode.get("content_settle") or {})
            if isinstance(episode.get("content_settle"), Mapping)
            else None
        ),
        "unit_evidence": dict(collection) if isinstance(collection, Mapping) else None,
        "transient_roi": (
            dict(episode.get("transient_roi") or {})
            if isinstance(episode.get("transient_roi"), Mapping)
            else None
        ),
    }
    return payload


def _validate_auto_process_summary(
    summary: Mapping[str, Any],
    *,
    staged_target_ids: Sequence[str],
    expected_stages: Sequence[Sequence[str]],
) -> None:
    state = summary.get("evidence_state")
    evaluator_reasons = summary.get("evaluator_invalid_reasons")
    negative_reasons = summary.get("scoreable_negative_reasons")
    if state not in {"scoreable", "scoreable_negative"} or summary.get("evidence_valid") is not True:
        raise ValueError("auto-staged process run is evaluator-invalid")
    if not isinstance(evaluator_reasons, Sequence) or isinstance(
        evaluator_reasons, (str, bytes)
    ) or evaluator_reasons:
        raise ValueError("auto-staged process run contains evaluator-invalid reasons")
    if not isinstance(negative_reasons, Sequence) or isinstance(
        negative_reasons, (str, bytes)
    ):
        raise ValueError("auto-staged process run lacks scoreable-negative reasons")
    if (state == "scoreable" and negative_reasons) or (
        state == "scoreable_negative" and not negative_reasons
    ):
        raise ValueError("auto-staged process run has inconsistent evidence state")

    node_coverage = summary.get("node_coverage")
    path_coverage = summary.get("path_coverage")
    if not isinstance(node_coverage, Mapping) or not isinstance(
        node_coverage.get("complete"), bool
    ):
        raise ValueError("auto-staged process run lacks explicit node coverage")
    expected_ids = node_coverage.get("expected_ids")
    observed_ids = node_coverage.get("observed_ids")
    if (
        not isinstance(expected_ids, Sequence)
        or isinstance(expected_ids, (str, bytes))
        or [str(target_id) for target_id in expected_ids] != list(staged_target_ids)
        or not isinstance(observed_ids, Sequence)
        or isinstance(observed_ids, (str, bytes))
        or not set(str(target_id) for target_id in observed_ids).issubset(staged_target_ids)
    ):
        raise ValueError("auto-staged process run has inconsistent node coverage")
    if not isinstance(path_coverage, Mapping) or not isinstance(
        path_coverage.get("complete"), bool
    ):
        raise ValueError("auto-staged process run lacks explicit path coverage")
    path_stages = path_coverage.get("expected_stages")
    if (
        not isinstance(path_stages, Sequence)
        or isinstance(path_stages, (str, bytes))
        or [list(stage) for stage in path_stages] != [list(stage) for stage in expected_stages]
    ):
        raise ValueError("auto-staged process run has inconsistent path coverage")
    for field in (
        "minimum_distinct_states_met",
        "order_valid",
        "terminal_reached",
        "terminal_stable",
        "objective_facts_complete",
    ):
        if not isinstance(summary.get(field), bool):
            raise ValueError(f"auto-staged process run lacks explicit {field}")
    if not isinstance(summary.get("stage_activation_samples"), Sequence) or isinstance(
        summary.get("stage_activation_samples"), (str, bytes)
    ):
        raise ValueError("auto-staged process run lacks stage activation facts")
    if not isinstance(summary.get("bundled_stage_groups"), Sequence) or isinstance(
        summary.get("bundled_stage_groups"), (str, bytes)
    ):
        raise ValueError("auto-staged process run lacks stage bundling facts")
    if state == "scoreable" and not all(
        (
            node_coverage["complete"],
            path_coverage["complete"],
            summary["minimum_distinct_states_met"],
            summary["order_valid"],
            summary["terminal_reached"],
            summary["terminal_stable"],
            summary["objective_facts_complete"],
            not summary["bundled_stage_groups"],
        )
    ):
        raise ValueError("auto-staged process scoreable state contradicts its objective facts")


def _validate_auto_process_timeline(payload: Mapping[str, Any]) -> None:
    process = payload.get("process_timeline")
    if not isinstance(process, Mapping):
        raise ValueError("auto-staged process evidence requires a process_timeline")
    if process.get("schema_version") != "dynamic_eval_temporal_process_timeline_v2":
        raise ValueError("auto-staged process evidence has an unexpected process_timeline schema")
    if process.get("time_origin") != payload.get("time_origin"):
        raise ValueError("process timeline and video must share the same time origin")
    if process.get("strategy_id") != "process.auto_staged_sequence":
        raise ValueError("auto-staged process timeline has an inconsistent strategy")
    if int(process.get("sample_interval_ms") or 0) != 50:
        raise ValueError("auto-staged process evidence requires a 50 ms dense timeline")
    timeout_ms = int(process.get("timeout_ms") or 0)
    if timeout_ms <= 0 or timeout_ms > MAX_TIMEOUT_MS:
        raise ValueError(
            "auto-staged process timeout must be positive and at most "
            f"{MAX_TIMEOUT_MS} ms"
        )
    if process.get("primary_query_owned") is not True:
        raise ValueError("auto-staged process timeline must identify the query-owned primary run")
    if process.get("secondary_diagnostic_only") is not True:
        raise ValueError("auto-staged process timeline must identify the diagnostic re-entry run")
    if process.get("primary_run_index") != 0 or process.get("secondary_run_index") != 1:
        raise ValueError("auto-staged process timeline has inconsistent run indexes")
    if process.get("media_alignment") != "primary_run_only":
        raise ValueError("auto-staged process video must align only to the primary run")
    if process.get("evidence_state") not in {"scoreable", "scoreable_negative"}:
        raise ValueError("auto-staged process collector marked the evidence evaluator-invalid")
    process_unit_evidence = process.get("unit_evidence")
    if not isinstance(process_unit_evidence, Mapping):
        raise ValueError("auto-staged process timeline requires declared-unit closure")
    validate_unit_evidence_closure(process_unit_evidence)
    if dict(payload.get("unit_evidence") or {}) != dict(process_unit_evidence):
        raise ValueError("auto-staged process payload and timeline unit closure disagree")
    contract = process.get("contract")
    stages = contract.get("stages") if isinstance(contract, Mapping) else None
    if not isinstance(stages, Sequence) or isinstance(stages, (str, bytes)) or len(stages) < 2:
        raise ValueError("auto-staged process evidence requires at least two typed stages")
    stage_ids: list[str] = []
    staged_target_ids: list[str] = []
    observed_ordinals: list[int] = []
    for stage in stages:
        if not isinstance(stage, Mapping):
            raise ValueError("auto-staged process evidence has an invalid typed stage contract")
        stage_id = str(stage.get("stage_id") or "").strip()
        label = str(stage.get("semantic_label") or "").strip()
        targets = stage.get("target_ids")
        if not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)):
            raise ValueError("auto-staged process evidence has an invalid typed stage contract")
        target_ids = [str(target_id).strip() for target_id in targets]
        if (
            not stage_id
            or not label
            or not target_ids
            or any(not target_id for target_id in target_ids)
            or len(target_ids) != len(set(target_ids))
        ):
            raise ValueError("auto-staged process evidence has an invalid typed stage contract")
        stage_ids.append(stage_id)
        staged_target_ids.extend(target_ids)
        observed_ordinals.append(int(stage.get("ordinal") or 0))
    if (
        observed_ordinals != list(range(1, len(stages) + 1))
        or len(stage_ids) != len(set(stage_ids))
        or len(staged_target_ids) != len(set(staged_target_ids))
    ):
        raise ValueError("auto-staged process evidence has an invalid typed stage contract")
    terminal_targets = contract.get("terminal_targets") if isinstance(contract, Mapping) else None
    if (
        not isinstance(terminal_targets, Sequence)
        or isinstance(terminal_targets, (str, bytes))
        or not terminal_targets
        or not set(str(target_id) for target_id in terminal_targets).issubset(staged_target_ids)
    ):
        raise ValueError("auto-staged process evidence has invalid terminal target bindings")
    expected_stages = [
        [str(target_id) for target_id in stage.get("target_ids") or []]
        for stage in stages
        if isinstance(stage, Mapping)
    ]
    fixed_slot_judging = (
        process.get("sampling_diagnostics") == ["insufficient_dense_timeline"]
        and process.get("fixed_slot_unit_ids") == stage_ids
    )

    runs = process.get("runs")
    if not isinstance(runs, Sequence) or isinstance(runs, (str, bytes)) or len(runs) != 2:
        raise ValueError("auto-staged process evidence requires primary and re-entry runs")
    if [run.get("run_index") for run in runs if isinstance(run, Mapping)] != [0, 1]:
        raise ValueError("auto-staged process runs must be primary=0 and re-entry=1")
    if [run.get("role") for run in runs if isinstance(run, Mapping)] != [
        "primary",
        "reentry_secondary",
    ]:
        raise ValueError("auto-staged process runs have invalid ownership roles")
    for run in runs:
        if not isinstance(run, Mapping):
            raise ValueError("auto-staged process run must be an object")
        preparation = run.get("pre_entry_preparation")
        baseline = run.get("pre_entry_baseline")
        activation = run.get("activation")
        summary = run.get("summary")
        samples = run.get("dense_samples")
        run_origin = run.get("run_origin_t_rel_s")
        if (
            not isinstance(preparation, Mapping)
            or preparation.get("performed") is not True
            or preparation.get("verified") is not True
            or preparation.get("page_reload_performed") is not True
            or preparation.get("error_present") is not False
            or str(preparation.get("mode") or "") != "fresh_reload_to_adjacent_page"
            or not isinstance(preparation.get("target_page"), int)
            or not isinstance(preparation.get("departure_page"), int)
            or int(preparation["target_page"]) < 1
            or int(preparation["departure_page"]) < 1
            or int(preparation["target_page"]) != int(payload.get("page") or 0)
            or preparation.get("target_page") == preparation.get("departure_page")
            or not str(preparation.get("departure_page_identity") or "")
        ):
            raise ValueError("auto-staged process run lacks a verified pre-entry preparation")
        if not isinstance(baseline, Mapping) or baseline.get("captured") is not True:
            raise ValueError("auto-staged process run is missing its pre-entry baseline")
        if (
            str(run.get("time_origin") or "") != str(payload.get("time_origin") or "")
            or not isinstance(run_origin, (int, float))
            or float(run_origin) < 0
            or not str(baseline.get("state_signature") or "")
            or not str(baseline.get("page_identity") or "")
            or baseline.get("page_identity_reliable") is not True
            or baseline.get("page_identity") != preparation.get("departure_page_identity")
            or not isinstance(baseline.get("t_rel_s"), (int, float))
            or float(baseline["t_rel_s"]) < float(run_origin)
        ):
            raise ValueError("auto-staged process run has an invalid baseline origin")
        if (
            not isinstance(activation, Mapping)
            or activation.get("completed") is not True
            or activation.get("error_present") is not False
            or not isinstance(activation.get("t_rel_s"), (int, float))
            or float(activation["t_rel_s"]) < float(baseline["t_rel_s"])
        ):
            raise ValueError("auto-staged process run activation is incomplete")
        if (
            not isinstance(samples, Sequence)
            or isinstance(samples, (str, bytes))
            or len(samples) < 2
            or len(samples) > math.ceil(timeout_ms / 50) + 2
        ):
            raise ValueError("auto-staged process run has an invalid dense sample count")
        sample_times = [
            float(sample.get("t_rel_s"))
            for sample in samples
            if isinstance(sample, Mapping) and sample.get("t_rel_s") is not None
        ]
        if len(sample_times) != len(samples) or sample_times != sorted(sample_times):
            raise ValueError("auto-staged process dense samples must have monotonic timestamps")
        if sample_times[0] < float(activation["t_rel_s"]):
            raise ValueError("auto-staged process samples precede activation")
        if [sample.get("sample_index") for sample in samples if isinstance(sample, Mapping)] != list(
            range(len(samples))
        ):
            raise ValueError("auto-staged process dense sample indexes must be contiguous")
        if any(
            not isinstance(sample, Mapping)
            or not str(sample.get("state_signature") or "")
            or not str(sample.get("page_identity") or "")
            or sample.get("page_identity_reliable") is not True
            or int(sample.get("trusted_input_event_count") or 0) != 0
            or not isinstance(sample.get("active_target_ids"), Sequence)
            or isinstance(sample.get("active_target_ids"), (str, bytes))
            for sample in samples
        ):
            raise ValueError("auto-staged process dense samples lack objective state facts")
        if not fixed_slot_judging and any(
            later <= earlier or later - earlier > 0.25
            for earlier, later in zip(sample_times, sample_times[1:])
        ):
            raise ValueError("auto-staged process dense samples exceed the allowed gap")
        if sample_times[-1] - float(run_origin) > timeout_ms / 1000.0 + 0.25:
            raise ValueError("auto-staged process run exceeds its configured timeout")
        if not isinstance(summary, Mapping):
            raise ValueError("auto-staged process run has no objective summary")
        _validate_auto_process_summary(
            summary,
            staged_target_ids=staged_target_ids,
            expected_stages=expected_stages,
        )
        if not fixed_slot_judging and summary.get("dense_timeline_valid") is not True:
            raise ValueError("auto-staged process run has an invalid dense timeline")
        if int(summary.get("sample_count") or 0) != len(samples):
            raise ValueError("auto-staged process summary disagrees with its dense timeline")
        page_identity = summary.get("page_identity")
        runtime = summary.get("runtime")
        zero_input = summary.get("zero_input")
        if (
            not isinstance(page_identity, Mapping)
            or page_identity.get("reliable") is not True
            or not isinstance(page_identity.get("matches"), bool)
        ):
            raise ValueError("auto-staged process run lacks explicit page identity facts")
        if not isinstance(runtime, Mapping) or runtime.get("observed") is not True or not isinstance(
            runtime.get("valid"), bool
        ):
            raise ValueError("auto-staged process run lacks explicit runtime facts")
        if (
            not isinstance(zero_input, Mapping)
            or zero_input.get("observed") is not True
            or zero_input.get("valid") is not True
            or int(zero_input.get("trusted_input_event_count") or 0) != 0
        ):
            raise ValueError("auto-staged process run lacks explicit zero-input facts")
    primary_summary = runs[0].get("summary") if isinstance(runs[0], Mapping) else {}
    if process.get("evidence_state") != primary_summary.get("evidence_state"):
        raise ValueError("auto-staged process evidence state disagrees with the primary run")


def _all_units_page_drift_negative(unit_evidence: Any) -> bool:
    if not isinstance(unit_evidence, Mapping):
        return False
    declared_ids = {
        str(unit_id)
        for unit_id in unit_evidence.get("declared_unit_ids") or []
        if str(unit_id)
    }
    rows = unit_evidence.get("per_unit_evidence")
    if (
        unit_evidence.get("evidence_state") != "scoreable_negative"
        or not declared_ids
        or not isinstance(rows, Sequence)
        or isinstance(rows, (str, bytes))
        or not rows
    ):
        return False
    rows_by_id = {
        str(row.get("unit_id") or ""): row
        for row in rows
        if isinstance(row, Mapping) and str(row.get("unit_id") or "")
    }
    return set(rows_by_id) == declared_ids and all(
        row.get("terminal_status") == "page_drifted_before_action"
        and row.get("target_identity_verified") is True
        and row.get("runtime_valid") is True
        for row in rows_by_id.values()
    )


def validate_temporal_evidence(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != TEMPORAL_EVIDENCE_SCHEMA_VERSION:
        raise ValueError("unexpected temporal evidence schema")
    video = payload.get("temporal_video") or {}
    if video.get("available") is not True:
        raise ValueError("temporal evidence requires an available video")
    width = int(video.get("width") or 0)
    height = int(video.get("height") or 0)
    target_roi_primary = bool(
        payload.get("target_roi_primary") is True and payload.get("role") == "sustained"
    )
    if target_roi_primary:
        if width < 24 or height < 18:
            raise ValueError("sustained target ROI video is too small to judge")
    elif width != 1280 or height != 720:
        raise ValueError("temporal video must be 1280x720")
    if int(video.get("fps") or 0) != VIDEO_FPS:
        raise ValueError("temporal video must be 6 FPS")
    if str(video.get("codec") or "").lower() != VIDEO_CODEC:
        raise ValueError("temporal video must use H.264/yuv420p")
    keyframes = payload.get("keyframes") or []
    if not 4 <= len(keyframes) <= 5:
        raise ValueError("temporal evidence requires 4-5 boundary keyframes")
    checkpoint_roles = {
        str(checkpoint_role)
        for keyframe in keyframes
        if isinstance(keyframe, Mapping)
        for checkpoint_role in keyframe.get("checkpoint_roles") or []
    }
    if not set(CHECKPOINT_ROLES).issubset(checkpoint_roles):
        raise ValueError("temporal keyframes require before/mid/after/settled checkpoints")
    if not payload.get("episode_id"):
        raise ValueError("temporal evidence requires an episode id")
    if not payload.get("deck_sha256"):
        raise ValueError("temporal evidence requires a deck SHA256")
    if not payload.get("time_origin"):
        raise ValueError("temporal evidence requires a shared time origin")
    if payload.get("timeline_origin") != payload.get("time_origin"):
        raise ValueError("temporal video and timeline must share the same time origin")
    try:
        page = int(payload.get("page"))
    except (TypeError, ValueError):
        raise ValueError("temporal evidence requires a positive page identity") from None
    if page < 1:
        raise ValueError("temporal evidence requires a positive page identity")
    if payload.get("timeline_clock") != TIMELINE_CLOCK:
        raise ValueError("temporal evidence requires a millisecond timeline clock")
    timeline = list(payload.get("timeline") or [])
    if not timeline:
        raise ValueError("temporal evidence requires a non-empty compact timeline")
    times = []
    phases = set()
    for index, event in enumerate(timeline):
        if not event.get("phase"):
            raise ValueError(f"temporal timeline event {index} requires a phase")
        if event.get("t_rel_ms") is None:
            raise ValueError(f"temporal timeline event {index} requires t_rel_ms")
        timestamp = float(event["t_rel_ms"]) / 1000.0
        if timestamp < 0:
            raise ValueError("temporal timeline timestamps must be non-negative")
        if abs(float(event.get("t_rel_s") or 0.0) - timestamp) > 0.001:
            raise ValueError("temporal timeline second and millisecond clocks disagree")
        times.append(timestamp)
        phases.add(str(event["phase"]))
    if times != sorted(times):
        raise ValueError("temporal timeline must be monotonic")
    duration = float(video.get("duration_s") or video.get("duration") or 0.0)
    if duration and times[-1] > duration + 0.35:
        raise ValueError("temporal timeline exceeds the recorded video window")
    if video.get("complete_episode") is not True:
        raise ValueError("temporal video must cover the complete episode")

    role = str(payload.get("role") or "")
    strategy_id = str(payload.get("strategy_id") or "")
    process_contract_type = payload.get("process_contract_type")
    auto_process = (
        role == "auto_process"
        or strategy_id == "process.auto_staged_sequence"
        or (role == "process" and process_contract_type == "auto_staged")
    )
    if auto_process and (
        strategy_id != "process.auto_staged_sequence"
        or process_contract_type != "auto_staged"
        or role not in {"auto_process", "process"}
    ):
        raise ValueError("auto-staged process evidence has inconsistent role metadata")
    if role == "entry":
        requested_times = [float(row.get("requested_time_s")) for row in keyframes]
        if (
            len(requested_times) < 3
            or requested_times != sorted(requested_times)
            or abs(requested_times[0]) > 0.05
            or abs(requested_times[-1] - duration) > 0.25
        ):
            raise ValueError(
                "entry evidence requires a zero-second start, intermediate "
                "keyframes, and a terminal keyframe from the video end"
            )
        if duration < 1.5:
            raise ValueError("entry evidence must cover activation through settled state")
        required = {"activation", "motion_sample", "episode_end", "page_identity", "runtime"}
    elif role == "sustained":
        if not 2.95 <= duration <= 12.05:
            raise ValueError(
                "sustained evidence requires a 3-12 second observation after content settles"
            )


        required = {"baseline", "checkpoint", "episode_end", "page_identity", "runtime"}
    elif auto_process:
        required = {
            "baseline",
            "activation",
            "checkpoint",
            "episode_end",
            "page_identity",
            "runtime",
            "zero_input",
        }
    elif role == "process":
        required = {"baseline", "checkpoint", "episode_end", "page_identity", "runtime"}
    elif role == "interaction":
        action = str(payload.get("declared_action") or "")
        trigger_observation = payload.get("trigger_observation")
        trigger_mode = (
            str(trigger_observation.get("mode") or "")
            if isinstance(trigger_observation, Mapping)
            else ""
        )
        observed_action = (
            str(trigger_observation.get("observed_action") or "")
            if isinstance(trigger_observation, Mapping)
            else ""
        )
        target_resolution_events = [
            event for event in timeline if event.get("phase") == "target_resolution"
        ]
        confirmed_target_absent = any(
            event.get("declared_target_absent") is True
            and str(event.get("confidence") or "").lower() == "high"
            and event.get("resolution_status") == "confirmed_no_actionable_candidate"
            for event in target_resolution_events
        )
        unresolved_target_negative = any(
            event.get("resolution_status") == "unresolved_no_actionable_candidate"
            for event in target_resolution_events
        )
        page_drift_target_marker = any(
            event.get("resolution_status") == "all_units_page_drift_negative"
            and event.get("all_units_page_drift_negative") is True
            for event in target_resolution_events
        )
        page_drift_feedback_marker = any(
            event.get("phase") == "feedback_observation"
            and event.get("all_units_page_drift_negative") is True
            for event in timeline
        )
        action_precondition_negative = bool(
            page_drift_target_marker
            and page_drift_feedback_marker
            and _all_units_page_drift_negative(payload.get("unit_evidence"))
        )
        if confirmed_target_absent:
            absence_events = [
                event
                for event in target_resolution_events
                if event.get("declared_target_absent") is True
            ]
            if not absence_events or any(
                event.get("search_exhaustive") is not True
                or event.get("unknown_visual_surface_present") is not False
                or event.get("source_behavior_present") is not False
                for event in absence_events
            ):
                raise ValueError(
                    "confirmed target absence requires exhaustive search coverage with no unknown carrier"
                )
            required = {
                "target_resolution",
                "baseline",
                "feedback_observation",
                "page_identity",
                "runtime",
            }
            feedback = [event for event in timeline if event.get("phase") == "feedback_observation"]
            if not feedback or any(
                event.get("accepted_response") is not False or event.get("responded") is not False
                for event in feedback
            ):
                raise ValueError("confirmed target absence requires an explicit negative feedback observation")
        elif unresolved_target_negative:
            required = {
                "target_resolution",
                "baseline",
                "feedback_observation",
                "page_identity",
                "runtime",
            }
        elif action_precondition_negative:
            required = {
                "target_resolution",
                "baseline",
                "feedback_observation",
                "page_identity",
                "runtime",
            }
        elif action in {"slider", "drag"} and trigger_mode == "alternate":
            if not observed_action or observed_action == action:
                raise ValueError(
                    "alternate trigger evidence requires a different observed physical action"
                )
            required = {
                "target_resolution",
                "baseline",
                "action_start",
                "trusted_event",
                "action_end",
                "feedback_observation",
                "page_identity",
                "runtime",
            }
        elif action in {"slider", "drag"}:
            required = {
                "target_resolution",
                "baseline",
                "pointerdown",
                "checkpoint_during_drag",
                "pointerup",
                "feedback_observation",
                "page_identity",
                "runtime",
            }
        else:
            required = {
                "target_resolution",
                "baseline",
                "action_start",
                "trusted_event",
                "action_end",
                "feedback_observation",
                "page_identity",
                "runtime",
            }
    else:
        raise ValueError(f"unsupported temporal evidence role: {role}")
    missing = sorted(required - phases)
    if missing:
        raise ValueError(f"temporal timeline missing required phases: {missing}")
    if auto_process:
        try:
            _validate_auto_process_timeline(payload)
        except ValueError as exc:
            payload.setdefault("protocol_diagnostics", []).append(
                f"auto_process_timeline_metadata: {exc}"
            )
        if any(event.get("run_index") != 0 for event in timeline):
            payload.setdefault("protocol_diagnostics", []).append(
                "auto_process_media_timeline_contains_non_primary_run_metadata"
            )
    identity_events = [event for event in timeline if event.get("phase") == "page_identity"]
    matching_contract_events = [
        event for event in identity_events if event.get("expected_page") == page
    ]
    if not matching_contract_events or any(
        not isinstance(event.get("matches"), bool) for event in matching_contract_events
    ):
        raise ValueError(
            "temporal timeline requires an explicit page identity observation for the target page"
        )
    runtime_events = [event for event in timeline if event.get("phase") == "runtime"]
    if not runtime_events or not all(
        event.get("runtime_valid") is not None or event.get("runtime_errors") is not None for event in runtime_events
    ):
        raise ValueError("temporal timeline requires explicit runtime state")
    if auto_process:
        zero_input_events = [event for event in timeline if event.get("phase") == "zero_input"]
        if not zero_input_events or not all(
            isinstance(event.get("zero_input"), bool) for event in zero_input_events
        ):
            raise ValueError("auto-staged process timeline requires explicit zero-input state")

    unit_evidence = payload.get("unit_evidence")
    if isinstance(unit_evidence, Mapping):
        validate_unit_evidence_closure(unit_evidence)
    elif auto_process:
        raise ValueError("auto-staged process evidence requires declared-unit closure")
    transient = payload.get("transient_roi")
    if isinstance(transient, Mapping):
        validate_transient_roi_evidence(transient)
        if not isinstance(unit_evidence, Mapping) or str(transient.get("unit_id")) not in {
            str(value) for value in unit_evidence.get("declared_unit_ids") or []
        }:
            raise ValueError("transient ROI must belong to a declared evidence unit")
