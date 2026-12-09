from __future__ import annotations

from typing import Any, Iterable, Mapping

TEMPORAL_PROCESS_TIMELINE_SCHEMA_VERSION = "dynamic_eval_temporal_process_timeline_v2"
TIMELINE_CLOCK = "monotonic_relative_milliseconds"


def _time(value: Any, fallback: float) -> float:
    try:
        return max(0.0, round(float(value), 4))
    except (TypeError, ValueError):
        return max(0.0, round(float(fallback), 4))


def _event(phase: str, at: float, **facts: Any) -> dict[str, Any]:
    seconds = _time(at, 0.0)
    return {
        "phase": phase,
        "t_rel_ms": round(seconds * 1000.0, 3),
        "t_rel_s": seconds,
        **facts,
    }


def _finish(
    events: list[dict[str, Any]],
    *,
    page: int,
    page_verified: bool,
    runtime_errors: int,
    episode_end_s: float,
) -> list[dict[str, Any]]:
    latest = max([float(row["t_rel_s"]) for row in events] or [0.0])
    end = max(latest, _time(episode_end_s, latest))
    events.extend(
        [
            _event("settled_state", end, checkpoint_role="settled"),
            _event("episode_end", end),
            _event("page_identity", end, expected_page=page, matches=bool(page_verified)),
            _event("runtime", end, runtime_errors=max(0, int(runtime_errors))),
        ]
    )
    return sorted(events, key=lambda row: float(row["t_rel_s"]))


def _active_target_ids(sample: Mapping[str, Any]) -> list[str]:
    return sorted(
        str(target.get("target_id") or "")
        for target in sample.get("targets") or []
        if isinstance(target, Mapping)
        and target.get("active") is True
        and str(target.get("target_id") or "")
    )


def _coverage(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    return {
        key: value.get(key)
        for key in ("expected_ids", "observed_ids", "ratio", "complete")
        if key in value
    }


def _process_summary(value: Any) -> dict[str, Any]:
    summary = dict(value) if isinstance(value, Mapping) else {}
    page_identity = summary.get("page_identity")
    runtime = summary.get("runtime")
    return {
        "evidence_state": summary.get("evidence_state"),
        "evidence_valid": summary.get("evidence_valid"),
        "evaluator_invalid_reasons": list(summary.get("evaluator_invalid_reasons") or []),
        "scoreable_negative_reasons": list(summary.get("scoreable_negative_reasons") or []),
        "sample_count": int(summary.get("sample_count") or 0),
        "maximum_sample_gap_ms": summary.get("maximum_sample_gap_ms"),
        "maximum_allowed_sample_gap_ms": summary.get("maximum_allowed_sample_gap_ms"),
        "dense_timeline_valid": summary.get("dense_timeline_valid"),
        "unique_state_count": int(summary.get("unique_state_count") or 0),
        "minimum_distinct_states": int(summary.get("minimum_distinct_states") or 0),
        "minimum_distinct_states_met": summary.get("minimum_distinct_states_met"),
        "node_coverage": _coverage(summary.get("node_coverage")),
        "edge_coverage": _coverage(summary.get("edge_coverage")),
        "region_coverage": _coverage(summary.get("region_coverage")),
        "path_coverage": dict(summary.get("path_coverage") or {}),
        "stage_activation_samples": list(summary.get("stage_activation_samples") or []),
        "bundled_stage_groups": list(summary.get("bundled_stage_groups") or []),
        "order_valid": summary.get("order_valid"),
        "order_violations": list(summary.get("order_violations") or []),
        "terminal_targets": list(summary.get("terminal_targets") or []),
        "terminal_reached": summary.get("terminal_reached"),
        "terminal_stable": summary.get("terminal_stable"),
        "longest_terminal_streak_samples": int(
            summary.get("longest_terminal_streak_samples") or 0
        ),
        "observation_trajectories": dict(summary.get("observation_trajectories") or {}),
        "page_identity": {
            key: page_identity.get(key)
            for key in ("expected", "observed", "reliable", "matches")
            if isinstance(page_identity, Mapping) and key in page_identity
        },
        "runtime": {
            "observed": isinstance(runtime, Mapping),
            "valid": runtime.get("valid") if isinstance(runtime, Mapping) else None,
            "error_count": len(runtime.get("errors") or []) if isinstance(runtime, Mapping) else None,
            "document_navigation_count": (
                len(runtime.get("document_navigations") or [])
                if isinstance(runtime, Mapping)
                else None
            ),
        },
        "zero_input": {
            "observed": "trusted_input_events" in summary,
            "valid": not bool(summary.get("trusted_input_events")),
            "trusted_input_event_count": len(summary.get("trusted_input_events") or []),
        },
        "objective_facts_complete": summary.get("objective_facts_complete"),
        "unit_evidence": dict(summary.get("unit_evidence") or {}),
    }


def build_temporal_process_timeline(
    temporal_process: Mapping[str, Any],
    *,
    page: int,
    origin: str,
    video_offset_s: float = 0.0,
) -> dict[str, Any]:


    protocol = temporal_process.get("protocol")
    contract = temporal_process.get("contract")
    objective = temporal_process.get("objective_summary")
    protocol = dict(protocol) if isinstance(protocol, Mapping) else {}
    contract = dict(contract) if isinstance(contract, Mapping) else {}
    objective = dict(objective) if isinstance(objective, Mapping) else {}
    offset = max(0.0, float(video_offset_s))
    projected_runs: list[dict[str, Any]] = []

    for position, raw_run in enumerate(temporal_process.get("runs") or []):
        if not isinstance(raw_run, Mapping):
            continue
        try:
            run_index = int(raw_run.get("run_index", position))
        except (TypeError, ValueError):
            run_index = -1
        role = "primary" if run_index == 0 else "reentry_secondary"
        start_s = offset + max(
            0.0, float(raw_run.get("collector_relative_start_ms") or 0.0) / 1000.0
        )
        preparation = raw_run.get("pre_entry_preparation")
        preparation = dict(preparation) if isinstance(preparation, Mapping) else {}
        baseline = raw_run.get("pre_entry_baseline")
        baseline = dict(baseline) if isinstance(baseline, Mapping) else {}
        baseline_time = start_s + max(0.0, float(baseline.get("elapsed_ms") or 0.0) / 1000.0)
        dense_samples: list[dict[str, Any]] = []
        for sample in raw_run.get("samples") or []:
            if not isinstance(sample, Mapping):
                continue
            dense_samples.append(
                {
                    "sample_index": int(sample.get("sample_index") or 0),
                    "t_rel_s": _time(
                        start_s + float(sample.get("elapsed_ms") or 0.0) / 1000.0,
                        start_s,
                    ),
                    "t_rel_ms": round(
                        _time(
                            start_s + float(sample.get("elapsed_ms") or 0.0) / 1000.0,
                            start_s,
                        )
                        * 1000.0,
                        3,
                    ),
                    "state_signature": str(sample.get("state_signature") or ""),
                    "active_target_ids": _active_target_ids(sample),
                    "page_identity": str(sample.get("page_identity") or ""),
                    "page_identity_reliable": sample.get("page_identity_reliable") is True,
                    "trusted_input_event_count": len(sample.get("trusted_input_events") or []),
                }
            )
        summary = _process_summary(raw_run.get("summary"))
        projected_runs.append(
            {
                "run_index": run_index,
                "role": role,
                "time_origin": origin,
                "run_origin_t_rel_s": _time(start_s, 0.0),
                "pre_entry_preparation": {
                    "performed": preparation.get("performed") is True,
                    "verified": preparation.get("verified") is True,
                    "mode": str(preparation.get("mode") or ""),
                    "target_page": preparation.get("target_page"),
                    "departure_page": preparation.get("departure_page"),
                    "departure_page_identity": str(
                        preparation.get("departure_page_identity") or ""
                    ),
                    "page_reload_performed": preparation.get("page_reload_performed") is True,
                    "error_present": bool(preparation.get("error")),
                },
                "pre_entry_baseline": {
                    "captured": bool(baseline),
                    "t_rel_s": _time(baseline_time, start_s),
                    "state_signature": str(baseline.get("state_signature") or ""),
                    "active_target_ids": _active_target_ids(baseline),
                    "page_identity": str(baseline.get("page_identity") or ""),
                    "page_identity_reliable": baseline.get("page_identity_reliable") is True,
                },
                "activation": {
                    "kind": "primary_entry" if run_index == 0 else "same_document_reentry",
                    "completed": not bool(raw_run.get("activation_error")),
                    "error_present": bool(raw_run.get("activation_error")),
                    "t_rel_s": _time(
                        offset
                        + float(
                            raw_run.get("activation_relative_end_ms")
                            or raw_run.get("sampling_relative_start_ms")
                            or 0.0
                        )
                        / 1000.0,
                        baseline_time,
                    ),
                },
                "dense_samples": dense_samples,
                "summary": summary,
            }
        )

    primary = next(
        (run for run in projected_runs if run.get("run_index") == 0),
        {},
    )
    primary_summary = primary.get("summary") if isinstance(primary.get("summary"), Mapping) else {}
    primary_samples = primary.get("dense_samples") if isinstance(primary.get("dense_samples"), list) else []
    unit_evidence = dict(primary_summary.get("unit_evidence") or {})
    stage_units_by_sample = {
        int(stage.get("sample_index") or 0): str(stage.get("stage_id") or "")
        for stage in primary_summary.get("stage_activation_samples") or []
        if isinstance(stage, Mapping) and str(stage.get("stage_id") or "")
    }
    action_events: list[dict[str, Any]] = []
    if primary:
        baseline = primary.get("pre_entry_baseline") or {}
        activation = primary.get("activation") or {}
        action_events.extend(
            [
                _event(
                    "baseline",
                    baseline.get("t_rel_s"),
                    run_index=0,
                    checkpoint_role="before",
                    baseline_kind="pre_entry",
                    state_signature=baseline.get("state_signature"),
                    active_target_ids=baseline.get("active_target_ids") or [],
                    baseline_page_identity=baseline.get("page_identity"),
                    baseline_page_identity_reliable=(
                        baseline.get("page_identity_reliable") is True
                    ),
                    pre_entry_preparation_verified=(
                        (primary.get("pre_entry_preparation") or {}).get("verified") is True
                    ),
                ),
                _event(
                    "activation",
                    activation.get("t_rel_s"),
                    run_index=0,
                    activation_kind="primary_entry",
                    completed=activation.get("completed") is True,
                    checkpoint_role="mid",
                ),
            ]
        )
        for sample in primary_samples:
            action_events.append(
                _event(
                    "checkpoint",
                    sample.get("t_rel_s"),
                    run_index=0,
                    sample_index=sample.get("sample_index"),
                    unit_id=stage_units_by_sample.get(int(sample.get("sample_index") or 0)),
                    state_signature=sample.get("state_signature"),
                    active_target_ids=sample.get("active_target_ids") or [],
                    observed_page_identity=sample.get("page_identity"),
                    trusted_input_event_count=sample.get("trusted_input_event_count"),
                )
            )
        end_s = max(
            [float(sample.get("t_rel_s") or 0.0) for sample in primary_samples]
            or [float(activation.get("t_rel_s") or baseline.get("t_rel_s") or 0.0)]
        )
        page_identity = primary_summary.get("page_identity") or {}
        runtime = primary_summary.get("runtime") or {}
        zero_input = primary_summary.get("zero_input") or {}
        action_events.extend(
            [
                _event(
                    "settled_state",
                    end_s,
                    run_index=0,
                    terminal_stable=primary_summary.get("terminal_stable"),
                    checkpoint_role="settled",
                ),
                _event("episode_end", end_s, run_index=0),
                _event(
                    "page_identity",
                    end_s,
                    run_index=0,
                    expected_page=int(page),
                    matches=page_identity.get("matches"),
                    observed_page_identity=(page_identity.get("observed") or [""])[0],
                ),
                _event(
                    "runtime",
                    end_s,
                    run_index=0,
                    runtime_valid=runtime.get("valid"),
                    runtime_errors=runtime.get("error_count"),
                ),
                _event(
                    "zero_input",
                    end_s,
                    run_index=0,
                    zero_input=zero_input.get("valid"),
                    trusted_input_event_count=zero_input.get("trusted_input_event_count"),
                ),
            ]
        )

    process_timeline = {
        "schema_version": TEMPORAL_PROCESS_TIMELINE_SCHEMA_VERSION,
        "strategy_id": temporal_process.get("strategy_id"),
        "time_origin": origin,
        "sample_interval_ms": protocol.get("sample_interval_ms"),
        "timeout_ms": protocol.get("timeout_ms"),
        "primary_run_index": 0,
        "secondary_run_index": 1,
        "primary_query_owned": True,
        "secondary_diagnostic_only": True,
        "media_alignment": "primary_run_only",
        "evidence_state": objective.get("evidence_state"),
        "evaluator_invalid_reasons": list(objective.get("evaluator_invalid_reasons") or []),
        "scoreable_negative_reasons": list(objective.get("scoreable_negative_reasons") or []),
        "contract": {
            "expected_page_identity": contract.get("expected_page_identity"),
            "stages": list(contract.get("stages") or []),
            "terminal_targets": list(contract.get("terminal_targets") or []),
            "minimum_distinct_states": contract.get("minimum_distinct_states"),
        },
        "unit_evidence": unit_evidence,
        "runs": projected_runs[:2],
    }
    process_facts = {
        "evidence_state": objective.get("evidence_state"),
        "evaluator_invalid_reasons": list(objective.get("evaluator_invalid_reasons") or []),
        "scoreable_negative_reasons": list(objective.get("scoreable_negative_reasons") or []),
        "primary": projected_runs[0].get("summary") if projected_runs else {},
        "secondary": projected_runs[1].get("summary") if len(projected_runs) > 1 else {},
        "repeat_stable": objective.get("repeat_stable"),
        "repeat_is_diagnostic_only": objective.get("repeat_is_diagnostic_only"),
        "unit_evidence": unit_evidence,
    }
    return {
        "action_timeline": {
            "origin": origin,
            "clock": TIMELINE_CLOCK,
            "events": sorted(action_events, key=lambda row: float(row["t_rel_s"])),
        },
        "process_timeline": process_timeline,
        "process_facts": process_facts,
        "unit_evidence": unit_evidence,
    }


def build_manual_process_timeline(
    actions: Iterable[Mapping[str, Any]],
    *,
    page: int,
    page_verified: bool,
    runtime_errors: int,
    episode_end_s: float,
) -> list[dict[str, Any]]:


    events = [
        _event(
            "baseline",
            0.0,
            state="before_manual_progression",
            checkpoint_role="before",
        )
    ]
    checkpoints = 0
    for index, action in enumerate(actions, start=1):
        if str(action.get("phase") or "") != "advance":
            continue
        end = _time(action.get("observed_t_rel_s"), episode_end_s)
        start = min(end, _time(action.get("action_start_t_rel_s"), end))
        target = action.get("target") if isinstance(action.get("target"), Mapping) else None
        if str(action.get("action") or "").startswith("click_"):
            events.append(
                _event(
                    "action_start",
                    start,
                    action="click",
                    step_index=index,
                    unit_id=str(action.get("unit_id") or f"step_{index}"),
                    target=target,
                    checkpoint_role="mid",
                )
            )
            if action.get("clicked") is True:
                events.append(
                    _event(
                        "trusted_event",
                        min(end, start + 0.001),
                        event_type="playwright_mouse_click",
                        step_index=index,
                        unit_id=str(action.get("unit_id") or f"step_{index}"),
                    )
                )
            events.append(
                _event(
                    "action_end",
                    end,
                    action="click",
                    step_index=index,
                    unit_id=str(action.get("unit_id") or f"step_{index}"),
                    accepted=bool(action.get("accepted")),
                    checkpoint_role="after",
                )
            )
        events.append(
            _event(
                "checkpoint",
                end,
                step_index=index,
                unit_id=str(action.get("unit_id") or f"step_{index}"),
                accepted=bool(action.get("accepted")),
                changed=bool(action.get("changed")),
                distinct_state=bool(action.get("new_state") or action.get("semantic_new_state")),
                target=target,
                outcome=str(action.get("action") or "unknown"),
            )
        )
        checkpoints += 1
    if checkpoints == 0:
        events.append(
            _event(
                "checkpoint",
                min(_time(episode_end_s, 0.0), 0.5),
                accepted=False,
                changed=False,
                distinct_state=False,
                outcome="no_manual_step_evidence",
            )
        )
    return _finish(
        events,
        page=page,
        page_verified=page_verified,
        runtime_errors=runtime_errors,
        episode_end_s=episode_end_s,
    )


def build_manual_process_unit_evidence(
    actions: Iterable[Mapping[str, Any]],
    declared_units: Iterable[Mapping[str, Any]],
    *,
    unit_quantifier: str,
    minimum_successes: int,
) -> dict[str, Any]:


    action_rows = [dict(row) for row in actions]
    units = [dict(row) for row in declared_units]
    declared_ids = [str(unit.get("unit_id") or "") for unit in units]
    attempted: list[str] = []
    accepted: list[str] = []
    failed: list[str] = []
    missing: list[str] = []
    per_unit: list[dict[str, Any]] = []
    per_channel: list[dict[str, Any]] = []

    def confirmed_absence(row: Mapping[str, Any]) -> bool:
        coverage = row.get("search_coverage")
        return bool(
            str(row.get("action") or "") == "no_manual_step_candidate"
            and str(row.get("resolution_status") or "")
            == "confirmed_no_actionable_candidate"
            and isinstance(coverage, Mapping)
            and coverage.get("exhaustive_for_confirmed_absence") is True
            and coverage.get("unknown_visual_surface_present") is False
            and coverage.get("source_behavior_present") is False
        )

    absence_rows = [
        row
        for row in action_rows
        if str(row.get("phase") or "") == "advance" and confirmed_absence(row)
    ]

    for ordinal, unit in enumerate(units, start=1):
        unit_id = str(unit.get("unit_id") or "")
        step_rows = [
            row
            for row in action_rows
            if str(row.get("phase") or "") == "advance"
            and int(row.get("step_index") or 0) == ordinal
        ]
        click_rows = [
            row
            for row in step_rows
            if str(row.get("action") or "").startswith("click_")
        ]
        absence_row = next(
            (
                row
                for row in absence_rows
                if 0 < int(row.get("step_index") or 0) <= ordinal
            ),
            None,
        )
        successful = next((row for row in click_rows if row.get("accepted") is True), None)
        if click_rows:
            attempted.append(unit_id)
            if successful is not None:
                accepted.append(unit_id)
                state = "scoreable"
            else:
                failed.append(unit_id)
                state = "scoreable_negative"
        elif absence_row is not None:
            attempted.append(unit_id)
            failed.append(unit_id)
            state = "scoreable_negative"
        else:
            missing.append(unit_id)
            state = "evaluator_invalid"

        evidence_rows = click_rows or step_rows or ([absence_row] if absence_row else [])
        starts = [_time(row.get("action_start_t_rel_s"), 0.0) for row in evidence_rows]
        ends = [
            _time(row.get("observed_t_rel_s"), starts[index] if starts else 0.0)
            for index, row in enumerate(evidence_rows)
        ]
        target = (
            successful
            or (click_rows[-1] if click_rows else None)
            or absence_row
            or {}
        ).get("target")
        unit_attempted = bool(click_rows or absence_row)
        per_unit.append(
            {
                **unit,
                "unit_id": unit_id,
                "evidence_state": state,
                "attempted": unit_attempted,
                "attempt_count": len(click_rows),
                "closure_basis": (
                    "trusted_action_attempt"
                    if click_rows
                    else "confirmed_absence"
                    if absence_row
                    else "unresolved"
                ),
                "time_range_ms": (
                    [round(min(starts) * 1000.0, 3), round(max(ends) * 1000.0, 3)]
                    if evidence_rows
                    else None
                ),
                "target": dict(target) if isinstance(target, Mapping) else None,
                "evaluator_invalid_reasons": (
                    [] if unit_attempted else ["declared_manual_step_not_attempted"]
                ),
                "scoreable_negative_reasons": (
                    ["declared_manual_step_control_confirmed_absent"]
                    if absence_row and not click_rows
                    else []
                ),
            }
        )
        channels = [str(value) for value in unit.get("expected_response_channels") or []]
        per_channel.append(
            {
                "unit_id": unit_id,
                "channels": [
                    {
                        "channel": channel,
                        "outcome": "observed" if state == "scoreable" else "unavailable",
                        "appeared": state == "scoreable",
                        "visible": state == "scoreable",
                        "readable": (
                            state == "scoreable"
                            if channel.lower() in {"text", "label", "value"}
                            else None
                        ),
                    }
                    for channel in channels
                ],
            }
        )

    threshold_reached = len(accepted) >= minimum_successes
    complete = threshold_reached or not missing
    invalid_reasons = [
        f"{unit_id}:declared_manual_step_not_attempted" for unit_id in missing
    ]
    return {
        "unit_quantifier": unit_quantifier,
        "minimum_successes": minimum_successes,
        "declared_unit_ids": declared_ids,
        "attempted_unit_ids": attempted,
        "accepted_unit_ids": accepted,
        "failed_unit_ids": failed,
        "missing_unit_ids": missing,
        "collection_complete": complete,
        "evidence_state": (
            "scoreable"
            if threshold_reached
            else "scoreable_negative"
            if complete
            else "evaluator_invalid"
        ),
        "evaluator_invalid_reasons": invalid_reasons,
        "per_unit_evidence": per_unit,
        "per_response_channel_outcomes": per_channel,
    }


def build_replay_timeline(
    actions: Iterable[Mapping[str, Any]],
    *,
    page: int,
    page_verified: bool,
    runtime_errors: int,
    episode_end_s: float,
    target_resolution_confidence: str,
    search_coverage: Mapping[str, Any] | None = None,
    candidate_count: int = 0,
) -> list[dict[str, Any]]:


    rows = [dict(row) for row in actions]
    reset = next(
        (row for row in rows if row.get("action") == "click_replay_reset_candidate"),
        None,
    )
    progressed = next(
        (row for row in rows if row.get("action") == "click_manual_step_after_reset"),
        None,
    )
    confidence = str(target_resolution_confidence or "low").lower()
    coverage = dict(search_coverage or {})
    if reset is None:
        absence_confirmed = bool(
            confidence == "high"
            and coverage.get("exhaustive_for_confirmed_absence") is True
            and coverage.get("unknown_visual_surface_present") is False
            and coverage.get("source_behavior_present") is False
        )
        events = [
            _event(
                "target_resolution",
                0.0,
                resolution_status="confirmed_no_actionable_candidate" if absence_confirmed else "unresolved",
                confidence=confidence,
                declared_target_absent=absence_confirmed,
                candidate_count=max(0, int(candidate_count)),
                search_exhaustive=coverage.get("exhaustive_for_confirmed_absence") is True,
                unknown_visual_surface_present=coverage.get("unknown_visual_surface_present") is True,
                source_behavior_present=coverage.get("source_behavior_present") is True,
            ),
            _event("baseline", 0.0, state="terminal_state"),
            _event(
                "feedback_observation",
                min(_time(episode_end_s, 0.0), 0.5),
                accepted_response=False,
                responded=False,
                reset_observed=False,
                progressed_again=False,
            ),
        ]
        return _finish(
            events,
            page=page,
            page_verified=page_verified,
            runtime_errors=runtime_errors,
            episode_end_s=episode_end_s,
        )

    end = _time(reset.get("observed_t_rel_s"), episode_end_s)
    start = min(end, _time(reset.get("action_start_t_rel_s"), end))
    events = [
        _event(
            "target_resolution",
            max(0.0, start - 0.001),
            resolution_status="resolved",
            confidence=confidence,
            target=reset.get("target"),
        ),
        _event("baseline", max(0.0, start - 0.001), state="terminal_state"),
        _event("action_start", start, action="click", target=reset.get("target")),
    ]
    if reset.get("clicked") is True:
        events.append(
            _event(
                "trusted_event",
                min(end, start + 0.001),
                event_type="playwright_mouse_click",
            )
        )
    events.append(_event("action_end", end, action="click", accepted=bool(reset.get("accepted"))))
    progressed_again = bool(progressed and progressed.get("accepted"))
    feedback_time = max(end, _time((progressed or {}).get("observed_t_rel_s"), end))
    events.append(
        _event(
            "feedback_observation",
            feedback_time,
            accepted_response=bool(reset.get("accepted")) and progressed_again,
            responded=bool(reset.get("changed")),
            reset_observed=bool(reset.get("accepted")),
            progressed_again=progressed_again,
        )
    )
    return _finish(
        events,
        page=page,
        page_verified=page_verified,
        runtime_errors=runtime_errors,
        episode_end_s=episode_end_s,
    )


def build_confirmed_absent_interaction_timeline(
    *,
    page: int,
    page_verified: bool,
    runtime_errors: int,
    episode_end_s: float,
    confidence: str,
    resolution_status: str,
    search_coverage: Mapping[str, Any] | None = None,
    candidate_count: int = 0,
) -> list[dict[str, Any]]:


    high_confidence_absence = (
        str(confidence).lower() == "high"
        and str(resolution_status) == "confirmed_no_actionable_candidate"
    )
    coverage = dict(search_coverage or {})
    events = [
        _event(
            "target_resolution",
            0.0,
            confidence=str(confidence or "low").lower(),
            resolution_status=str(resolution_status or "unresolved"),
            declared_target_absent=high_confidence_absence,
            candidate_count=max(0, int(candidate_count)),
            search_exhaustive=coverage.get("exhaustive_for_confirmed_absence") is True,
            unknown_visual_surface_present=coverage.get("unknown_visual_surface_present") is True,
            source_behavior_present=coverage.get("source_behavior_present") is True,
        ),
        _event("baseline", 0.0),
        _event(
            "feedback_observation",
            min(_time(episode_end_s, 0.0), 0.5),
            accepted_response=False,
            responded=False,
            failure="declared_target_absent" if high_confidence_absence else "locator_unresolved",
        ),
        _event(
            "checkpoint",
            min(_time(episode_end_s, 0.0), 0.5),
            accepted=False,
            changed=False,
            reached=False,
            outcome=(
                "declared_target_absent"
                if high_confidence_absence
                else "locator_unresolved"
            ),
        ),
    ]
    return _finish(
        events,
        page=page,
        page_verified=page_verified,
        runtime_errors=runtime_errors,
        episode_end_s=episode_end_s,
    )
