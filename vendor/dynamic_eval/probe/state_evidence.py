from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Mapping


STATE_MANIFEST_SCHEMA_VERSION = "dynamic_eval_state_evidence_manifest_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _media_row(root: Path, value: Any) -> Dict[str, Any] | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    relative = Path(raw)
    candidate = root / relative
    if not candidate.is_file() and len(relative.parts) == 1:
        relative = Path("screenshots") / relative
        candidate = root / relative
    if not candidate.is_file():
        return None
    return {
        "file": relative.as_posix(),
        "sha256": _sha256(candidate),
        "size_bytes": candidate.stat().st_size,
    }


def _entry_baseline(root: Path, entry: Mapping[str, Any]) -> Dict[str, Any]:
    candidates = []
    for frame in entry.get("frames") or []:
        if not isinstance(frame, Mapping) or not frame.get("screenshot"):
            continue
        try:
            requested = float(frame.get("requested_time_s") or 0)
        except (TypeError, ValueError):
            continue
        candidates.append((requested, frame))
    if not candidates:
        return {"state_id": "baseline", "role": "baseline", "status": "not_collected"}
    _, frame = max(candidates, key=lambda row: row[0])
    media = _media_row(root, frame.get("screenshot"))
    if media is None:
        return {"state_id": "baseline", "role": "baseline", "status": "not_collected"}
    state = frame.get("state") if isinstance(frame.get("state"), Mapping) else {}
    return {
        "state_id": "baseline",
        "role": "baseline",
        "status": "reached",
        "media": media,
        "visible_text": str(state.get("visibleText") or entry.get("final_visible_text") or ""),
        "runtime_valid": int(state.get("errs") or 0) == 0,
        "capture_time_s": float(frame.get("requested_time_s") or 0),
    }


def _combined_identity_verdict(values: list[Any]) -> bool | None:
    verdicts = [value for value in values if isinstance(value, bool)]
    return all(verdicts) if verdicts else None


def _segment_identity_verdicts(
    episode: Mapping[str, Any],
) -> tuple[Dict[str, bool], Dict[str, bool]]:
    judge_media = episode.get("judge_temporal_video")
    segments = (
        judge_media.get("segment_map")
        if isinstance(judge_media, Mapping)
        else None
    )
    if not isinstance(segments, list):
        return {}, {}
    by_unit: Dict[str, list[Any]] = {}
    by_operation: Dict[str, list[Any]] = {}
    for segment in segments:
        if not isinstance(segment, Mapping):
            continue
        verdict = _combined_identity_verdict(
            [
                (segment.get("before_page_identity") or {}).get("matches"),
                (segment.get("after_page_identity") or {}).get("matches"),
            ]
        )
        if verdict is None:
            continue
        unit_id = str(segment.get("unit_id") or "").strip()
        operation_id = str(
            segment.get("operation_identity")
            or segment.get("operation_id")
            or ""
        ).strip()
        if unit_id:
            by_unit.setdefault(unit_id, []).append(verdict)
        if operation_id:
            by_operation.setdefault(operation_id, []).append(verdict)
    return (
        {key: all(values) for key, values in by_unit.items()},
        {key: all(values) for key, values in by_operation.items()},
    )


def _unit_states(root: Path, episode: Mapping[str, Any]) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    timeline_identity_by_unit: Dict[str, list[Any]] = {}
    for event in ((episode.get("action_timeline") or {}).get("events") or []):
        if not isinstance(event, Mapping) or event.get("phase") != "page_identity":
            continue
        unit_id = str(event.get("unit_id") or "").strip()
        if unit_id:
            timeline_identity_by_unit.setdefault(unit_id, []).append(
                event.get("matches")
            )
    page_identity_by_unit = {
        key: verdict
        for key, values in timeline_identity_by_unit.items()
        if (verdict := _combined_identity_verdict(values)) is not None
    }
    segment_identity_by_unit, segment_identity_by_operation = (
        _segment_identity_verdicts(episode)
    )
    unit_source = (
        episode.get("unit_evidence")
        if isinstance(episode.get("unit_evidence"), Mapping)
        else episode
    )
    for raw in unit_source.get("per_unit_evidence") or []:
        if not isinstance(raw, Mapping):
            continue
        unit_id = str(raw.get("unit_id") or "").strip()
        if not unit_id:
            continue
        frames = raw.get("checkpoint_frames") if isinstance(raw.get("checkpoint_frames"), Mapping) else {}
        evidence_state = str(raw.get("evidence_state") or "")
        operation_identity = str(
            raw.get("operation_identity") or raw.get("operation_id") or ""
        ).strip()
        checkpoint_identity = raw.get("checkpoint_page_identity")
        checkpoint_verdict = None
        if isinstance(checkpoint_identity, Mapping):
            checkpoint_verdict = _combined_identity_verdict(
                [
                    (checkpoint_identity.get("before") or {}).get("matches"),
                    (checkpoint_identity.get("after") or {}).get("matches"),
                ]
            )
        page_identity_matches = _combined_identity_verdict(
            [
                page_identity_by_unit.get(unit_id),
                checkpoint_verdict,
                segment_identity_by_unit.get(unit_id),
                segment_identity_by_operation.get(operation_identity),
            ]
        )
        alternate_semantic_state_reached = bool(
            raw.get("alternate_semantic_state_reached") is True
        )
        reached = (
            evidence_state == "scoreable"
            and (
                raw.get("response_accepted") is not False
                or raw.get("initial_state_observed") is True
            )
            or alternate_semantic_state_reached
        ) and page_identity_matches is not False
        for role in ("stage", "mid", "after", "settled"):
            media = _media_row(root, frames.get(role))
            if media is None:
                continue
            rows.append(
                {
                    "role": role,
                    "unit_id": unit_id,
                    "label": str(raw.get("label") or unit_id),
                    "status": "reached" if reached else "not_reached",
                    **({"media": media} if reached else {}),
                    "runtime_valid": bool(raw.get("runtime_valid", True)),
                    "page_identity_matches": page_identity_matches,
                    "time_range_ms": list(raw.get("time_range_ms") or []),
                    "episode_ids": [
                        str(value)
                        for value in raw.get("episode_ids") or []
                        if str(value)
                    ],
                    "operation_identity": operation_identity,
                    "evidence_state": evidence_state,
                    "initial_state_observed": bool(
                        raw.get("initial_state_observed")
                    ),
                    "alternate_semantic_state_reached": alternate_semantic_state_reached,
                }
            )
    for raw in episode.get("episodes") or []:
        if (
            not isinstance(raw, Mapping)
            or str(raw.get("lifecycle_role") or "") != "return"
        ):
            continue
        unit_id = str(raw.get("declared_unit_id") or raw.get("unit_id") or "").strip()
        if not unit_id:
            continue
        shots = raw.get("shots") if isinstance(raw.get("shots"), Mapping) else {}
        media = _media_row(root, shots.get("settled") or shots.get("after"))
        accepted = bool(
            raw.get("action_delivery_verified")
            and raw.get("runtime_valid", True)
            and raw.get("accepted_response")
        )
        rows.append(
            {
                "role": "return",
                "unit_id": unit_id,
                "label": str(raw.get("declared_target") or unit_id),
                "status": "reached" if accepted else "not_reached",
                **({"media": media} if accepted and media is not None else {}),
                "runtime_valid": bool(raw.get("runtime_valid", True)),
                "lifecycle_role": "return",
                "operation_id": str(raw.get("operation_id") or ""),
            }
        )
    return rows


def _contract_rows(
    root: Path,
    trace: Mapping[str, Any],
    *,
    source: str,
) -> list[Dict[str, Any]]:
    rows: list[Dict[str, Any]] = []
    for page_key, raw_bucket in (trace.get("pages") or {}).items():
        if not isinstance(raw_bucket, Mapping):
            continue
        contracts = raw_bucket.get("contracts")
        if isinstance(contracts, Mapping):
            items = [(str(key), value) for key, value in contracts.items()]
        else:
            identity = str(
                raw_bucket.get("contract_id")
                or raw_bucket.get("selection_id")
                or raw_bucket.get("group_id")
                or raw_bucket.get("strategy_id")
                or f"{source}-P{page_key}"
            )
            items = [(identity, raw_bucket)]
        for contract_id, episode in items:
            if not isinstance(episode, Mapping):
                continue
            temporal_video = episode.get("temporal_video")
            judge_video = episode.get("judge_temporal_video")
            target_video = episode.get("target_temporal_video")
            states = _unit_states(root, episode)
            if source == "sustained" and isinstance(target_video, Mapping):
                keyframes = [
                    row
                    for row in target_video.get("keyframes") or []
                    if isinstance(row, Mapping) and row.get("file")
                ]
                media = _media_row(root, keyframes[-1].get("file")) if keyframes else None
                declared = episode.get("declared_units") or episode.get("unit_plan", {}).get("declared_units") or []
                unit_id = str((declared[0] if declared else {}).get("unit_id") or "")
                if media is not None:
                    states.append(
                        {
                            "role": "observed",
                            "unit_id": unit_id or None,
                            "label": str((declared[0] if declared else {}).get("label") or "持续运动观察状态"),
                            "status": "reached",
                            "media": media,
                            "runtime_valid": episode.get("runtime_valid", True),
                        }
                    )
            rows.append(
                {
                    "contract_id": contract_id,
                    "origin_contract_id": str(
                        episode.get("origin_contract_id") or ""
                    ),
                    "page": int(episode.get("page") or page_key),
                    "source": source,
                    "strategy_id": str(episode.get("strategy_id") or raw_bucket.get("strategy_id") or ""),
                    "source_span": str(
                        episode.get("source_span")
                        or (episode.get("unit_plan") or {}).get("source_span")
                        or ""
                    ),
                    "states": states,
                    "full_capture": (
                        _media_row(root, temporal_video.get("file"))
                        if isinstance(temporal_video, Mapping)
                        else None
                    ),
                    "judge_media": (
                        {
                            **(
                                _media_row(root, judge_video.get("file"))
                                or {"file": str(judge_video.get("file") or "")}
                            ),
                            "duration_s": judge_video.get("duration_s"),
                            "fps": judge_video.get("fps"),
                            "segment_map": list(judge_video.get("segment_map") or []),
                        }
                        if isinstance(judge_video, Mapping)
                        and judge_video.get("available") is True
                        else None
                    ),
                    "target_capture": (
                        _media_row(root, target_video.get("file"))
                        if isinstance(target_video, Mapping)
                        else None
                    ),
                    "action_timeline": (
                        list((episode.get("action_timeline") or {}).get("events") or [])
                        if isinstance(episode.get("action_timeline"), Mapping)
                        else []
                    ),
                }
            )
    return rows


def build_state_evidence_manifest(
    model_root: Path,
    *,
    deck_sha256: str,
    query_sha256: str = "",
    plan_sha256: str = "",
    state_plans: list[Mapping[str, Any]] | None = None,
    entry_trace: Mapping[str, Any],
    process_trace: Mapping[str, Any],
    interaction_trace: Mapping[str, Any],
    continuous_trace: Mapping[str, Any],
) -> Dict[str, Any]:


    pages: Dict[str, Any] = {}
    for page_key, entry in (entry_trace.get("pages") or {}).items():
        if not isinstance(entry, Mapping):
            continue
        pages[str(page_key)] = {
            "page": int(page_key),
            "baseline": _entry_baseline(model_root, entry),
            "contracts": [],
        }
    for source, trace in (
        ("process", process_trace),
        ("interaction", interaction_trace),
        ("sustained", continuous_trace),
    ):
        for contract in _contract_rows(model_root, trace, source=source):
            page_key = str(contract["page"])
            pages.setdefault(
                page_key,
                {
                    "page": int(contract["page"]),
                    "baseline": {
                        "state_id": "baseline",
                        "role": "baseline",
                        "status": "not_collected",
                    },
                    "contracts": [],
                },
            )
            pages[page_key]["contracts"].append(contract)
    for page in pages.values():
        page["contracts"].sort(
            key=lambda row: (row["strategy_id"], row["contract_id"])
        )
    for plan in state_plans or []:
        page_key = str(int(plan.get("page") or 0))
        page = pages.setdefault(
            page_key,
            {
                "page": int(plan.get("page") or 0),
                "baseline": {
                    "state_id": "baseline",
                    "role": "baseline",
                    "status": "not_collected",
                },
                "contracts": [],
            },
        )
        expected_units = {
            str(state.get("unit_id") or "")
            for state in plan.get("states") or []
            if isinstance(state, Mapping) and str(state.get("unit_id") or "")
        }
        group_id = str(plan.get("group_id") or "")
        strategy_id = str(plan.get("strategy_id") or "")

        def covers_expected_units(row: Mapping[str, Any]) -> bool:
            observed_units = {
                str(state.get("unit_id") or "")
                for state in row.get("states") or []
                if isinstance(state, Mapping) and str(state.get("unit_id") or "")
            }
            return not expected_units or expected_units.issubset(observed_units)

        matches = [
            row
            for row in page["contracts"]
            if covers_expected_units(row)
            and (
                group_id
                and group_id
                in {
                    str(row.get("contract_id") or ""),
                    str(row.get("origin_contract_id") or ""),
                }
            )
        ]
        if not matches:
            strategy_matches = [
                row
                for row in page["contracts"]
                if str(row.get("strategy_id") or "") == strategy_id
                and covers_expected_units(row)
            ]
            if len(strategy_matches) == 1:
                matches = strategy_matches
        source = matches[0] if len(matches) == 1 else None
        observed_states = list((source or {}).get("states") or [])
        fixed_states = []
        for expected in plan.get("states") or []:
            if not isinstance(expected, Mapping):
                continue
            role = str(expected.get("role") or "")
            unit_id = str(expected.get("unit_id") or "")
            if role == "baseline":
                observed = page["baseline"]
            else:
                candidates = [
                    state
                    for state in observed_states
                    if isinstance(state, Mapping)
                    and (not unit_id or str(state.get("unit_id") or "") == unit_id)
                    and (
                        str(state.get("role") or "") == role
                        or role in {"after", "stage", "settled", "observed"}
                        and str(state.get("role") or "") in {"after", "settled", "observed"}
                    )
                ]
                observed = candidates[-1] if candidates else None
            fixed_states.append(
                {
                    **dict(expected),
                    "status": str((observed or {}).get("status") or "not_reached"),
                    **(
                        {"media": dict(observed["media"])}
                        if isinstance((observed or {}).get("media"), Mapping)
                        else {}
                    ),
                    "runtime_valid": (observed or {}).get("runtime_valid"),
                    "source_evidence_state": (observed or {}).get("evidence_state"),
                    "source_unit_id": (observed or {}).get("unit_id"),
                    "episode_ids": list((observed or {}).get("episode_ids") or []),
                    "operation_identity": (observed or {}).get("operation_identity"),
                }
            )
        planned = {
            "contract_id": str(plan.get("group_id") or ""),
            "origin_contract_id": str(plan.get("group_id") or ""),
            "page": int(plan.get("page") or 0),
            "strategy_id": str(plan.get("strategy_id") or ""),
            "state_order": list(plan.get("state_order") or []),
            "states": fixed_states,
            "binding_status": "bound" if source is not None else "unresolved",
            "full_capture": (source or {}).get("full_capture"),
            "judge_media": (source or {}).get("judge_media"),
            "target_capture": (source or {}).get("target_capture"),
            "action_timeline": list((source or {}).get("action_timeline") or []),
        }
        page.setdefault("planned_contracts", []).append(planned)
    for page in pages.values():
        page["planned_contracts"] = sorted(
            page.get("planned_contracts") or [],
            key=lambda row: str(row.get("contract_id") or ""),
        )
    return {
        "schema_version": STATE_MANIFEST_SCHEMA_VERSION,
        "deck_sha256": deck_sha256,
        "query_sha256": query_sha256,
        "plan_sha256": plan_sha256,
        "pages": pages,
    }


_DEGRADE_STUB_TRACES: tuple[tuple[str, Dict[str, Any]], ...] = (
    ("navigation.json", {"pages": []}),
    ("entry_reveal_trace.json", {"pages": {}}),
    ("continuous_trace.json", {"pages": {}}),
    ("process_trace.json", {"pages": {}}),
    ("interaction_trace.json", {"pages": {}}),
)


def backfill_degraded_probe_evidence(
    model_root: Path,
    *,
    deck_sha256: str,
    query_sha256: str = "",
    plan_sha256: str = "",
    state_plans: "list[Mapping[str, Any]] | None" = None,
) -> list[str]:


    from dynamic_eval.evidence_runner import read_json, write_json

    probes = Path(model_root) / "probes"
    probes.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    for name, stub in _DEGRADE_STUB_TRACES:
        target = probes / name
        if not target.is_file():
            write_json(target, dict(stub))
            written.append(name)

    manifest_path = probes / "state_evidence_manifest.json"
    if not manifest_path.is_file():
        def _trace(name: str) -> Dict[str, Any]:
            path = probes / name
            return read_json(path) if path.is_file() else {"pages": {}}

        write_json(
            manifest_path,
            build_state_evidence_manifest(
                Path(model_root),
                deck_sha256=deck_sha256,
                query_sha256=query_sha256,
                plan_sha256=plan_sha256,
                state_plans=state_plans or [],
                entry_trace=_trace("entry_reveal_trace.json"),
                process_trace=_trace("process_trace.json"),
                interaction_trace=_trace("interaction_trace.json"),
                continuous_trace=_trace("continuous_trace.json"),
            ),
        )
        written.append("state_evidence_manifest.json")

    return written
