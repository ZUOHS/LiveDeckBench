from __future__ import annotations

import base64
import io
import math
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from PIL import Image, ImageChops, ImageStat


@dataclass(frozen=True)
class ScreencastFrame:
    received_at: float
    jpeg: bytes
    browser_timestamp: float | None


def formal_media_page_identity(
    *,
    expected_page: int,
    state: Mapping[str, Any],
    total_pages: int,
) -> Dict[str, Any]:


    def slide_page_candidates(slide: Mapping[str, Any]) -> List[int]:
        candidates: List[int] = []
        try:
            candidates.append(int(slide.get("data_slide")))
        except (TypeError, ValueError):
            pass
        active_id = str(slide.get("id") or "")


        id_match = re.search(
            r"(?:^|[-_])(?:[a-z]{1,6})?(\d+)$",
            active_id,
            re.IGNORECASE,
        )
        if id_match:
            candidates.append(int(id_match.group(1)))
        if not candidates and slide.get("identity_reliable"):
            try:
                candidates.append(int(slide.get("index")))
            except (TypeError, ValueError):
                pass
        return candidates

    active_rows = [
        dict(row)
        for row in state.get("activeSlideCandidates") or []
        if isinstance(row, Mapping)
    ]
    active = state.get("activeSlide")
    active_slide = (
        active_rows[0]
        if len(active_rows) == 1
        else dict(active)
        if not active_rows and isinstance(active, Mapping)
        else {}
    )
    active_candidates = [
        page
        for row in active_rows or ([active_slide] if active_slide else [])
        for page in slide_page_candidates(row)
    ]
    indicator_candidates: List[int] = []
    indicator = state.get("ind")
    if (
        isinstance(indicator, Sequence)
        and not isinstance(indicator, (str, bytes))
        and len(indicator) >= 2
    ):
        try:
            current, total = int(indicator[0]), int(indicator[1])
        except (TypeError, ValueError):
            pass
        else:
            if total == int(total_pages):
                indicator_candidates.append(current)


    observed = sorted(set(active_candidates or indicator_candidates))
    observed_page = observed[0] if len(observed) == 1 else None
    return {
        "expected_page": int(expected_page),
        "observed_page": observed_page,
        "active_slide_identity": {
            key: active_slide.get(key)
            for key in ("id", "data_slide", "index", "identity_reliable")
            if active_slide.get(key) not in (None, "")
        },
        "observed_page_candidates": observed,
        "matches": observed_page == int(expected_page),
    }


def bind_formal_media_page_identity(
    media: Dict[str, Any],
    *,
    expected_page: int,
    state: Mapping[str, Any],
    total_pages: int,
    navigation_verified: bool = False,
) -> Dict[str, Any]:


    identity = formal_media_page_identity(
        expected_page=expected_page,
        state=state,
        total_pages=total_pages,
    )
    if (
        not identity["matches"]
        and navigation_verified
        and not identity["observed_page_candidates"]
    ):
        identity["observed_page"] = int(expected_page)
        identity["matches"] = True
        identity["verification_origin"] = "verified_navigation_without_visible_page_marker"
    media["page_identity"] = identity
    media["expected_page"] = identity["expected_page"]
    media["observed_page"] = identity["observed_page"]
    media["active_slide_identity"] = identity["active_slide_identity"]
    media["page_identity_matches"] = identity["matches"]
    if not identity["matches"]:
        media["evidence_valid"] = False
        reasons = list(media.get("invalid_reasons") or [])
        if "formal_media_page_identity_mismatch" not in reasons:
            reasons.append("formal_media_page_identity_mismatch")
        media["invalid_reasons"] = reasons
    return identity


def source_timeline_stats(
    frames: Iterable[ScreencastFrame],
    *,
    origin: float,
    observation_duration_s: float,
) -> Dict[str, Any]:


    relative = sorted(
        max(0.0, frame.received_at - origin)
        for frame in frames
        if frame.received_at >= origin
    )
    unique = sorted({round(value, 4) for value in relative})
    gaps = [
        right - left
        for left, right in zip(unique, unique[1:])
    ]
    span = unique[-1] - unique[0] if len(unique) > 1 else 0.0
    return {
        "observation_duration_s": round(float(observation_duration_s), 4),
        "source_frame_count": len(relative),
        "unique_source_time_count": len(unique),
        "source_time_span_s": round(span, 4),
        "max_source_gap_s": round(max(gaps), 4) if gaps else None,
        "first_source_time_s": unique[0] if unique else None,
        "last_source_time_s": unique[-1] if unique else None,
    }


def _sample_frames(
    frames: Iterable[ScreencastFrame],
    *,
    origin: float,
    fps: int,
    duration_s: float,
    source_duration_s: float | None = None,
) -> tuple[List[ScreencastFrame], List[float]]:
    ordered = sorted(
        (frame for frame in frames if frame.received_at >= origin),
        key=lambda frame: frame.received_at,
    )
    if not ordered:
        return [], []
    count = max(1, int(math.ceil(max(0.1, duration_s) * max(1, fps))))
    source_duration = max(0.1, float(source_duration_s or duration_s))
    requested = [
        index * source_duration / max(1, count - 1)
        for index in range(count)
    ]
    relative = [max(0.0, frame.received_at - origin) for frame in ordered]
    selected: List[ScreencastFrame] = []
    cursor = 0
    for target in requested:
        while cursor + 1 < len(ordered) and relative[cursor] < target:
            cursor += 1
        if cursor > 0 and abs(relative[cursor - 1] - target) < abs(relative[cursor] - target):
            selected.append(ordered[cursor - 1])
        else:
            selected.append(ordered[cursor])
    return selected, requested


def _decoded_video_frames(path: Path) -> tuple[tuple[int, int], List[bytes]]:
    import imageio_ffmpeg

    reader = imageio_ffmpeg.read_frames(
        str(path),
        pix_fmt="rgb24",
        output_params=["-vsync", "0"],
    )
    try:
        metadata = next(reader)
        size = tuple(int(value) for value in metadata["size"])
        return (size[0], size[1]), list(reader)
    finally:
        reader.close()


def encoded_video_fidelity(
    source_frames: Sequence[ScreencastFrame],
    encoded_path: Path,
    *,
    crop_box: Sequence[float] | None = None,
    output_size: tuple[int, int] | None = None,
) -> Dict[str, Any]:


    if not source_frames:
        return {"status": "invalid", "reason": "no_source_frames"}
    try:
        decoded_size, decoded = _decoded_video_frames(encoded_path)
    except Exception as exc:
        return {
            "status": "invalid",
            "reason": f"decode_failed:{type(exc).__name__}:{str(exc)[:160]}",
        }
    if not decoded:
        return {"status": "invalid", "reason": "decoded_video_has_no_frames"}

    comparison_count = min(5, len(source_frames), len(decoded))
    source_positions = [
        round(index * (len(source_frames) - 1) / max(1, comparison_count - 1))
        for index in range(comparison_count)
    ]
    decoded_positions = [
        round(index * (len(decoded) - 1) / max(1, comparison_count - 1))
        for index in range(comparison_count)
    ]
    rows: List[Dict[str, Any]] = []
    for source_index, decoded_index in zip(source_positions, decoded_positions):
        source = Image.open(io.BytesIO(source_frames[source_index].jpeg)).convert("RGB")
        if crop_box is not None:
            source = _crop_image(source, crop_box)
        target_size = output_size or decoded_size
        target_size = (int(target_size[0] // 2 * 2), int(target_size[1] // 2 * 2))
        if source.size != target_size:
            source = source.resize(target_size, Image.Resampling.LANCZOS)
        encoded = Image.frombytes("RGB", decoded_size, decoded[decoded_index])
        if encoded.size != target_size:
            encoded = encoded.resize(target_size, Image.Resampling.LANCZOS)

        audit_size = (64, 36)
        source_small = source.resize(audit_size, Image.Resampling.BILINEAR)
        encoded_small = encoded.resize(audit_size, Image.Resampling.BILINEAR)
        difference = ImageChops.difference(source_small, encoded_small)
        normalized_rms = sum(ImageStat.Stat(difference).rms) / (3 * 255.0)
        source_variance = sum(ImageStat.Stat(source_small).var) / (3 * 255.0**2)
        encoded_variance = sum(ImageStat.Stat(encoded_small).var) / (3 * 255.0**2)
        structure_ratio = encoded_variance / max(source_variance, 1e-9)
        gross_structure_loss = (
            source_variance >= 0.0015
            and structure_ratio < 0.12
            and normalized_rms > 0.08
        )
        gross_frame_mismatch = normalized_rms > 0.30
        rows.append(
            {
                "source_index": source_index,
                "decoded_index": decoded_index,
                "normalized_rms": round(normalized_rms, 6),
                "source_spatial_variance": round(source_variance, 6),
                "decoded_spatial_variance": round(encoded_variance, 6),
                "structure_ratio": round(structure_ratio, 6),
                "mismatch": bool(gross_structure_loss or gross_frame_mismatch),
            }
        )
    mismatch_count = sum(bool(row["mismatch"]) for row in rows)
    status = "invalid" if mismatch_count >= math.ceil(len(rows) / 2) else "valid"
    return {
        "status": status,
        "reason": (
            "encoded_frames_diverge_from_browser_composite"
            if status == "invalid"
            else "source_and_encoded_frames_match"
        ),
        "comparison_count": len(rows),
        "mismatch_count": mismatch_count,
        "decoded_frame_count": len(decoded),
        "decoded_size": list(decoded_size),
        "comparisons": rows,
    }


def export_keyframes(
    frames: Iterable[ScreencastFrame],
    output_dir: Path,
    *,
    origin: float,
    requested_times_s: Iterable[float],
    filename_prefix: str,
    crop_box: Sequence[float] | None = None,
) -> List[Dict[str, Any]]:
    ordered = sorted(
        (frame for frame in frames if frame.received_at >= origin),
        key=lambda frame: frame.received_at,
    )
    if not ordered:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    relative = [max(0.0, frame.received_at - origin) for frame in ordered]
    rows: List[Dict[str, Any]] = []
    for index, requested in enumerate(requested_times_s):
        target = float(requested)
        nearest = min(range(len(ordered)), key=lambda position: abs(relative[position] - target))
        frame = ordered[nearest]
        path = output_dir / f"{filename_prefix}_{index}_{str(target).replace('.', 'p')}s.jpg"
        if crop_box is None:
            path.write_bytes(frame.jpeg)
        else:
            image = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
            image = _crop_image(image, crop_box)
            image.save(path, format="JPEG", quality=88)
        rows.append(
            {
                "file": path.name,
                "requested_time_s": round(target, 4),
                "source_time_s": round(relative[nearest], 4),
                "browser_timestamp": frame.browser_timestamp,
            }
        )
    return rows


def encode_mp4(
    frames: Iterable[ScreencastFrame],
    output: Path,
    *,
    origin: float,
    fps: int = 10,
    duration_s: float = 2.0,
    source_duration_s: float | None = None,
    crop_box: Sequence[float] | None = None,
    output_size: tuple[int, int] | None = None,
) -> Dict[str, Any]:
    selected, requested = _sample_frames(
        frames,
        origin=origin,
        fps=fps,
        duration_s=duration_s,
        source_duration_s=source_duration_s,
    )
    if not selected:
        return {"available": False, "reason": "no_screencast_frames"}

    try:
        import imageio_ffmpeg

        first = Image.open(io.BytesIO(selected[0].jpeg)).convert("RGB")
        if crop_box is not None:
            first = _crop_image(first, crop_box)
        target_size = output_size or first.size
        width = int(target_size[0] // 2 * 2)
        height = int(target_size[1] // 2 * 2)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio_ffmpeg.write_frames(
            str(output),
            (width, height),
            fps=max(1, fps),
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            quality=7,
            macro_block_size=2,
            ffmpeg_log_level="error",
        )
        writer.send(None)
        for row in selected:
            image = Image.open(io.BytesIO(row.jpeg)).convert("RGB")
            if crop_box is not None:
                image = _crop_image(image, crop_box)
            if image.size != (width, height):
                image = image.resize((width, height), Image.Resampling.LANCZOS)
            writer.send(image.tobytes())
        writer.close()
    except Exception as exc:
        output.unlink(missing_ok=True)
        return {"available": False, "reason": f"encode_failed:{type(exc).__name__}:{str(exc)[:180]}"}

    source_times = [round(max(0.0, row.received_at - origin), 4) for row in selected]
    fidelity = encoded_video_fidelity(
        selected,
        output,
        crop_box=crop_box,
        output_size=output_size,
    )
    result = {
        "available": True,
        "fps": max(1, fps),
        "duration_s": round(len(selected) / max(1, fps), 3),
        "sample_count": len(selected),
        "requested_times_s": [round(value, 4) for value in requested],
        "source_times_s": source_times,
        "width": width,
        "height": height,
        "codec": "h264/yuv420p",
        "size_bytes": output.stat().st_size,
        "source_crop": [round(float(value), 2) for value in crop_box] if crop_box else None,
        "encoding_fidelity": fidelity,
    }
    if fidelity["status"] != "valid":
        result["available"] = False
        result["evidence_valid"] = False
        result["reason"] = "encoded_media_fidelity_mismatch"
        result["invalid_reasons"] = ["encoded_media_fidelity_mismatch"]
    return result


def encode_mp4_segments(
    frames: Iterable[ScreencastFrame],
    output: Path,
    *,
    origin: float,
    segments: Sequence[Mapping[str, Any]],
    fps: int = 6,
) -> Dict[str, Any]:


    ordered = sorted(
        (frame for frame in frames if frame.received_at >= origin),
        key=lambda frame: frame.received_at,
    )
    if not ordered:
        return {"available": False, "reason": "no_screencast_frames"}
    chosen: List[ScreencastFrame] = []
    segment_map: List[Dict[str, Any]] = []
    judge_cursor = 0.0
    relative = [max(0.0, frame.received_at - origin) for frame in ordered]
    available_start = min(relative)
    available_end = max(relative)
    for index, raw in enumerate(segments):
        requested_start = max(0.0, float(raw.get("start_s") or 0.0))
        requested_end = max(
            requested_start,
            float(raw.get("end_s") or requested_start),
        )
        start = max(available_start, requested_start)
        end = min(available_end, requested_end)
        eligible = (
            [
                position
                for position, timestamp in enumerate(relative)
                if start <= timestamp <= end
            ]
            if end >= start
            else []
        )
        boundary_frame_snapped = False
        if not eligible:
            source_window_overlaps = (
                requested_start <= available_end and requested_end >= available_start
            )
            boundary_within_one_frame = min(
                abs(available_start - requested_end),
                abs(available_end - requested_start),
            ) <= 1.0 / max(1, fps)
            if source_window_overlaps or boundary_within_one_frame:
                target = (start + end) / 2.0
                eligible = [
                    min(
                        range(len(ordered)),
                        key=lambda position: abs(relative[position] - target),
                    )
                ]
                boundary_frame_snapped = True
            else:
                return {
                    "available": False,
                    "reason": "segment_source_window_unavailable",
                    "repackage_disposition": "needs_repackage",
                    "segment_id": str(
                        raw.get("segment_id") or f"segment-{index + 1}"
                    ),
                    "requested_source_range_s": [
                        round(requested_start, 4),
                        round(requested_end, 4),
                    ],
                    "available_source_range_s": [
                        round(available_start, 4),
                        round(available_end, 4),
                    ],
                }
        duration = max(1.0 / max(1, fps), end - start)
        count = max(1, int(math.ceil(duration * max(1, fps))))
        requested = [start + offset / max(1, fps) for offset in range(count)]
        for target in requested:
            nearest = min(
                eligible,
                key=lambda position: abs(relative[position] - target),
            )
            chosen.append(ordered[nearest])
        selected_times = [relative[position] for position in eligible]
        judge_end = judge_cursor + len(requested) / max(1, fps)
        segment_map.append(
            {
                "segment_id": str(raw.get("segment_id") or f"segment-{index + 1}"),
                "unit_id": raw.get("unit_id"),
                "unit_label": raw.get("unit_label"),
                "atom_id": raw.get("atom_id") or raw.get("unit_id"),
                "operation_id": raw.get("operation_id"),
                "episode_id": raw.get("episode_id"),
                "operation_identity": raw.get("operation_identity"),
                "declared_action": raw.get("declared_action"),
                "checkpoint_role": raw.get("checkpoint_role"),
                "action_sample_role": raw.get("action_sample_role"),
                "state_ids": list(raw.get("state_ids") or []),
                "diagnostic_role": raw.get("diagnostic_role"),
                "requested_source_range_s": [
                    round(requested_start, 4),
                    round(requested_end, 4),
                ],
                "source_range_s": [
                    round(min(selected_times), 4),
                    round(max(selected_times), 4),
                ],
                "judge_range_s": [round(judge_cursor, 4), round(judge_end, 4)],
                "boundary_frame_snapped": boundary_frame_snapped,
            }
        )
        judge_cursor = judge_end
    if not chosen:
        return {"available": False, "reason": "no_valid_segments"}
    result = encode_mp4(
        [
            ScreencastFrame(
                received_at=origin + index / max(1, fps),
                jpeg=frame.jpeg,
                browser_timestamp=frame.browser_timestamp,
            )
            for index, frame in enumerate(chosen)
        ],
        output,
        origin=origin,
        fps=fps,
        duration_s=len(chosen) / max(1, fps),
    )
    result["origin"] = "declared_action_response_segments"
    result["segment_map"] = segment_map
    result["source_frame_count"] = len(ordered)
    result["source_times_s"] = [
        round(max(0.0, frame.received_at - origin), 4) for frame in chosen
    ]
    keyframe_rows = []
    frame_cursor = 0
    for segment_index, segment in enumerate(segment_map):
        judge_start, judge_end = segment["judge_range_s"]
        segment_count = max(1, int(round((judge_end - judge_start) * max(1, fps))))
        positions = sorted({frame_cursor, frame_cursor + segment_count - 1})
        for role_index, position in enumerate(positions):
            position = min(max(0, position), len(chosen) - 1)
            role = "before" if role_index == 0 else "after"
            keyframe_path = output.with_name(
                f"{output.stem}_segment_{segment_index + 1}_{role}.jpg"
            )
            keyframe_path.write_bytes(chosen[position].jpeg)
            keyframe_rows.append(
                {
                    "file": keyframe_path.name,
                    "requested_time_s": round(position / max(1, fps), 4),
                    "source_time_s": round(
                        max(0.0, chosen[position].received_at - origin),
                        4,
                    ),
                    "segment_id": segment["segment_id"],
                    "unit_id": segment.get("unit_id"),
                    "checkpoint_roles": [role],
                }
            )
        frame_cursor += segment_count
    if len(keyframe_rows) == 2:
        midpoint = len(chosen) // 2
        keyframe_path = output.with_name(f"{output.stem}_mid.jpg")
        keyframe_path.write_bytes(chosen[midpoint].jpeg)
        keyframe_rows.insert(
            1,
            {
                "file": keyframe_path.name,
                "requested_time_s": round(midpoint / max(1, fps), 4),
                "source_time_s": round(
                    max(0.0, chosen[midpoint].received_at - origin),
                    4,
                ),
                "segment_id": segment_map[0]["segment_id"],
                "unit_id": segment_map[0].get("unit_id"),
                "checkpoint_roles": ["mid"],
            },
        )
    result["keyframes"] = keyframe_rows
    return result


def select_entry_judge_window(
    samples: Sequence[Mapping[str, Any]],
    *,
    pixel_deltas: Sequence[float],
    minimum_s: float = 1.5,
    maximum_s: float = 4.0,
    settle_tail_s: float = 0.4,
) -> Dict[str, Any]:


    blocking_times = [
        float(sample.get("sample_elapsed_s") or 0.0)
        for sample in samples
        if int(sample.get("blocking_information_animation_count") or 0) > 0
    ]
    settle_boundary_times = [
        float(sample.get("sample_elapsed_s") or 0.0)
        for sample in samples
        if sample.get("information_settle_boundary") is True
    ]
    visibility_times: List[float] = []
    previous_visibility = None
    has_declared_visibility = False
    for sample in samples:
        rows = sample.get("target_visibility") or []
        if rows:
            has_declared_visibility = True
        signature = tuple(
            (
                str(row.get("target") or ""),
                bool(row.get("visible")),
            )
            for row in rows
            if isinstance(row, Mapping)
        )
        if previous_visibility is not None and signature != previous_visibility:
            visibility_times.append(
                float(sample.get("sample_elapsed_s") or 0.0)
            )
        previous_visibility = signature
    unresolved_motion = bool(
        not has_declared_visibility
        and any(float(delta) >= 0.002 for delta in pixel_deltas)
        and not blocking_times
    )
    if unresolved_motion:
        return {
            "duration_s": float(maximum_s),
            "settle_rule": "full_observation_window_unattributed_canvas_or_timer_motion",
            "fallback": True,
        }
    last_information_time = max(
        [0.0, *blocking_times, *visibility_times, *settle_boundary_times]
    )
    duration = min(
        float(maximum_s),
        max(float(minimum_s), last_information_time + float(settle_tail_s)),
    )
    return {
        "duration_s": round(duration, 4),
        "settle_rule": (
            "last_finite_information_track_or_declared_visibility_"
            "transition_plus_0.4s_tail"
        ),
        "fallback": False,
    }


def classify_trusted_action_page_transition(
    *,
    before_identity: Mapping[str, Any],
    after_identity: Mapping[str, Any],
    action_delivery_verified: bool,
    target_nav_like: bool,
) -> str:


    if (
        before_identity.get("matches") is True
        and after_identity.get("matches") is False
        and action_delivery_verified
        and not target_nav_like
    ):
        return "model_caused_misnavigation_scoreable_negative"
    if after_identity.get("matches") is False:
        return "evaluator_invalid_page_contamination"
    return "page_identity_preserved"


def _crop_image(image: Image.Image, crop_box: Sequence[float]) -> Image.Image:
    if len(crop_box) != 4:
        raise ValueError("crop_box must be [x, y, width, height]")
    x, y, width, height = (float(value) for value in crop_box)
    left = max(0, min(image.width - 1, int(round(x))))
    top = max(0, min(image.height - 1, int(round(y))))
    right = max(left + 1, min(image.width, int(round(x + width))))
    bottom = max(top + 1, min(image.height, int(round(y + height))))
    return image.crop((left, top, right, bottom))


class TemporalScreencast:


    def __init__(self, cdp_session: Any) -> None:
        self._cdp = cdp_session
        self._frames: List[ScreencastFrame] = []
        self._started = False
        self._origin = 0.0
        self._handler = None
        self._minimum_browser_timestamp: float | None = None
        self._browser_clock_origin: float | None = None
        self._monotonic_clock_origin: float | None = None
        self._accept_screencast_frames = True
        self._origin_on_next_frame = False
        self._origin_frame_captured = False


        self._first_screencast_frame_seen = False

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def frames_snapshot(self) -> List[ScreencastFrame]:


        return sorted(
            self._frames,
            key=lambda frame: (
                float(frame.browser_timestamp)
                if frame.browser_timestamp is not None
                else float("inf"),
                frame.received_at,
            ),
        )

    @property
    def origin(self) -> float:
        return self._origin

    @property
    def origin_frame_captured(self) -> bool:
        return self._origin_frame_captured

    def use_next_frame_as_origin(self) -> None:


        self._origin_on_next_frame = True
        self._origin_frame_captured = False

    def _current_browser_timestamp(self) -> float:
        metrics = self._cdp.send("Performance.getMetrics").get("metrics") or []
        try:
            return next(
                float(row["value"])
                for row in metrics
                if row.get("name") == "Timestamp"
            )
        except (StopIteration, TypeError, ValueError, KeyError) as exc:
            raise RuntimeError("browser Timestamp metric is unavailable") from exc

    def _browser_clock_received_at(
        self,
        browser_timestamp: float | None,
        *,
        fallback: float | None = None,
    ) -> float:
        if (
            browser_timestamp is not None
            and self._browser_clock_origin is not None
            and self._monotonic_clock_origin is not None
        ):
            return self._monotonic_clock_origin + (
                float(browser_timestamp) - self._browser_clock_origin
            )
        return float(fallback if fallback is not None else time.monotonic())

    def _capture_boundary_frame(
        self,
        *,
        browser_timestamp: float | None = None,
    ) -> ScreencastFrame | None:


        try:
            if browser_timestamp is None and self._browser_clock_origin is not None:
                browser_timestamp = self._current_browser_timestamp()
            result = self._cdp.send(
                "Page.captureScreenshot",
                {
                    "format": "jpeg",
                    "quality": 84,
                    "fromSurface": True,
                    "captureBeyondViewport": False,
                },
            )
            payload = base64.b64decode(result.get("data") or "")
            if payload:
                frame = ScreencastFrame(
                    received_at=self._browser_clock_received_at(browser_timestamp),
                    jpeg=payload,
                    browser_timestamp=browser_timestamp,
                )
                self._frames.append(frame)
                return frame
        except Exception:
            pass
        return None

    def start(self) -> None:
        if self._started or os.environ.get("DYNAMIC_EVAL_TEMPORAL_VIDEO", "1") == "0":
            return

        self._minimum_browser_timestamp = None
        self._browser_clock_origin = None
        self._monotonic_clock_origin = None

        def on_frame(params: Dict[str, Any]) -> None:
            try:
                metadata = params.get("metadata") or {}
                timestamp = metadata.get("timestamp")
                browser_timestamp = float(timestamp) if timestamp is not None else None


                self._first_screencast_frame_seen = True
                if not self._accept_screencast_frames:
                    return
                if (
                    self._minimum_browser_timestamp is not None
                    and (
                        browser_timestamp is None
                        or browser_timestamp < self._minimum_browser_timestamp
                    )
                ):
                    return
                received_at = self._browser_clock_received_at(browser_timestamp)
                if self._origin_on_next_frame:
                    self._frames.clear()
                    self._origin = received_at
                    self._origin_on_next_frame = False
                    self._origin_frame_captured = True
                    self._minimum_browser_timestamp = None
                    if browser_timestamp is not None:
                        self._browser_clock_origin = browser_timestamp
                        self._monotonic_clock_origin = received_at
                    else:
                        self._browser_clock_origin = None
                        self._monotonic_clock_origin = None
                self._frames.append(
                    ScreencastFrame(
                        received_at=received_at,
                        jpeg=base64.b64decode(params.get("data") or ""),
                        browser_timestamp=browser_timestamp,
                    )
                )
            finally:
                self._cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})

        self._cdp.on("Page.screencastFrame", on_frame)
        self._handler = on_frame
        self._cdp.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 84, "maxWidth": 1280, "maxHeight": 720, "everyNthFrame": 1},
        )
        self._started = True


        arm_deadline = time.monotonic() + float(
            os.environ.get("DYNAMIC_EVAL_SCREENCAST_ARM_TIMEOUT_S", "5")
        )
        while not self._first_screencast_frame_seen and time.monotonic() < arm_deadline:
            try:
                self._cdp.send("Performance.getMetrics")
            except Exception:
                pass
            time.sleep(0.01)
        self._origin = time.monotonic()
        self._capture_boundary_frame()

    def mark_origin(self, value: float | None = None) -> None:
        self._origin = float(value if value is not None else time.monotonic())

    def reset_timeline(self, value: float | None = None) -> float:


        self._frames.clear()
        self.mark_origin(value)
        return self._origin

    def reset_to_current_boundary(self, value: float | None = None) -> float:


        self._accept_screencast_frames = False
        try:
            self._frames.clear()
            self.mark_origin(value)


            self._minimum_browser_timestamp = None
            self._browser_clock_origin = None
            self._monotonic_clock_origin = None
            self._capture_boundary_frame(browser_timestamp=None)
        finally:
            self._accept_screencast_frames = True
        return self._origin

    def retain_from_origin(self, value: float) -> float:


        origin = float(value)
        self._frames = [frame for frame in self._frames if frame.received_at >= origin]
        self.mark_origin(origin)
        if not self._frames:
            self._capture_boundary_frame()
        return self._origin

    def retain_from_first_frame_at_or_after(self, value: float) -> float:


        lower_bound = float(value)
        retained = [frame for frame in self._frames if frame.received_at >= lower_bound]
        if not retained:
            self._frames.clear()
            self._capture_boundary_frame()
            retained = list(self._frames)
        if not retained:
            self.mark_origin(time.monotonic())
            return self._origin
        self._frames = retained
        self.mark_origin(retained[0].received_at)
        return self._origin

    def retain_from_first_browser_frame_at_or_after(
        self,
        browser_timestamp: float,
        *,
        fallback_received_at: float | None = None,
    ) -> float:


        _ = fallback_received_at
        boundary = float(browser_timestamp)
        current_browser_timestamp = self._current_browser_timestamp()
        current_monotonic = time.monotonic()
        if current_browser_timestamp < boundary:
            raise RuntimeError(
                "browser Timestamp precedes the requested compositor boundary"
            )

        self._accept_screencast_frames = False
        try:
            retained = sorted(
                (
                    frame
                    for frame in self._frames
                    if frame.browser_timestamp is not None
                    and float(frame.browser_timestamp) >= boundary
                ),
                key=lambda frame: float(frame.browser_timestamp or 0.0),
            )
            effective_boundary = boundary
            monotonic_origin = current_monotonic - (
                current_browser_timestamp - effective_boundary
            )

            self._browser_clock_origin = effective_boundary
            self._monotonic_clock_origin = monotonic_origin
            self._minimum_browser_timestamp = effective_boundary
            self.mark_origin(monotonic_origin)

            if retained:
                self._frames = sorted(
                    (
                        ScreencastFrame(
                            received_at=self._browser_clock_received_at(
                                float(frame.browser_timestamp)
                            ),
                            jpeg=frame.jpeg,
                            browser_timestamp=float(frame.browser_timestamp),
                        )
                        for frame in retained
                    ),
                    key=lambda frame: float(frame.browser_timestamp or 0.0),
                )
            else:
                self._frames.clear()
                self._origin_frame_captured = False
                raise RuntimeError(
                    "no source screencast frame at or after the requested browser boundary"
                )
            self._origin_frame_captured = True
        finally:
            self._accept_screencast_frames = True
        return self._origin

    def retain_from_first_recorded_browser_frame_at_or_after(
        self,
        browser_timestamp: float,
    ) -> float:


        boundary = float(browser_timestamp)
        retained = sorted(
            (
                frame
                for frame in self._frames
                if frame.browser_timestamp is not None
                and float(frame.browser_timestamp) >= boundary
            ),
            key=lambda frame: float(frame.browser_timestamp or 0.0),
        )
        if not retained:
            raise RuntimeError(
                "no source screencast frame at or after the requested browser boundary"
            )
        first = retained[0]
        first_browser_timestamp = float(first.browser_timestamp)
        self._frames = retained
        self._browser_clock_origin = first_browser_timestamp
        self._monotonic_clock_origin = first.received_at
        self._minimum_browser_timestamp = first_browser_timestamp
        self.mark_origin(first.received_at)
        self._origin_frame_captured = True
        return self._origin

    def capture_current_browser_frame(self) -> ScreencastFrame | None:


        return self._capture_boundary_frame(
            browser_timestamp=self._current_browser_timestamp()
        )

    def retain_from_first_visual_change_after(
        self,
        received_at: float,
        *,
        reference_jpeg: bytes,
        minimum_normalized_rms: float = 0.002,
    ) -> tuple[float, float | None]:


        lower_bound = float(received_at)
        try:
            reference = Image.open(io.BytesIO(reference_jpeg)).convert("RGB")
            reference = reference.resize((64, 36), Image.Resampling.BILINEAR)
        except Exception:
            return self.retain_from_first_frame_at_or_after(lower_bound), None
        ordered = sorted(self._frames, key=lambda frame: frame.received_at)
        boundary_frame = None
        boundary_delta = None
        for frame in ordered:
            if frame.received_at < lower_bound:
                continue
            try:
                candidate = Image.open(io.BytesIO(frame.jpeg)).convert("RGB")
                candidate = candidate.resize((64, 36), Image.Resampling.BILINEAR)
                difference = ImageChops.difference(reference, candidate)
                normalized_rms = sum(ImageStat.Stat(difference).rms) / (3 * 255.0)
            except Exception:
                continue
            if normalized_rms >= float(minimum_normalized_rms):
                boundary_frame = frame
                boundary_delta = normalized_rms
                break
        if boundary_frame is None:
            return self.retain_from_first_frame_at_or_after(lower_bound), None
        self._frames = [
            frame for frame in ordered if frame.received_at >= boundary_frame.received_at
        ]
        self.mark_origin(boundary_frame.received_at)
        return self._origin, boundary_delta

    def capture_boundary_frame(self) -> None:


        self._capture_boundary_frame()

    def restart_at_current_composite(self) -> float:


        if not self._started:
            self.start()
            return self._origin
        try:
            self._cdp.send("Page.stopScreencast")
        finally:
            self._started = False
            if self._handler is not None:
                try:
                    self._cdp.remove_listener("Page.screencastFrame", self._handler)
                except Exception:
                    pass
                self._handler = None
        self._frames.clear()
        self.start()
        return self._origin

    def discard(self) -> None:


        if self._started:
            try:
                self._cdp.send("Page.stopScreencast")
            except Exception:
                pass
        self._started = False
        if self._handler is not None:
            try:
                self._cdp.remove_listener("Page.screencastFrame", self._handler)
            except Exception:
                pass
        self._handler = None
        self._frames.clear()
        self._minimum_browser_timestamp = None
        self._browser_clock_origin = None
        self._monotonic_clock_origin = None
        self._accept_screencast_frames = False
        self._origin_on_next_frame = False
        self._origin_frame_captured = False

    def stop_and_encode(
        self,
        output: Path,
        *,
        fps: int = 10,
        duration_s: float = 2.0,
        source_duration_s: float | None = None,
        keyframe_dir: Path | None = None,
        keyframe_times_s: Iterable[float] = (),
        keyframe_prefix: str = "entry_keyframe",
        origin_label: str = "page_entry_trigger",
    ) -> Dict[str, Any]:
        if not self._started:
            return {"available": False, "reason": "temporal_video_disabled"}
        self._capture_boundary_frame()
        try:
            self._cdp.send("Page.stopScreencast")
        except Exception as exc:
            return {"available": False, "reason": f"stop_failed:{type(exc).__name__}:{str(exc)[:180]}"}
        finally:
            self._started = False
            if self._handler is not None:
                try:
                    self._cdp.remove_listener("Page.screencastFrame", self._handler)
                except Exception:
                    pass
                self._handler = None
        relative_source_times = [
            frame.received_at - self._origin
            for frame in self._frames
            if frame.received_at >= self._origin
        ]
        source_duration = float(source_duration_s or duration_s)
        if relative_source_times and min(relative_source_times) > source_duration:
            return {
                "available": False,
                "reason": "source_window_not_covered",
                "duration_s": float(duration_s),
                "source_duration_s": source_duration,
                "first_source_time_s": round(min(relative_source_times), 4),
                "source_frame_count": len(relative_source_times),
            }
        result = encode_mp4(
            self._frames,
            output,
            origin=self._origin,
            fps=fps,
            duration_s=duration_s,
            source_duration_s=source_duration,
        )
        if result.get("available") and source_duration > float(duration_s) + 1e-6:
            source_requested = list(result.get("requested_times_s") or [])
            result["source_requested_times_s"] = source_requested
            result["requested_times_s"] = [
                round(index / max(1, fps), 4)
                for index in range(len(source_requested))
            ]
            result["time_compression"] = {
                "source_duration_s": round(source_duration, 4),
                "playback_duration_s": round(float(duration_s), 4),
                "speed_factor": round(source_duration / max(0.1, float(duration_s)), 4),
            }
        result.update(
            source_timeline_stats(
                self._frames,
                origin=self._origin,
                observation_duration_s=source_duration,
            )
        )
        result["origin"] = origin_label
        if keyframe_dir is not None:
            result["keyframes"] = export_keyframes(
                self._frames,
                keyframe_dir,
                origin=self._origin,
                requested_times_s=keyframe_times_s,
                filename_prefix=keyframe_prefix,
            )
            if source_duration > float(duration_s) + 1e-6:
                rows = result["keyframes"]
                for index, row in enumerate(rows):
                    row["source_requested_time_s"] = row.get("requested_time_s")
                    row["requested_time_s"] = round(
                        index * float(duration_s) / max(1, len(rows) - 1), 4
                    )
        return result

    def encode_captured_region(
        self,
        output: Path,
        *,
        crop_box: Sequence[float],
        fps: int,
        duration_s: float,
        keyframe_dir: Path,
        keyframe_times_s: Iterable[float],
        keyframe_prefix: str,
        origin_label: str,
        output_size: tuple[int, int] = (1280, 720),
    ) -> Dict[str, Any]:


        result = encode_mp4(
            self._frames,
            output,
            origin=self._origin,
            fps=fps,
            duration_s=duration_s,
            crop_box=crop_box,
            output_size=output_size,
        )
        result["source_frame_count"] = len(self._frames)
        result["origin"] = origin_label
        result["keyframes"] = export_keyframes(
            self._frames,
            keyframe_dir,
            origin=self._origin,
            requested_times_s=keyframe_times_s,
            filename_prefix=keyframe_prefix,
            crop_box=crop_box,
        )
        return result
