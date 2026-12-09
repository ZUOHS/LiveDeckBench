from __future__ import annotations

import hashlib
import io
import json
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Protocol, Sequence

from PIL import Image, ImageChops, ImageStat

MOTION_SEMANTICS_SCHEMA_VERSION = "novapptbench_motion_semantics_evidence_v1"
MOTION_ACTION_TIMELINE_SCHEMA_VERSION = "novapptbench_motion_action_timeline_v1"
SUPPORTED_STRATEGIES = {
    "animation.sustained_semantic",
    "animation.state_transition",
    "animation.data_morph",
    "animation.local_emphasis",
}
ALLOWED_ROI_ROLES = {"target", "reference", "context", "invariant"}
ALLOWED_PHASES = {"before", "trigger", "middle", "after", "observation", "checkpoint"}
DEFAULT_STATE_ATTRIBUTES = (
    "data-state",
    "data-status",
    "data-checkpoint",
    "data-phase",
    "aria-current",
    "aria-expanded",
    "aria-pressed",
    "aria-selected",
    "aria-checked",
)


class MotionEvidencePlanError(ValueError):
    pass


class LocatorLike(Protocol):
    def count(self) -> int: ...

    def evaluate(self, expression: str, arg: Any = None) -> Any: ...

    def screenshot(self, **kwargs: Any) -> bytes: ...


class PageLike(Protocol):
    @property
    def url(self) -> str: ...

    @property
    def main_frame(self) -> Any: ...

    def locator(self, selector: str) -> LocatorLike: ...

    def wait_for_timeout(self, timeout: float) -> None: ...

    def screenshot(self, **kwargs: Any) -> bytes: ...

    def on(self, event: str, callback: Callable[..., None]) -> None: ...

    def remove_listener(self, event: str, callback: Callable[..., None]) -> None: ...


Trigger = Callable[[], Mapping[str, Any] | None]
ArtifactWriter = Callable[[str, str, bytes], str]


@dataclass(frozen=True)
class RoiSpec:


    name: str
    selector: str
    role: str
    state_attributes: tuple[str, ...] = DEFAULT_STATE_ATTRIBUTES
    tracked_descendants: tuple[str, ...] = ()
    required: bool = True

    def validated(self) -> "RoiSpec":
        name = self.name.strip()
        selector = self.selector.strip()
        role = self.role.strip()
        if not name:
            raise MotionEvidencePlanError("ROI name must not be empty")
        if not selector:
            raise MotionEvidencePlanError(f"ROI {name!r} needs an explicit selector")
        if role not in ALLOWED_ROI_ROLES:
            raise MotionEvidencePlanError(f"ROI {name!r} has unsupported role {role!r}")
        attributes = tuple(dict.fromkeys(value.strip() for value in self.state_attributes if value.strip()))
        descendants = tuple(dict.fromkeys(value.strip() for value in self.tracked_descendants if value.strip()))
        return replace(
            self,
            name=name,
            selector=selector,
            role=role,
            state_attributes=attributes,
            tracked_descendants=descendants,
        )


@dataclass(frozen=True)
class SamplePoint:


    label: str
    offset_ms: int
    phase: str
    checkpoint: str | None = None

    def validated(self) -> "SamplePoint":
        label = self.label.strip()
        phase = self.phase.strip()
        checkpoint = self.checkpoint.strip() if self.checkpoint else None
        if not label:
            raise MotionEvidencePlanError("sample label must not be empty")
        if self.offset_ms < 0:
            raise MotionEvidencePlanError(f"sample {label!r} has a negative offset")
        if phase not in ALLOWED_PHASES:
            raise MotionEvidencePlanError(f"sample {label!r} has unsupported phase {phase!r}")
        if phase == "checkpoint" and not checkpoint:
            raise MotionEvidencePlanError(f"checkpoint sample {label!r} needs a checkpoint name")
        return replace(self, label=label, phase=phase, checkpoint=checkpoint)


@dataclass(frozen=True)
class MorphCheckpoint:
    name: str
    offset_ms: int
    expected_state: str | None = None

    def validated(self) -> "MorphCheckpoint":
        name = self.name.strip()
        expected_state = self.expected_state.strip() if self.expected_state else name
        if not name:
            raise MotionEvidencePlanError("morph checkpoint name must not be empty")
        if self.offset_ms < 0:
            raise MotionEvidencePlanError(f"checkpoint {name!r} has a negative offset")
        return replace(self, name=name, expected_state=expected_state)


@dataclass
class _CapturedSample:
    payload: dict[str, Any]
    pixels: dict[str, bytes]
    captured_at: float


class _RuntimeRecorder:
    def __init__(self, page: PageLike) -> None:
        self.page = page
        self.origin = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self._listeners: list[tuple[str, Callable[..., None]]] = []

    def _append(self, kind: str, message: str, **fields: Any) -> None:
        self.events.append(
            {
                "kind": kind,
                "relative_time_ms": _round((time.monotonic() - self.origin) * 1000, 1),
                "message": message[:1000],
                **fields,
            }
        )

    def start(self) -> None:
        def on_page_error(error: Any) -> None:
            self._append("page_error", str(error))

        def on_console(message: Any) -> None:
            if str(getattr(message, "type", "")) == "error":
                self._append("console_error", str(getattr(message, "text", message)))

        def on_navigation(frame: Any) -> None:
            try:
                is_main_frame = frame == self.page.main_frame
            except Exception:
                is_main_frame = False
            if is_main_frame:
                self._append("main_frame_navigation", str(getattr(frame, "url", "")))

        for event, callback in (
            ("pageerror", on_page_error),
            ("console", on_console),
            ("framenavigated", on_navigation),
        ):
            self.page.on(event, callback)
            self._listeners.append((event, callback))

    def stop(self) -> None:
        for event, callback in self._listeners:
            try:
                self.page.remove_listener(event, callback)
            except Exception:
                continue
        self._listeners.clear()


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _sha256(value: str | bytes) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(raw).hexdigest()


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return {"unserializable_type": type(value).__name__, "repr": repr(value)[:500]}
    return value


def _pixel_summary(png: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(png)) as source:
        rgba = source.convert("RGBA")
        rgb = rgba.convert("RGB")
        luma = rgb.convert("L")
        rgb_stat = ImageStat.Stat(rgb)
        luma_stat = ImageStat.Stat(luma)
        alpha = rgba.getchannel("A")
        alpha_histogram = alpha.histogram()
        pixel_count = rgba.width * rgba.height
        return {
            "sha256": _sha256(png),
            "width_px": rgba.width,
            "height_px": rgba.height,
            "pixel_count": pixel_count,
            "mean_rgb": [_round(value) for value in rgb_stat.mean],
            "rms_rgb": [_round(value) for value in rgb_stat.rms],
            "luma_mean": _round(luma_stat.mean[0]),
            "luma_stddev": _round(luma_stat.stddev[0]),
            "non_opaque_pixel_count": sum(alpha_histogram[:-1]),
        }


def _pixel_delta(before_png: bytes | None, after_png: bytes | None) -> dict[str, Any] | None:
    if before_png is None or after_png is None:
        return None
    with Image.open(io.BytesIO(before_png)) as before_source, Image.open(io.BytesIO(after_png)) as after_source:
        before = before_source.convert("RGB")
        after = after_source.convert("RGB")
        if before.size != after.size:
            return {
                "comparable": False,
                "reason": "pixel_dimensions_changed",
                "before_size_px": list(before.size),
                "after_size_px": list(after.size),
            }
        difference = ImageChops.difference(before, after)
        stat = ImageStat.Stat(difference)
        red, green, blue = difference.split()
        any_channel_delta = ImageChops.lighter(ImageChops.lighter(red, green), blue)
        changed_pixel_count = sum(any_channel_delta.histogram()[1:])
        pixel_count = before.width * before.height
        return {
            "comparable": True,
            "changed_pixel_count_exact": changed_pixel_count,
            "changed_pixel_ratio_exact": _round(changed_pixel_count / pixel_count, 6) if pixel_count else 0.0,
            "mean_absolute_rgb": [_round(value) for value in stat.mean],
            "rms_rgb": [_round(value) for value in stat.rms],
            "max_channel_delta": [int(high) for _low, high in difference.getextrema()],
        }


_ROI_EVALUATE_SCRIPT = r"""
(element, options) => {
  const round = value => Math.round(Number(value) * 1000) / 1000;
  const rectObject = node => {
    const rect = node.getBoundingClientRect();
    return {x: round(rect.x), y: round(rect.y), width: round(rect.width), height: round(rect.height)};
  };
  const stateFor = node => {
    const result = {};
    for (const name of options.stateAttributes) result[name] = node.getAttribute(name);
    return result;
  };
  const identityFor = node => ({
    tag: node.tagName.toLowerCase(),
    id: node.id || null,
    role: node.getAttribute('role'),
    data_entity: node.getAttribute('data-entity'),
    data_series: node.getAttribute('data-series'),
    data_key: node.getAttribute('data-key')
  });
  const styleFor = node => {
    const style = getComputedStyle(node);
    return {
      display: style.display,
      visibility: style.visibility,
      opacity: style.opacity,
      transform: style.transform,
      filter: style.filter,
      color: style.color,
      background_color: style.backgroundColor,
      border_color: style.borderColor
    };
  };
  const animations = element.getAnimations({subtree: false}).map(animation => {
    const effect = animation.effect;
    const timing = effect && effect.getComputedTiming ? effect.getComputedTiming() : {};
    return {
      id: animation.id || null,
      play_state: animation.playState,
      current_time_ms: animation.currentTime == null ? null : round(animation.currentTime),
      progress: timing.progress == null ? null : round(timing.progress),
      duration_ms: typeof timing.duration === 'number' ? round(timing.duration) : timing.duration || null
    };
  });
  const descendants = options.trackedDescendants.map(selector => {
    const nodes = [...element.querySelectorAll(selector)];
    return {
      selector,
      count: nodes.length,
      items: nodes.map((node, index) => ({
        index,
        identity: identityFor(node),
        bbox: rectObject(node),
        state_attributes: stateFor(node),
        style: styleFor(node)
      }))
    };
  });
  const text = (element.innerText || element.textContent || '').replace(/\s+/g, ' ').trim();
  const style = getComputedStyle(element);
  const bbox = rectObject(element);
  const browserVisible = typeof element.checkVisibility !== 'function' || element.checkVisibility({
    checkOpacity: true,
    checkVisibilityCSS: true
  });
  return {
    identity: identityFor(element),
    bbox,
    visible: browserVisible && bbox.width > 0 && bbox.height > 0 &&
      style.display !== 'none' && style.visibility !== 'hidden' && Number(style.opacity) > 0,
    state_attributes: stateFor(element),
    class_tokens: [...element.classList].sort(),
    text,
    outer_html: element.outerHTML,
    style: styleFor(element),
    animations,
    tracked_descendants: descendants
  };
}
"""


_PAGE_IDENTITY_SCRIPT = r"""
(element) => {
  const style = getComputedStyle(element);
  const rect = element.getBoundingClientRect();
  const text = (element.innerText || element.textContent || '').replace(/\s+/g, ' ').trim();
  const browserVisible = typeof element.checkVisibility !== 'function' || element.checkVisibility({
    checkOpacity: true,
    checkVisibilityCSS: true
  });
  return {
    id: element.id || null,
    tag: element.tagName.toLowerCase(),
    class_tokens: [...element.classList].sort(),
    data_slide: element.getAttribute('data-slide'),
    data_page: element.getAttribute('data-page'),
    data_index: element.getAttribute('data-index'),
    aria_label: element.getAttribute('aria-label'),
    visible: browserVisible && rect.width > 0 && rect.height > 0 &&
      style.display !== 'none' && style.visibility !== 'hidden' && Number(style.opacity) > 0,
    bbox: {
      x: Math.round(rect.x * 1000) / 1000,
      y: Math.round(rect.y * 1000) / 1000,
      width: Math.round(rect.width * 1000) / 1000,
      height: Math.round(rect.height * 1000) / 1000
    },
    text
  };
}
"""


def _capture_page_identity(page: PageLike, selector: str) -> dict[str, Any]:
    try:
        locator = page.locator(selector)
        count = locator.count()
    except Exception as exc:
        return {
            "valid": False,
            "selector": selector,
            "count": None,
            "error": f"{type(exc).__name__}: {exc}",
            "url": str(getattr(page, "url", "")),
        }
    if count != 1:
        return {
            "valid": False,
            "selector": selector,
            "count": count,
            "error": "page_identity_selector_not_unique",
            "url": str(getattr(page, "url", "")),
        }
    try:
        raw = locator.evaluate(_PAGE_IDENTITY_SCRIPT)
        text = str(raw.pop("text", ""))
        raw["text_sha256"] = _sha256(text)
        raw["text_excerpt"] = text[:240]
        raw["selector"] = selector
        raw["count"] = count
        raw["url"] = str(getattr(page, "url", ""))
        raw["valid"] = bool(raw.get("visible"))
        key_source = {
            key: raw.get(key)
            for key in ("url", "id", "tag", "class_tokens", "data_slide", "data_page", "data_index", "aria_label")
        }
        raw["identity_key"] = _sha256(json.dumps(key_source, sort_keys=True, ensure_ascii=False))
        return raw
    except Exception as exc:
        return {
            "valid": False,
            "selector": selector,
            "count": count,
            "error": f"{type(exc).__name__}: {exc}",
            "url": str(getattr(page, "url", "")),
        }


def capture_roi_sample(page: PageLike, spec: RoiSpec) -> tuple[dict[str, Any], bytes | None]:


    spec = spec.validated()
    try:
        locator = page.locator(spec.selector)
        count = locator.count()
    except Exception as exc:
        return (
            {
                "valid": False,
                "name": spec.name,
                "role": spec.role,
                "selector": spec.selector,
                "count": None,
                "error": f"{type(exc).__name__}: {exc}",
            },
            None,
        )
    if count != 1:
        return (
            {
                "valid": False,
                "name": spec.name,
                "role": spec.role,
                "selector": spec.selector,
                "count": count,
                "error": "roi_selector_not_unique",
            },
            None,
        )
    try:
        raw = locator.evaluate(
            _ROI_EVALUATE_SCRIPT,
            {"stateAttributes": list(spec.state_attributes), "trackedDescendants": list(spec.tracked_descendants)},
        )
    except Exception as exc:
        return (
            {
                "valid": False,
                "name": spec.name,
                "role": spec.role,
                "selector": spec.selector,
                "count": count,
                "error": f"{type(exc).__name__}: {exc}",
            },
            None,
        )

    text = str(raw.pop("text", ""))
    outer_html = str(raw.pop("outer_html", ""))
    element_visible = bool(raw.get("visible"))
    payload = {
        "valid": element_visible,
        "name": spec.name,
        "role": spec.role,
        "selector": spec.selector,
        "count": count,
        **raw,
        "text_sha256": _sha256(text),
        "text_excerpt": text[:240],
        "outer_html_sha256": _sha256(outer_html),
    }
    if not payload["valid"]:
        bbox = payload.get("bbox") if isinstance(payload.get("bbox"), Mapping) else {}
        clip = {
            "x": max(0.0, float(bbox.get("x") or 0.0)),
            "y": max(0.0, float(bbox.get("y") or 0.0)),
            "width": max(0.0, float(bbox.get("width") or 0.0)),
            "height": max(0.0, float(bbox.get("height") or 0.0)),
        }
        if clip["width"] <= 1 or clip["height"] <= 1:
            payload["error"] = "roi_not_visible_or_geometrically_locatable"
            return payload, None
        try:
            png = page.screenshot(type="png", animations="allow", caret="hide", clip=clip)
        except Exception as exc:
            payload["error"] = f"roi_hidden_geometry_screenshot_failed: {type(exc).__name__}: {exc}"
            return payload, None
        payload["valid"] = True
        payload["element_visible"] = False
        payload["capture_mode"] = "page_clip_at_hidden_roi_geometry"
        payload["pixel"] = _pixel_summary(png)
        return payload, png
    try:
        png = locator.screenshot(type="png", animations="allow", caret="hide")
    except Exception as exc:
        payload["valid"] = False
        payload["error"] = f"roi_screenshot_failed: {type(exc).__name__}: {exc}"
        return payload, None
    payload["element_visible"] = True
    payload["capture_mode"] = "visible_locator"
    payload["pixel"] = _pixel_summary(png)
    return payload, png


def _capture_sample(
    page: PageLike,
    *,
    point: SamplePoint,
    rois: Sequence[RoiSpec],
    page_identity_selector: str,
    artifact_writer: ArtifactWriter | None = None,
) -> _CapturedSample:
    captured_at = time.monotonic()
    page_identity = _capture_page_identity(page, page_identity_selector)
    roi_payloads: dict[str, Any] = {}
    pixels: dict[str, bytes] = {}
    for roi in rois:
        payload, png = capture_roi_sample(page, roi)
        if png is not None and artifact_writer is not None:
            try:
                payload["screenshot"] = artifact_writer(point.label, roi.name, png)
            except Exception as exc:
                payload["valid"] = False
                payload["error"] = f"roi_artifact_write_failed: {type(exc).__name__}: {exc}"
                png = None
        roi_payloads[roi.name] = payload
        if png is not None:
            pixels[roi.name] = png
    return _CapturedSample(
        payload={
            "label": point.label,
            "phase": point.phase,
            "checkpoint": point.checkpoint,
            "scheduled_offset_ms": point.offset_ms,
            "page_identity": page_identity,
            "rois": roi_payloads,
        },
        pixels=pixels,
        captured_at=captured_at,
    )


def _validated_rois(rois: Sequence[RoiSpec]) -> tuple[RoiSpec, ...]:
    validated = tuple(roi.validated() for roi in rois)
    if not validated:
        raise MotionEvidencePlanError("at least one ROI is required")
    names = [roi.name for roi in validated]
    if len(names) != len(set(names)):
        raise MotionEvidencePlanError("ROI names must be unique within an episode")
    return validated


def _validated_points(points: Sequence[SamplePoint]) -> tuple[SamplePoint, ...]:
    validated = tuple(point.validated() for point in points)
    if not validated:
        raise MotionEvidencePlanError("at least one sample point is required")
    labels = [point.label for point in validated]
    offsets = [point.offset_ms for point in validated]
    if len(labels) != len(set(labels)):
        raise MotionEvidencePlanError("sample labels must be unique within an episode")
    if offsets != sorted(offsets) or len(offsets) != len(set(offsets)):
        raise MotionEvidencePlanError("sample offsets must be strictly increasing")
    return validated


def _validate_common(
    strategy: str,
    rois: Sequence[RoiSpec],
    points: Sequence[SamplePoint],
    page_identity_selector: str,
) -> tuple[tuple[RoiSpec, ...], tuple[SamplePoint, ...]]:
    if strategy not in SUPPORTED_STRATEGIES:
        raise MotionEvidencePlanError(f"unsupported motion semantics strategy: {strategy!r}")
    if not page_identity_selector.strip():
        raise MotionEvidencePlanError("an explicit page identity selector is required")
    return _validated_rois(rois), _validated_points(points)


def _wait_until(page: PageLike, origin: float, offset_ms: int) -> None:
    remaining_ms = offset_ms - ((time.monotonic() - origin) * 1000)
    if remaining_ms > 0:
        page.wait_for_timeout(remaining_ms)


def _state_signature(roi: Mapping[str, Any]) -> str | None:
    if not roi.get("valid"):
        return None
    source = {
        "identity": roi.get("identity"),
        "bbox": roi.get("bbox"),
        "state_attributes": roi.get("state_attributes"),
        "class_tokens": roi.get("class_tokens"),
        "style": roi.get("style"),
        "text_sha256": roi.get("text_sha256"),
        "outer_html_sha256": roi.get("outer_html_sha256"),
        "tracked_descendants": roi.get("tracked_descendants"),
    }
    return _sha256(json.dumps(source, sort_keys=True, ensure_ascii=False))


def _build_roi_traces(samples: Sequence[_CapturedSample], rois: Sequence[RoiSpec]) -> dict[str, Any]:
    traces: dict[str, Any] = {}
    for roi in rois:
        rows: list[dict[str, Any]] = []
        first_png: bytes | None = None
        previous_png: bytes | None = None
        pixel_hashes: list[str] = []
        state_signatures: list[str] = []
        for sample in samples:
            payload = sample.payload["rois"][roi.name]
            png = sample.pixels.get(roi.name)
            if first_png is None and png is not None:
                first_png = png
            row = {
                "sample_label": sample.payload["label"],
                "phase": sample.payload["phase"],
                "checkpoint": sample.payload["checkpoint"],
                "relative_time_ms": sample.payload["relative_time_ms"],
                **payload,
                "pixel_delta_from_previous": _pixel_delta(previous_png, png),
                "pixel_delta_from_first_valid": _pixel_delta(first_png, png),
            }
            if png is not None:
                previous_png = png
                pixel_hashes.append(row["pixel"]["sha256"])
            signature = _state_signature(payload)
            if signature is not None:
                state_signatures.append(signature)
            rows.append(row)
        traces[roi.name] = {
            "role": roi.role,
            "selector": roi.selector,
            "required": roi.required,
            "sample_count": len(rows),
            "valid_sample_count": sum(bool(row.get("valid")) for row in rows),
            "unique_pixel_sha256_count": len(set(pixel_hashes)),
            "exact_pixel_change_interval_count": sum(
                left != right for left, right in zip(pixel_hashes, pixel_hashes[1:])
            ),
            "unique_dom_geometry_state_count": len(set(state_signatures)),
            "samples": rows,
        }
    return traces


def _finalize_bundle(
    *,
    strategy: str,
    rois: Sequence[RoiSpec],
    samples: list[_CapturedSample],
    page_identity_selector: str,
    runtime: _RuntimeRecorder,
    declarations: Mapping[str, Any],
    action: Mapping[str, Any] | None,
    trigger_origin: float,
    collector_kind: str,
) -> dict[str, Any]:
    for sample in samples:
        sample.payload["relative_time_ms"] = _round((sample.captured_at - trigger_origin) * 1000, 1)

    page_rows = [sample.payload["page_identity"] for sample in samples]
    identity_keys = [str(row.get("identity_key")) for row in page_rows if row.get("valid")]
    initial_identity_key = identity_keys[0] if identity_keys else None
    changed_labels = [
        sample.payload["label"]
        for sample in samples
        if sample.payload["page_identity"].get("identity_key") not in {None, initial_identity_key}
    ]
    invalid_reasons: list[str] = []
    if any(not row.get("valid") for row in page_rows):
        invalid_reasons.append("page_identity_unavailable")
    if changed_labels:
        invalid_reasons.append("page_identity_changed")
    required_roi_names = {roi.name for roi in rois if roi.required}
    invalid_roi_samples = [
        f"{sample.payload['label']}:{name}"
        for sample in samples
        for name, roi in sample.payload["rois"].items()
        if name in required_roi_names and not roi.get("valid")
    ]
    if invalid_roi_samples:
        invalid_reasons.append("required_roi_sample_unavailable")
    runtime_error_events = [
        row for row in runtime.events if row["kind"] in {"page_error", "console_error", "main_frame_navigation"}
    ]
    if runtime_error_events:
        invalid_reasons.append("runtime_or_navigation_event")
    if action is not None and not action.get("completed", False):
        invalid_reasons.append("trigger_not_completed")

    roi_traces = _build_roi_traces(samples, rois)
    return {
        "schema_version": MOTION_SEMANTICS_SCHEMA_VERSION,
        "strategy": strategy,
        "collector_kind": collector_kind,
        "score": None,
        "semantic_verdict": None,
        "declarations": _json_safe(dict(declarations)),
        "validity": {
            "valid": not invalid_reasons,
            "invalid_reasons": list(dict.fromkeys(invalid_reasons)),
            "invalid_roi_samples": invalid_roi_samples,
        },
        "action": _json_safe(dict(action)) if action is not None else None,
        "page_identity_trace": {
            "selector": page_identity_selector,
            "initial_identity_key": initial_identity_key,
            "unique_identity_key_count": len(set(identity_keys)),
            "changed_sample_labels": changed_labels,
            "samples": [
                {
                    "sample_label": sample.payload["label"],
                    "relative_time_ms": sample.payload["relative_time_ms"],
                    **sample.payload["page_identity"],
                }
                for sample in samples
            ],
        },
        "runtime": {
            "event_count": len(runtime.events),
            "error_or_navigation_event_count": len(runtime_error_events),
            "events": runtime.events,
        },
        "sample_order": [sample.payload["label"] for sample in samples],
        "roi_traces": roi_traces,
    }


def collect_observation_episode(
    page: PageLike,
    *,
    strategy: str,
    rois: Sequence[RoiSpec],
    sample_points: Sequence[SamplePoint],
    page_identity_selector: str,
    declarations: Mapping[str, Any] | None = None,
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    rois, points = _validate_common(strategy, rois, sample_points, page_identity_selector)
    runtime = _RuntimeRecorder(page)
    samples: list[_CapturedSample] = []
    origin = time.monotonic()
    runtime.origin = origin
    runtime.start()
    try:
        for point in points:
            _wait_until(page, origin, point.offset_ms)
            samples.append(
                _capture_sample(
                    page,
                    point=point,
                    rois=rois,
                    page_identity_selector=page_identity_selector,
                    artifact_writer=artifact_writer,
                )
            )
    finally:
        runtime.stop()
    return _finalize_bundle(
        strategy=strategy,
        rois=rois,
        samples=samples,
        page_identity_selector=page_identity_selector,
        runtime=runtime,
        declarations=declarations or {},
        action=None,
        trigger_origin=origin,
        collector_kind="observation_episode",
    )


def collect_triggered_episode(
    page: PageLike,
    *,
    strategy: str,
    rois: Sequence[RoiSpec],
    trigger: Trigger,
    sample_points: Sequence[SamplePoint],
    page_identity_selector: str,
    declarations: Mapping[str, Any] | None = None,
    action_name: str = "declared_trigger",
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    rois, points = _validate_common(strategy, rois, sample_points, page_identity_selector)
    if not callable(trigger):
        raise MotionEvidencePlanError("trigger must be callable")
    runtime = _RuntimeRecorder(page)
    runtime.start()
    before_point = SamplePoint(label="before", offset_ms=0, phase="before")
    before = _capture_sample(
        page,
        point=before_point,
        rois=rois,
        page_identity_selector=page_identity_selector,
        artifact_writer=artifact_writer,
    )
    origin = time.monotonic()
    runtime.origin = origin
    action: dict[str, Any] = {
        "name": action_name,
        "attempted": True,
        "completed": False,
        "started_relative_time_ms": 0.0,
    }
    try:
        result = trigger()
        action["completed"] = True
        action["reported_facts"] = _json_safe(dict(result or {}))
    except Exception as exc:
        action["error"] = f"{type(exc).__name__}: {exc}"
    action["duration_ms"] = _round((time.monotonic() - origin) * 1000, 1)

    samples = [before]
    try:
        for point in points:
            _wait_until(page, origin, point.offset_ms)
            samples.append(
                _capture_sample(
                    page,
                    point=point,
                    rois=rois,
                    page_identity_selector=page_identity_selector,
                    artifact_writer=artifact_writer,
                )
            )
    finally:
        runtime.stop()
    return _finalize_bundle(
        strategy=strategy,
        rois=rois,
        samples=samples,
        page_identity_selector=page_identity_selector,
        runtime=runtime,
        declarations=declarations or {},
        action=action,
        trigger_origin=origin,
        collector_kind="triggered_episode",
    )


def collect_sustained_semantic_roi(
    page: PageLike,
    *,
    target_roi: RoiSpec,
    reference_roi: RoiSpec,
    sample_offsets_ms: Sequence[int],
    page_identity_selector: str,
    semantic_variable: str,
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    offsets = tuple(int(value) for value in sample_offsets_ms)
    if len(offsets) < 3:
        raise MotionEvidencePlanError("sustained semantic evidence needs at least three timepoints")
    target = replace(target_roi, role="target").validated()
    reference = replace(reference_roi, role="reference").validated()
    points = [
        SamplePoint(
            label="baseline" if index == 0 else f"observation_{index}",
            offset_ms=offset,
            phase="observation",
        )
        for index, offset in enumerate(offsets)
    ]
    return collect_observation_episode(
        page,
        strategy="animation.sustained_semantic",
        rois=(target, reference),
        sample_points=points,
        page_identity_selector=page_identity_selector,
        declarations={"semantic_variable": semantic_variable},
        artifact_writer=artifact_writer,
    )


def _transition_points(offsets: Sequence[int]) -> list[SamplePoint]:
    values = tuple(int(value) for value in offsets)
    if len(values) < 3:
        raise MotionEvidencePlanError("triggered motion evidence needs trigger, middle, and after timepoints")
    points: list[SamplePoint] = []
    for index, offset in enumerate(values):
        if index == 0:
            phase = "trigger"
            label = "trigger"
        elif index == len(values) - 1:
            phase = "after"
            label = "after"
        else:
            phase = "middle"
            label = f"middle_{index}"
        points.append(SamplePoint(label=label, offset_ms=offset, phase=phase))
    return points


def collect_named_state_transition(
    page: PageLike,
    *,
    target_roi: RoiSpec,
    reference_rois: Sequence[RoiSpec] = (),
    trigger: Trigger,
    transition_offsets_ms: Sequence[int],
    page_identity_selector: str,
    from_state: str,
    to_state: str,
    declared_state_sequence: Sequence[str] = (),
    state_attribute: str = "data-state",
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    attribute = state_attribute.strip()
    if not attribute:
        raise MotionEvidencePlanError("state transition needs a state attribute")
    target_attributes = tuple(dict.fromkeys((*target_roi.state_attributes, attribute)))
    target = replace(target_roi, role="target", state_attributes=target_attributes).validated()
    references = tuple(replace(roi, role="reference").validated() for roi in reference_rois)
    return collect_triggered_episode(
        page,
        strategy="animation.state_transition",
        rois=(target, *references),
        trigger=trigger,
        sample_points=_transition_points(transition_offsets_ms),
        page_identity_selector=page_identity_selector,
        declarations={
            "from_state": from_state,
            "to_state": to_state,
            "declared_state_sequence": [str(value) for value in declared_state_sequence]
            or [from_state, to_state],
            "state_attribute": attribute,
        },
        action_name="state_transition_trigger",
        artifact_writer=artifact_writer,
    )


def collect_data_morph_checkpoints(
    page: PageLike,
    *,
    target_roi: RoiSpec,
    invariant_rois: Sequence[RoiSpec] = (),
    trigger: Trigger,
    checkpoints: Sequence[MorphCheckpoint],
    page_identity_selector: str,
    checkpoint_state_attribute: str = "data-checkpoint",
    series_identity: Sequence[str] = (),
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    validated = tuple(checkpoint.validated() for checkpoint in checkpoints)
    if len(validated) < 2:
        raise MotionEvidencePlanError("data morph evidence needs at least two declared checkpoints")
    names = [checkpoint.name for checkpoint in validated]
    offsets = [checkpoint.offset_ms for checkpoint in validated]
    if len(names) != len(set(names)):
        raise MotionEvidencePlanError("data morph checkpoint names must be unique")
    if offsets != sorted(offsets) or len(offsets) != len(set(offsets)):
        raise MotionEvidencePlanError("data morph checkpoint offsets must be strictly increasing")
    attribute = checkpoint_state_attribute.strip()
    if not attribute:
        raise MotionEvidencePlanError("data morph evidence needs a checkpoint state attribute")
    target_attributes = tuple(dict.fromkeys((*target_roi.state_attributes, attribute)))
    target = replace(target_roi, role="target", state_attributes=target_attributes).validated()
    invariants = tuple(replace(roi, role="invariant").validated() for roi in invariant_rois)
    points = [
        SamplePoint(
            label=f"checkpoint_{index + 1}_{checkpoint.name}",
            offset_ms=checkpoint.offset_ms,
            phase="checkpoint",
            checkpoint=checkpoint.name,
        )
        for index, checkpoint in enumerate(validated)
    ]
    return collect_triggered_episode(
        page,
        strategy="animation.data_morph",
        rois=(target, *invariants),
        trigger=trigger,
        sample_points=points,
        page_identity_selector=page_identity_selector,
        declarations={
            "checkpoint_state_attribute": attribute,
            "checkpoint_trigger_protocol": "single_trigger_timeline",
            "series_identity": [str(value) for value in series_identity],
            "checkpoints": [
                {
                    "name": checkpoint.name,
                    "offset_ms": checkpoint.offset_ms,
                    "expected_state": checkpoint.expected_state,
                }
                for checkpoint in validated
            ],
        },
        action_name="data_morph_trigger",
        artifact_writer=artifact_writer,
    )


def collect_repeated_action_data_morph_checkpoints(
    page: PageLike,
    *,
    target_roi: RoiSpec,
    invariant_rois: Sequence[RoiSpec] = (),
    trigger: Trigger,
    checkpoints: Sequence[MorphCheckpoint],
    checkpoint_transition_offsets_ms: Sequence[int],
    page_identity_selector: str,
    initial_checkpoint_declared: bool,
    checkpoint_state_attribute: str = "data-checkpoint",
    series_identity: Sequence[str] = (),
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    validated = tuple(checkpoint.validated() for checkpoint in checkpoints)
    if len(validated) < 2:
        raise MotionEvidencePlanError("repeated-action data morph needs at least two checkpoints")
    names = [checkpoint.name for checkpoint in validated]
    if len(names) != len(set(names)):
        raise MotionEvidencePlanError("data morph checkpoint names must be unique")
    offsets = tuple(int(value) for value in checkpoint_transition_offsets_ms)
    if len(offsets) != 2 or offsets[0] <= 0 or offsets[0] >= offsets[1]:
        raise MotionEvidencePlanError(
            "repeated-action checkpoint sampling needs strictly increasing mid/settled offsets"
        )
    attribute = checkpoint_state_attribute.strip()
    if not attribute:
        raise MotionEvidencePlanError("data morph evidence needs a checkpoint state attribute")
    target_attributes = tuple(dict.fromkeys((*target_roi.state_attributes, attribute)))
    target = replace(target_roi, role="target", state_attributes=target_attributes).validated()
    invariants = tuple(replace(roi, role="invariant").validated() for roi in invariant_rois)
    rois = _validated_rois((target, *invariants))
    if not callable(trigger):
        raise MotionEvidencePlanError("trigger must be callable")
    if not page_identity_selector.strip():
        raise MotionEvidencePlanError("an explicit page identity selector is required")

    runtime = _RuntimeRecorder(page)
    samples: list[_CapturedSample] = []
    timeline_events: list[dict[str, Any]] = []
    timeline_origin = time.monotonic()
    runtime.origin = timeline_origin
    runtime.start()

    def trace_time_ms() -> float:
        return _round((time.monotonic() - timeline_origin) * 1000, 1)

    def capture(
        point: SamplePoint,
        *,
        action_index: int | None,
        from_checkpoint: str | None,
        timeline_phase: str | None = None,
    ) -> None:
        sample = _capture_sample(
            page,
            point=point,
            rois=rois,
            page_identity_selector=page_identity_selector,
            artifact_writer=artifact_writer,
        )
        samples.append(sample)
        target_payload = sample.payload["rois"].get(target.name) or {}
        timeline_events.append(
            {
                "trace_relative_time_ms": trace_time_ms(),
                "phase": timeline_phase or point.phase,
                "sample_phase": point.phase,
                "sample_label": point.label,
                "action_index": action_index,
                "from_checkpoint": from_checkpoint,
                "expected_checkpoint": point.checkpoint,
                "observed_checkpoint": (target_payload.get("state_attributes") or {}).get(attribute),
                "target_sample_valid": target_payload.get("valid"),
                "scheduled_offset_ms": point.offset_ms,
            }
        )

    action_rows: list[dict[str, Any]] = []
    action_checkpoints = validated[1:] if initial_checkpoint_declared else validated
    if initial_checkpoint_declared:
        first = validated[0]
        capture(
            SamplePoint(
                label=f"checkpoint_1_{first.name}_initial",
                offset_ms=0,
                phase="checkpoint",
                checkpoint=first.name,
            ),
            action_index=None,
            from_checkpoint=None,
            timeline_phase="initial_checkpoint",
        )

    try:
        for action_index, checkpoint in enumerate(action_checkpoints, start=1):
            checkpoint_position = validated.index(checkpoint)
            from_checkpoint = (
                validated[checkpoint_position - 1].name
                if checkpoint_position > 0
                else None
            )
            capture(
                SamplePoint(
                    label=f"action_{action_index}_before_{checkpoint.name}",
                    offset_ms=0,
                    phase="before",
                    checkpoint=checkpoint.name,
                ),
                action_index=action_index,
                from_checkpoint=from_checkpoint,
                timeline_phase="before",
            )
            action_origin = time.monotonic()
            action_row: dict[str, Any] = {
                "action_index": action_index,
                "from_checkpoint": from_checkpoint,
                "expected_checkpoint": checkpoint.name,
                "attempted": True,
                "completed": False,
                "started_trace_relative_time_ms": trace_time_ms(),
            }
            try:
                result = trigger()
                action_row["completed"] = True
                action_row["reported_facts"] = _json_safe(dict(result or {}))
            except Exception as exc:
                action_row["error"] = f"{type(exc).__name__}: {exc}"
            action_row["duration_ms"] = _round((time.monotonic() - action_origin) * 1000, 1)
            action_rows.append(action_row)
            timeline_events.append(
                {
                    "trace_relative_time_ms": trace_time_ms(),
                    "phase": "action",
                    **action_row,
                }
            )

            _wait_until(page, action_origin, offsets[0])
            capture(
                SamplePoint(
                    label=f"action_{action_index}_middle_{checkpoint.name}",
                    offset_ms=offsets[0],
                    phase="middle",
                    checkpoint=checkpoint.name,
                ),
                action_index=action_index,
                from_checkpoint=from_checkpoint,
                timeline_phase="mid",
            )
            _wait_until(page, action_origin, offsets[1])
            capture(
                SamplePoint(
                    label=f"checkpoint_{checkpoint_position + 1}_{checkpoint.name}_settled",
                    offset_ms=offsets[1],
                    phase="checkpoint",
                    checkpoint=checkpoint.name,
                ),
                action_index=action_index,
                from_checkpoint=from_checkpoint,
                timeline_phase="settled",
            )
            if not action_row["completed"]:
                break
    finally:
        runtime.stop()

    required_action_count = len(action_checkpoints)
    action = {
        "name": "data_morph_repeated_checkpoint_actions",
        "attempted": True,
        "completed": (
            len(action_rows) == required_action_count
            and all(row.get("completed") for row in action_rows)
        ),
        "required_action_count": required_action_count,
        "completed_action_count": sum(bool(row.get("completed")) for row in action_rows),
        "actions": action_rows,
    }
    bundle = _finalize_bundle(
        strategy="animation.data_morph",
        rois=rois,
        samples=samples,
        page_identity_selector=page_identity_selector,
        runtime=runtime,
        declarations={
            "checkpoint_state_attribute": attribute,
            "checkpoint_trigger_protocol": "repeated_action_per_checkpoint",
            "initial_checkpoint_declared": bool(initial_checkpoint_declared),
            "series_identity": [str(value) for value in series_identity],
            "checkpoints": [
                {
                    "name": checkpoint.name,
                    "expected_state": checkpoint.expected_state,
                }
                for checkpoint in validated
            ],
            "checkpoint_transition_offsets_ms": list(offsets),
        },
        action=action,
        trigger_origin=timeline_origin,
        collector_kind="repeated_action_checkpoint_episode",
    )
    bundle["action_timeline"] = {
        "schema_version": MOTION_ACTION_TIMELINE_SCHEMA_VERSION,
        "origin": "episode_start_before_first_checkpoint_action",
        "protocol": "repeated_action_per_checkpoint",
        "events": timeline_events,
    }
    return bundle


def collect_local_emphasis_roi(
    page: PageLike,
    *,
    target_roi: RoiSpec,
    context_roi: RoiSpec | None = None,
    additional_context_rois: Sequence[RoiSpec] = (),
    trigger: Trigger,
    transition_offsets_ms: Sequence[int],
    page_identity_selector: str,
    cue: str,
    return_declared: bool = False,
    artifact_writer: ArtifactWriter | None = None,
) -> dict[str, Any]:


    target = replace(target_roi, role="target").validated()
    contexts = (
        *((replace(context_roi, role="context").validated(),) if context_roi is not None else ()),
        *(replace(roi, role="context").validated() for roi in additional_context_rois),
    )
    return collect_triggered_episode(
        page,
        strategy="animation.local_emphasis",
        rois=(target, *contexts),
        trigger=trigger,
        sample_points=_transition_points(transition_offsets_ms),
        page_identity_selector=page_identity_selector,
        declarations={"cue": cue, "return_declared": bool(return_declared)},
        action_name="local_emphasis_trigger",
        artifact_writer=artifact_writer,
    )


__all__ = [
    "MOTION_ACTION_TIMELINE_SCHEMA_VERSION",
    "MOTION_SEMANTICS_SCHEMA_VERSION",
    "MorphCheckpoint",
    "MotionEvidencePlanError",
    "RoiSpec",
    "SamplePoint",
    "capture_roi_sample",
    "collect_data_morph_checkpoints",
    "collect_local_emphasis_roi",
    "collect_named_state_transition",
    "collect_observation_episode",
    "collect_repeated_action_data_morph_checkpoints",
    "collect_sustained_semantic_roi",
    "collect_triggered_episode",
]
