from __future__ import annotations

import hashlib
import io
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, ImageChops, ImageStat

SCHEMA_VERSION = "novapptbench_hover_motion_evidence_v1"
STRATEGY_ID = "interaction.hover_motion_timeline"
REQUIRED_PHASES = ("before", "enter", "mid", "settled", "leave")
MAX_DECLARED_TARGETS = 12


class HoverMotionPlanError(ValueError):
    pass


@dataclass(frozen=True)
class HoverTargetBinding:


    target_id: str
    target_selector: str
    response_selector: str
    ambient_selector: str
    target_position: tuple[float, float] | None = None
    response_member_selectors: tuple[str, ...] = ()
    ambient_member_selectors: tuple[str, ...] = ()
    response_channels: tuple[str, ...] = ()
    ambient_reference_targets: tuple[str, ...] = ()
    response_clip_mode: str = "container"
    ambient_clip_mode: str = "container"

    def validated(self) -> "HoverTargetBinding":
        values = {
            "target_id": self.target_id.strip(),
            "target_selector": self.target_selector.strip(),
            "response_selector": self.response_selector.strip(),
            "ambient_selector": self.ambient_selector.strip(),
        }
        for field, value in values.items():
            if not value:
                raise HoverMotionPlanError(f"{field} must not be empty")
        target_position = self.target_position
        if target_position is not None:
            if len(target_position) != 2 or any(float(value) < 0 for value in target_position):
                raise HoverMotionPlanError("target_position must contain two non-negative coordinates")
            target_position = (float(target_position[0]), float(target_position[1]))
        response_member_selectors = tuple(
            selector.strip() for selector in self.response_member_selectors if selector.strip()
        )
        ambient_member_selectors = tuple(
            selector.strip() for selector in self.ambient_member_selectors if selector.strip()
        )
        response_channels = tuple(channel.strip() for channel in self.response_channels if channel.strip())
        ambient_reference_targets = tuple(
            target.strip() for target in self.ambient_reference_targets if target.strip()
        )
        clip_modes = {
            "response_clip_mode": self.response_clip_mode.strip(),
            "ambient_clip_mode": self.ambient_clip_mode.strip(),
        }
        if any(mode not in {"container", "union_members"} for mode in clip_modes.values()):
            raise HoverMotionPlanError("ROI clip mode must be container or union_members")
        return HoverTargetBinding(
            **values,
            target_position=target_position,
            response_member_selectors=response_member_selectors,
            ambient_member_selectors=ambient_member_selectors,
            response_channels=response_channels,
            ambient_reference_targets=ambient_reference_targets,
            **clip_modes,
        )


@dataclass(frozen=True)
class HoverMotionSpec:


    expected_page_identity: str
    page_identity_selector: str
    expected_observation: str
    targets: tuple[HoverTargetBinding, ...]
    source_span: str = ""
    mouseleave_expectation: str | None = None
    neutral_pointer: tuple[int, int] = (4, 4)
    pre_run_settle_ms: int = 40
    enter_delay_ms: int = 12
    mid_offset_ms: int = 95
    settled_offset_ms: int = 280
    leave_settle_ms: int = 220
    action_timeout_ms: int = 2_000
    roi_padding_px: int = 18

    def validated(self) -> "HoverMotionSpec":
        expected_page_identity = self.expected_page_identity.strip()
        page_identity_selector = self.page_identity_selector.strip()
        expected_observation = self.expected_observation.strip()
        source_span = self.source_span.strip()
        mouseleave_expectation = self.mouseleave_expectation.strip() if self.mouseleave_expectation else None
        if not expected_page_identity:
            raise HoverMotionPlanError("expected_page_identity must not be empty")
        if not page_identity_selector:
            raise HoverMotionPlanError("page_identity_selector must not be empty")
        if not expected_observation:
            raise HoverMotionPlanError("expected_observation must not be empty")
        targets = tuple(target.validated() for target in self.targets)
        if not targets:
            raise HoverMotionPlanError("at least one declared hover target is required")
        if len(targets) > MAX_DECLARED_TARGETS:
            raise HoverMotionPlanError(f"at most {MAX_DECLARED_TARGETS} declared targets are allowed")
        target_ids = [target.target_id for target in targets]
        if len(target_ids) != len(set(target_ids)):
            raise HoverMotionPlanError("declared hover target IDs must be unique")
        if len(self.neutral_pointer) != 2 or any(int(value) < 0 for value in self.neutral_pointer):
            raise HoverMotionPlanError("neutral_pointer must contain two non-negative coordinates")
        timings = {
            "pre_run_settle_ms": self.pre_run_settle_ms,
            "enter_delay_ms": self.enter_delay_ms,
            "mid_offset_ms": self.mid_offset_ms,
            "settled_offset_ms": self.settled_offset_ms,
            "leave_settle_ms": self.leave_settle_ms,
        }
        if any(value < 0 or value > 10_000 for value in timings.values()):
            raise HoverMotionPlanError("hover sampling timings must be between 0 and 10000 ms")
        if not self.enter_delay_ms < self.mid_offset_ms < self.settled_offset_ms:
            raise HoverMotionPlanError("hover phase offsets must satisfy enter < mid < settled")
        if not 100 <= self.action_timeout_ms <= 10_000:
            raise HoverMotionPlanError("action_timeout_ms must be between 100 and 10000 ms")
        if not 0 <= self.roi_padding_px <= 128:
            raise HoverMotionPlanError("roi_padding_px must be between 0 and 128")
        return HoverMotionSpec(
            expected_page_identity=expected_page_identity,
            page_identity_selector=page_identity_selector,
            expected_observation=expected_observation,
            targets=targets,
            source_span=source_span,
            mouseleave_expectation=mouseleave_expectation,
            neutral_pointer=(int(self.neutral_pointer[0]), int(self.neutral_pointer[1])),
            pre_run_settle_ms=int(self.pre_run_settle_ms),
            enter_delay_ms=int(self.enter_delay_ms),
            mid_offset_ms=int(self.mid_offset_ms),
            settled_offset_ms=int(self.settled_offset_ms),
            leave_settle_ms=int(self.leave_settle_ms),
            action_timeout_ms=int(self.action_timeout_ms),
            roi_padding_px=int(self.roi_padding_px),
        )


PrepareRun = Callable[[Any, str, str, int], None]


@dataclass
class _CapturedSample:
    payload: dict[str, Any]
    pixels: dict[str, bytes]
    captured_at: float


def _round(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _sha256(value: str | bytes) -> str:
    raw = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(raw).hexdigest()


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return slug[:80] or "target"


class _RuntimeRecorder:
    def __init__(self, page: Any, trace_origin_s: float | None = None) -> None:
        self.page = page
        self.origin = time.monotonic()
        self.trace_origin_s = trace_origin_s
        self.initial_url = str(getattr(page, "url", ""))
        self.events: list[dict[str, Any]] = []
        self._listeners: list[tuple[str, Callable[..., None]]] = []

    def _append(self, kind: str, message: str) -> None:
        now = time.monotonic()
        self.events.append(
            {
                "kind": kind,
                "relative_time_ms": _round((now - self.origin) * 1000, 3),
                "trace_relative_time_ms": (
                    _round((now - self.trace_origin_s) * 1000, 3)
                    if self.trace_origin_s is not None
                    else None
                ),
                "message": message[:1000],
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

    def as_dict(self) -> dict[str, Any]:
        final_url = str(getattr(self.page, "url", ""))
        invalid_events = [
            event
            for event in self.events
            if event["kind"] in {"page_error", "console_error", "main_frame_navigation"}
        ]
        return {
            "initial_url": self.initial_url,
            "final_url": final_url,
            "url_changed": final_url != self.initial_url,
            "event_count": len(self.events),
            "error_or_navigation_event_count": len(invalid_events),
            "events": self.events,
            "valid": not invalid_events and final_url == self.initial_url,
        }


_ELEMENT_STATE_JS = r"""
(element) => {
  const round = value => Math.round(Number(value) * 1000) / 1000;
  const rect = element.getBoundingClientRect();
  const style = getComputedStyle(element);
  const hit = document.elementFromPoint(rect.left + rect.width / 2, rect.top + rect.height / 2);
  const animations = element.getAnimations({subtree: true}).map(animation => {
    const timing = animation.effect && animation.effect.getComputedTiming
      ? animation.effect.getComputedTiming() : {};
    return {
      id: animation.id || null,
      play_state: animation.playState,
      current_time_ms: animation.currentTime == null ? null : round(animation.currentTime),
      progress: timing.progress == null ? null : round(timing.progress),
      duration_ms: typeof timing.duration === 'number' ? round(timing.duration) : timing.duration || null
    };
  });
  return {
    bbox: {x: round(rect.x), y: round(rect.y), width: round(rect.width), height: round(rect.height)},
    layout_present: style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 1 && rect.height > 1,
    visually_visible: style.display !== 'none' && style.visibility !== 'hidden' && Number(style.opacity || '1') > 0.02,
    center_hit_test: Boolean(hit && (hit === element || element.contains(hit))),
    tag: element.tagName.toLowerCase(),
    id: element.id || null,
    class_tokens: [...element.classList].sort(),
    state_attributes: {
      data_state: element.getAttribute('data-state'),
      data_status: element.getAttribute('data-status'),
      aria_expanded: element.getAttribute('aria-expanded'),
      aria_selected: element.getAttribute('aria-selected')
    },
    style: {
      transform: style.transform,
      transform_origin: style.transformOrigin,
      opacity: style.opacity,
      filter: style.filter,
      clip_path: style.clipPath,
      color: style.color,
      background_color: style.backgroundColor,
      border_color: style.borderColor,
      width: style.width,
      height: style.height
    },
    animations,
    text: (element.innerText || element.textContent || '').replace(/\s+/g, ' ').trim(),
    outer_html: element.outerHTML
  };
}
"""


_PAGE_IDENTITY_JS = r"""
(element) => {
  const rect = element.getBoundingClientRect();
  const style = getComputedStyle(element);
  const dataSlide = element.getAttribute('data-slide');
  const dataPage = element.getAttribute('data-page');
  const dataIndex = element.getAttribute('data-index');
  let identity = '';
  if (dataSlide) identity = `data-slide:${dataSlide}`;
  else if (dataPage) identity = `data-page:${dataPage}`;
  else if (dataIndex) identity = `data-index:${dataIndex}`;
  else if (element.id) identity = `id:${element.id}`;
  return {
    identity,
    id: element.id || null,
    data_slide: dataSlide,
    data_page: dataPage,
    data_index: dataIndex,
    class_tokens: [...element.classList].sort(),
    visible: style.display !== 'none' && style.visibility !== 'hidden'
      && Number(style.opacity || '1') > 0.02 && rect.width > 1 && rect.height > 1,
    bbox: {x: rect.x, y: rect.y, width: rect.width, height: rect.height}
  };
}
"""


_INSTALL_HOVER_AUDIT_JS = r"""
(element, payload) => {
  window.__novapptHoverMotionAudits = window.__novapptHoverMotionAudits || {};
  const prior = window.__novapptHoverMotionAudits[payload.token];
  if (prior && prior.cleanup) prior.cleanup();
  const row = {target_id: payload.targetId, events: []};
  const types = [
    'pointerover', 'pointerenter', 'mouseover', 'mouseenter', 'mousemove',
    'pointerout', 'pointerleave', 'mouseout', 'mouseleave'
  ];
  const record = event => {
    row.events.push({
      type: event.type,
      is_trusted: Boolean(event.isTrusted),
      browser_time_ms: Number(performance.now().toFixed(3)),
      client_x: Number(event.clientX),
      client_y: Number(event.clientY),
      target_tag: String((event.target && event.target.tagName) || '').toLowerCase(),
      target_id: String((event.target && event.target.id) || '')
    });
  };
  for (const type of types) element.addEventListener(type, record, true);
  row.cleanup = () => {
    for (const type of types) element.removeEventListener(type, record, true);
  };
  window.__novapptHoverMotionAudits[payload.token] = row;
  return true;
}
"""


_READ_HOVER_AUDIT_JS = r"""
token => {
  const store = window.__novapptHoverMotionAudits || {};
  const row = store[token];
  if (!row) return {target_id: '', events: [], audit_missing: true};
  const result = {target_id: row.target_id, events: row.events.slice(), audit_missing: false};
  if (row.cleanup) row.cleanup();
  delete store[token];
  return result;
}
"""


def _element_state(page: Any, selector: str, role: str) -> dict[str, Any]:
    try:
        locator = page.locator(selector)
        count = locator.count()
    except Exception as exc:
        return {
            "valid": False,
            "role": role,
            "selector": selector,
            "count": None,
            "error": f"locator_failed:{type(exc).__name__}:{str(exc)[:240]}",
        }
    if count != 1:
        return {
            "valid": False,
            "role": role,
            "selector": selector,
            "count": count,
            "error": "selector_not_unique",
        }
    try:
        raw = dict(locator.evaluate(_ELEMENT_STATE_JS) or {})
    except Exception as exc:
        return {
            "valid": False,
            "role": role,
            "selector": selector,
            "count": count,
            "error": f"state_capture_failed:{type(exc).__name__}:{str(exc)[:240]}",
        }
    text = str(raw.pop("text", ""))
    outer_html = str(raw.pop("outer_html", ""))
    layout_present = bool(raw.get("layout_present"))
    return {
        "valid": layout_present,
        "role": role,
        "selector": selector,
        "count": count,
        **raw,
        "text_sha256": _sha256(text),
        "text_excerpt": text[:200],
        "outer_html_sha256": _sha256(outer_html),
        **({"error": "roi_not_layout_present"} if not layout_present else {}),
    }


def _composite_element_state(
    page: Any,
    *,
    selector: str,
    member_selectors: Sequence[str],
    clip_mode: str,
    role: str,
) -> dict[str, Any]:
    container = _element_state(page, selector, role)
    if not member_selectors:
        return container
    members = [_element_state(page, member_selector, f"{role}_member") for member_selector in member_selectors]
    invalid_members = [member for member in members if not member.get("valid")]
    result = {
        **container,
        "composite": True,
        "clip_mode": clip_mode,
        "container_bbox": container.get("bbox"),
        "member_selectors": list(member_selectors),
        "members": members,
    }
    if not container.get("valid") or invalid_members:
        result["valid"] = False
        result["error"] = "composite_member_not_layout_present"
        return result
    if clip_mode == "union_members":
        boxes = [member.get("bbox") or {} for member in members]
        try:
            left = min(float(box["x"]) for box in boxes)
            top = min(float(box["y"]) for box in boxes)
            right = max(float(box["x"]) + float(box["width"]) for box in boxes)
            bottom = max(float(box["y"]) + float(box["height"]) for box in boxes)
        except (KeyError, TypeError, ValueError):
            result["valid"] = False
            result["error"] = "composite_member_bbox_invalid"
            return result
        result["bbox"] = {
            "x": _round(left, 3),
            "y": _round(top, 3),
            "width": _round(right - left, 3),
            "height": _round(bottom - top, 3),
        }
    return result


def _page_identity(page: Any, spec: HoverMotionSpec) -> dict[str, Any]:
    try:
        locator = page.locator(spec.page_identity_selector)
        count = locator.count()
    except Exception as exc:
        return {
            "valid": False,
            "selector": spec.page_identity_selector,
            "count": None,
            "error": f"page_identity_locator_failed:{type(exc).__name__}:{str(exc)[:240]}",
            "url": str(getattr(page, "url", "")),
        }
    if count != 1:
        return {
            "valid": False,
            "selector": spec.page_identity_selector,
            "count": count,
            "error": "page_identity_selector_not_unique",
            "url": str(getattr(page, "url", "")),
        }
    try:
        raw = dict(locator.evaluate(_PAGE_IDENTITY_JS) or {})
    except Exception as exc:
        return {
            "valid": False,
            "selector": spec.page_identity_selector,
            "count": count,
            "error": f"page_identity_capture_failed:{type(exc).__name__}:{str(exc)[:240]}",
            "url": str(getattr(page, "url", "")),
        }
    observed = str(raw.get("identity") or "")
    matches = observed == spec.expected_page_identity
    visible = bool(raw.get("visible"))
    key_source = {
        key: raw.get(key)
        for key in ("identity", "id", "data_slide", "data_page", "data_index", "class_tokens")
    }
    return {
        "valid": bool(observed and matches and visible),
        "selector": spec.page_identity_selector,
        "count": count,
        "expected": spec.expected_page_identity,
        "observed": observed,
        "matches": matches,
        "identity_key": _sha256(json.dumps(key_source, ensure_ascii=True, sort_keys=True)),
        "url": str(getattr(page, "url", "")),
        **raw,
        **({"error": "page_identity_mismatch_or_hidden"} if not (observed and matches and visible) else {}),
    }


def _clip_from_state(state: Mapping[str, Any], viewport: Mapping[str, Any], padding: int) -> dict[str, int] | None:
    bbox = state.get("bbox") or {}
    try:
        viewport_width = int(viewport["width"])
        viewport_height = int(viewport["height"])
        left = max(0, int(float(bbox["x"])) - padding)
        top = max(0, int(float(bbox["y"])) - padding)
        right = min(viewport_width, int(float(bbox["x"]) + float(bbox["width"]) + 0.999) + padding)
        bottom = min(viewport_height, int(float(bbox["y"]) + float(bbox["height"]) + 0.999) + padding)
    except (KeyError, TypeError, ValueError):
        return None
    if right - left < 2 or bottom - top < 2:
        return None
    return {"x": left, "y": top, "width": right - left, "height": bottom - top}


def _pixel_summary(png: bytes) -> dict[str, Any]:
    with Image.open(io.BytesIO(png)) as source:
        rgb = source.convert("RGB")
        stat = ImageStat.Stat(rgb)
        return {
            "sha256": _sha256(png),
            "width_px": rgb.width,
            "height_px": rgb.height,
            "pixel_count": rgb.width * rgb.height,
            "mean_rgb": [_round(value, 3) for value in stat.mean],
            "rms_rgb": [_round(value, 3) for value in stat.rms],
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
        changed = sum(pixel != (0, 0, 0) for pixel in difference.getdata())
        pixel_count = before.width * before.height
        return {
            "comparable": True,
            "changed_pixel_count_exact": changed,
            "changed_pixel_ratio_exact": _round(changed / pixel_count) if pixel_count else 0.0,
            "mean_absolute_rgb": [_round(value, 3) for value in stat.mean],
            "rms_rgb": [_round(value, 3) for value in stat.rms],
            "max_channel_delta": [int(high) for _low, high in difference.getextrema()],
        }


def _capture_roi(
    page: Any,
    *,
    selector: str,
    role: str,
    clip: Mapping[str, int],
    artifact_dir: Path | None,
    artifact_name: str,
    member_selectors: Sequence[str] = (),
    clip_mode: str = "container",
) -> tuple[dict[str, Any], bytes | None]:
    state = _composite_element_state(
        page,
        selector=selector,
        member_selectors=member_selectors,
        clip_mode=clip_mode,
        role=role,
    )
    if not state.get("valid"):
        return state, None
    try:
        png = page.screenshot(type="png", clip=dict(clip), animations="allow", caret="hide")
    except Exception as exc:
        state["valid"] = False
        state["error"] = f"roi_screenshot_failed:{type(exc).__name__}:{str(exc)[:240]}"
        return state, None
    state["clip"] = dict(clip)
    state["pixel"] = _pixel_summary(png)
    if artifact_dir is not None:
        relative_path = Path(artifact_name)
        try:
            output = artifact_dir / relative_path
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(png)
            state["artifact_path"] = relative_path.as_posix()
        except OSError as exc:
            state["valid"] = False
            state["error"] = f"artifact_write_failed:{type(exc).__name__}:{str(exc)[:240]}"
            return state, None
    return state, png


def _capture_sample(
    page: Any,
    *,
    spec: HoverMotionSpec,
    binding: HoverTargetBinding,
    phase: str,
    scheduled_offset_ms: int | None,
    response_clip: Mapping[str, int],
    ambient_clip: Mapping[str, int],
    artifact_dir: Path | None,
    artifact_prefix: str,
    run_kind: str,
    run_index: int,
) -> _CapturedSample:
    target_slug = _slug(binding.target_id)
    prefix = f"{_slug(artifact_prefix)}/" if artifact_prefix.strip() else ""
    base = f"{prefix}{target_slug}/{run_kind}_{run_index}_{phase}"
    response, response_png = _capture_roi(
        page,
        selector=binding.response_selector,
        role="response",
        clip=response_clip,
        artifact_dir=artifact_dir,
        artifact_name=f"{base}_target_roi.png",
        member_selectors=binding.response_member_selectors,
        clip_mode=binding.response_clip_mode,
    )
    ambient, ambient_png = _capture_roi(
        page,
        selector=binding.ambient_selector,
        role="ambient_reference",
        clip=ambient_clip,
        artifact_dir=artifact_dir,
        artifact_name=f"{base}_ambient_roi.png",
        member_selectors=binding.ambient_member_selectors,
        clip_mode=binding.ambient_clip_mode,
    )
    return _CapturedSample(
        payload={
            "phase": phase,
            "scheduled_offset_ms": scheduled_offset_ms,
            "page_identity": _page_identity(page, spec),
            "response_roi": response,
            "ambient_roi": ambient,
        },
        pixels={
            **({"response": response_png} if response_png is not None else {}),
            **({"ambient": ambient_png} if ambient_png is not None else {}),
        },
        captured_at=time.monotonic(),
    )


def _wait_until(page: Any, origin: float, offset_ms: int) -> None:
    remaining_ms = offset_ms - (time.monotonic() - origin) * 1000
    if remaining_ms > 0:
        page.wait_for_timeout(remaining_ms)


def _dom_signature(roi: Mapping[str, Any]) -> str | None:
    if not roi.get("valid"):
        return None
    payload = {
        "bbox": roi.get("bbox"),
        "class_tokens": roi.get("class_tokens"),
        "state_attributes": roi.get("state_attributes"),
        "style": roi.get("style"),
        "text_sha256": roi.get("text_sha256"),
    }
    return _sha256(json.dumps(payload, ensure_ascii=True, sort_keys=True))


def _phase_map(samples: Sequence[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    return {str(sample.get("phase") or ""): sample for sample in samples}


def _delta_ratio(delta: Mapping[str, Any] | None) -> float | None:
    if not delta or not delta.get("comparable"):
        return None
    try:
        return float(delta["changed_pixel_ratio_exact"])
    except (KeyError, TypeError, ValueError):
        return None


def _summarize_run(
    frames: Sequence[_CapturedSample],
    *,
    run_kind: str,
    run_index: int,
    target_resolution: Mapping[str, Any],
    action: Mapping[str, Any],
    event_audit: Mapping[str, Any],
    runtime: Mapping[str, Any],
    origin: float | None,
    trace_origin_s: float | None,
    collection_errors: Sequence[str],
) -> dict[str, Any]:
    samples: list[dict[str, Any]] = []
    before_response = frames[0].pixels.get("response") if frames else None
    before_ambient = frames[0].pixels.get("ambient") if frames else None
    for frame in frames:
        sample = dict(frame.payload)
        sample["relative_time_ms"] = (
            _round((frame.captured_at - origin) * 1000, 3) if origin is not None else None
        )
        sample["trace_relative_time_ms"] = (
            _round((frame.captured_at - trace_origin_s) * 1000, 3)
            if trace_origin_s is not None
            else None
        )
        sample["response_pixel_delta_from_before"] = _pixel_delta(
            before_response, frame.pixels.get("response")
        )
        sample["ambient_pixel_delta_from_before"] = _pixel_delta(before_ambient, frame.pixels.get("ambient"))
        sample["response_dom_signature"] = _dom_signature(sample["response_roi"])
        sample["ambient_dom_signature"] = _dom_signature(sample["ambient_roi"])
        samples.append(sample)

    phases = [str(sample.get("phase") or "") for sample in samples]
    trusted_events = [event for event in event_audit.get("events") or [] if event.get("is_trusted")]
    enter_types = {"pointerover", "pointerenter", "mouseover", "mouseenter", "mousemove"}
    leave_types = {"pointerout", "pointerleave", "mouseout", "mouseleave"}
    trusted_enter_count = sum(str(event.get("type") or "") in enter_types for event in trusted_events)
    trusted_leave_count = sum(str(event.get("type") or "") in leave_types for event in trusted_events)
    response_signatures = [
        str(sample["response_dom_signature"])
        for sample in samples
        if sample.get("response_dom_signature")
    ]
    ambient_signatures = [
        str(sample["ambient_dom_signature"])
        for sample in samples
        if sample.get("ambient_dom_signature")
    ]
    phase_rows = _phase_map(samples)
    response_ratios = {
        phase: _delta_ratio(phase_rows.get(phase, {}).get("response_pixel_delta_from_before"))
        for phase in REQUIRED_PHASES
    }
    ambient_ratios = {
        phase: _delta_ratio(phase_rows.get(phase, {}).get("ambient_pixel_delta_from_before"))
        for phase in REQUIRED_PHASES
    }
    animation_counts = [
        len(sample.get("response_roi", {}).get("animations") or [])
        for sample in samples
        if sample.get("response_roi", {}).get("valid")
    ]

    invalid_reasons = list(collection_errors)
    if not target_resolution.get("valid"):
        invalid_reasons.append("declared_target_or_roi_not_resolved")
    if phases != list(REQUIRED_PHASES):
        invalid_reasons.append("required_hover_phases_missing_or_out_of_order")
    if any(not sample.get("page_identity", {}).get("valid") for sample in samples):
        invalid_reasons.append("page_identity_invalid")
    identity_keys = [
        str(sample.get("page_identity", {}).get("identity_key") or "")
        for sample in samples
        if sample.get("page_identity", {}).get("valid")
    ]
    if identity_keys and len(set(identity_keys)) != 1:
        invalid_reasons.append("page_identity_changed")
    if any(
        not sample.get(role, {}).get("valid")
        for sample in samples
        for role in ("response_roi", "ambient_roi")
    ):
        invalid_reasons.append("required_roi_sample_unavailable")
    if not runtime.get("valid"):
        invalid_reasons.append("runtime_or_navigation_invalid")
    if run_kind == "hover":
        if not action.get("hover_completed"):
            invalid_reasons.append("real_hover_action_not_completed")
        if not action.get("leave_completed"):
            invalid_reasons.append("real_mouseleave_action_not_completed")
        if trusted_enter_count < 1:
            invalid_reasons.append("trusted_hover_event_not_observed")
        if trusted_leave_count < 1:
            invalid_reasons.append("trusted_mouseleave_event_not_observed")

    return {
        "run_kind": run_kind,
        "run_index": run_index,
        "target_resolution": dict(target_resolution),
        "action": dict(action),
        "event_audit": {
            **dict(event_audit),
            "trusted_event_count": len(trusted_events),
            "trusted_enter_event_count": trusted_enter_count,
            "trusted_leave_event_count": trusted_leave_count,
        },
        "runtime": dict(runtime),
        "sample_order": phases,
        "samples": samples,
        "objective_trace": {
            "response_changed_pixel_ratio_from_before": response_ratios,
            "ambient_changed_pixel_ratio_from_before": ambient_ratios,
            "unique_response_dom_state_count": len(set(response_signatures)),
            "unique_ambient_dom_state_count": len(set(ambient_signatures)),
            "maximum_response_animation_count": max(animation_counts, default=0),
        },
        "evidence_valid": not invalid_reasons,
        "invalid_reasons": list(dict.fromkeys(invalid_reasons)),
    }


def _invalid_run(
    *,
    run_kind: str,
    run_index: int,
    reason: str,
    target_resolution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "run_kind": run_kind,
        "run_index": run_index,
        "target_resolution": dict(target_resolution or {"valid": False}),
        "action": {},
        "event_audit": {"events": [], "audit_missing": True},
        "runtime": {"valid": False, "events": []},
        "sample_order": [],
        "samples": [],
        "objective_trace": {
            "response_changed_pixel_ratio_from_before": {},
            "ambient_changed_pixel_ratio_from_before": {},
            "unique_response_dom_state_count": 0,
            "unique_ambient_dom_state_count": 0,
            "maximum_response_animation_count": 0,
        },
        "evidence_valid": False,
        "invalid_reasons": [reason],
    }


def _resolve_run_bindings(page: Any, binding: HoverTargetBinding, spec: HoverMotionSpec) -> dict[str, Any]:
    target = _element_state(page, binding.target_selector, "hover_target")
    response = _composite_element_state(
        page,
        selector=binding.response_selector,
        member_selectors=binding.response_member_selectors,
        clip_mode=binding.response_clip_mode,
        role="response",
    )
    ambient = _composite_element_state(
        page,
        selector=binding.ambient_selector,
        member_selectors=binding.ambient_member_selectors,
        clip_mode=binding.ambient_clip_mode,
        role="ambient_reference",
    )
    try:
        viewport = dict(page.evaluate("() => ({width: innerWidth, height: innerHeight})") or {})
    except Exception as exc:
        viewport = {"error": f"viewport_capture_failed:{type(exc).__name__}:{str(exc)[:240]}"}
    response_clip = _clip_from_state(response, viewport, spec.roi_padding_px)
    ambient_clip = _clip_from_state(ambient, viewport, spec.roi_padding_px)
    neutral_x, neutral_y = spec.neutral_pointer
    neutral_in_viewport = bool(
        isinstance(viewport.get("width"), (int, float))
        and isinstance(viewport.get("height"), (int, float))
        and neutral_x < int(viewport["width"])
        and neutral_y < int(viewport["height"])
    )
    bbox = target.get("bbox") or {}
    try:
        neutral_hits_target = bool(
            float(bbox["x"]) <= neutral_x <= float(bbox["x"]) + float(bbox["width"])
            and float(bbox["y"]) <= neutral_y <= float(bbox["y"]) + float(bbox["height"])
        )
    except (KeyError, TypeError, ValueError):
        neutral_hits_target = False
    valid = bool(
        target.get("valid")
        and target.get("visually_visible")
        and target.get("center_hit_test")
        and response.get("valid")
        and ambient.get("valid")
        and response_clip
        and ambient_clip
        and neutral_in_viewport
        and not neutral_hits_target
    )
    return {
        "valid": valid,
        "target": target,
        "response": response,
        "ambient": ambient,
        "viewport": viewport,
        "response_clip": response_clip,
        "ambient_clip": ambient_clip,
        "neutral_pointer_in_viewport": neutral_in_viewport,
        "neutral_pointer_hits_target": neutral_hits_target,
    }


def _collect_run(
    page: Any,
    *,
    spec: HoverMotionSpec,
    binding: HoverTargetBinding,
    prepare_run: PrepareRun,
    run_kind: str,
    run_index: int,
    artifact_dir: Path | None,
    artifact_prefix: str,
    trace_origin_s: float | None,
) -> dict[str, Any]:
    try:
        prepare_run(page, binding.target_id, run_kind, run_index)
    except Exception as exc:
        return _invalid_run(
            run_kind=run_kind,
            run_index=run_index,
            reason=f"prepare_run_failed:{type(exc).__name__}:{str(exc)[:240]}",
        )

    runtime = _RuntimeRecorder(page, trace_origin_s)
    runtime.start()
    frames: list[_CapturedSample] = []
    collection_errors: list[str] = []
    action: dict[str, Any] = {
        "executor": "playwright",
        "hover_method": "locator.hover" if run_kind == "hover" else None,
        "hover_attempted": False,
        "hover_completed": False,
        "leave_attempted": False,
        "leave_completed": False,
        "neutral_pointer": list(spec.neutral_pointer),
    }
    event_audit: dict[str, Any] = {"events": [], "audit_missing": run_kind == "hover"}
    origin: float | None = None
    resolution: dict[str, Any] = {"valid": False}
    token = f"{_slug(binding.target_id)}-{run_kind}-{run_index}-{time.monotonic_ns()}"

    def trace_relative_time_ms() -> float | None:
        if trace_origin_s is None:
            return None
        return _round((time.monotonic() - trace_origin_s) * 1000, 3)

    try:
        page.mouse.move(*spec.neutral_pointer)
        page.wait_for_timeout(spec.pre_run_settle_ms)
        resolution = _resolve_run_bindings(page, binding, spec)
        if not resolution.get("valid"):
            collection_errors.append("declared_target_or_roi_not_resolved")
        else:
            response_clip = resolution["response_clip"]
            ambient_clip = resolution["ambient_clip"]
            frames.append(
                _capture_sample(
                    page,
                    spec=spec,
                    binding=binding,
                    phase="before",
                    scheduled_offset_ms=None,
                    response_clip=response_clip,
                    ambient_clip=ambient_clip,
                    artifact_dir=artifact_dir,
                    artifact_prefix=artifact_prefix,
                    run_kind=run_kind,
                    run_index=run_index,
                )
            )
            if run_kind == "hover":
                try:
                    page.locator(binding.target_selector).evaluate(
                        _INSTALL_HOVER_AUDIT_JS,
                        {"token": token, "targetId": binding.target_id},
                    )
                except Exception as exc:
                    collection_errors.append(f"hover_audit_install_failed:{type(exc).__name__}:{str(exc)[:240]}")
            origin = time.monotonic()
            if run_kind == "hover":
                action["hover_attempted"] = True
                action["hover_attempted_trace_relative_time_ms"] = trace_relative_time_ms()
                try:
                    hover_kwargs: dict[str, Any] = {"timeout": spec.action_timeout_ms}
                    if binding.target_position is not None:
                        hover_kwargs["position"] = {
                            "x": binding.target_position[0],
                            "y": binding.target_position[1],
                        }
                    action["hover_position"] = (
                        list(binding.target_position) if binding.target_position is not None else "locator_center"
                    )
                    page.locator(binding.target_selector).hover(**hover_kwargs)
                    action["hover_completed"] = True
                    action["hover_completed_trace_relative_time_ms"] = trace_relative_time_ms()
                except Exception as exc:
                    action["hover_error"] = f"{type(exc).__name__}:{str(exc)[:240]}"

            for phase, offset in (
                ("enter", spec.enter_delay_ms),
                ("mid", spec.mid_offset_ms),
                ("settled", spec.settled_offset_ms),
            ):
                _wait_until(page, origin, offset)
                frames.append(
                    _capture_sample(
                        page,
                        spec=spec,
                        binding=binding,
                        phase=phase,
                        scheduled_offset_ms=offset,
                        response_clip=response_clip,
                        ambient_clip=ambient_clip,
                        artifact_dir=artifact_dir,
                        artifact_prefix=artifact_prefix,
                        run_kind=run_kind,
                        run_index=run_index,
                    )
                )
            action["leave_attempted"] = True
            action["leave_attempted_trace_relative_time_ms"] = trace_relative_time_ms()
            leave_origin = time.monotonic()
            try:
                page.mouse.move(*spec.neutral_pointer)
                action["leave_completed"] = True
                action["leave_completed_trace_relative_time_ms"] = trace_relative_time_ms()
            except Exception as exc:
                action["leave_error"] = f"{type(exc).__name__}:{str(exc)[:240]}"
            _wait_until(page, leave_origin, spec.leave_settle_ms)
            frames.append(
                _capture_sample(
                    page,
                    spec=spec,
                    binding=binding,
                    phase="leave",
                    scheduled_offset_ms=spec.leave_settle_ms,
                    response_clip=response_clip,
                    ambient_clip=ambient_clip,
                    artifact_dir=artifact_dir,
                    artifact_prefix=artifact_prefix,
                    run_kind=run_kind,
                    run_index=run_index,
                )
            )
    except Exception as exc:
        collection_errors.append(f"run_collection_failed:{type(exc).__name__}:{str(exc)[:240]}")
    finally:
        if run_kind == "hover":
            try:
                event_audit = dict(page.evaluate(_READ_HOVER_AUDIT_JS, token) or {})
            except Exception as exc:
                collection_errors.append(f"hover_audit_read_failed:{type(exc).__name__}:{str(exc)[:240]}")
        runtime.stop()
    return _summarize_run(
        frames,
        run_kind=run_kind,
        run_index=run_index,
        target_resolution=resolution,
        action=action,
        event_audit=event_audit,
        runtime=runtime.as_dict(),
        origin=origin,
        trace_origin_s=trace_origin_s,
        collection_errors=collection_errors,
    )


def _phase_value(run: Mapping[str, Any], phase: str, *path: str) -> Any:
    sample = _phase_map(run.get("samples") or []).get(phase, {})
    value: Any = sample
    for key in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(key)
    return value


def _target_observations(
    baseline: Mapping[str, Any], hover_runs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    baseline_response = baseline.get("objective_trace", {}).get("response_changed_pixel_ratio_from_before", {})
    baseline_ambient = baseline.get("objective_trace", {}).get("ambient_changed_pixel_ratio_from_before", {})
    comparison_rows: list[dict[str, Any]] = []
    for run in hover_runs:
        response_ratios = run.get("objective_trace", {}).get("response_changed_pixel_ratio_from_before", {})
        ambient_ratios = run.get("objective_trace", {}).get("ambient_changed_pixel_ratio_from_before", {})
        phases: dict[str, Any] = {}
        for phase in ("enter", "mid", "settled"):
            response_ratio = response_ratios.get(phase)
            nuisance_values = [baseline_response.get(phase), baseline_ambient.get(phase), ambient_ratios.get(phase)]
            comparable_nuisance = [float(value) for value in nuisance_values if isinstance(value, (int, float))]
            nuisance_ratio = max(comparable_nuisance) if comparable_nuisance else None
            excess = (
                _round(float(response_ratio) - nuisance_ratio)
                if isinstance(response_ratio, (int, float)) and nuisance_ratio is not None
                else None
            )
            phases[phase] = {
                "response_changed_pixel_ratio": response_ratio,
                "maximum_ambient_or_no_input_ratio": nuisance_ratio,
                "excess_changed_pixel_ratio": excess,
                "strictly_above_ambient": bool(excess is not None and excess > 0),
            }
        comparison_rows.append(
            {
                "run_index": run.get("run_index"),
                "phases": phases,
                "phases_strictly_above_ambient": [
                    phase for phase, row in phases.items() if row["strictly_above_ambient"]
                ],
                "local_pixel_change_above_ambient_observed": any(
                    row["strictly_above_ambient"] for row in phases.values()
                ),
                "geometry_or_style_state_changed": (
                    int(run.get("objective_trace", {}).get("unique_response_dom_state_count") or 0) > 1
                ),
            }
        )

    first, second = hover_runs
    comparisons: dict[str, bool | None] = {}
    for phase in ("before", "settled", "leave"):
        for field, path in (
            ("pixel", ("response_roi", "pixel", "sha256")),
            ("dom", ("response_dom_signature",)),
        ):
            left = _phase_value(first, phase, *path)
            right = _phase_value(second, phase, *path)
            comparisons[f"{phase}_{field}_match"] = left == right if left is not None and right is not None else None
    comparable = all(value is not None for value in comparisons.values())
    signal_presence = [row["local_pixel_change_above_ambient_observed"] for row in comparison_rows]


    dom_checks = [
        value
        for key, value in comparisons.items()
        if key.endswith("_dom_match") and value is not None
    ]
    repeat_stable = bool(
        signal_presence[0] == signal_presence[1]
        and dom_checks
        and all(dom_checks)
    )
    return {
        "ambient_baseline_available": bool(baseline.get("evidence_valid")),
        "hover_run_comparisons": comparison_rows,
        "trusted_hover_event_each_run": all(
            int(run.get("event_audit", {}).get("trusted_enter_event_count") or 0) > 0 for run in hover_runs
        ),
        "trusted_mouseleave_event_each_run": all(
            int(run.get("event_audit", {}).get("trusted_leave_event_count") or 0) > 0 for run in hover_runs
        ),
        "local_pixel_change_above_ambient_each_run": all(signal_presence),
        "geometry_or_style_state_changed_each_run": all(
            row["geometry_or_style_state_changed"] for row in comparison_rows
        ),
        "repeat_stability": {
            "comparable": comparable,
            "phase_checks": comparisons,
            "signal_presence_matches": signal_presence[0] == signal_presence[1],
            "exact_pixel_phase_is_diagnostic_only": True,
            "stable": repeat_stable,
        },
    }


def collect_hover_motion_evidence(
    page: Any,
    spec: HoverMotionSpec,
    prepare_run: PrepareRun,
    *,
    artifact_dir: Path | None = None,
    artifact_prefix: str = "",
    timeline_origin_s: float | None = None,
) -> dict[str, Any]:


    spec = spec.validated()
    if not callable(prepare_run):
        raise HoverMotionPlanError("prepare_run must be callable")
    artifact_dir = artifact_dir.resolve() if artifact_dir is not None else None
    target_evidence: list[dict[str, Any]] = []
    for binding in spec.targets:
        baseline = _collect_run(
            page,
            spec=spec,
            binding=binding,
            prepare_run=prepare_run,
            run_kind="ambient_baseline",
            run_index=0,
            artifact_dir=artifact_dir,
            artifact_prefix=artifact_prefix,
            trace_origin_s=timeline_origin_s,
        )
        hover_runs = [
            _collect_run(
                page,
                spec=spec,
                binding=binding,
                prepare_run=prepare_run,
                run_kind="hover",
                run_index=run_index,
                artifact_dir=artifact_dir,
                artifact_prefix=artifact_prefix,
                trace_origin_s=timeline_origin_s,
            )
            for run_index in range(2)
        ]
        observations = _target_observations(baseline, hover_runs)
        runs = [baseline, *hover_runs]
        invalid_reasons = sorted(
            {
                reason
                for run in runs
                for reason in run.get("invalid_reasons") or []
            }
        )
        target_evidence.append(
            {
                "target_id": binding.target_id,
                "binding": {
                    "target_selector": binding.target_selector,
                    "response_selector": binding.response_selector,
                    "ambient_selector": binding.ambient_selector,
                    "target_position": list(binding.target_position) if binding.target_position is not None else None,
                    "response_member_selectors": list(binding.response_member_selectors),
                    "ambient_member_selectors": list(binding.ambient_member_selectors),
                    "response_channels": list(binding.response_channels),
                    "ambient_reference_targets": list(binding.ambient_reference_targets),
                    "response_clip_mode": binding.response_clip_mode,
                    "ambient_clip_mode": binding.ambient_clip_mode,
                },
                "ambient_baseline_run": baseline,
                "hover_runs": hover_runs,
                "objective_observations": observations,
                "evidence_valid": all(run.get("evidence_valid") for run in runs),
                "invalid_reasons": invalid_reasons,
            }
        )

    invalid_reasons = sorted(
        {
            f"{target['target_id']}:{reason}"
            for target in target_evidence
            for reason in target.get("invalid_reasons") or []
        }
    )
    evidence_valid = all(target["evidence_valid"] for target in target_evidence)
    return {
        "schema_version": SCHEMA_VERSION,
        "strategy_id": STRATEGY_ID,
        "score": None,
        "semantic_verdict": None,
        "protocol": {
            "target_resolution": "frozen_dispatch_binding_unique_visible_hit_tested",
            "selector_source": "runtime_dispatch_or_explicit_synthetic_collector_test",
            "action_executor": "playwright_locator_hover",
            "fallback_selector_budget": 0,
            "retry_budget": 0,
            "ambient_baseline_runs_per_target": 1,
            "real_hover_runs_per_target": 2,
            "required_phases": list(REQUIRED_PHASES),
            "fixed_screen_roi": True,
            "page_reset_owned_by_caller": True,
            "trace_clock": "monotonic_relative_ms" if timeline_origin_s is not None else None,
            "trace_origin_supplied_by_caller": timeline_origin_s is not None,
        },
        "contract": {
            "expected_page_identity": spec.expected_page_identity,
            "page_identity_selector": spec.page_identity_selector,
            "expected_observation": spec.expected_observation,
            "source_span": spec.source_span,
            "mouseleave_expectation": spec.mouseleave_expectation,
            "neutral_pointer": list(spec.neutral_pointer),
            "targets": [
                {
                    "target_id": target.target_id,
                    "target_selector": target.target_selector,
                    "response_selector": target.response_selector,
                    "ambient_selector": target.ambient_selector,
                    "target_position": list(target.target_position) if target.target_position is not None else None,
                    "response_member_selectors": list(target.response_member_selectors),
                    "ambient_member_selectors": list(target.ambient_member_selectors),
                    "response_channels": list(target.response_channels),
                    "ambient_reference_targets": list(target.ambient_reference_targets),
                    "response_clip_mode": target.response_clip_mode,
                    "ambient_clip_mode": target.ambient_clip_mode,
                }
                for target in spec.targets
            ],
        },
        "targets": target_evidence,
        "objective_summary": {
            "evidence_valid": evidence_valid,
            "collection_complete": evidence_valid,
            "invalid_reasons": invalid_reasons,
            "declared_target_count": len(target_evidence),
            "valid_target_evidence_count": sum(target["evidence_valid"] for target in target_evidence),
            "trusted_hover_delivery_targets": [
                target["target_id"]
                for target in target_evidence
                if target["objective_observations"]["trusted_hover_event_each_run"]
            ],
            "trusted_mouseleave_delivery_targets": [
                target["target_id"]
                for target in target_evidence
                if target["objective_observations"]["trusted_mouseleave_event_each_run"]
            ],
            "targets_with_local_pixel_change_above_ambient": [
                target["target_id"]
                for target in target_evidence
                if target["objective_observations"]["local_pixel_change_above_ambient_each_run"]
            ],
            "targets_with_geometry_or_style_state_change": [
                target["target_id"]
                for target in target_evidence
                if target["objective_observations"]["geometry_or_style_state_changed_each_run"]
            ],
            "repeat_stable_targets": [
                target["target_id"]
                for target in target_evidence
                if target["objective_observations"]["repeat_stability"]["stable"]
            ],
        },
    }


__all__ = [
    "HoverMotionPlanError",
    "HoverMotionSpec",
    "HoverTargetBinding",
    "REQUIRED_PHASES",
    "SCHEMA_VERSION",
    "STRATEGY_ID",
    "collect_hover_motion_evidence",
]
