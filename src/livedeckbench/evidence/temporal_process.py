from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

PROCESS_PATH_STRATEGY = "animation.process_path_progression"
AUTO_STAGED_STRATEGY = "process.auto_staged_sequence"
SUPPORTED_STRATEGIES = frozenset({PROCESS_PATH_STRATEGY, AUTO_STAGED_STRATEGY})
SCHEMA_VERSION = "novapptbench_temporal_process_evidence_v2"
SAMPLE_INTERVAL_MS = 50
MAX_TIMEOUT_MS = 24_000

EVALUATOR_INVALID = "evaluator_invalid"
SCOREABLE = "scoreable"
SCOREABLE_NEGATIVE = "scoreable_negative"


@dataclass(frozen=True)
class TemporalTargetBinding:


    target_id: str
    kind: Literal["node", "edge", "region", "observation"]
    selector: str
    semantic_label: str = ""
    response_channel: Literal["", "position", "text", "state"] = ""
    response_relation: Literal["", "follows_stage"] = ""
    state_attribute: str | None = "data-process-state"
    active_values: tuple[str, ...] = ("active", "complete", "completed", "current", "done", "true", "1")
    active_classes: tuple[str, ...] = ("active", "complete", "completed", "current", "done")
    visible_is_active: bool = False

    def __post_init__(self) -> None:
        if not self.target_id.strip():
            raise ValueError("target_id must not be empty")
        if self.kind not in {"node", "edge", "region", "observation"}:
            raise ValueError(f"unsupported target kind: {self.kind}")
        if not self.selector.strip():
            raise ValueError(f"selector must not be empty for target {self.target_id}")
        if self.kind == "observation":
            if self.response_channel not in {"position", "text", "state"}:
                raise ValueError(f"observation {self.target_id} needs a typed response channel")
            if self.response_relation != "follows_stage":
                raise ValueError(f"observation {self.target_id} needs response_relation=follows_stage")
        if not self.visible_is_active and not self.state_attribute and not self.active_classes:
            raise ValueError(f"target {self.target_id} has no deterministic active-state binding")


@dataclass(frozen=True)
class TemporalStageBinding:


    stage_id: str
    ordinal: int
    semantic_label: str
    target_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.stage_id.strip():
            raise ValueError("stage_id must not be empty")
        if self.ordinal < 1:
            raise ValueError("stage ordinal must be positive")
        if not self.semantic_label.strip():
            raise ValueError(f"stage {self.stage_id} needs a semantic label")
        if not self.target_ids or any(not target_id.strip() for target_id in self.target_ids):
            raise ValueError(f"stage {self.stage_id} needs non-empty target IDs")
        if len(self.target_ids) != len(set(self.target_ids)):
            raise ValueError(f"stage {self.stage_id} contains duplicate target IDs")


def _coerce_stage_binding(value: Any, index: int) -> TemporalStageBinding:
    if isinstance(value, TemporalStageBinding):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"stage_contract[{index}] must be a typed stage object")
    raw_targets = value.get("target_ids") or value.get("targets") or value.get("members")
    if isinstance(raw_targets, str):
        target_ids = (raw_targets.strip(),)
    elif isinstance(raw_targets, Sequence) and not isinstance(raw_targets, (str, bytes)):
        target_ids = tuple(
            str(
                target.get("target_id") or target.get("id") or ""
                if isinstance(target, Mapping)
                else target
            ).strip()
            for target in raw_targets
        )
    else:
        target_ids = ()
    return TemporalStageBinding(
        stage_id=str(value.get("stage_id") or value.get("id") or f"stage_{index + 1}"),
        ordinal=int(value.get("ordinal") or value.get("order") or index + 1),
        semantic_label=str(
            value.get("semantic_label")
            or value.get("label")
            or value.get("name")
            or value.get("state")
            or value.get("checkpoint")
            or ""
        ),
        target_ids=target_ids,
    )


@dataclass(frozen=True)
class TemporalProcessSpec:


    strategy_id: str
    expected_page_identity: str
    targets: tuple[TemporalTargetBinding, ...]
    expected_stages: tuple[tuple[str, ...], ...]
    stage_contract: tuple[TemporalStageBinding | Mapping[str, Any], ...]
    terminal_targets: tuple[str, ...]
    path_binding_mode: Literal["element_edges", "region_video"] = "element_edges"
    declared_segments: tuple[str, ...] = ()
    minimum_distinct_states: int = 3
    sample_interval_ms: int = SAMPLE_INTERVAL_MS
    timeout_ms: int = 4_500
    terminal_stability_samples: int = 2
    minimum_samples: int = 3

    def __post_init__(self) -> None:
        normalized_stages = tuple(
            _coerce_stage_binding(value, index)
            for index, value in enumerate(self.stage_contract)
        )
        object.__setattr__(self, "stage_contract", normalized_stages)
        if self.strategy_id not in SUPPORTED_STRATEGIES:
            raise ValueError(f"unsupported temporal process strategy: {self.strategy_id}")
        if not self.expected_page_identity.strip():
            raise ValueError("expected_page_identity must not be empty")
        if not self.targets:
            raise ValueError("at least one target binding is required")
        target_ids = [target.target_id for target in self.targets]
        if len(target_ids) != len(set(target_ids)):
            raise ValueError("target IDs must be unique")
        if not self.expected_stages or any(not stage for stage in self.expected_stages):
            raise ValueError("expected_stages must contain at least one non-empty stage")
        if len(normalized_stages) != len(self.expected_stages):
            raise ValueError("stage_contract must describe every expected stage exactly once")
        if [stage.ordinal for stage in normalized_stages] != list(
            range(1, len(normalized_stages) + 1)
        ):
            raise ValueError("stage_contract ordinals must be contiguous and one-based")
        if len({stage.stage_id for stage in normalized_stages}) != len(normalized_stages):
            raise ValueError("stage_contract stage IDs must be unique")
        if tuple(stage.target_ids for stage in normalized_stages) != self.expected_stages:
            raise ValueError("stage_contract target IDs must match expected_stages in order")
        flattened = [target_id for stage in self.expected_stages for target_id in stage]
        if len(flattened) != len(set(flattened)):
            raise ValueError("each target may appear in exactly one expected stage")
        staged_target_ids = {
            target.target_id for target in self.targets if target.kind in {"node", "edge"}
        }
        if set(flattened) != staged_target_ids:
            raise ValueError(
                "expected_stages must cover every target node/edge binding exactly once; "
                "regions and observations are evidence-only"
            )
        if not self.terminal_targets or not set(self.terminal_targets).issubset(staged_target_ids):
            raise ValueError("terminal_targets must be a non-empty subset of target IDs")
        node_count = sum(target.kind == "node" for target in self.targets)
        edge_count = sum(target.kind == "edge" for target in self.targets)
        region_count = sum(target.kind == "region" for target in self.targets)
        if node_count < 2:
            raise ValueError("a temporal process requires at least two declared nodes")
        if self.path_binding_mode not in {"element_edges", "region_video"}:
            raise ValueError(f"unsupported path binding mode: {self.path_binding_mode}")
        if self.strategy_id == PROCESS_PATH_STRATEGY:
            if self.path_binding_mode == "element_edges" and (edge_count < 1 or region_count):
                raise ValueError("element-edge path evidence requires edges and no process region")
            if self.path_binding_mode == "region_video":
                if edge_count or region_count != 1:
                    raise ValueError("region-video path evidence requires one region and no edge bindings")
                if len(self.declared_segments) != node_count - 1:
                    raise ValueError("region-video path evidence must preserve every declared segment label")
        elif region_count or self.path_binding_mode != "element_edges" or self.declared_segments:
            raise ValueError("process regions and declared segments are only valid for process paths")
        if self.minimum_distinct_states < 2:
            raise ValueError("minimum_distinct_states must be at least two")
        if self.minimum_samples < 2:
            raise ValueError("minimum_samples must be at least two")
        if self.sample_interval_ms != SAMPLE_INTERVAL_MS:
            raise ValueError(f"sample_interval_ms must be exactly {SAMPLE_INTERVAL_MS} ms")
        if self.timeout_ms > MAX_TIMEOUT_MS:
            raise ValueError(f"timeout_ms must not exceed {MAX_TIMEOUT_MS} ms")
        if self.timeout_ms < self.sample_interval_ms * (self.minimum_samples - 1):
            raise ValueError("timeout_ms is too short for the required dense samples")
        if self.terminal_stability_samples < 1:
            raise ValueError("terminal_stability_samples must be positive")


_INSTALL_INPUT_AUDIT_JS = r"""
() => {
  if (!window.__novapptTemporalProcessInputAuditInstalled) {
    window.__novapptTemporalProcessInputAuditInstalled = true;
    window.__novapptTemporalProcessInputEvents = [];
    const record = event => {
      if (!event.isTrusted) return;
      const target = event.target || {};
      window.__novapptTemporalProcessInputEvents.push({
        type: event.type,
        at: Number(performance.now().toFixed(3)),
        tag: String(target.tagName || '').toLowerCase(),
        id: String(target.id || '')
      });
    };
    for (const type of ['click', 'pointerdown', 'pointerup', 'mousedown', 'mouseup', 'keydown', 'input', 'change']) {
      addEventListener(type, record, true);
    }
  }
  window.__novapptTemporalProcessInputEvents = [];
}
"""


_READ_SAMPLE_JS = r"""
bindings => {
  const visible = element => {
    if (!element) return false;
    let node = element;
    while (node && node.nodeType === 1) {
      const style = getComputedStyle(node);
      if (style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity || '1') <= 0.02) {
        return false;
      }
      node = node.parentElement;
    }
    const rect = element.getBoundingClientRect();
    return rect.width > 1 && rect.height > 1 && rect.bottom > 0 && rect.right > 0
      && rect.top < innerHeight && rect.left < innerWidth;
  };
  const structuralSlides = [
    ...document.querySelectorAll(
      '.slide,[data-slide],section,.page,[class*="slide"],[class*="page"]'
    )
  ];
  const directDeckChildren = [
    ...document.querySelectorAll('#deck > *, .deck > *, main > *')
  ];
  const slideCandidates = [...new Set([...structuralSlides, ...directDeckChildren])].filter(element => {
    const rect = element.getBoundingClientRect();
    const classes = typeof element.className === 'string' ? element.className : '';
    const explicit = /(^|\s)active(\s|$)/i.test(classes)
      || element.getAttribute('aria-hidden') === 'false'
      || element.getAttribute('aria-current') === 'true';
    return explicit || (rect.width > innerWidth * 0.4 && rect.height > innerHeight * 0.4);
  });
  const explicitlyActive = element => {
    const classes = typeof element.className === 'string' ? element.className : '';
    const style = getComputedStyle(element);
    return style.display !== 'none' && style.visibility !== 'hidden' && (
      /(^|\s)active(\s|$)/i.test(classes)
      || element.getAttribute('aria-hidden') === 'false'
      || element.getAttribute('aria-current') === 'true'
    );
  };
  const activeSlide = slideCandidates.find(explicitlyActive) || slideCandidates.find(visible) || null;
  let pageIdentity = '';
  let pageIdentityReliable = false;
  if (activeSlide) {
    const dataSlide = activeSlide.getAttribute('data-slide') || '';
    if (dataSlide) {
      pageIdentity = `data-slide:${dataSlide}`;
      pageIdentityReliable = true;
    } else if (activeSlide.id) {
      pageIdentity = `id:${activeSlide.id}`;
      pageIdentityReliable = true;
    } else {
      pageIdentity = `slide-index:${slideCandidates.indexOf(activeSlide) + 1}`;
      pageIdentityReliable = true;
    }
  }
  const targets = bindings.map(binding => {
    const matches = [...document.querySelectorAll(binding.selector)];
    const element = matches[0] || null;
    const isVisible = visible(element);
    const stateValue = element && binding.state_attribute
      ? String(element.getAttribute(binding.state_attribute) || '').toLowerCase()
      : '';
    const classes = element ? [...element.classList].map(value => value.toLowerCase()) : [];
    const activeValues = new Set((binding.active_values || []).map(value => String(value).toLowerCase()));
    const activeClasses = new Set((binding.active_classes || []).map(value => String(value).toLowerCase()));
    const stateMatches = Boolean(stateValue && activeValues.has(stateValue));
    const semanticStateClasses = classes.filter(value => (
      activeClasses.has(value)
      || /(^|[-_])(active|complete|completed|current|done)([-_]|$)/i.test(value)
    ));
    const classMatches = semanticStateClasses.length > 0;
    const rect = element ? element.getBoundingClientRect() : null;
    const style = element ? getComputedStyle(element) : null;
    return {
      target_id: binding.target_id,
      kind: binding.kind,
      semantic_label: binding.semantic_label || '',
      selector: binding.selector,
      match_count: matches.length,
      present: Boolean(element),
      visible: isVisible,
      active: Boolean(isVisible && (binding.visible_is_active || stateMatches || classMatches)),
      state_value: stateValue,
      matched_active_classes: semanticStateClasses,
      bbox: rect ? [rect.x, rect.y, rect.width, rect.height].map(value => Number(value.toFixed(3))) : [],
      transform: style ? String(style.transform || '') : '',
      text: element ? String(element.innerText || element.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 160) : ''
    };
  });
  return {
    browser_time_ms: Number(performance.now().toFixed(3)),
    url: location.href,
    page_identity: pageIdentity,
    page_identity_reliable: pageIdentityReliable,
    targets,
    trusted_input_events: (window.__novapptTemporalProcessInputEvents || []).slice()
  };
}
"""


def _binding_payload(target: TemporalTargetBinding) -> dict[str, Any]:
    return {
        "target_id": target.target_id,
        "kind": target.kind,
        "semantic_label": target.semantic_label,
        "response_channel": target.response_channel,
        "response_relation": target.response_relation,
        "selector": target.selector,
        "state_attribute": target.state_attribute,
        "active_values": list(target.active_values),
        "active_classes": list(target.active_classes),
        "visible_is_active": target.visible_is_active,
    }


def _stage_payload(stage: TemporalStageBinding) -> dict[str, Any]:
    return {
        "stage_id": stage.stage_id,
        "ordinal": stage.ordinal,
        "semantic_label": stage.semantic_label,
        "target_ids": list(stage.target_ids),
    }


def read_temporal_page_identity(page: Any) -> str:


    sample = dict(page.evaluate(_READ_SAMPLE_JS, []) or {})
    identity = str(sample.get("page_identity") or "")
    if not sample.get("page_identity_reliable") or not identity:
        raise RuntimeError("active page identity is unavailable or unreliable")
    return identity


def expected_temporal_page_identity(page: Any, page_number: int) -> str:


    identity = page.evaluate(
        r"""expected => {
          const root=document.querySelector(`[data-slide="${expected}"]`);
          if(root) return `data-slide:${root.getAttribute('data-slide')}`;
          const slides=[...document.querySelectorAll('.slide,section')];
          const candidate=slides[expected-1];
          if(candidate&&candidate.id) return `id:${candidate.id}`;
          return candidate ? `slide-index:${expected}` : '';
        }""",
        int(page_number),
    )
    value = str(identity or "")
    if not value:
        raise RuntimeError(f"target page {page_number} identity is unavailable")
    return value


def temporal_state_signature(sample: Mapping[str, Any]) -> str:


    targets = sorted(
        (
            str(target.get("target_id") or ""),
            bool(target.get("present")),
            bool(target.get("visible")),
            bool(target.get("active")),
            str(target.get("state_value") or ""),
            tuple(sorted(str(value) for value in target.get("matched_active_classes") or [])),
        )
        for target in sample.get("targets") or []
        if isinstance(target, Mapping) and str(target.get("kind") or "") != "observation"
    )
    payload = {
        "page_identity": str(sample.get("page_identity") or ""),
        "targets": targets,
    }
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def deduplicate_temporal_states(samples: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:


    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_sample in samples:
        sample = dict(raw_sample)
        signature = str(sample.get("state_signature") or temporal_state_signature(sample))
        if signature in seen:
            continue
        seen.add(signature)
        sample["state_signature"] = signature
        unique.append(sample)
    return unique


def _target_first_active(samples: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    first_active: dict[str, int] = {}
    for position, sample in enumerate(samples):
        sample_index = int(sample.get("sample_index", position))
        for target in sample.get("targets") or []:
            if isinstance(target, Mapping) and target.get("active"):
                target_id = str(target.get("target_id") or "")
                first_active.setdefault(target_id, sample_index)
    return first_active


def summarize_temporal_samples(
    samples: Sequence[Mapping[str, Any]],
    spec: TemporalProcessSpec,
    *,
    runtime_errors: Sequence[str] = (),
    document_navigations: Sequence[str] = (),
    sampling_errors: Sequence[str] = (),
) -> dict[str, Any]:


    unique_states = deduplicate_temporal_states(samples)
    first_active = _target_first_active(samples)
    staged_target_ids = [
        target.target_id for target in spec.targets if target.kind in {"node", "edge"}
    ]
    observed_ids = [target_id for target_id in staged_target_ids if target_id in first_active]
    nodes_expected = [target.target_id for target in spec.targets if target.kind == "node"]
    edges_expected = [target.target_id for target in spec.targets if target.kind == "edge"]
    regions_expected = [target.target_id for target in spec.targets if target.kind == "region"]
    observations_expected = [
        target.target_id for target in spec.targets if target.kind == "observation"
    ]
    nodes_observed = [target_id for target_id in nodes_expected if target_id in first_active]
    edges_observed = [target_id for target_id in edges_expected if target_id in first_active]
    regions_observed = [target_id for target_id in regions_expected if target_id in first_active]

    observation_trajectories: dict[str, dict[str, Any]] = {}
    for observation_id in observations_expected:
        binding = next(target for target in spec.targets if target.target_id == observation_id)
        points: list[dict[str, Any]] = []
        for position, sample in enumerate(samples):
            target = next(
                (
                    row
                    for row in sample.get("targets") or []
                    if isinstance(row, Mapping)
                    and str(row.get("target_id") or "") == observation_id
                ),
                None,
            )
            if not isinstance(target, Mapping) or not target.get("present"):
                continue
            bbox = [float(value) for value in (target.get("bbox") or [])[:4]]
            center = (
                [round(bbox[0] + bbox[2] / 2.0, 3), round(bbox[1] + bbox[3] / 2.0, 3)]
                if len(bbox) == 4
                else []
            )
            points.append(
                {
                    "sample_index": int(sample.get("sample_index", position)),
                    "elapsed_ms": float(sample.get("elapsed_ms") or 0.0),
                    "visible": bool(target.get("visible")),
                    "bbox": bbox,
                    "center": center,
                    "transform": str(target.get("transform") or ""),
                    "text": str(target.get("text") or ""),
                    "state_value": str(target.get("state_value") or ""),
                }
            )
        visible_points = [point for point in points if point["visible"] and point["center"]]
        x_values = [point["center"][0] for point in visible_points]
        y_values = [point["center"][1] for point in visible_points]
        x_range = round(max(x_values) - min(x_values), 3) if x_values else 0.0
        y_range = round(max(y_values) - min(y_values), 3) if y_values else 0.0
        distinct_transforms = sorted({point["transform"] for point in visible_points})
        distinct_texts = sorted({point["text"] for point in visible_points})
        distinct_states = sorted({point["state_value"] for point in visible_points})
        observation_trajectories[observation_id] = {
            "semantic_label": binding.semantic_label,
            "response_channel": binding.response_channel,
            "response_relation": binding.response_relation,
            "sample_count": len(points),
            "visible_sample_count": len(visible_points),
            "first_visible_sample": (
                visible_points[0]["sample_index"] if visible_points else None
            ),
            "last_visible_sample": (
                visible_points[-1]["sample_index"] if visible_points else None
            ),
            "center_range_px": {"x": x_range, "y": y_range},
            "position_changed": max(x_range, y_range) > 2.0,
            "transform_changed": len(distinct_transforms) > 1,
            "text_changed": len(distinct_texts) > 1,
            "state_changed": len(distinct_states) > 1,
            "distinct_transforms": distinct_transforms[:12],
            "distinct_texts": distinct_texts[:12],
            "distinct_states": distinct_states[:12],
            "points": points[:96],
        }

        stage_points: list[dict[str, Any]] = []
        for stage_index, stage in enumerate(spec.expected_stages):
            activation_samples = [first_active[target_id] for target_id in stage if target_id in first_active]
            if not activation_samples:
                continue
            activation_sample = max(activation_samples)
            point = next(
                (
                    row
                    for row in visible_points
                    if int(row["sample_index"]) >= activation_sample
                ),
                None,
            )
            if point is not None:
                stage_points.append(
                    {
                        "stage_index": stage_index,
                        "activation_sample": activation_sample,
                        **point,
                    }
                )
        transition_checks: list[dict[str, Any]] = []
        for before, after in zip(stage_points, stage_points[1:]):
            center_before = before.get("center") or []
            center_after = after.get("center") or []
            position_delta = (
                max(
                    abs(float(center_after[0]) - float(center_before[0])),
                    abs(float(center_after[1]) - float(center_before[1])),
                )
                if len(center_before) == 2 and len(center_after) == 2
                else 0.0
            )
            channel_changed = {
                "position": position_delta > 2.0 or before.get("transform") != after.get("transform"),
                "text": before.get("text") != after.get("text"),
                "state": before.get("state_value") != after.get("state_value"),
            }[binding.response_channel]
            transition_checks.append(
                {
                    "from_stage_index": before["stage_index"],
                    "to_stage_index": after["stage_index"],
                    "position_delta_px": round(position_delta, 3),
                    "text_changed": before.get("text") != after.get("text"),
                    "state_changed": before.get("state_value") != after.get("state_value"),
                    "transform_changed": before.get("transform") != after.get("transform"),
                    "declared_channel_changed": bool(channel_changed),
                }
            )
        correlated_count = sum(bool(row["declared_channel_changed"]) for row in transition_checks)
        observation_trajectories[observation_id].update(
            {
                "stage_checkpoint_points": stage_points,
                "stage_transition_checks": transition_checks,
                "expected_stage_transition_count": max(0, len(spec.expected_stages) - 1),
                "observed_stage_transition_count": len(transition_checks),
                "correlated_transition_count": correlated_count,
                "follows_stage": bool(transition_checks) and correlated_count == len(transition_checks),
            }
        )

    order_violations: list[dict[str, Any]] = []
    for earlier_position, earlier_stage in enumerate(spec.expected_stages):
        for later_position in range(earlier_position + 1, len(spec.expected_stages)):
            later_stage = spec.expected_stages[later_position]
            for earlier_target in earlier_stage:
                for later_target in later_stage:
                    if earlier_target not in first_active or later_target not in first_active:
                        continue
                    if first_active[earlier_target] >= first_active[later_target]:
                        order_violations.append(
                            {
                                "earlier_target": earlier_target,
                                "earlier_sample": first_active[earlier_target],
                                "later_target": later_target,
                                "later_sample": first_active[later_target],
                            }
                        )

    stage_activation_samples: list[dict[str, Any]] = []
    for stage in spec.stage_contract:
        activations = [first_active[target_id] for target_id in stage.target_ids if target_id in first_active]
        if len(activations) != len(stage.target_ids):
            continue
        stage_activation_samples.append(
            {
                "stage_id": stage.stage_id,
                "ordinal": stage.ordinal,
                "semantic_label": stage.semantic_label,
                "target_ids": list(stage.target_ids),
                "sample_index": max(activations),
            }
        )
    stages_by_sample: dict[int, list[dict[str, Any]]] = {}
    for stage in stage_activation_samples:
        stages_by_sample.setdefault(int(stage["sample_index"]), []).append(stage)
    bundled_stage_groups = [
        {
            "sample_index": sample_index,
            "stage_ids": [str(stage["stage_id"]) for stage in stages],
            "semantic_labels": [str(stage["semantic_label"]) for stage in stages],
        }
        for sample_index, stages in sorted(stages_by_sample.items())
        if len(stages) > 1
    ]

    observed_stages = [
        list(stage) for stage in spec.expected_stages if all(target_id in first_active for target_id in stage)
    ]
    terminal_sample_indices = [
        int(sample.get("sample_index", position))
        for position, sample in enumerate(samples)
        if spec.terminal_targets
        and all(
            any(
                isinstance(target, Mapping)
                and str(target.get("target_id") or "") == target_id
                and bool(target.get("active"))
                for target in sample.get("targets") or []
            )
            for target_id in spec.terminal_targets
        )
    ]
    longest_terminal_streak = 0
    current_terminal_streak = 0
    terminal_index_set = set(terminal_sample_indices)
    for position, sample in enumerate(samples):
        sample_index = int(sample.get("sample_index", position))
        if sample_index in terminal_index_set:
            current_terminal_streak += 1
            longest_terminal_streak = max(longest_terminal_streak, current_terminal_streak)
        else:
            current_terminal_streak = 0

    page_identity_reliable = bool(samples) and all(bool(sample.get("page_identity_reliable")) for sample in samples)
    page_identity_matches = bool(samples) and all(
        str(sample.get("page_identity") or "") == spec.expected_page_identity for sample in samples
    )
    ambiguous_targets = sorted(
        {
            str(target.get("target_id") or "")
            for sample in samples
            for target in sample.get("targets") or []
            if isinstance(target, Mapping) and int(target.get("match_count") or 0) > 1
        }
    )
    trusted_input_events = [
        dict(event)
        for sample in samples[-1:]
        for event in sample.get("trusted_input_events") or []
        if isinstance(event, Mapping)
    ]
    elapsed_values = [float(sample.get("elapsed_ms") or 0.0) for sample in samples]
    sample_gaps = [
        round(elapsed_values[index] - elapsed_values[index - 1], 3) for index in range(1, len(elapsed_values))
    ]
    max_allowed_gap_ms = max(250.0, float(spec.sample_interval_ms) * 4.0)
    dense_timeline_valid = len(samples) >= spec.minimum_samples and (
        not sample_gaps or max(sample_gaps) <= max_allowed_gap_ms
    )

    evaluator_invalid_reasons: list[str] = []
    if sampling_errors:
        evaluator_invalid_reasons.append("sampling_failed")
    if not page_identity_reliable:
        evaluator_invalid_reasons.append("page_identity_unreliable")
    if trusted_input_events:
        evaluator_invalid_reasons.append("unexpected_input_event")
    if ambiguous_targets:
        evaluator_invalid_reasons.append("ambiguous_target_binding")
    if not dense_timeline_valid:
        evaluator_invalid_reasons.append("insufficient_dense_timeline")

    all_staged_targets_observed = len(observed_ids) == len(staged_target_ids)
    all_regions_observed = len(regions_observed) == len(regions_expected)
    order_valid = not order_violations
    terminal_reached = bool(terminal_sample_indices)
    terminal_stable = longest_terminal_streak >= spec.terminal_stability_samples
    minimum_distinct_states_met = len(unique_states) >= spec.minimum_distinct_states
    observation_failures = sorted(
        observation_id
        for observation_id, trajectory in observation_trajectories.items()
        if trajectory.get("follows_stage") is not True
    )
    scoreable_negative_reasons: list[str] = []
    if not page_identity_matches:
        scoreable_negative_reasons.append("page_identity_mismatch")
    if runtime_errors:
        scoreable_negative_reasons.append("runtime_error")
    if document_navigations:
        scoreable_negative_reasons.append("document_navigation")
    if not all_staged_targets_observed:
        scoreable_negative_reasons.append("path_coverage_incomplete")
    if not all_regions_observed:
        scoreable_negative_reasons.append("process_region_missing")
    if not order_valid:
        scoreable_negative_reasons.append("stage_order_invalid")
    if bundled_stage_groups:
        scoreable_negative_reasons.append("stages_bundled")
    if not terminal_reached:
        scoreable_negative_reasons.append("terminal_not_reached")
    elif not terminal_stable:
        scoreable_negative_reasons.append("terminal_not_stable")
    if not minimum_distinct_states_met:
        scoreable_negative_reasons.append("minimum_distinct_states_not_met")
    if observation_failures:
        scoreable_negative_reasons.append("declared_observation_not_stage_correlated")
    evidence_state = (
        EVALUATOR_INVALID
        if evaluator_invalid_reasons
        else SCOREABLE_NEGATIVE
        if scoreable_negative_reasons
        else SCOREABLE
    )
    objective_facts_complete = bool(
        not evaluator_invalid_reasons
        and not scoreable_negative_reasons
        and spec.path_binding_mode != "region_video"
    )
    declared_unit_ids = [stage.stage_id for stage in spec.stage_contract]
    observed_stage_ids = [str(stage["stage_id"]) for stage in stage_activation_samples]
    observed_stage_id_set = set(observed_stage_ids)
    if evaluator_invalid_reasons:
        attempted_unit_ids: list[str] = []
        accepted_unit_ids: list[str] = []
        failed_unit_ids: list[str] = []
        missing_unit_ids = list(declared_unit_ids)
    else:
        attempted_unit_ids = list(declared_unit_ids)
        accepted_unit_ids = list(observed_stage_ids)
        failed_unit_ids = [
            unit_id for unit_id in declared_unit_ids if unit_id not in observed_stage_id_set
        ]
        missing_unit_ids = []
    per_unit_evidence = [
        {
            "unit_id": stage.stage_id,
            "unit_kind": "checkpoint",
            "label": stage.semantic_label,
            "ordinal": stage.ordinal,
            "target_ids": list(stage.target_ids),
            "evidence_state": (
                EVALUATOR_INVALID
                if stage.stage_id in missing_unit_ids
                else SCOREABLE
                if stage.stage_id in accepted_unit_ids
                else SCOREABLE_NEGATIVE
            ),
            "activation_sample": next(
                (
                    int(row["sample_index"])
                    for row in stage_activation_samples
                    if row.get("stage_id") == stage.stage_id
                ),
                None,
            ),
            "evaluator_invalid_reasons": (
                list(evaluator_invalid_reasons) if stage.stage_id in missing_unit_ids else []
            ),
        }
        for stage in spec.stage_contract
    ]
    per_response_channel_outcomes = [
        {
            "unit_id": stage.stage_id,
            "channels": [
                {
                    "channel": "visual",
                    "outcome": (
                        "observed"
                        if stage.stage_id in accepted_unit_ids
                        else "unavailable"
                    ),
                    "appeared": stage.stage_id in accepted_unit_ids,
                    "visible": stage.stage_id in accepted_unit_ids,
                    "readable": None,
                }
            ],
        }
        for stage in spec.stage_contract
    ]
    unit_evidence = {
        "unit_quantifier": "all",
        "minimum_successes": len(declared_unit_ids),
        "declared_unit_ids": declared_unit_ids,
        "attempted_unit_ids": attempted_unit_ids,
        "accepted_unit_ids": accepted_unit_ids,
        "failed_unit_ids": failed_unit_ids,
        "missing_unit_ids": missing_unit_ids,
        "collection_complete": not evaluator_invalid_reasons,
        "evidence_state": EVALUATOR_INVALID if evaluator_invalid_reasons else evidence_state,
        "evaluator_invalid_reasons": list(evaluator_invalid_reasons),
        "per_unit_evidence": per_unit_evidence,
        "per_response_channel_outcomes": per_response_channel_outcomes,
    }
    return {
        "sample_count": len(samples),
        "sample_gaps_ms": sample_gaps,
        "maximum_sample_gap_ms": max(sample_gaps) if sample_gaps else 0.0,
        "maximum_allowed_sample_gap_ms": max_allowed_gap_ms,
        "dense_timeline_valid": dense_timeline_valid,
        "unique_state_count": len(unique_states),
        "unique_state_signatures": [str(sample["state_signature"]) for sample in unique_states],
        "unique_active_target_sets": [
            sorted(
                str(target.get("target_id") or "")
                for target in sample.get("targets") or []
                if isinstance(target, Mapping) and target.get("active")
            )
            for sample in unique_states
        ],
        "minimum_distinct_states": spec.minimum_distinct_states,
        "minimum_distinct_states_met": minimum_distinct_states_met,
        "target_first_active_sample": first_active,
        "node_coverage": {
            "expected_ids": nodes_expected,
            "observed_ids": nodes_observed,
            "ratio": round(len(nodes_observed) / len(nodes_expected), 4) if nodes_expected else 1.0,
            "complete": len(nodes_observed) == len(nodes_expected),
        },
        "edge_coverage": {
            "expected_ids": edges_expected,
            "observed_ids": edges_observed,
            "ratio": round(len(edges_observed) / len(edges_expected), 4) if edges_expected else 1.0,
            "complete": len(edges_observed) == len(edges_expected),
        },
        "region_coverage": {
            "expected_ids": regions_expected,
            "observed_ids": regions_observed,
            "ratio": round(len(regions_observed) / len(regions_expected), 4) if regions_expected else 1.0,
            "complete": len(regions_observed) == len(regions_expected),
        },
        "observation_trajectories": observation_trajectories,
        "path_coverage": {
            "expected_stages": [list(stage) for stage in spec.expected_stages],
            "observed_stages": observed_stages,
            "target_ratio": round(len(observed_ids) / len(staged_target_ids), 4),
            "complete": all_staged_targets_observed,
        },
        "stage_contract": [_stage_payload(stage) for stage in spec.stage_contract],
        "stage_activation_samples": stage_activation_samples,
        "bundled_stage_groups": bundled_stage_groups,
        "path_binding_mode": spec.path_binding_mode,
        "declared_segments": list(spec.declared_segments),
        "edge_order_machine_verified": spec.path_binding_mode == "element_edges",
        "semantic_edge_order_requires_video_critic": spec.path_binding_mode == "region_video",
        "order_valid": order_valid if spec.path_binding_mode == "element_edges" else None,
        "order_violations": order_violations if spec.path_binding_mode == "element_edges" else [],
        "node_order_valid": order_valid,
        "node_order_violations": order_violations,
        "terminal_targets": list(spec.terminal_targets),
        "terminal_reached": terminal_reached,
        "terminal_stable": terminal_stable,
        "longest_terminal_streak_samples": longest_terminal_streak,
        "page_identity": {
            "expected": spec.expected_page_identity,
            "observed": sorted({str(sample.get("page_identity") or "") for sample in samples}),
            "reliable": page_identity_reliable,
            "matches": page_identity_matches,
        },
        "runtime": {
            "valid": not runtime_errors,
            "errors": list(runtime_errors),
            "document_navigations": list(document_navigations),
        },
        "trusted_input_events": trusted_input_events,
        "sampling_errors": list(sampling_errors),
        "ambiguous_target_bindings": ambiguous_targets,
        "evidence_state": evidence_state,
        "evidence_valid": not evaluator_invalid_reasons,
        "invalid_reasons": evaluator_invalid_reasons,
        "evaluator_invalid_reasons": evaluator_invalid_reasons,
        "scoreable_negative_reasons": scoreable_negative_reasons,
        "declared_observation_failures": observation_failures,
        "unit_evidence": unit_evidence,
        "machine_gate_valid": bool(
            not evaluator_invalid_reasons
            and not scoreable_negative_reasons
        ),
        "objective_facts_complete": objective_facts_complete,
    }


def _remove_listener(page: Any, event: str, callback: Callable[..., None]) -> None:
    remove = getattr(page, "remove_listener", None)
    if callable(remove):
        try:
            remove(event, callback)
        except Exception:
            pass


def _prepare_fresh_document_baseline(
    page: Any,
    spec: TemporalProcessSpec,
    *,
    run_index: int,
    departure_error: str,
) -> dict[str, Any]:
    current_url = str(getattr(page, "url", "") or "").strip()
    if not current_url:
        raise RuntimeError("fresh document fallback requires the current deck URL")
    fresh_url = current_url.split("#", 1)[0]
    page.goto(fresh_url, wait_until="load")
    page.evaluate(_INSTALL_INPUT_AUDIT_JS)
    departure_identity = read_temporal_page_identity(page)
    if departure_identity == spec.expected_page_identity:
        raise RuntimeError(
            "fresh document baseline is already the target page identity"
        )
    return {
        "run_index": run_index,
        "mode": "fresh_document_verified_target_activation",
        "verified": True,
        "fresh_document_performed": True,
        "page_reload_performed": True,
        "departure_page_identity": departure_identity,
        "departure_preparation_error": departure_error,
        "activation_run_index": -1,
    }


def _collect_one_run(
    page: Any,
    spec: TemporalProcessSpec,
    activate_page: Callable[[Any, int], None],
    run_index: int,
    *,
    activation_run_index: int | None = None,
) -> dict[str, Any]:
    runtime_errors: list[str] = []
    document_navigations: list[str] = []
    sampling_errors: list[str] = []
    samples: list[dict[str, Any]] = []
    pre_entry_baseline: dict[str, Any] = {}

    def on_page_error(error: Any) -> None:
        runtime_errors.append(f"pageerror:{str(error)[:300]}")

    def on_console(message: Any) -> None:
        if str(getattr(message, "type", "")) == "error":
            runtime_errors.append(f"console:{str(getattr(message, 'text', message))[:300]}")

    def on_frame_navigated(frame: Any) -> None:
        try:
            if frame == page.main_frame:
                document_navigations.append(str(frame.url))
        except Exception:
            document_navigations.append("unknown_main_frame_navigation")

    page.on("pageerror", on_page_error)
    page.on("console", on_console)
    activation_error = ""
    activation_page_identity = ""
    run_origin = time.monotonic()
    binding_payload = [_binding_payload(target) for target in spec.targets]
    try:
        page.evaluate(_INSTALL_INPUT_AUDIT_JS)
        pre_entry_baseline = dict(page.evaluate(_READ_SAMPLE_JS, binding_payload) or {})
        pre_entry_baseline.update(
            {
                "phase": "pre_entry_baseline",
                "sample_index": -1,
                "elapsed_ms": round((time.monotonic() - run_origin) * 1000.0, 3),
            }
        )
        pre_entry_baseline["state_signature"] = temporal_state_signature(pre_entry_baseline)
        if (
            not pre_entry_baseline.get("page_identity_reliable")
            or not pre_entry_baseline.get("page_identity")
        ):
            sampling_errors.append("pre_entry_baseline_page_identity_unreliable")
    except Exception as exc:
        sampling_errors.append(
            f"pre_entry_baseline_failed:{type(exc).__name__}:{str(exc)[:240]}"
        )

    activation_started = time.monotonic()
    try:
        activate_page(
            page,
            run_index if activation_run_index is None else activation_run_index,
        )
        page.evaluate(_INSTALL_INPUT_AUDIT_JS)
        if activation_run_index is not None:
            activation_page_identity = read_temporal_page_identity(page)
            if activation_page_identity != spec.expected_page_identity:
                raise RuntimeError(
                    "fresh document target activation page identity mismatch: "
                    f"expected={spec.expected_page_identity} "
                    f"observed={activation_page_identity}"
                )
    except Exception as exc:
        activation_error = f"activation_failed:{type(exc).__name__}:{str(exc)[:240]}"
        sampling_errors.append(activation_error)
    activation_duration_ms = round((time.monotonic() - activation_started) * 1000.0, 3)

    if not activation_error:
        page.on("framenavigated", on_frame_navigated)
        deadline = run_origin + spec.timeout_ms / 1000.0
        terminal_streak = 0
        observed_target_ids: set[str] = set()
        while True:
            try:
                raw = dict(page.evaluate(_READ_SAMPLE_JS, binding_payload) or {})
                raw["sample_index"] = len(samples)
                raw["elapsed_ms"] = round((time.monotonic() - run_origin) * 1000.0, 3)
                raw["state_signature"] = temporal_state_signature(raw)
                samples.append(raw)
                active_ids = {
                    str(target.get("target_id") or "")
                    for target in raw.get("targets") or []
                    if isinstance(target, Mapping) and target.get("active")
                }
                observed_target_ids.update(active_ids)
                if set(spec.terminal_targets).issubset(active_ids):
                    terminal_streak += 1
                else:
                    terminal_streak = 0
            except Exception as exc:
                sampling_errors.append(f"sample_failed:{type(exc).__name__}:{str(exc)[:240]}")
                break

            if (
                len(samples) >= spec.minimum_samples
                and terminal_streak >= spec.terminal_stability_samples
                and observed_target_ids
                == {
                    target.target_id
                    for target in spec.targets
                    if target.kind != "observation"
                }
            ):
                break
            remaining_ms = (deadline - time.monotonic()) * 1000.0
            if remaining_ms <= 0:
                break
            try:
                page.wait_for_timeout(min(float(spec.sample_interval_ms), remaining_ms))
            except Exception as exc:
                sampling_errors.append(f"wait_failed:{type(exc).__name__}:{str(exc)[:240]}")
                break

        _remove_listener(page, "framenavigated", on_frame_navigated)

    _remove_listener(page, "pageerror", on_page_error)
    _remove_listener(page, "console", on_console)
    summary = summarize_temporal_samples(
        samples,
        spec,
        runtime_errors=runtime_errors,
        document_navigations=document_navigations,
        sampling_errors=sampling_errors,
    )
    return {
        "run_index": run_index,
        "activation_run_index": (
            run_index if activation_run_index is None else activation_run_index
        ),
        "activation_page_identity": activation_page_identity,
        "activation_duration_ms": activation_duration_ms,
        "activation_error": activation_error,
        "pre_entry_baseline": pre_entry_baseline,
        "samples": samples,
        "unique_states": deduplicate_temporal_states(samples),
        "summary": summary,
    }


def collect_temporal_process_evidence(
    page: Any,
    spec: TemporalProcessSpec,
    activate_page: Callable[[Any, int], None],
    *,
    prepare_run: Callable[[Any, int], Mapping[str, Any] | None] | None = None,
) -> dict[str, Any]:


    collection_origin = time.monotonic()
    runs: list[dict[str, Any]] = []
    for run_index in range(2):
        preparation_started = time.monotonic()
        preparation: dict[str, Any] = {}
        preparation_error = ""
        activation_run_index: int | None = None
        if prepare_run is not None:
            try:
                raw_preparation = prepare_run(page, run_index)
                if raw_preparation is not None:
                    if not isinstance(raw_preparation, Mapping):
                        raise TypeError("prepare_run must return a mapping or None")
                    preparation = dict(raw_preparation)
            except Exception as exc:
                preparation_error = (
                    f"pre_entry_preparation_failed:{type(exc).__name__}:{str(exc)[:240]}"
                )
                try:
                    preparation = _prepare_fresh_document_baseline(
                        page,
                        spec,
                        run_index=run_index,
                        departure_error=preparation_error,
                    )
                except Exception as fallback_exc:
                    preparation_error += (
                        ";fresh_document_fallback_failed:"
                        f"{type(fallback_exc).__name__}:{str(fallback_exc)[:240]}"
                    )
                else:
                    preparation_error = ""
                    activation_run_index = -1
        preparation_duration_ms = round(
            (time.monotonic() - preparation_started) * 1000.0,
            3,
        )
        run_started = time.monotonic()
        if preparation_error:
            run = {
                "run_index": run_index,
                "activation_duration_ms": 0.0,
                "activation_error": preparation_error,
                "pre_entry_baseline": {},
                "samples": [],
                "unique_states": [],
                "summary": summarize_temporal_samples(
                    [],
                    spec,
                    sampling_errors=[preparation_error],
                ),
            }
        else:
            try:
                run = _collect_one_run(
                    page,
                    spec,
                    activate_page,
                    run_index,
                    activation_run_index=activation_run_index,
                )
            except Exception as exc:
                collector_error = f"collector_failed:{type(exc).__name__}:{str(exc)[:240]}"
                run = {
                    "run_index": run_index,
                    "activation_duration_ms": 0.0,
                    "activation_error": collector_error,
                    "pre_entry_baseline": {},
                    "samples": [],
                    "unique_states": [],
                    "summary": summarize_temporal_samples(
                        [],
                        spec,
                        sampling_errors=[collector_error],
                    ),
                }
        run["pre_entry_preparation"] = {
            "performed": prepare_run is not None,
            "duration_ms": preparation_duration_ms,
            "error": preparation_error,
            **preparation,
        }
        if activation_run_index is not None:
            run["pre_entry_preparation"]["target_activation_verified"] = bool(
                not run.get("activation_error")
                and run.get("activation_page_identity")
                == spec.expected_page_identity
            )
        run["collector_relative_start_ms"] = round((run_started - collection_origin) * 1000.0, 3)
        run["time_origin"] = "pre_entry_baseline"
        run["activation_relative_end_ms"] = round(
            run["collector_relative_start_ms"]
            + float((run.get("pre_entry_baseline") or {}).get("elapsed_ms") or 0.0)
            + float(run.get("activation_duration_ms") or 0.0),
            3,
        )
        run["sampling_relative_start_ms"] = round(
            run["collector_relative_start_ms"]
            + float((run.get("pre_entry_baseline") or {}).get("elapsed_ms") or 0.0)
            + float(run.get("activation_duration_ms") or 0.0),
            3,
        )
        run["collector_relative_end_ms"] = round((time.monotonic() - collection_origin) * 1000.0, 3)
        runs.append(run)
    summaries = [run["summary"] for run in runs]
    signature_sequences = [summary["unique_state_signatures"] for summary in summaries]
    active_target_sequences = [summary["unique_active_target_sets"] for summary in summaries]
    nontrivial_runs = [
        bool(
            summary["minimum_distinct_states_met"]
            and summary["path_coverage"]["complete"]
            and summary["terminal_reached"]
            and summary["terminal_stable"]
        )
        for summary in summaries
    ]
    repeat_stable = bool(
        all(summary["evidence_valid"] for summary in summaries)
        and all(nontrivial_runs)
        and signature_sequences[0] == signature_sequences[1]
        and active_target_sequences[0] == active_target_sequences[1]
        and summaries[0]["order_valid"] == summaries[1]["order_valid"]
        and summaries[0]["path_coverage"] == summaries[1]["path_coverage"]
        and summaries[0]["terminal_reached"] == summaries[1]["terminal_reached"]
        and summaries[0]["terminal_stable"] == summaries[1]["terminal_stable"]
    )
    primary_summary = summaries[0]
    secondary_summary = summaries[1]
    effective_run_index = next(
        (index for index, summary in enumerate(summaries) if summary["evidence_valid"]),
        None,
    )
    effective_summary = (
        summaries[effective_run_index] if effective_run_index is not None else primary_summary
    )
    invalid_reasons = (
        []
        if effective_run_index is not None
        else sorted(
            {
                reason
                for summary in summaries
                for reason in summary.get("invalid_reasons") or []
            }
        )
    )
    evidence_valid = effective_run_index is not None


    objective_facts_complete = bool(effective_summary["objective_facts_complete"])
    evidence_state = (
        EVALUATOR_INVALID
        if not evidence_valid
        else str(effective_summary.get("evidence_state") or SCOREABLE)
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "strategy_id": spec.strategy_id,
        "protocol": {
            "page_activation_owned_by_caller": True,
            "post_activation_action": "wait_only",
            "post_activation_input_budget": 0,
            "sample_interval_ms": spec.sample_interval_ms,
            "timeout_ms": spec.timeout_ms,
            "repeat_count": 2,
            "primary_run_index": 0,
            "secondary_reentry_run_index": 1,
            "secondary_reentry_is_diagnostic_only": True,
            "effective_run_index": effective_run_index,
            "pre_entry_baseline_required": True,
            "pre_entry_preparation_owned_by_caller": prepare_run is not None,
            "state_deduplication": "objective_target_and_page_signature",
            "_collector_origin_monotonic_s": collection_origin,
        },
        "contract": {
            "expected_page_identity": spec.expected_page_identity,
            "targets": [_binding_payload(target) for target in spec.targets],
            "expected_stages": [list(stage) for stage in spec.expected_stages],
            "stages": [_stage_payload(stage) for stage in spec.stage_contract],
            "terminal_targets": list(spec.terminal_targets),
            "path_binding_mode": spec.path_binding_mode,
            "declared_segments": list(spec.declared_segments),
            "minimum_distinct_states": spec.minimum_distinct_states,
            "unit_quantifier": "all",
            "minimum_successes": len(spec.stage_contract),
            "declared_unit_ids": [stage.stage_id for stage in spec.stage_contract],
        },
        "runs": runs,
        "objective_summary": {
            "evidence_state": evidence_state,
            "evidence_valid": evidence_valid,
            "invalid_reasons": invalid_reasons,
            "evaluator_invalid_reasons": invalid_reasons,
            "scoreable_negative_reasons": list(
                effective_summary.get("scoreable_negative_reasons") or []
            ),
            "primary_evidence_valid": primary_summary["evidence_valid"],
            "primary_evidence_state": primary_summary["evidence_state"],
            "primary_invalid_reasons": list(primary_summary.get("invalid_reasons") or []),
            "primary_scoreable_negative_reasons": list(
                primary_summary.get("scoreable_negative_reasons") or []
            ),
            "primary_pre_entry_baseline_collected": bool(runs[0].get("pre_entry_baseline")),
            "primary_pre_entry_preparation_verified": (
                (runs[0].get("pre_entry_preparation") or {}).get("verified") is True
            ),
            "primary_page_identity_valid": bool(
                primary_summary["page_identity"]["reliable"]
                and primary_summary["page_identity"]["matches"]
            ),
            "primary_runtime_valid": primary_summary["runtime"]["valid"],
            "primary_zero_input_timeline": not primary_summary["trusted_input_events"],
            "secondary_evidence_valid": secondary_summary["evidence_valid"],
            "secondary_evidence_state": secondary_summary["evidence_state"],
            "secondary_invalid_reasons": list(secondary_summary.get("invalid_reasons") or []),
            "secondary_scoreable_negative_reasons": list(
                secondary_summary.get("scoreable_negative_reasons") or []
            ),
            "secondary_pre_entry_baseline_collected": bool(runs[1].get("pre_entry_baseline")),
            "secondary_pre_entry_preparation_verified": (
                (runs[1].get("pre_entry_preparation") or {}).get("verified") is True
            ),
            "effective_run_index": effective_run_index,
            "effective_run_role": (
                "primary" if effective_run_index == 0 else "diagnostic_recovery"
            )
            if effective_run_index is not None
            else "none",
            "node_coverage_complete": effective_summary["node_coverage"]["complete"],
            "edge_coverage_complete": effective_summary["edge_coverage"]["complete"],
            "path_coverage_complete": effective_summary["path_coverage"]["complete"],
            "order_valid": effective_summary["order_valid"],
            "bundled_stage_groups": list(effective_summary.get("bundled_stage_groups") or []),
            "terminal_reached": effective_summary["terminal_reached"],
            "terminal_stable": effective_summary["terminal_stable"],
            "minimum_distinct_states_met": effective_summary["minimum_distinct_states_met"],
            "page_identity_valid": bool(
                effective_summary["page_identity"]["reliable"]
                and effective_summary["page_identity"]["matches"]
            ),
            "runtime_valid": effective_summary["runtime"]["valid"],
            "zero_input_timeline": not effective_summary["trusted_input_events"],
            "all_runs_page_identity_valid": all(
                summary["page_identity"]["reliable"] and summary["page_identity"]["matches"]
                for summary in summaries
            ),
            "all_runs_runtime_valid": all(summary["runtime"]["valid"] for summary in summaries),
            "all_runs_zero_input": all(not summary["trusted_input_events"] for summary in summaries),
            "nontrivial_progression_by_run": nontrivial_runs,
            "both_runs_nontrivial": all(nontrivial_runs),
            "repeat_stable": repeat_stable,
            "repeat_is_diagnostic_only": True,
            "objective_facts_complete": objective_facts_complete,
            "unit_evidence": dict(effective_summary.get("unit_evidence") or {}),
            **(
                {
                    "path_binding_mode": "region_video",
                    "edge_coverage_complete": None,
                    "process_region_valid": effective_summary["region_coverage"]["complete"],
                    "path_coverage_complete": False,
                    "order_valid": None,
                    "node_order_valid": effective_summary["node_order_valid"],
                    "edge_order_machine_verified": False,
                    "semantic_edge_order_requires_video_critic": True,
                    "machine_gate_valid": bool(
                        effective_summary["evidence_valid"]
                        and effective_summary["machine_gate_valid"]
                    ),
                }
                if spec.path_binding_mode == "region_video"
                else {}
            ),
        },
    }


__all__ = [
    "AUTO_STAGED_STRATEGY",
    "EVALUATOR_INVALID",
    "MAX_TIMEOUT_MS",
    "PROCESS_PATH_STRATEGY",
    "SAMPLE_INTERVAL_MS",
    "SCHEMA_VERSION",
    "SCOREABLE",
    "SCOREABLE_NEGATIVE",
    "TemporalProcessSpec",
    "TemporalStageBinding",
    "TemporalTargetBinding",
    "collect_temporal_process_evidence",
    "deduplicate_temporal_states",
    "expected_temporal_page_identity",
    "read_temporal_page_identity",
    "summarize_temporal_samples",
    "temporal_state_signature",
]
