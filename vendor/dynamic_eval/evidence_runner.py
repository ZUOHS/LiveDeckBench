from __future__ import annotations

import argparse
import base64
import csv
import functools
import hashlib
import http.server
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from io import BytesIO
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import quote, urlsplit

from dynamic_eval import config
from dynamic_eval.judge.client import TokenHubClient
from dynamic_eval.benchmark_compat import (
    AUTO_STAGED_STRATEGY,
    HOVER_MOTION_STRATEGY,
    MOTION_SEMANTICS_SCHEMA_VERSION,
    PROCESS_PATH_STRATEGY,
    TEMPORAL_MEDIA_POLICY_VERSION,
    VIDEO_FPS,
    MorphCheckpoint,
    MotionEvidencePlanError,
    RoiSpec,
    TemporalProcessSpec,
    TemporalTargetBinding,
    bounded_timeline_samples,
    collect_data_morph_checkpoints,
    collect_local_emphasis_roi,
    collect_named_state_transition,
    collect_repeated_action_data_morph_checkpoints,
    collect_sustained_semantic_roi,
    collect_temporal_process_evidence,
    compact_keyframe_times,
    expected_temporal_page_identity,
    read_temporal_page_identity,
)
from dynamic_eval.probe.browser import is_context_destroyed_error, page_identity_changed
from dynamic_eval.probe.process_episode import (
    build_confirmed_absent_interaction_timeline,
    build_manual_process_timeline,
    build_manual_process_unit_evidence,
    build_replay_timeline,
    build_temporal_process_timeline,
)
from dynamic_eval.probe.replay_reset import resolve_reset_after_terminal
from dynamic_eval.probe.state_evidence import build_state_evidence_manifest
from dynamic_eval.probe.target_media import (
    arm_canvas_target_capture,
    finish_canvas_target_capture,
    resolve_declared_visual_target,
)
from dynamic_eval.probe.temporal_media import (
    ScreencastFrame,
    TemporalScreencast,
    _decoded_video_frames,
    bind_formal_media_page_identity,
    classify_trusted_action_page_transition,
    encode_mp4,
    encode_mp4_segments,
    select_entry_judge_window,
    export_keyframes,
    formal_media_page_identity,
)

REPO_ROOT = Path(os.environ.get("NOVAPPT_BENCH_ROOT", Path(__file__).resolve().parents[2])).resolve()
DEFAULT_CASE_ROOT = REPO_ROOT / "cases" / "zh_tls_4p"
DEFAULT_OUT_ROOT = Path(os.environ.get("NOVAPPT_RUN_ROOT", REPO_ROOT / "runs")).resolve()
DEFAULT_DELIVERY_ROOT = REPO_ROOT / "site"
DEFAULT_GENERATION_ROOT = DEFAULT_OUT_ROOT / "generation"
DEFAULT_RUN_ID = time.strftime("%Y%m%d_%H%M%S")
DEFAULT_STRATEGY_REGISTRY = REPO_ROOT / "definitions" / "evidence-strategies.json"
DEFAULT_QWEN_API_MAX_TURNS = 150
TEMPORAL_PROCESS_DISPATCH_VERSION = "dynamic_eval_temporal_process_dispatch_v23"
TEMPORAL_TARGET_RESOLUTION_VERSION = "dynamic_eval_temporal_target_resolution_v1"
TEMPORAL_PROCESS_STRATEGIES = frozenset({PROCESS_PATH_STRATEGY, AUTO_STAGED_STRATEGY})
MOTION_SEMANTICS_DISPATCH_VERSION = "dynamic_eval_motion_semantics_dispatch_v1"
MOTION_SEMANTICS_TRACE_VERSION = "dynamic_eval_motion_semantics_trace_v1"
MOTION_SEMANTICS_RESOLVER_VERSION = "dynamic_eval_motion_semantics_runtime_resolver_v1"
MOTION_SEMANTICS_STRATEGIES = frozenset(
    {
        "animation.sustained_semantic_roi",
        "animation.named_state_transition",
        "animation.data_morph_checkpoints",
        "animation.local_emphasis_roi",
    }
)
ENTRY_VIDEO_DURATION_S = 4.0
SUSTAINED_VIDEO_DURATION_S = 3.0
SUSTAINED_COMPLETE_CYCLE_MAX_DURATION_S = 8.0
SUSTAINED_COMPLETE_CYCLE_OBSERVATION_MAX_DURATION_S = 30.0
SUSTAINED_CYCLE_OBSERVATION_POLL_MS = 200
TRANSIENT_ROI_FPS = 12
TRANSIENT_MAX_DECLARED_MS = 350
TRANSIENT_MAX_DURATION_S = 2.0
TIMELINE_CLOCK = "monotonic_relative_milliseconds"
EVIDENCE_DOCUMENT_NAVIGATION_POLICY_VERSION = "loopback_http_target_composite_boundary_v23"


EVIDENCE_DOCUMENT_INITIAL_TIMEOUT_MS = 75_000
EVIDENCE_DOCUMENT_RELOAD_TIMEOUT_MS = 75_000
PROBE_PROCESS_POLICY_VERSION = "page_episode_target_composite_v23_browser_timeout"
PROBE_BASE_BUDGET_S = 600
PROBE_PAGE_BUDGET_S = 420
PROBE_EPISODE_BUDGET_S = 300
PROBE_MAX_BUDGET_S = 7_200
PROBE_STALL_TIMEOUT_S = 600
PROBE_MAX_ATTEMPTS = 2
EVIDENCE_RESOURCE_CACHE_POLICY_VERSION = "cacheable_render_resource_response_v2_retry"
EVIDENCE_RESOURCE_CACHE_TYPES = frozenset({"script", "stylesheet", "font"})
LOCAL_GOOGLE_FONTS_CSS = "\n".join(
    f"@font-face{{font-family:'{family}';font-style:normal;font-weight:100 900;"
    f"font-display:swap;src:local('{family}');}}"
    for family in (
        "Noto Sans SC",
        "Noto Serif SC",
        "LXGW WenKai",
        "LXGW WenKai TC",
        "JetBrains Mono",
        "IBM Plex Mono",
        "Inter",
        "Roboto",
        "Playfair Display",
        "Manrope",
        "Figtree",
        "Sora",
        "Space Mono",
        "Bebas Neue",
    )
).encode("utf-8")
PROBE_ROLES = frozenset({"all", "entry", "sustained"})

STATUS_WEIGHT = {
    "observed": 1.0,
    "weak": 0.55,
    "partial": 0.55,
    "ambiguous": 0.3,
    "probe_failed": 0.2,
    "missing": 0.0,
}

JUDGE_STATUSES = {"observed", "partial", "weak", "missing", "ambiguous", "probe_failed", "na"}

STATUS_RANK = {
    "missing": 0,
    "probe_failed": 0,
    "ambiguous": 1,
    "weak": 2,
    "partial": 2,
    "observed": 3,
    "na": 99,
}

RANK_STATUS = {
    0: "missing",
    1: "ambiguous",
    2: "partial",
    3: "observed",
}

STRICT_CHECK_KINDS = {
    "entry_animation",
    "continuous_animation",
    "process_motion",
    "interaction",
    "supporting_control",
    "delivery",
}

STRICT_RUBRIC_IDS = {
    "A1",
    "A3",
    "A4",
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "C1",
    "C2",
    "C3",
    "C4",
    "C5",
    "C6",
    "F1",
    "F2",
    "F4",
}


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_default(value: Any) -> Any:
    if isinstance(value, (bytes, bytearray, memoryview)):
        payload = bytes(value)
        return {
            "binary_payload_externalized": True,
            "size_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=_json_default) + "\n",
        encoding="utf-8",
    )


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def calibrate_status(judge_status: str, heuristic_status: str, *, strict: bool) -> Tuple[str, str]:

    judge_status = judge_status if judge_status in JUDGE_STATUSES else "ambiguous"
    heuristic_status = heuristic_status if heuristic_status in JUDGE_STATUSES else "ambiguous"
    if judge_status == "na" or heuristic_status == "na":
        return judge_status, ""
    judge_rank = STATUS_RANK.get(judge_status, 1)
    heuristic_rank = STATUS_RANK.get(heuristic_status, 1)
    cap_rank = heuristic_rank if strict else min(3, heuristic_rank + 1)
    final_rank = min(judge_rank, cap_rank)
    final_status = RANK_STATUS.get(final_rank, "ambiguous")
    if final_status != judge_status:
        return final_status, f"LLM={judge_status}, evidence={heuristic_status}; capped by evidence calibration"
    return final_status, ""


def any_status_at_least(statuses: Iterable[str], minimum: str) -> bool:
    min_rank = STATUS_RANK.get(minimum, 0)
    return any(STATUS_RANK.get(status, 0) >= min_rank for status in statuses if status != "na")


def rel(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path)


def repo_rel(path: Path) -> str:
    return rel(path, REPO_ROOT)


def case_language(case: Dict[str, Any]) -> str:
    value = str(case.get("metadata", {}).get("lang") or case.get("metadata", {}).get("language") or "zh").lower()
    return "en" if value.startswith("en") else "zh"


def load_case(case_root: Path) -> Dict[str, Any]:
    query = (case_root / "query.md").read_text(encoding="utf-8")
    query = re.sub(r"^#.*?\n+", "", query, count=1, flags=re.S).strip()
    legacy_rubric_path = case_root / "general-rubric-v0.json"
    special_path = next(iter(sorted(case_root.glob("special-rubric*.md"))), None)
    selection_path = case_root / "requirements.json"
    hard_plan_path = case_root / "evaluation-plan.json"
    return {
        "case_root": case_root,
        "query": query,
        "metadata": read_json(case_root / "metadata.json"),


        "checklist": read_json(case_root / "probe-checklist.json"),
        "selection": read_json(selection_path) if selection_path.exists() else {},
        "hard_plan": read_json(hard_plan_path) if hard_plan_path.exists() else {},
        "rubric": read_json(legacy_rubric_path) if legacy_rubric_path.exists() else {"sections": [], "static_cap": []},
        "strategy_registry": read_json(DEFAULT_STRATEGY_REGISTRY) if DEFAULT_STRATEGY_REGISTRY.exists() else {},
        "special_rubric_md": special_path.read_text(encoding="utf-8") if special_path else "",
        "special_rubric_path": str(special_path) if special_path else "",
    }


def infer_strategy_id(
    kind: str = "",
    trigger: str = "",
    scoring_mode: str = "",
    source_group: str = "",
) -> str:
    blob = f"{kind} {trigger} {scoring_mode} {source_group}".lower()
    if kind == "delivery" or source_group == "delivery_checks":
        return "delivery.single_html_offline_pages"
    if kind == "content":
        return "content.static_semantic_presence"
    if kind == "continuous_animation" or "continuous" in blob:
        return "animation.continuous_ambient_or_semantic"
    if kind == "entry_animation" or "entry" in blob or "page_enter" in blob:
        return "animation.entry_reveal_timeline"
    if kind == "process_motion" or "manual_step" in blob:
        if "auto" in blob and "manual" not in blob:
            return "process.auto_staged_sequence"
        return "process.manual_step_sequence"
    if kind == "supporting_control" or "replay" in blob or "reset" in blob or "重播" in blob or "重来" in blob:
        return "interaction.replay_reset_control"
    if kind == "interaction" or "interaction" in blob:
        if "slider" in blob or "range" in blob:
            return "interaction.slider_range_control"
        if "drag" in blob:
            return "interaction.drag_surface_or_object"
        if "text_input" in blob or "text-input" in blob:
            return "interaction.text_input_control"
        if "pointer_position" in blob or "mousemove" in blob:
            return "interaction.pointer_position_field"
        if "hover" in blob:
            return "interaction.hover_tooltip_or_highlight"
        return "interaction.click_semantic_target"
    if "layout" in blob or "readability" in blob or "occlusion" in blob:
        return "static.layout_readability_occlusion"
    return "content.static_semantic_presence"


def strategy_short(registry: Dict[str, Any], strategy_id: str) -> Dict[str, Any]:
    strategies = registry.get("strategies", {}) if isinstance(registry, dict) else {}
    strategy = strategies.get(strategy_id, {}) if isinstance(strategies, dict) else {}
    return {
        "strategy_id": strategy_id,
        "label": strategy.get("label", ""),
        "evidence_bundle": strategy.get("evidence_bundle", []),
        "judge_input": strategy.get("judge_input", []),
    }


def find_checklist_item(checklist: Dict[str, Any], check_id: str) -> Dict[str, Any]:
    for page_group in checklist.get("page_checklists", []) or []:
        for item in page_group.get("items", []) or []:
            if item.get("id") == check_id:
                return item
    for item in checklist.get("delivery_checks", []) or []:
        if item.get("id") == check_id:
            return item
    return {}


def find_page_checklist_item(
    checklist: Dict[str, Any],
    *,
    kinds: Iterable[str] = (),
    strategy_prefixes: Iterable[str] = (),
    page: Optional[int] = None,
) -> Tuple[Optional[int], Dict[str, Any]]:
    wanted_kinds = {str(value) for value in kinds}
    prefixes = tuple(str(value) for value in strategy_prefixes)
    for page_group in checklist.get("page_checklists", []) or []:
        page_no = int(page_group.get("page") or 0)
        if page is not None and page_no != page:
            continue
        for item in page_group.get("items", []) or []:
            structured = item.get("structured", {}) if isinstance(item, dict) else {}
            strategy_id = str(structured.get("strategy_id") or "")
            if str(item.get("kind") or "") in wanted_kinds or any(strategy_id.startswith(prefix) for prefix in prefixes):
                return page_no, item
    return None, {}


def iter_page_checklist_items(
    checklist: Dict[str, Any],
    *,
    kinds: Iterable[str] = (),
    strategy_prefixes: Iterable[str] = (),
) -> List[Tuple[int, Dict[str, Any]]]:
    wanted_kinds = {str(value) for value in kinds}
    prefixes = tuple(str(value) for value in strategy_prefixes)
    rows: List[Tuple[int, Dict[str, Any]]] = []
    seen: set[Tuple[int, str]] = set()
    for page_group in checklist.get("page_checklists", []) or []:
        page_no = int(page_group.get("page") or 0)
        for item in page_group.get("items", []) or []:
            structured = item.get("structured", {}) if isinstance(item, dict) else {}
            strategy_id = str(structured.get("strategy_id") or "")
            if str(item.get("kind") or "") not in wanted_kinds and not any(
                strategy_id.startswith(prefix) for prefix in prefixes
            ):
                continue
            contract_id = str(item.get("contract_group") or item.get("id") or strategy_id)
            key = (page_no, contract_id)
            if key not in seen:
                rows.append((page_no, item))
                seen.add(key)
    return rows


def _selection_probe_item(
    selection: Dict[str, Any],
    *,
    hard_group: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    strategy_id = str(selection.get("strategy_id") or "")
    template_id = str(selection.get("template_id") or "")
    if template_id == "interaction.play_pause_replay" or strategy_id.startswith("interaction.replay_reset"):
        kind = "supporting_control"
    elif strategy_id.startswith("process."):
        kind = "process_motion"
    elif strategy_id.startswith("interaction."):
        kind = "interaction"
    elif strategy_id.startswith("animation.continuous"):
        kind = "continuous_animation"
    elif strategy_id.startswith("animation.entry"):
        kind = "entry_animation"
    else:
        kind = "content"
    bindings = dict(selection.get("bindings") or {})
    structured = {
        **bindings,
        "strategy_id": strategy_id,
    }


    action_params = bindings.get("action_params")
    if isinstance(action_params, Mapping):
        structured["sampling_plan"] = dict(action_params)
    for field in ("unit_quantifier", "minimum_successes", "declared_units"):
        if field in selection and field not in structured:
            structured[field] = selection[field]
    if hard_group is not None:
        hard_strategy = str(hard_group.get("strategy_id") or "")
        if hard_strategy and hard_strategy != strategy_id:
            raise ValueError("selection strategy does not match authoritative hard plan")
        for field in ("unit_quantifier", "minimum_successes", "declared_units"):
            if field in hard_group:
                structured[field] = hard_group[field]
        structured["hard_plan_group_id"] = str(
            hard_group.get("origin_contract_id") or hard_group.get("group_id") or ""
        )
        if isinstance(hard_group.get("state_evidence_plan"), Mapping):
            structured["state_evidence_plan"] = dict(hard_group["state_evidence_plan"])
    return {
        "id": str(selection.get("selection_id") or ""),
        "selection_id": str(selection.get("selection_id") or ""),
        "kind": kind,
        "template_id": template_id,
        "source_span": structured.get("source_span"),
        "structured": structured,
    }


def iter_case_probe_items(
    case: Dict[str, Any],
    *,
    kinds: Iterable[str] = (),
    strategy_prefixes: Iterable[str] = (),
    page: Optional[int] = None,
) -> List[Tuple[int, Dict[str, Any]]]:
    wanted_kinds = {str(value) for value in kinds}
    prefixes = tuple(str(value) for value in strategy_prefixes)
    selections = (case.get("selection") or {}).get("selections", []) or []
    hard_groups = {
        str(group.get("origin_contract_id") or group.get("group_id") or ""): group
        for group in (case.get("hard_plan") or {}).get("dynamic_groups", []) or []
        if isinstance(group, Mapping)
        and str(group.get("origin_contract_id") or group.get("group_id") or "")
    }
    rows: List[Tuple[int, Dict[str, Any]]] = []
    for selection in selections:
        if not isinstance(selection, dict) or selection.get("page") is None:
            continue
        page_no = int(selection.get("page") or 0)
        if page is not None and page_no != page:
            continue
        bindings = (
            selection.get("bindings")
            if isinstance(selection.get("bindings"), Mapping)
            else {}
        )
        origin_contract_id = str(bindings.get("origin_contract_id") or "")
        item = _selection_probe_item(
            selection,
            hard_group=hard_groups.get(origin_contract_id),
        )
        strategy_id = str((item.get("structured") or {}).get("strategy_id") or "")
        if str(item.get("kind") or "") in wanted_kinds or any(strategy_id.startswith(prefix) for prefix in prefixes):
            rows.append((page_no, item))
    if rows:
        return rows
    legacy_rows = iter_page_checklist_items(
        case.get("checklist") or {},
        kinds=kinds,
        strategy_prefixes=strategy_prefixes,
    )
    return [row for row in legacy_rows if page is None or row[0] == page]


def find_case_probe_item(
    case: Dict[str, Any],
    *,
    kinds: Iterable[str] = (),
    strategy_prefixes: Iterable[str] = (),
    page: Optional[int] = None,
) -> Tuple[Optional[int], Dict[str, Any]]:
    rows = iter_case_probe_items(
        case,
        kinds=kinds,
        strategy_prefixes=strategy_prefixes,
        page=page,
    )
    return rows[0] if rows else (None, {})


def _motion_strategy_id(selection: Mapping[str, Any]) -> str:
    structured = selection.get("structured") if isinstance(selection.get("structured"), Mapping) else {}
    return str(selection.get("strategy_id") or structured.get("strategy_id") or "")


def _motion_binding_source(selection: Mapping[str, Any]) -> Dict[str, Any]:
    bindings = selection.get("bindings")
    if isinstance(bindings, Mapping):
        return dict(bindings)
    structured = selection.get("structured")
    return dict(structured) if isinstance(structured, Mapping) else {}


def _motion_required_text(bindings: Mapping[str, Any], field_name: str) -> str:
    value = bindings.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be an explicit non-empty string binding")
    return value.strip()


def _motion_int_sequence(bindings: Mapping[str, Any], field_name: str) -> Tuple[int, ...]:
    value = bindings.get(field_name)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field_name} must be an explicit integer list")
    try:
        return tuple(int(item) for item in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain only integer millisecond offsets") from exc


def _motion_roi(value: Any, *, field_name: str, role: str) -> RoiSpec:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be an explicit ROI object with name and selector")
    raw = dict(value)
    name = str(raw.get("name") or "").strip()
    selector = str(raw.get("selector") or "").strip()
    if not name:
        raise ValueError(f"{field_name}.name must be explicit")
    if not selector:
        raise ValueError(f"{field_name}.selector must be explicit; target inference is forbidden")
    kwargs: Dict[str, Any] = {}
    for field in ("state_attributes", "tracked_descendants"):
        if field not in raw:
            continue
        values = raw.get(field)
        if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
            raise ValueError(f"{field_name}.{field} must be a string list")
        kwargs[field] = tuple(str(item) for item in values)
    if "required" in raw:
        kwargs["required"] = bool(raw.get("required"))
    return RoiSpec(name=name, selector=selector, role=role, **kwargs).validated()


def _motion_roi_list(
    value: Any,
    *,
    field_name: str,
    role: str,
    allow_empty: bool = False,
) -> Tuple[RoiSpec, ...]:
    if allow_empty and value in (None, "", []):
        return ()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        raise ValueError(f"{field_name} must contain at least one explicit ROI object")
    return tuple(
        _motion_roi(item, field_name=f"{field_name}[{index}]", role=role)
        for index, item in enumerate(value)
    )


def _motion_single_state(bindings: Mapping[str, Any], singular: str, plural: str) -> str:
    value = bindings.get(singular)
    if isinstance(value, str) and value.strip():
        return value.strip()
    values = bindings.get(plural)
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        normalized = [str(item).strip() for item in values if str(item).strip()]
        if len(normalized) == 1:
            return normalized[0]
    raise ValueError(f"{singular} or a singleton {plural} binding is required")


def _motion_trigger(
    page: Any,
    value: Any,
    *,
    reenter_page: Optional[Callable[[], Mapping[str, Any]]] = None,
) -> Callable[[], Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError("trigger_binding must explicitly declare action and selector")
    action = str(value.get("action") or "").strip()
    if action == "page_reenter":
        if not callable(reenter_page):
            raise ValueError("page-enter/auto-staged trigger needs a runnable page re-entry binding")

        def reenter_trigger() -> Mapping[str, Any]:
            facts = reenter_page()
            return {
                "action": "page_reenter",
                "playwright_completed": True,
                "reported_facts": dict(facts or {}),
            }

        return reenter_trigger

    selector = str(value.get("selector") or "").strip()
    if action not in {"click", "hover", "press"}:
        raise ValueError("trigger_binding.action must be click, hover, or press")
    if not selector:
        raise ValueError("trigger_binding.selector must be explicit; target inference is forbidden")
    key = str(value.get("key") or "").strip()
    if action == "press" and not key:
        raise ValueError("trigger_binding.key is required for press")

    def trigger() -> Mapping[str, Any]:
        locator = page.locator(selector)
        count = int(locator.count())
        if count != 1:
            raise MotionEvidencePlanError(
                f"declared trigger selector must match exactly one element; selector={selector!r}, count={count}"
            )
        if action == "click":
            locator.click()
        elif action == "hover":
            locator.hover()
        else:
            locator.press(key)
        return {
            "action": action,
            "selector": selector,
            "key": key or None,
            "match_count": count,
            "playwright_completed": True,
        }

    return trigger


def _motion_call_from_selection(
    page: Any,
    selection: Mapping[str, Any],
    *,
    artifact_writer: Optional[Callable[[str, str, bytes], str]] = None,
    reenter_page: Optional[Callable[[], Mapping[str, Any]]] = None,
) -> Tuple[Callable[..., Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    strategy_id = _motion_strategy_id(selection)
    if strategy_id not in MOTION_SEMANTICS_STRATEGIES:
        raise ValueError(f"unsupported motion semantics strategy: {strategy_id or '<missing>'}")
    bindings = _motion_binding_source(selection)
    target = _motion_roi(bindings.get("target_roi"), field_name="target_roi", role="target")
    page_identity_selector = _motion_required_text(bindings, "page_identity_selector")
    common = {
        "page": page,
        "target_roi": target,
        "page_identity_selector": page_identity_selector,
        "artifact_writer": artifact_writer,
    }

    if strategy_id == "animation.sustained_semantic_roi":
        reference = _motion_roi(
            bindings.get("reference_roi"),
            field_name="reference_roi",
            role="reference",
        )
        kwargs = {
            **common,
            "reference_roi": reference,
            "sample_offsets_ms": _motion_int_sequence(bindings, "sample_offsets_ms"),
            "semantic_variable": _motion_required_text(bindings, "semantic_variable"),
        }
        resolution = {
            "target_rois": [target.name],
            "reference_rois": [reference.name],
            "checkpoints": [],
            "trigger": None,
        }
        return collect_sustained_semantic_roi, kwargs, resolution

    trigger = _motion_trigger(
        page,
        bindings.get("trigger_binding"),
        reenter_page=reenter_page,
    )
    if strategy_id == "animation.named_state_transition":
        references = _motion_roi_list(
            bindings.get("reference_rois"),
            field_name="reference_rois",
            role="reference",
            allow_empty=True,
        )
        kwargs = {
            **common,
            "reference_rois": references,
            "trigger": trigger,
            "transition_offsets_ms": _motion_int_sequence(bindings, "transition_offsets_ms"),
            "from_state": _motion_single_state(bindings, "from_state", "from_states"),
            "to_state": _motion_single_state(bindings, "to_state", "to_states"),
            "declared_state_sequence": tuple(
                _motion_text_values(bindings, "declared_state_sequence")
            ),
            "state_attribute": str(bindings.get("state_attribute") or "data-state"),
        }
        resolution = {
            "target_rois": [target.name],
            "reference_rois": [roi.name for roi in references],
            "checkpoints": [kwargs["from_state"], kwargs["to_state"]],
            "trigger": dict(bindings.get("trigger_binding") or {}),
        }
        return collect_named_state_transition, kwargs, resolution

    if strategy_id == "animation.data_morph_checkpoints":
        invariants = _motion_roi_list(
            bindings.get("invariant_rois"),
            field_name="invariant_rois",
            role="invariant",
            allow_empty=True,
        )
        raw_checkpoints = bindings.get("morph_checkpoints")
        if not isinstance(raw_checkpoints, Sequence) or isinstance(raw_checkpoints, (str, bytes)):
            raise ValueError("morph_checkpoints must be an explicit checkpoint object list")
        checkpoints: List[MorphCheckpoint] = []
        for index, raw in enumerate(raw_checkpoints):
            if not isinstance(raw, Mapping):
                raise ValueError(f"morph_checkpoints[{index}] must declare name and offset_ms")
            name = str(raw.get("name") or "").strip()
            if not name or raw.get("offset_ms") is None:
                raise ValueError(f"morph_checkpoints[{index}] must declare name and offset_ms")
            checkpoints.append(
                MorphCheckpoint(
                    name=name,
                    offset_ms=int(raw["offset_ms"]),
                    expected_state=str(raw.get("expected_state") or name),
                ).validated()
            )
        kwargs = {
            **common,
            "invariant_rois": invariants,
            "trigger": trigger,
            "checkpoints": tuple(checkpoints),
            "checkpoint_state_attribute": str(
                bindings.get("checkpoint_state_attribute") or "data-checkpoint"
            ),
            "series_identity": tuple(_motion_text_values(bindings, "series_identity")),
        }
        raw_checkpoint_protocol = bindings.get("checkpoint_trigger_protocol")
        trigger_action = str((bindings.get("trigger_binding") or {}).get("action") or "")
        if raw_checkpoint_protocol in (None, "") and trigger_action == "click":
            raise ValueError(
                "click-driven data morph must declare repeated_action_per_checkpoint or an explicit single-trigger protocol"
            )
        checkpoint_protocol = str(raw_checkpoint_protocol or "single_trigger_timeline")
        collector: Callable[..., Dict[str, Any]] = collect_data_morph_checkpoints
        if checkpoint_protocol == "repeated_action_per_checkpoint":
            initial_checkpoint_declared = bindings.get("initial_checkpoint_declared", False)
            if not isinstance(initial_checkpoint_declared, bool):
                raise ValueError("initial_checkpoint_declared must be boolean")
            kwargs.update(
                {
                    "checkpoint_transition_offsets_ms": _motion_int_sequence(
                        bindings,
                        "checkpoint_transition_offsets_ms",
                    ),
                    "initial_checkpoint_declared": initial_checkpoint_declared,
                }
            )
            collector = collect_repeated_action_data_morph_checkpoints
        elif checkpoint_protocol != "single_trigger_timeline":
            raise ValueError(f"unsupported data morph checkpoint protocol: {checkpoint_protocol}")
        resolution = {
            "target_rois": [target.name],
            "reference_rois": [roi.name for roi in invariants],
            "checkpoints": [checkpoint.name for checkpoint in checkpoints],
            "checkpoint_trigger_protocol": checkpoint_protocol,
            "trigger": dict(bindings.get("trigger_binding") or {}),
        }
        return collector, kwargs, resolution

    context_value = bindings.get("context_roi")
    context = (
        _motion_roi(context_value, field_name="context_roi", role="context")
        if context_value
        else None
    )
    additional_contexts = (
        _motion_roi_list(
            bindings.get("additional_context_rois"),
            field_name="additional_context_rois",
            role="context",
        )
        if bindings.get("additional_context_rois")
        else ()
    )
    cue_value = bindings.get("cue") or bindings.get("expected_emphasis")
    if not isinstance(cue_value, str) or not cue_value.strip():
        raise ValueError("cue or expected_emphasis must be an explicit non-empty binding")
    return_declared = bindings.get("return_declared", False)
    if not isinstance(return_declared, bool):
        raise ValueError("return_declared must be boolean when provided")
    kwargs = {
        **common,
        "context_roi": context,
        "additional_context_rois": additional_contexts,
        "trigger": trigger,
        "transition_offsets_ms": _motion_int_sequence(bindings, "transition_offsets_ms"),
        "cue": cue_value.strip(),
        "return_declared": return_declared,
    }
    resolution = {
        "target_rois": [target.name],
        "reference_rois": [
            *([context.name] if context is not None else []),
            *(roi.name for roi in additional_contexts),
        ],
        "checkpoints": [],
        "trigger": dict(bindings.get("trigger_binding") or {}),
    }
    return collect_local_emphasis_roi, kwargs, resolution


class _MotionRuntimeResolutionError(ValueError):
    def __init__(self, message: str, trace: Mapping[str, Any]):
        super().__init__(message)
        self.trace = dict(trace)


def _motion_text_values(bindings: Mapping[str, Any], *field_names: str) -> List[str]:
    values: List[str] = []
    for field_name in field_names:
        raw = bindings.get(field_name)
        rows = raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else [raw]
        for row in rows:
            if isinstance(row, Mapping):
                row = row.get("name") or row.get("target") or row.get("label")
            text = str(row or "").strip()
            if text and text not in values:
                values.append(text)
    return values


def _motion_has_explicit_roi_binding(bindings: Mapping[str, Any]) -> bool:
    target = bindings.get("target_roi")
    return isinstance(target, Mapping) and bool(str(target.get("selector") or "").strip())


def _motion_semantic_target_labels(
    strategy_id: str,
    bindings: Mapping[str, Any],
) -> List[str]:
    if strategy_id == "animation.sustained_semantic_roi":
        return (
            _motion_text_values(bindings, "response_targets")[:1]
            or _motion_text_values(bindings, "target_objects")[:1]
            or _motion_text_values(bindings, "object")
        )
    if strategy_id == "animation.named_state_transition":
        return (
            _motion_text_values(bindings, "transition_target")
            or _motion_text_values(bindings, "response_targets")[:1]
            or _motion_text_values(bindings, "target_objects", "object")[:1]
        )
    if strategy_id == "animation.data_morph_checkpoints":
        return (
            _motion_text_values(bindings, "data_view_target")
            or _motion_text_values(bindings, "target_objects", "object")[:1]
            or _motion_text_values(bindings, "response_targets")[:1]
        )
    return (
        _motion_text_values(bindings, "response_targets")[:1]
        or _motion_text_values(bindings, "target_objects")[:1]
        or _motion_text_values(bindings, "object")
        or _motion_text_values(bindings, "cue_target")
    )


def _motion_trigger_plan(
    strategy_id: str,
    bindings: Mapping[str, Any],
) -> Dict[str, Any] | None:
    if strategy_id == "animation.sustained_semantic_roi":
        return None
    explicit = bindings.get("trigger_binding")
    if isinstance(explicit, Mapping):
        return dict(explicit)
    values = _motion_text_values(bindings, "trigger")
    if not values and _motion_text_values(bindings, "trigger_targets"):
        values = ["click"]
    normalized = {
        re.sub(r"[_\s]+", "-", value.strip().lower())
        for value in values
        if value.strip()
    }
    if len(normalized) != 1:
        raise ValueError("trigger must resolve to exactly one declared mechanism")
    trigger = next(iter(normalized))
    if trigger in {"page-enter", "auto-staged"}:
        return {"action": "page_reenter", "declared_trigger": trigger}
    if trigger in {"click", "manual-step"}:
        labels = _motion_text_values(bindings, "trigger_targets")
        if not labels:
            raise ValueError(f"{trigger} trigger needs declared trigger_targets")
        return {"action": "click", "semantic_labels": labels, "declared_trigger": trigger}
    if trigger == "slider":
        raise ValueError("slider-driven data morph needs a checkpoint actor; motion collector cannot invent one")
    raise ValueError(f"unsupported or externally linked motion trigger: {trigger}")


def _motion_semantic_preflight(
    strategy_id: str,
    bindings: Mapping[str, Any],
) -> Dict[str, Any]:
    target_labels = _motion_semantic_target_labels(strategy_id, bindings)
    if not target_labels:
        raise ValueError("query-bound semantic target is missing; runtime target invention is forbidden")
    plan: Dict[str, Any] = {
        "target_labels": target_labels,
        "trigger": _motion_trigger_plan(strategy_id, bindings),
    }
    if strategy_id == "animation.sustained_semantic_roi":
        semantic_variable = _motion_text_values(
            bindings,
            "semantic_variable",
            "expected_observation",
        )
        if not semantic_variable:
            raise ValueError("semantic_variable or expected_observation is required")
        plan["semantic_variable"] = semantic_variable[0]
    elif strategy_id == "animation.named_state_transition":
        from_states = _motion_text_values(bindings, "from_state", "from_states")
        to_states = _motion_text_values(bindings, "to_state", "to_states")
        if len(from_states) != 1 or not to_states:
            raise ValueError("state transition needs one from_state and at least one ordered to_state")
        plan["from_state"] = from_states[0]
        plan["to_state"] = to_states[-1]
        plan["declared_state_sequence"] = [from_states[0], *to_states]
    elif strategy_id == "animation.data_morph_checkpoints":
        checkpoints = _motion_text_values(bindings, "declared_checkpoints")
        if len(checkpoints) < 2:
            raise ValueError("data morph needs at least two query-bound declared_checkpoints")
        series_identity = _motion_text_values(bindings, "series_identity")
        if not series_identity:
            raise ValueError("data morph needs query-bound series_identity")
        explicit_invariants = _motion_text_values(
            bindings,
            "invariant_targets",
            "reference_targets",
        )
        excluded = [value.casefold().replace(" ", "") for value in [*target_labels, *series_identity]]
        inferred_invariants = [
            value
            for value in _motion_text_values(bindings, "response_targets")
            if not any(
                (candidate := value.casefold().replace(" ", "")) in declared
                or declared in candidate
                for declared in excluded
            )
        ]
        plan["checkpoints"] = checkpoints
        plan["series_identity"] = series_identity
        plan["invariant_labels"] = explicit_invariants or inferred_invariants
    else:
        cue = _motion_text_values(
            bindings,
            "expected_emphasis",
            "cue",
            "expected_observation",
        )
        if not cue:
            raise ValueError("local emphasis needs expected_emphasis or expected_observation")
        plan["cue"] = cue[0]
    return plan


def _motion_candidate_projection(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "candidate_id": str(candidate.get("eval_id") or ""),
        "type": str(candidate.get("type") or ""),
        "tag": str(candidate.get("tag") or ""),
        "role": str(candidate.get("role") or ""),
        "text": str(candidate.get("text") or "")[:160],
        "name": str(candidate.get("name") or "")[:200],
        "context": str(candidate.get("context") or "")[:360],
        "listener_types": [str(value) for value in candidate.get("listener_types") or []][:12],
        "bbox": candidate.get("bbox"),
        "why": str(candidate.get("why") or ""),
        "hit_test": candidate.get("hit_test") is not False,
    }


def _semantic_visual_candidates_on_active_page(page: Any) -> List[Dict[str, Any]]:


    try:
        rows = page.evaluate(
            r"""() => {
          const large=el=>{const r=el.getBoundingClientRect();return r.width>innerWidth*.45&&r.height>innerHeight*.45;};
          const explicit=[...document.querySelectorAll('.slide.active,[data-slide].active,section.active,[aria-hidden="false"][data-slide]')].filter(large);
          const visible=el=>{const s=getComputedStyle(el),r=el.getBoundingClientRect();return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>.02&&r.width>1&&r.height>1&&r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth;};
          const visibleLarge=[...document.querySelectorAll('.slide,[data-slide],section')].filter(el=>large(el)&&visible(el)&&el.getAttribute('aria-hidden')!=='true');
          const root=explicit.length===1?explicit[0]:(explicit.length===0&&visibleLarge.length===1?visibleLarge[0]:null);
          if(!root)return [];
          const viewportArea=Math.max(1,innerWidth*innerHeight);
          const label=el=>`${el.id||''} ${typeof el.className==='string'?el.className:(el.className&&el.className.baseVal)||''} ${el.getAttribute('aria-label')||''} ${el.getAttribute('data-state')||''} ${el.getAttribute('data-status')||''} ${el.getAttribute('data-checkpoint')||''}`.replace(/\s+/g,' ').trim();
          const context=el=>{let node=el,depth=0,parts=[];while(node&&node!==root&&depth<3){const text=(node.innerText||node.textContent||'').replace(/\s+/g,' ').trim();if(text)parts.push(text.slice(0,180));const own=label(node);if(own)parts.push(own.slice(0,160));node=node.parentElement;depth++;}return parts.join(' | ').slice(0,520);};
          const selector='svg path,svg line,svg polyline,svg polygon,svg circle,svg ellipse,svg rect,svg g,canvas,[id],[aria-label],[data-state],[data-status],[data-checkpoint],[data-entity],[data-series]';
          const candidates=[];
          for(const el of root.querySelectorAll(selector)){
            if(!visible(el))continue;
            const r=el.getBoundingClientRect(),area=r.width*r.height,areaRatio=area/viewportArea;
            if(area<12||areaRatio>.82)continue;
            const tag=el.tagName.toLowerCase(),own=label(el);
            const animated=(typeof el.getAnimations==='function'&&el.getAnimations({subtree:false}).length>0)||getComputedStyle(el).animationName!=='none';
            const svgCarrier=['path','line','polyline','polygon','circle','ellipse','rect','g'].includes(tag);
            const stateful=el.hasAttribute('data-state')||el.hasAttribute('data-status')||el.hasAttribute('data-checkpoint')||el.hasAttribute('data-entity')||el.hasAttribute('data-series');
            if(!animated&&!svgCarrier&&!stateful&&!own)continue;
            window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
            const evalId=el.getAttribute('data-eval-candidate')||`motion-${window.__dynamicEvalCandidateSeq}`;
            el.setAttribute('data-eval-candidate',evalId);
            const text=(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,160);
            candidates.push({
              type:'visual',why:animated?'active-page-animated-carrier':svgCarrier?'active-page-svg-carrier':'active-page-semantic-carrier',
              tag,role:el.getAttribute('role')||'',text,name:own.slice(0,200),context:context(el),listener_types:[],eval_id:evalId,
              bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],cursor:getComputedStyle(el).cursor||'',
              hit_test:true,active_like:true,semantic_root_key:`${evalId}|${tag}|${own}`,
              semantic_root_bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],animated
            });
          }
          window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
          const rootEvalId=root.getAttribute('data-eval-candidate')||`motion-${window.__dynamicEvalCandidateSeq}`;
          root.setAttribute('data-eval-candidate',rootEvalId);
          const rootRect=root.getBoundingClientRect();
          candidates.push({
            type:'visual',why:'active-page-process-region',tag:root.tagName.toLowerCase(),
            role:root.getAttribute('role')||'',text:'',name:label(root).slice(0,200),
            context:'',listener_types:[],eval_id:rootEvalId,
            bbox:[Math.round(rootRect.x),Math.round(rootRect.y),Math.round(rootRect.width),Math.round(rootRect.height)],
            cursor:getComputedStyle(root).cursor||'',hit_test:true,active_like:true,
            semantic_root_key:`${rootEvalId}|${root.tagName.toLowerCase()}|active-page-process-region`,
            semantic_root_bbox:[Math.round(rootRect.x),Math.round(rootRect.y),Math.round(rootRect.width),Math.round(rootRect.height)],
            animated:false
          });
          return candidates.sort((a,b)=>Number(b.animated)-Number(a.animated)||(a.bbox[2]*a.bbox[3])-(b.bbox[2]*b.bbox[3])).slice(0,120);
            }"""
        )
    except Exception:
        return []
    return [dict(row) for row in (rows or []) if isinstance(row, Mapping)]


def _hidden_semantic_observation_candidates(
    page: Any,
    labels: Sequence[str],
) -> List[Dict[str, Any]]:


    stems = [
        re.sub(
            r"(?:位置|状态|数值|文本|说明|标记|指示器|position|status|value|text|marker|indicator)$",
            "",
            str(label).strip(),
            flags=re.I,
        ).strip()
        for label in labels
    ]
    stems = [stem for stem in stems if len(_temporal_label_key(stem)) >= 2]
    if not stems:
        return []
    try:
        rows = page.evaluate(
            r"""stems => {
          const large=el=>{const r=el.getBoundingClientRect();return r.width>innerWidth*.45&&r.height>innerHeight*.45;};
          const explicit=[...document.querySelectorAll('.slide.active,[data-slide].active,section.active,[aria-hidden="false"][data-slide]')].filter(large);
          const root=explicit.length===1?explicit[0]:null;
          if(!root)return [];
          const normalize=value=>String(value||'').toLowerCase().replace(/[^a-z0-9\u4e00-\u9fff]+/g,'');
          const wanted=stems.map(normalize).filter(Boolean);
          const own=el=>`${el.id||''} ${typeof el.className==='string'?el.className:(el.className&&el.className.baseVal)||''} ${el.getAttribute('aria-label')||''} ${el.getAttribute('data-state')||''} ${el.getAttribute('data-status')||''} ${(el.innerText||el.textContent||'').slice(0,240)}`.replace(/\s+/g,' ').trim();
          const rows=[];
          for(const el of root.querySelectorAll('*')){
            const descriptor=own(el),key=normalize(descriptor);
            if(!descriptor||!wanted.some(stem=>key.includes(stem)||stem.includes(key)))continue;
            const r=el.getBoundingClientRect();
            if(r.width<=1||r.height<=1||r.width*r.height>innerWidth*innerHeight*.82)continue;
            const style=getComputedStyle(el);
            const hidden=style.display==='none'||style.visibility==='hidden'||Number(style.opacity||'1')<=.02;
            if(!hidden)continue;
            window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
            const evalId=el.getAttribute('data-eval-candidate')||`hidden-motion-${window.__dynamicEvalCandidateSeq}`;
            el.setAttribute('data-eval-candidate',evalId);
            rows.push({
              type:'visual',why:'query-named-hidden-semantic-carrier',tag:el.tagName.toLowerCase(),
              role:el.getAttribute('role')||'',text:(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,160),
              name:`${el.id||''} ${typeof el.className==='string'?el.className:(el.className&&el.className.baseVal)||''} ${el.getAttribute('aria-label')||''}`.replace(/\s+/g,' ').trim().slice(0,200),
              context:descriptor.slice(0,360),listener_types:[],eval_id:evalId,
              bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
              cursor:style.cursor||'',hit_test:false,active_like:false,hidden_at_resolution:true,
              semantic_root_key:`${evalId}|${el.tagName.toLowerCase()}|${descriptor.slice(0,120)}`,
              semantic_root_bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)]
            });
          }
          return rows.sort((a,b)=>(a.bbox[2]*a.bbox[3])-(b.bbox[2]*b.bbox[3])).slice(0,48);
            }""",
            stems,
        )
    except Exception:
        return []
    return [dict(row) for row in (rows or []) if isinstance(row, Mapping)]


def _active_page_candidate_ids(page: Any) -> set[str]:
    try:
        rows = page.evaluate(
            r"""() => {
          const large=el=>{const r=el.getBoundingClientRect();return r.width>innerWidth*.45&&r.height>innerHeight*.45;};
          const explicit=[...document.querySelectorAll('.slide.active,[data-slide].active,section.active,[aria-hidden="false"][data-slide]')].filter(large);
          if(explicit.length!==1)return [];
          const root=explicit[0];
          return [root,...root.querySelectorAll('[data-eval-candidate]')]
            .map(el=>el.getAttribute('data-eval-candidate')).filter(Boolean);
            }"""
        )
    except Exception:
        return set()
    return {str(value) for value in (rows or []) if str(value)}


def _motion_candidate_overlap(left: Mapping[str, Any], right: Mapping[str, Any]) -> float:
    left_box = left.get("bbox") or [0, 0, 0, 0]
    right_box = right.get("bbox") or [0, 0, 0, 0]
    if len(left_box) != 4 or len(right_box) != 4:
        return 1.0
    x1 = max(float(left_box[0]), float(right_box[0]))
    y1 = max(float(left_box[1]), float(right_box[1]))
    x2 = min(float(left_box[0]) + float(left_box[2]), float(right_box[0]) + float(right_box[2]))
    y2 = min(float(left_box[1]) + float(left_box[3]), float(right_box[1]) + float(right_box[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    left_area = max(1.0, float(left_box[2]) * float(left_box[3]))
    right_area = max(1.0, float(right_box[2]) * float(right_box[3]))
    return intersection / min(left_area, right_area)


def _motion_runtime_css_selector(page: Any, candidate: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(
        page.evaluate(
            r"""({evalId,bbox}) => {
              let element=null;
              if(evalId){
                const rows=document.querySelectorAll(`[data-eval-candidate="${CSS.escape(evalId)}"]`);
                if(rows.length===1) element=rows[0];
              }
              if(!element && Array.isArray(bbox) && bbox.length===4){
                element=document.elementFromPoint(bbox[0]+bbox[2]/2,bbox[1]+bbox[3]/2);
              }
              if(!element) return {valid:false,error:'candidate_element_unavailable'};
              const cssPath=node=>{
                if(node.id && document.querySelectorAll(`#${CSS.escape(node.id)}`).length===1){
                  return `#${CSS.escape(node.id)}`;
                }
                const parts=[]; let current=node;
                while(current && current.nodeType===1 && current!==document.documentElement){
                  const tag=current.tagName.toLowerCase();
                  const siblings=current.parentElement
                    ? Array.from(current.parentElement.children).filter(row=>row.tagName===current.tagName)
                    : [current];
                  const part=siblings.length>1 ? `${tag}:nth-of-type(${siblings.indexOf(current)+1})` : tag;
                  parts.unshift(part);
                  const selector=parts.join(' > ');
                  try{ if(document.querySelectorAll(selector).length===1) return selector; }catch(_){}
                  current=current.parentElement;
                }
                return parts.join(' > ');
              };
              const selector=cssPath(element);
              let count=0;
              try{ count=document.querySelectorAll(selector).length; }catch(_){}
              const rect=element.getBoundingClientRect();
              return {
                valid:count===1,
                selector,
                count,
                tag:element.tagName.toLowerCase(),
                id:element.id||null,
                aria_label:element.getAttribute('aria-label'),
                bbox:[Math.round(rect.x),Math.round(rect.y),Math.round(rect.width),Math.round(rect.height)]
              };
            }""",
            {
                "evalId": str(candidate.get("eval_id") or ""),
                "bbox": candidate.get("bbox") or [],
            },
        )
        or {}
    )


def _motion_common_semantic_carrier(
    page: Any,
    candidates: Sequence[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    candidate_ids = [str(candidate.get("eval_id") or "") for candidate in candidates]
    if len(candidate_ids) < 2 or any(not candidate_id for candidate_id in candidate_ids):
        return None
    result = page.evaluate(
        r"""candidateIds => {
          const elements=candidateIds.map(id=>{const rows=document.querySelectorAll(`[data-eval-candidate="${CSS.escape(id)}"]`);return rows.length===1?rows[0]:null;});
          if(elements.some(element=>!element))return null;
          let carrier=elements[0];
          while(carrier&&!elements.every(element=>carrier.contains(element)))carrier=carrier.parentElement;
          if(!carrier||carrier.matches('html,body,.slide,section[data-slide],[data-slide].active'))return null;
          const rect=carrier.getBoundingClientRect(),area=rect.width*rect.height/Math.max(1,innerWidth*innerHeight);
          const style=getComputedStyle(carrier);
          if(rect.width<20||rect.height<20||area>.82||style.display==='none'||style.visibility==='hidden')return null;
          window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
          const evalId=carrier.getAttribute('data-eval-candidate')||`motion-group-${window.__dynamicEvalCandidateSeq}`;
          carrier.setAttribute('data-eval-candidate',evalId);
          return {type:'visual',why:'query-bound-composite-semantic-carrier',tag:carrier.tagName.toLowerCase(),role:carrier.getAttribute('role')||'',
            text:(carrier.innerText||carrier.textContent||'').replace(/\s+/g,' ').trim().slice(0,160),
            name:`${carrier.id||''} ${typeof carrier.className==='string'?carrier.className:(carrier.className&&carrier.className.baseVal)||''} ${carrier.getAttribute('aria-label')||''}`.replace(/\s+/g,' ').trim().slice(0,200),
            context:'',listener_types:[],eval_id:evalId,bbox:[Math.round(rect.x),Math.round(rect.y),Math.round(rect.width),Math.round(rect.height)],
            cursor:style.cursor||'',hit_test:true,active_like:true,semantic_root_key:`composite|${evalId}`,
            semantic_root_bbox:[Math.round(rect.x),Math.round(rect.y),Math.round(rect.width),Math.round(rect.height)]};
        }""",
        candidate_ids,
    )
    return dict(result) if isinstance(result, Mapping) else None


def _motion_runtime_page_identity_selector(page: Any) -> Dict[str, Any]:
    return dict(
        page.evaluate(
            r"""() => {
              const visible=el=>{const r=el.getBoundingClientRect(),s=getComputedStyle(el);return r.width>0&&r.height>0&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth&&s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>0.05;};
              const slideCandidates=Array.from(document.querySelectorAll('.slide,[data-slide],section')).filter(el=>{const r=el.getBoundingClientRect();return r.width>innerWidth*.45&&r.height>innerHeight*.45;});
              const explicit=slideCandidates.filter(el=>visible(el)&&(/(^|\s)active(\s|$)/i.test(typeof el.className==='string'?el.className:'')||el.getAttribute('aria-hidden')==='false'));
              const visibleLarge=slideCandidates.filter(el=>visible(el)&&el.getAttribute('aria-hidden')!=='true');
              const rows=explicit.length===1?explicit:(explicit.length===0&&visibleLarge.length===1?visibleLarge:[]);
              if(rows.length!==1) return {valid:false,count:explicit.length||visibleLarge.length,explicit_count:explicit.length,visible_large_count:visibleLarge.length,error:'active_page_identity_not_unique'};
              const element=rows[0];
              const cssPath=node=>{
                if(node.id && document.querySelectorAll(`#${CSS.escape(node.id)}`).length===1) return `#${CSS.escape(node.id)}`;
                const parts=[]; let current=node;
                while(current && current.nodeType===1 && current!==document.documentElement){
                  const tag=current.tagName.toLowerCase();
                  const siblings=current.parentElement?Array.from(current.parentElement.children).filter(row=>row.tagName===current.tagName):[current];
                  parts.unshift(siblings.length>1?`${tag}:nth-of-type(${siblings.indexOf(current)+1})`:tag);
                  const selector=parts.join(' > ');
                  if(document.querySelectorAll(selector).length===1) return selector;
                  current=current.parentElement;
                }
                return parts.join(' > ');
              };
              const selector=cssPath(element);
              return {valid:document.querySelectorAll(selector).length===1,count:1,selector,resolution:explicit.length===1?'unique_explicit_active':'unique_visible_large_page',tag:element.tagName.toLowerCase(),id:element.id||null,data_slide:element.getAttribute('data-slide'),aria_label:element.getAttribute('aria-label')};
            }"""
        )
        or {}
    )


def _motion_resolve_candidate(
    page: Any,
    *,
    role: str,
    semantic_labels: Sequence[str],
    prompt: str,
    candidates: List[Dict[str, Any]],
    contract: Mapping[str, Any],
    artifact_dir: Path,
    artifact_prefix: str,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    from dynamic_eval.probe.interaction import (
        _bounded_model_target,
        _candidate_target_match_kind,
        _declared_target_candidates,
    )

    labels = [str(value).strip() for value in semantic_labels if str(value).strip()]
    trace: Dict[str, Any] = {
        "role": role,
        "semantic_labels": labels,
        "locator_prompt_target": prompt,
        "candidate_inventory_count": len(candidates),
        "candidate_inventory": [_motion_candidate_projection(row) for row in candidates[:80]],
        "candidate_inventory_truncated": len(candidates) > 80,
        "ranking": [],
        "choice": None,
    }
    ranked: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for label in labels:
        for candidate in _declared_target_candidates(candidates, label, action="inspect"):
            candidate_id = str(candidate.get("eval_id") or "")
            if not candidate_id or candidate_id in seen:
                continue
            seen.add(candidate_id)
            kinds = {
                declared: _candidate_target_match_kind(candidate, declared, action="inspect")
                for declared in labels
            }
            ranked.append({"candidate": candidate, "match_kinds": kinds})
    trace["ranking"] = [
        {
            "rank": index + 1,
            "candidate": _motion_candidate_projection(row["candidate"]),
            "match_kinds": row["match_kinds"],
        }
        for index, row in enumerate(ranked[:48])
    ]
    exact = [
        row["candidate"]
        for row in ranked
        if len(labels) == 1 and row["match_kinds"].get(labels[0]) == "exact_own_label"
    ]
    if len(exact) == 1:
        trace["choice"] = {
            "method": "unique_exact_own_label",
            "confidence": "high",
            "candidate": _motion_candidate_projection(exact[0]),
        }
        return exact[0], trace

    selected, locator_trace = _bounded_model_target(
        page,
        target=prompt,
        action="inspect",
        candidates=candidates,
        contract=dict(contract),
        out_dir=artifact_dir,
        artifact_prefix=artifact_prefix,
    )
    trace["bounded_locator"] = locator_trace
    decision = locator_trace.get("decision") if isinstance(locator_trace.get("decision"), Mapping) else {}
    if selected is None or decision.get("confidence") != "high":
        trace["choice"] = {
            "method": "bounded_locator",
            "confidence": decision.get("confidence") or "low",
            "candidate": None,
            "fail_closed": True,
        }
        return None, trace
    trace["choice"] = {
        "method": "bounded_locator",
        "confidence": "high",
        "candidate": _motion_candidate_projection(selected),
    }
    return selected, trace


def _motion_supporting_role_requests(
    semantic_labels: Sequence[str],
    fallback_prompt: str,
    *,
    required: bool,
) -> List[str]:
    labels = [str(value).strip() for value in semantic_labels if str(value).strip()]
    if labels:
        return labels
    return [fallback_prompt] if required else []


def _resolve_motion_semantic_bindings(
    page: Any,
    selection: Mapping[str, Any],
    *,
    artifact_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from dynamic_eval.probe.interaction import discover

    strategy_id = _motion_strategy_id(selection)
    bindings = _motion_binding_source(selection)
    contract_id = str(selection.get("selection_id") or selection.get("id") or strategy_id)
    trace: Dict[str, Any] = {
        "resolver_schema_version": MOTION_SEMANTICS_RESOLVER_VERSION,
        "resolution_mode": "runtime_semantic_bounded_locator",
        "selector_inference_used": True,
        "selection_bound_only": True,
        "sampling_result_used_for_resolution": False,
        "roles": {},
        "errors": [],
    }
    try:
        plan = _motion_semantic_preflight(strategy_id, bindings)
    except (TypeError, ValueError) as exc:
        trace["errors"].append(f"{type(exc).__name__}:{str(exc)[:300]}")
        raise _MotionRuntimeResolutionError(str(exc), trace) from exc
    trace["declared_semantics"] = plan

    candidates, discovery = discover(page)
    candidates = [dict(row) for row in candidates]
    candidates.extend(_semantic_visual_candidates_on_active_page(page))
    active_candidate_ids = _active_page_candidate_ids(page)
    if active_candidate_ids:
        candidates = [
            row for row in candidates
            if str(row.get("eval_id") or "") in active_candidate_ids
        ]
    deduped_candidates: Dict[str, Dict[str, Any]] = {}
    for row in candidates:
        candidate_id = str(row.get("eval_id") or "")
        if candidate_id:
            deduped_candidates.setdefault(candidate_id, row)
    candidates = list(deduped_candidates.values())
    trace["discovery"] = {
        "candidate_count": len(candidates),
        "capabilities": discovery,
    }
    target_prompt = " / ".join(plan["target_labels"])
    target_traces: List[Dict[str, Any]] = []
    target_parts: List[Dict[str, Any]] = []
    if len(plan["target_labels"]) > 1:
        for index, label in enumerate(plan["target_labels"]):
            target_part, target_trace = _motion_resolve_candidate(
                page,
                role="target_part",
                semantic_labels=[label],
                prompt=label,
                candidates=candidates,
                contract=bindings,
                artifact_dir=artifact_dir,
                artifact_prefix=f"{contract_id}_target_{index}",
            )
            target_traces.append(target_trace)
            if target_part is None:
                trace["roles"]["target"] = target_traces
                trace["errors"].append("target_roi_not_resolved_at_high_confidence")
                raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)
            target_parts.append(target_part)
        target = _motion_common_semantic_carrier(page, target_parts)
        target_traces.append(
            {
                "role": "target_composite",
                "semantic_labels": list(plan["target_labels"]),
                "choice": {
                    "method": "smallest_common_query_bound_carrier",
                    "confidence": "high" if target is not None else "low",
                    "candidate": _motion_candidate_projection(target) if target is not None else None,
                },
            }
        )
    else:
        target, target_trace = _motion_resolve_candidate(
            page,
            role="target",
            semantic_labels=plan["target_labels"],
            prompt=target_prompt,
            candidates=candidates,
            contract=bindings,
            artifact_dir=artifact_dir,
            artifact_prefix=f"{contract_id}_target",
        )
        target_traces.append(target_trace)
    trace["roles"]["target"] = target_traces
    if target is None:
        trace["errors"].append("target_roi_not_resolved_at_high_confidence")
        raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)
    target_selector = _motion_runtime_css_selector(page, target)
    target_traces[-1]["runtime_selector"] = target_selector
    if not target_selector.get("valid"):
        trace["errors"].append("target_runtime_selector_not_unique")
        raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)

    page_identity = _motion_runtime_page_identity_selector(page)
    trace["page_identity"] = page_identity
    if not page_identity.get("valid"):
        trace["errors"].append("page_identity_not_resolved_at_high_confidence")
        raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)

    non_target_candidates = [
        row
        for row in candidates
        if str(row.get("eval_id") or "") != str(target.get("eval_id") or "")
        and _motion_candidate_overlap(row, target) <= 0.2
    ]

    def resolve_supporting_roles(
        role: str,
        semantic_labels: Sequence[str],
        fallback_prompt: str,
        *,
        required: bool = False,
    ) -> List[Dict[str, str]]:


        requests = _motion_supporting_role_requests(
            semantic_labels,
            fallback_prompt,
            required=required,
        )
        if not requests:
            trace["roles"][role] = []
            return []
        resolved: List[Dict[str, str]] = []
        role_traces: List[Dict[str, Any]] = []
        for index, request in enumerate(requests):
            candidate, role_trace = _motion_resolve_candidate(
                page,
                role=role,
                semantic_labels=[request],
                prompt=request,
                candidates=non_target_candidates,
                contract=bindings,
                artifact_dir=artifact_dir,
                artifact_prefix=f"{contract_id}_{role}_{index}",
            )
            role_traces.append(role_trace)
            if candidate is None or _motion_candidate_overlap(candidate, target) > 0.2:
                if required:
                    trace["roles"][role] = role_traces
                    trace["errors"].append(f"{role}_roi_not_resolved_at_high_confidence")
                    raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)
                role_trace["optional_auxiliary_roi_omitted"] = True
                continue
            selector_trace = _motion_runtime_css_selector(page, candidate)
            role_trace["runtime_selector"] = selector_trace
            if not selector_trace.get("valid"):
                if required:
                    trace["roles"][role] = role_traces
                    trace["errors"].append(f"{role}_runtime_selector_not_unique")
                    raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)
                role_trace["optional_auxiliary_roi_omitted"] = True
                continue
            resolved.append(
                {
                    "name": f"{role}_{index + 1}",
                    "selector": str(selector_trace["selector"]),
                    "required": required,
                }
            )
        trace["roles"][role] = role_traces
        return resolved

    resolved_bindings = dict(bindings)
    target_roi: Dict[str, Any] = {
        "name": "target_1",
        "selector": str(target_selector["selector"]),
    }
    if strategy_id == "animation.data_morph_checkpoints":
        target_roi["tracked_descendants"] = ["[data-entity],[data-series],[data-key]"]
    resolved_bindings["target_roi"] = target_roi
    resolved_bindings["page_identity_selector"] = str(page_identity["selector"])

    if strategy_id == "animation.sustained_semantic_roi":
        references = resolve_supporting_roles(
            "reference",
            _motion_text_values(bindings, "reference_targets"),
            f"stable non-overlapping reference near {target_prompt}",
            required=False,
        )
        if references:
            resolved_bindings["reference_roi"] = references[0]
        resolved_bindings.setdefault("sample_offsets_ms", [0, 400, 900, 1600, 2600, 4000, 6000])
        resolved_bindings["semantic_variable"] = plan["semantic_variable"]
    elif strategy_id == "animation.named_state_transition":
        resolved_bindings["reference_rois"] = resolve_supporting_roles(
            "reference",
            _motion_text_values(bindings, "reference_targets"),
            f"stable non-overlapping reference near state target {target_prompt}",
        )
        resolved_bindings.setdefault("transition_offsets_ms", [0, 180, 520, 1200, 2400, 3400, 4000])
        resolved_bindings["from_state"] = plan["from_state"]
        resolved_bindings["to_state"] = plan["to_state"]
        resolved_bindings["declared_state_sequence"] = plan["declared_state_sequence"]
    elif strategy_id == "animation.data_morph_checkpoints":
        resolved_bindings["invariant_rois"] = resolve_supporting_roles(
            "invariant",
            plan.get("invariant_labels") or [],
            f"stable axis, legend, or context outside data view {target_prompt}",
        )
        trigger_action = str((plan.get("trigger") or {}).get("action") or "")
        checkpoint_protocol = (
            "repeated_action_per_checkpoint"
            if trigger_action == "click"
            else "single_trigger_timeline"
        )
        resolved_bindings["morph_checkpoints"] = [
            {
                "name": checkpoint,
                "offset_ms": 60 + index * 360,
                "expected_state": checkpoint,
            }
            for index, checkpoint in enumerate(plan["checkpoints"])
        ]
        resolved_bindings["series_identity"] = list(plan["series_identity"])
        resolved_bindings["checkpoint_trigger_protocol"] = checkpoint_protocol
        if checkpoint_protocol == "repeated_action_per_checkpoint":
            initial_policy = " ".join(_motion_text_values(bindings, "initial_state_policy"))
            resolved_bindings["initial_checkpoint_declared"] = bool(
                initial_policy
                and str(plan["checkpoints"][0]).casefold() in initial_policy.casefold()
            )
            resolved_bindings.setdefault("checkpoint_transition_offsets_ms", [180, 1050])
    else:
        context_labels = _motion_text_values(bindings, "context_targets", "reference_targets")
        if not context_labels:
            responses = _motion_text_values(bindings, "response_targets")
            context_labels = responses[1:] if len(responses) > 1 else []
        contexts = resolve_supporting_roles(
            "context",
            context_labels,
            f"stable surrounding context outside emphasis target {target_prompt}",
        )
        resolved_bindings["context_roi"] = contexts[0] if contexts else None
        resolved_bindings["additional_context_rois"] = contexts[1:] if contexts else []
        resolved_bindings.setdefault("transition_offsets_ms", [0, 500, 1100, 1700, 2500, 3300, 4000])
        resolved_bindings["cue"] = plan["cue"]

    trigger_plan = plan.get("trigger")
    if isinstance(trigger_plan, Mapping):
        trigger_binding = dict(trigger_plan)
        if trigger_binding.get("action") == "click":
            trigger_labels = [str(value) for value in trigger_binding.get("semantic_labels") or []]
            trigger, trigger_trace = _motion_resolve_candidate(
                page,
                role="trigger",
                semantic_labels=trigger_labels,
                prompt=" / ".join(trigger_labels),
                candidates=candidates,
                contract=bindings,
                artifact_dir=artifact_dir,
                artifact_prefix=f"{contract_id}_trigger",
            )
            trace["roles"]["trigger"] = [trigger_trace]
            if trigger is None:
                trace["errors"].append("trigger_not_resolved_at_high_confidence")
                raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)
            selector_trace = _motion_runtime_css_selector(page, trigger)
            trigger_trace["runtime_selector"] = selector_trace
            if not selector_trace.get("valid"):
                trace["errors"].append("trigger_runtime_selector_not_unique")
                raise _MotionRuntimeResolutionError(trace["errors"][-1], trace)
            trigger_binding["selector"] = str(selector_trace["selector"])
        resolved_bindings["trigger_binding"] = trigger_binding

    trace["valid"] = True
    trace["resolved_selectors"] = {
        "page_identity_selector": resolved_bindings["page_identity_selector"],
        "target_roi": resolved_bindings["target_roi"],
        "reference_rois": resolved_bindings.get("reference_rois")
        or ([resolved_bindings["reference_roi"]] if resolved_bindings.get("reference_roi") else []),
        "invariant_rois": resolved_bindings.get("invariant_rois") or [],
        "context_roi": resolved_bindings.get("context_roi"),
        "additional_context_rois": resolved_bindings.get("additional_context_rois") or [],
        "trigger_binding": resolved_bindings.get("trigger_binding"),
    }
    return {**dict(selection), "bindings": resolved_bindings}, trace


def dispatch_motion_semantics_selection(
    page: Any,
    selection: Mapping[str, Any],
    *,
    activate_page: Callable[[Any, int], Any],
    artifact_writer: Optional[Callable[[str, str, bytes], str]] = None,
    resolver_artifact_dir: Optional[Path] = None,
    reenter_page: Optional[Callable[[], Mapping[str, Any]]] = None,
) -> Dict[str, Any]:


    strategy_id = _motion_strategy_id(selection)
    bindings = _motion_binding_source(selection)
    contract_id = str(selection.get("selection_id") or selection.get("id") or strategy_id)
    page_no = int(selection.get("page") or bindings.get("page") or 0)
    base = {
        "trace_schema_version": MOTION_SEMANTICS_DISPATCH_VERSION,
        "contract_id": contract_id,
        "selection_id": str(selection.get("selection_id") or selection.get("id") or ""),
        "page": page_no,
        "strategy_id": strategy_id,
        "handled": strategy_id in MOTION_SEMANTICS_STRATEGIES,
    }
    if strategy_id not in MOTION_SEMANTICS_STRATEGIES:
        return {
            **base,
            "collector_invoked": False,
            "dispatch_status": "not_applicable",
            "binding_resolution": {
                "valid": False,
                "selector_inference_used": False,
                "errors": [f"strategy_not_owned_by_motion_dispatch:{strategy_id or 'missing'}"],
            },
            "motion_semantics": None,
        }

    explicit_mode = _motion_has_explicit_roi_binding(bindings)
    prepared_selection: Mapping[str, Any] = selection
    collector: Callable[..., Dict[str, Any]]
    kwargs: Dict[str, Any]
    resolution: Dict[str, Any]
    resolver_trace: Dict[str, Any] = {
        "resolver_schema_version": MOTION_SEMANTICS_RESOLVER_VERSION,
        "resolution_mode": (
            "explicit_selector_fixture_or_override"
            if explicit_mode
            else "runtime_semantic_bounded_locator"
        ),
        "selector_inference_used": not explicit_mode,
        "selection_bound_only": True,
        "sampling_result_used_for_resolution": False,
        "roles": {},
        "errors": [],
    }


    try:
        if explicit_mode:
            collector, kwargs, resolution = _motion_call_from_selection(
                page,
                prepared_selection,
                artifact_writer=artifact_writer,
                reenter_page=reenter_page,
            )
        else:
            _motion_semantic_preflight(strategy_id, bindings)
    except (MotionEvidencePlanError, TypeError, ValueError) as exc:
        resolver_trace["errors"].append(f"{type(exc).__name__}:{str(exc)[:300]}")
        return {
            **base,
            "collector_invoked": False,
            "dispatch_status": "binding_resolution_failed",
            "binding_resolution": {**resolver_trace, "valid": False},
            "motion_semantics": None,
        }
    try:
        activation = activate_page(page, page_no)
        if isinstance(activation, Mapping) and activation.get("verified") is False:
            raise RuntimeError(f"motion page {page_no} activation was not verified")
    except Exception as exc:
        return {
            **base,
            "collector_invoked": False,
            "dispatch_status": "page_activation_failed",
            "binding_resolution": {**resolver_trace, "valid": False},
            "activation_error": f"{type(exc).__name__}:{str(exc)[:300]}",
            "motion_semantics": None,
        }

    if not explicit_mode:
        artifact_dir = (resolver_artifact_dir or Path.cwd()).resolve()
        artifact_dir.mkdir(parents=True, exist_ok=True)
        try:


            wait_for_timeout = getattr(page, "wait_for_timeout", None)
            if callable(wait_for_timeout):
                wait_for_timeout(900)
            prepared_selection, resolver_trace = _resolve_motion_semantic_bindings(
                page,
                selection,
                artifact_dir=artifact_dir,
            )
            collector, kwargs, resolution = _motion_call_from_selection(
                page,
                prepared_selection,
                artifact_writer=artifact_writer,
                reenter_page=reenter_page,
            )
        except _MotionRuntimeResolutionError as exc:
            return {
                **base,
                "collector_invoked": False,
                "dispatch_status": "binding_resolution_failed",
                "binding_resolution": {**exc.trace, "valid": False},
                "activation": dict(activation) if isinstance(activation, Mapping) else None,
                "motion_semantics": None,
            }
        except (MotionEvidencePlanError, TypeError, ValueError) as exc:
            resolver_trace["errors"].append(f"{type(exc).__name__}:{str(exc)[:300]}")
            return {
                **base,
                "collector_invoked": False,
                "dispatch_status": "binding_resolution_failed",
                "binding_resolution": {**resolver_trace, "valid": False},
                "activation": dict(activation) if isinstance(activation, Mapping) else None,
                "motion_semantics": None,
            }

    binding_resolution = {
        **resolver_trace,
        "valid": True,
        "page_identity_selector": kwargs["page_identity_selector"],
        **resolution,
        "errors": [],
    }
    try:
        evidence = collector(**kwargs)
    except Exception as exc:
        return {
            **base,
            "collector_invoked": True,
            "dispatch_status": "collector_failed",
            "binding_resolution": binding_resolution,
            "activation": dict(activation) if isinstance(activation, Mapping) else None,
            "collector_error": f"{type(exc).__name__}:{str(exc)[:300]}",
            "motion_semantics": None,
        }
    repeat_evidence: Optional[Dict[str, Any]] = None
    reset_policy = str(bindings.get("reset_policy") or "").strip()
    if reset_policy and callable(reenter_page):
        try:
            reenter_page()


            wait_for_timeout = getattr(page, "wait_for_timeout", None)
            if callable(wait_for_timeout):
                wait_for_timeout(900)
            repeat_kwargs = dict(kwargs)
            if artifact_writer is not None:
                repeat_kwargs["artifact_writer"] = (
                    lambda sample_label, roi_name, payload: artifact_writer(
                        f"repeat_2_{sample_label}", roi_name, payload
                    )
                )
            repeat_evidence = collector(**repeat_kwargs)
        except Exception as exc:
            repeat_evidence = {
                "schema_version": MOTION_SEMANTICS_SCHEMA_VERSION,
                "validity": {
                    "valid": False,
                    "invalid_reasons": ["repeat_collection_failed"],
                },
                "collector_error": f"{type(exc).__name__}:{str(exc)[:300]}",
            }
    return {
        **base,
        "collector_invoked": True,
        "dispatch_status": "collected",
        "binding_resolution": binding_resolution,
        "activation": dict(activation) if isinstance(activation, Mapping) else None,
        "motion_semantics": evidence,
        "repeat_motion_semantics": repeat_evidence,
        "repeat_collection": {
            "declared": bool(reset_policy),
            "collected": repeat_evidence is not None,
            "valid": bool(
                isinstance(repeat_evidence, Mapping)
                and (repeat_evidence.get("validity") or {}).get("valid")
            ),
        },
    }


def _temporal_strategy_id(selection: Mapping[str, Any]) -> str:
    structured = selection.get("structured") if isinstance(selection.get("structured"), Mapping) else {}
    return str(selection.get("strategy_id") or structured.get("strategy_id") or "")


def _temporal_binding_source(selection: Mapping[str, Any]) -> Dict[str, Any]:
    bindings = selection.get("bindings")
    if isinstance(bindings, Mapping):
        return dict(bindings)
    structured = selection.get("structured")
    return dict(structured) if isinstance(structured, Mapping) else {}


def _temporal_target_rows(
    value: Any,
    *,
    default_kind: str,
    field_name: str,
) -> List[TemporalTargetBinding]:
    rows: List[Tuple[str, Any]] = []
    if isinstance(value, Mapping):
        rows = [(str(target_id), payload) for target_id, payload in value.items()]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        rows = [("", payload) for payload in value]
    elif value not in (None, "", []):
        raise ValueError(f"{field_name} must contain explicit selector bindings")

    targets: List[TemporalTargetBinding] = []
    for index, (mapping_id, payload) in enumerate(rows):
        if isinstance(payload, str) and mapping_id:
            raw: Dict[str, Any] = {"target_id": mapping_id, "selector": payload}
        elif isinstance(payload, Mapping):
            raw = dict(payload)
            if mapping_id:
                raw.setdefault("target_id", mapping_id)
        else:
            raise ValueError(
                f"{field_name}[{index}] needs an explicit DOM selector binding; query text is not a selector"
            )
        selector_value = raw.get("selector")
        if not isinstance(selector_value, str) or not selector_value.strip():
            raise ValueError(
                f"{field_name}[{index}] needs an explicit DOM selector binding; selector inference is forbidden"
            )
        selector = selector_value.strip()
        kind = str(raw.get("kind") or default_kind)
        target_id = str(raw.get("target_id") or raw.get("id") or f"{kind}_{index + 1}").strip()
        state_binding = raw.get("state_binding") or raw.get("active_state")
        state_binding = dict(state_binding) if isinstance(state_binding, Mapping) else {}
        kwargs: Dict[str, Any] = {}
        if "state_attribute" in raw or "attribute" in state_binding:
            state_attribute = raw.get("state_attribute", state_binding.get("attribute"))
            kwargs["state_attribute"] = None if state_attribute is None else str(state_attribute)
        if "active_values" in raw or "active_values" in state_binding or "values" in state_binding:
            values = raw.get("active_values", state_binding.get("active_values", state_binding.get("values")))
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError(f"{field_name}[{index}].active_values must be a list")
            kwargs["active_values"] = tuple(str(item) for item in values)
        if "active_classes" in raw or "active_classes" in state_binding or "classes" in state_binding:
            classes = raw.get("active_classes", state_binding.get("active_classes", state_binding.get("classes")))
            if not isinstance(classes, Sequence) or isinstance(classes, (str, bytes)):
                raise ValueError(f"{field_name}[{index}].active_classes must be a list")
            kwargs["active_classes"] = tuple(str(item) for item in classes)
        if "visible_is_active" in raw or "visible_is_active" in state_binding:
            visible_is_active = raw.get("visible_is_active", state_binding.get("visible_is_active"))
            if not isinstance(visible_is_active, bool):
                raise ValueError(f"{field_name}[{index}].visible_is_active must be boolean")
            kwargs["visible_is_active"] = visible_is_active
        targets.append(
            TemporalTargetBinding(
                target_id=target_id,
                kind=kind,
                selector=selector,
                semantic_label=str(raw.get("semantic_label") or ""),
                response_channel=str(raw.get("response_channel") or ""),
                response_relation=str(raw.get("response_relation") or ""),
                **kwargs,
            )
        )
    return targets


def _temporal_stage_ids(value: Any, *, field_name: str) -> Tuple[Tuple[str, ...], ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field_name} must be a list of target-ID stages")
    stages: List[Tuple[str, ...]] = []
    for index, stage in enumerate(value):
        if isinstance(stage, Mapping):
            members = stage.get("target_ids") or stage.get("targets") or stage.get("members")
        else:
            members = stage
        if isinstance(members, str):
            raw_members: Sequence[Any] = [members]
        elif isinstance(members, Sequence):
            raw_members = members
        else:
            raise ValueError(f"{field_name}[{index}] must contain target IDs")
        target_ids: List[str] = []
        for member in raw_members:
            if isinstance(member, Mapping):
                target_id = str(member.get("target_id") or member.get("id") or "").strip()
            else:
                target_id = str(member).strip()
            if not target_id:
                raise ValueError(f"{field_name}[{index}] contains a target without an ID")
            target_ids.append(target_id)
        if not target_ids:
            raise ValueError(f"{field_name}[{index}] must not be empty")
        stages.append(tuple(target_ids))
    return tuple(stages)


def _temporal_embedded_stage_ids(value: Any) -> Optional[Tuple[Tuple[str, ...], ...]]:
    if isinstance(value, Mapping):
        rows = [(str(target_id), payload) for target_id, payload in value.items()]
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        rows = [("", payload) for payload in value]
    else:
        return None
    staged: List[Tuple[str, str]] = []
    unstaged = 0
    for index, (mapping_id, payload) in enumerate(rows):
        if not isinstance(payload, Mapping):
            unstaged += 1
            continue
        raw = dict(payload)
        target_id = str(
            raw.get("target_id")
            or raw.get("id")
            or mapping_id
            or f"{raw.get('kind') or 'node'}_{index + 1}"
        ).strip()
        stage_value = next(
            (raw[field] for field in ("stage_id", "stage_index", "stage") if field in raw),
            None,
        )
        if stage_value in (None, ""):
            unstaged += 1
            continue
        staged.append((str(stage_value), target_id))
    if not staged:
        return None
    if unstaged:
        raise ValueError("every explicit target binding must declare a stage when expected_stages is omitted")
    stage_order: List[str] = []
    members_by_stage: Dict[str, List[str]] = {}
    for stage_id, target_id in staged:
        if stage_id not in members_by_stage:
            stage_order.append(stage_id)
            members_by_stage[stage_id] = []
        members_by_stage[stage_id].append(target_id)
    return tuple(tuple(members_by_stage[stage_id]) for stage_id in stage_order)


def _temporal_semantic_label(value: Any, *, field_name: str) -> str:
    if isinstance(value, str):
        label = value.strip()
    elif isinstance(value, Mapping):
        label = str(
            next(
                (
                    value.get(field)
                    for field in (
                        "semantic_target",
                        "target_label",
                        "label",
                        "name",
                        "text",
                        "target",
                        "segment",
                        "state",
                        "checkpoint",
                        "expected_value",
                        "value",
                    )
                    if value.get(field) not in (None, "")
                ),
                value.get("target_id") or value.get("id") or "",
            )
        ).strip()
        if not label:
            source = str(value.get("source") or value.get("from") or "").strip()
            target = str(value.get("destination") or value.get("to") or "").strip()
            label = f"{source} -> {target}" if source and target else ""
    else:
        label = ""
    if not label:
        raise ValueError(f"{field_name} needs a non-empty query-bound semantic target")
    return label


def _temporal_semantic_member(
    value: Any,
    *,
    kind: str,
    default_id: str,
    field_name: str,
) -> Dict[str, Any]:
    raw = dict(value) if isinstance(value, Mapping) else {}
    target_id = str(raw.get("target_id") or raw.get("id") or default_id).strip()
    if not target_id:
        raise ValueError(f"{field_name} needs a stable target ID")
    member = {
        "target_id": target_id,
        "kind": str(raw.get("kind") or kind),
        "semantic_label": _temporal_semantic_label(value, field_name=field_name),
    }
    selector = raw.get("selector")
    if isinstance(selector, str) and selector.strip():
        member["selector"] = selector.strip()
    for key in (
        "state_attribute",
        "active_values",
        "active_classes",
        "visible_is_active",
        "state_binding",
        "active_state",
    ):
        if key in raw:
            member[key] = raw[key]
    return member


def _temporal_semantic_sequence(value: Any, *, field_name: str) -> List[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{field_name} must be a query-bound semantic target list")
    rows = list(value)
    if not rows:
        raise ValueError(f"{field_name} must not be empty")
    return rows


def _temporal_terminal_ids(
    value: Any,
    *,
    targets: Sequence[Mapping[str, Any]],
    default_ids: Sequence[str],
) -> List[str]:
    if value in (None, "", []):
        return list(default_ids)
    raw_values = [value] if isinstance(value, str) else value
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes)):
        raise ValueError("terminal_targets must contain query-bound target IDs or labels")
    by_id = {str(target["target_id"]): str(target["target_id"]) for target in targets}
    by_label: Dict[str, List[str]] = {}
    for target in targets:
        label = str(target.get("semantic_label") or "").strip().casefold()
        by_label.setdefault(label, []).append(str(target["target_id"]))
    resolved: List[str] = []
    for item in raw_values:
        key = str(item).strip()
        if key in by_id:
            resolved.append(by_id[key])
            continue
        label_matches = by_label.get(key.casefold(), [])
        if len(label_matches) != 1:
            raise ValueError(f"terminal target cannot be mapped exactly: {key!r}")
        resolved.append(label_matches[0])
    return resolved


def _temporal_semantic_plan(selection: Mapping[str, Any]) -> Dict[str, Any]:
    strategy_id = _temporal_strategy_id(selection)
    bindings = _temporal_binding_source(selection)
    targets: List[Dict[str, Any]] = []
    stages: List[List[str]] = []
    stage_contract: List[Dict[str, Any]] = []
    declared_segments: List[str] = []

    if strategy_id == PROCESS_PATH_STRATEGY:
        node_values = _temporal_semantic_sequence(
            bindings.get("ordered_nodes"),
            field_name="ordered_nodes",
        )
        segment_values = _temporal_semantic_sequence(
            bindings.get("ordered_segments"),
            field_name="ordered_segments",
        )
        if len(node_values) < 2 or len(segment_values) != len(node_values) - 1:
            raise ValueError(
                "process path requires at least two semantic nodes and exactly one segment between nodes"
            )
        nodes = [
            _temporal_semantic_member(
                value,
                kind="node",
                default_id=f"node_{index + 1}",
                field_name=f"ordered_nodes[{index}]",
            )
            for index, value in enumerate(node_values)
        ]
        segments = [
            _temporal_semantic_member(
                value,
                kind="edge",
                default_id=f"edge_{index + 1}",
                field_name=f"ordered_segments[{index}]",
            )
            for index, value in enumerate(segment_values)
        ]
        declared_segments = [str(segment["semantic_label"]) for segment in segments]
        targets.append(nodes[0])
        stages.append([str(nodes[0]["target_id"])])
        stage_contract.append(
            {
                "stage_id": "stage_1",
                "ordinal": 1,
                "semantic_label": str(nodes[0]["semantic_label"]),
                "target_ids": [str(nodes[0]["target_id"])],
            }
        )
        for segment, node in zip(segments, nodes[1:]):
            targets.extend((segment, node))
            stages.append([str(segment["target_id"]), str(node["target_id"])])
            stage_contract.append(
                {
                    "stage_id": f"stage_{len(stage_contract) + 1}",
                    "ordinal": len(stage_contract) + 1,
                    "semantic_label": (
                        f"{segment['semantic_label']} -> {node['semantic_label']}"
                    ),
                    "target_ids": [str(segment["target_id"]), str(node["target_id"])],
                }
            )
    elif strategy_id == AUTO_STAGED_STRATEGY:
        typed_stage_fields = (
            "stage_bindings",
            "stages",
            "declared_units",
            "declared_states",
            "declared_checkpoints",
        )
        stage_source = next(
            (field for field in typed_stage_fields if bindings.get(field) not in (None, "", [])),
            "",
        )
        if not stage_source:
            raise ValueError(
                "auto-staged process requires stage_bindings, declared_states, or declared_checkpoints; "
                "response_targets are critic response channels, not machine stages"
            )
        stage_values = bindings[stage_source]
        for stage_index, stage in enumerate(
            _temporal_semantic_sequence(stage_values, field_name=stage_source)
        ):
            if stage_source == "declared_units" and isinstance(stage, Mapping):
                stage = {
                    **dict(stage),
                    "target_id": str(
                        stage.get("unit_id")
                        or stage.get("target_id")
                        or f"step-{stage_index + 1}"
                    ),
                    "semantic_label": str(
                        stage.get("label")
                        or stage.get("semantic_label")
                        or stage.get("unit_id")
                        or ""
                    ),
                }
            members = stage.get("targets") if isinstance(stage, Mapping) and "targets" in stage else [stage]
            if isinstance(members, (str, bytes)):
                members = [members]
            member_values = _temporal_semantic_sequence(
                members,
                field_name=f"{stage_source}[{stage_index}]",
            )
            stage_ids: List[str] = []
            for member_index, member in enumerate(member_values):
                target = _temporal_semantic_member(
                    member,
                    kind="node",
                    default_id=f"stage_{stage_index + 1}_target_{member_index + 1}",
                    field_name=f"{stage_source}[{stage_index}].targets[{member_index}]",
                )
                targets.append(target)
                stage_ids.append(str(target["target_id"]))
            stages.append(stage_ids)
            stage_label = ""
            stage_id = f"stage_{stage_index + 1}"
            if isinstance(stage, Mapping):
                stage_id = str(
                    stage.get("stage_id")
                    or stage.get("unit_id")
                    or stage.get("id")
                    or stage_id
                ).strip()
                stage_label = str(
                    stage.get("semantic_label")
                    or stage.get("label")
                    or stage.get("name")
                    or stage.get("state")
                    or stage.get("checkpoint")
                    or ""
                ).strip()
            elif isinstance(stage, str):
                stage_label = stage.strip()
            if not stage_label:
                stage_label = " + ".join(
                    str(target["semantic_label"])
                    for target in targets[-len(stage_ids) :]
                )
            stage_contract.append(
                {
                    "stage_id": stage_id,
                    "ordinal": stage_index + 1,
                    "semantic_label": stage_label,
                    "target_ids": stage_ids,
                }
            )
    else:
        raise ValueError(f"unsupported temporal process strategy: {strategy_id or '<missing>'}")

    target_ids = [str(target["target_id"]) for target in targets]
    if len(target_ids) != len(set(target_ids)):
        raise ValueError("query-bound temporal target IDs must be unique")
    node_count = sum(target.get("kind") == "node" for target in targets)
    if node_count < 2:
        raise ValueError("a temporal process needs at least two query-bound semantic stages")
    terminal_value = bindings.get("terminal_target_ids") or bindings.get("terminal_targets")
    default_terminal_ids = (
        [str(next(target for target in reversed(targets) if target["kind"] == "node")["target_id"])]
        if strategy_id == PROCESS_PATH_STRATEGY
        else stages[-1]
    )
    terminal_ids = _temporal_terminal_ids(
        terminal_value,
        targets=targets,
        default_ids=default_terminal_ids,
    )
    observations: List[Dict[str, str]] = []
    for index, raw in enumerate(bindings.get("response_bindings") or []):
        if not isinstance(raw, Mapping):
            raise ValueError(f"response_bindings[{index}] must be an object")
        label = str(raw.get("label") or "").strip()
        channel = str(raw.get("channel") or "").strip()
        relation = str(raw.get("relation") or "").strip()
        if not label or channel not in {"position", "text", "state"} or relation != "follows_stage":
            raise ValueError(
                f"response_bindings[{index}] requires label, channel=position/text/state and relation=follows_stage"
            )
        observations.append({"label": label, "channel": channel, "relation": relation})
    return {
        "targets": targets,
        "expected_stages": stages,
        "stage_contract": stage_contract,
        "terminal_targets": terminal_ids,
        "path_binding_mode": "element_edges",
        "declared_segments": declared_segments,
        "observations": observations[:6],
        "stage_source": stage_source if strategy_id == AUTO_STAGED_STRATEGY else "ordered_nodes",
    }


_TEMPORAL_SELECTOR_CARDINALITY_JS = r"""
selector => {
  try {
    const matches = [...document.querySelectorAll(selector)];
    return {selector, match_count: matches.length, valid_css: true};
  } catch (error) {
    return {selector, match_count: 0, valid_css: false, error: String(error)};
  }
}
"""


_TEMPORAL_CANDIDATE_SELECTOR_JS = r"""
candidateId => {
  const matches = [...document.querySelectorAll(`[data-eval-candidate="${CSS.escape(candidateId)}"]`)];
  if (matches.length !== 1) {
    return {selector: '', match_count: matches.length, basis: 'candidate_id_not_unique'};
  }
  const source = matches[0];
  const semanticCarrier = node => {
    let current=node;
    while(current&&current.nodeType===1&&!current.matches('.slide,section[data-slide],[data-slide],body')){
      const descriptor=`${current.id||''} ${typeof current.className==='string'?current.className:(current.className&&current.className.baseVal)||''}`;
      const stateful=['data-state','data-status','data-process-state','data-checkpoint','data-phase','aria-current','aria-selected'].some(name=>current.hasAttribute(name));
      const named=/(?:^|[\s_-])(node|stage|step|phase|state|status|process|card)(?:$|[\s_-])/i.test(descriptor);
      const rect=current.getBoundingClientRect();
      if((stateful||named)&&rect.width*rect.height<innerWidth*innerHeight*.7)return current;
      current=current.parentElement;
    }
    return node;
  };
  const element = semanticCarrier(source);
  const unique = selector => {
    try { return document.querySelectorAll(selector).length === 1; } catch (_) { return false; }
  };
  if (element.id) {
    const selector = `#${CSS.escape(element.id)}`;
    if (unique(selector)) return {selector, match_count: 1, basis: 'unique_id'};
  }
  const parts = [];
  let node = element;
  while (node && node.nodeType === 1) {
    if (node.id) {
      const root = `#${CSS.escape(node.id)}`;
      if (unique(root)) {
        const selector = [root, ...parts].join(' > ');
        if (unique(selector)) return {selector, match_count: 1, basis: 'anchored_dom_path'};
      }
    }
    const tag = node.tagName.toLowerCase();
    const siblings = node.parentElement
      ? [...node.parentElement.children].filter(sibling => sibling.tagName === node.tagName)
      : [node];
    const position = siblings.indexOf(node) + 1;
    parts.unshift(`${tag}:nth-of-type(${position})`);
    const selector = parts.join(' > ');
    if (unique(selector)) return {selector, match_count: 1, basis: 'unique_dom_path'};
    node = node.parentElement;
  }
  const selector = parts.join(' > ');
  return {selector, match_count: unique(selector) ? 1 : 0, basis: 'full_dom_path'};
}
"""


_TEMPORAL_OBSERVATION_SELECTOR_JS = r"""
candidateId => {
  const matches = [...document.querySelectorAll(`[data-eval-candidate="${CSS.escape(candidateId)}"]`)];
  if (matches.length !== 1) return {selector:'',match_count:matches.length,basis:'candidate_id_not_unique'};
  const element = matches[0];
  const unique = selector => {
    try { return document.querySelectorAll(selector).length === 1; } catch (_) { return false; }
  };
  if (element.id) {
    const selector = `#${CSS.escape(element.id)}`;
    if (unique(selector)) return {selector,match_count:1,basis:'unique_observation_id'};
  }
  const selector = `[data-eval-candidate="${CSS.escape(candidateId)}"]`;
  return {selector,match_count:document.querySelectorAll(selector).length,basis:'exact_observation_candidate'};
}
"""


_TEMPORAL_PROCESS_REGION_JS = r"""
candidateIds => {
  const elements = candidateIds.map(candidateId => {
    const matches = [...document.querySelectorAll(`[data-eval-candidate="${CSS.escape(candidateId)}"]`)];
    return matches.length === 1 ? matches[0] : null;
  }).filter(Boolean);
  if (elements.length !== candidateIds.length || new Set(elements).size < 2) {
    return {error: 'node_candidates_are_not_distinct'};
  }
  let region = elements[0];
  while (region && !elements.every(element => region.contains(element))) region = region.parentElement;
  if (!region || region.matches('html,body,.slide,section[data-slide],[data-slide].active')) {
    return {error: 'smallest_common_ancestor_is_not_a_bounded_process_region'};
  }
  const rect = region.getBoundingClientRect();
  const style = getComputedStyle(region);
  const areaRatio = rect.width * rect.height / Math.max(1, innerWidth * innerHeight);
  if (
    style.display === 'none' || style.visibility === 'hidden' || Number(style.opacity || '1') <= 0.02
    || rect.width < 40 || rect.height < 30 || areaRatio > 0.9
  ) {
    return {error: 'smallest_common_ancestor_is_not_visible_or_bounded', area_ratio: areaRatio};
  }
  window.__dynamicEvalCandidateSeq = (window.__dynamicEvalCandidateSeq || 0) + 1;
  const evalId = region.getAttribute('data-eval-candidate') || `process-region-${window.__dynamicEvalCandidateSeq}`;
  region.setAttribute('data-eval-candidate', evalId);
  return {
    eval_id: evalId,
    type: 'visual',
    why: 'temporal-node-common-ancestor',
    tag: region.tagName.toLowerCase(),
    role: region.getAttribute('role') || '',
    text: (region.innerText || region.textContent || '').replace(/\s+/g, ' ').trim().slice(0, 160),
    name: `${region.id || ''} ${typeof region.className === 'string' ? region.className : ''} `
      + `${region.getAttribute('aria-label') || ''}`.trim().slice(0, 200),
    context: '',
    listener_types: [],
    bbox: [Math.round(rect.x), Math.round(rect.y), Math.round(rect.width), Math.round(rect.height)],
    cursor: style.cursor || '',
    hit_test: true,
    active_like: false,
    area_ratio: Number(areaRatio.toFixed(6))
  };
}
"""


def _temporal_label_key(value: Any) -> str:
    return "".join(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", str(value).casefold()))


def _temporal_candidate_exact_label(candidate: Mapping[str, Any], target: str) -> bool:
    wanted = {
        _temporal_label_key(part)
        for part in re.split(r"[/|｜]", target)
        if _temporal_label_key(part)
    }
    own_labels = {
        _temporal_label_key(candidate.get(field) or "")
        for field in ("text", "name")
        if _temporal_label_key(candidate.get(field) or "")
    }
    return bool(wanted & own_labels)


def _temporal_stage_carrier_candidate(
    candidate: Mapping[str, Any],
    target: str,
) -> bool:


    target_key = _temporal_label_key(target)
    text_key = _temporal_label_key(candidate.get("text") or "")
    if not target_key or target_key not in text_key:
        return False
    descriptor = " ".join(
        str(candidate.get(field) or "")
        for field in ("name", "why", "tag")
    )
    if re.search(r"(?:^|[\s_-])(title|badge|clock|description|desc|status-row)(?:$|[\s_-])", descriptor, re.I):
        return False
    return bool(
        re.search(
            r"(?:^|[\s_-])(?:stage|step|phase|process|node|card|st\d*)(?:$|[\s_-])",
            descriptor,
            re.I,
        )
    )


def _temporal_observation_carrier_candidate(
    candidate: Mapping[str, Any],
    target: str,
    *,
    response_channel: str,
) -> bool:


    stem = re.sub(
        r"(?:位置|状态|数值|文本|说明|标记|指示器|position|status|value|text|marker|indicator)$",
        "",
        str(target).strip(),
        flags=re.I,
    ).strip()
    stem_key = _temporal_label_key(stem)
    own_key = _temporal_label_key(
        " ".join(str(candidate.get(field) or "") for field in ("text", "name"))
    )
    if not stem_key or stem_key not in own_key:
        return False
    bbox = list(candidate.get("bbox") or [])
    area = (
        float(bbox[2]) * float(bbox[3])
        if len(bbox) >= 4
        else float("inf")
    )
    if response_channel == "position" and area <= 25_000:
        return True
    descriptor = " ".join(
        str(candidate.get(field) or "")
        for field in ("name", "why", "tag")
    )
    return bool(
        candidate.get("hidden_at_resolution")
        or re.search(
            r"(?:^|[\s_-])(?:marker|cursor|pointer|indicator|dot|icon|truck|vehicle|current|status|value|label)(?:$|[\s_-])",
            descriptor,
            re.I,
        )
    )


def _temporal_candidate_trace(
    candidate: Mapping[str, Any],
    *,
    match_kind: str = "",
    exact_label: bool = False,
) -> Dict[str, Any]:
    return {
        "candidate_id": str(candidate.get("eval_id") or ""),
        "type": str(candidate.get("type") or ""),
        "tag": str(candidate.get("tag") or ""),
        "role": str(candidate.get("role") or ""),
        "text": str(candidate.get("text") or "")[:160],
        "name": str(candidate.get("name") or "")[:200],
        "context": str(candidate.get("context") or "")[:360],
        "listener_types": [str(value) for value in candidate.get("listener_types") or []][:12],
        "bbox": list(candidate.get("bbox") or [])[:4],
        "hit_test": candidate.get("hit_test") is not False,
        "why": str(candidate.get("why") or ""),
        "match_kind": match_kind,
        "exact_label": exact_label,
    }


def _temporal_candidate_exact_selector(page: Any, candidate: Mapping[str, Any]) -> Dict[str, Any]:
    candidate_id = str(candidate.get("eval_id") or "").strip()
    if not candidate_id:
        return {"selector": "", "match_count": 0, "basis": "missing_candidate_id"}
    return dict(page.evaluate(_TEMPORAL_CANDIDATE_SELECTOR_JS, candidate_id) or {})


def _temporal_observation_exact_selector(page: Any, candidate: Mapping[str, Any]) -> Dict[str, Any]:
    candidate_id = str(candidate.get("eval_id") or "").strip()
    if not candidate_id:
        return {"selector": "", "match_count": 0, "basis": "missing_candidate_id"}
    return dict(page.evaluate(_TEMPORAL_OBSERVATION_SELECTOR_JS, candidate_id) or {})


def _temporal_process_region_candidate(
    page: Any,
    node_candidates: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    candidate_ids = [str(candidate.get("eval_id") or "") for candidate in node_candidates]
    if not candidate_ids or any(not candidate_id for candidate_id in candidate_ids):
        return {"error": "node_candidates_need_stable_ids"}
    return dict(page.evaluate(_TEMPORAL_PROCESS_REGION_JS, candidate_ids) or {})


def _resolved_temporal_selection(
    selection: Mapping[str, Any],
    *,
    plan: Mapping[str, Any],
    selectors: Mapping[str, str],
) -> Dict[str, Any]:
    bindings = _temporal_binding_source(selection)
    target_bindings: List[Dict[str, Any]] = []
    for target in plan.get("targets") or []:
        target_id = str(target["target_id"])
        binding = {
            key: value
            for key, value in target.items()
            if key
            in {
                "target_id",
                "kind",
                "semantic_label",
                "response_channel",
                "response_relation",
                "state_attribute",
                "active_values",
                "active_classes",
                "visible_is_active",
                "state_binding",
                "active_state",
            }
        }
        binding["selector"] = selectors[target_id]
        target_bindings.append(binding)
    bindings.update(
        {
            "temporal_target_bindings": target_bindings,
            "expected_stages": [list(stage) for stage in plan.get("expected_stages") or []],
            "temporal_stage_contract": [
                dict(stage) for stage in plan.get("stage_contract") or []
            ],
            "terminal_target_ids": list(plan.get("terminal_targets") or []),
            "path_binding_mode": str(plan.get("path_binding_mode") or "element_edges"),
            "declared_segments": list(plan.get("declared_segments") or []),
        }
    )
    resolved = dict(selection)
    resolved["bindings"] = bindings
    return resolved


def resolve_temporal_process_selection(
    page: Any,
    selection: Mapping[str, Any],
    *,
    out_dir: Path,
    discover_fn: Optional[Callable[..., Any]] = None,
    rank_fn: Optional[Callable[..., Any]] = None,
    match_kind_fn: Optional[Callable[..., str]] = None,
    bounded_locator_fn: Optional[Callable[..., Any]] = None,
    selector_fn: Optional[Callable[..., Mapping[str, Any]]] = None,
    region_fn: Optional[Callable[..., Mapping[str, Any]]] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:


    strategy_id = _temporal_strategy_id(selection)
    trace: Dict[str, Any] = {
        "trace_schema_version": TEMPORAL_TARGET_RESOLUTION_VERSION,
        "strategy_id": strategy_id,
        "resolution_status": "unresolved",
        "resolution_mode": "runtime_semantic",
        "valid": False,
        "selector_inference_used": True,
        "locator_action": "inspect",
        "execution_action": "none_wait_only",
        "candidate_count": 0,
        "candidate_inventory": [],
        "targets": [],
        "errors": [],
    }
    if strategy_id not in TEMPORAL_PROCESS_STRATEGIES:
        trace["errors"].append(f"strategy_not_owned_by_temporal_resolver:{strategy_id or 'missing'}")
        return None, trace

    try:
        explicit_spec = temporal_process_spec_from_selection(
            selection,
            expected_page_identity="runtime-resolution",
        )
    except (TypeError, ValueError):
        explicit_spec = None
    if explicit_spec is not None:
        target_traces: List[Dict[str, Any]] = []
        errors: List[str] = []
        for target in explicit_spec.targets:
            facts = dict(page.evaluate(_TEMPORAL_SELECTOR_CARDINALITY_JS, target.selector) or {})
            target_traces.append(
                {
                    "target_id": target.target_id,
                    "kind": target.kind,
                    "semantic_label": "",
                    "ranking": [],
                    "choice": {
                        "tier": "explicit_binding",
                        "confidence": "high" if facts.get("match_count") == 1 else "low",
                        **facts,
                    },
                }
            )
            if facts.get("valid_css") is False or facts.get("match_count") != 1:
                errors.append(
                    f"explicit selector for {target.target_id!r} matched {facts.get('match_count', 0)} elements"
                )
        trace.update(
            {
                "resolution_status": "resolved_explicit_binding" if not errors else "unresolved",
                "resolution_mode": "explicit_binding",
                "valid": not errors,
                "selector_inference_used": False,
                "targets": target_traces,
                "errors": errors,
            }
        )
        return (dict(selection) if not errors else None), trace

    try:
        plan = _temporal_semantic_plan(selection)
    except (TypeError, ValueError) as exc:
        trace["errors"].append(f"{type(exc).__name__}:{str(exc)[:300]}")
        return None, trace

    if discover_fn is None or rank_fn is None or match_kind_fn is None or bounded_locator_fn is None:
        from dynamic_eval.probe.interaction import (
            _bounded_model_target,
            _candidate_target_match_kind,
            _declared_target_candidates,
            discover,
        )

        discover_fn = discover_fn or discover
        rank_fn = rank_fn or _declared_target_candidates
        match_kind_fn = match_kind_fn or _candidate_target_match_kind
        bounded_locator_fn = bounded_locator_fn or _bounded_model_target
    selector_fn = selector_fn or _temporal_candidate_exact_selector
    region_fn = region_fn or _temporal_process_region_candidate

    try:
        candidates, capabilities = discover_fn(page)
        candidates = [dict(candidate) for candidate in candidates if isinstance(candidate, Mapping)]
        candidates.extend(_semantic_visual_candidates_on_active_page(page))
        candidates.extend(
            _hidden_semantic_observation_candidates(
                page,
                [str(value.get("label") or "") for value in plan.get("observations") or []],
            )
        )
        active_candidate_ids = _active_page_candidate_ids(page)
        if active_candidate_ids:
            candidates = [
                candidate for candidate in candidates
                if str(candidate.get("eval_id") or "") in active_candidate_ids
            ]
        candidates = list({
            str(candidate.get("eval_id") or ""): candidate
            for candidate in candidates
            if str(candidate.get("eval_id") or "")
        }.values())
    except Exception as exc:
        trace["errors"].append(f"candidate_discovery_failed:{type(exc).__name__}:{str(exc)[:260]}")
        return None, trace
    trace["candidate_count"] = len(candidates)
    trace["candidate_capabilities"] = dict(capabilities) if isinstance(capabilities, Mapping) else {}
    trace["candidate_inventory"] = [
        _temporal_candidate_trace(candidate) for candidate in candidates[:48]
    ]
    auto_process_region = None
    if strategy_id == AUTO_STAGED_STRATEGY:
        region_candidates = [
            candidate
            for candidate in candidates
            if str(candidate.get("why") or "")
            in {"active-page-semantic-carrier", "active-page-process-region"}
        ]
        if region_candidates:
            semantic_regions = [
                candidate
                for candidate in region_candidates
                if str(candidate.get("why") or "") == "active-page-semantic-carrier"
            ]
            auto_process_region = min(
                semantic_regions or region_candidates,
                key=lambda candidate: float((candidate.get("bbox") or [0, 0, 1, 1])[2])
                * float((candidate.get("bbox") or [0, 0, 1, 1])[3]),
            )

    used_candidate_ids: set[str] = set()
    selectors: Dict[str, str] = {}
    chosen_candidates: Dict[str, Mapping[str, Any]] = {}
    delegated_edge_ids: List[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    contract = {**_temporal_binding_source(selection)}
    contract["source_span"] = selection.get("source_span") or contract.get("source_span") or ""

    for index, target in enumerate(plan["targets"]):
        target_id = str(target["target_id"])
        label = str(target["semantic_label"])
        target_trace: Dict[str, Any] = {
            "target_id": target_id,
            "kind": str(target["kind"]),
            "semantic_label": label,
            "ranking": [],
            "choice": None,
        }
        available = [
            candidate
            for candidate in candidates
            if str(candidate.get("eval_id") or "") not in used_candidate_ids
        ]
        ranked = list(rank_fn(available, label, action="inspect"))
        for candidate in ranked[:24]:
            match_kind = match_kind_fn(candidate, label, action="inspect")
            target_trace["ranking"].append(
                _temporal_candidate_trace(
                    candidate,
                    match_kind=match_kind,
                    exact_label=_temporal_candidate_exact_label(candidate, label),
                )
            )
        exact = [
            candidate for candidate in ranked if _temporal_candidate_exact_label(candidate, label)
        ]
        exact_roots = {
            str(candidate.get("semantic_root_key") or candidate.get("eval_id") or "")
            for candidate in exact
        }
        stable_node_carriers = (
            [
                candidate
                for candidate in ranked
                if _temporal_stage_carrier_candidate(candidate, label)
            ]
            if target["kind"] == "node"
            else []
        )
        chosen: Optional[Mapping[str, Any]] = stable_node_carriers[0] if stable_node_carriers else None
        choice_tier = "deterministic_stable_stage_carrier" if chosen is not None else ""
        if chosen is None and len(exact_roots) == 1 and exact:
            chosen = exact[0]
            choice_tier = "deterministic_unique_exact_semantic_root"
        confidence = "high" if chosen is not None else "low"
        shared_canvas_rejected = False
        locator_trace: Dict[str, Any] = {}
        if chosen is None and strategy_id == PROCESS_PATH_STRATEGY and target["kind"] == "edge":
            target_trace["choice"] = {
                "tier": "delegated_to_process_region_video",
                "confidence": "not_applicable",
                "candidate_id": "",
                "used_for_collector": False,
            }
            trace["targets"].append(target_trace)
            delegated_edge_ids.append(target_id)
            continue
        if chosen is None:
            ranked_ids = {str(candidate.get("eval_id") or "") for candidate in ranked}
            locator_pool = ranked + [
                candidate
                for candidate in available
                if str(candidate.get("eval_id") or "") not in ranked_ids
            ]
            chosen_candidate, locator_trace = bounded_locator_fn(
                page,
                target=label,
                action="inspect",
                candidates=locator_pool,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=(
                    f"temporal_{selection.get('selection_id') or selection.get('id') or strategy_id}_{index + 1}"
                ),
            )
            decision = locator_trace.get("decision") if isinstance(locator_trace, Mapping) else {}
            confidence = str((decision or {}).get("confidence") or "low")
            candidate_id = str((chosen_candidate or {}).get("eval_id") or "")
            if confidence == "high" and candidate_id and candidate_id not in used_candidate_ids:
                chosen = chosen_candidate
                choice_tier = str(locator_trace.get("tier") or "bounded_locator_model")
            else:
                shared_canvas_rejected = bool(
                    confidence == "high"
                    and candidate_id in used_candidate_ids
                    and str((chosen_candidate or {}).get("tag") or "") == "canvas"
                )
                chosen = None
            target_trace["bounded_locator"] = dict(locator_trace)
        if chosen is None and auto_process_region is not None:


            chosen = auto_process_region
            confidence = "high"
            choice_tier = "shared_auto_process_region"

        if chosen is None:
            target_trace["choice"] = {
                "tier": choice_tier or "unresolved",
                "confidence": confidence,
                "candidate_id": "",
            }
            trace["targets"].append(target_trace)
            if shared_canvas_rejected:
                trace["errors"].append(
                    "canvas_node_localization_blocked: multiple declared nodes resolve to one canvas surface"
                )
                return None, trace
            trace["errors"].append(
                f"no high-confidence unique candidate for temporal target {target_id!r} ({label!r})"
            )
            return None, trace

        selector_facts = dict(selector_fn(page, chosen) or {})
        selector = str(selector_facts.get("selector") or "").strip()
        candidate_id = str(chosen.get("eval_id") or "")
        selector_reused = selector in selectors.values()
        if (
            strategy_id == AUTO_STAGED_STRATEGY
            and auto_process_region is not None
            and choice_tier != "shared_auto_process_region"
            and (
                not selector
                or selector_facts.get("match_count") != 1
                or selector_reused
            )
        ):
            chosen = auto_process_region
            choice_tier = "shared_auto_process_region"
            selector_facts = dict(selector_fn(page, chosen) or {})
            selector = str(selector_facts.get("selector") or "").strip()
            candidate_id = str(chosen.get("eval_id") or "")
            selector_reused = selector in selectors.values()
        shared_auto_region = (
            strategy_id == AUTO_STAGED_STRATEGY
            and choice_tier == "shared_auto_process_region"
        )
        if (
            strategy_id == PROCESS_PATH_STRATEGY
            and target["kind"] == "edge"
            and (not selector or selector_facts.get("match_count") != 1 or selector_reused)
        ):
            target_trace["choice"] = {
                "tier": "delegated_to_process_region_video",
                "confidence": "not_applicable",
                "candidate_id": candidate_id,
                "used_for_collector": False,
                **selector_facts,
            }
            trace["targets"].append(target_trace)
            delegated_edge_ids.append(target_id)
            continue
        if (
            not selector
            or selector_facts.get("match_count") != 1
            or selector_reused and not shared_auto_region
        ):
            target_trace["choice"] = {
                "tier": choice_tier,
                "confidence": "low",
                "candidate_id": candidate_id,
                **selector_facts,
            }
            trace["targets"].append(target_trace)
            if str(chosen.get("tag") or "") == "canvas" and selector_reused:
                trace["errors"].append(
                    "canvas_node_localization_blocked: multiple declared nodes resolve to one canvas surface"
                )
                return None, trace
            trace["errors"].append(
                f"candidate for temporal target {target_id!r} did not yield a distinct exact selector"
            )
            return None, trace
        used_candidate_ids.add(candidate_id)
        selectors[target_id] = selector
        chosen_candidates[target_id] = chosen
        target_trace["choice"] = {
            "tier": choice_tier,
            "confidence": "high",
            "candidate_id": candidate_id,
            "bbox": list(chosen.get("bbox") or [])[:4],
            **selector_facts,
        }
        trace["targets"].append(target_trace)

    if delegated_edge_ids:
        node_targets = [target for target in plan["targets"] if target["kind"] == "node"]
        node_candidates = [
            chosen_candidates[str(target["target_id"])]
            for target in node_targets
            if str(target["target_id"]) in chosen_candidates
        ]
        if len(node_candidates) != len(node_targets):
            trace["errors"].append("region-video fallback requires every node to resolve independently")
            return None, trace
        region_candidate = dict(region_fn(page, node_candidates) or {})
        region_locator_trace: Dict[str, Any] = {}
        region_tier = "smallest_node_common_ancestor"
        if region_candidate.get("error"):
            node_candidate_ids = {
                str(candidate.get("eval_id") or "") for candidate in node_candidates
            }
            region_pool = [
                candidate
                for candidate in candidates
                if str(candidate.get("eval_id") or "") not in node_candidate_ids
            ]
            region_candidate_raw, region_locator_trace = bounded_locator_fn(
                page,
                target=(
                    "process path region containing "
                    + ", ".join(str(target["semantic_label"]) for target in node_targets)
                ),
                action="inspect",
                candidates=region_pool,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=(
                    f"temporal_{selection.get('selection_id') or selection.get('id') or strategy_id}_region"
                ),
            )
            decision = region_locator_trace.get("decision") if isinstance(region_locator_trace, Mapping) else {}
            if str((decision or {}).get("confidence") or "low") != "high" or not region_candidate_raw:
                trace["process_region"] = {
                    "resolution_status": "unresolved",
                    "common_ancestor": region_candidate,
                    "bounded_locator": dict(region_locator_trace),
                }
                trace["errors"].append("no high-confidence bounded process region for unresolved edges")
                return None, trace
            region_candidate = dict(region_candidate_raw)
            region_tier = str(region_locator_trace.get("tier") or "bounded_locator_model")

        region_selector_facts = dict(selector_fn(page, region_candidate) or {})
        region_selector = str(region_selector_facts.get("selector") or "").strip()
        if (
            not region_selector
            or region_selector_facts.get("match_count") != 1
            or region_selector in (selectors[str(target["target_id"])] for target in node_targets)
        ):
            trace["process_region"] = {
                "resolution_status": "unresolved",
                "choice": {
                    "tier": region_tier,
                    "confidence": "low",
                    "candidate_id": str(region_candidate.get("eval_id") or ""),
                    **region_selector_facts,
                },
                "bounded_locator": dict(region_locator_trace),
            }
            trace["errors"].append("process region did not yield one distinct exact selector")
            return None, trace

        region_id = "__process_region"
        region_target = {
            "target_id": region_id,
            "kind": "region",
            "semantic_label": "declared process path region",
            "state_attribute": None,
            "active_classes": [],
            "visible_is_active": True,
        }
        selectors = {
            str(target["target_id"]): selectors[str(target["target_id"])]
            for target in node_targets
        }
        selectors[region_id] = region_selector
        node_stages = [
            [target_id for target_id in stage if target_id in selectors]
            for stage in plan["expected_stages"]
        ]
        plan = {
            **plan,
            "targets": [*node_targets, region_target],
            "expected_stages": [stage for stage in node_stages if stage],
            "stage_contract": [
                {
                    **dict((plan.get("stage_contract") or [])[index]),
                    "target_ids": stage,
                }
                for index, stage in enumerate(node_stages)
                if stage
            ],
            "path_binding_mode": "region_video",
        }
        for target_trace in trace["targets"]:
            if target_trace.get("kind") == "edge":
                target_trace.setdefault("choice", {})["used_for_collector"] = False
        trace["process_region"] = {
            "resolution_status": "resolved",
            "choice": {
                "tier": region_tier,
                "confidence": "high",
                "candidate_id": str(region_candidate.get("eval_id") or ""),
                "bbox": list(region_candidate.get("bbox") or [])[:4],
                **region_selector_facts,
            },
            "bounded_locator": dict(region_locator_trace),
            "delegated_edge_ids": delegated_edge_ids,
        }
        used_candidate_ids = {
            str(candidate.get("eval_id") or "") for candidate in node_candidates
        }
        used_candidate_ids.add(str(region_candidate.get("eval_id") or ""))

    observation_traces: List[Dict[str, Any]] = []
    observation_targets: List[Dict[str, Any]] = []
    for index, observation in enumerate(plan.get("observations") or []):
        label = str(observation.get("label") or "").strip()
        response_channel = str(observation.get("channel") or "").strip()
        response_relation = str(observation.get("relation") or "").strip()
        target_id = f"__observation_{index + 1}"
        observation_trace: Dict[str, Any] = {
            "target_id": target_id,
            "kind": "observation",
            "semantic_label": label,
            "response_channel": response_channel,
            "response_relation": response_relation,
            "resolution_status": "unresolved_optional",
            "ranking": [],
            "choice": None,
        }
        available = [
            candidate
            for candidate in candidates
            if str(candidate.get("eval_id") or "") not in used_candidate_ids
        ]
        ranked = list(rank_fn(available, label, action="inspect"))
        for candidate in ranked[:24]:
            match_kind = match_kind_fn(candidate, label, action="inspect")
            observation_trace["ranking"].append(
                _temporal_candidate_trace(
                    candidate,
                    match_kind=match_kind,
                    exact_label=_temporal_candidate_exact_label(candidate, label),
                )
            )
        exact = [
            candidate for candidate in ranked if _temporal_candidate_exact_label(candidate, label)
        ]
        exact_roots = {
            str(candidate.get("semantic_root_key") or candidate.get("eval_id") or "")
            for candidate in exact
        }
        semantic_carriers = [
            candidate
            for candidate in available
            if _temporal_observation_carrier_candidate(
                candidate,
                label,
                response_channel=response_channel,
            )
        ]
        semantic_carriers.sort(
            key=lambda candidate: (
                not bool(candidate.get("hidden_at_resolution")),
                float((candidate.get("bbox") or [0, 0, 0, 0])[2])
                * float((candidate.get("bbox") or [0, 0, 0, 0])[3]),
            )
        )
        chosen: Optional[Mapping[str, Any]] = semantic_carriers[0] if semantic_carriers else None
        choice_tier = "deterministic_named_observation_carrier" if chosen is not None else ""
        if chosen is None and len(exact_roots) == 1 and exact:
            chosen = exact[0]
            choice_tier = "deterministic_unique_exact_semantic_root"
        locator_trace: Dict[str, Any] = {}
        if chosen is None:
            ranked_ids = {str(candidate.get("eval_id") or "") for candidate in ranked}
            locator_pool = ranked + [
                candidate
                for candidate in available
                if str(candidate.get("eval_id") or "") not in ranked_ids
            ]
            chosen_candidate, locator_trace = bounded_locator_fn(
                page,
                target=label,
                action="inspect",
                candidates=locator_pool,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=(
                    f"temporal_{selection.get('selection_id') or selection.get('id') or strategy_id}"
                    f"_observation_{index + 1}"
                ),
            )
            decision = locator_trace.get("decision") if isinstance(locator_trace, Mapping) else {}
            candidate_id = str((chosen_candidate or {}).get("eval_id") or "")
            if (
                str((decision or {}).get("confidence") or "low") == "high"
                and candidate_id
                and candidate_id not in used_candidate_ids
            ):
                chosen = chosen_candidate
                choice_tier = str(locator_trace.get("tier") or "bounded_locator_model")
            observation_trace["bounded_locator"] = dict(locator_trace)
        if chosen is None:
            observation_trace["choice"] = {
                "tier": choice_tier or "unresolved_optional",
                "confidence": "low",
                "candidate_id": "",
            }
            observation_traces.append(observation_trace)
            continue
        selector_facts = dict(_temporal_observation_exact_selector(page, chosen) or {})
        selector = str(selector_facts.get("selector") or "").strip()
        candidate_id = str(chosen.get("eval_id") or "")
        if (
            not selector
            or selector_facts.get("match_count") != 1
            or selector in selectors.values()
        ):
            observation_trace["choice"] = {
                "tier": choice_tier,
                "confidence": "low",
                "candidate_id": candidate_id,
                **selector_facts,
            }
            observation_traces.append(observation_trace)
            continue
        selectors[target_id] = selector
        used_candidate_ids.add(candidate_id)
        observation_targets.append(
            {
                "target_id": target_id,
                "kind": "observation",
                "semantic_label": label,
                "response_channel": response_channel,
                "response_relation": response_relation,
                "state_attribute": None,
                "active_classes": [],
                "visible_is_active": True,
            }
        )
        observation_trace.update(
            {
                "resolution_status": "resolved_optional_observation",
                "choice": {
                    "tier": choice_tier,
                    "confidence": "high",
                    "candidate_id": candidate_id,
                    "bbox": list(chosen.get("bbox") or [])[:4],
                    **selector_facts,
                },
            }
        )
        observation_traces.append(observation_trace)

    if observation_targets:
        plan = {**plan, "targets": [*(plan.get("targets") or []), *observation_targets]}

    resolved = _resolved_temporal_selection(selection, plan=plan, selectors=selectors)
    trace.update(
        {
            "resolution_status": "resolved_runtime_semantic",
            "path_binding_mode": str(plan.get("path_binding_mode") or "element_edges"),
            "valid": True,
            "used_candidate_ids": sorted(used_candidate_ids),
            "expected_stages": [list(stage) for stage in plan["expected_stages"]],
            "stage_contract": [dict(stage) for stage in plan.get("stage_contract") or []],
            "terminal_targets": list(plan["terminal_targets"]),
            "stage_source": str(plan.get("stage_source") or ""),
            "observation_targets": observation_traces,
        }
    )
    return resolved, trace


def temporal_process_spec_from_selection(
    selection: Mapping[str, Any],
    *,
    expected_page_identity: str,
) -> TemporalProcessSpec:


    strategy_id = _temporal_strategy_id(selection)
    if strategy_id not in TEMPORAL_PROCESS_STRATEGIES:
        raise ValueError(f"unsupported temporal process strategy: {strategy_id or '<missing>'}")
    bindings = _temporal_binding_source(selection)
    explicit_targets = next(
        (
            bindings.get(field)
            for field in ("temporal_target_bindings", "process_target_bindings", "target_bindings")
            if bindings.get(field) not in (None, "", [])
        ),
        None,
    )
    explicit_stages = bindings.get("expected_stages") or bindings.get("stage_order")

    targets: List[TemporalTargetBinding]
    expected_stages: Tuple[Tuple[str, ...], ...]
    if explicit_targets is not None:
        targets = _temporal_target_rows(
            explicit_targets,
            default_kind="node",
            field_name="target_bindings",
        )
        if explicit_stages in (None, "", []):
            embedded_stages = _temporal_embedded_stage_ids(explicit_targets)
            if embedded_stages is None:
                raise ValueError("explicit target_bindings require expected_stages or per-target stage IDs")
            expected_stages = embedded_stages
        else:
            expected_stages = _temporal_stage_ids(explicit_stages, field_name="expected_stages")
    elif strategy_id == PROCESS_PATH_STRATEGY:
        nodes = _temporal_target_rows(
            bindings.get("ordered_nodes"),
            default_kind="node",
            field_name="ordered_nodes",
        )
        segments = _temporal_target_rows(
            bindings.get("ordered_segments"),
            default_kind="edge",
            field_name="ordered_segments",
        )
        if len(nodes) < 2 or len(segments) != len(nodes) - 1:
            raise ValueError(
                "process path requires at least two ordered_nodes and exactly one ordered_segment between nodes"
            )
        targets = [nodes[0]]
        expected_stages_list: List[Tuple[str, ...]] = [(nodes[0].target_id,)]
        for segment, node in zip(segments, nodes[1:]):
            targets.extend((segment, node))
            expected_stages_list.append((segment.target_id, node.target_id))
        expected_stages = tuple(expected_stages_list)
    else:
        stages_value = bindings.get("stage_bindings") or bindings.get("stages")
        if stages_value in (None, "", []):
            raise ValueError(
                "auto-staged process requires typed stage_bindings/stages; "
                "response_targets cannot be promoted to machine stages"
            )
        if not isinstance(stages_value, Sequence) or isinstance(stages_value, (str, bytes)):
            raise ValueError("stage_bindings must be a list")
        targets = []
        stage_rows: List[Tuple[str, ...]] = []
        for index, stage in enumerate(stages_value):
            members = stage.get("targets") if isinstance(stage, Mapping) and "targets" in stage else [stage]
            stage_targets = _temporal_target_rows(
                members,
                default_kind="node",
                field_name=f"stage_bindings[{index}]",
            )
            if not stage_targets:
                raise ValueError(f"stage_bindings[{index}] must not be empty")
            targets.extend(stage_targets)
            stage_rows.append(tuple(target.target_id for target in stage_targets))
        expected_stages = tuple(stage_rows)

    raw_stage_contract = bindings.get("temporal_stage_contract")
    if raw_stage_contract in (None, "", []):
        source_stages = (
            bindings.get("stage_bindings") or bindings.get("stages")
            if strategy_id == AUTO_STAGED_STRATEGY
            else None
        )
        if strategy_id == AUTO_STAGED_STRATEGY and source_stages in (None, "", []):
            raise ValueError("auto-staged process requires a typed temporal stage contract")
        target_labels = {
            target.target_id: target.semantic_label or target.target_id
            for target in targets
        }
        raw_stage_contract = []
        for index, target_ids in enumerate(expected_stages):
            source_stage = (
                source_stages[index]
                if isinstance(source_stages, Sequence)
                and not isinstance(source_stages, (str, bytes))
                and index < len(source_stages)
                else {}
            )
            source_stage = dict(source_stage) if isinstance(source_stage, Mapping) else {}
            label = str(
                source_stage.get("semantic_label")
                or source_stage.get("label")
                or source_stage.get("name")
                or source_stage.get("state")
                or source_stage.get("checkpoint")
                or " + ".join(target_labels[target_id] for target_id in target_ids)
            ).strip()
            raw_stage_contract.append(
                {
                    "stage_id": str(
                        source_stage.get("stage_id")
                        or source_stage.get("id")
                        or f"stage_{index + 1}"
                    ),
                    "ordinal": index + 1,
                    "semantic_label": label,
                    "target_ids": list(target_ids),
                }
            )
    if not isinstance(raw_stage_contract, Sequence) or isinstance(
        raw_stage_contract, (str, bytes)
    ):
        raise ValueError("temporal_stage_contract must be a list of typed stage objects")

    terminal_value = bindings.get("terminal_target_ids") or bindings.get("terminal_targets")
    if terminal_value in (None, "", []):
        terminal_targets = expected_stages[-1] if expected_stages else ()
    elif isinstance(terminal_value, str):
        terminal_targets = (terminal_value,)
    elif isinstance(terminal_value, Sequence):
        if any(not isinstance(value, str) or not value.strip() for value in terminal_value):
            raise ValueError("terminal_targets must contain non-empty target ID strings")
        terminal_targets = tuple(value.strip() for value in terminal_value)
    else:
        raise ValueError("terminal_targets must contain target IDs")

    sampling = bindings.get("sampling_plan") if isinstance(bindings.get("sampling_plan"), Mapping) else {}

    path_binding_mode = str(bindings.get("path_binding_mode") or "element_edges")
    raw_declared_segments = bindings.get("declared_segments") or ()
    if not isinstance(raw_declared_segments, Sequence) or isinstance(raw_declared_segments, (str, bytes)):
        raise ValueError("declared_segments must contain semantic segment labels")
    declared_segments = tuple(str(value).strip() for value in raw_declared_segments if str(value).strip())

    def setting(name: str, default: int) -> int:
        value = bindings.get(name, sampling.get(name, default))
        return int(value)

    default_distinct_states = max(2, min(3, len(expected_stages)))


    default_timeout_ms = min(24_000, max(8_000, len(expected_stages) * 5_000 + 2_000))
    timeout_ms = setting("timeout_ms", default_timeout_ms)
    return TemporalProcessSpec(
        strategy_id=strategy_id,
        expected_page_identity=str(expected_page_identity),
        targets=tuple(targets),
        expected_stages=expected_stages,
        stage_contract=tuple(raw_stage_contract),
        terminal_targets=terminal_targets,
        path_binding_mode=path_binding_mode,
        declared_segments=declared_segments,
        minimum_distinct_states=setting("minimum_distinct_states", default_distinct_states),
        sample_interval_ms=setting("sample_interval_ms", 50),
        timeout_ms=timeout_ms,
        terminal_stability_samples=setting(
            "terminal_stability_samples",
            4 if timeout_ms >= 3_000 else 2,
        ),
        minimum_samples=setting("minimum_samples", 3),
    )


def dispatch_temporal_process_selection(
    page: Any,
    selection: Mapping[str, Any],
    *,
    expected_page_identity: str,
    activate_page: Callable[[Any, int], None],
    prepare_run: Optional[Callable[[Any, int], Optional[Mapping[str, Any]]]] = None,
    collector: Callable[..., Dict[str, Any]] = collect_temporal_process_evidence,
    target_resolution_trace: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:


    strategy_id = _temporal_strategy_id(selection)
    contract_id = str(selection.get("selection_id") or selection.get("id") or strategy_id)
    bindings = _temporal_binding_source(selection)
    page_no = int(selection.get("page") or bindings.get("page") or 0)
    base = {
        "trace_schema_version": TEMPORAL_PROCESS_DISPATCH_VERSION,
        "contract_id": contract_id,
        "selection_id": str(selection.get("selection_id") or selection.get("id") or ""),
        "page": page_no,
        "strategy_id": strategy_id,
        "handled": strategy_id in TEMPORAL_PROCESS_STRATEGIES,
    }
    if strategy_id not in TEMPORAL_PROCESS_STRATEGIES:
        resolution = {
            "valid": False,
            "selector_inference_used": False,
            "errors": [f"strategy_not_owned_by_temporal_dispatch:{strategy_id or 'missing'}"],
        }
        return {
            **base,
            "collector_invoked": False,
            "dispatch_status": "not_applicable",
            "binding_resolution": resolution,
            "temporal_process": None,
        }
    try:
        spec = temporal_process_spec_from_selection(
            selection,
            expected_page_identity=expected_page_identity,
        )
    except (TypeError, ValueError) as exc:
        supplied_trace = dict(target_resolution_trace or {})
        resolution = {
            "valid": False,
            "selector_inference_used": bool(supplied_trace.get("selector_inference_used")),
            "errors": [f"{type(exc).__name__}:{str(exc)[:300]}"],
        }
        return {
            **base,
            "collector_invoked": False,
            "dispatch_status": "binding_resolution_failed",
            "binding_resolution": resolution,
            "target_resolution_trace": supplied_trace
            or {
                "strategy_id": strategy_id,
                "resolution_status": "unresolved",
                **resolution,
            },
            "temporal_process": None,
        }

    supplied_trace = dict(target_resolution_trace or {})
    selector_inference_used = bool(supplied_trace.get("selector_inference_used"))
    binding_resolution = {
        "valid": True,
        "selector_inference_used": selector_inference_used,
        "target_ids": [target.target_id for target in spec.targets],
        "target_kinds": {target.target_id: target.kind for target in spec.targets},
        "expected_stages": [list(stage) for stage in spec.expected_stages],
        "stage_contract": [
            {
                "stage_id": stage.stage_id,
                "ordinal": stage.ordinal,
                "semantic_label": stage.semantic_label,
                "target_ids": list(stage.target_ids),
            }
            for stage in spec.stage_contract
        ],
        "terminal_targets": list(spec.terminal_targets),
        "errors": [],
    }
    try:
        evidence = (
            collector(page, spec, activate_page, prepare_run=prepare_run)
            if prepare_run is not None
            else collector(page, spec, activate_page)
        )
    except Exception as exc:
        return {
            **base,
            "collector_invoked": True,
            "dispatch_status": "collector_failed",
            "binding_resolution": binding_resolution,
            "target_resolution_trace": supplied_trace
            or {
                "strategy_id": strategy_id,
                "resolution_status": "resolved_explicit_binding",
                **binding_resolution,
            },
            "collector_error": f"{type(exc).__name__}:{str(exc)[:300]}",
            "temporal_process": None,
        }
    run_state_counts = [
        int((run.get("summary") or {}).get("unique_state_count") or 0)
        for run in evidence.get("runs", []) or []
        if isinstance(run, Mapping)
    ]
    return {
        **base,
        "collector_invoked": True,
        "dispatch_status": "collected",
        "binding_resolution": binding_resolution,
        "target_resolution_trace": supplied_trace
        or {
            "strategy_id": strategy_id,
            "resolution_status": "resolved_explicit_binding",
            **binding_resolution,
        },
        "unique_state_count": min(run_state_counts) if run_state_counts else 0,
        "temporal_process": evidence,
    }


def interaction_declared_flags(strategy_id: str, structured: Dict[str, Any]) -> Dict[str, bool]:
    blob = f"{strategy_id} {structured.get('trigger','')} {structured.get('scoring_mode','')}".lower()
    if "slider" in blob or "range" in blob or "scrub" in blob:
        return {"slider": True}
    if "drag" in blob or "pan" in blob:
        return {"drag": True}
    if "mousemove" in blob or "pointermove" in blob or "pointer_position" in blob or "move_pointer" in blob:
        return {"mousemove": True}
    if "hover" in blob or "mouseenter" in blob:
        return {"hover": True}
    if "wheel" in blob:
        return {"wheel": True}
    if "text_input" in blob or "text-input" in blob or "fill_declared_input" in blob:
        return {"input": True}
    return {"click": True}


def _stable_unit_id(contract_id: str, kind: str, ordinal: int) -> str:
    prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", str(contract_id)).strip("_") or "contract"
    return f"{prefix}:{kind}:{ordinal}"


def interaction_declared_unit_plan(
    structured: Mapping[str, Any],
    *,
    contract_id: str,
) -> Dict[str, Any]:


    raw_units = structured.get("declared_units")
    source = "declared_units"
    if not isinstance(raw_units, Sequence) or isinstance(raw_units, (str, bytes)) or not raw_units:
        sampling = structured.get("sampling_plan")
        sampling = sampling if isinstance(sampling, Mapping) else {}
        raw_checkpoints = sampling.get("checkpoints") or structured.get("checkpoints") or []
        strategy_id = str(structured.get("strategy_id") or "")
        if ("slider" in strategy_id or "scrub" in strategy_id) and raw_checkpoints:
            raw_units = [
                {
                    "unit_kind": "checkpoint",
                    "label": (
                        value.get("label") or value.get("value") or value.get("id")
                        if isinstance(value, Mapping)
                        else value
                    ),
                    "trigger": structured.get("trigger"),
                }
                for value in raw_checkpoints
            ]
            source = "declared_checkpoints_compat"
        else:
            targets = [
                str(value).strip()
                for value in structured.get("trigger_targets") or []
                if str(value).strip()
            ]
            raw_units = [
                {
                    "unit_kind": "target",
                    "label": target,
                    "trigger": structured.get("trigger"),
                }
                for target in targets
            ]
            source = "declared_targets_compat"

    units: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_units or [], start=1):
        if isinstance(raw, Mapping):
            kind = str(raw.get("unit_kind") or raw.get("kind") or "target")
            label = str(
                raw.get("label")
                or raw.get("target")
                or raw.get("checkpoint")
                or raw.get("step")
                or ""
            ).strip()
            unit_id = str(raw.get("unit_id") or "").strip() or _stable_unit_id(
                contract_id, kind, index
            )
            trigger = raw.get("trigger") or structured.get("trigger")
            channels = raw.get("expected_response_channels") or raw.get("response_channels") or []
        else:
            kind = "target"
            label = str(raw).strip()
            unit_id = _stable_unit_id(contract_id, kind, index)
            trigger = structured.get("trigger")
            channels = []
        if kind not in {"target", "checkpoint", "step"}:
            raise ValueError(f"declared unit {unit_id or index} has unsupported kind: {kind}")
        if not unit_id or not label:
            raise ValueError("declared units require non-empty unit_id and label")
        units.append(
            {
                "unit_id": unit_id,
                "unit_kind": kind,
                "label": label,
                "ordinal": index,
                "trigger": trigger,
                "expected_response_channels": [
                    str(value).strip() for value in channels if str(value).strip()
                ],
                **(
                    {"transient_duration_ms": raw.get("transient_duration_ms")}
                    if isinstance(raw, Mapping) and raw.get("transient_duration_ms") is not None
                    else {}
                ),
                **(
                    {"transient_explanation": raw.get("transient_explanation")}
                    if isinstance(raw, Mapping) and raw.get("transient_explanation") is not None
                    else {}
                ),
            }
        )
    unit_ids = [unit["unit_id"] for unit in units]
    if len(unit_ids) != len(set(unit_ids)):
        raise ValueError("declared unit IDs must be unique")

    quantifier = str(structured.get("unit_quantifier") or ("all" if units else "any"))
    if quantifier not in {"all", "any", "at_least"}:
        raise ValueError("unit_quantifier must be all, any, or at_least")
    default_minimum = len(units) if quantifier == "all" else 1
    minimum = int(structured.get("minimum_successes") or default_minimum)
    if units and (minimum < 1 or minimum > len(units)):
        raise ValueError("minimum_successes is outside the declared unit set")
    if quantifier == "all" and units and minimum != len(units):
        raise ValueError("all quantifier must require every declared unit")
    if quantifier == "any" and minimum != 1:
        raise ValueError("any quantifier must require exactly one unit")
    digest_payload = {
        "unit_quantifier": quantifier,
        "minimum_successes": minimum,
        "declared_units": units,
    }
    return {
        **digest_payload,
        "declared_unit_ids": unit_ids,
        "unit_contract_digest": hashlib.sha256(
            json.dumps(
                digest_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        "source": source,
    }


def interaction_declared_operation_plan(
    structured: Mapping[str, Any],
    *,
    unit_plan: Mapping[str, Any],
) -> Dict[str, Any]:
    sampling = structured.get("sampling_plan")
    sampling = sampling if isinstance(sampling, Mapping) else {}
    raw_operations = sampling.get("operations")
    declared_units = [
        dict(unit) for unit in unit_plan.get("declared_units") or [] if isinstance(unit, Mapping)
    ]
    declared_unit_ids = [str(unit.get("unit_id") or "") for unit in declared_units]
    initial_observation_unit_ids = [
        str(value)
        for value in sampling.get("initial_observation_unit_ids") or []
        if str(value).strip()
    ]
    if any(unit_id not in declared_unit_ids for unit_id in initial_observation_unit_ids):
        raise ValueError("initial observation references an undeclared unit")
    if initial_observation_unit_ids != declared_unit_ids[: len(initial_observation_unit_ids)]:
        raise ValueError("initial observation units must be a leading declared-unit prefix")
    if not isinstance(raw_operations, Sequence) or isinstance(raw_operations, (str, bytes)):
        raise ValueError("direct interaction contract requires an explicit operations list")
    operations: List[Dict[str, Any]] = []
    covered_unit_ids: List[str] = []
    allowed_actions = {"click", "hover", "drag", "mousemove", "wheel", "double_click"}
    for index, raw in enumerate(raw_operations, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"operation {index} must be an object")
        operation_id = str(raw.get("operation_id") or "").strip()
        unit_id = str(raw.get("unit_id") or "").strip()
        unit_label = str(raw.get("unit_label") or "").strip()
        action = str(raw.get("action") or "").strip()
        source_target = str(raw.get("source_target") or "").strip()
        if operation_id != f"operation-{index}":
            raise ValueError("operation IDs must be contiguous and ordered")
        if unit_id not in declared_unit_ids:
            raise ValueError(f"operation {operation_id} references undeclared unit {unit_id!r}")
        if action not in allowed_actions:
            raise ValueError(f"operation {operation_id} has unsupported action {action!r}")
        if not unit_label or not source_target:
            raise ValueError(f"operation {operation_id} requires unit_label and source_target")
        operations.append(
            {
                "operation_id": operation_id,
                "ordinal": index,
                "unit_id": unit_id,
                "unit_label": unit_label,
                "action": action,
                "source_target": source_target,
                **(
                    {"destination_target": str(raw["destination_target"]).strip()}
                    if str(raw.get("destination_target") or "").strip()
                    else {}
                ),
                **(
                    {"checkpoint": str(raw["checkpoint"]).strip()}
                    if str(raw.get("checkpoint") or "").strip()
                    else {}
                ),
            }
        )
        covered_unit_ids.append(unit_id)
    expected_operation_unit_ids = declared_unit_ids[len(initial_observation_unit_ids) :]
    if covered_unit_ids != expected_operation_unit_ids:
        raise ValueError(
            "operation plan must cover every non-initial declared unit exactly once and in contract order"
        )
    declared_count = sampling.get("operation_count")
    if isinstance(declared_count, bool) or not isinstance(declared_count, int):
        raise ValueError("operation_count must be an integer")
    if declared_count != len(operations):
        raise ValueError("operation_count does not match operations")
    if sampling.get("operation_policy") != "exact_declared_operations":
        raise ValueError("operation_policy must be exact_declared_operations")
    raw_lifecycle = sampling.get("lifecycle_operations") or []
    if not isinstance(raw_lifecycle, Sequence) or isinstance(
        raw_lifecycle, (str, bytes)
    ):
        raise ValueError("lifecycle_operations must be an array")
    lifecycle_operations: List[Dict[str, Any]] = []
    for index, raw in enumerate(raw_lifecycle, start=1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"lifecycle operation {index} must be an object")
        unit_id = str(raw.get("unit_id") or "").strip()
        action = str(raw.get("action") or "").strip()
        lifecycle_role = str(raw.get("lifecycle_role") or "").strip()
        if str(raw.get("operation_id") or "") != f"lifecycle-operation-{index}":
            raise ValueError("lifecycle operation IDs must be contiguous and ordered")
        if unit_id not in declared_unit_ids:
            raise ValueError("lifecycle operation references an undeclared unit")
        if action not in allowed_actions or lifecycle_role != "return":
            raise ValueError("unsupported lifecycle operation")
        unit_label = str(raw.get("unit_label") or "").strip()
        source_target = str(raw.get("source_target") or "").strip()
        if not unit_label or not source_target:
            raise ValueError("lifecycle operation requires unit_label and source_target")
        lifecycle_operations.append(
            {
                "operation_id": f"lifecycle-operation-{index}",
                "ordinal": index,
                "unit_id": unit_id,
                "unit_label": unit_label,
                "action": action,
                "source_target": source_target,
                "lifecycle_role": lifecycle_role,
            }
        )
    if sampling.get("lifecycle_operation_count", 0) != len(lifecycle_operations):
        raise ValueError(
            "lifecycle_operation_count does not match lifecycle_operations"
        )
    return {
        "operation_policy": "exact_declared_operations",
        "operation_count": len(operations),
        "operations": operations,
        "lifecycle_operations": lifecycle_operations,
        "initial_observation_unit_ids": initial_observation_unit_ids,
    }


def selection_declared_unit_plan(selection: Mapping[str, Any]) -> Dict[str, Any]:


    contract_id = str(selection.get("selection_id") or selection.get("id") or "").strip()
    if not contract_id:
        raise ValueError("selection requires a stable selection_id")
    bindings = selection.get("bindings")
    action_params = bindings.get("action_params") if isinstance(bindings, Mapping) else None
    structured = selection.get("structured")
    sampling_plan = (
        structured.get("sampling_plan") if isinstance(structured, Mapping) else None
    )
    sources = [
        source
        for source in (
            selection,
            selection.get("bindings"),
            selection.get("contract"),
            structured,
            action_params,
            sampling_plan,
        )
        if isinstance(source, Mapping)
    ]
    structured: Dict[str, Any] = {}
    for field in (
        "unit_quantifier",
        "minimum_successes",
        "declared_units",
        "initial_observation_unit_ids",
    ):
        values = [source[field] for source in sources if field in source]
        if not values:
            continue
        canonical = {json.dumps(value, ensure_ascii=False, sort_keys=True) for value in values}
        if len(canonical) != 1:
            raise ValueError(f"selection {contract_id} has conflicting {field}")
        structured[field] = values[0]
    return interaction_declared_unit_plan(structured, contract_id=contract_id)


def declared_selection_contracts(
    case: Mapping[str, Any],
    *,
    strategy_prefixes: Sequence[str],
) -> Dict[int, List[Dict[str, Any]]]:


    result: Dict[int, List[Dict[str, Any]]] = {}
    for selection in (case.get("selection") or {}).get("selections", []) or []:
        if not isinstance(selection, Mapping):
            continue
        strategy_id = str(selection.get("strategy_id") or "")
        if not any(strategy_id.startswith(prefix) for prefix in strategy_prefixes):
            continue
        page_no = int(selection.get("page") or 0)
        if page_no <= 0:
            raise ValueError(f"dynamic selection has invalid page: {selection.get('selection_id')}")
        result.setdefault(page_no, []).append(
            {
                "selection_id": str(selection.get("selection_id") or selection.get("id") or ""),
                "strategy_id": strategy_id,
                "unit_plan": selection_declared_unit_plan(selection),
            }
        )
    return result


def build_temporal_unit_evidence(
    plan: Mapping[str, Any],
    *,
    episode_id: str,
    outcome: str,
    timeline: Sequence[Mapping[str, Any]],
    checkpoint_frames: Mapping[str, Any],
    evidence_refs: Sequence[str],
    invalid_reasons: Sequence[str] = (),
    target_binding: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:


    if outcome not in {"scoreable", "scoreable_negative", "evaluator_invalid"}:
        raise ValueError(f"unsupported temporal unit evidence outcome: {outcome}")
    units = [dict(row) for row in plan.get("declared_units") or []]
    unit_ids = [str(row.get("unit_id") or "") for row in units]
    events = _normalize_millisecond_events(timeline)
    time_range = (
        [events[0]["t_rel_ms"], events[-1]["t_rel_ms"]]
        if events
        else None
    )
    frames = {
        key: checkpoint_frames.get(key)
        for key in ("before", "mid", "after", "settled")
    }
    attempted = unit_ids if outcome != "evaluator_invalid" else []
    accepted = unit_ids if outcome == "scoreable" else []
    failed = unit_ids if outcome == "scoreable_negative" else []
    missing = unit_ids if outcome == "evaluator_invalid" else []
    per_unit: List[Dict[str, Any]] = []
    per_channel: List[Dict[str, Any]] = []
    binding = dict(target_binding or {})
    for unit in units:
        unit_id = str(unit["unit_id"])
        per_unit.append(
            {
                **unit,
                "evidence_state": outcome,
                "attempted": unit_id in attempted,
                "episode_ids": [episode_id],
                "time_range_ms": time_range,
                "checkpoint_frames": frames,
                "evidence_refs": [str(value) for value in evidence_refs if str(value)],
                "target_binding": binding,
                "semantic_outcome": "judge_required" if outcome == "scoreable" else outcome,
                "evaluator_invalid_reasons": list(invalid_reasons) if outcome == "evaluator_invalid" else [],
            }
        )
        channel_outcome = (
            "available_for_judge"
            if outcome == "scoreable"
            else "not_observed_confirmed"
            if outcome == "scoreable_negative"
            else "unavailable"
        )
        per_channel.append(
            {
                "unit_id": unit_id,
                "channels": [
                    {
                        "channel": str(channel),
                        "outcome": channel_outcome,
                        "appeared": None,
                        "visible": None,
                        "readable": None,
                    }
                    for channel in unit.get("expected_response_channels") or []
                ],
            }
        )
    return {
        "unit_quantifier": str(plan.get("unit_quantifier") or "all"),
        "minimum_successes": int(plan.get("minimum_successes") or 1),
        "declared_unit_ids": unit_ids,
        "attempted_unit_ids": attempted,
        "accepted_unit_ids": accepted,
        "failed_unit_ids": failed,
        "missing_unit_ids": missing,
        "collection_complete": outcome != "evaluator_invalid",
        "evidence_state": outcome,
        "evaluator_invalid_reasons": sorted(set(str(value) for value in invalid_reasons if str(value))),
        "per_unit_evidence": per_unit,
        "per_response_channel_outcomes": per_channel,
    }


def temporal_checkpoint_frames(temporal_video: Mapping[str, Any]) -> Dict[str, Any]:


    keyframes = [
        row
        for row in temporal_video.get("keyframes") or []
        if isinstance(row, Mapping) and row.get("file")
    ]
    if not keyframes:
        return {"before": None, "mid": None, "after": None, "settled": None}
    files = [row.get("file") for row in keyframes]
    return {
        "before": files[0],
        "mid": files[len(files) // 2],
        "after": files[-1],
        "settled": files[-1],
    }


def _timeline_events(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, Mapping):
        value = value.get("events") or []
    return [dict(row) for row in value or [] if isinstance(row, Mapping)]


def auto_process_judge_segment_plan(
    episode: Mapping[str, Any],
    *,
    raw_duration_s: float,
    fps: int,
    activation_runs: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:


    if str(episode.get("strategy_id") or "") != AUTO_STAGED_STRATEGY:
        raise ValueError("auto process compact planning requires auto_staged_sequence")
    page = int(episode.get("page") or 0)
    video = episode.get("temporal_video")
    timeline = episode.get("action_timeline")
    video = video if isinstance(video, Mapping) else {}
    timeline = timeline if isinstance(timeline, Mapping) else {}
    video_origin = str(video.get("origin") or "")
    timeline_origin = str(timeline.get("origin") or "")
    if not video_origin or video_origin != timeline_origin:
        return {
            "disposition": "needs_recollect",
            "reason": "raw_process_timeline_origin_mismatch",
        }
    if video_origin != "target_page_exclusive_composite_v23":
        return {
            "disposition": "needs_recollect",
            "reason": "raw_process_missing_v23_target_page_origin",
        }

    def page_number(value: Any) -> Optional[int]:
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, (int, float)) and int(value) == value:
            return int(value)
        match = re.search(r"(\d+)\s*$", str(value))
        return int(match.group(1)) if match else None

    activation_rows = (
        activation_runs
        if activation_runs is not None
        else episode.get("activation_runs") or []
    )
    verified_primary_activation = False
    for run in activation_rows:
        if not isinstance(run, Mapping) or int(run.get("run_index") or 0) != 0:
            continue
        formal_identity = run.get("formal_origin_page_identity")
        formal_identity = (
            formal_identity if isinstance(formal_identity, Mapping) else {}
        )
        if (
            run.get("evidence_page_verified") is True
            and formal_identity.get("verified") is True
            and isinstance(formal_identity.get("confirmed_performance_ms"), (int, float))
            and isinstance(run.get("formal_origin_browser_timestamp"), (int, float))
            and page_number(
                formal_identity.get("actual_page") or run.get("actual_page")
            )
            == page
        ):
            verified_primary_activation = True
            break

    if not verified_primary_activation:
        return {
            "disposition": "needs_recollect",
            "reason": "verified_target_page_activation_missing",
        }
    target_start_s = 0.0
    boundary_source = "raw_origin_is_exclusive_target_page_composite_v23"
    target_end_raw = video.get("target_page_end_s")
    if (
        video.get("target_page_exit_observed") is True
        and video.get("target_page_exit_source_frame_available") is not True
    ):
        return {
            "disposition": "needs_recollect",
            "reason": "target_page_exit_source_frame_missing",
        }
    if video.get("target_page_exit_observed") is True and not isinstance(
        target_end_raw, (int, float)
    ):
        return {
            "disposition": "needs_recollect",
            "reason": "target_page_exit_source_boundary_missing",
        }
    target_end_s = (
        min(float(raw_duration_s), float(target_end_raw))
        if isinstance(target_end_raw, (int, float))
        else float(raw_duration_s)
    )
    minimum_tail_s = max(0.5, 3.0 / max(1, fps))
    if target_end_s - target_start_s < minimum_tail_s:
        return {
            "disposition": "needs_recollect",
            "reason": "verified_target_page_raw_window_too_short",
            "target_page_start_s": round(target_start_s, 4),
            "raw_duration_s": round(float(raw_duration_s), 4),
        }
    declared_stage_rows = [
        dict(row)
        for row in video.get("declared_stage_keyframes") or []
        if isinstance(row, Mapping)
    ]
    incomplete_stage_rows = [
        row
        for row in declared_stage_rows
        if not row.get("file")
        or row.get("page_identity_matches") is not True
        or not isinstance(row.get("requested_time_s"), (int, float))
        or float(row.get("requested_time_s")) > target_end_s + 1.0 / max(1, fps)
    ]
    if incomplete_stage_rows:
        return {
            "disposition": "needs_recollect",
            "reason": "declared_process_stage_outside_verified_target_page_window",
            "incomplete_unit_ids": [
                str(row.get("unit_id") or "") for row in incomplete_stage_rows
            ],
        }
    contract_id = str(episode.get("contract_id") or episode.get("selection_id") or "auto")
    return {
        "disposition": "repackage",
        "boundary_source": boundary_source,
        "page_identity_verified": True,
        "page_identity_verification_source": (
            "primary_activation_identity_and_browser_timestamp_boundary"
        ),
        "target_page_start_s": round(target_start_s, 4),
        "target_page_end_s": round(target_end_s, 4),
        "segments": [
            {
                "segment_id": f"process:{contract_id}:target-page-continuous",
                "unit_id": None,
                "checkpoint_role": "full_process",
                "start_s": target_start_s,
                "end_s": target_end_s,
            }
        ],
    }


def repackage_auto_process_judge_video(
    episode: Mapping[str, Any],
    *,
    raw_video_path: Path,
    output_path: Path,
) -> Dict[str, Any]:


    if output_path.exists():
        raise FileExistsError(f"immutable repackage output already exists: {output_path}")
    raw = episode.get("temporal_video")
    raw = raw if isinstance(raw, Mapping) else {}
    fps = max(1, int(round(float(raw.get("fps") or VIDEO_FPS))))
    try:
        decoded_size, decoded_frames = _decoded_video_frames(raw_video_path)
    except Exception as exc:
        return {
            "available": False,
            "repackage_disposition": "needs_recollect",
            "reason": f"raw_process_media_decode_failed:{type(exc).__name__}:{str(exc)[:160]}",
        }
    if len(decoded_frames) < 3:
        return {
            "available": False,
            "repackage_disposition": "needs_recollect",
            "reason": "raw_process_media_has_too_few_frames",
        }
    plan = auto_process_judge_segment_plan(
        episode,
        raw_duration_s=len(decoded_frames) / fps,
        fps=fps,
    )
    if plan["disposition"] != "repackage":
        return {
            "available": False,
            "repackage_disposition": plan["disposition"],
            "reason": plan.get("reason"),
            **{
                key: plan[key]
                for key in ("target_page_start_s", "raw_duration_s")
                if key in plan
            },
        }

    from PIL import Image

    frames: List[ScreencastFrame] = []
    for index, payload in enumerate(decoded_frames):
        image = Image.frombytes("RGB", decoded_size, payload)
        encoded = BytesIO()
        image.save(encoded, format="JPEG", quality=95, subsampling=0)
        frames.append(
            ScreencastFrame(
                received_at=index / fps,
                jpeg=encoded.getvalue(),
                browser_timestamp=None,
            )
        )
    compact = encode_mp4_segments(
        frames,
        output_path,
        origin=0.0,
        segments=plan["segments"],
        fps=fps,
    )
    if compact.get("available") is not True:
        compact.setdefault("repackage_disposition", "repackage_failed")
        return compact
    compact.update(
        {
            "file": output_path.name,
            "compact_policy": "contiguous_early_process_window_v2",
            "process_window_policy": "verified_target_page_after_activation_v1",
            "repackage_disposition": "repackage",
            "target_page_start_s": plan["target_page_start_s"],
            "target_page_end_s": plan["target_page_end_s"],
            "target_page_boundary_source": plan["boundary_source"],
            "expected_page": int(episode.get("page") or 0),
            "segment_page_identity_verified": bool(
                plan.get("page_identity_verified") is True
            ),
            "page_identity_classification": (
                "verified_target_page_window"
                if plan.get("page_identity_verified") is True
                else "target_page_window_identity_unverified"
            ),
            "evidence_valid": bool(plan.get("page_identity_verified") is True),
        }
    )
    return compact


def _episode_formal_state_page_identity(
    episode: Mapping[str, Any],
    *,
    expected_page: int,
    total_pages: int,
    fallback_before_identity: Optional[Mapping[str, Any]] = None,
    fallback_after_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:


    events = _timeline_events(episode.get("action_timeline"))
    evidence = episode.get("evidence")
    evidence = evidence if isinstance(evidence, Mapping) else {}
    samples = [
        row
        for field in ("input_samples", "position_samples")
        for row in episode.get(field) or []
        if isinstance(row, Mapping)
    ]

    def timeline_slide(phases: set[str], *, reverse: bool = False) -> Dict[str, Any]:
        rows = reversed(events) if reverse else events
        for event in rows:
            if str(event.get("phase") or "") not in phases:
                continue
            active = event.get("active_slide") or event.get("activeSlide")
            if isinstance(active, Mapping) and any(
                active.get(field) is not None for field in ("data_slide", "id", "index")
            ):
                return dict(active)
        return {}

    def sample_slide(
        fields: Sequence[str],
        *,
        position: str,
    ) -> Dict[str, Any]:
        if not samples:
            return {}
        sample = (
            samples[0]
            if position == "first"
            else samples[-1]
            if position == "last"
            else samples[len(samples) // 2]
        )
        for field in fields:
            active = sample.get(field)
            if isinstance(active, Mapping) and any(
                active.get(key) is not None for key in ("data_slide", "id", "index")
            ):
                return dict(active)
        return {}

    before_slide = timeline_slide(
        {"target_resolution", "baseline", "action_start", "pointerdown"}
    ) or dict(evidence.get("before_active_slide") or {}) or sample_slide(
        ("before_active_slide", "active_slide", "after_active_slide"),
        position="first",
    )
    mid_slide = timeline_slide(
        {"checkpoint_during_drag", "feedback_observation", "post_release"},
        reverse=True,
    ) or sample_slide(
        ("after_active_slide", "active_slide", "before_active_slide"),
        position="middle",
    ) or dict(evidence.get("after_active_slide") or before_slide)
    after_slide = timeline_slide(
        {
            "page_identity",
            "runtime",
            "settled_state",
            "slidechange",
            "post_release",
            "feedback_observation",
            "action_end",
        },
        reverse=True,
    ) or dict(evidence.get("after_active_slide") or {}) or sample_slide(
        ("after_active_slide", "active_slide", "before_active_slide"),
        position="last",
    ) or dict(mid_slide)

    def identity(active_slide: Mapping[str, Any], indicator: Any) -> Dict[str, Any]:
        return formal_media_page_identity(
            expected_page=expected_page,
            state={"activeSlide": dict(active_slide), "ind": indicator},
            total_pages=total_pages,
        )

    def has_observed_page(value: Mapping[str, Any]) -> bool:
        return bool(value.get("observed_page_candidates"))

    before_identity = identity(before_slide, evidence.get("before_ind"))
    after_identity = identity(after_slide, evidence.get("after_ind"))
    if not has_observed_page(before_identity) and isinstance(
        fallback_before_identity, Mapping
    ):
        before_identity = dict(fallback_before_identity)
    if not has_observed_page(after_identity) and isinstance(
        fallback_after_identity, Mapping
    ):
        after_identity = dict(fallback_after_identity)
    mid_identity = identity(mid_slide, evidence.get("after_ind"))
    if not has_observed_page(mid_identity):
        if before_identity.get("matches") is True and after_identity.get("matches") is True:
            mid_identity = dict(before_identity)
        elif isinstance(fallback_before_identity, Mapping):
            mid_identity = dict(fallback_before_identity)

    return {
        "before": before_identity,
        "mid": mid_identity,
        "after": after_identity,
        "settled": dict(after_identity),
    }


def _normalize_millisecond_events(
    events: Iterable[Mapping[str, Any]],
    *,
    unit_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for raw in events:
        event = dict(raw)
        milliseconds = event.get("t_rel_ms")
        if not isinstance(milliseconds, (int, float)) or isinstance(milliseconds, bool):
            milliseconds = round(float(event.get("t_rel_s") or 0.0) * 1000.0, 3)
        event["t_rel_ms"] = round(float(milliseconds), 3)
        event["t_rel_s"] = round(float(milliseconds) / 1000.0, 4)
        if unit_id and not event.get("unit_id"):
            event["unit_id"] = unit_id
        normalized.append(event)
    return sorted(normalized, key=lambda row: float(row["t_rel_ms"]))


def compact_interaction_segment_plan(
    *,
    declared_units: Sequence[Mapping[str, Any]],
    operation_plan: Optional[Mapping[str, Any]],
    state_evidence_plan: Optional[Mapping[str, Any]],
    declared_states: Sequence[Any],
    normalized_events: Sequence[Mapping[str, Any]],
    episodes: Sequence[Mapping[str, Any]],
    unit_rows_by_id: Mapping[str, Mapping[str, Any]],
    raw_duration_s: float,
) -> Dict[str, Any]:


    units = [dict(unit) for unit in declared_units if isinstance(unit, Mapping)]
    unit_ids = [str(unit.get("unit_id") or "") for unit in units if unit.get("unit_id")]
    unit_labels = {
        str(unit.get("unit_id") or ""): str(unit.get("label") or "")
        for unit in units
        if unit.get("unit_id")
    }
    raw_operations = []
    if isinstance(operation_plan, Mapping):
        raw_operations = [
            dict(operation)
            for key in ("operations", "lifecycle_operations")
            for operation in operation_plan.get(key) or []
            if isinstance(operation, Mapping)
        ]
    declared_operation_ids = [
        str(operation.get("operation_id") or "")
        for operation in raw_operations
        if operation.get("operation_id")
    ]
    operation_units = {
        str(operation.get("operation_id") or ""): str(operation.get("unit_id") or "")
        for operation in raw_operations
        if operation.get("operation_id") and operation.get("unit_id")
    }
    episode_units = {
        str(episode_id): unit_id
        for unit_id, row in unit_rows_by_id.items()
        for episode_id in row.get("episode_ids") or []
        if str(episode_id)
    }

    events_by_unit: Dict[str, List[Dict[str, Any]]] = {}
    events_by_operation: Dict[str, List[Dict[str, Any]]] = {}
    events_by_episode: Dict[str, List[Dict[str, Any]]] = {}
    for raw in normalized_events:
        event = dict(raw)
        unit_id = str(event.get("unit_id") or "")
        operation_id = str(event.get("operation_id") or "")
        if unit_id:
            events_by_unit.setdefault(unit_id, []).append(event)
        if operation_id:
            events_by_operation.setdefault(operation_id, []).append(event)
    for episode in episodes:
        if not isinstance(episode, Mapping):
            continue
        operation_id = str(episode.get("operation_id") or "")
        unit_id = str(
            episode.get("declared_unit_id")
            or episode.get("unit_id")
            or operation_units.get(operation_id)
            or episode_units.get(str(episode.get("name") or ""))
            or ""
        )
        episode_events = _normalize_millisecond_events(
            _timeline_events(episode.get("action_timeline")),
            unit_id=unit_id or None,
        )
        for event in episode_events:
            if operation_id and not event.get("operation_id"):
                event["operation_id"] = operation_id
        if unit_id and episode_events:
            events_by_unit[unit_id] = episode_events
        if operation_id and episode_events:
            events_by_operation[operation_id] = episode_events
        episode_id = str(episode.get("name") or "")
        if episode_id and episode_events:
            events_by_episode[episode_id] = episode_events

    operations = list(raw_operations)
    if not operations:
        represented_episode_units: set[str] = set()
        for episode in episodes:
            if not isinstance(episode, Mapping):
                continue
            episode_id = str(episode.get("name") or "")
            unit_id = str(
                episode.get("declared_unit_id")
                or episode.get("unit_id")
                or episode_units.get(episode_id)
                or ""
            )
            episode_events = events_by_episode.get(episode_id) or []
            if unit_id not in unit_ids or not any(
                str(event.get("phase") or "") in {"action_start", "pointerdown"}
                for event in episode_events
            ):
                continue
            operations.append(
                {
                    "operation_id": None,
                    "episode_id": episode_id,
                    "unit_id": unit_id,
                    "action": str(
                        episode.get("action")
                        or next(
                            (
                                event.get("action")
                                for event in episode_events
                                if event.get("phase") == "action_start"
                                and event.get("action")
                            ),
                            "",
                        )
                    ),
                }
            )
            represented_episode_units.add(unit_id)
        operations.extend(
            {
                "operation_id": None,
                "unit_id": unit_id,
                "action": str(unit.get("trigger") or ""),
            }
            for unit_id, unit in zip(unit_ids, units)
            if unit_id not in represented_episode_units
        )

    state_rows = [
        dict(row)
        for row in (state_evidence_plan or {}).get("states") or []
        if isinstance(row, Mapping) and row.get("required", True) is not False
    ]
    if not state_rows:
        labels = [str(value) for value in declared_states if str(value).strip()]
        label_units = {
            label.casefold(): unit_id for unit_id, label in unit_labels.items() if label
        }
        for index, label in enumerate(labels, start=1):
            state_rows.append(
                {
                    "state_id": f"declared-state-{index}",
                    "role": "after",
                    "unit_id": label_units.get(label.casefold())
                    or (unit_ids[index - 1] if len(labels) == len(unit_ids) else None),
                    "label": label,
                }
            )
    declared_state_ids = [
        str(row.get("state_id") or "") for row in state_rows if row.get("state_id")
    ]
    state_rows_by_unit: Dict[str, List[Dict[str, Any]]] = {}
    global_state_rows: List[Dict[str, Any]] = []
    for row in state_rows:
        unit_id = str(row.get("unit_id") or "")
        if unit_id:
            state_rows_by_unit.setdefault(unit_id, []).append(row)
        else:
            global_state_rows.append(row)

    segments: List[Dict[str, Any]] = []

    def times(events: Sequence[Mapping[str, Any]], phases: set[str]) -> List[float]:
        return sorted(
            float(event.get("t_rel_ms") or 0.0) / 1000.0
            for event in events
            if str(event.get("phase") or "") in phases
        )

    def state_ids_for(unit_id: str, phase: str, *, first: bool, last: bool) -> List[str]:
        phase_roles = {
            "before": {"baseline", "before"},
            "action": {"mid", "during"},
            "after": {"after", "stage", "observed"},
            "settled": {"settled", "return", "terminal"},
        }
        selected = [
            str(row.get("state_id") or "")
            for row in state_rows_by_unit.get(unit_id, [])
            if str(row.get("role") or "") in phase_roles[phase]
            and row.get("state_id")
        ]
        if first and phase == "before":
            selected.extend(
                str(row.get("state_id") or "")
                for row in global_state_rows
                if str(row.get("role") or "") in {"baseline", "before"}
                and row.get("state_id")
            )
        if last and phase == "settled":
            selected.extend(
                str(row.get("state_id") or "")
                for row in global_state_rows
                if str(row.get("role") or "") not in {"baseline", "before"}
                and row.get("state_id")
            )
        return list(dict.fromkeys(selected))

    def append_window(
        *,
        operation: Mapping[str, Any],
        phase: str,
        start: float,
        end: float,
        operation_index: int,
        diagnostic_role: Optional[str] = None,
        sample_role: Optional[str] = None,
    ) -> None:
        unit_id = str(operation.get("unit_id") or "")
        operation_id = str(operation.get("operation_id") or "")
        episode_id = str(operation.get("episode_id") or "")
        segments.append(
            {
                "segment_id": (
                    f"{operation_id}:{phase}{':' + sample_role if sample_role else ''}"
                    if operation_id
                    else (
                        f"segment:{unit_id}{':' + episode_id if episode_id else ''}:{phase}"
                        f"{':' + sample_role if sample_role else ''}"
                    )
                ),
                "unit_id": unit_id,
                "atom_id": unit_id,
                "unit_label": unit_labels.get(unit_id, ""),
                "operation_id": operation_id or None,
                **({"episode_id": episode_id} if episode_id else {}),
                "declared_action": str(operation.get("action") or ""),
                "operation_identity": (unit_rows_by_id.get(unit_id) or {}).get(
                    "operation_identity"
                ),
                "checkpoint_role": phase,
                **({"action_sample_role": sample_role} if sample_role else {}),
                "state_ids": state_ids_for(
                    unit_id,
                    phase,
                    first=operation_index == 0,
                    last=operation_index == len(operations) - 1,
                ),
                "start_s": max(0.0, min(raw_duration_s, start)),
                "end_s": max(0.0, min(raw_duration_s, end)),
                **({"diagnostic_role": diagnostic_role} if diagnostic_role else {}),
            }
        )

    represented_units: set[str] = set()
    for operation_index, operation in enumerate(operations):
        unit_id = str(operation.get("unit_id") or "")
        operation_id = str(operation.get("operation_id") or "")
        episode_id = str(operation.get("episode_id") or "")
        unit_events = (
            events_by_operation.get(operation_id)
            or events_by_episode.get(episode_id)
            or events_by_unit.get(unit_id)
            or []
        )
        action_starts = times(unit_events, {"action_start", "pointerdown"})
        action_ends = times(unit_events, {"action_end", "pointerup"})
        row = unit_rows_by_id.get(unit_id) or {}
        terminal_status = str(row.get("terminal_status") or "")
        if not action_starts:
            if row.get("evidence_state") != "scoreable_negative":
                continue
            raw_range = row.get("time_range_ms") or []
            anchor = (
                float(raw_range[-1]) / 1000.0
                if raw_range and isinstance(raw_range[-1], (int, float))
                else 0.0
            )
            for phase in ("before", "action", "after", "settled"):
                append_window(
                    operation=operation,
                    phase=phase,
                    start=anchor - 0.12,
                    end=anchor + 0.12,
                    operation_index=operation_index,
                    diagnostic_role=terminal_status or "declared_action_not_reached",
                )
            represented_units.add(unit_id)
            continue

        action_start = min(action_starts)
        action_end = next(
            (value for value in action_ends if value >= action_start),
            action_start,
        )
        baselines = [
            value
            for value in times(unit_events, {"baseline", "target_resolution"})
            if value <= action_start
        ]
        afters = [
            value
            for value in times(
                unit_events,
                {"feedback_observation", "post_release"},
            )
            if value >= action_end
        ]
        settled = [
            value
            for value in times(unit_events, {"settled_state", "page_identity", "runtime"})
            if value >= action_end
        ]
        before_anchor = max(baselines or [action_start])
        after_anchor = min(afters or [action_end])
        settled_anchor = min(settled or [after_anchor])
        append_window(
            operation=operation,
            phase="before",
            start=before_anchor - 0.06,
            end=before_anchor + 0.06,
            operation_index=operation_index,
        )
        if action_end - action_start <= 0.9:
            append_window(
                operation=operation,
                phase="action",
                start=action_start - 0.06,
                end=action_end + 0.06,
                operation_index=operation_index,
            )
        else:


            action_mid = (action_start + action_end) / 2.0
            for sample_role, anchor in (
                ("start", action_start),
                ("mid", action_mid),
                ("end", action_end),
            ):
                append_window(
                    operation=operation,
                    phase="action",
                    start=anchor - 0.08,
                    end=anchor + 0.08,
                    operation_index=operation_index,
                    sample_role=sample_role,
                )
        append_window(
            operation=operation,
            phase="after",
            start=after_anchor - 0.06,
            end=after_anchor + 0.18,
            operation_index=operation_index,
        )
        settled_state_ids = state_ids_for(
            unit_id,
            "settled",
            first=operation_index == 0,
            last=operation_index == len(operations) - 1,
        )
        if settled_state_ids or operation_index == len(operations) - 1:
            append_window(
                operation=operation,
                phase="settled",
                start=settled_anchor - 0.06,
                end=settled_anchor + 0.06,
                operation_index=operation_index,
            )
        represented_units.add(unit_id)

    initial_ids = {
        str(value)
        for value in (operation_plan or {}).get("initial_observation_unit_ids") or []
        if str(value)
    }
    for unit_id in unit_ids:
        if unit_id in represented_units:
            continue
        row = unit_rows_by_id.get(unit_id) or {}
        raw_range = row.get("time_range_ms") or []
        if unit_id not in initial_ids and row.get("evidence_state") != "scoreable_negative":
            continue
        start_anchor = (
            float(raw_range[0]) / 1000.0
            if raw_range and isinstance(raw_range[0], (int, float))
            else 0.0
        )
        end_anchor = (
            float(raw_range[-1]) / 1000.0
            if raw_range and isinstance(raw_range[-1], (int, float))
            else start_anchor
        )
        observation = {"operation_id": None, "unit_id": unit_id, "action": "observe"}
        append_window(
            operation=observation,
            phase="before",
            start=start_anchor - 0.12,
            end=start_anchor + 0.12,
            operation_index=0,
        )
        append_window(
            operation=observation,
            phase="settled",
            start=end_anchor - 0.12,
            end=end_anchor + 0.12,
            operation_index=max(0, len(operations) - 1),
            diagnostic_role=str(row.get("terminal_status") or "") or None,
        )

    return {
        "segments": segments,
        "declared_unit_ids": unit_ids,
        "declared_operation_ids": declared_operation_ids,
        "declared_state_ids": declared_state_ids,
    }


def _state_matches_expected_page(
    state: Mapping[str, Any],
    *,
    expected_page: int,
    total_pages: int,
) -> bool:


    active = state.get("activeSlide")
    if isinstance(active, Mapping):
        direct_candidates: set[int] = set()
        try:
            direct_candidates.add(int(active.get("data_slide")))
        except (TypeError, ValueError):
            pass
        active_id = str(active.get("id") or "")
        id_match = re.search(r"(?:^|[-_])(?:s|slide|page)?(\d+)$", active_id, re.IGNORECASE)
        if id_match:
            direct_candidates.add(int(id_match.group(1)))
        if direct_candidates:
            return expected_page in direct_candidates
        if active.get("identity_reliable"):
            try:
                return int(active.get("index")) == expected_page
            except (TypeError, ValueError):
                pass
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
            if total == int(total_pages) and current != int(expected_page):
                return False
    return True


def _page_identity_explicitly_conflicts(identity: Mapping[str, Any]) -> bool:


    candidates = {
        int(value)
        for value in identity.get("observed_page_candidates") or []
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if not candidates:
        return False
    try:
        expected = int(identity.get("expected_page"))
    except (TypeError, ValueError):
        return True
    return candidates != {expected}


def _outcome_initial_state_observed(outcome: Mapping[str, Any]) -> bool:


    if "initial_state_observed" in outcome:
        return bool(outcome.get("initial_state_observed"))
    if "state_already_active_before_action" in outcome:
        return bool(outcome.get("state_already_active_before_action"))
    if (
        "clicked_from_non_active_state" in outcome
        and outcome.get("located") is not False
        and str(outcome.get("action") or "") in {"click", "double_click"}
    ):
        return not bool(outcome.get("clicked_from_non_active_state"))
    return False


def _unit_requires_replay_action(
    unit: Mapping[str, Any],
    trace: Mapping[str, Any],
    outcome: Mapping[str, Any],
) -> bool:
    blob = " ".join(
        str(value or "")
        for value in (
            trace.get("strategy_id"),
            unit.get("trigger"),
            unit.get("label"),
            outcome.get("lifecycle_role"),
            outcome.get("terminal_status"),
        )
    )
    return bool(re.search(r"replay|reset|restart|again|重播|重来|重置|复位", blob, re.I))


def normalize_interaction_episode_protocol(
    trace: Dict[str, Any],
    *,
    page: int,
    page_verified: bool,
    actor_start_ms: float,
    actor_end_ms: float,
    temporal_video: Mapping[str, Any],
) -> None:


    outcomes = [
        row for row in trace.get("per_declared_target_outcomes") or [] if isinstance(row, dict)
    ]
    episodes = [row for row in trace.get("episodes") or [] if isinstance(row, dict)]
    keyframes = sorted(
        [row for row in temporal_video.get("keyframes") or [] if isinstance(row, Mapping)],
        key=lambda row: float(row.get("requested_time_s") or 0.0),
    )
    fallback_shots = {
        "before": (keyframes[0].get("file") if keyframes else None),
        "mid": (keyframes[len(keyframes) // 2].get("file") if keyframes else None),
        "after": (keyframes[-1].get("file") if keyframes else None),
        "settled": (keyframes[-1].get("file") if keyframes else None),
    }

    hover_motion = trace.get("hover_motion")
    if isinstance(hover_motion, Mapping) and not episodes:
        targets_by_id = {
            str(row.get("target_id") or ""): row
            for row in hover_motion.get("targets") or []
            if isinstance(row, Mapping) and str(row.get("target_id") or "")
        }
        for index, outcome in enumerate(outcomes, start=1):
            target_id = str(outcome.get("target") or "")
            target = targets_by_id.get(target_id) or {}
            runs = [
                row
                for row in target.get("hover_runs") or []
                if isinstance(row, Mapping)
            ]
            ambient = target.get("ambient_baseline_run") or {}
            event_rows: List[Dict[str, Any]] = []
            ambient_samples = [
                row for row in ambient.get("samples") or [] if isinstance(row, Mapping)
            ]
            baseline_ms = next(
                (
                    float(row["trace_relative_time_ms"])
                    for row in ambient_samples
                    if row.get("trace_relative_time_ms") is not None
                ),
                actor_start_ms,
            )
            event_rows.extend(
                [
                    {
                        "phase": "target_resolution",
                        "t_rel_ms": baseline_ms,
                        "target": target_id,
                        "confidence": outcome.get("target_binding_confidence"),
                        "checkpoint_role": "before",
                    },
                    {
                        "phase": "baseline",
                        "t_rel_ms": baseline_ms,
                        "target": target_id,
                        "checkpoint_role": "before",
                    },
                ]
            )
            for run_index, run in enumerate(runs):
                action = run.get("action") or {}
                samples = [
                    row for row in run.get("samples") or [] if isinstance(row, Mapping)
                ]
                sample_times = {
                    str(row.get("phase") or ""): float(row["trace_relative_time_ms"])
                    for row in samples
                    if row.get("trace_relative_time_ms") is not None
                }
                start_ms = float(
                    action.get("hover_attempted_trace_relative_time_ms")
                    or sample_times.get("before")
                    or baseline_ms
                )
                trusted_ms = float(
                    action.get("hover_completed_trace_relative_time_ms") or start_ms
                )
                feedback_ms = float(
                    sample_times.get("settled")
                    or sample_times.get("mid")
                    or trusted_ms
                )
                end_ms = float(
                    action.get("leave_completed_trace_relative_time_ms")
                    or sample_times.get("leave")
                    or feedback_ms
                )
                event_rows.append(
                    {
                        "phase": "action_start",
                        "t_rel_ms": start_ms,
                        "action": "hover",
                        "target": target_id,
                        "run_index": run_index,
                        "checkpoint_role": "mid",
                    }
                )
                if outcome.get("action_delivery_verified") is True:
                    event_rows.append(
                        {
                            "phase": "trusted_event",
                            "t_rel_ms": trusted_ms,
                            "event_type": "playwright_locator_hover",
                            "target": target_id,
                            "run_index": run_index,
                        }
                    )
                event_rows.extend(
                    [
                        {
                            "phase": "feedback_observation",
                            "t_rel_ms": feedback_ms,
                            "target": target_id,
                            "run_index": run_index,
                            "accepted_response": bool(outcome.get("accepted_response")),
                        },
                        {
                            "phase": "action_end",
                            "t_rel_ms": end_ms,
                            "action": "hover_leave",
                            "target": target_id,
                            "run_index": run_index,
                            "checkpoint_role": "after",
                        },
                    ]
                )
            all_samples = [
                row
                for run in runs
                for row in run.get("samples") or []
                if isinstance(row, Mapping)
            ]
            final_ms = max(
                [
                    float(row["trace_relative_time_ms"])
                    for row in all_samples
                    if row.get("trace_relative_time_ms") is not None
                ]
                or [actor_end_ms]
            )
            event_rows.extend(
                [
                    {
                        "phase": "settled_state",
                        "t_rel_ms": final_ms,
                        "target": target_id,
                        "checkpoint_role": "settled",
                    },
                    {
                        "phase": "page_identity",
                        "t_rel_ms": final_ms,
                        "expected_page": page,
                        "matches": page_verified,
                    },
                    {
                        "phase": "runtime",
                        "t_rel_ms": final_ms,
                        "runtime_valid": bool(outcome.get("runtime_valid")),
                    },
                ]
            )
            first_run_samples = [
                row for row in (runs[0].get("samples") if runs else []) or [] if isinstance(row, Mapping)
            ]
            samples_by_phase = {
                str(row.get("phase") or ""): row for row in first_run_samples
            }

            def artifact(phase: str) -> Any:
                return ((samples_by_phase.get(phase) or {}).get("response_roi") or {}).get(
                    "artifact_path"
                )

            binding = target.get("binding") or {}
            target_snapshot = {
                "semantic_root_key": str(
                    binding.get("target_selector") or target_id
                ),
                "bbox": list(
                    ((first_run_samples[0].get("response_roi") if first_run_samples else {}) or {}).get(
                        "bbox"
                    )
                    or []
                ),
            }
            episode_name = f"hover-motion-{index}-{target_id}"
            episodes.append(
                {
                    "name": episode_name,
                    "action": "hover",
                    "origin": "query_owned_hover_motion",
                    "target": target_snapshot,
                    "physical_pointer_action": outcome.get("action_delivery_verified") is True,
                    "action_delivery_verified": outcome.get("action_delivery_verified") is True,
                    "runtime_valid": bool(outcome.get("runtime_valid")),
                    "accepted_response": bool(outcome.get("accepted_response")),
                    "action_timeline": {
                        "origin": "interaction_episode_start",
                        "clock": TIMELINE_CLOCK,
                        "events": _normalize_millisecond_events(event_rows),
                    },
                    "shots": {
                        "before": artifact("before") or fallback_shots["before"],
                        "mid": artifact("mid") or artifact("enter") or fallback_shots["mid"],
                        "after": artifact("leave") or fallback_shots["after"],
                        "settled": artifact("settled") or fallback_shots["settled"],
                    },
                }
            )
            outcome["episode"] = episode_name
            outcome["target_snapshot"] = target_snapshot

    span_start = max(0.0, float(actor_start_ms))
    span_end = max(span_start, float(actor_end_ms))
    span = max(1.0, span_end - span_start)
    for episode_index, episode in enumerate(episodes):
        outcome = next(
            (
                row
                for row in outcomes
                if str(row.get("episode") or "") == str(episode.get("name") or "")
            ),
            outcomes[episode_index] if len(episodes) == len(outcomes) else None,
        )
        samples = [
            row for row in episode.get("input_samples") or [] if isinstance(row, Mapping)
        ]
        position_samples = [
            row for row in episode.get("position_samples") or [] if isinstance(row, Mapping)
        ]
        shots = dict(episode.get("shots") or {})
        if samples:
            shots.setdefault("before", (samples[0].get("shots") or {}).get("before"))
            shots.setdefault("mid", (samples[len(samples) // 2].get("shots") or {}).get("after"))
            shots.setdefault("after", (samples[-1].get("shots") or {}).get("after"))
        if position_samples:
            shots.setdefault("mid", (position_samples[len(position_samples) // 2].get("shots") or {}).get("mid"))
            shots.setdefault("after", (position_samples[-1].get("shots") or {}).get("after"))
            shots.setdefault("settled", (episode.get("repeatability") or {}).get("shot"))
        shots["before"] = shots.get("before") or fallback_shots["before"]
        shots["mid"] = shots.get("mid") or shots["before"] or fallback_shots["mid"]
        shots["after"] = shots.get("after") or fallback_shots["after"]
        shots["settled"] = shots.get("settled") or shots["after"] or fallback_shots["settled"]
        episode["shots"] = shots

        existing = _timeline_events(episode.get("action_timeline"))
        if existing:
            normalized_existing = _normalize_millisecond_events(existing)
            if (
                str(trace.get("strategy_id") or "") == "process.manual_step_sequence"
                and not any(row.get("phase") == "checkpoint" for row in normalized_existing)
            ):
                feedback = next(
                    (
                        row
                        for row in reversed(normalized_existing)
                        if row.get("phase") in {"feedback_observation", "action_end"}
                    ),
                    None,
                )
                if feedback is not None:
                    checkpoint = {
                        "phase": "checkpoint",
                        "t_rel_ms": float(feedback["t_rel_ms"]),
                        "t_rel_s": round(float(feedback["t_rel_ms"]) / 1000.0, 4),
                        "accepted": bool(
                            episode.get("accepted_response")
                            or outcome
                            and outcome.get("accepted_response")
                        ),
                        "changed": bool(
                            episode.get("accepted_response")
                            or outcome
                            and outcome.get("accepted_response")
                        ),
                    }
                    unit_id = next(
                        (
                            str(row.get("unit_id") or "")
                            for row in normalized_existing
                            if str(row.get("unit_id") or "")
                        ),
                        "",
                    )
                    if unit_id:
                        checkpoint["unit_id"] = unit_id
                    normalized_existing.append(checkpoint)
            episode["action_timeline"] = {
                "origin": "interaction_episode_start",
                "clock": TIMELINE_CLOCK,
                "events": _normalize_millisecond_events(normalized_existing),
            }
            continue
        delivered = bool(
            episode.get("action_delivery_verified")
            or episode.get("physical_pointer_action")
            or outcome
            and outcome.get("action_delivery_verified")
        )
        accepted = bool(episode.get("accepted_response") or outcome and outcome.get("accepted_response"))
        runtime_valid = bool(
            episode.get("runtime_valid") is not False
            and (outcome is None or outcome.get("runtime_valid") is not False)
        )
        start_ms = span_start + span * 0.1
        mid_ms = span_start + span * 0.5
        end_ms = span_start + span * 0.8
        action = str(episode.get("action") or (outcome or {}).get("action") or "interaction")
        target_label = str((outcome or {}).get("target") or episode.get("declared_target") or "")
        events = [
            {
                "phase": "target_resolution",
                "t_rel_ms": span_start,
                "target": target_label,
                "confidence": (outcome or {}).get("target_binding_confidence"),
                "checkpoint_role": "before",
            },
            {
                "phase": "baseline",
                "t_rel_ms": span_start,
                "target": target_label,
                "checkpoint_role": "before",
            },
            {
                "phase": "action_start",
                "t_rel_ms": start_ms,
                "action": action,
                "target": target_label,
                "checkpoint_role": "mid",
            },
        ]
        if delivered:
            events.append(
                {
                    "phase": "trusted_event",
                    "t_rel_ms": mid_ms,
                    "event_type": f"playwright_{action}",
                    "target": target_label,
                }
            )
        events.extend(
            [
                {
                    "phase": "action_end",
                    "t_rel_ms": end_ms,
                    "action": action,
                    "target": target_label,
                    "checkpoint_role": "after",
                },
                {
                    "phase": "feedback_observation",
                    "t_rel_ms": span_end,
                    "target": target_label,
                    "accepted_response": accepted,
                },
                {
                    "phase": "settled_state",
                    "t_rel_ms": span_end,
                    "target": target_label,
                    "checkpoint_role": "settled",
                },
                {
                    "phase": "page_identity",
                    "t_rel_ms": span_end,
                    "expected_page": page,
                    "matches": page_verified,
                },
                {
                    "phase": "runtime",
                    "t_rel_ms": span_end,
                    "runtime_valid": runtime_valid,
                },
            ]
        )
        episode["action_timeline"] = {
            "origin": "interaction_episode_start",
            "clock": TIMELINE_CLOCK,
            "timing_source": "playwright_actor_call_boundary",
            "events": _normalize_millisecond_events(events),
        }
        if outcome is not None and not outcome.get("episode"):
            outcome["episode"] = episode.get("name")

    trace["episodes"] = episodes
    trace["per_declared_target_outcomes"] = outcomes


def factorize_shared_coordinate_interaction(
    trace: Dict[str, Any],
    unit_plan: Mapping[str, Any],
    *,
    operation_plan: Optional[Mapping[str, Any]],
    actor_start_ms: float,
    actor_end_ms: float,
) -> bool:


    if str(trace.get("strategy_id") or "") != "interaction.pointer_position_field":
        return False
    units = [
        dict(unit)
        for unit in unit_plan.get("declared_units") or []
        if isinstance(unit, Mapping)
    ]
    episodes = [
        episode
        for episode in trace.get("episodes") or []
        if isinstance(episode, Mapping)
    ]
    if len(units) <= 1 or len(episodes) != 1:
        return False
    source_episode = dict(episodes[0])
    samples = [
        dict(sample)
        for sample in source_episode.get("position_samples") or []
        if isinstance(sample, Mapping)
    ]
    target = dict(source_episode.get("target") or {})
    if str(target.get("tag") or "").lower() not in {"canvas", "svg"} or not samples:
        return False

    planned_operations = {
        str(row.get("unit_id") or ""): dict(row)
        for row in (operation_plan or {}).get("operations") or []
        if isinstance(row, Mapping) and str(row.get("unit_id") or "")
    }
    source_shots = dict(source_episode.get("shots") or {})
    source_evidence = dict(source_episode.get("evidence") or {})
    delivery_verified = bool(source_episode.get("action_delivery_verified"))
    minimum_delta = float(source_evidence.get("minimum_position_delta") or 0.0)
    span_start = max(0.0, float(actor_start_ms))
    span_end = max(span_start + 1.0, float(actor_end_ms))
    slot_width = (span_end - span_start) / max(1, len(samples))
    factorized_episodes: List[Dict[str, Any]] = []
    factorized_outcomes: List[Dict[str, Any]] = []

    for index, unit in enumerate(units):
        unit_id = str(unit.get("unit_id") or "")
        label = str(unit.get("label") or "")
        operation = planned_operations.get(unit_id) or {}
        operation_id = str(operation.get("operation_id") or f"coordinate-operation-{index + 1}")
        if index >= len(samples):
            factorized_outcomes.append(
                {
                    "unit_id": unit_id,
                    "target": label,
                    "action": "mousemove",
                    "operation_id": operation_id,
                    "runtime_valid": True,
                    "accepted_response": False,
                    "action_delivery_verified": False,
                    "target_binding_confidence": "high",
                    "terminal_status": "coordinate_operation_missing",
                    "target_snapshot": target,
                }
            )
            continue

        sample = samples[index]
        coordinate = [int(value) for value in sample.get("coordinate") or []]
        coordinate_key = ",".join(str(value) for value in coordinate)
        checkpoint_identity = f"{unit_id}@{coordinate_key}"
        start_ms = span_start + slot_width * index
        end_ms = span_start + slot_width * (index + 1)
        mid_ms = start_ms + (end_ms - start_ms) * 0.5
        sample_shots = dict(sample.get("shots") or {})
        previous_shots = (
            dict(samples[index - 1].get("shots") or {})
            if index > 0
            else {}
        )
        before = previous_shots.get("after") or source_shots.get("before")
        mid = sample_shots.get("mid")
        after = sample_shots.get("after")
        accepted = bool(
            delivery_verified
            and not sample.get("navigation_changed")
            and (
                bool(sample.get("dom_text_changed"))
                or float(sample.get("adjusted_delta") or 0.0) >= minimum_delta
            )
        )
        point_target = {
            **target,
            "eval_id": f"{target.get('eval_id') or 'shared-surface'}-coordinate-{index + 1}",
            "why": "bounded-surface-refinement-point",
            "visual_coordinate": coordinate,
            "bbox": (
                [coordinate[0] - 14, coordinate[1] - 14, 28, 28]
                if len(coordinate) == 2
                else target.get("bbox")
            ),
            "semantic_root_bbox": target.get("bbox"),
        }
        events = _normalize_millisecond_events(
            [
                {
                    "phase": "baseline",
                    "t_rel_ms": start_ms,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "checkpoint_role": "before",
                },
                {
                    "phase": "action_start",
                    "t_rel_ms": start_ms,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "action": "mousemove",
                    "checkpoint_role": "mid",
                },
                {
                    "phase": "trusted_event",
                    "t_rel_ms": mid_ms,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "event_type": "playwright_mousemove",
                },
                {
                    "phase": "feedback_observation",
                    "t_rel_ms": end_ms,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "accepted_response": accepted,
                },
                {
                    "phase": "action_end",
                    "t_rel_ms": end_ms,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "action": "mousemove",
                    "checkpoint_role": "after",
                },
                {
                    "phase": "settled_state",
                    "t_rel_ms": end_ms,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "checkpoint_role": "settled",
                },
            ],
            unit_id=unit_id,
        )
        episode_name = f"{source_episode.get('name') or 'pointer-field'}:{unit_id}"
        factorized_episodes.append(
            {
                **source_episode,
                "name": episode_name,
                "declared_unit_id": unit_id,
                "operation_id": operation_id,
                "checkpoint_identity": checkpoint_identity,
                "coordinate": coordinate,
                "target": point_target,
                "position_samples": [sample],
                "shots": {
                    "before": before,
                    "mid": mid,
                    "after": after,
                    "settled": after,
                },
                "accepted_response": accepted,
                "action_timeline": {
                    "origin": "interaction_episode_start",
                    "clock": TIMELINE_CLOCK,
                    "timing_source": "factorized_real_pointer_sample_order",
                    "events": events,
                },
                "evidence": {
                    **source_evidence,
                    "before_active_slide": sample.get("before_active_slide"),
                    "after_active_slide": sample.get("after_active_slide"),
                    "coordinate": coordinate,
                    "operation_time_range_ms": [round(start_ms, 3), round(end_ms, 3)],
                },
            }
        )
        factorized_outcomes.append(
            {
                "unit_id": unit_id,
                "target": label,
                "action": "mousemove",
                "operation_id": operation_id,
                "checkpoint_identity": checkpoint_identity,
                "episode": episode_name,
                "episode_ids": [episode_name],
                "source_target": str(target.get("eval_id") or target.get("tag") or "shared-surface"),
                "located": True,
                "runtime_valid": True,
                "accepted_response": accepted,
                "action_delivery_verified": delivery_verified,
                "target_binding_confidence": "high",
                "target_snapshot": point_target,
            }
        )

    trace["episodes"] = factorized_episodes
    trace["per_declared_target_outcomes"] = factorized_outcomes
    trace["shared_coordinate_factorization"] = {
        "surface_tag": str(target.get("tag") or "").lower(),
        "declared_unit_count": len(units),
        "real_pointer_sample_count": len(samples),
        "factorized_operation_count": len(factorized_episodes),
        "one_operation_per_declared_unit": len(factorized_episodes) == len(units),
    }
    return True


def _physical_target_id(target: Mapping[str, Any], fallback: str = "") -> str:
    semantic_root = str(target.get("semantic_root_key") or "").strip()
    eval_id = str(target.get("eval_id") or "").strip()
    bbox = target.get("bbox") or []
    root_bbox = target.get("semantic_root_bbox") or []
    has_direct_affordance = bool(
        target.get("listener_types")
        or target.get("why")
        in {
            "onclick-handler",
            "runtime-listener",
            "css-hover",
            "semantic-slider",
        }
        or bbox and root_bbox and list(bbox) == list(root_bbox)
    )
    if eval_id and has_direct_affordance:
        rounded = ",".join(str(round(float(value), 1)) for value in bbox)
        return f"dom-element:{eval_id}:{rounded}"
    if semantic_root or eval_id:
        return f"dom:{semantic_root or eval_id}"
    bbox = root_bbox or bbox
    if isinstance(bbox, Sequence) and not isinstance(bbox, (str, bytes)) and len(bbox) == 4:
        rounded = ",".join(str(round(float(value), 1)) for value in bbox)
        return f"bbox:{rounded}"
    normalized_fallback = re.sub(r"\s+", "", fallback).lower()
    return f"label:{normalized_fallback}" if normalized_fallback else ""


def build_interaction_unit_evidence(
    trace: Dict[str, Any],
    plan: Mapping[str, Any],
) -> Dict[str, Any]:


    units = [dict(row) for row in plan.get("declared_units") or []]
    episodes = [row for row in trace.get("episodes") or [] if isinstance(row, dict)]
    episodes_by_name = {str(row.get("name") or ""): row for row in episodes}
    episodes_by_operation: Dict[str, List[Dict[str, Any]]] = {}
    episodes_by_declared_unit: Dict[str, List[Dict[str, Any]]] = {}
    for episode in episodes:
        operation_id = str(episode.get("operation_id") or "").strip()
        if operation_id:
            episodes_by_operation.setdefault(operation_id, []).append(episode)
        declared_unit_id = str(
            episode.get("declared_unit_id") or episode.get("unit_id") or ""
        ).strip()
        if declared_unit_id:
            episodes_by_declared_unit.setdefault(declared_unit_id, []).append(episode)
    target_outcomes = [
        dict(row)
        for row in (
            trace.get("per_declared_target_outcomes")
            or (trace.get("target_resolution_trace") or {}).get("per_declared_target_outcomes")
            or []
        )
        if isinstance(row, Mapping)
    ]
    checkpoint_outcomes = [
        dict(row) for row in trace.get("checkpoint_outcomes") or [] if isinstance(row, Mapping)
    ]
    used_target_outcomes: set[int] = set()
    used_checkpoint_outcomes: set[int] = set()
    used_physical_targets: Dict[str, str] = {}
    used_episode_owners: Dict[str, str] = {}
    per_unit: List[Dict[str, Any]] = []
    attempted_ids: List[str] = []
    accepted_ids: List[str] = []
    failed_ids: List[str] = []
    missing_ids: List[str] = []
    invalid_reasons: List[str] = []
    per_response_channel_outcomes: List[Dict[str, Any]] = []
    resolution = trace.get("target_resolution_trace") or {}
    actor_budget = trace.get("operation_budget")
    actor_budget = actor_budget if isinstance(actor_budget, Mapping) else {}
    initial_observation_unit_ids = {
        str(value)
        for value in plan.get("initial_observation_unit_ids") or []
        if str(value).strip()
    }
    manual_step_sequence = (
        str(trace.get("strategy_id") or "") == "process.manual_step_sequence"
    )
    initial_observation_prefix_count = len(initial_observation_unit_ids)
    ranked_candidates = [
        row
        for row in resolution.get("ranked_candidates") or []
        if isinstance(row, Mapping)
    ]
    inaccessible_manual_control = bool(
        str(trace.get("strategy_id") or "") == "process.manual_step_sequence"
        and str(resolution.get("resolution_status") or "").startswith("unresolved")
        and any(
            str(row.get("tag") or "").lower() in {"button", "input"}
            and row.get("hit_test") is False
            and (
                "click" in {str(value) for value in row.get("listener_types") or []}
                or str(row.get("cursor") or "") == "pointer"
            )
            and re.search(
                r"(?:下一步|继续|下一个|next|continue)",
                " ".join(
                    str(row.get(field) or "")
                    for field in ("text", "name", "context_preview")
                ),
                re.IGNORECASE,
            )
            is not None
            for row in ranked_candidates
        )
    )
    search_coverage = resolution.get("search_coverage") or {}
    confirmed_absence = bool(
        resolution.get("resolution_status") == "confirmed_no_actionable_candidate"
        and resolution.get("confidence") == "high"
        and search_coverage.get("exhaustive_for_confirmed_absence") is True
        and search_coverage.get("unknown_visual_surface_present") is not True
        and search_coverage.get("source_behavior_present") is not True
    )
    one_action_per_unit = str(trace.get("strategy_id") or "") in {
        "interaction.click_semantic_target",
        "interaction.hover_tooltip_or_highlight",
        "interaction.drag_surface_or_object",
        "interaction.pointer_position_field",
    } or actor_budget.get("policy") == "exact_declared_operations"
    exact_operations = actor_budget.get("policy") == "exact_declared_operations"
    operation_source_units: Dict[Tuple[str, str], set[str]] = {}
    for row in target_outcomes:
        action = str(row.get("action") or "").strip().lower()
        source_target = re.sub(
            r"\s+", "", str(row.get("source_target") or "").strip().lower()
        )
        unit_id = str(row.get("unit_id") or "").strip()
        if action in {"drag", "slider", "scroll"} and source_target and unit_id:
            operation_source_units.setdefault((action, source_target), set()).add(unit_id)
    shared_surface_unit_ids = {
        unit_id
        for unit_ids in operation_source_units.values()
        if len(unit_ids) > 1
        for unit_id in unit_ids
    }
    shared_coordinate_contract = bool(
        str(trace.get("strategy_id") or "") == "interaction.pointer_position_field"
        and len(units) > 1
        and (
            trace.get("shared_coordinate_factorization")
            or any(
                str((episode.get("target") or {}).get("tag") or "").lower()
                in {"canvas", "svg"}
                and episode.get("position_samples")
                for episode in episodes
            )
        )
    )
    used_coordinate_operation_ids: set[str] = set()
    used_coordinate_checkpoint_ids: set[str] = set()
    used_coordinate_time_ranges: set[Tuple[float, float]] = set()

    def matching_outcome(
        rows: List[Dict[str, Any]],
        used: set[int],
        field: str,
        label: str,
        *,
        unit_id: str,
    ):
        for index, row in enumerate(rows):
            if index in used:
                continue
            if str(row.get("unit_id") or "") == unit_id:
                used.add(index)
                return row
        normalized_label = re.sub(r"\s+", "", label).lower()
        for index, row in enumerate(rows):
            if index in used:
                continue
            value = re.sub(r"\s+", "", str(row.get(field) or "")).lower()
            if value == normalized_label:
                used.add(index)
                return row
        return None

    def outcome_episode_names(outcome: Mapping[str, Any]) -> List[str]:
        explicit_names = [
            str(value)
            for value in outcome.get("episode_ids") or []
            if str(value)
        ]
        if explicit_names:
            return list(dict.fromkeys(explicit_names))
        names: List[str] = []
        names.extend(
            str(row.get("episode") or "")
            for row in outcome.get("candidate_attempts") or []
            if isinstance(row, Mapping) and str(row.get("episode") or "")
        )
        if str(outcome.get("episode") or ""):
            names.append(str(outcome["episode"]))
        return list(dict.fromkeys(names))

    def initial_observation_episode(unit_id: str) -> Optional[Dict[str, Any]]:
        for source in episodes:
            shots = source.get("shots") or {}
            before = shots.get("before")
            identities = source.get("formal_state_page_identity") or {}
            before_identity = identities.get("before") or {}
            if (
                not before
                or before_identity.get("matches") is not True
                or source.get("runtime_valid") is False
            ):
                continue
            source_events = _normalize_millisecond_events(
                _timeline_events(source.get("action_timeline")),
                unit_id=unit_id,
            )
            action_start_ms = next(
                (
                    float(event["t_rel_ms"])
                    for event in source_events
                    if event.get("phase") in {"action_start", "pointerdown"}
                ),
                None,
            )
            observation_events = [
                event
                for event in source_events
                if event.get("phase") in {"target_resolution", "baseline"}
                and (
                    action_start_ms is None
                    or float(event.get("t_rel_ms") or 0.0) <= action_start_ms
                )
            ]
            anchor_ms = (
                max(float(event["t_rel_ms"]) for event in observation_events)
                if observation_events
                else float(source_events[0]["t_rel_ms"])
                if source_events
                else 0.0
            )
            active_slide = before_identity.get("active_slide_identity") or {}
            observation_events.extend(
                [
                    {
                        "phase": "page_identity",
                        "t_rel_ms": anchor_ms,
                        "unit_id": unit_id,
                        "active_slide": dict(active_slide),
                        "matches": True,
                    },
                    {
                        "phase": "runtime",
                        "t_rel_ms": anchor_ms,
                        "unit_id": unit_id,
                        "runtime_valid": True,
                    },
                    {
                        "phase": "settled_state",
                        "t_rel_ms": anchor_ms,
                        "unit_id": unit_id,
                        "checkpoint_role": "settled",
                    },
                ]
            )
            return {
                "runtime_valid": True,
                "initial_observation_only": True,
                "shots": {
                    "before": before,
                    "mid": before,
                    "after": before,
                    "settled": before,
                },
                "formal_state_page_identity": {
                    role: dict(before_identity)
                    for role in ("before", "mid", "after", "settled")
                },
                "action_timeline": {
                    "origin": "interaction_episode_start",
                    "clock": TIMELINE_CLOCK,
                    "events": _normalize_millisecond_events(observation_events),
                },
            }
        return None

    for unit in units:
        unit_id = str(unit["unit_id"])
        kind = str(unit.get("unit_kind") or "target")
        if str(trace.get("strategy_id") or "") == "interaction.pointer_position_field":
            kind = "checkpoint"
        label = str(unit.get("label") or "")
        planned_initial_observation = unit_id in initial_observation_unit_ids
        outcome: Optional[Dict[str, Any]]
        if kind == "checkpoint":
            outcome = matching_outcome(
                checkpoint_outcomes,
                used_checkpoint_outcomes,
                "checkpoint",
                label,
                unit_id=unit_id,
            )


            if outcome is None:
                outcome = matching_outcome(
                    target_outcomes,
                    used_target_outcomes,
                    "target",
                    label,
                    unit_id=unit_id,
                )
        else:
            outcome = matching_outcome(
                target_outcomes,
                used_target_outcomes,
                "target",
                label,
                unit_id=unit_id,
            )
        if (
            outcome is None
            and manual_step_sequence
            and len(units) == 1
            and len(target_outcomes) == 1
            and not str(target_outcomes[0].get("unit_id") or "")
            and outcome_episode_names(target_outcomes[0])
        ):
            used_target_outcomes.add(0)
            outcome = {
                **target_outcomes[0],
                "unit_id": unit_id,
                "semantic_unit_label": label,
                **(
                    {"initial_state_observed": True}
                    if planned_initial_observation
                    else {}
                ),
            }
        observation_episode = None
        if outcome is None and manual_step_sequence and planned_initial_observation:
            observation_episode = initial_observation_episode(unit_id)
            if observation_episode is not None:
                outcome = {
                    "unit_id": unit_id,
                    "target": label,
                    "action": "observe",
                    "runtime_valid": True,
                    "accepted_response": False,
                    "initial_state_observed": True,
                    "initial_state_semantic_attribution": "judge_required",
                    "target_binding_confidence": "high",
                    "terminal_status": "initial_state_observed",
                }
        if (
            outcome is not None
            and inaccessible_manual_control
            and str(outcome.get("terminal_status") or "").startswith("locator_unresolved")
        ):
            outcome = {
                **outcome,
                "terminal_status": "declared_control_inaccessible",
                "target_binding_confidence": "high",
                "runtime_valid": True,
                "accepted_response": False,
            }
        elif outcome is None and inaccessible_manual_control:
            outcome = {
                "unit_id": unit_id,
                "target": label,
                "runtime_valid": True,
                "accepted_response": False,
                "terminal_status": "declared_control_inaccessible",
                "target_binding_confidence": "high",
            }
        episode_names = []
        if outcome:
            episode_names.extend(outcome_episode_names(outcome))
        source_episode_ids = [
            name for name in dict.fromkeys(episode_names) if name in episodes_by_name
        ]
        unit_episodes = [dict(episodes_by_name[name]) for name in source_episode_ids]
        if not unit_episodes and outcome:
            operation_id = str(outcome.get("operation_id") or "").strip()
            if operation_id:
                unit_episodes = [
                    dict(episode)
                    for episode in episodes_by_operation.get(operation_id, [])
                ]
        if not unit_episodes:
            declared_matches = episodes_by_declared_unit.get(unit_id, [])
            if len(declared_matches) == 1:
                unit_episodes = [dict(declared_matches[0])]
        if observation_episode is not None:
            unit_episodes = [observation_episode]
        if not unit_episodes and kind == "checkpoint" and outcome:
            unit_episodes = [
                dict(episode)
                for episode in episodes
                if str((episode.get("declared_checkpoint") or {}).get("label") or "") == label
            ]
        if (
            not unit_episodes
            and str(trace.get("strategy_id") or "") == "interaction.pointer_position_field"
            and episodes
            and not shared_coordinate_contract
        ):
            unit_episodes = [dict(episode) for episode in episodes]
        if not unit_episodes and kind in {"target", "step"} and len(units) == 1 and episodes:
            unit_episodes = [dict(episode) for episode in episodes]
        source_episode_ids = [
            str(episode.get("name") or "")
            for episode in unit_episodes
            if str(episode.get("name") or "")
        ]
        reused_episode_owners = {
            episode_id: used_episode_owners[episode_id]
            for episode_id in source_episode_ids
            if episode_id in used_episode_owners
            and used_episode_owners[episode_id] != unit_id
        }
        for episode_id in source_episode_ids:
            used_episode_owners.setdefault(episode_id, unit_id)
        initial_observation = bool(
            planned_initial_observation
            and outcome
            and _outcome_initial_state_observed(outcome)
            and unit_episodes
        )
        for episode in unit_episodes:
            normalized = _normalize_millisecond_events(
                _timeline_events(episode.get("action_timeline")),
                unit_id=unit_id,
            )
            if normalized and not any(row.get("phase") == "settled_state" for row in normalized):
                final = max(float(row["t_rel_ms"]) for row in normalized)
                normalized.append(
                    {
                        "phase": "settled_state",
                        "t_rel_ms": final,
                        "t_rel_s": round(final / 1000.0, 4),
                        "unit_id": unit_id,
                        "checkpoint_role": "settled",
                    }
                )
            episode["unit_id"] = unit_id
            if isinstance(episode.get("action_timeline"), Mapping):
                episode["action_timeline"] = {
                    **dict(episode["action_timeline"]),
                    "clock": TIMELINE_CLOCK,
                    "events": normalized,
                }
            else:
                episode["action_timeline"] = normalized

        selected_episode = (
            unit_episodes[0]
            if initial_observation and unit_episodes
            else unit_episodes[-1]
            if unit_episodes
            else {}
        )
        shots = selected_episode.get("shots") or {}
        before = shots.get("before")
        mid = (before if initial_observation else shots.get("mid")) or before
        alternate_semantic_state_reached = bool(
            not initial_observation
            and (
                selected_episode.get("alternate_checkpoint_state_reached") is True
                or (outcome or {}).get("alternate_checkpoint_state_reached") is True
            )
            and shots.get("alternate_after")
        )
        after = (
            before
            if initial_observation
            else shots.get("alternate_after")
            if alternate_semantic_state_reached
            else shots.get("after")
        )
        settled = (before if initial_observation else shots.get("settled")) or after
        checkpoint_frames_complete = all((before, mid, after, settled))
        physical_action_recorded = any(
            episode.get("action_error") in {None, ""}
            and (
                episode.get("physical_pointer_action") is True
                or any(
                    event.get("phase") == "action_start"
                    and str(event.get("action") or "")
                    == str(unit.get("trigger") or trace.get("declared_action") or "")
                    for event in _timeline_events(episode.get("action_timeline"))
                )
                and any(
                    event.get("phase") == "action_end"
                    and str(event.get("action") or "")
                    == str(unit.get("trigger") or trace.get("declared_action") or "")
                    for event in _timeline_events(episode.get("action_timeline"))
                )
            )
            for episode in unit_episodes
        )
        declared_action_valid = bool(
            outcome
            and outcome.get("action_delivery_verified")
            or any(
                episode.get("action_delivery_verified") is True
                or episode.get("physical_pointer_action") is True
                for episode in unit_episodes
            )
            or physical_action_recorded
        )
        attempted = bool(
            declared_action_valid
            or outcome
            and (
                outcome.get("drag_executed")
                or outcome.get("clicked")
                or outcome.get("hovered")
                or outcome.get("dragged")
            )
            or initial_observation and unit_episodes
        )
        unit_absence_confirmed = bool(
            confirmed_absence
            or outcome
            and outcome.get("terminal_status")
            in {
                "target_absent_confirmed",
                "declared_control_inaccessible",
                "page_activation_unverified",
                "page_drifted_before_action",
            }
            or not initial_observation
            and any(
                episode.get("physical_target_inaccessible_confirmed") is True
                for episode in unit_episodes
            )
        )


        evidence_attempted = attempted or unit_absence_confirmed
        if evidence_attempted:
            attempted_ids.append(unit_id)
        runtime_valid = bool(outcome and outcome.get("runtime_valid") is not False)
        initial_target_state = bool(
            outcome
            and _outcome_initial_state_observed(outcome)
            and runtime_valid
            and (
                planned_initial_observation
                or str(outcome.get("action") or "").strip().lower()
                in {"click", "double_click"}
            )
            and not _unit_requires_replay_action(unit, trace, outcome)
        )
        diagnostic_only = False
        if kind == "checkpoint" and unit_episodes:
            declared_action_valid = any(
                episode.get("origin") != "diagnostic_tick_click"
                and episode.get("physical_pointer_action") is True
                for episode in unit_episodes
            )
            diagnostic_only = not declared_action_valid
        confidence = str((outcome or {}).get("target_binding_confidence") or "")
        if not confidence:
            confidence = str(resolution.get("confidence") or "low")
        binding_valid = confidence == "high" or kind == "checkpoint" and bool(unit_episodes)
        target = (outcome or {}).get("target_snapshot") or {}
        if not target and unit_episodes:
            target = unit_episodes[-1].get("target") or {}
        physical_id = _physical_target_id(target, label) if kind == "target" else ""
        duplicate_of = used_physical_targets.get(physical_id) if physical_id else None
        shared_surface_checkpoint = bool(unit_id in shared_surface_unit_ids)
        exact_operation_reuse = bool(
            duplicate_of
            and exact_operations
            and shared_surface_checkpoint
            and outcome
            and str(outcome.get("operation_id") or "").strip()
        )
        selected_events = _normalize_millisecond_events(
            _timeline_events(selected_episode.get("action_timeline")),
            unit_id=unit_id,
        )
        operation_identity = (
            str((outcome or {}).get("destination_target") or "").strip()
            or str((outcome or {}).get("checkpoint") or "").strip()
            or str((outcome or {}).get("operation_id") or "").strip()
            or str(selected_episode.get("operation_id") or "").strip()
        )
        checkpoint_identity = (
            str((outcome or {}).get("checkpoint_identity") or "").strip()
            or str(selected_episode.get("checkpoint_identity") or "").strip()
        )
        operation_time_range = (
            (
                float(selected_events[0]["t_rel_ms"]),
                float(selected_events[-1]["t_rel_ms"]),
            )
            if selected_events
            else None
        )

        reasons: List[str] = []
        reasons.extend(
            f"action_episode_reused_from:{owner}"
            for owner in sorted(set(reused_episode_owners.values()))
        )
        if one_action_per_unit and len(unit_episodes) > 1:
            reasons.append("multiple_action_episodes_for_declared_unit")
        if shared_coordinate_contract:
            if len(unit_episodes) != 1:
                reasons.append("shared_coordinate_requires_one_independent_episode")
            if not operation_identity:
                reasons.append("shared_coordinate_operation_identity_missing")
            elif operation_identity in used_coordinate_operation_ids:
                reasons.append("shared_coordinate_operation_identity_reused")
            else:
                used_coordinate_operation_ids.add(operation_identity)
            if not checkpoint_identity:
                reasons.append("shared_coordinate_checkpoint_identity_missing")
            elif checkpoint_identity in used_coordinate_checkpoint_ids:
                reasons.append("shared_coordinate_checkpoint_identity_reused")
            else:
                used_coordinate_checkpoint_ids.add(checkpoint_identity)
            if operation_time_range is None:
                reasons.append("shared_coordinate_time_range_missing")
            elif operation_time_range in used_coordinate_time_ranges:
                reasons.append("shared_coordinate_time_range_reused")
            else:
                used_coordinate_time_ranges.add(operation_time_range)
        if exact_operations and not initial_observation and not unit_absence_confirmed:
            declared_ordinal = int(unit.get("ordinal") or len(per_unit) + 1)
            expected_operation_id = (
                f"operation-{declared_ordinal - initial_observation_prefix_count}"
            )
            actual_operation_id = str(
                (outcome or {}).get("operation_id") or ""
            ).strip()
            if not actual_operation_id:
                reasons.append("declared_operation_identity_missing")
            elif actual_operation_id != expected_operation_id:
                reasons.append(
                    "declared_operation_identity_mismatch:"
                    f"{actual_operation_id}!={expected_operation_id}"
                )
        if duplicate_of and not exact_operation_reuse:
            reasons.append(f"physical_target_reused_from:{duplicate_of}")
        if not outcome and not unit_absence_confirmed:
            reasons.append("declared_unit_not_attempted")
        elif not binding_valid and not unit_absence_confirmed:
            reasons.append("target_binding_not_high_confidence")
        elif not runtime_valid and not declared_action_valid and not unit_absence_confirmed:
            reasons.append("runtime_or_collection_invalid")
        elif not unit_episodes and not unit_absence_confirmed:
            reasons.append("complete_unit_episode_missing")
        elif (
            not declared_action_valid
            and not attempted
            and not initial_observation
            and not diagnostic_only
            and not unit_absence_confirmed
        ):
            reasons.append("declared_action_evidence_missing")
        elif not checkpoint_frames_complete and not unit_absence_confirmed:
            reasons.append("before_mid_after_settled_frames_incomplete")

        if physical_id and attempted and not duplicate_of:
            used_physical_targets[physical_id] = unit_id

        if duplicate_of and not exact_operation_reuse or reasons:
            state = "evaluator_invalid"
            missing_ids.append(unit_id)
            invalid_reasons.extend(f"{unit_id}:{reason}" for reason in reasons)
        elif unit_absence_confirmed:
            state = "scoreable_negative"
            failed_ids.append(unit_id)
        elif kind == "checkpoint" and diagnostic_only:
            state = "scoreable_negative"
            failed_ids.append(unit_id)
        elif attempted and not declared_action_valid and not initial_observation:
            state = "scoreable_negative"
            failed_ids.append(unit_id)
        elif (
            (declared_action_valid or initial_observation)
            and not bool(outcome and outcome.get("accepted_response"))
            and not initial_target_state
        ):
            state = "scoreable_negative"
            failed_ids.append(unit_id)
        else:
            state = "scoreable"
            accepted_ids.append(unit_id)

        event_rows = [
            event
            for episode in unit_episodes
            for event in _timeline_events(episode.get("action_timeline"))
        ]
        normalized_events = _normalize_millisecond_events(event_rows, unit_id=unit_id)
        per_unit.append(
            {
                **unit,
                "unit_kind": kind,
                "declared_label": label,
                "actual_target": {
                    key: target.get(key)
                    for key in (
                        "tag",
                        "role",
                        "text",
                        "name",
                        "bbox",
                        "eval_id",
                        "semantic_root_key",
                    )
                    if target.get(key) not in (None, "")
                },
                "target_identity_verified": bool(binding_valid),
                "target_binding_confidence": confidence,
                "evidence_state": state,
                "attempted": evidence_attempted,
                "physical_target_id": physical_id or None,
                "target_bbox": list(target.get("bbox") or []),
                "duplicate_physical_target_of": duplicate_of,
                "shared_surface_checkpoint": shared_surface_checkpoint,
                "physical_source_policy": (
                    "shared_across_units" if shared_surface_checkpoint else "distinct_per_unit"
                ),
                "operation_strategy_id": str(trace.get("strategy_id") or ""),
                "operation_identity": operation_identity,
                "checkpoint_identity": checkpoint_identity or None,
                "episode_ids": [
                    str(episode.get("name") or "")
                    for episode in unit_episodes
                    if str(episode.get("name") or "")
                ],
                "time_range_ms": (
                    [operation_time_range[0], operation_time_range[1]]
                    if shared_coordinate_contract and operation_time_range is not None
                    else [normalized_events[0]["t_rel_ms"], normalized_events[-1]["t_rel_ms"]]
                    if normalized_events
                    else None
                ),
                "checkpoint_frames": {
                    "before": before,
                    "mid": mid,
                    "after": after,
                    "settled": settled,
                },
                "checkpoint_page_identity": (
                    selected_episode.get("formal_state_page_identity") or {}
                ),
                "response_accepted": bool(outcome and outcome.get("accepted_response")),
                "alternate_semantic_state_reached": alternate_semantic_state_reached,
                "alternate_trigger": (
                    dict(selected_episode.get("alternate_trigger") or {})
                    if alternate_semantic_state_reached
                    else None
                ),
                "initial_state_observed": initial_target_state,
                "runtime_valid": runtime_valid,
                "terminal_status": (
                    str((outcome or {}).get("terminal_status") or "")
                    or ("target_absent_confirmed" if unit_absence_confirmed else None)
                ),
                "evaluator_invalid_reasons": reasons,
            }
        )
        expected_channels = list(unit.get("expected_response_channels") or [])
        response_observed = bool(
            state == "scoreable"
            and outcome
            and (outcome.get("accepted_response") or initial_target_state)
            and (declared_action_valid or initial_observation or initial_target_state)
        )
        per_response_channel_outcomes.append(
            {
                "unit_id": unit_id,
                "channels": [
                    {
                        "channel": channel,
                        "outcome": (
                            "observed"
                            if response_observed
                            else "not_observed_confirmed"
                            if state == "scoreable_negative"
                            else "unavailable"
                        ),
                        "appeared": response_observed,
                        "visible": bool(response_observed and after and settled),
                        "readable": (
                            bool(response_observed and after)
                            if str(channel).lower() in {"text", "label", "value"}
                            else None
                        ),
                    }
                    for channel in expected_channels
                ],
            }
        )

    quantifier = str(plan.get("unit_quantifier") or "all")
    minimum = int(plan.get("minimum_successes") or (len(units) if quantifier == "all" else 1))
    assigned_episode_ids = [
        str(episode_id)
        for unit in per_unit
        for episode_id in unit.get("episode_ids") or []
        if str(episode_id)
    ]
    action_episode_ids = list(
        dict.fromkeys(
            [
                str(episode.get("name") or "")
                for episode in episodes
                if str(episode.get("name") or "")
                and (
                    episode.get("action")
                    in {
                        "click",
                        "hover",
                        "drag",
                        "mousemove",
                        "wheel",
                        "double_click",
                        "slider",
                    }
                    or episode.get("physical_pointer_action") is True
                )
            ]
            if one_action_per_unit
            else assigned_episode_ids
        )
    )
    declared_maximum_actions = (
        int(actor_budget.get("maximum_action_episode_count"))
        if isinstance(actor_budget.get("maximum_action_episode_count"), int)
        and not isinstance(actor_budget.get("maximum_action_episode_count"), bool)
        else None
    )
    maximum_actions = (
        declared_maximum_actions
        if exact_operations
        else len(units)
        if one_action_per_unit
        else declared_maximum_actions
        if declared_maximum_actions is not None and declared_maximum_actions > 0
        else len(units)
        if units
        else None
    )
    operation_budget = {
        "policy": (
            "exact_declared_operations"
            if exact_operations
            else "one_real_action_episode_per_declared_unit"
            if one_action_per_unit
            else "strategy_defined_sequence"
        ),
        "declared_unit_count": len(units),
        "maximum_action_episode_count": maximum_actions,
        "observed_action_episode_count": len(action_episode_ids),
        "action_episode_ids": action_episode_ids,
        "declared_operation_ids": [
            str(row.get("operation_id") or "")
            for row in trace.get("episodes") or []
            if isinstance(row, Mapping) and str(row.get("operation_id") or "")
        ],
        "within_budget": (
            len(action_episode_ids) <= maximum_actions
            if maximum_actions is not None
            else True
        ),
    }
    if not operation_budget["within_budget"]:
        invalid_reasons.append(
            "interaction_operation_budget_exceeded:"
            f"{len(action_episode_ids)}>{maximum_actions}"
        )
    threshold_reached = len(accepted_ids) >= minimum


    coverage_complete = bool(
        operation_budget["within_budget"]
        and not missing_ids
        and len(per_unit) == len(units)
    )
    collection_complete = coverage_complete
    return {
        "unit_quantifier": quantifier,
        "minimum_successes": minimum,
        "declared_unit_ids": [str(unit["unit_id"]) for unit in units],
        "attempted_unit_ids": attempted_ids,
        "accepted_unit_ids": accepted_ids,
        "failed_unit_ids": failed_ids,
        "missing_unit_ids": missing_ids,
        "coverage_complete": coverage_complete,
        "success_threshold_reached": threshold_reached,
        "collection_complete": collection_complete,
        "evidence_state": (
            "scoreable"
            if threshold_reached
            else "scoreable_negative"
            if collection_complete
            else "evaluator_invalid"
        ),
        "evaluator_invalid_reasons": sorted(set(invalid_reasons)),
        "per_unit_evidence": per_unit,
        "per_response_channel_outcomes": per_response_channel_outcomes,
        "operation_budget": operation_budget,
    }


def interaction_transient_roi_plan(
    structured: Mapping[str, Any],
    unit_plan: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    raw = structured.get("short_transient") or structured.get("transient_roi")
    if raw is None:
        candidates = [
            unit
            for unit in unit_plan.get("declared_units") or []
            if isinstance(unit, Mapping) and unit.get("transient_duration_ms") is not None
        ]
        raw = candidates[0] if len(candidates) == 1 else None
    if not isinstance(raw, Mapping):
        return None
    duration = raw.get(
        "declared_duration_ms",
        raw.get("duration_ms", raw.get("transient_duration_ms")),
    )
    explanation = str(
        raw.get("explanation")
        or raw.get("transient_explanation")
        or raw.get("reason")
        or ""
    ).strip()
    unit_id = str(raw.get("unit_id") or "").strip()
    declared_ids = list(unit_plan.get("declared_unit_ids") or [])
    if not unit_id and len(declared_ids) == 1:
        unit_id = str(declared_ids[0])
    try:
        duration_ms = float(duration)
    except (TypeError, ValueError):
        duration_ms = 0.0
    eligible = bool(
        unit_id in declared_ids
        and 0 < duration_ms < TRANSIENT_MAX_DECLARED_MS
        and explanation
    )
    reason = ""
    if unit_id not in declared_ids:
        reason = "transient_unit_not_uniquely_declared"
    elif not 0 < duration_ms < TRANSIENT_MAX_DECLARED_MS:
        reason = "transient_duration_must_be_below_350ms"
    elif not explanation:
        reason = "transient_explanation_required"
    return {
        "eligible": eligible,
        "unit_id": unit_id,
        "declared_duration_ms": duration_ms,
        "explanation": explanation,
        "reason": reason,
    }


def _invalidate_unit_collection(
    closure: Dict[str, Any],
    *,
    unit_id: str,
    reason: str,
) -> None:
    for field in ("accepted_unit_ids", "failed_unit_ids"):
        closure[field] = [value for value in closure.get(field) or [] if value != unit_id]
    if unit_id not in closure.get("missing_unit_ids", []):
        closure.setdefault("missing_unit_ids", []).append(unit_id)
    for row in closure.get("per_unit_evidence") or []:
        if row.get("unit_id") == unit_id:
            row["evidence_state"] = "evaluator_invalid"
            row.setdefault("evaluator_invalid_reasons", []).append(reason)
    minimum = int(closure.get("minimum_successes") or 1)
    threshold_reached = len(closure.get("accepted_unit_ids") or []) >= minimum
    collection_complete = not closure.get("missing_unit_ids")
    closure["collection_complete"] = collection_complete
    closure["coverage_complete"] = collection_complete
    closure["success_threshold_reached"] = threshold_reached
    closure["evidence_state"] = (
        "scoreable" if collection_complete and threshold_reached else "evaluator_invalid"
    )
    closure.setdefault("evaluator_invalid_reasons", []).append(f"{unit_id}:{reason}")
    closure["evaluator_invalid_reasons"] = sorted(set(closure["evaluator_invalid_reasons"]))


def declared_continuous_contracts(case: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:


    declared: Dict[int, Dict[str, Any]] = {}
    for selection in (case.get("selection") or {}).get("selections", []) or []:
        if not isinstance(selection, Mapping):
            continue
        strategy_id = str(selection.get("strategy_id") or "")
        if not (
            strategy_id.startswith("animation.continuous")
            or strategy_id.startswith("animation.sustained")
        ):
            continue
        page_no = int(selection.get("page") or 0)
        bindings = dict(selection.get("bindings") or {})
        contract = dict(selection.get("contract") or {})
        carrier = dict(contract.get("carrier") or {})
        response = dict(contract.get("response") or {})
        unit_plan = selection_declared_unit_plan(selection)
        declared_units = [
            unit
            for unit in unit_plan.get("declared_units", [])
            if isinstance(unit, Mapping)
        ]
        labels = [
            str(value).strip()
            for value in (
                carrier.get("declared_targets")
                or bindings.get("target_objects")
                or response.get("declared_targets")
                or bindings.get("response_targets")
                or []
            )
            if str(value).strip()
        ]
        unit_location_candidates = (
            [
                str(value).strip()
                for unit in declared_units
                for value in (unit.get("unit_id"), unit.get("label"))
                if str(value or "").strip()
            ]
            if str(carrier.get("type") or "") != "background_region"
            else []
        )
        if page_no <= 0 or page_no in declared:
            raise ValueError(f"sustained contract page must be unique and positive: {page_no}")
        declared[page_no] = {
            "id": str(selection.get("selection_id") or ""),
            "selection_id": str(selection.get("selection_id") or ""),
            "page": page_no,
            "strategy_id": strategy_id,
            "source_span": bindings.get("source_span"),
            "carrier_type": str(carrier.get("type") or ""),
            "target_labels": labels,
            "location_candidates": list(
                dict.fromkeys(
                    [
                        *list(
                            carrier.get("location_candidates")
                            or bindings.get("location_candidates")
                            or []
                        ),
                        *unit_location_candidates,
                    ]
                )
            ),
            "expected_observation": response.get("expected_observation") or bindings.get("expected_observation"),
            "temporal_pattern": list(contract.get("temporal_pattern") or []),
            "declared_states": list(bindings.get("declared_states") or []),
            "declared_checkpoints": list(
                bindings.get("declared_checkpoints")
                or (contract.get("relation") or {}).get("checkpoints")
                or []
            ),
            "unit_plan": unit_plan,
        }
    if declared or case.get("selection"):
        return declared


    checklist = case.get("checklist") if "checklist" in case else case
    for page_group in checklist.get("page_checklists", []) or []:
        page_no = int(page_group.get("page") or 0)
        if not page_no:
            continue
        item = next(
            (
                row
                for row in page_group.get("items", []) or []
                if str(row.get("kind") or "") == "continuous_animation"
            ),
            None,
        )
        if item:
            declared[page_no] = {
                "id": item.get("contract_group") or item.get("id"),
                "page": page_no,
                "source_span": item.get("source_span"),
            }
    return declared


_COMPLETE_CYCLE_CONTRACT_RE = re.compile(
    r"(?:循环|周期)"
    r"|每\s*(?:\d+(?:\.\d+)?|[一二两三四五六七八九十]+)\s*(?:毫秒|秒|分钟|ms|s|min)"
    r"|(?:完整(?:的)?|一整(?:个)?|整段|一轮).{0,12}(?:循环|周期)"
    r"|(?:循环|周期).{0,12}(?:完整|一整(?:个)?|一轮)"
    r"|重新(?:起手|开始|启动|生长)|从头(?:开始|再来)"
    r"|回(?:到|归)(?:初始|起点|开头|原点|开始)|复位"
    r"|\b(?:loop(?:s|ed|ing)?|continuous(?:ly)?|cycle(?:s|d|ing)?|cyclic(?:al)?|periodic(?:ally)?)\b"
    r"|\bevery\s+\d+(?:\.\d+)?\s*(?:ms|milliseconds?|s|seconds?|minutes?|mins?)\b"
    r"|\b(?:full|complete)\s+(?:loop|cycle)\b"
    r"|\b(?:restart|re-start|reset)\b"
    r"|\breturn(?:s|ed|ing)?\s+to\s+(?:the\s+)?(?:start|initial|beginning)\b"
    r"|\bloop(?:s|ed|ing)?\s+back\s+to\s+(?:the\s+)?(?:start|initial|beginning)\b",
    re.I,
)


def sustained_contract_requires_complete_cycle(contract: Mapping[str, Any]) -> bool:
    text = " ".join(
        [
            str(contract.get("source_span") or ""),
            str(contract.get("expected_observation") or ""),
            *(str(value) for value in contract.get("temporal_pattern") or []),
            *(str(value) for value in contract.get("declared_states") or []),
            *(str(value) for value in contract.get("declared_checkpoints") or []),
        ]
    )
    return bool(_COMPLETE_CYCLE_CONTRACT_RE.search(text))


def _bboxes_intersect(left: Sequence[Any], right: Sequence[Any]) -> bool:
    if len(left) != 4 or len(right) != 4:
        return False
    lx, ly, lw, lh = (float(value) for value in left)
    rx, ry, rw, rh = (float(value) for value in right)
    return lx < rx + rw and rx < lx + lw and ly < ry + rh and ry < ly + lh


def sustained_capture_plan(
    contract: Mapping[str, Any],
    animations: Sequence[Mapping[str, Any]],
    *,
    target_bbox: Sequence[Any] = (),
    fps: int = VIDEO_FPS,
) -> Dict[str, Any]:


    complete_cycle_required = sustained_contract_requires_complete_cycle(contract)
    base = {
        "complete_cycle_required": complete_cycle_required,
        "default_duration_s": float(SUSTAINED_VIDEO_DURATION_S),
        "hard_cap_s": float(SUSTAINED_COMPLETE_CYCLE_MAX_DURATION_S),
        "observation_hard_cap_s": float(
            SUSTAINED_COMPLETE_CYCLE_OBSERVATION_MAX_DURATION_S
        ),
    }
    if not complete_cycle_required:
        return {
            **base,
            "duration_s": float(SUSTAINED_VIDEO_DURATION_S),
            "observation_duration_s": float(SUSTAINED_VIDEO_DURATION_S),
            "selection_reason": "default_sustained_window_no_complete_cycle_contract",
            "runtime_cycle_source": None,
            "runtime_cycle_period_s": None,
            "observe_runtime_cycle": False,
            "runtime_cycle_candidates": [],
        }

    candidates: List[Dict[str, Any]] = []
    for animation in animations:
        effect = animation.get("effect") if isinstance(animation, Mapping) else None
        effect = effect if isinstance(effect, Mapping) else {}
        timing = effect.get("timing") if isinstance(effect.get("timing"), Mapping) else {}
        iterations = timing.get("iterations")
        infinite = iterations == "infinite"
        if not infinite:
            try:
                infinite = math.isinf(float(iterations))
            except (TypeError, ValueError):
                infinite = False
        try:
            duration_ms = float(timing.get("duration") or 0.0)
            playback_rate = abs(float(animation.get("playbackRate") or 1.0))
        except (TypeError, ValueError):
            continue
        bbox = effect.get("bbox") or []
        target_area = (
            float(target_bbox[2]) * float(target_bbox[3])
            if len(target_bbox) == 4
            else 0.0
        )
        animation_area = (
            float(bbox[2]) * float(bbox[3]) if len(bbox) == 4 else 0.0
        )
        unrelated_full_page_decoration = bool(
            target_area
            and animation_area > target_area * 1.5
            and float(effect.get("area_ratio") or 0.0) >= 0.9
            and effect.get("content_bearing") is False
        )
        if (
            str(animation.get("playState") or "") != "running"
            or not infinite
            or duration_ms <= 0
            or playback_rate <= 0
            or effect.get("visually_present") is False
            or unrelated_full_page_decoration
            or (target_bbox and not _bboxes_intersect(bbox, target_bbox))
        ):
            continue
        period_s = duration_ms / 1000.0 / playback_rate
        candidates.append(
            {
                "period_s": round(period_s, 4),
                "duration_ms": round(duration_ms, 3),
                "playback_rate": playback_rate,
                "target_bbox": list(bbox),
            }
        )

    if candidates:
        period_s = max(float(row["period_s"]) for row in candidates)
        observation_duration_s = min(
            float(SUSTAINED_COMPLETE_CYCLE_OBSERVATION_MAX_DURATION_S),
            max(float(SUSTAINED_VIDEO_DURATION_S), period_s + 1.0 / max(1, fps)),
        )
        duration_s = min(
            float(SUSTAINED_COMPLETE_CYCLE_MAX_DURATION_S),
            observation_duration_s,
        )
        capped = observation_duration_s < period_s + 1.0 / max(1, fps)
        return {
            **base,
            "duration_s": round(duration_s, 4),
            "observation_duration_s": round(observation_duration_s, 4),
            "selection_reason": (
                "complete_cycle_contract_waapi_css_period_hard_capped"
                if capped
                else "complete_cycle_contract_waapi_css_period"
            ),
            "runtime_cycle_source": "waapi_css_infinite_animation_duration",
            "runtime_cycle_period_s": round(period_s, 4),
            "observe_runtime_cycle": False,
            "runtime_cycle_candidates": candidates,
        }

    return {
        **base,
        "duration_s": float(SUSTAINED_COMPLETE_CYCLE_MAX_DURATION_S),
        "observation_duration_s": float(
            SUSTAINED_COMPLETE_CYCLE_OBSERVATION_MAX_DURATION_S
        ),
        "selection_reason": "complete_cycle_contract_bounded_observable_loop",
        "runtime_cycle_source": "observable_target_state_return",
        "runtime_cycle_period_s": None,
        "observe_runtime_cycle": True,
        "runtime_cycle_candidates": [],
    }


def capture_compositor_frames_until(
    page: Any,
    recorder: TemporalScreencast,
    *,
    deadline: float,
    fps: int,
) -> None:


    interval_s = 1.0 / max(1, fps)
    next_capture = time.monotonic()
    while True:
        now = time.monotonic()
        if now >= next_capture:
            recorder.capture_current_browser_frame()
            next_capture += interval_s
            if next_capture <= now:
                next_capture = now + interval_s
        remaining_s = deadline - time.monotonic()
        if remaining_s <= 0:
            break
        sleep_s = min(
            remaining_s,
            max(0.0, next_capture - time.monotonic()),
        )
        page.wait_for_timeout(max(1, round(sleep_s * 1000)))
    recorder.capture_current_browser_frame()


def sustained_observable_state_signature(
    page: Any,
    target_binding: Mapping[str, Any],
) -> str:


    try:
        rows = page.evaluate(
            r"""({selector,bbox}) => {
              const visible=el=>{const r=el.getBoundingClientRect(),s=getComputedStyle(el);
                return r.width>1&&r.height>1&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth
                  &&s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>.02;};
              const intersects=(a,b)=>a.left<b[0]+b[2]&&b[0]<a.right&&a.top<b[1]+b[3]&&b[1]<a.bottom;
              let root=null;
              if(selector){try{const matches=document.querySelectorAll(selector);if(matches.length===1)root=matches[0];}catch(_){}}
              if(root){
                for(let depth=0;depth<2&&root.parentElement;depth++){
                  const parent=root.parentElement,r=parent.getBoundingClientRect();
                  if(r.width*r.height>innerWidth*innerHeight*.72)break;
                  root=parent;
                }
              }
              const scope=root?[root,...root.querySelectorAll('*')]:[...document.querySelectorAll('*')];
              const output=[];
              for(const el of scope){
                if(!visible(el))continue;
                const rect=el.getBoundingClientRect();
                if(!root&&bbox.length===4&&!intersects(rect,bbox))continue;
                const ownText=[...el.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                  .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                const state=[...el.attributes].filter(attr=>/^(?:data-(?:state|phase|stage|step|status)|aria-(?:checked|pressed|selected|valuenow))$/i.test(attr.name))
                  .map(attr=>`${attr.name}=${attr.value}`).sort();
                const style=getComputedStyle(el);
                const identity=[el.id||'',typeof el.className==='string'?el.className:'']
                  .join(' ').replace(/\s+/g,' ').trim().slice(0,160);
                const geometry=[rect.x,rect.y,rect.width,rect.height].map(value=>Math.round(value*2)/2);
                const transform=style.transform==='none'?'':style.transform;
                if(!ownText&&!state.length&&!identity&&!transform)continue;
                output.push({
                  tag:el.tagName.toLowerCase(),id:el.id||'',identity,
                  text:ownText.slice(0,240),state,geometry,transform,
                  opacity:Math.round(Number(style.opacity||'1')*1000)/1000
                });
                if(output.length>=120)break;
              }
              return output;
            }""",
            {
                "selector": str(target_binding.get("selector") or ""),
                "bbox": list(target_binding.get("bbox") or []),
            },
        )
    except Exception:
        return ""
    if not rows:
        return ""
    return hashlib.sha256(
        json.dumps(rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
    ).hexdigest()


def compile_episodes(checklist: Dict[str, Any]) -> List[Dict[str, Any]]:
    episodes: List[Dict[str, Any]] = []
    for group_name in ("animation_contract_groups", "continuous_animation_contract_groups", "interaction_contract_groups"):
        for group in checklist.get(group_name, []) or []:
            strategy_id = infer_strategy_id(
                str(group.get("type") or ""),
                str(group.get("trigger") or ""),
                "",
                group_name,
            )
            episodes.append(
                {
                    "episode_id": group.get("id"),
                    "source_group": group_name,
                    "page": group.get("page"),
                    "type": group.get("type"),
                    "strategy_id": strategy_id,
                    "strength": group.get("strength"),
                    "source_span": group.get("source_span"),
                    "object": group.get("object"),
                    "trigger": group.get("trigger"),
                    "expected_motion": group.get("expected_motion"),
                    "expected_response": group.get("expected_response"),
                    "terminal_state": group.get("terminal_state"),
                    "unit_quantifier": group.get("unit_quantifier"),
                    "minimum_successes": group.get("minimum_successes"),
                    "declared_units": list(group.get("declared_units") or []),
                    "core_checks": group.get("core_checks", []),
                    "supporting_checks": group.get("supporting_checks", []),
                    "rubric_links": group.get("rubric_links", []),
                    "status": "pending_probe",
                    "evidence_refs": [],
                }
            )
    return episodes


def generation_model_spec(model_key: str) -> Dict[str, str]:
    if model_key in {"opus5", "claude-opus-5"}:
        return {
            "model_key": "opus5",
            "model_label": "Claude Opus 5",
            "backend": "claude_agentic",
            "anthropic_model": "claude-opus-5",
        }
    if model_key in {"sonnet5", "claude-sonnet-5"}:
        return {
            "model_key": "sonnet5",
            "model_label": "Claude Sonnet 5",
            "backend": "claude_agentic",
            "anthropic_model": "claude-sonnet-5",
        }
    if model_key in {"sonnet4_6", "claude-sonnet-4-6"}:
        return {
            "model_key": "sonnet4_6",
            "model_label": "Claude Sonnet 4.6",
            "backend": "claude_agentic",
            "anthropic_model": "claude-sonnet-4-6",
        }
    if model_key == "opus4_7":
        return {
            "model_key": "opus4_7",
            "model_label": "Opus 4.7",
            "backend": "claude_agentic",
            "anthropic_model": "claude-opus-4-7",
        }
    if model_key in {"haiku4_5", "claude-haiku-4-5"}:
        return {
            "model_key": "haiku4_5",
            "model_label": "Claude Haiku 4.5",
            "backend": "claude_agentic",
            "anthropic_model": "claude-haiku-4-5",
        }
    if model_key in {"kimi_k3", "kimi-k3"}:
        return {
            "model_key": "kimi_k3",
            "model_label": "Kimi K3",
            "backend": "vllm",
            "vllm_model": "kimi-k3",
            "vllm_url": "https://api.moonshot.cn/v1",
            "api_key_env": "KIMI_API_KEY",
            "strict_openai": "1",
            "kimi_k3": "1",
        }
    openai_profiles = {
        "gpt5_4_mini": ("GPT-5.4 mini", "gpt-5.4-mini"),
        "gpt5_5": ("GPT-5.5", "gpt-5.5"),
        "gpt5_6_sol": ("GPT-5.6 sol", "gpt-5.6-sol"),
    }
    openai_aliases = {
        "gpt-5.4-mini": "gpt5_4_mini",
        "gpt-5.5": "gpt5_5",
        "gpt-5.6-sol": "gpt5_6_sol",
    }
    normalized_openai_key = openai_aliases.get(model_key, model_key)
    if normalized_openai_key in openai_profiles:
        tokenhub_base = os.environ.get("TOKENHUB_BASE_URL", "https://generativelanguage.googleapis.com").rstrip("/")
        model_label, provider_model = openai_profiles[normalized_openai_key]
        return {
            "model_key": normalized_openai_key,
            "model_label": model_label,
            "backend": "vllm",
            "vllm_model": provider_model,
            "vllm_url": f"{tokenhub_base}/v1",
            "api_key_env": "OPENAI_API_KEY",
            "strict_openai": "1",
        }
    if model_key == "qwen36_27b_ckpt358":
        return {
            "model_key": "qwen36_27b_ckpt358",
            "model_label": "Qwen3.6-27B ckpt358（训练后模型）",
            "backend": "vllm",
            "vllm_model": os.environ.get("QWEN36_27B_CKPT358_VLLM_MODEL", "qwen36_27b_ckpt358"),
            "vllm_url": os.environ.get(
                "BASE27B_VLLM_URL",
                os.environ.get("QWEN36_27B_CKPT358_VLLM_URL", ""),
            ),
            "model_path": os.environ.get("QWEN36_27B_CKPT358_MODEL_PATH", ""),
        }
    if model_key == "qwen36_27b_api":
        return {
            "model_key": "qwen36_27b_api",
            "model_label": "Qwen3.6-27B API",
            "backend": "vllm",
            "vllm_model": os.environ.get("QWEN36_27B_API_MODEL", os.environ.get("QWEN_API_MODEL", "qwen3.6-27b")),
            "vllm_url": os.environ.get(
                "QWEN36_27B_API_BASE_URL",
                os.environ.get("QWEN_API_BASE_URL", os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")),
            ),
            "api_key_env": "QWEN36_27B_API_KEY",
            "strict_openai": "1",
        }
    if model_key == "qwen35_27b":
        raise ValueError(
            "Unknown generation model qwen35_27b: the historical Qwen3.5 result was removed; "
            "use qwen36_27b_ckpt358 for the trained checkpoint"
        )
    return {"model_key": model_key, "model_label": model_key, "backend": "external"}


def generation_sample_dir(model_key: str, case_id: str, generation_root: Path = DEFAULT_GENERATION_ROOT) -> Path:
    return generation_root / model_key / "samples" / f"01_{case_id}"


def generation_manifest_path(model_key: str, generation_root: Path = DEFAULT_GENERATION_ROOT) -> Path:
    return generation_root / model_key / "manifest.csv"


def default_deck_path(model_key: str, case_id: str, generation_root: Path = DEFAULT_GENERATION_ROOT) -> Path:
    return generation_sample_dir(model_key, case_id, generation_root) / "deck.html"


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def generation_manifest_statuses(path: Path) -> List[str]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return [str(row.get("generation_status") or "").strip() for row in csv.DictReader(handle)]


def generation_result_ok(returncode: int, statuses: List[str], *, dry_run: bool = False) -> bool:
    if returncode != 0 or not statuses:
        return False
    allowed = {"done", "pending"} if dry_run else {"done"}
    return all(status in allowed for status in statuses)


def read_generation_completion_guard(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    try:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8").strip()
    except OSError:
        pass
    return raw


def prepare_generation_manifests(case: Dict[str, Any], models: List[str], generation_root: Path) -> Dict[str, str]:
    case_id = case["metadata"]["case_id"]
    query = case["query"].strip() + "\n"
    out: Dict[str, str] = {}
    for model_key in models:
        spec = generation_model_spec(model_key)
        sample_dir = generation_sample_dir(model_key, case_id, generation_root)
        prompt_path = sample_dir / "prompt.txt"
        deck_path = sample_dir / "deck.html"
        write_text(prompt_path, query)
        row = {
            "rank_total": "1",
            "id": case_id,
            "split": "trial",
            "source": "query_bench_v1_trial",
            "lang": str(case["metadata"].get("lang") or case["metadata"].get("language") or "zh"),
            "n_pages": str(case["metadata"].get("page_count", 4)),
            "pages_scored": str(case["metadata"].get("page_count", 4)),
            "integrity": "",
            "needs_review_pages": "",
            "total_100": "",
            "dynamic_100": "",
            "static_100": "",
            "overall_100": "",
            "deck_path": "",
            "prompt_path": "",
            "deck_contact_sheet": "",
            "frontend_url": "",
            "sample_dir": repo_rel(sample_dir),
            "local_prompt_path": repo_rel(prompt_path),
            "expected_deck_path": repo_rel(deck_path),
            "generated_deck_path": repo_rel(deck_path) if deck_path.exists() else "",
            "generation_status": "pending" if not deck_path.exists() else "done",
            "model_key": spec.get("model_key", model_key),
            "model_label": spec.get("model_label", model_key),
            "backend": spec.get("backend", ""),
            "model_path": spec.get("model_path", ""),
            "vllm_url": spec.get("vllm_url", ""),
            "vllm_model": spec.get("vllm_model", ""),
            "anthropic_model": spec.get("anthropic_model", ""),
        }
        manifest = generation_manifest_path(model_key, generation_root)
        write_csv(manifest, [row])
        out[model_key] = repo_rel(manifest)
    return out


def run_generation(case: Dict[str, Any], models: List[str], args: argparse.Namespace) -> Dict[str, Any]:
    manifests = prepare_generation_manifests(case, models, Path(args.generation_root))
    results: Dict[str, Any] = {}
    completion_guard = read_generation_completion_guard(args.generation_completion_guard)
    for model_key in models:
        spec = generation_model_spec(model_key)
        manifest = REPO_ROOT / manifests[model_key]
        if not args.dry_run_generation:
            from dynamic_eval.generate_chat import ensure_runtime_path

            ensure_runtime_path(manifest.parent, config.PLAYWRIGHT_BROWSERS_PATH)
        env = os.environ.copy()
        if not spec.get("kimi_k3"):
            env.setdefault("STUDIO_TEMPERATURE", "0")
        runtime_bin = str(manifest.parent / "runtime_bin")
        python_bin = str(Path(sys.executable).resolve().parent)
        env["PATH"] = runtime_bin + os.pathsep + python_bin + os.pathsep + env.get("PATH", "")
        env.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(config.PLAYWRIGHT_BROWSERS_PATH))
        chromium = config.PLAYWRIGHT_BROWSERS_PATH / "chromium-1228" / "chrome-linux64" / "chrome"
        if chromium.exists():
            env.setdefault("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", str(chromium))
            env.setdefault("PLAYWRIGHT_CHROMIUM_EXECUTABLE", str(chromium))
        if spec["backend"] == "claude_agentic":
            env.setdefault("AGENTIC_CLAUDE_DISABLE_BETA", "1")
            env.setdefault("AGENTIC_CLAUDE_PROMPT_CACHE", "0")
            env.setdefault("AGENTIC_CLAUDE_TOOL_PROMPT_CACHE", "0")
            env.setdefault("AGENTIC_CLAUDE_MESSAGE_PROMPT_CACHE", "0")
            cmd = [
                sys.executable,
                "-m",
                "dynamic_eval.generate_native",
                "--manifest",
                str(manifest),
                "--model",
                spec.get("anthropic_model", "claude-opus-4-7"),
                "--model-key",
                model_key,
                "--model-label",
                spec.get("model_label", model_key),
                "--batch",
                f"query_bench_v1_trial_{model_key}",
                "--ids",
                case["metadata"]["case_id"],
                "--parallel",
                "1",
                "--effort",
                "high",
            ]
            if spec.get("adaptive_thinking") == "0":
                cmd.append("--no-thinking")
        elif spec["backend"] == "vllm":
            if spec.get("strict_openai") == "1":
                vllm_url = args.qwen_api_url or spec.get("vllm_url") or ""
                vllm_model = args.qwen_api_model or spec.get("vllm_model") or model_key
                max_turns = args.qwen_api_max_turns
                api_key_env = spec.get("api_key_env", "")
                api_key = (
                    (env.get(api_key_env) if api_key_env else "")
                    or env.get("KIMI_API_KEY")
                    or env.get("QWEN36_27B_API_KEY")
                    or env.get("QWEN_API_KEY")
                    or env.get("OPENAI_API_KEY")
                    or env.get("VLLM_API_KEY")
                )
                if not api_key and not args.dry_run_generation:
                    results[model_key] = {
                        "ok": False,
                        "error": f"missing {api_key_env or 'API key env'}/KIMI_API_KEY/QWEN_API_KEY/OPENAI_API_KEY/VLLM_API_KEY for API generation",
                        "manifest": repo_rel(manifest),
                    }
                    continue
                if api_key:
                    env["VLLM_API_KEY"] = api_key
                env["VLLM_OPENAI_COMPAT_STRICT"] = "1"
            elif model_key == "qwen36_27b_ckpt358":
                vllm_url = args.qwen_vllm_url or spec.get("vllm_url") or ""
                vllm_model = args.qwen_vllm_model or spec.get("vllm_model") or "qwen36_27b_ckpt358"
                max_turns = args.generation_max_turns
                env.pop("VLLM_OPENAI_COMPAT_STRICT", None)
            else:
                vllm_url = spec.get("vllm_url") or args.qwen_vllm_url or ""
                vllm_model = spec.get("vllm_model") or args.qwen_vllm_model or model_key
                max_turns = args.generation_max_turns
            cmd = [
                sys.executable,
                "-m",
                "dynamic_eval.generate_chat",
                "--manifest",
                str(manifest),
                "--model-root",
                str(manifest.parent),
                "--vllm-url",
                vllm_url,
                "--model",
                vllm_model,
                "--model-key",
                model_key,
                "--model-label",
                spec.get("model_label", model_key),
                "--ids",
                case["metadata"]["case_id"],
                "--parallel",
                "1",
                "--timeout-s",
                str(args.generation_timeout_s),
                "--max-turns",
                str(max_turns),
            ]
            if not spec.get("kimi_k3"):
                cmd.extend(["--temperature", "0"])
        else:
            results[model_key] = {"ok": False, "error": f"unsupported generation backend {spec['backend']}"}
            continue
        if args.force_generate:
            cmd.append("--force")
        if args.disable_image_gen and spec["backend"] == "vllm":
            cmd.append("--disable-image-gen")
        if spec["backend"] == "vllm" and completion_guard:
            cmd.extend(["--completion-guard", completion_guard])
        if args.dry_run_generation:
            cmd.append("--dry-run")
        started = time.time()
        try:
            completed = subprocess.run(cmd, cwd=REPO_ROOT, env=env, text=True, capture_output=True, timeout=args.generation_timeout_s + 300, check=False)
            statuses = generation_manifest_statuses(manifest)
            results[model_key] = {
                "ok": generation_result_ok(completed.returncode, statuses, dry_run=args.dry_run_generation),
                "returncode": completed.returncode,
                "generation_statuses": statuses,
                "seconds": round(time.time() - started, 1),
                "manifest": repo_rel(manifest),
                "deck_path": repo_rel(default_deck_path(model_key, case["metadata"]["case_id"], Path(args.generation_root))),
                "stdout_tail": completed.stdout[-2000:],
                "stderr_tail": completed.stderr[-2000:],
            }
        except Exception as exc:
            results[model_key] = {"ok": False, "seconds": round(time.time() - started, 1), "error": f"{type(exc).__name__}: {exc}"}
    return {"manifests": manifests, "generation_results": results}


def html_external_refs(html: str) -> List[str]:
    refs = re.findall(r"""(?:src|href)\s*=\s*["'](https?://[^"']+)["']""", html, flags=re.I)
    refs.extend(re.findall(r"""@import\s+url\(["']?(https?://[^"')]+)""", html, flags=re.I))
    return sorted(set(refs))


def count_detected_slides(html: str) -> int:
    patterns = [
        r"<section\b[^>]*\bclass=[\"'][^\"']*\bslide\b",
        r"<section\b[^>]*\bdata-slide=",
        r"<article\b[^>]*\bclass=[\"'][^\"']*\bslide\b",
    ]
    counts = [len(re.findall(p, html, flags=re.I)) for p in patterns]
    best = max(counts) if counts else 0
    if best:
        return best
    ids = re.findall(r"""id=["'](?:s|slide|page)(\d+)["']""", html, flags=re.I)
    return max([int(x) for x in ids], default=0)


def detect_placeholder_pages(html: str) -> List[int]:
    pages: List[int] = []
    section_re = re.compile(r"<section\b(?P<attrs>[^>]*)>(?P<body>.*?)</section>", flags=re.I | re.S)
    for match in section_re.finditer(html):
        attrs = match.group("attrs")
        body = match.group("body")
        page_match = re.search(r"""data-slide=["'](\d+)["']""", attrs, flags=re.I)
        if not page_match:
            page_match = re.search(r"""id=["'](?:s|slide|page)(\d+)["']""", attrs, flags=re.I)
        if not page_match:
            continue
        page_no = int(page_match.group(1))
        if re.search(r"TODO|placeholder|待补|占位|报文视图\s*\+\s*三属性", body, flags=re.I):
            pages.append(page_no)
    return sorted(set(pages))


def text_has_all(text: str, terms: Iterable[str]) -> bool:
    return all(term.lower() in text.lower() for term in terms)


def text_has_any(text: str, terms: Iterable[str]) -> bool:
    return any(term.lower() in text.lower() for term in terms)


def pixel_delta_bytes(a: bytes, b: bytes) -> float:
    try:
        from PIL import Image, ImageChops, ImageStat

        img_a = Image.open(BytesIO(a)).convert("RGB")
        img_b = Image.open(BytesIO(b)).convert("RGB")
        diff = ImageChops.difference(img_a, img_b)
        stat = ImageStat.Stat(diff)
        return round(sum(stat.mean) / (3 * 255), 5)
    except Exception:
        return 0.0


def active_animation_snapshot(page: Any) -> List[Dict[str, Any]]:
    try:
        return page.evaluate(
            r"""() => {
              const animations = document.getAnimations({subtree:true}).slice(0,80);
              const animationTargets = animations.map(a => a.effect && a.effect.target).filter(Boolean);
              return animations.map(a => {
              const target = a.effect && a.effect.target;
              if (!target) return {playState:a.playState,currentTime:Math.round(Number(a.currentTime||0)),effect:null};
              const r = target.getBoundingClientRect ? target.getBoundingClientRect() : null;
              const style = getComputedStyle(target);
              const text = (target.innerText || target.textContent || '').replace(/\s+/g,' ').trim();
              const id = target.id || '';
              const cls = typeof target.className === 'string' ? target.className : '';
              const blob = `${target.tagName || ''} ${id} ${cls}`;
              const decorativeName = /canvas|background|backdrop|particle|noise|scan|glow|progress|\bbar\b|blink|cursor|ambient|spark|star|\bdot\b|grid-line|beam|pulse/i.test(blob);
              const semanticDescendant = !!(target.matches && target.matches('h1,h2,h3,h4,h5,h6,p,li,button,a,label,figcaption,td,th,[role=button]'))
                || !!(target.querySelector && target.querySelector('h1,h2,h3,h4,h5,h6,p,li,button,a,label,figcaption,td,th,[role=button]'));
              const decorativeLikely = decorativeName && !(semanticDescendant && text.length >= 8 && !/^CANVAS$/i.test(target.tagName || ''));
              const areaRatio = r ? (r.width * r.height) / Math.max(1, innerWidth * innerHeight) : 0;
              const rootLike = target === document.body || target === document.documentElement
                || (target.matches && target.matches('.slide,[data-slide],main.deck,.deck-root'))
                || (areaRatio > 0.82 && text.length > 180);
              const semanticForegroundContainer = !!(target.matches && target.matches('.slide.active,[data-slide].active'))
                && semanticDescendant && !decorativeName;
              const structuralAnimationParent = animationTargets.some(other => other !== target && target.contains(other));
              let effectiveOpacity = 1, ancestorVisible = true, node = target;
              while (node && node.nodeType === 1) {
                const ancestorStyle = getComputedStyle(node);
                effectiveOpacity *= Math.max(0, Math.min(1, Number(ancestorStyle.opacity || '1')));
                if (ancestorStyle.display === 'none' || ancestorStyle.visibility === 'hidden') ancestorVisible = false;
                node = node.parentElement;
              }
              const visuallyPresent = !!r && r.width > 2 && r.height > 2
                && r.bottom > 0 && r.right > 0 && r.top < innerHeight && r.left < innerWidth
                && ancestorVisible && effectiveOpacity > 0.02;
              const timing = a.effect && a.effect.getComputedTiming ? a.effect.getComputedTiming() : {};
              return {
                playState: a.playState,
                currentTime: Math.round(Number(a.currentTime || 0)),
                effect: {
                  tag: target.tagName,
                  id,
                  cls,
                  text: text.slice(0,500),
                  bbox: r ? [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)] : null,
                  opacity: Number(style.opacity || '1'),
                  effective_opacity: Number(effectiveOpacity.toFixed(4)),
                  transform: style.transform || 'none',
                  filter: style.filter || 'none',
                  decorative_likely: decorativeLikely,
                  semantic_descendant: semanticDescendant,
                  semantic_foreground_container: semanticForegroundContainer,
                  structural_animation_parent: structuralAnimationParent,
                  root_like: rootLike,
                  area_ratio: Number(areaRatio.toFixed(4)),
                  timing: {
                    delay: Number(timing.delay || 0),
                    duration: Number(timing.duration || 0),
                    endTime: Number(timing.endTime || 0),
                    progress: timing.progress == null ? null : Number(timing.progress),
                    iterations: Number.isFinite(Number(timing.iterations)) ? Number(timing.iterations) : 'infinite'
                  },
                  content_bearing: visuallyPresent && text.length >= 2 && !decorativeLikely && !rootLike && !structuralAnimationParent,
                  visually_present: visuallyPresent
                }
                ,playbackRate: Number(a.playbackRate || 1)
              };
            });
            }"""
        )
    except Exception:
        return []


def is_blocking_content_animation(animation: Mapping[str, Any]) -> bool:


    effect = animation.get("effect") or {}
    text = str(effect.get("text") or "").strip()
    information_bearing = bool(
        effect.get("semantic_foreground_container")
        or (
            text
            and not effect.get("decorative_likely")
            and not effect.get("root_like")
            and not effect.get("structural_animation_parent")
        )
    )
    timing = effect.get("timing") or {}
    try:
        finite = math.isfinite(float(timing.get("endTime")))
    except (TypeError, ValueError):
        finite = False
    return bool(
        information_bearing
        and finite
        and animation.get("playState") in {"running", "pending"}
    )


def classify_replay_evidence_outcome(
    *,
    evidence_valid: bool,
    action_delivered: bool,
    response_accepted: bool,
    confirmed_absent: bool,
) -> str:


    if not evidence_valid:
        return "evaluator_invalid"
    if response_accepted:
        return "scoreable"
    if action_delivered or confirmed_absent:
        return "scoreable_negative"
    return "evaluator_invalid"


def wait_for_content_animation_settle(
    page: Any,
    *,
    initial_wait_ms: int = 1400,
    max_wait_ms: int = 4200,
    poll_ms: int = 120,
) -> Dict[str, Any]:

    started = time.monotonic()
    if initial_wait_ms:
        page.wait_for_timeout(initial_wait_ms)
    stable_rounds = 0
    last_running: List[Dict[str, Any]] = []
    last_signature = ""
    stable_signature = ""
    sample_count = 0
    while (time.monotonic() - started) * 1000 < max_wait_ms:
        sample_count += 1
        animations = active_animation_snapshot(page)
        try:
            content_rows = page.evaluate(
                r"""() => {
                  const visible=el=>{const s=getComputedStyle(el),r=el.getBoundingClientRect();
                    return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||1)>.02
                      &&r.width>innerWidth*.45&&r.height>innerHeight*.45
                      &&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth;};
                  const preferred=[...document.querySelectorAll('.slide.active,[data-slide].active,section.active')]
                    .filter(visible);
                  const fallback=[...document.querySelectorAll('.slide,[data-slide],section')]
                    .filter(el=>visible(el)&&el.getAttribute('aria-hidden')!=='true');
                  const root=preferred.length===1?preferred[0]:(fallback.length===1?fallback[0]:document.body);
                  const ambientOwners=document.getAnimations({subtree:true}).flatMap(animation=>{
                    const target=animation.effect&&animation.effect.target;
                    const timing=animation.effect&&animation.effect.getComputedTiming?animation.effect.getComputedTiming():{};
                    return target&&animation.playState!=='finished'&&!Number.isFinite(Number(timing.endTime))?[target]:[];
                  });
                  const rows=[];
                  for(const el of [root,...root.querySelectorAll('*')]){
                    const own=[...el.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                      .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                    if(!own)continue;
                    const style=getComputedStyle(el),rect=el.getBoundingClientRect();
                    if(style.display==='none'||style.visibility==='hidden'||rect.width<=1||rect.height<=1)continue;
                    const ambientOwned=ambientOwners.some(owner=>owner===el||(owner.contains&&owner.contains(el)));
                    rows.push({
                      key:`${el.id||''}|${typeof el.className==='string'?el.className:''}|${own.slice(0,120)}`,
                      text:own.slice(0,240),
                      bbox:ambientOwned?'ambient-loop':[rect.x,rect.y,rect.width,rect.height].map(value=>Math.round(value*10)/10),
                      opacity:ambientOwned?'ambient-loop':Math.round(Number(style.opacity||1)*1000)/1000,
                      transform:ambientOwned?'ambient-loop':String(style.transform||'none')
                    });
                  }
                  return rows.slice(0,160);
                }"""
            )
        except Exception:
            content_rows = []
        signature = hashlib.sha256(
            json.dumps(content_rows, ensure_ascii=True, sort_keys=True).encode("utf-8")
        ).hexdigest()
        last_running = []
        for animation in animations:
            if is_blocking_content_animation(animation):
                last_running.append(animation)


        if not last_running and signature == last_signature:
            stable_rounds += 1
            stable_signature = signature


            if stable_rounds >= 1:
                break
        else:
            stable_rounds = 0
        last_signature = signature
        page.wait_for_timeout(poll_ms)
    elapsed_ms = round((time.monotonic() - started) * 1000, 1)
    settled = bool(not last_running and stable_rounds >= 1 and stable_signature)
    return {
        "settled": settled,
        "elapsed_ms": elapsed_ms,
        "sample_count": sample_count,
        "remaining_information_bearing_animation_count": len(last_running),
        "bounded_timeout": not settled,
        "content_signature_stable": bool(stable_signature),
        "content_signature": stable_signature or last_signature,
        "policy": "wait_finite_information_bearing_tracks_and_stable_content_geometry_ignore_ambient_loops",
    }


def capture_composite_png(cdp: Any, clip: Mapping[str, Any]) -> bytes:
    payload = cdp.send(
            "Page.captureScreenshot",
            {
                "format": "png",
                "fromSurface": True,
                "captureBeyondViewport": False,
                "clip": {
                    "x": float(clip.get("x", 0)),
                    "y": float(clip.get("y", 0)),
                    "width": float(clip.get("width", config.VIEWPORT["width"])),
                    "height": float(clip.get("height", config.VIEWPORT["height"])),
                    "scale": 1,
                },
            },
        )
    return base64.b64decode(payload.get("data", ""))


def capture_frame(
    page: Any,
    path: Path,
    clip: Dict[str, int],
    label: str,
    *,
    cdp: Any = None,
) -> Dict[str, Any]:
    from dynamic_eval.probe.browser import READ_JS


    state = page.evaluate(READ_JS)
    animations = active_animation_snapshot(page)
    capture_started = time.monotonic()
    if cdp is not None:
        png = capture_composite_png(cdp, clip)
        path.write_bytes(png)
    else:
        png = page.screenshot(path=str(path), clip=clip)
    return {
        "label": label,
        "screenshot": path.name,
        "state": state,
        "active_animations": animations,
        "capture_duration_ms": round((time.monotonic() - capture_started) * 1000, 1),
        "_png": png,
    }


def evidence_surface_summary(
    state: Mapping[str, Any],
    layout: Mapping[str, Any],
) -> Dict[str, Any]:


    text_len = int(state.get("textLen") or len(str(state.get("visibleText") or "")))
    element_count = int(layout.get("element_count") or 0)
    content_surface_count = int(layout.get("content_surface_count") or 0)
    occupied_grid_ratio = float(layout.get("occupied_grid_ratio") or 0.0)
    material = bool(
        text_len >= 80
        or content_surface_count >= 1
        or (element_count >= 8 and occupied_grid_ratio >= 0.2)
    )
    shell_only = bool(
        text_len < 80
        and content_surface_count == 0
        and element_count < 8
        and occupied_grid_ratio < 0.2
    )
    return {
        "text_len": text_len,
        "element_count": element_count,
        "content_surface_count": content_surface_count,
        "occupied_grid_ratio": occupied_grid_ratio,
        "material": material,
        "shell_only": shell_only,
    }


def cross_strategy_surface_consistency(
    entry_pages: Mapping[str, Any],
    interaction_pages: Mapping[str, Any],
) -> Dict[str, Any]:


    contradictions: List[Dict[str, Any]] = []
    checked_pages: List[int] = []
    for page_key, interaction_bucket in interaction_pages.items():
        entry = entry_pages.get(str(page_key))
        if not isinstance(entry, Mapping) or not isinstance(interaction_bucket, Mapping):
            continue
        contracts = interaction_bucket.get("contracts")
        contract_rows = (
            list(contracts.values())
            if isinstance(contracts, Mapping)
            else [interaction_bucket]
        )
        entry_surface = evidence_surface_summary(
            entry.get("terminal_state") or {},
            entry.get("layout_snapshot") or {},
        )
        page_no = int(page_key)
        checked_pages.append(page_no)
        for contract in contract_rows:
            if not isinstance(contract, Mapping):
                continue
            baseline = contract.get("pre_action_surface")
            if not isinstance(baseline, Mapping):
                continue
            interaction_surface = evidence_surface_summary(
                baseline.get("state") or {},
                baseline.get("layout") or {},
            )
            if entry_surface["shell_only"] and interaction_surface["material"]:
                contradictions.append(
                    {
                        "page": page_no,
                        "contract_id": str(
                            contract.get("contract_id")
                            or contract.get("selection_id")
                            or contract.get("strategy_id")
                            or ""
                        ),
                        "entry_surface": entry_surface,
                        "interaction_surface": interaction_surface,
                        "reason": "entry_terminal_shell_but_interaction_baseline_material",
                    }
                )
    return {
        "schema_version": "cross_strategy_surface_consistency_v1",
        "status": "evaluator_invalid" if contradictions else "valid",
        "checked_pages": sorted(set(checked_pages)),
        "contradictions": contradictions,
    }


def page_layout_snapshot(page: Any, *, cdp: Any = None) -> Dict[str, Any]:

    script = r"""
    () => {
      const viewport = {width: innerWidth, height: innerHeight};
      const rows = [];
      const containerIssues = [];
      const contentSurfaces = [];
      const mediaRows = [];
      const semanticSelector = 'h1,h2,h3,h4,h5,h6,p,li,button,a,label,figcaption,td,th,code,pre,svg text,[role=button]';
      for (const el of document.querySelectorAll('body *')) {
        try {
          const s = getComputedStyle(el);
          const r = el.getBoundingClientRect();
          if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity || '1') <= 0.05) continue;
          if (r.width < 4 || r.height < 4) continue;
          const directText = Array.from(el.childNodes || [])
            .filter(node => node.nodeType === Node.TEXT_NODE)
            .map(node => node.textContent || '')
            .join(' ')
            .replace(/\s+/g, ' ')
            .trim();
          const text = (directText || (el.matches(semanticSelector) ? (el.innerText || el.textContent || '') : ''))
            .replace(/\s+/g, ' ')
            .trim();
          if (!text || text.length > 240) continue;
          const cx = Math.max(0, Math.min(innerWidth - 1, r.left + r.width / 2));
          const cy = Math.max(0, Math.min(innerHeight - 1, r.top + r.height / 2));
          const top = document.elementFromPoint(cx, cy);
          const covered = !!top && top !== el && !el.contains(top) && !top.contains(el);
          const fontProbeId = `font-${rows.length + 1}`;
          el.setAttribute('data-eval-font-probe', fontProbeId);
          rows.push({
            tag: el.tagName.toLowerCase(),
            font_probe_id: fontProbeId,
            text_role: /^h[1-6]$/i.test(el.tagName) || parseFloat(s.fontSize || '0') >= 24 ? 'heading' :
              /^(p|li|td|th|figcaption)$/i.test(el.tagName) || text.length >= 20 ? 'body' : 'label',
            text: text.slice(0, 160),
            bbox: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)],
            font_px: Math.round(parseFloat(s.fontSize || '0') * 10) / 10,
            line_height: s.lineHeight,
            declared_font_stack: s.fontFamily || '',
            font_weight: s.fontWeight || '',
            letter_spacing: s.letterSpacing || '',
            font_face_ready: document.fonts ? document.fonts.check(`${s.fontSize} ${s.fontFamily}`, text.slice(0, 24)) : null,
            overflow_viewport: r.left < -1 || r.top < -1 || r.right > innerWidth + 1 || r.bottom > innerHeight + 1,
            center_covered: covered,
            covered_by: covered && top ? {
              tag: top.tagName.toLowerCase(),
              id: top.id || '',
              cls: typeof top.className === 'string' ? top.className.slice(0, 100) : ''
            } : null
          });
          if (rows.length >= 240) break;
        } catch (_) {}
      }
      for (const el of document.querySelectorAll('body *')) {
        try {
          const s = getComputedStyle(el);
          const r = el.getBoundingClientRect();
          if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity || '1') <= 0.05) continue;
          const area = r.width * r.height;
          if (r.width < 40 || r.height < 24 || area < 4000 || area > innerWidth * innerHeight * 0.9) continue;
          const text = (el.innerText || el.textContent || '').replace(/\s+/g, ' ').trim();
          if (text.length < 4) continue;
          const bordered = ['Top','Right','Bottom','Left'].some(side => parseFloat(s[`border${side}Width`] || '0') > 0);
          const bg = s.backgroundColor || '';
          const hasSurface = bordered || (s.boxShadow && s.boxShadow !== 'none') || (bg && bg !== 'transparent' && bg !== 'rgba(0, 0, 0, 0)');
          const overflowViewport = r.left < -1 || r.top < -1 || r.right > innerWidth + 1 || r.bottom > innerHeight + 1;
          if (!hasSurface) continue;
          const edgeGaps = {
            top: Math.round(r.top),
            right: Math.round(innerWidth - r.right),
            bottom: Math.round(innerHeight - r.bottom),
            left: Math.round(r.left)
          };
          const nearEdges = Object.entries(edgeGaps)
            .filter(([, gap]) => gap >= -1 && gap < 18)
            .map(([edge]) => edge);
          if (area <= innerWidth * innerHeight * 0.65) {
            contentSurfaces.push({
              tag: el.tagName.toLowerCase(),
              id: el.id || '',
              cls: typeof el.className === 'string' ? el.className.slice(0, 100) : '',
              text: text.slice(0, 180),
              bbox: [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
              edge_gaps: edgeGaps,
              near_edges: nearEdges,
              overflow_viewport: overflowViewport
            });
          }
          if (!overflowViewport) continue;
          containerIssues.push({
            tag: el.tagName.toLowerCase(),
            id: el.id || '',
            cls: typeof el.className === 'string' ? el.className.slice(0, 100) : '',
            text: text.slice(0, 180),
            bbox: [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
            overflow_viewport: true
          });
          if (containerIssues.length >= 24) break;
        } catch (_) {}
      }
      for (const el of document.querySelectorAll('canvas,img,video,iframe,svg')) {
        try {
          const s = getComputedStyle(el);
          const r = el.getBoundingClientRect();
          if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity || '1') <= 0.05) continue;
          if (r.width < 8 || r.height < 8) continue;
          mediaRows.push({
            tag: el.tagName.toLowerCase(),
            id: el.id || '',
            cls: typeof el.className === 'string' ? el.className.slice(0, 100) : '',
            bbox: [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
            overflow_viewport: r.left < -1 || r.top < -1 || r.right > innerWidth + 1 || r.bottom > innerHeight + 1
          });
          if (mediaRows.length >= 80) break;
        } catch (_) {}
      }
      const textRows = rows.filter(row => row.font_px > 0);
      const geometryRows = [...rows, ...contentSurfaces, ...mediaRows].filter(row => {
        const b=row.bbox||[];
        if (!(b.length===4&&b[2]>0&&b[3]>0&&b[0]<innerWidth&&b[1]<innerHeight&&b[0]+b[2]>0&&b[1]+b[3]>0)) return false;
        const viewportRatio=(b[2]*b[3])/(innerWidth*innerHeight);
        return viewportRatio < 0.88;
      });
      const clippedRects = geometryRows.map(row => {
        const b=row.bbox; const left=Math.max(0,b[0]), top=Math.max(0,b[1]);
        const right=Math.min(innerWidth,b[0]+b[2]), bottom=Math.min(innerHeight,b[1]+b[3]);
        return [left,top,Math.max(0,right-left),Math.max(0,bottom-top)];
      }).filter(b=>b[2]>0&&b[3]>0);
      const bounds = clippedRects.length ? {
        left: Math.round(Math.min(...clippedRects.map(b=>b[0]))),
        top: Math.round(Math.min(...clippedRects.map(b=>b[1]))),
        right: Math.round(Math.max(...clippedRects.map(b=>b[0]+b[2]))),
        bottom: Math.round(Math.max(...clippedRects.map(b=>b[1]+b[3])))
      } : null;
      const cols=8, rowsN=4; let occupied=0; const quadrant=[0,0,0,0];
      for(let gy=0;gy<rowsN;gy++){for(let gx=0;gx<cols;gx++){
        const cell=[gx*innerWidth/cols,gy*innerHeight/rowsN,innerWidth/cols,innerHeight/rowsN];
        const hit=clippedRects.some(b=>Math.min(cell[0]+cell[2],b[0]+b[2])-Math.max(cell[0],b[0])>2&&Math.min(cell[1]+cell[3],b[1]+b[3])-Math.max(cell[1],b[1])>2);
        if(hit){occupied++; quadrant[(gy>=rowsN/2?2:0)+(gx>=cols/2?1:0)]++;}
      }}
      const totalArea=clippedRects.reduce((sum,b)=>sum+b[2]*b[3],0);
      const centroid=totalArea ? [
        Math.round(clippedRects.reduce((sum,b)=>sum+(b[0]+b[2]/2)*b[2]*b[3],0)/totalArea),
        Math.round(clippedRects.reduce((sum,b)=>sum+(b[1]+b[3]/2)*b[2]*b[3],0)/totalArea)
      ] : null;
      const under12 = textRows.filter(row => row.font_px < 12);
      const under10 = textRows.filter(row => row.font_px < 10);
      const longUnder12 = textRows.filter(row => row.font_px < 12 && String(row.text || '').length >= 20);
      const bodyUnder12 = textRows.filter(row => row.font_px < 12 && row.text_role === 'body');
      return {
        schema_version: 'static_layout_probe_v2_content_geometry',
        viewport,
        safe_margin: bounds ? {top:bounds.top,right:innerWidth-bounds.right,bottom:innerHeight-bounds.bottom,left:bounds.left} : null,
        content_bounds: bounds,
        occupied_grid_ratio: Math.round(occupied/(cols*rowsN)*1000)/1000,
        whitespace_grid_ratio: Math.round((1-occupied/(cols*rowsN))*1000)/1000,
        quadrant_density: quadrant.map(value=>Math.round(value/(cols*rowsN/4)*1000)/1000),
        visual_centroid: centroid,
        visual_centroid_offset: centroid ? [centroid[0]-innerWidth/2,centroid[1]-innerHeight/2] : null,
        element_count: rows.length,
        small_text_count: rows.filter(row => row.font_px > 0 && row.font_px < 14).length,
        under_12_text_count: under12.length,
        under_10_text_count: under10.length,
        long_text_under_12_count: longUnder12.length,
        body_text_under_12_count: bodyUnder12.length,
        under_12_text_ratio: textRows.length ? Math.round(under12.length / textRows.length * 1000) / 1000 : 0,
        overflow_count: rows.filter(row => row.overflow_viewport).length,
        container_overflow_count: containerIssues.length,
        content_surface_count: contentSurfaces.length,
        content_surface_edge_count: contentSurfaces.filter(row => row.near_edges.length > 0).length,
        media_overflow_count: mediaRows.filter(row => row.overflow_viewport).length,
        center_covered_count: rows.filter(row => row.center_covered).length,
        issues: rows.filter(row => row.overflow_viewport || row.center_covered || (row.font_px > 0 && row.font_px < 12)).slice(0, 24),
        container_issues: containerIssues,
        content_surface_edge_issues: contentSurfaces.filter(row => row.near_edges.length > 0).slice(0, 24),
        content_surfaces: contentSurfaces.slice(0, 80),
        media_issues: mediaRows.filter(row => row.overflow_viewport).slice(0, 24),
        media_elements: mediaRows,
        elements: rows
      };
    }
    """
    try:
        snapshot = page.evaluate(script)
        if cdp is not None:
            try:
                cdp.send("DOM.enable")
                cdp.send("CSS.enable")
                root = cdp.send("DOM.getDocument", {"depth": 0}).get("root") or {}
                root_id = root.get("nodeId")
                font_rows = []
                for row in (snapshot.get("elements") or [])[:24]:
                    probe_id = str(row.get("font_probe_id") or "")
                    if not probe_id or not root_id:
                        continue
                    node_id = cdp.send(
                        "DOM.querySelector",
                        {"nodeId": root_id, "selector": f'[data-eval-font-probe="{probe_id}"]'},
                    ).get("nodeId")
                    if not node_id:
                        continue
                    fonts = cdp.send("CSS.getPlatformFontsForNode", {"nodeId": node_id}).get("fonts") or []
                    resolved = [
                        {
                            "family": font.get("familyName"),
                            "glyph_count": font.get("glyphCount"),
                            "custom": font.get("isCustomFont"),
                        }
                        for font in fonts
                    ]
                    row["actual_glyph_fonts"] = resolved
                    font_rows.append(
                        {
                            "font_probe_id": probe_id,
                            "declared_font_stack": row.get("declared_font_stack"),
                            "font_face_ready": row.get("font_face_ready"),
                            "actual_glyph_fonts": resolved,
                        }
                    )
                snapshot["font_resolution"] = {
                    "source": "cdp_css_getPlatformFontsForNode",
                    "sample_count": len(font_rows),
                    "samples": font_rows,
                }
            except Exception as exc:
                snapshot["font_resolution"] = {
                    "source": "cdp_css_getPlatformFontsForNode",
                    "probe_error": f"{type(exc).__name__}: {exc}",
                    "samples": [],
                }
            finally:
                try:
                    page.evaluate("() => document.querySelectorAll('[data-eval-font-probe]').forEach(el => el.removeAttribute('data-eval-font-probe'))")
                except Exception:
                    pass
        return snapshot
    except Exception as exc:
        return {"probe_error": f"{type(exc).__name__}: {exc}"}


def control_inventory(page: Any) -> List[Dict[str, Any]]:
    js = r"""
    () => {
      const visible = el => {
        const s = getComputedStyle(el);
        const r = el.getBoundingClientRect();
        return s.display !== 'none' && s.visibility !== 'hidden' && Number(s.opacity || '1') > 0.05 &&
          r.width > 8 && r.height > 8 && r.bottom > 0 && r.top < innerHeight && r.right > 0 && r.left < innerWidth;
      };
      const out = [];
      const selectors = 'button,[role=button],a,[onclick],[data-step],[data-action],[data-target],.step,.step-btn,.btn,.control,.replay,.reset';
      for (const el of document.querySelectorAll(selectors)) {
        if (!visible(el)) continue;
        const r = el.getBoundingClientRect();
        const s = getComputedStyle(el);
        out.push({
          tag: el.tagName.toLowerCase(),
          text: (el.innerText || el.textContent || el.getAttribute('aria-label') || '').replace(/\s+/g,' ').trim().slice(0,80),
          name: [el.id || '', typeof el.className === 'string' ? el.className : '', el.getAttribute('data-action') || '', el.getAttribute('data-step') || ''].join(' ').trim().slice(0,140),
          bbox: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)],
          disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
          cursor: s.cursor || ''
        });
        if (out.length >= 80) break;
      }
      return out;
    }
    """
    try:
        return page.evaluate(js)
    except Exception:
        return []


ADVANCE_CONTROL_RE = re.compile(
    r"(下一步|继续|下一条|下一个|推进|前进|开始|播放|step|next|continue|advance|proceed|play|start)",
    re.I,
)
RESET_CONTROL_RE = re.compile(r"(重来|重播|重置|重新|复位|reset|replay|restart|again)", re.I)
PAGE_NAV_TEXT_RE = re.compile(r"^\s*(?:<|>|←|→|‹|›|上一页|下一页|prev(?:ious)?|next page|page\s*\d+|\d+\s*/\s*\d+)\s*$", re.I)
PAGE_NAV_CLASS_RE = re.compile(r"\b(nav|pager|pagination|page[-_ ]?(?:btn|button|nav|dot|control)|prev[-_ ]?page|next[-_ ]?page|slide[-_ ]?nav)\b", re.I)


def control_blob(cand: Dict[str, Any]) -> str:
    return f"{cand.get('text','')} {cand.get('name','')}".strip()


def manual_step_role(cand: Dict[str, Any]) -> str:
    blob = control_blob(cand)
    if cand.get("disabled"):
        return "disabled"
    if RESET_CONTROL_RE.search(blob):
        return "reset"
    if ADVANCE_CONTROL_RE.search(blob):
        return "advance"
    name = str(cand.get("name") or "").lower()
    text = str(cand.get("text") or "").lower()
    if "data-step" in name or re.search(r"\bstep[-_ ]?\d+\b", name) or re.search(r"\b(step|步骤)\s*\d+\b", text):
        return "step_node"
    return ""


def manual_step_nav_like(cand: Dict[str, Any]) -> bool:

    role = manual_step_role(cand)
    text = str(cand.get("text") or "").strip()
    name = str(cand.get("name") or "").strip()
    bbox = cand.get("bbox") or [0, 0, 0, 0]

    if PAGE_NAV_TEXT_RE.fullmatch(text) and role not in {"advance", "step_node"}:
        return True


    if PAGE_NAV_CLASS_RE.search(name) and role == "":
        return True
    area = max(0, int(bbox[2])) * max(0, int(bbox[3]))
    if area <= 900 and (bbox[1] > 620 or bbox[0] < 60 or bbox[0] > 1200) and role == "":
        return True
    return False


def ranked_manual_step_controls(page: Any) -> List[Dict[str, Any]]:
    controls = []
    for cand in control_inventory(page):
        row = dict(cand)
        row["manual_role"] = manual_step_role(row)
        row["nav_like"] = manual_step_nav_like(row)
        if row["nav_like"]:
            continue


        if row["manual_role"] or row.get("tag") == "button" or row.get("role") == "button" or row.get("text"):
            controls.append(row)

    def priority(row: Dict[str, Any]) -> Tuple[int, int, int]:
        role = row.get("manual_role") or ""
        role_rank = {"advance": 0, "step_node": 1, "reset": 4, "disabled": 8, "": 5}.get(role, 5)
        bbox = row.get("bbox") or [0, 0, 0, 0]
        area = max(0, int(bbox[2])) * max(0, int(bbox[3]))
        text_bonus = 0 if row.get("text") else 1
        return role_rank, text_bonus, -area

    return sorted(controls, key=priority)[:40]


def manual_step_search_coverage(
    page: Any,
    *,
    page_verified: bool,
    advance_controls: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:


    surface = page.evaluate(
        r"""() => {
          const root=document.querySelector('.slide.active,section.active,[data-slide].active')||document.body;
          const visible=el=>{
            const s=getComputedStyle(el),r=el.getBoundingClientRect();
            return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||1)>.05
              &&r.width>8&&r.height>8&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth;
          };
          const unknown=[...root.querySelectorAll('canvas,svg')].some(el=>{
            if(!visible(el))return false;
            const s=getComputedStyle(el);
            const listeners=el.getAttribute('data-eval-listeners')||'';
            return s.pointerEvents!=='none'&&(s.cursor==='pointer'||/(click|pointerdown|mousedown)/.test(listeners));
          });
          const controls=[...root.querySelectorAll('button,[role=button],a,[onclick],[data-action],[data-step],[data-phase],input')];
          const stepLike=controls.filter(el=>{
            const blob=[el.innerText||el.textContent||'',el.getAttribute('aria-label')||'',el.id||'',typeof el.className==='string'?el.className:'',el.getAttribute('data-action')||''].join(' ');
            return /(next|continue|advance|proceed|step|stage|phase|下一|继续|推进|步骤|阶段)/i.test(blob);
          });
          const visibleStepLike=stepLike.filter(visible);
          const hiddenStepLike=stepLike.filter(el=>!visible(el));
          const source=root.innerHTML||'';
          return {
            unknown_visual_surface_present:unknown,
            source_behavior_present:visibleStepLike.length>0||(stepLike.length===0&&/(next|continue|advance|proceed|下一|继续|推进)/i.test(source)),
            visible_step_candidate_count:visibleStepLike.length,
            known_unusable_step_candidate_count:hiddenStepLike.length
          };
        }"""
    )
    unknown_surface = bool(surface.get("unknown_visual_surface_present"))
    source_behavior = bool(advance_controls or surface.get("source_behavior_present"))
    return {
        "page_accessible": bool(page_verified),
        "dom_aria_text_candidates": True,
        "event_listener_inventory": True,
        "bbox_cursor_hit_test": True,
        "source_behavior_inventory": True,
        "visual_surface_inventory": True,
        "locator_completed_without_error": True,
        "unknown_visual_surface_present": unknown_surface,
        "source_behavior_present": source_behavior,
        "visible_step_candidate_count": int(surface.get("visible_step_candidate_count") or 0),
        "known_unusable_candidate_count": int(
            surface.get("known_unusable_step_candidate_count") or 0
        ),
        "exhaustive_for_confirmed_absence": bool(
            page_verified and not advance_controls and not unknown_surface and not source_behavior
        ),
    }


def declared_advance_controls(
    controls: List[Dict[str, Any]],
    trigger_targets: List[str],
) -> List[Dict[str, Any]]:
    enabled = [
        row
        for row in controls
        if row.get("manual_role") in {"advance", "step_node"} and not row.get("disabled")
    ]
    if not trigger_targets:
        return enabled
    normalized_targets = [
        re.sub(r"\s+", "", str(value).lower())
        for value in trigger_targets
        if str(value).strip()
    ]
    exact = [
        row
        for row in enabled
        if any(target in re.sub(r"\s+", "", control_blob(row).lower()) for target in normalized_targets)
    ]
    if exact:
        return exact


    progression_contract = any(
        re.search(r"下一|继续|推进|next|continue|advance|proceed", target, re.I)
        for target in trigger_targets
    )
    if progression_contract:
        return [row for row in enabled if row.get("manual_role") == "advance"]
    return enabled


def state_signature(state: Dict[str, Any]) -> str:
    text = re.sub(r"\s+", " ", str(state.get("visibleText") or "")).strip()
    process_dom = str(state.get("processDomState") or "")

    return f"{text[:1200]} || ind={state.get('ind')} || process_dom={process_dom[:5000]}"


def semantic_process_signature(state: Dict[str, Any], *, include_target_visibility: bool = True) -> str:

    try:
        rows = json.loads(str(state.get("processDomState") or "[]"))
    except (TypeError, ValueError, json.JSONDecodeError):
        rows = []
    semantic_rows: List[Dict[str, Any]] = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        cls = str(row.get("cls") or "")
        data = row.get("data") if isinstance(row.get("data"), dict) else {}
        attrs = row.get("attrs") if isinstance(row.get("attrs"), dict) else {}
        interactive_text = str(row.get("text") or "").strip()
        if not (data or attrs or row.get("disabled") or interactive_text):
            continue
        semantic_rows.append(
            {
                "tag": row.get("tag"),
                "id": row.get("id"),
                "text": interactive_text,
                "data": data,
                "attrs": attrs,
                "disabled": bool(row.get("disabled")),
            }
        )
    target_states = []
    for row in state.get("targetVisibility", []) or [] if include_target_visibility else []:
        if not isinstance(row, dict):
            continue
        target_states.append(
            {
                "target": row.get("target"),
                "present": bool(row.get("present")),
                "readable": bool(row.get("readable")),
                "emphasized": bool(row.get("emphasized")),
            }
        )
    return json.dumps(
        {"ind": state.get("ind"), "rows": semantic_rows[:220], "target_states": target_states[:120]},
        ensure_ascii=False,
        sort_keys=True,
    )


def process_auto_advanced_without_input(
    *,
    post_settle_change: bool,
    navigation_only: bool,
) -> bool:


    return bool(post_settle_change and not navigation_only)


def action_changed(before_state: Dict[str, Any], after_state: Dict[str, Any], delta: float) -> bool:
    if state_signature(before_state) != state_signature(after_state):
        return True
    if abs(int(after_state.get("textLen") or 0) - int(before_state.get("textLen") or 0)) > 3:
        return True
    return delta >= 0.003


def is_deck_navigation(before_state: Dict[str, Any], after_state: Dict[str, Any]) -> bool:
    return page_identity_changed(before_state, after_state)


class EvidenceResourceCache:


    def __init__(self, cache_root: Optional[Path] = None) -> None:
        self.cache_root = cache_root.resolve() if cache_root else None
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.failures: List[Dict[str, str]] = []
        if self.cache_root is not None:
            self.cache_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _cache_key(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def _paths(self, url: str) -> Tuple[Path, Path]:
        assert self.cache_root is not None
        key = self._cache_key(url)
        return self.cache_root / f"{key}.json", self.cache_root / f"{key}.body"

    def _read_disk(self, url: str) -> Optional[Dict[str, Any]]:
        if self.cache_root is None:
            return None
        metadata_path, body_path = self._paths(url)
        if not metadata_path.is_file() or not body_path.is_file():
            return None
        try:
            metadata = read_json(metadata_path)
            body = body_path.read_bytes()
        except (OSError, ValueError, json.JSONDecodeError):
            return None
        if metadata.get("url") != url or metadata.get("sha256") != hashlib.sha256(body).hexdigest():
            return None
        return {**metadata, "body": body, "source": "shared_disk_cache"}

    def _write_disk(self, entry: Mapping[str, Any]) -> None:
        if self.cache_root is None:
            return
        metadata_path, body_path = self._paths(str(entry["url"]))
        if metadata_path.is_file() and body_path.is_file():
            return
        body = bytes(entry["body"])
        metadata = {key: value for key, value in entry.items() if key not in {"body", "source"}}
        token = f"{os.getpid()}-{time.monotonic_ns()}"
        body_tmp = body_path.with_name(f".{body_path.name}.{token}.tmp")
        metadata_tmp = metadata_path.with_name(f".{metadata_path.name}.{token}.tmp")
        body_tmp.write_bytes(body)
        metadata_tmp.write_text(json.dumps(metadata, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        try:
            os.replace(body_tmp, body_path)
            os.replace(metadata_tmp, metadata_path)
        finally:
            body_tmp.unlink(missing_ok=True)
            metadata_tmp.unlink(missing_ok=True)

    def _load(self, url: str) -> Optional[Dict[str, Any]]:
        return self.entries.get(url) or self._read_disk(url)

    def _store_response(self, url: str, resource_type: str, response: Any) -> Dict[str, Any]:
        body = bytes(response.body())
        headers = {
            str(key): str(value)
            for key, value in dict(response.headers).items()
            if str(key).lower() not in {"content-encoding", "content-length", "transfer-encoding"}
        }
        entry = {
            "url": url,
            "resource_type": resource_type,
            "status": int(response.status),
            "headers": headers,
            "bytes": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
            "body": body,
            "source": "network_fetch",
        }
        self.entries[url] = entry
        self._write_disk(entry)
        return entry

    @staticmethod
    def _response_error(response: Any, resource_type: str) -> str:
        status = int(response.status)
        content_type = str(dict(response.headers).get("content-type") or "").lower()
        if not 200 <= status < 300:
            return f"http_status_{status}"
        if resource_type in {"script", "stylesheet", "font"} and "text/html" in content_type:
            return f"invalid_{resource_type}_content_type:{content_type}"
        return ""

    def handle(self, route: Any) -> None:
        request = route.request
        url = str(request.url)
        resource_type = str(request.resource_type or "")
        if urlsplit(url).hostname == "fonts.googleapis.com" and resource_type == "stylesheet":
            body = LOCAL_GOOGLE_FONTS_CSS
            entry = {
                "url": url,
                "resource_type": resource_type,
                "status": 200,
                "headers": {"content-type": "text/css; charset=utf-8"},
                "bytes": len(body),
                "sha256": hashlib.sha256(body).hexdigest(),
                "body": body,
                "source": "installed_local_font_css",
            }
            self.entries[url] = entry
            route.fulfill(status=200, headers=entry["headers"], body=body)
            return
        if (
            str(request.method or "GET").upper() != "GET"
            or not url.startswith(("http://", "https://"))
            or urlsplit(url).hostname in {"127.0.0.1", "localhost", "::1"}
            or resource_type not in EVIDENCE_RESOURCE_CACHE_TYPES
        ):
            route.continue_()
            return
        entry = self._load(url)
        if entry is None:
            fetch_error: Optional[Exception] = None
            for attempt in range(2):
                try:
                    response = route.fetch(timeout=30_000)
                    response_error = self._response_error(response, resource_type)
                    if response_error:
                        raise RuntimeError(response_error)
                    entry = self._store_response(url, resource_type, response)
                    fetch_error = None
                    break
                except Exception as exc:
                    fetch_error = exc
                    if attempt == 0:
                        time.sleep(0.2)
            if entry is None:
                assert fetch_error is not None
                self.failures.append(
                    {
                        "url": url,
                        "resource_type": resource_type,
                        "error": f"{type(fetch_error).__name__}: {str(fetch_error)[:240]}",
                    }
                )
                route.abort("failed")
                return
        else:
            self.entries[url] = entry
        route.fulfill(
            status=int(entry["status"]),
            headers=dict(entry.get("headers") or {}),
            body=bytes(entry["body"]),
        )

    def install(self, context: Any) -> None:
        context.route("**/*", self.handle)

    def manifest(self) -> Dict[str, Any]:
        rows = [
            {
                key: value
                for key, value in entry.items()
                if key not in {"body", "source"}
            }
            | {"source": entry.get("source")}
            for entry in self.entries.values()
        ]
        rows.sort(key=lambda row: str(row["url"]))
        return {
            "version": EVIDENCE_RESOURCE_CACHE_POLICY_VERSION,
            "cache_root": str(self.cache_root) if self.cache_root else "",
            "cacheable_resource_types": sorted(EVIDENCE_RESOURCE_CACHE_TYPES),
            "entries": rows,
            "failures": list(self.failures),
        }


class _QuietDeckRequestHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, _format: str, *_args: object) -> None:
        return None


class EvidenceDeckServer:


    def __init__(self, deck_path: Path) -> None:
        self.deck_path = deck_path.resolve()
        handler = functools.partial(
            _QuietDeckRequestHandler,
            directory=str(self.deck_path.parent),
        )
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            name=f"novapptbench-deck-{self.server.server_port}",
            daemon=True,
        )

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/{quote(self.deck_path.name)}"

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)


def reload_evidence_document(
    page: Any,
    *,
    expected_url: str,
    timeout_ms: int = EVIDENCE_DOCUMENT_RELOAD_TIMEOUT_MS,
) -> Dict[str, Any]:


    def readiness_snapshot() -> Dict[str, Any] | None:
        reached_url = str(getattr(page, "url", ""))
        if reached_url.split("#", 1)[0] != expected_url.split("#", 1)[0]:
            return None
        try:
            return dict(page.evaluate(
                """() => {
                  const body = document.body;
                  const roots = body ? [...body.querySelectorAll(
                    '.slide, [data-slide], section, main, [role="main"], canvas, svg, h1, h2'
                  )] : [];
                  const visibleRoots = roots.filter(el => {
                    const rect = el.getBoundingClientRect();
                    const style = getComputedStyle(el);
                    return rect.width > 8 && rect.height > 8 &&
                      style.display !== 'none' && style.visibility !== 'hidden';
                  }).length;
                  return {
                    ready_state: document.readyState,
                    body_exists: Boolean(body),
                    body_child_count: body ? body.children.length : 0,
                    body_text_length: body ? (body.innerText || '').trim().length : 0,
                    document_html_length: document.documentElement
                      ? document.documentElement.outerHTML.length : 0,
                    semantic_root_count: roots.length,
                    visible_semantic_root_count: visibleRoots
                  };
                }"""
            ))
        except Exception:
            return None

    def is_material(snapshot: Dict[str, Any] | None) -> bool:
        return bool(
            snapshot
            and snapshot.get("body_exists")
            and int(snapshot.get("body_child_count") or 0) > 0
            and int(snapshot.get("document_html_length") or 0) >= 1_000
            and (
                int(snapshot.get("body_text_length") or 0) > 0
                or int(snapshot.get("visible_semantic_root_count") or 0) > 0
            )
        )

    def stop_material_document(
        *,
        snapshot: Dict[str, Any],
        reason: str,
        attempts: int,
        initial_error: Exception,
    ) -> Dict[str, Any]:
        page.evaluate("() => window.stop()")
        return {
            "recovered": True,
            "url": str(getattr(page, "url", "")),
            "reason": reason,
            "timeout_ms": timeout_ms,
            "navigation_attempts": attempts,
            "initial_timeout": {
                "type": type(initial_error).__name__,
                "message": str(initial_error)[:500],
            },
            "readiness_snapshot": snapshot,
        }

    current_url = str(getattr(page, "url", ""))
    if current_url.split("#", 1)[0] == expected_url.split("#", 1)[0]:
        page.set_content(
            "<!doctype html><html><head></head><body></body></html>",
            wait_until="domcontentloaded",
            timeout=5_000,
        )
    try:
        page.goto(expected_url, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as exc:
        exc_name = type(exc).__name__


        interrupted = "interrupted by another navigation" in str(exc)
        if exc_name != "TimeoutError" and not interrupted:
            raise
        if interrupted:
            for _settle in range(8):
                try:
                    page.wait_for_timeout(1_000)
                except Exception:
                    break
                if is_material(readiness_snapshot()):
                    break
        snapshot = readiness_snapshot()
        if is_material(snapshot):
            try:
                return stop_material_document(
                    snapshot=snapshot or {},
                    reason="domcontentloaded_timeout_material_document_ready",
                    attempts=1,
                    initial_error=exc,
                )
            except Exception:
                raise exc


        try:
            page.goto("about:blank", wait_until="commit", timeout=min(15_000, timeout_ms))
        except Exception as reset_exc:
            if type(reset_exc).__name__ != "TimeoutError":
                raise


            try:
                page.wait_for_timeout(500)
            except Exception:
                pass
        try:
            page.goto(expected_url, wait_until="domcontentloaded", timeout=timeout_ms)
        except Exception as retry_exc:
            retry_interrupted = "interrupted by another navigation" in str(retry_exc)
            if type(retry_exc).__name__ != "TimeoutError" and not retry_interrupted:
                raise
            if retry_interrupted:
                for _settle in range(8):
                    try:
                        page.wait_for_timeout(1_000)
                    except Exception:
                        break
                    if is_material(readiness_snapshot()):
                        break
            retry_snapshot = readiness_snapshot()
            if not is_material(retry_snapshot):
                raise retry_exc
            try:
                return stop_material_document(
                    snapshot=retry_snapshot or {},
                    reason="fresh_document_retry_timeout_material_document_ready",
                    attempts=2,
                    initial_error=exc,
                )
            except Exception:
                raise retry_exc
        return {
            "recovered": True,
            "url": str(getattr(page, "url", "")),
            "reason": "fresh_document_retry_succeeded",
            "timeout_ms": timeout_ms,
            "navigation_attempts": 2,
            "initial_timeout": {
                "type": type(exc).__name__,
                "message": str(exc)[:500],
            },
            "initial_readiness_snapshot": snapshot,
        }
    return {"recovered": False, "url": str(page.url)}


def probe_deck(
    deck_path: Path,
    out_dir: Path,
    case: Dict[str, Any],
    model_key: str,
    *,
    probe_role: str = "all",
) -> Dict[str, Any]:
    from playwright.sync_api import sync_playwright

    from dynamic_eval.probe.browser import (
        DIRECT_NAV_JS,
        ERRS_JS,
        READ_JS,
        clip,
        emit_runtime_sidecar,
        infer_forward_key,
        launch_browser,
        nav_to_page,
        new_context,
        press_nav_key,
        read_page_indicator,
        runtime_context_summary,
    )
    from dynamic_eval.probe.interaction import pillar2_interaction

    if probe_role not in PROBE_ROLES:
        raise ValueError(f"unsupported probe role: {probe_role}")
    config.ensure_runtime_env()
    screenshots_dir = out_dir / "screenshots"
    probes_dir = out_dir / "probes"
    screenshots_dir.mkdir(parents=True, exist_ok=True)
    probes_dir.mkdir(parents=True, exist_ok=True)

    checklist = case["checklist"]
    registry = case.get("strategy_registry", {})
    deck_sha256 = hashlib.sha256(deck_path.read_bytes()).hexdigest()
    deck_server = EvidenceDeckServer(deck_path)
    deck_server.start()
    deck_url = deck_server.url
    reload_recoveries: List[Dict[str, Any]] = []
    page_count = int(case["metadata"].get("page_count", 4))
    entry_contracts_by_page = declared_selection_contracts(
        case,
        strategy_prefixes=("animation.entry",),
    )
    entry_targets_by_page: Dict[int, List[str]] = {}
    for page_group in checklist.get("page_checklists", []) or []:
        page_no = int(page_group.get("page") or 0)
        targets: List[str] = []
        for item in page_group.get("items", []) or []:
            structured = item.get("structured") or {}
            if item.get("kind") == "entry_animation" or (
                item.get("kind") == "process_motion"
                and str(structured.get("trigger") or "") == "auto_staged_after_page_enter"
            ):
                for value in structured.get("response_targets") or structured.get("target_objects") or []:
                    text = str(value).strip()
                    if text and text not in targets:
                        targets.append(text)
        if targets:
            entry_targets_by_page[page_no] = targets
    episodes = compile_episodes(checklist)
    write_json(
        probes_dir / "episodes.json",
        {
            "case_id": case["metadata"]["case_id"],
            "model": model_key,
            "strategy_registry": repo_rel(DEFAULT_STRATEGY_REGISTRY) if DEFAULT_STRATEGY_REGISTRY.exists() else "",
            "episodes": [
                {**ep, "strategy": strategy_short(registry, str(ep.get("strategy_id") or ""))}
                for ep in episodes
            ],
        },
    )

    console_messages: List[str] = []
    page_errors: List[str] = []
    entry_trace: Dict[str, Any] = {"pages": {}}
    navigation_trace: Dict[str, Any] = {"pages": []}
    continuous_trace: Dict[str, Any] = {"pages": {}}
    process_trace: Dict[str, Any] = {"pages": {}}
    interaction_trace: Dict[str, Any] = {"pages": {}}
    motion_semantics_trace: Dict[str, Any] = {
        "trace_schema_version": MOTION_SEMANTICS_TRACE_VERSION,
        "dispatch_schema_version": MOTION_SEMANTICS_DISPATCH_VERSION,
        "resolver_schema_version": MOTION_SEMANTICS_RESOLVER_VERSION,
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "contracts": {},
        "pages": {},
    }
    temporal_video_enabled = os.environ.get("DYNAMIC_EVAL_TEMPORAL_VIDEO", "1") != "0"
    wysiwyg_full_page_only = (
        os.environ.get("DYNAMIC_EVAL_WYSIWYG_FULL_PAGE_ONLY", "1") != "0"
    )
    temporal_video_fps = VIDEO_FPS
    temporal_video_duration_s = ENTRY_VIDEO_DURATION_S
    interaction_video_fps = VIDEO_FPS
    probe_environment: Dict[str, Any] = {
        "viewport": config.VIEWPORT,
        "device_scale_factor": 1,
        "locale": "en-US",
        "timezone": "UTC",
        "chromium_executable": os.environ.get("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", ""),
        "entry_evidence_protocol_version": "entry_episode_v23_target_composite_4s_6fps",
        "temporal_media_policy_version": TEMPORAL_MEDIA_POLICY_VERSION,
        "motion_semantics_trace_version": MOTION_SEMANTICS_TRACE_VERSION,
        "motion_semantics_resolver_version": MOTION_SEMANTICS_RESOLVER_VERSION,
        "probe_role": probe_role,
        "document_navigation_policy": {
            "version": EVIDENCE_DOCUMENT_NAVIGATION_POLICY_VERSION,
            "initial_wait_until": "domcontentloaded_or_verified_material_document",
            "initial_timeout_ms": EVIDENCE_DOCUMENT_INITIAL_TIMEOUT_MS,
            "reload_readiness": "blank_set_content_then_local_goto_verified_material_document",
            "reload_timeout_ms": EVIDENCE_DOCUMENT_RELOAD_TIMEOUT_MS,
            "remote_scripts_preserved": True,
            "cacheable_remote_render_assets": sorted(EVIDENCE_RESOURCE_CACHE_TYPES),
            "document_transport": "read_only_loopback_http",
            "source_deck_sha256": deck_sha256,
            "entry_capture": "initial_load_then_in_document_reentry",
        },
        "resource_cache": {},
        "reload_recoveries": reload_recoveries,
        "formal_media": {
            "wysiwyg_full_page_only": wysiwyg_full_page_only,
            "target_roi_attached_to_judge": False,
            "direct_dom_slide_activation_allowed": False,
        },
        "temporal_video": {
            "enabled": temporal_video_enabled,
            "fps": temporal_video_fps,
            "duration_s": temporal_video_duration_s,
            "codec": "h264/yuv420p",
            "same_episode_as_dom_timeline": True,
            "environment_fps_override_allowed": False,
        },
        "interaction_video": {
            "enabled": temporal_video_enabled,
            "fps": interaction_video_fps,
            "codec": "h264/yuv420p",
            "scope": "one complete declared interaction contract",
            "paired_with": ["timestamped keyframes", "DOM/action trace"],
            "environment_fps_override_allowed": False,
        },
    }

    with sync_playwright() as p:
        browser = launch_browser(p, headless=True)
        probe_environment.update(runtime_context_summary(browser))
        probe_environment["browser_version"] = browser.version
        try:
            ctx = new_context(browser)
            emit_runtime_sidecar(browser, deck_path)
            resource_cache_root_raw = os.environ.get("DYNAMIC_EVAL_RESOURCE_CACHE_ROOT", "").strip()
            resource_cache = EvidenceResourceCache(
                Path(resource_cache_root_raw) if resource_cache_root_raw else None
            )
            resource_cache.install(ctx)
            page = ctx.new_page()

            playwright_default_timeout_ms = int(
                os.environ.get("NOVAPPTBENCH_PLAYWRIGHT_DEFAULT_TIMEOUT_MS", "15000")
            )
            page.set_default_timeout(playwright_default_timeout_ms)
            cdp = ctx.new_cdp_session(page)
            cdp.send("Performance.enable", {"timeDomain": "timeTicks"})
            page.on("console", lambda msg: console_messages.append(f"{msg.type}: {msg.text}"[:500]))
            page.on("pageerror", lambda exc: page_errors.append(str(exc)[:500]))
            initial_recovery = reload_evidence_document(
                page,
                expected_url=deck_url,
                timeout_ms=EVIDENCE_DOCUMENT_INITIAL_TIMEOUT_MS,
            )
            if initial_recovery.get("recovered"):
                reload_recoveries.append({"context": "initial_load", **initial_recovery})
            page.wait_for_timeout(500)
            vp_clip = clip()

            def replace_probe_context(*, episode: str, page_no: int) -> Dict[str, Any]:


                nonlocal ctx, page, cdp, vp_clip
                try:
                    ctx.close()
                except Exception:
                    pass
                ctx = new_context(browser)
                resource_cache.install(ctx)
                page = ctx.new_page()
                page.set_default_timeout(playwright_default_timeout_ms)
                cdp = ctx.new_cdp_session(page)
                cdp.send("Performance.enable", {"timeDomain": "timeTicks"})
                page.on(
                    "console",
                    lambda msg: console_messages.append(f"{msg.type}: {msg.text}"[:500]),
                )
                page.on("pageerror", lambda exc: page_errors.append(str(exc)[:500]))
                recovery = reload_evidence_document(
                    page,
                    expected_url=deck_url,
                    timeout_ms=EVIDENCE_DOCUMENT_INITIAL_TIMEOUT_MS,
                )
                page.wait_for_timeout(500)
                vp_clip = clip()
                receipt = {
                    "context": "context_destroyed_fresh_episode_retry",
                    "episode": episode,
                    "page": page_no,
                    "old_page_cdp_discarded": True,
                    "fresh_context_created": True,
                    **recovery,
                }
                reload_recoveries.append(receipt)
                return receipt

            def entry_target_visibility(page_no: int) -> List[Dict[str, Any]]:
                targets = entry_targets_by_page.get(page_no, [])
                if not targets:
                    return []
                try:
                    return list(page.evaluate(
                        r"""targets => {
                          const norm=value=>String(value||'').replace(/\s+/g,'').toLowerCase();
                          const viewportArea=Math.max(1,innerWidth*innerHeight);
                          const activeRoot=document.querySelector('.slide.active,[data-slide].active,section.active,[aria-hidden="false"]')||document.body;
                          const effectiveState=el=>{
                            let node=el,opacity=1,visible=true;
                            while(node&&node.nodeType===1){
                              const s=getComputedStyle(node);
                              opacity*=Math.max(0,Math.min(1,Number(s.opacity||1)));
                              if(s.display==='none'||s.visibility==='hidden') visible=false;
                              node=node.parentElement;
                            }
                            return {opacity,visible};
                          };
                          const rows=[];
                          for(const target of targets){
                            const wanted=norm(target);
                            const candidates=[...activeRoot.querySelectorAll('*')].filter(el=>{
                              const text=norm(el.innerText||el.textContent||'');
                              const r=el.getBoundingClientRect();
                              return wanted&&text.includes(wanted)&&r.width>4&&r.height>4&&r.width*r.height<viewportArea*.85;
                            }).sort((a,b)=>{
                              const ta=norm(a.innerText||a.textContent||''),tb=norm(b.innerText||b.textContent||'');
                              const exactA=ta===wanted?0:1,exactB=tb===wanted?0:1;
                              const ra=a.getBoundingClientRect(),rb=b.getBoundingClientRect();
                              const va=effectiveState(a),vb=effectiveState(b);
                              return exactA-exactB||Number(vb.visible)-Number(va.visible)||ra.width*ra.height-rb.width*rb.height;
                            });
                            const el=candidates[0];
                            if(!el){rows.push({target,located:false,visible:false});continue;}
                            const r=el.getBoundingClientRect(),state=effectiveState(el);
                            rows.push({
                              target,located:true,visible:state.visible&&state.opacity>.05&&r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth,
                              opacity:Math.round(state.opacity*1000)/1000,
                              bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
                              text:(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,180)
                            });
                          }
                          return rows;
                        }""",
                        targets,
                    ))
                except Exception as exc:
                    if is_context_destroyed_error(exc):
                        raise
                    return []

            def enter_for_entry(
                page_no: int,
                *,
                fresh_document: bool = True,
                recorder: TemporalScreencast | None = None,
                direct_activation: bool = False,
            ) -> Dict[str, Any]:

                reload_trigger_wall = time.monotonic()
                identity_watch_script_id: Optional[str] = None
                if fresh_document and recorder is not None:
                    identity_watch_script_id = str(
                        cdp.send(
                            "Page.addScriptToEvaluateOnNewDocument",
                            {"source": entry_identity_watch_source(page_no)},
                        ).get("identifier")
                        or ""
                    )
                if fresh_document or str(getattr(page, "url", "")).split("#", 1)[0] != deck_url:
                    try:
                        recovery = reload_evidence_document(page, expected_url=deck_url)
                    finally:
                        if identity_watch_script_id:
                            cdp.send(
                                "Page.removeScriptToEvaluateOnNewDocument",
                                {"identifier": identity_watch_script_id},
                            )
                    if recovery.get("recovered"):
                        reload_recoveries.append({"context": "entry", "page": page_no, **recovery})
                if recorder is not None and page_no > 1:


                    page.evaluate(entry_identity_watch_source(page_no))
                document_origin_wall = (
                    recorder.origin
                    if recorder is not None and recorder.origin_frame_captured
                    else reload_trigger_wall
                )
                fresh_activation_boundary_wall = time.monotonic()
                if fresh_document and page_no > 1 and direct_activation:
                    trigger_wall = time.monotonic()
                    trigger_perf_ms = page.evaluate("() => performance.now()")
                    target_nav = nav_to_page(
                        page,
                        page_no,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    return {
                        **target_nav,
                        "entry_navigation_mode": "direct_activation_after_fresh_document",
                        "user_navigation_verified": False,
                        "path_to_previous_verified": False,
                        "entry_trigger_key": None,
                        "entry_trigger_performance_ms": round(float(trigger_perf_ms), 2),
                        "entry_trigger_return_latency_ms": round(
                            (time.monotonic() - trigger_wall) * 1000,
                            2,
                        ),
                        "_entry_trigger_wall": trigger_wall,
                        "_formal_origin_wall": (
                            recorder.origin
                            if recorder is not None and recorder.origin_frame_captured
                            else trigger_wall
                        ),
                    }
                if page_no == 1 and not fresh_document and page_count > 1:
                    departure = nav_to_page(
                        page,
                        2,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    page.wait_for_timeout(900)
                    page.evaluate(entry_identity_watch_source(1))
                    trigger_wall = time.monotonic()
                    trigger_perf_ms = page.evaluate("() => performance.now()")
                    reentry = nav_to_page(
                        page,
                        1,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    return {
                        **reentry,
                        "target_page": 1,
                        "navigation_target_page": 1,
                        "entry_navigation_mode": "user_navigation_reentry",
                        "user_navigation_verified": bool(reentry.get("verified")),
                        "previous_page_navigation": departure,
                        "path_to_previous_verified": bool(departure.get("verified")),
                        "entry_trigger_key": str(
                            departure.get("preferred_forward_key") or ""
                        ),
                        "entry_trigger_performance_ms": round(float(trigger_perf_ms), 2),
                        "entry_trigger_return_latency_ms": round(
                            (time.monotonic() - trigger_wall) * 1000,
                            2,
                        ),
                        "_entry_trigger_wall": trigger_wall,
                    }
                previous_nav: Optional[Dict[str, Any]] = None
                path_verified = True
                trigger_key: Optional[str] = None
                before_ind = None
                if page_no > 1:
                    page.wait_for_timeout(80)
                    previous_nav = nav_to_page(
                        page,
                        page_no - 1,
                        total_pages=page_count,
                        step_wait_ms=250,
                        min_wait_ms=80,
                        direct_first=False,
                    )
                    path_verified = bool(previous_nav.get("verified")) and not any(
                        str(step.get("method") or "") not in {"", "key"}
                        for step in previous_nav.get("steps", []) or []
                    )
                    if not path_verified:
                        previous_nav = nav_to_page(
                            page,
                            page_no - 1,
                            total_pages=page_count,
                            step_wait_ms=0,
                            min_wait_ms=0,
                            direct_first=False,
                        )


                    page.wait_for_timeout(900)
                    before_ind = read_page_indicator(page, page_count)
                    trigger_key = str(previous_nav.get("preferred_forward_key") or infer_forward_key(page))
                trigger_wall = time.monotonic() if trigger_key else document_origin_wall
                trigger_perf_ms = page.evaluate("() => performance.now()") if trigger_key else 0.0
                if trigger_key:
                    press_nav_key(page, trigger_key)
                formal_origin_wall = (
                    recorder.origin
                    if recorder is not None and recorder.origin_frame_captured
                    else trigger_wall
                )
                target_nav = {
                    "target_page": page_no,
                    "total_pages": page_count,
                    "navigation_target_page": page_no,
                    "steps": [] if not trigger_key else [{
                        "method": "key",
                        "key": trigger_key,
                        "before_ind": before_ind,
                        "after_ind": None,
                        "changed": None,
                    }],
                    "initial_ind": before_ind,
                    "actual_page": None,
                    "actual_ind": None,
                    "verified": None,
                    "preferred_forward_key": trigger_key or infer_forward_key(page),
                    "entry_navigation_mode": "initial_load" if page_no == 1 else "user_navigation_pending_verification",
                    "user_navigation_verified": None,
                    "previous_page_navigation": previous_nav,
                    "path_to_previous_verified": path_verified,
                    "entry_trigger_key": trigger_key,
                    "entry_trigger_performance_ms": round(float(trigger_perf_ms), 2),
                    "entry_trigger_return_latency_ms": round((time.monotonic() - trigger_wall) * 1000, 2),
                    "_entry_trigger_wall": trigger_wall,
                    "_formal_origin_wall": formal_origin_wall,
                    "_recorder_prearmed_formal_origin": bool(
                        recorder is not None
                        and recorder.origin_frame_captured
                    ),
                }
                return target_nav

            def finalize_entry_navigation(target_nav: Dict[str, Any], page_no: int) -> Dict[str, Any]:
                after_ind = read_page_indicator(page, page_count)
                verified = bool(after_ind and int(after_ind[0]) == int(page_no))
                reentry_mode = target_nav.get("entry_navigation_mode") == "user_navigation_reentry"
                direct_mode = target_nav.get("entry_navigation_mode") in {
                    "direct_activation_after_fresh_document",
                    "fresh_document_target_activation",
                }
                user_verified = (
                    verified
                    and bool(target_nav.get("path_to_previous_verified", True))
                    and not direct_mode
                )
                target_nav["actual_page"] = after_ind[0] if after_ind else None
                target_nav["actual_ind"] = after_ind
                target_nav["verified"] = verified
                target_nav["user_navigation_verified"] = user_verified
                target_nav["evidence_page_verified"] = verified
                target_nav["evidence_access_mode"] = (
                    "user_navigation"
                    if verified and reentry_mode
                    else "direct_activation_after_fresh_document"
                    if verified and direct_mode
                    else "user_navigation"
                    if verified
                    else "evidence_access_failed"
                )
                target_nav["entry_navigation_mode"] = (
                    "user_navigation_reentry" if verified and reentry_mode
                    else "direct_activation_after_fresh_document" if verified and direct_mode
                    else "initial_load" if page_no == 1 and user_verified
                    else "user_navigation" if user_verified
                    else "evidence_access_failed"
                )
                if target_nav.get("steps"):
                    target_nav["steps"][-1]["after_ind"] = after_ind
                    target_nav["steps"][-1]["changed"] = bool(
                        target_nav.get("initial_ind")
                        and after_ind
                        and target_nav["initial_ind"][0] != after_ind[0]
                    )
                target_nav.pop("_entry_trigger_wall", None)
                target_nav.pop("_formal_origin_wall", None)
                return target_nav

            def ensure_probe_page(target_nav: Dict[str, Any], page_no: int) -> Dict[str, Any]:

                if target_nav.get("verified") is None:
                    finalize_entry_navigation(target_nav, page_no)
                if target_nav.get("verified"):
                    target_nav["evidence_page_verified"] = True
                    target_nav["evidence_access_mode"] = target_nav.get("entry_navigation_mode")
                    return target_nav
                fallback = nav_to_page(
                    page,
                    page_no,
                    total_pages=page_count,
                    step_wait_ms=0,
                    min_wait_ms=0,
                    direct_first=False,
                )
                fallback_methods = [
                    str(step.get("method") or "")
                    for step in fallback.get("steps") or []
                    if isinstance(step, Mapping)
                ]
                key_only_fallback = all(
                    method in {"", "key"} for method in fallback_methods
                )
                target_nav["fallback_navigation"] = fallback
                target_nav["fallback_verified"] = bool(
                    fallback.get("verified") and key_only_fallback
                )
                target_nav["evidence_page_verified"] = bool(
                    fallback.get("verified") and key_only_fallback
                )
                target_nav["evidence_access_mode"] = (
                    "user_navigation_recovery_after_model_navigation_failure"
                    if fallback.get("verified") and key_only_fallback
                    else "evidence_access_failed"
                )
                return target_nav

            def wait_for_active_page_content(page_no: int, timeout_ms: int = 6000) -> Dict[str, Any]:

                started = time.monotonic()
                validation: Dict[str, Any] = {}
                try:
                    validation = page.wait_for_function(
                        r"""expected => {
                          const explicit=[...document.querySelectorAll('[data-slide]')];
                          const roots=explicit.length?explicit:[...document.querySelectorAll('.slide,section')];
                          const effectiveState = el => {
                            let node=el,opacity=1,visible=true;
                            while(node&&node.nodeType===1){
                              const s=getComputedStyle(node);
                              opacity*=Math.max(0,Math.min(1,Number(s.opacity||1)));
                              if(s.display==='none'||s.visibility==='hidden') visible=false;
                              node=node.parentElement;
                            }
                            return {opacity,visible};
                          };
                          const onScreen=el=>{
                            const r=el.getBoundingClientRect();
                            return r.width>1&&r.height>1&&r.bottom>0&&r.top<innerHeight&&
                              r.right>0&&r.left<innerWidth;
                          };
                          const paintsContent=el=>{
                            const state=effectiveState(el);
                            if(!state.visible||state.opacity<=.02||!onScreen(el)) return false;
                            const own=[...el.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                              .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                            const style=getComputedStyle(el);
                            const replaced=/^(?:IMG|PICTURE|VIDEO|CANVAS|SVG|OBJECT|EMBED|IFRAME)$/i.test(el.tagName||'');
                            const background=style.backgroundImage!=='none'||
                              !/^(?:transparent|rgba\(0,\s*0,\s*0,\s*0\))$/i.test(style.backgroundColor||'transparent');
                            const decorated=style.boxShadow!=='none'||
                              ['Top','Right','Bottom','Left'].some(side=>parseFloat(style[`border${side}Width`]||'0')>0);
                            const pseudo=['::before','::after'].some(name=>{
                              const value=getComputedStyle(el,name).content;
                              return value&&value!=='none'&&value!=='normal'&&value!=='""';
                            });
                            return own.length>0||replaced||background||decorated||pseudo;
                          };
                          const pageNumber=root=>{
                            const value=Number(root.getAttribute&&root.getAttribute('data-slide'));
                            return Number.isFinite(value)&&value>0?value:roots.indexOf(root)+1;
                          };
                          const target=roots.find(root=>pageNumber(root)===expected);
                          if(!target||!target.classList.contains('active')) return false;
                          const targetState=effectiveState(target);
                          if(!targetState.visible||targetState.opacity<=.02||!onScreen(target)) return false;
                          const directText=[...target.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                            .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                          const painted=[...target.querySelectorAll('*')].filter(paintsContent);
                          if(!directText&&!painted.length) return false;
                          const exclusive=roots.every(root=>{
                            if(root===target) return true;
                            const state=effectiveState(root);
                            return !state.visible||state.opacity<=.05||!onScreen(root);
                          });
                          if(!exclusive) return false;
                          if(document.fonts&&document.fonts.status!=='loaded') return false;
                          return {verified:true,source:'active_target_real_content_ready',
                            root_opacity:Number(targetState.opacity.toFixed(4)),
                            direct_text_length:directText.length,
                            painted_descendant_count:painted.length};
                        }""",
                        arg=page_no,
                        timeout=timeout_ms,
                    ).json_value()
                    ready = True
                    error = ""
                except Exception as exc:
                    if is_context_destroyed_error(exc):
                        raise
                    ready = False
                    error = str(exc)[:220]
                return {
                    "ready": ready,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 1),
                    "timeout_ms": timeout_ms,
                    "error": error,
                    "validation": validation,
                }

            dom_marks = [0.0, 0.04, 0.10, 0.18, 0.32, 0.55, 0.9, 1.5, 2.0, 3.0]
            keyframe_marks = [0.0, 1.0, 2.0, 3.0, 4.0]

            def entry_identity_watch_source(page_no: int) -> str:
                return f"""(() => {{
                  const expected={int(page_no)};
                  const watch={{expected,armed_performance_ms:performance.now(),confirmed_performance_ms:null,exited_performance_ms:null,missing_since_performance_ms:null,missing_frame_count:0}};
                  window.__dynamicEvalEntryIdentityWatch=watch;
                  const effectiveState=el=>{{
                    let node=el,opacity=1,visible=true;
                    while(node&&node.nodeType===1){{
                      const style=getComputedStyle(node);
                      opacity*=Math.max(0,Math.min(1,Number(style.opacity||1)));
                      if(style.display==='none'||style.visibility==='hidden') visible=false;
                      node=node.parentElement;
                    }}
                    return {{opacity,visible}};
                  }};
                  const visibleContent=root=>{{
                    const rootState=effectiveState(root);
                    if(!rootState.visible||rootState.opacity<=.001) return false;
                    const directText=[...root.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                      .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                    if(directText) return true;
                    return [...root.querySelectorAll('*')].some(el=>{{
                      const state=effectiveState(el);
                      if(!state.visible||state.opacity<=.001) return false;
                      const box=el.getBoundingClientRect();
                      if(!(box.width>1&&box.height>1&&box.bottom>0&&box.top<innerHeight&&
                           box.right>0&&box.left<innerWidth)) return false;
                      const own=[...el.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                        .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                      const style=getComputedStyle(el);
                      const replaced=/^(?:IMG|PICTURE|VIDEO|CANVAS|SVG|OBJECT|EMBED|IFRAME)$/i.test(el.tagName||'');
                      const background=style.backgroundImage!=='none'||
                        !/^(?:transparent|rgba\(0,\s*0,\s*0,\s*0\))$/i.test(style.backgroundColor||'transparent');
                      const decorated=style.boxShadow!=='none'||
                        ['Top','Right','Bottom','Left'].some(side=>parseFloat(style[`border${{side}}Width`]||'0')>0);
                      const pseudo=['::before','::after'].some(name=>{{
                        const value=getComputedStyle(el,name).content;
                        return value&&value!=='none'&&value!=='normal'&&value!=='""';
                      }});
                      return own.length>0||replaced||background||decorated||pseudo;
                    }});
                  }};
                  const targetIsVisible=()=>{{
                    const explicit=[...document.querySelectorAll('[data-slide]')];
                    const roots=explicit.length?explicit:[...document.querySelectorAll('.slide,section')];
                    const pageNumber=root=>{{
                      const value=Number(root.getAttribute&&root.getAttribute('data-slide'));
                      return Number.isFinite(value)&&value>0?value:roots.indexOf(root)+1;
                    }};
                    const target=roots.find(root=>pageNumber(root)===expected);
                    if(!target||!target.classList.contains('active')) return false;
                    const state=effectiveState(target);
                    const box=target.getBoundingClientRect();
                    return state.visible&&state.opacity>.001&&box.width>1&&box.height>1&&
                      box.bottom>0&&box.top<innerHeight&&box.right>0&&box.left<innerWidth;
                  }};
                  const observe=()=>{{
                    if(window.__dynamicEvalEntryIdentityWatch!==watch) return;
                    const visible=targetIsVisible();
                    if(watch.confirmed_performance_ms===null&&visible){{
                      watch.confirmed_performance_ms=performance.now();
                    }} else if(watch.confirmed_performance_ms!==null&&watch.exited_performance_ms===null){{
                      if(visible){{
                        watch.missing_since_performance_ms=null;
                        watch.missing_frame_count=0;
                      }} else {{
                        if(watch.missing_since_performance_ms===null){{
                          watch.missing_since_performance_ms=performance.now();
                        }}
                        watch.missing_frame_count+=1;
                        if(watch.missing_frame_count>=2){{
                          watch.exited_performance_ms=watch.missing_since_performance_ms;
                        }}
                      }}
                    }}
                    requestAnimationFrame(observe);
                  }};
                  requestAnimationFrame(observe);
                  return watch;
                }})()"""

            def wait_for_entry_page_identity(page_no: int, timeout_ms: int = 3000) -> Dict[str, Any]:
                started = time.monotonic()
                try:
                    identity = page.wait_for_function(
                        r"""expected => {
                          const watch=window.__dynamicEvalEntryIdentityWatch;
                          if(watch&&watch.expected===expected&&
                              watch.confirmed_performance_ms===null) return false;
                          const effectiveState = el => {
                            let node=el,opacity=1,visible=true;
                            while(node&&node.nodeType===1){
                              const style=getComputedStyle(node);
                              opacity*=Math.max(0,Math.min(1,Number(style.opacity||1)));
                              if(style.display==='none'||style.visibility==='hidden') visible=false;
                              node=node.parentElement;
                            }
                            return {opacity,visible};
                          };
                          const visibleContent = root => {
                            const rootState=effectiveState(root);
                            if(!rootState.visible||rootState.opacity<=.001) return false;
                            const directText=[...root.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                              .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                            if(directText) return true;
                            return [...root.querySelectorAll('*')].some(el=>{
                              const state=effectiveState(el);
                              if(!state.visible||state.opacity<=.001) return false;
                              const box=el.getBoundingClientRect();
                              if(!(box.width>1&&box.height>1&&box.bottom>0&&box.top<innerHeight&&
                                   box.right>0&&box.left<innerWidth)) return false;
                              const own=[...el.childNodes].filter(node=>node.nodeType===Node.TEXT_NODE)
                                .map(node=>(node.textContent||'').replace(/\s+/g,' ').trim()).join(' ').trim();
                              const style=getComputedStyle(el);
                              const replaced=/^(?:IMG|PICTURE|VIDEO|CANVAS|SVG|OBJECT|EMBED|IFRAME)$/i.test(el.tagName||'');
                              const background=style.backgroundImage!=='none'||
                                !/^(?:transparent|rgba\(0,\s*0,\s*0,\s*0\))$/i.test(style.backgroundColor||'transparent');
                              const decorated=style.boxShadow!=='none'||
                                ['Top','Right','Bottom','Left'].some(side=>parseFloat(style[`border${side}Width`]||'0')>0);
                              const pseudo=['::before','::after'].some(name=>{
                                const value=getComputedStyle(el,name).content;
                                return value&&value!=='none'&&value!=='normal'&&value!=='""';
                              });
                              return own.length>0||replaced||background||decorated||pseudo;
                            });
                          };
                          const explicit=[...document.querySelectorAll('[data-slide]')];
                          const roots=explicit.length?explicit:[...document.querySelectorAll('.slide,section')];
                          const pageNumber=root=>{
                            const value=Number(root.getAttribute&&root.getAttribute('data-slide'));
                            return Number.isFinite(value)&&value>0?value:roots.indexOf(root)+1;
                          };
                          const target=roots.find(root=>pageNumber(root)===expected);
                          if(!target||!target.classList.contains('active')) return false;
                          const targetState=effectiveState(target);
                          const targetBox=target.getBoundingClientRect();
                          if(!targetState.visible||targetState.opacity<=.001||
                              !(targetBox.width>1&&targetBox.height>1&&targetBox.bottom>0&&
                                targetBox.top<innerHeight&&targetBox.right>0&&targetBox.left<innerWidth)) return false;
                          if(watch&&watch.expected===expected&&watch.exited_performance_ms!==null) return false;
                          return {verified:true,source:'target_first_visible_composite',actual_page:expected,
                            confirmed_performance_ms:watch&&watch.expected===expected
                              ? watch.confirmed_performance_ms:null,
                            exited_performance_ms:watch&&watch.expected===expected
                              ? watch.exited_performance_ms:null};
                        }""",
                        arg=page_no,
                        timeout=timeout_ms,
                    ).json_value()
                    return {
                        **identity,
                        "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
                    }
                except Exception as exc:
                    if is_context_destroyed_error(exc):
                        raise
                    observed = read_page_indicator(page, page_count)
                    return {
                        "verified": False,
                        "actual_page": int(observed[0]) if observed else None,
                        "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
                        "error": str(exc)[:220],
                    }

            entry_recorder_holder: Dict[str, TemporalScreencast] = {}

            def _capture_entry_episode_once(
                page_no: int,
                navigate,
                *,
                suffix: str = "",
            ) -> Dict[str, Any]:


                recorder = TemporalScreencast(cdp)
                entry_recorder_holder["current"] = recorder


                recorder.start()
                nav = navigate(recorder)
                page_identity = wait_for_entry_page_identity(page_no)
                nav["formal_origin_page_identity"] = page_identity
                page_content = wait_for_active_page_content(page_no)
                nav["formal_origin_page_content"] = page_content
                if not page_content.get("ready"):
                    nav["formal_origin_page_content"]["diagnostic_only"] = True
                    nav["formal_origin_page_content"]["model_page_may_be_empty"] = True
                identity_performance_ms = page_identity.get(
                    "confirmed_performance_ms"
                )
                document_time_origin_s = page.evaluate(
                    "() => Number(performance.timeOrigin) / 1000"
                )
                if not isinstance(document_time_origin_s, (int, float)):
                    raise RuntimeError(
                        f"P{page_no} entry target composite boundary was not observed"
                    )
                if page_no == 1 and page_identity.get("verified") is True:
                    compositor_identity_boundary = float(document_time_origin_s)
                    formal_origin_policy = (
                        "first_target_document_compositor_frame"
                    )
                elif isinstance(identity_performance_ms, (int, float)):
                    compositor_identity_boundary = (
                        float(document_time_origin_s)
                        + float(identity_performance_ms) / 1000.0
                    )
                    formal_origin_policy = (
                        "first_compositor_frame_at_or_after_target_first_visible_raf"
                    )
                elif page_content.get("ready") is True:


                    current_performance_ms = page.evaluate(
                        "() => Number(performance.now())"
                    )
                    compositor_identity_boundary = (
                        float(document_time_origin_s)
                        + float(current_performance_ms) / 1000.0
                    )
                    page_identity.update(
                        {
                            "verified": True,
                            "source": "active_target_real_content_ready_fallback",
                            "actual_page": page_no,
                        }
                    )
                    nav["formal_origin_page_identity"] = page_identity
                    formal_origin_policy = "verified_target_current_compositor_frame"
                elif page_identity.get("verified") is True:


                    current_performance_ms = page.evaluate(
                        "() => Number(performance.now())"
                    )
                    compositor_identity_boundary = (
                        float(document_time_origin_s)
                        + float(current_performance_ms) / 1000.0
                    )
                    formal_origin_policy = "verified_target_current_compositor_frame"
                else:
                    observed = read_page_indicator(page, page_count)
                    current_performance_ms = page.evaluate(
                        "() => Number(performance.now())"
                    )
                    compositor_identity_boundary = (
                        float(document_time_origin_s)
                        + float(current_performance_ms) / 1000.0
                    )
                    page_identity.update(
                        {
                            "verified": True,
                            "source": "current_browser_compositor_fallback",
                            "actual_page": int(observed[0]) if observed else None,
                            "requested_page": page_no,
                            "page_indicator_matches": bool(
                                observed and int(observed[0]) == page_no
                            ),
                            "diagnostic_only": True,
                        }
                    )
                    nav["formal_origin_page_identity"] = page_identity
                    formal_origin_policy = "verified_target_current_compositor_frame"
                recorded_frames = recorder.frames_snapshot()
                trigger_performance_ms = nav.get("entry_trigger_performance_ms")
                trigger_browser_boundary = (
                    float(document_time_origin_s)
                    + float(trigger_performance_ms) / 1000.0
                    if page_no > 1
                    and isinstance(trigger_performance_ms, (int, float))
                    else float(document_time_origin_s)
                )
                target_frames = [
                    frame
                    for frame in recorded_frames
                    if frame.browser_timestamp is not None
                    and float(frame.browser_timestamp) >= compositor_identity_boundary
                ]
                if target_frames:


                    target_frames = [
                        min(
                            target_frames,
                            key=lambda frame: float(frame.browser_timestamp or 0.0),
                        )
                    ]
                else:


                    boundary_frame = recorder.capture_current_browser_frame()
                    target_frames = [boundary_frame] if boundary_frame is not None else []
                if not target_frames:
                    raise RuntimeError(
                        f"P{page_no} target document produced no compositor frame"
                    )
                first_target_frame_timestamp = min(
                    float(frame.browser_timestamp) for frame in target_frames
                )
                origin = recorder.retain_from_first_recorded_browser_frame_at_or_after(
                    first_target_frame_timestamp
                )
                nav["formal_origin_browser_timestamp"] = round(
                    first_target_frame_timestamp, 6
                )
                nav["target_document_boundary_browser_timestamp"] = round(
                    compositor_identity_boundary, 6
                )
                nav["formal_origin_policy"] = formal_origin_policy
                nav["_recorder_prearmed_formal_origin"] = bool(
                    recorder.origin_frame_captured
                )
                nav["_formal_origin_wall"] = origin
                action_trigger_wall = float(
                    nav.get("entry_action_trigger_wall")
                    or nav.get("_entry_trigger_wall")
                    or origin
                )
                nav["formal_origin_delay_ms"] = round(
                    max(0.0, origin - action_trigger_wall) * 1000.0,
                    2,
                )
                dom_timeline: List[Dict[str, Any]] = []

                def sampled_page_identity(state: Mapping[str, Any]) -> Dict[str, Any]:
                    return bind_formal_media_page_identity(
                        {},
                        expected_page=page_no,
                        state=state,
                        total_pages=page_count,
                        navigation_verified=bool(page_identity.get("verified")),
                    )

                def invalid_identity_episode(
                    identity: Dict[str, Any],
                    *,
                    phase: str,
                ) -> Dict[str, Any]:
                    recorder.discard()
                    nav["formal_media_page_identity"] = identity
                    nav["evidence_page_verified"] = False
                    nav["identity_failure_phase"] = phase
                    invalid_media = {
                        "available": False,
                        "evidence_valid": False,
                        "reason": "formal_media_page_identity_mismatch",
                        "invalid_reasons": ["formal_media_page_identity_mismatch"],
                        "page_identity": identity,
                        "expected_page": identity.get("expected_page"),
                        "observed_page": identity.get("observed_page"),
                        "page_identity_matches": False,
                    }
                    return {
                        "nav": nav,
                        "dom_timeline": dom_timeline,
                        "action_timeline": [],
                        "frames": [],
                        "pixel_deltas": [],
                        "temporal_video": dict(invalid_media),
                        "judge_temporal_video": dict(invalid_media),
                        "formal_media_page_identity": identity,
                        "origin": origin,
                        "suffix": suffix,
                    }

                for mark in dom_marks:
                    capture_compositor_frames_until(
                        page,
                        recorder,
                        deadline=origin + mark,
                        fps=temporal_video_fps,
                    )
                    sampled_at = time.monotonic()
                    mark_state = page.evaluate(READ_JS)
                    mark_identity = sampled_page_identity(mark_state)
                    dom_timeline.append(
                        {
                            "requested_time_s": mark,
                            "sample_elapsed_s": round(sampled_at - origin, 4),
                            "animations": active_animation_snapshot(page),
                            "target_visibility": entry_target_visibility(page_no),
                            "page_identity": mark_identity,
                            "evidence_access_fallback": bool(suffix),
                        }
                    )
                    dom_timeline[-1]["blocking_information_animation_count"] = sum(
                        is_blocking_content_animation(animation)
                        for animation in dom_timeline[-1]["animations"]
                    )
                    if not mark_identity["matches"]:
                        return invalid_identity_episode(
                            mark_identity,
                            phase=f"formal_mark_{mark:.2f}s",
                        )
                if not suffix:
                    finalize_entry_navigation(nav, page_no)
                default_terminal_mark = ENTRY_VIDEO_DURATION_S
                capture_compositor_frames_until(
                    page,
                    recorder,
                    deadline=origin + default_terminal_mark,
                    fps=temporal_video_fps,
                )
                default_terminal_state = page.evaluate(READ_JS)
                default_terminal_identity = sampled_page_identity(default_terminal_state)
                default_terminal_sample = {
                    "requested_time_s": default_terminal_mark,
                    "sample_elapsed_s": round(time.monotonic() - origin, 4),
                    "animations": active_animation_snapshot(page),
                    "target_visibility": entry_target_visibility(page_no),
                    "page_identity": default_terminal_identity,
                    "evidence_access_fallback": bool(suffix),
                }
                default_terminal_sample["blocking_information_animation_count"] = sum(
                    is_blocking_content_animation(animation)
                    for animation in default_terminal_sample["animations"]
                )
                dom_timeline.append(default_terminal_sample)
                if not default_terminal_identity["matches"]:
                    return invalid_identity_episode(
                        default_terminal_identity,
                        phase="formal_default_terminal",
                    )
                settle_observation = {
                    "settled": default_terminal_sample[
                        "blocking_information_animation_count"
                    ] == 0,
                    "reason": "fixed_entry_window",
                    "stable_tail_ms": 0,
                }
                terminal_mark = default_terminal_mark
                terminal_token = str(round(terminal_mark, 3)).replace(".", "p")
                terminal_name = (
                    f"page_{page_no}_entry{suffix}_terminal_{terminal_token}s.png"
                )
                terminal = capture_frame(
                    page,
                    screenshots_dir / terminal_name,
                    vp_clip,
                    (
                        f"page_{page_no}@{'fallback_' if suffix else ''}"
                        f"{terminal_mark:.3f}s"
                    ),
                    cdp=cdp,
                )
                terminal["requested_time_s"] = terminal_mark
                terminal["state_elapsed_s"] = round(time.monotonic() - origin, 4)
                terminal["capture_elapsed_s"] = round(time.monotonic() - origin, 4)
                terminal["entry_settle_observation"] = settle_observation
                terminal_state = terminal.get("state") or {}
                terminal_identity = sampled_page_identity(terminal_state)
                terminal["page_identity"] = terminal_identity
                if suffix:
                    terminal["evidence_access_fallback"] = True
                dom_timeline.append(
                    {
                        "requested_time_s": terminal_mark,
                        "sample_elapsed_s": round(time.monotonic() - origin, 4),
                        "animations": terminal.get("active_animations") or [],
                        "target_visibility": entry_target_visibility(page_no),
                        "page_identity": terminal_identity,
                        "information_settle_boundary": (
                            terminal_mark > default_terminal_mark + 0.05
                        ),
                        "evidence_access_fallback": bool(suffix),
                    }
                )
                dom_timeline[-1]["blocking_information_animation_count"] = sum(
                    is_blocking_content_animation(animation)
                    for animation in dom_timeline[-1]["animations"]
                )

                if not terminal_identity["matches"]:
                    return invalid_identity_episode(
                        terminal_identity,
                        phase="formal_terminal",
                    )

                video_name = f"page_{page_no}_entry{suffix}_{temporal_video_fps}fps.mp4"
                temporal_video = recorder.stop_and_encode(
                    screenshots_dir / video_name,
                    fps=temporal_video_fps,
                    duration_s=terminal_mark,
                    keyframe_dir=screenshots_dir,
                    keyframe_times_s=compact_keyframe_times(terminal_mark, count=5),
                    keyframe_prefix=f"page_{page_no}_entry{suffix}_keyframe",
                    origin_label="target_page_first_composite_frame",
                )
                if temporal_video_enabled and not temporal_video.get("available"):
                    raise RuntimeError(
                        f"P{page_no} temporal evidence is incomplete: {temporal_video.get('reason', 'unknown error')}"
                    )
                if temporal_video.get("available"):
                    temporal_video["file"] = video_name
                frames: List[Dict[str, Any]] = []
                for row in temporal_video.get("keyframes", []) or []:
                    source_time = float(row.get("source_time_s") or 0)
                    nearest = min(
                        dom_timeline,
                        key=lambda sample: abs(float(sample.get("sample_elapsed_s") or 0) - source_time),
                    )
                    target_rows = nearest.get("target_visibility", []) or []
                    visible_targets = [str(target.get("target")) for target in target_rows if target.get("visible")]
                    requested_time = float(row.get("requested_time_s") or 0.0)
                    frame = {
                            "label": f"page_{page_no}@{float(row.get('requested_time_s') or 0):.2f}s",
                            "screenshot": row.get("file"),
                            "requested_time_s": row.get("requested_time_s"),
                            "state_elapsed_s": row.get("source_time_s"),
                            "capture_elapsed_s": row.get("source_time_s"),
                            "state": {
                                "visibleText": " ".join(visible_targets),
                                "textLen": len(" ".join(visible_targets)),
                                "targetVisibility": target_rows,
                            },
                            "active_animations": nearest.get("animations", []),
                            "evidence_access_fallback": bool(suffix),
                        }
                    if abs(requested_time - terminal_mark) <= 0.05:
                        frame["screenshot"] = terminal_name
                        frame["state_elapsed_s"] = terminal_mark
                        frame["capture_elapsed_s"] = terminal_mark
                        frame["state"] = terminal.get("state") or frame["state"]
                        frame["active_animations"] = terminal.get("active_animations") or []
                    frames.append(frame)
                pngs = [(screenshots_dir / str(frame.get("screenshot"))).read_bytes() for frame in frames]
                deltas = [pixel_delta_bytes(a, b) for a, b in zip(pngs, pngs[1:])]
                judge_duration_s = float(ENTRY_VIDEO_DURATION_S)
                entry_settle_rule = "fixed_entry_window"
                judge_video_name = (
                    f"page_{page_no}_entry{suffix}_judge_{temporal_video_fps}fps.mp4"
                )


                entry_judge_frame_count = max(
                    1, int(math.ceil(max(0.1, judge_duration_s) * max(1, temporal_video_fps)))
                )
                entry_judge_source_duration_s = (
                    entry_judge_frame_count - 1
                ) / max(1, temporal_video_fps)
                judge_video = encode_mp4(
                    recorder.frames_snapshot(),
                    screenshots_dir / judge_video_name,
                    origin=origin,
                    fps=temporal_video_fps,
                    duration_s=judge_duration_s,
                    source_duration_s=entry_judge_source_duration_s,
                )
                if judge_video.get("available"):
                    judge_video["file"] = judge_video_name
                    judge_video["keyframes"] = export_keyframes(
                        recorder.frames_snapshot(),
                        screenshots_dir,
                        origin=origin,
                        requested_times_s=(
                            0.0,
                            round(judge_duration_s / 2.0, 4),
                            round(judge_duration_s, 4),
                        ),
                        filename_prefix=(
                            f"page_{page_no}_entry{suffix}_judge_keyframe"
                        ),
                    )
                    judge_video["settle_rule"] = entry_settle_rule
                    judge_video["full_capture_duration_s"] = temporal_video.get(
                        "duration_s"
                    )
                terminal.pop("_png", None)
                terminal_state = terminal.get("state") or {}
                media_page_identity = bind_formal_media_page_identity(
                    temporal_video,
                    expected_page=page_no,
                    state=terminal_state,
                    total_pages=page_count,
                    navigation_verified=bool(nav.get("verified")),
                )
                bind_formal_media_page_identity(
                    judge_video,
                    expected_page=page_no,
                    state=terminal_state,
                    total_pages=page_count,
                    navigation_verified=bool(nav.get("verified")),
                )
                nav["formal_media_page_identity"] = media_page_identity
                nav["evidence_page_verified"] = bool(media_page_identity["matches"])
                for frame in frames:
                    frame["expected_page"] = media_page_identity["expected_page"]
                    frame["observed_page"] = media_page_identity["observed_page"]
                    frame["active_slide_identity"] = media_page_identity[
                        "active_slide_identity"
                    ]
                    frame["page_identity_matches"] = media_page_identity["matches"]
                active_slide = terminal_state.get("activeSlide") or {}
                episode_window_s = float(
                    temporal_video.get("duration_s") or temporal_video_duration_s
                )
                timeline_samples = bounded_timeline_samples(
                    dom_timeline,
                    duration_s=episode_window_s,
                )
                action_timeline = []
                for index, sample in enumerate(timeline_samples):
                    action_timeline.append(
                        {
                            "t_rel_ms": round(float(sample.get("sample_elapsed_s") or 0.0) * 1000.0, 3),
                            "t_rel_s": round(float(sample.get("sample_elapsed_s") or 0.0), 4),
                            "phase": "activation" if index == 0 else "motion_sample",
                            "animation_count": len(sample.get("animations") or []),
                            "target_visibility": sample.get("target_visibility") or [],
                            "evidence_access_fallback": bool(sample.get("evidence_access_fallback")),
                        }
                    )
                action_timeline.extend(
                    [
                        {
                            "t_rel_ms": round(episode_window_s * 1000.0, 3),
                            "t_rel_s": episode_window_s,
                            "phase": "episode_end",
                            "page_identity_verified": bool(nav.get("evidence_page_verified", nav.get("verified"))),
                        },
                        {
                            "t_rel_ms": round(episode_window_s * 1000.0, 3),
                            "t_rel_s": episode_window_s,
                            "phase": "page_identity",
                            "expected_page": page_no,
                            "matches": bool(nav.get("evidence_page_verified", nav.get("verified"))),
                            "active_slide": {
                                "id": active_slide.get("id"),
                                "data_slide": active_slide.get("data_slide"),
                                "index": active_slide.get("index"),
                            },
                            "page_identity_verified": bool(nav.get("evidence_page_verified", nav.get("verified"))),
                        },
                        {
                            "t_rel_ms": round(episode_window_s * 1000.0, 3),
                            "t_rel_s": episode_window_s,
                            "phase": "runtime",
                            "runtime_errors": int(terminal_state.get("errs") or 0),
                        },
                    ]
                )
                return {
                    "nav": nav,
                    "dom_timeline": dom_timeline,
                    "action_timeline": action_timeline,
                    "frames": frames,
                    "pixel_deltas": deltas,
                    "temporal_video": temporal_video,
                    "judge_temporal_video": judge_video,
                    "formal_media_page_identity": media_page_identity,
                    "origin": origin,
                    "suffix": suffix,
                }

            def capture_entry_episode(
                page_no: int,
                navigate,
                *,
                suffix: str = "",
            ) -> Dict[str, Any]:
                transient_capture_errors = (
                    "target page content did not become ready",
                    "target composite boundary was not observed",
                    "target document produced no compositor frame",
                )
                for context_attempt in range(4):
                    try:
                        result = _capture_entry_episode_once(
                            page_no,
                            navigate,
                            suffix=suffix,
                        )
                    except Exception as exc:
                        recorder = entry_recorder_holder.pop("current", None)
                        if recorder is not None:
                            recorder.discard()
                        retryable = is_context_destroyed_error(exc) or any(
                            message in str(exc) for message in transient_capture_errors
                        )
                        if context_attempt == 3 or not retryable:
                            raise
                        replace_probe_context(
                            episode=f"entry{suffix}",
                            page_no=page_no,
                        )
                        continue
                    entry_recorder_holder.pop("current", None)
                    return result
                raise RuntimeError("entry context retry exhausted")

            entry_page_numbers = (
                () if probe_role == "sustained" else range(1, page_count + 1)
            )
            for page_no in entry_page_numbers:
                episode = capture_entry_episode(
                    page_no,


                    lambda recorder=None, page_no=page_no: enter_for_entry(
                        page_no,
                        fresh_document=True,
                        recorder=recorder,
                    ),
                )
                nav = episode["nav"]
                media_identity_matches = bool(
                    (episode.get("formal_media_page_identity") or {}).get("matches")
                )
                if (
                    not nav.get("evidence_page_verified", nav.get("verified"))
                    or not media_identity_matches
                ):
                    nav["failed_user_navigation_frame_refs"] = [
                        frame.get("screenshot") for frame in episode["frames"] if frame.get("screenshot")
                    ]
                    nav["page_identity_diagnostic"] = (
                        f"entry P{page_no} real user navigation did not reach the target page"
                    )
                dom_timeline = episode["dom_timeline"]
                frames = episode["frames"]
                deltas = episode["pixel_deltas"]
                temporal_video = episode["temporal_video"]
                dom_trigger_latency_ms = round(float(dom_timeline[0].get("sample_elapsed_s") or 0) * 1000, 2)
                visual_trigger_latency_ms = round(
                    float((temporal_video.get("source_times_s") or [0])[0]) * 1000,
                    2,
                )
                navigation_trace["pages"].append(nav)
                entry_page_trace = {
                    "nav": nav,
                    "entry_navigation_mode": nav.get("entry_navigation_mode"),
                    "user_navigation_verified": nav.get("user_navigation_verified"),
                    "fallback_verified": nav.get("fallback_verified", False),
                    "evidence_page_verified": nav.get("evidence_page_verified", nav.get("verified", False)),
                    "evidence_access_mode": nav.get("evidence_access_mode"),
                    "entry_trigger_to_dom_timeline_ms": dom_trigger_latency_ms,
                    "entry_trigger_to_visual_timeline_ms": visual_trigger_latency_ms,
                    "evidence_protocol_version": "entry_episode_v23_target_composite_4s_6fps",
                    "episode_id": f"entry:P{page_no}{episode.get('suffix', '')}",
                    "page": page_no,
                    "deck_sha256": deck_sha256,
                        "time_origin": "target_page_first_composite_frame",
                    "dom_motion_timeline": dom_timeline,
                    "action_timeline": {
                        "origin": "target_page_first_composite_frame",
                        "clock": TIMELINE_CLOCK,
                        "events": episode.get("action_timeline") or [],
                    },
                    "temporal_video": temporal_video,
                    "judge_temporal_video": episode.get("judge_temporal_video"),
                    "frames": frames,
                    "pixel_deltas": deltas,
                    "max_delta": max(deltas) if deltas else 0.0,
                    "final_visible_text": frames[-1]["state"].get("visibleText", "") if frames else "",
                    "final_text_len": frames[-1]["state"].get("textLen", 0) if frames else 0,
                    "terminal_state": frames[-1].get("state", {}) if frames else {},
                    "layout_snapshot": page_layout_snapshot(page, cdp=cdp),
                }
                entry_contracts: Dict[str, Dict[str, Any]] = {}
                for declared in entry_contracts_by_page.get(page_no, []):
                    contract_id = str(declared["selection_id"])
                    entry_episode_id = f"entry:P{page_no}:{contract_id}{episode.get('suffix', '')}"
                    evidence_valid = bool(
                        nav.get("evidence_page_verified", nav.get("verified"))
                        and (nav.get("formal_origin_page_identity") or {}).get("verified")
                        and (nav.get("formal_origin_page_content") or {}).get("ready")
                        and temporal_video.get("available")
                        and len(temporal_video.get("keyframes") or []) >= 4
                        and episode.get("action_timeline")
                    )
                    invalid_reasons = [] if evidence_valid else ["entry_episode_incomplete"]
                    entry_contracts[contract_id] = {
                        **entry_page_trace,
                        "episode_id": entry_episode_id,
                        "selection_id": contract_id,
                        "strategy_id": str(declared["strategy_id"]),
                        "unit_evidence": build_temporal_unit_evidence(
                            declared["unit_plan"],
                            episode_id=entry_episode_id,
                            outcome="scoreable" if evidence_valid else "evaluator_invalid",
                            timeline=episode.get("action_timeline") or [],
                            checkpoint_frames=temporal_checkpoint_frames(temporal_video),
                            evidence_refs=(
                                "probes/entry_reveal_trace.json",
                                str(temporal_video.get("file") or ""),
                            ),
                            invalid_reasons=invalid_reasons,
                        ),
                    }
                if entry_contracts:
                    entry_page_trace["contracts"] = entry_contracts
                    entry_page_trace["primary_contract_id"] = next(iter(entry_contracts))
                entry_trace["pages"][str(page_no)] = entry_page_trace
                write_json(probes_dir / "entry_reveal_trace.json", entry_trace)

            if probe_role == "entry":
                errors = page.evaluate(ERRS_JS)
                console_messages.extend([f"window_error: {error}" for error in errors])
                probe_environment["resource_cache"] = resource_cache.manifest()
                write_json(probes_dir / "navigation.json", navigation_trace)
                write_json(probes_dir / "entry_reveal_trace.json", entry_trace)
                write_json(
                    probes_dir / "console_errors.json",
                    {"console_messages": console_messages, "page_errors": page_errors},
                )
                write_json(probes_dir / "environment.json", probe_environment)
                ctx.close()
                return {
                    "probe_role": "entry",
                    "navigation": navigation_trace,
                    "entry": entry_trace,
                    "continuous": {"pages": {}, "skipped_by_probe_role": "entry"},
                    "process": {"pages": {}, "skipped_by_probe_role": "entry"},
                    "interaction": {"pages": {}, "skipped_by_probe_role": "entry"},
                    "motion_semantics": {
                        "contracts": {},
                        "pages": {},
                        "skipped_by_probe_role": "entry",
                    },
                    "static": {"skipped_by_probe_role": "entry"},
                    "console": {
                        "console_messages": console_messages,
                        "page_errors": page_errors,
                    },
                    "environment": probe_environment,
                }


            declared_continuous = declared_continuous_contracts(case)
            continuous_page_numbers = (
                sorted(declared_continuous)
                if probe_role == "sustained"
                else range(1, page_count + 1)
            )
            for page_no in continuous_page_numbers:
                group = declared_continuous.get(page_no, {})
                is_declared = bool(group)
                fresh_document_wall = time.monotonic()
                fresh_document = reload_evidence_document(page, expected_url=deck_url)
                if fresh_document.get("recovered"):
                    reload_recoveries.append(
                        {"context": "sustained_fresh_session", "page": page_no, **fresh_document}
                    )
                document_loaded_wall = time.monotonic()
                document_loaded_perf_ms = page.evaluate("() => performance.now()")
                continuous_nav = nav_to_page(
                    page,
                    page_no,
                    total_pages=page_count,
                    step_wait_ms=0,
                    min_wait_ms=0,
                    direct_first=False,
                )
                target_page_activated_wall = time.monotonic()
                target_page_activated_perf_ms = page.evaluate("() => performance.now()")
                continuous_nav["document_reload_recovery"] = fresh_document
                content_settle = wait_for_content_animation_settle(
                    page,
                    initial_wait_ms=0,
                    max_wait_ms=4200,
                    poll_ms=120,
                )
                content_settled_wall = time.monotonic()
                content_settled_perf_ms = page.evaluate("() => performance.now()")
                pre_capture_state = page.evaluate(READ_JS)
                pre_capture_identity = bind_formal_media_page_identity(
                    {},
                    expected_page=page_no,
                    state=pre_capture_state,
                    total_pages=page_count,
                    navigation_verified=bool(continuous_nav.get("verified")),
                )
                if not pre_capture_identity["matches"]:
                    recovery = reload_evidence_document(page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {
                                "context": "sustained_post_settle_page_identity",
                                "page": page_no,
                                **recovery,
                            }
                        )
                    recovered_nav = nav_to_page(
                        page,
                        page_no,
                        total_pages=page_count,
                        step_wait_ms=250,
                        min_wait_ms=80,
                        direct_first=False,
                    )
                    recovered_settle = wait_for_content_animation_settle(
                        page,
                        initial_wait_ms=0,
                        max_wait_ms=4200,
                        poll_ms=120,
                    )
                    pre_capture_state = page.evaluate(READ_JS)
                    pre_capture_identity = bind_formal_media_page_identity(
                        {},
                        expected_page=page_no,
                        state=pre_capture_state,
                        total_pages=page_count,
                        navigation_verified=bool(recovered_nav.get("verified")),
                    )
                    continuous_nav["post_settle_page_recovery"] = {
                        **recovered_nav,
                        "document_reload_recovery": recovery,
                        "content_settle": recovered_settle,
                    }
                continuous_nav["post_settle_page_identity"] = pre_capture_identity
                continuous_nav["verified"] = bool(
                    continuous_nav.get("verified") or pre_capture_identity["matches"]
                )
                target_binding = (
                    resolve_declared_visual_target(
                        page,
                        carrier_type=str(group.get("carrier_type") or ""),
                        target_labels=list(group.get("target_labels") or []),
                        location_candidates=list(group.get("location_candidates") or []),
                    )
                    if is_declared
                    else {"valid": True, "target_labels": []}
                )
                if (
                    is_declared
                    and target_binding.get("binding_mode")
                    == "multimodal_full_page_attribution"
                    and not target_binding.get("full_page_allowed")
                ):
                    target_binding = {
                        **target_binding,
                        "valid": False,
                        "reason": "declared_local_target_unresolved",
                    }
                sustained_recorder = TemporalScreencast(cdp)
                sustained_recorder.start()
                sustained_origin = sustained_recorder.reset_to_current_boundary(
                    time.monotonic()
                )
                sustained_origin_perf_ms = page.evaluate("() => performance.now()")
                baseline_state = page.evaluate(READ_JS)
                baseline_animations = active_animation_snapshot(page)
                sustained_window = sustained_capture_plan(
                    group,
                    baseline_animations,
                    target_bbox=target_binding.get("bbox") or [],
                    fps=temporal_video_fps,
                )
                sustained_duration_s = float(sustained_window["duration_s"])
                sustained_observation_duration_s = float(
                    sustained_window.get("observation_duration_s")
                    or sustained_duration_s
                )

                if sustained_window.get("observe_runtime_cycle"):
                    baseline_signature = sustained_observable_state_signature(
                        page, target_binding
                    )
                    observation_started = time.monotonic()
                    state_departed = False
                    observed_return_s: float | None = None
                    while True:
                        elapsed_s = time.monotonic() - observation_started
                        if elapsed_s >= sustained_observation_duration_s:
                            break
                        wait_ms = min(
                            SUSTAINED_CYCLE_OBSERVATION_POLL_MS,
                            round(
                                (
                                    sustained_observation_duration_s
                                    - elapsed_s
                                )
                                * 1000
                            ),
                        )
                        page.wait_for_timeout(max(1, wait_ms))
                        sustained_recorder.capture_current_browser_frame()
                        signature = sustained_observable_state_signature(
                            page, target_binding
                        )
                        elapsed_s = time.monotonic() - observation_started
                        if baseline_signature and signature:
                            if signature != baseline_signature:
                                state_departed = True
                            elif (
                                state_departed
                                and elapsed_s >= SUSTAINED_VIDEO_DURATION_S
                            ):
                                observed_return_s = elapsed_s
                                break
                    if observed_return_s is not None:
                        sustained_observation_duration_s = min(
                            SUSTAINED_COMPLETE_CYCLE_OBSERVATION_MAX_DURATION_S,
                            max(
                                SUSTAINED_VIDEO_DURATION_S,
                                observed_return_s + 1.0 / max(1, temporal_video_fps),
                            ),
                        )
                        sustained_duration_s = min(
                            SUSTAINED_COMPLETE_CYCLE_MAX_DURATION_S,
                            sustained_observation_duration_s,
                        )
                        sustained_window.update(
                            {
                                "duration_s": round(sustained_duration_s, 4),
                                "observation_duration_s": round(
                                    sustained_observation_duration_s, 4
                                ),
                                "selection_reason": (
                                    "complete_cycle_contract_observed_target_state_return"
                                ),
                                "runtime_cycle_period_s": round(
                                    observed_return_s, 4
                                ),
                                "observable_state_departed": True,
                                "observable_state_returned": True,
                            }
                        )
                        remaining_s = max(
                            0.0,
                            sustained_observation_duration_s
                            - (time.monotonic() - observation_started),
                        )
                        capture_compositor_frames_until(
                            page,
                            sustained_recorder,
                            deadline=time.monotonic() + remaining_s,
                            fps=temporal_video_fps,
                        )
                    else:
                        sustained_window.update(
                            {
                                "selection_reason": (
                                    "complete_cycle_contract_observation_hard_cap_no_state_return"
                                ),
                                "observable_state_departed": state_departed,
                                "observable_state_returned": False,
                            }
                        )
                        capture_compositor_frames_until(
                            page,
                            sustained_recorder,
                            deadline=time.monotonic() + 0.12,
                            fps=temporal_video_fps,
                        )
                else:
                    capture_compositor_frames_until(
                        page,
                        sustained_recorder,
                        deadline=(
                            time.monotonic() + sustained_observation_duration_s
                        ),
                        fps=temporal_video_fps,
                    )
                final_state = page.evaluate(READ_JS)
                final_animations = active_animation_snapshot(page)
                sustained_end_wall = time.monotonic()
                sustained_end_perf_ms = page.evaluate("() => performance.now()")
                sustained_name = f"page_{page_no}_sustained_{temporal_video_fps}fps.mp4"
                sustained_video = sustained_recorder.stop_and_encode(
                    screenshots_dir / sustained_name,
                    fps=temporal_video_fps,
                    duration_s=sustained_duration_s,
                    source_duration_s=sustained_observation_duration_s,
                    keyframe_dir=screenshots_dir,
                    keyframe_times_s=compact_keyframe_times(
                        sustained_observation_duration_s, count=5
                    ),
                    keyframe_prefix=f"page_{page_no}_sustained_keyframe",
                    origin_label="post_settle_episode_start",
                )
                if temporal_video_enabled and not sustained_video.get("available"):
                    raise RuntimeError(
                        f"P{page_no} sustained temporal evidence is incomplete: "
                        f"{sustained_video.get('reason', 'unknown error')}"
                    )
                if sustained_video.get("available"):
                    sustained_video["file"] = sustained_name
                    sustained_video["episode_scope"] = (
                        "settled content -> selected sustained observation window"
                    )
                sustained_video["sampling_window"] = dict(sustained_window)
                sustained_video["actual_sampling_duration_s"] = round(
                    sustained_observation_duration_s, 4
                )
                sustained_video["compact_playback_duration_s"] = round(
                    float(sustained_video.get("duration_s") or sustained_duration_s), 4
                )
                target_video: Dict[str, Any] = {
                    "available": False,
                    "reason": (
                        "wysiwyg_full_page_only"
                        if wysiwyg_full_page_only
                        else "not_declared"
                    ),
                }
                if (
                    not wysiwyg_full_page_only
                    and is_declared
                    and target_binding.get("valid")
                    and len(target_binding.get("bbox") or []) == 4
                ):
                    target_name = f"page_{page_no}_sustained_target_{temporal_video_fps}fps.mp4"
                    target_video = sustained_recorder.encode_captured_region(
                        screenshots_dir / target_name,
                        crop_box=target_binding["bbox"],
                        fps=temporal_video_fps,
                        duration_s=sustained_duration_s,
                        keyframe_dir=screenshots_dir,
                        keyframe_times_s=compact_keyframe_times(
                            sustained_duration_s, count=5
                        ),
                        keyframe_prefix=f"page_{page_no}_sustained_target_keyframe",
                        origin_label="post_settle_episode_start",
                    )
                    if target_video.get("available"):
                        target_video["file"] = target_name
                        target_video["sampling_window"] = dict(sustained_window)
                        target_video["actual_sampling_duration_s"] = round(
                            float(target_video.get("duration_s") or sustained_duration_s),
                            4,
                        )
                        target_rows = [
                            row
                            for row in target_video.get("keyframes") or []
                            if isinstance(row, Mapping) and row.get("file")
                        ]
                        adjacent = []
                        for left, right in zip(target_rows, target_rows[1:]):
                            try:
                                delta = pixel_delta_bytes(
                                    (screenshots_dir / str(left["file"])).read_bytes(),
                                    (screenshots_dir / str(right["file"])).read_bytes(),
                                )
                            except Exception:
                                continue
                            adjacent.append(
                                {
                                    "before": str(left["file"]),
                                    "after": str(right["file"]),
                                    "pixel_delta": round(float(delta), 6),
                                }
                            )
                        if adjacent:
                            target_video["strongest_adjacent_pair"] = max(
                                adjacent,
                                key=lambda row: float(row["pixel_delta"]),
                            )
                keyframe_rows = [
                    row
                    for row in sustained_video.get("keyframes") or []
                    if isinstance(row, Mapping) and row.get("file")
                ]
                deltas = []
                for left, right in zip(keyframe_rows, keyframe_rows[1:]):
                    try:
                        deltas.append(
                            pixel_delta_bytes(
                                (screenshots_dir / str(left["file"])).read_bytes(),
                                (screenshots_dir / str(right["file"])).read_bytes(),
                            )
                        )
                    except Exception:
                        continue
                samples = [
                    {
                        "label": f"page_{page_no}_sustained_{index}",
                        "screenshot": str(row["file"]),
                        "sample_elapsed_s": float(row.get("source_time_s") or 0.0),
                        "state": baseline_state if index == 0 else final_state,
                        "active_animations": (
                            baseline_animations if index == 0 else final_animations
                        ),
                    }
                    for index, row in enumerate(keyframe_rows)
                ]
                sustained_timeline = [
                    {
                        "t_rel_ms": round(
                            float(row.get("requested_time_s") or 0.0) * 1000.0, 3
                        ),
                        "t_rel_s": round(
                            float(row.get("requested_time_s") or 0.0), 4
                        ),
                        "phase": (
                            "baseline"
                            if index == 0
                            else "episode_end"
                            if index == len(keyframe_rows) - 1
                            else "checkpoint"
                        ),
                        "active_slide": (
                            baseline_state if index == 0 else final_state
                        ).get("activeSlide") or {},
                        "runtime_errors": int(
                            (baseline_state if index == 0 else final_state).get("errs")
                            or 0
                        ),
                        "active_animation_count": len(
                            baseline_animations if index == 0 else final_animations
                        ),
                        "source_frame": str(row["file"]),
                    }
                    for index, row in enumerate(keyframe_rows)
                ]
                final_sustained_state = (samples[-1].get("state") or {}) if samples else {}
                sustained_media_identity = bind_formal_media_page_identity(
                    sustained_video,
                    expected_page=page_no,
                    state=final_sustained_state,
                    total_pages=page_count,
                    navigation_verified=bool(continuous_nav.get("verified")),
                )
                if target_video:
                    bind_formal_media_page_identity(
                        target_video,
                        expected_page=page_no,
                        state=final_sustained_state,
                        total_pages=page_count,
                        navigation_verified=bool(continuous_nav.get("verified")),
                    )
                sustained_page_identity_valid = bool(
                    continuous_nav.get("verified")
                    and samples
                    and sustained_media_identity["matches"]
                    and all(
                        _state_matches_expected_page(
                            sample.get("state") or {},
                            expected_page=page_no,
                            total_pages=page_count,
                        )
                        for sample in samples
                    )
                )
                sustained_media_identity["matches"] = sustained_page_identity_valid
                sustained_video["page_identity_matches"] = sustained_page_identity_valid
                sustained_video["page_identity"][
                    "matches"
                ] = sustained_page_identity_valid
                if target_video:
                    target_video["page_identity_matches"] = (
                        sustained_page_identity_valid
                    )
                    target_video["page_identity"][
                        "matches"
                    ] = sustained_page_identity_valid
                if not sustained_page_identity_valid:
                    sustained_media_identity["diagnostic"] = (
                        f"sustained P{page_no} expected={page_no} "
                        f"observed={sustained_media_identity.get('observed_page')}"
                    )
                sustained_timeline.extend(
                    [
                        {
                            "t_rel_ms": round(sustained_duration_s * 1000.0, 3),
                            "t_rel_s": sustained_duration_s,
                            "phase": "page_identity",
                            "expected_page": page_no,
                            "matches": sustained_page_identity_valid,
                            "active_slide": final_sustained_state.get("activeSlide") or {},
                        },
                        {
                            "t_rel_ms": round(sustained_duration_s * 1000.0, 3),
                            "t_rel_s": sustained_duration_s,
                            "phase": "runtime",
                            "runtime_errors": int(final_sustained_state.get("errs") or 0),
                        },
                    ]
                )
                continuous_page_trace = {
                    "group_id": group.get("id"),
                    "declared_contract": is_declared,
                    "episode_id": f"sustained:P{page_no}",
                    "page": page_no,
                    "deck_sha256": deck_sha256,
                    "time_origin": "first_target_page_activation",
                    "fresh_page_session": {
                        "fresh_document_load": True,
                        "document_load_started_monotonic_s": round(fresh_document_wall, 6),
                        "document_loaded_after_ms": round(
                            (document_loaded_wall - fresh_document_wall) * 1000.0, 3
                        ),
                        "document_loaded_performance_ms": round(
                            float(document_loaded_perf_ms), 3
                        ),
                        "first_target_page_activation_after_load_ms": round(
                            (target_page_activated_wall - document_loaded_wall) * 1000.0, 3
                        ),
                        "first_target_page_activation_performance_ms": round(
                            float(target_page_activated_perf_ms), 3
                        ),
                        "content_settled_after_activation_ms": round(
                            (content_settled_wall - target_page_activated_wall) * 1000.0, 3
                        ),
                        "content_settled_performance_ms": round(
                            float(content_settled_perf_ms), 3
                        ),
                        "recording_started_after_activation_ms": round(
                            (sustained_origin - target_page_activated_wall) * 1000.0, 3
                        ),
                        "recording_started_performance_ms": round(
                            float(sustained_origin_perf_ms), 3
                        ),
                        "recording_ended_after_activation_ms": round(
                            (sustained_end_wall - target_page_activated_wall) * 1000.0, 3
                        ),
                        "recording_ended_performance_ms": round(
                            float(sustained_end_perf_ms), 3
                        ),
                    },
                    "content_settle": content_settle,
                    "evidence_valid": bool(
                        sustained_video.get("available")
                        and sustained_page_identity_valid
                    ),
                    "invalid_reasons": (
                        []
                        if sustained_video.get("available")
                        and sustained_page_identity_valid
                        else (
                            (
                                []
                                if sustained_video.get("available")
                                else ["full_page_sustained_media_unavailable"]
                            )
                            + (
                                []
                                if sustained_page_identity_valid
                                else ["sustained_page_identity_mismatch"]
                            )
                        )
                    ),
                    "target_binding": target_binding,
                    "target_locator_frame": (
                        str(samples[0].get("screenshot") or "") if samples else ""
                    ),
                    "roi": {
                        "target": list(target_binding.get("bbox") or [0, 0, 1280, 720]),
                        "reference": [16, 16, 160, 90],
                        "target_labels": list(group.get("target_labels") or []),
                        "attribution": (
                            "query_bound_runtime_target"
                            if target_binding.get("valid")
                            else "unresolved_query_target_no_score_fallback"
                        ),
                    },
                    "temporal_video": sustained_video,
                    "target_temporal_video": target_video,
                    "sampling_window": dict(sustained_window),
                    "action_timeline": {
                        "origin": "post_settle_episode_start",
                        "clock": TIMELINE_CLOCK,
                        "events": sustained_timeline,
                    },
                    "samples": samples,
                    "pixel_deltas": deltas,
                    "mean_delta": round(sum(deltas) / len(deltas), 5) if deltas else 0.0,
                    "max_delta": max(deltas) if deltas else 0.0,
                    "source_span": group.get("source_span"),
                    "navigation": continuous_nav,
                }
                if is_declared:
                    sustained_valid = bool(continuous_page_trace["evidence_valid"])
                    sustained_episode_id = str(continuous_page_trace["episode_id"])
                    unit_media = sustained_video
                    continuous_page_trace["unit_evidence"] = build_temporal_unit_evidence(
                        group["unit_plan"],
                        episode_id=sustained_episode_id,
                        outcome="scoreable" if sustained_valid else "evaluator_invalid",
                        timeline=sustained_timeline,
                        checkpoint_frames=temporal_checkpoint_frames(unit_media),
                        evidence_refs=(
                            "probes/continuous_trace.json",
                            str(unit_media.get("file") or ""),
                        ),
                        invalid_reasons=continuous_page_trace.get("invalid_reasons") or [],
                        target_binding=target_binding,
                    )
                continuous_trace["pages"][str(page_no)] = continuous_page_trace


                write_json(probes_dir / "continuous_trace.json", continuous_trace)

            if probe_role == "sustained":
                errors = page.evaluate(ERRS_JS)
                console_messages.extend([f"window_error: {error}" for error in errors])
                probe_environment["resource_cache"] = resource_cache.manifest()
                write_json(probes_dir / "navigation.json", navigation_trace)
                write_json(probes_dir / "continuous_trace.json", continuous_trace)
                write_json(
                    probes_dir / "console_errors.json",
                    {"console_messages": console_messages, "page_errors": page_errors},
                )
                write_json(probes_dir / "environment.json", probe_environment)
                ctx.close()
                return {
                    "probe_role": "sustained",
                    "navigation": navigation_trace,
                    "entry": {"pages": {}, "skipped_by_probe_role": "sustained"},
                    "continuous": continuous_trace,
                    "process": {"pages": {}, "skipped_by_probe_role": "sustained"},
                    "interaction": {"pages": {}, "skipped_by_probe_role": "sustained"},
                    "motion_semantics": {
                        "contracts": {},
                        "pages": {},
                        "skipped_by_probe_role": "sustained",
                    },
                    "static": {"skipped_by_probe_role": "sustained"},
                    "console": {
                        "console_messages": console_messages,
                        "page_errors": page_errors,
                    },
                    "environment": probe_environment,
                }

            temporal_process_items = iter_case_probe_items(
                case,
                strategy_prefixes=(PROCESS_PATH_STRATEGY, AUTO_STAGED_STRATEGY),
            )


            process_page, process_item = find_case_probe_item(
                case,
                strategy_prefixes=("process.manual_step_sequence",),
            )
            legacy_process_probe_enabled = bool(process_item) or not temporal_process_items
            process_page = process_page or min(3, page_count)
            process_nav = enter_for_entry(process_page)
            page.wait_for_timeout(120)
            finalize_entry_navigation(process_nav, process_page)
            ensure_probe_page(process_nav, process_page)
            process_page_verified = bool(
                process_nav.get(
                    "evidence_page_verified",
                    process_nav.get("verified"),
                )
            )
            process_structured = process_item.get("structured", {}) if isinstance(process_item, dict) else {}
            process_trigger_targets = [
                str(value)
                for value in process_structured.get("trigger_targets", []) or []
                if str(value).strip()
            ]
            process_response_targets = [
                str(value)
                for value in process_structured.get("response_targets", []) or []
                if str(value).strip()
            ]
            process_strategy_id = process_structured.get("strategy_id") or infer_strategy_id(
                str(process_item.get("kind") or "process_motion"),
                str(process_structured.get("trigger") or "manual_step_control"),
                str(process_structured.get("scoring_mode") or ""),
            )
            is_auto_process = process_strategy_id == "process.auto_staged_sequence"
            process_contract_id = str(
                process_item.get("selection_id")
                or process_item.get("id")
                or process_strategy_id
            ) if process_item else ""
            explicit_process_units = process_structured.get("declared_units")
            process_unit_plan = (
                interaction_declared_unit_plan(
                    process_structured,
                    contract_id=process_contract_id,
                )
                if process_contract_id
                and isinstance(explicit_process_units, list)
                and explicit_process_units
                else {"declared_units": []}
            )
            process_declared_units = list(process_unit_plan.get("declared_units") or [])
            process_sampling_plan = process_structured.get("sampling_plan")
            process_sampling_plan = (
                process_sampling_plan
                if isinstance(process_sampling_plan, Mapping)
                else {}
            )
            process_operation_plan = (
                interaction_declared_operation_plan(
                    process_structured,
                    unit_plan=process_unit_plan,
                )
                if process_declared_units
                and isinstance(process_sampling_plan.get("operations"), Sequence)
                and not isinstance(
                    process_sampling_plan.get("operations"),
                    (str, bytes),
                )
                else None
            )
            process_frames = []
            process_actions = []
            prev_png = None
            deltas = []
            state_signatures = set()
            visual_state_pngs: List[bytes] = []
            ambient_page = continuous_trace.get("pages", {}).get(str(process_page), {})
            ambient_max_delta = float(ambient_page.get("max_delta") or 0.0)
            visual_state_threshold = max(0.003, ambient_max_delta * 3.0 + 0.0005)
            process_recorder: Optional[TemporalScreencast] = None
            process_origin_s: Optional[float] = None
            process_video: Dict[str, Any] = {}
            process_terminal_state: Dict[str, Any] = {}
            replay_recorder: Optional[TemporalScreencast] = None
            replay_origin_s: Optional[float] = None
            replay_video: Dict[str, Any] = {}
            replay_baseline_state: Dict[str, Any] = {}
            replay_final_state: Dict[str, Any] = {}

            def relative_time(origin: Optional[float]) -> float:
                return round(max(0.0, time.monotonic() - origin), 4) if origin is not None else 0.0

            def process_target_visibility() -> List[Dict[str, Any]]:
                if not process_response_targets:
                    return []
                try:
                    return list(
                        page.evaluate(
                            r"""targets => {
                              const root = document.querySelector('.slide.active[data-slide], section.active[data-slide], [data-slide].active')
                                || document.querySelector('.slide.active, section.active') || document.body;
                              const numberWords = {one:'1',two:'2',three:'3',four:'4',five:'5',six:'6',seven:'7',eight:'8',nine:'9',ten:'10'};
                              const stop = new Set(['a','an','and','as','at','by','for','from','in','into','of','on','or','the','to','with','namely','make','this','its','their']);
                              const tokens = value => (String(value||'').toLowerCase().replace(/-/g,' ').match(/[a-z0-9]+|[\u4e00-\u9fff]+/g)||[])
                                .map(t=>numberWords[t]||t).map(t=>(/^\d+$/.test(t)?String(Number(t)):t))
                                .map(t=>(t.length>3&&t.endsWith('s')&&!t.endsWith('ss'))?t.slice(0,-1):t)
                                .filter(t=>t&&!stop.has(t));
                              const tokenMatches = (required, candidate) => {
                                if(required===candidate) return true;
                                const cjk=/^[\u4e00-\u9fff]+$/;
                                return cjk.test(required)&&cjk.test(candidate)&&required.length>=2&&candidate.length>=2
                                  && (required.includes(candidate)||candidate.includes(required));
                              };
                              const effectiveOpacity = el => {
                                let opacity=1, node=el, depth=0;
                                while(node&&node.nodeType===1&&depth<40){
                                  const s=getComputedStyle(node);
                                  if(s.display==='none'||s.visibility==='hidden') return 0;
                                  opacity*=Math.max(0,Math.min(1,Number(s.opacity||'1')));
                                  node=node.parentElement; depth++;
                                }
                                return opacity;
                              };
                              const nodes = Array.from(root.querySelectorAll('*')).filter(el=>{
                                const r=el.getBoundingClientRect();
                                return r.width>1&&r.height>1&&r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth;
                              }).map(el=>{
                                const r=el.getBoundingClientRect();
                                const text=(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim();
                                return {el,text,tokens:new Set(tokens(text)),opacity:effectiveOpacity(el),area:r.width*r.height,bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)]};
                              }).filter(row=>row.text&&row.tokens.size&&row.area<(innerWidth*innerHeight*0.72)&&row.text.length<700);
                              return targets.map(target=>{
                                const required=[...new Set(tokens(target))];
                                const tokenEvidence={};
                                for(const token of required){
                                  const matches=nodes.filter(row=>[...row.tokens].some(candidate=>tokenMatches(token,candidate)))
                                    .sort((a,b)=>a.area-b.area||b.opacity-a.opacity);
                                  if(matches.length){
                                    const best=matches[0];
                                    tokenEvidence[token]={opacity:Number(best.opacity.toFixed(3)),bbox:best.bbox,text:best.text.slice(0,180)};
                                  }
                                }
                                const covered=Object.keys(tokenEvidence);
                                const coverage=required.length?covered.length/required.length:0;
                                const minOpacity=covered.length?Math.min(...covered.map(token=>tokenEvidence[token].opacity)):0;
                                return {
                                  target,
                                  required_tokens:required,
                                  covered_tokens:covered,
                                  coverage:Number(coverage.toFixed(3)),
                                  min_effective_opacity:Number(minOpacity.toFixed(3)),
                                  present:coverage>=0.65,
                                  readable:coverage>=0.65&&minOpacity>=0.35,
                                  emphasized:coverage>=0.65&&minOpacity>=0.8,
                                  token_evidence:tokenEvidence
                                };
                              });
                            }""",
                            process_response_targets,
                        )
                    )
                except Exception:
                    return []

            def process_dom_state() -> str:
                try:
                    return str(
                        page.evaluate(
                            r"""() => {
                              const root = document.querySelector('.slide.active[data-slide], section.active[data-slide], [data-slide].active')
                                || document.querySelector('.slide.active, section.active') || document.body;
                              const rows = [];
                              const nodes = [root, ...Array.from(root.querySelectorAll('*'))].slice(0, 600);
                              for (const el of nodes) {
                                const cls = typeof el.className === 'string' ? el.className : '';
                                const data = {};
                                for (const [key, value] of Object.entries(el.dataset || {})) {
                                  if (/step|state|status|mode|phase|current|selected|active|shown|reveal|index/i.test(key)) data[key] = value;
                                }
                                const attrs = {};
                                for (const name of ['aria-selected','aria-expanded','aria-current','aria-pressed','aria-hidden']) {
                                  if (el.hasAttribute && el.hasAttribute(name)) attrs[name] = el.getAttribute(name);
                                }
                                const stateClass = /(^|\s)(active|shown|selected|current|open|revealed|visible|complete|completed|done)(\s|$)/i.test(cls);
                                const interactive = !!(el.matches && el.matches('button,[role="button"],input,select,[tabindex],[data-step],[data-state],[data-status]'));
                                let opacity = 1;
                                try { opacity = Number(getComputedStyle(el).opacity || '1'); } catch (_) {}
                                const dimmed = opacity < 0.98;
                                if (el === root || stateClass || interactive || dimmed || Object.keys(data).length || Object.keys(attrs).length) {
                                  rows.push({
                                    tag: (el.tagName || '').toLowerCase(),
                                    id: el.id || '',
                                    cls: cls.slice(0, 220),
                                    text: interactive ? ((el.innerText || el.textContent || '').replace(/\s+/g,' ').trim().slice(0,180)) : '',
                                    data,
                                    attrs,
                                    disabled: !!el.disabled,
                                    opacity: Number(opacity.toFixed(2))
                                  });
                                }
                                if (rows.length >= 220) break;
                              }
                              return JSON.stringify(rows);
                            }"""
                        )
                    )
                except Exception:
                    return ""

            def enrich_process_state(state: Dict[str, Any]) -> Dict[str, Any]:
                enriched = dict(state or {})
                enriched["processDomState"] = process_dom_state()
                enriched["targetVisibility"] = process_target_visibility()
                return enriched

            def read_state_with_png() -> Tuple[bytes, Dict[str, Any]]:
                return page.screenshot(clip=vp_clip), enrich_process_state(page.evaluate(READ_JS))

            def capture_process_frame(label: str, *, count_for_progression: bool = True) -> Dict[str, Any]:
                nonlocal prev_png
                name = f"page_{process_page}_process_{len(process_frames)}.png"
                frame = capture_frame(page, screenshots_dir / name, vp_clip, label, cdp=cdp)
                frame["state"] = enrich_process_state(frame.get("state", {}))
                frame["layout_snapshot"] = page_layout_snapshot(page, cdp=cdp)
                if prev_png is not None:
                    deltas.append(pixel_delta_bytes(prev_png, frame["_png"]))
                prev_png = frame["_png"]
                visual_new = False
                if count_for_progression:
                    visual_new = not visual_state_pngs or all(
                        pixel_delta_bytes(previous, frame["_png"]) >= visual_state_threshold
                        for previous in visual_state_pngs
                    )
                    if visual_new:
                        visual_state_pngs.append(frame["_png"])
                frame.pop("_png", None)
                frame["counted_for_progression"] = count_for_progression
                frame["visual_new_state"] = visual_new
                process_frames.append(frame)
                if count_for_progression:
                    state_signatures.add(semantic_process_signature(frame.get("state", {})))
                return frame


            no_input_reset_actions = []
            no_input_activation: Dict[str, Any] = {}
            try:
                recovery = reload_evidence_document(page, expected_url=deck_url)
                if recovery.get("recovered"):
                    reload_recoveries.append(
                        {"context": "process_initialization", "page": process_page, **recovery}
                    )
                no_input_activation = nav_to_page(
                    page,
                    process_page,
                    total_pages=page_count,
                    step_wait_ms=0,
                    min_wait_ms=0,
                    direct_first=False,
                )
            except Exception as exc:
                no_input_activation = {"verified": False, "error": str(exc)[:220]}
            process_nav["probe_fresh_activation"] = no_input_activation
            process_nav["evidence_page_verified"] = bool(no_input_activation.get("verified"))
            process_nav["evidence_access_mode"] = (
                "fresh_document_user_navigation_for_process_probe"
                if no_input_activation.get("verified")
                else "evidence_access_failed"
            )
            active_page_content = wait_for_active_page_content(process_page)
            passive_before_png, passive_before_state = read_state_with_png()
            entry_settle = wait_for_content_animation_settle(
                page,
                initial_wait_ms=350,
                max_wait_ms=1800,
            )
            settled_png, settled_state = read_state_with_png()
            capture_process_frame(f"page_{process_page}_process_initial")
            page.wait_for_timeout(1200)
            passive_after_png, passive_after_state = read_state_with_png()
            passive_delta = pixel_delta_bytes(settled_png, passive_after_png)
            structural_change_during_entry = bool(
                semantic_process_signature(passive_before_state, include_target_visibility=False)
                != semantic_process_signature(settled_state, include_target_visibility=False)
            )
            post_settle_change = bool(
                semantic_process_signature(settled_state)
                != semantic_process_signature(passive_after_state)
            )
            auto_advanced_before_input = process_auto_advanced_without_input(
                post_settle_change=post_settle_change,
                navigation_only=is_deck_navigation(passive_before_state, passive_after_state),
            )
            no_input_reset_actions.append(
                {
                    "phase": "no_input_observation",
                    "action": "wait_without_input",
                    "accepted": auto_advanced_before_input,
                    "semantic_state_changed": auto_advanced_before_input,
                    "pixel_delta": round(passive_delta, 5),
                    "entry_settle": entry_settle,
                    "active_page_content": active_page_content,
                    "structural_change_during_entry": structural_change_during_entry,
                    "post_settle_change": post_settle_change,
                    "before_text": str(passive_before_state.get("visibleText") or "")[:1200],
                    "after_text": str(passive_after_state.get("visibleText") or "")[:1200],
                    "fresh_activation": no_input_activation,
                }
            )
            if auto_advanced_before_input and legacy_process_probe_enabled:
                capture_process_frame(
                    f"page_{process_page}_process_after_no_input_wait",
                    count_for_progression=False,
                )
                initial_controls = ranked_manual_step_controls(page)
                initial_reset_controls = [c for c in initial_controls if c.get("manual_role") == "reset"]
                if initial_reset_controls:
                    cand = initial_reset_controls[0]
                    bbox = cand.get("bbox") or [0, 0, 0, 0]
                    before_png, before_state = read_state_with_png()
                    reset_row: Dict[str, Any] = {
                        "phase": "no_input_reset_restore",
                        "action": "click_reset_after_detected_auto_advance",
                        "target": {
                            "text": cand.get("text"),
                            "name": cand.get("name"),
                            "bbox": bbox,
                            "manual_role": cand.get("manual_role"),
                        },
                    }
                    try:
                        page.mouse.click(bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2)
                        page.wait_for_timeout(750)
                        after_png, after_state = read_state_with_png()
                        semantic_reset_change = (
                            semantic_process_signature(before_state)
                            != semantic_process_signature(after_state)
                        )
                        reset_row.update(
                            {
                                "clicked": True,
                                "accepted": bool(
                                    semantic_reset_change
                                    and not is_deck_navigation(before_state, after_state)
                                ),
                                "semantic_state_changed": semantic_reset_change,
                                "pixel_delta": round(pixel_delta_bytes(before_png, after_png), 5),
                            }
                        )
                        if reset_row["accepted"]:
                            capture_process_frame(
                                f"page_{process_page}_process_after_no_input_reset",
                                count_for_progression=False,
                            )
                            state_signatures.clear()
                            visual_state_pngs.clear()
                            prev_png = None
                            capture_process_frame(f"page_{process_page}_process_initial_after_reset")
                    except Exception as exc:
                        reset_row.update({"clicked": False, "accepted": False, "error": str(exc)[:200]})
                    no_input_reset_actions.append(reset_row)

            auto_timed_samples: List[Dict[str, Any]] = []
            auto_state_order: List[str] = []
            auto_replay_state_order: List[str] = []
            if is_auto_process:
                stable_rounds = 0
                previous_signature = ""
                for timed_index in range(1, 13):
                    page.wait_for_timeout(350)
                    captured = capture_process_frame(
                        f"page_{process_page}_process_auto_{timed_index}"
                    )
                    signature = semantic_process_signature(captured.get("state", {}))
                    if not auto_state_order or signature != auto_state_order[-1]:
                        auto_state_order.append(signature)
                    stable_rounds = stable_rounds + 1 if signature == previous_signature else 0
                    previous_signature = signature
                    auto_timed_samples.append(
                        {
                            "sample_index": timed_index,
                            "elapsed_ms": timed_index * 350,
                            "signature": signature,
                            "visual_new_state": bool(captured.get("visual_new_state")),
                            "target_visibility": (captured.get("state") or {}).get("targetVisibility", []),
                        }
                    )
                    if timed_index >= 5 and stable_rounds >= 2:
                        break
                try:
                    recovery = reload_evidence_document(page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {"context": "auto_process_replay", "page": process_page, **recovery}
                        )
                    replay_activation = nav_to_page(
                        page,
                        process_page,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    if replay_activation.get("verified"):
                        for replay_index in range(1, min(9, len(auto_timed_samples) + 2)):
                            page.wait_for_timeout(350)
                            replay_state = enrich_process_state(page.evaluate(READ_JS))
                            signature = semantic_process_signature(replay_state)
                            if not auto_replay_state_order or signature != auto_replay_state_order[-1]:
                                auto_replay_state_order.append(signature)
                except Exception as exc:
                    process_actions.append(
                        {
                            "phase": "auto_replay_observation",
                            "action": "reenter_and_observe_without_input",
                            "accepted": False,
                            "error": str(exc)[:220],
                        }
                    )

            if process_item:
                process_recorder = TemporalScreencast(cdp)
                process_recorder.start()
                process_origin_s = time.monotonic()
                process_recorder.mark_origin(process_origin_s)
                page.wait_for_timeout(250)

            _, declared_replay_probe = find_case_probe_item(
                case,
                kinds=("supporting_control",),
                strategy_prefixes=("interaction.replay_reset",),
                page=process_page,
            )


            max_manual_clicks = (
                int(process_operation_plan["operation_count"])
                if process_operation_plan is not None and declared_replay_probe
                else len(process_declared_units)
                if process_declared_units and declared_replay_probe
                else 0
            )
            stagnant_rounds = 0
            for step_idx in range(1, max_manual_clicks + 1):
                operation = (
                    process_operation_plan["operations"][step_idx - 1]
                    if process_operation_plan is not None
                    else {}
                )
                operation_id = str(operation.get("operation_id") or "")
                operation_unit_id = str(operation.get("unit_id") or "")
                operation_source_target = str(
                    operation.get("source_target") or ""
                )
                controls_now = ranked_manual_step_controls(page)
                advance_controls = declared_advance_controls(
                    controls_now,
                    [operation_source_target]
                    if operation_source_target
                    else process_trigger_targets,
                )
                if not advance_controls:
                    search_coverage = manual_step_search_coverage(
                        page,
                        page_verified=bool(process_page_verified),
                        advance_controls=advance_controls,
                    )
                    resolution_status = (
                        "confirmed_no_actionable_candidate"
                        if search_coverage["exhaustive_for_confirmed_absence"]
                        else "unresolved"
                    )
                    process_actions.append(
                        {
                            "step_index": step_idx,
                            "operation_id": operation_id or None,
                            "unit_id": operation_unit_id or None,
                            "phase": "advance",
                            "action": "no_manual_step_candidate",
                            "target": None,
                            "changed": False,
                            "accepted": False,
                            "resolution_status": resolution_status,
                            "search_coverage": search_coverage,
                            "action_start_t_rel_s": relative_time(process_origin_s),
                            "observed_t_rel_s": relative_time(process_origin_s),
                        }
                    )
                    break
                accepted = False


                for cand in advance_controls[:1]:
                    bbox = cand.get("bbox") or [0, 0, 0, 0]
                    before_png, before_state = read_state_with_png()
                    action_row: Dict[str, Any] = {
                        "step_index": step_idx,
                        "operation_id": operation_id or None,
                        "unit_id": operation_unit_id or None,
                        "phase": "advance",
                        "action": "click_manual_step_candidate",
                        "target": {
                            "text": cand.get("text"),
                            "name": cand.get("name"),
                            "bbox": bbox,
                            "manual_role": cand.get("manual_role"),
                            "nav_like": cand.get("nav_like"),
                            "trigger_match": cand.get("manual_role") in {"advance", "step_node"},
                        },
                        "before_text_len": before_state.get("textLen"),
                        "before_ind": before_state.get("ind"),
                        "action_start_t_rel_s": relative_time(process_origin_s),
                    }
                    try:
                        page.mouse.click(bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2)
                    except Exception as exc:
                        action_row.update(
                            {
                                "clicked": False,
                                "accepted": False,
                                "error": str(exc)[:200],
                                "observed_t_rel_s": relative_time(process_origin_s),
                            }
                        )
                        process_actions.append(action_row)
                        continue


                    page.wait_for_timeout(400)
                    after_png, after_state = read_state_with_png()
                    delta = pixel_delta_bytes(before_png, after_png)
                    deck_nav = is_deck_navigation(before_state, after_state)
                    changed = action_changed(before_state, after_state, delta)
                    after_sig = semantic_process_signature(after_state)
                    semantic_new_state = after_sig not in state_signatures
                    action_row.update(
                        {
                            "clicked": True,
                            "accepted": bool(changed and not deck_nav),
                            "changed": changed,
                            "new_state": semantic_new_state,
                            "semantic_new_state": semantic_new_state,
                            "deck_navigation_rejected": deck_nav,
                            "pixel_delta": round(delta, 5),
                            "after_text_len": after_state.get("textLen"),
                            "after_ind": after_state.get("ind"),
                            "observed_t_rel_s": relative_time(process_origin_s),
                        }
                    )
                    process_actions.append(action_row)
                    if deck_nav:
                        nav_to_page(page, process_page, total_pages=page_count, step_wait_ms=250, min_wait_ms=0)
                        page.wait_for_timeout(250)
                        continue
                    if changed:
                        captured = capture_process_frame(f"page_{process_page}_process_step_{step_idx}")
                        new_state = bool(semantic_new_state or captured.get("visual_new_state"))
                        action_row["visual_new_state"] = bool(captured.get("visual_new_state"))
                        action_row["new_state"] = new_state
                        stagnant_rounds = 0 if new_state else stagnant_rounds + 1
                        accepted = True
                        break
                if not accepted:
                    stagnant_rounds += 1
                if stagnant_rounds >= 2:
                    break

            process_units_by_ordinal = {
                int(unit.get("ordinal") or 0): unit for unit in process_declared_units
            }
            for action in process_actions:
                unit = process_units_by_ordinal.get(int(action.get("step_index") or 0))
                if (
                    unit is not None
                    and str(action.get("phase") or "") == "advance"
                    and not action.get("unit_id")
                ):
                    action["unit_id"] = str(unit["unit_id"])
            process_unit_evidence = (
                build_manual_process_unit_evidence(
                    process_actions,
                    process_declared_units,
                    unit_quantifier=str(process_unit_plan["unit_quantifier"]),
                    minimum_successes=int(process_unit_plan["minimum_successes"]),
                )
                if process_declared_units and not is_auto_process
                else None
            )

            if process_recorder is not None:
                _, process_terminal_state = read_state_with_png()
                process_elapsed_s = max(0.5, relative_time(process_origin_s))
                process_video_name = f"page_{process_page}_manual_process_{temporal_video_fps}fps.mp4"
                process_video = process_recorder.stop_and_encode(
                    screenshots_dir / process_video_name,
                    fps=temporal_video_fps,
                    duration_s=process_elapsed_s,
                    keyframe_dir=screenshots_dir,
                    keyframe_times_s=compact_keyframe_times(process_elapsed_s, count=5),
                    keyframe_prefix=f"page_{process_page}_manual_process_keyframe",
                    origin_label="manual_process_episode_start",
                )
                if process_video.get("available"):
                    process_video["file"] = process_video_name

            _, replay_item = find_case_probe_item(
                case,
                kinds=("supporting_control",),
                strategy_prefixes=("interaction.replay_reset",),
                page=process_page,
            )
            replay_structured = replay_item.get("structured", {}) if isinstance(replay_item, dict) else {}
            replay_declared = bool(replay_item) and bool(process_item)
            process_page_verified = bool(
                process_nav.get("evidence_page_verified", process_nav.get("verified"))
            )
            replay_actions = []
            reset_controls: List[Dict[str, Any]] = []
            replay_terminal_resolution: Dict[str, Any] = {}
            if replay_declared:
                replay_recorder = TemporalScreencast(cdp)
                replay_recorder.start()
                replay_origin_s = time.monotonic()
                replay_recorder.mark_origin(replay_origin_s)
                page.wait_for_timeout(250)

                def advance_to_replay_terminal(
                    cand: Mapping[str, Any],
                    attempt: int,
                ) -> Dict[str, Any]:
                    bbox = cand.get("bbox") or [0, 0, 0, 0]
                    before_png, before_state = read_state_with_png()
                    row: Dict[str, Any] = {
                        "step_index": len(process_actions) + attempt,
                        "phase": "replay_prerequisite_terminal_progress",
                        "action": "click_manual_step_to_replay_terminal",
                        "target": {
                            "text": cand.get("text"),
                            "name": cand.get("name"),
                            "bbox": bbox,
                            "manual_role": cand.get("manual_role"),
                            "trigger_match": True,
                        },
                        "action_start_t_rel_s": relative_time(replay_origin_s),
                    }
                    try:
                        page.mouse.click(
                            bbox[0] + bbox[2] / 2,
                            bbox[1] + bbox[3] / 2,
                        )
                        page.wait_for_timeout(400)
                        after_png, after_state = read_state_with_png()
                        delta = pixel_delta_bytes(before_png, after_png)
                        deck_navigation = is_deck_navigation(
                            before_state,
                            after_state,
                        )
                        changed = action_changed(before_state, after_state, delta)
                        row.update(
                            {
                                "clicked": True,
                                "accepted": bool(changed and not deck_navigation),
                                "changed": changed,
                                "deck_navigation_rejected": deck_navigation,
                                "pixel_delta": round(delta, 5),
                                "observed_t_rel_s": relative_time(replay_origin_s),
                            }
                        )
                        if row["accepted"]:
                            capture_process_frame(
                                (
                                    f"page_{process_page}_process_replay_"
                                    f"terminal_progress_{attempt}"
                                ),
                                count_for_progression=False,
                            )
                    except Exception as exc:
                        row.update(
                            {
                                "clicked": False,
                                "accepted": False,
                                "error": str(exc)[:200],
                                "observed_t_rel_s": relative_time(replay_origin_s),
                            }
                        )
                    return row

                replay_terminal_resolution = resolve_reset_after_terminal(
                    discover_controls=lambda: ranked_manual_step_controls(page),
                    is_reset=lambda control: control.get("manual_role") == "reset",
                    select_advance=lambda controls_now: declared_advance_controls(
                        list(controls_now),
                        process_trigger_targets,
                    ),
                    execute_advance=advance_to_replay_terminal,
                )
                prerequisite_actions = list(
                    replay_terminal_resolution.get("prerequisite_actions") or []
                )
                process_actions.extend(prerequisite_actions)
                replay_actions.extend(prerequisite_actions)
                reset_controls = list(
                    replay_terminal_resolution.get("reset_controls") or []
                )
                _, replay_baseline_state = read_state_with_png()
                if reset_controls:
                    process_terminal_state = dict(replay_baseline_state)
                if reset_controls:
                    cand = reset_controls[0]
                    bbox = cand.get("bbox") or [0, 0, 0, 0]
                    before_png, before_state = read_state_with_png()
                    reset_row: Dict[str, Any] = {
                        "step_index": len(process_actions) + 1,
                        "phase": "replay",
                        "action": "click_replay_reset_candidate",
                        "target": {
                            "text": cand.get("text"),
                            "name": cand.get("name"),
                            "bbox": bbox,
                            "manual_role": cand.get("manual_role"),
                            "trigger_match": True,
                        },
                        "before_text_len": before_state.get("textLen"),
                        "before_ind": before_state.get("ind"),
                        "action_start_t_rel_s": relative_time(replay_origin_s),
                    }
                    try:
                        page.mouse.click(bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2)
                        page.wait_for_timeout(500)
                        after_png, after_state = read_state_with_png()
                        delta = pixel_delta_bytes(before_png, after_png)
                        reset_row.update(
                            {
                                "clicked": True,
                                "accepted": bool(action_changed(before_state, after_state, delta) and not is_deck_navigation(before_state, after_state)),
                                "changed": action_changed(before_state, after_state, delta),
                                "deck_navigation_rejected": is_deck_navigation(before_state, after_state),
                                "pixel_delta": round(delta, 5),
                                "after_text_len": after_state.get("textLen"),
                                "after_ind": after_state.get("ind"),
                                "observed_t_rel_s": relative_time(replay_origin_s),
                            }
                        )
                        if reset_row["accepted"]:
                            capture_process_frame(
                                f"page_{process_page}_process_replay_reset",
                                count_for_progression=False,
                            )
                    except Exception as exc:
                        reset_row.update(
                            {
                                "clicked": False,
                                "accepted": False,
                                "error": str(exc)[:200],
                                "observed_t_rel_s": relative_time(replay_origin_s),
                            }
                        )
                    process_actions.append(reset_row)
                    replay_actions.append(reset_row)
                    if reset_row.get("accepted"):
                        controls_after_reset = ranked_manual_step_controls(page)
                        replay_advance = declared_advance_controls(controls_after_reset, process_trigger_targets)
                        replay_step: Dict[str, Any] = {
                            "step_index": len(process_actions) + 1,
                            "phase": "replay_progress_again",
                            "action": "click_manual_step_after_reset",
                            "target": None,
                            "accepted": False,
                            "changed": False,
                            "action_start_t_rel_s": relative_time(replay_origin_s),
                        }
                        if replay_advance:
                            advance = replay_advance[0]
                            advance_bbox = advance.get("bbox") or [0, 0, 0, 0]
                            replay_step["target"] = {
                                "text": advance.get("text"),
                                "name": advance.get("name"),
                                "bbox": advance_bbox,
                                "manual_role": advance.get("manual_role"),
                                "trigger_match": True,
                            }
                            before_step_png, before_step_state = read_state_with_png()
                            try:
                                page.mouse.click(
                                    advance_bbox[0] + advance_bbox[2] / 2,
                                    advance_bbox[1] + advance_bbox[3] / 2,
                                )
                                page.wait_for_timeout(500)
                                after_step_png, after_step_state = read_state_with_png()
                                step_changed = action_changed(
                                    before_step_state,
                                    after_step_state,
                                    pixel_delta_bytes(before_step_png, after_step_png),
                                )
                                replay_step.update(
                                    {
                                        "clicked": True,
                                        "accepted": bool(step_changed and not is_deck_navigation(before_step_state, after_step_state)),
                                        "changed": step_changed,
                                        "deck_navigation_rejected": is_deck_navigation(before_step_state, after_step_state),
                                        "pixel_delta": round(pixel_delta_bytes(before_step_png, after_step_png), 5),
                                        "observed_t_rel_s": relative_time(replay_origin_s),
                                    }
                                )
                                if replay_step["accepted"]:
                                    capture_process_frame(
                                        f"page_{process_page}_process_replay_progressed_again",
                                        count_for_progression=False,
                                    )
                            except Exception as exc:
                                replay_step.update(
                                    {
                                        "clicked": False,
                                        "accepted": False,
                                        "error": str(exc)[:200],
                                        "observed_t_rel_s": relative_time(replay_origin_s),
                                    }
                                )
                        process_actions.append(replay_step)
                        replay_actions.append(replay_step)
                else:
                    missing_reset = {
                        "step_index": len(process_actions) + 1,
                        "phase": "replay",
                        "action": "no_replay_reset_candidate",
                        "target": None,
                        "accepted": False,
                        "changed": False,
                        "action_start_t_rel_s": relative_time(replay_origin_s),
                        "observed_t_rel_s": relative_time(replay_origin_s),
                    }
                    process_actions.append(missing_reset)
                    replay_actions.append(missing_reset)
                    page.wait_for_timeout(500)

            if replay_recorder is not None:
                _, replay_final_state = read_state_with_png()
                replay_elapsed_s = max(0.5, relative_time(replay_origin_s))
                replay_video_name = f"page_{process_page}_replay_reset_{temporal_video_fps}fps.mp4"
                replay_video = replay_recorder.stop_and_encode(
                    screenshots_dir / replay_video_name,
                    fps=temporal_video_fps,
                    duration_s=replay_elapsed_s,
                    keyframe_dir=screenshots_dir,
                    keyframe_times_s=compact_keyframe_times(replay_elapsed_s, count=5),
                    keyframe_prefix=f"page_{process_page}_replay_reset_keyframe",
                    origin_label="replay_reset_episode_start",
                )
                if replay_video.get("available"):
                    replay_video["file"] = replay_video_name

            controls = ranked_manual_step_controls(page)
            replay_search_coverage: Dict[str, Any] = {}
            replay_resolution_confidence = "low"
            if replay_declared:
                replay_surface = page.evaluate(
                    r"""() => {
                      const root = document.querySelector('.slide.active,section.active,[data-slide].active') || document.body;
                      const visible = el => {
                        const s=getComputedStyle(el), r=el.getBoundingClientRect();
                        return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||1)>.05
                          &&r.width>8&&r.height>8&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth;
                      };
                      const unknown=[...root.querySelectorAll('canvas,svg')].some(el=>{
                        if(!visible(el)) return false;
                        const s=getComputedStyle(el);
                        const listeners=(el.getAttribute('data-eval-listeners')||'');
                        return s.pointerEvents!=='none'&&(s.cursor==='pointer'||/(click|pointerdown|mousedown)/.test(listeners));
                      });
                      const source=(root.innerHTML||'');
                      const controls=[...root.querySelectorAll('button,[role=button],a,[onclick],[data-action],.replay,.reset')];
                      const resetLike=controls.filter(el=>{
                        const blob=[el.innerText||el.textContent||'',el.getAttribute('aria-label')||'',el.id||'',typeof el.className==='string'?el.className:'',el.getAttribute('data-action')||''].join(' ');
                        return /(replay|restart|reset|again|重播|重来|重置|重新|复位)/i.test(blob);
                      });
                      const visibleResetLike=resetLike.filter(visible);
                      const knownUnusable=resetLike.filter(el=>!visible(el));
                      return {
                        unknown_visual_surface_present:unknown,
                        source_behavior_present:
                          visibleResetLike.length>0 ||
                          (resetLike.length===0 && /(replay|restart|reset|重播|重来|重置|复位)/i.test(source)),
                        visible_reset_candidate_count:visibleResetLike.length,
                        known_unusable_reset_candidate_count:knownUnusable.length,
                        known_unusable_reset_candidates:knownUnusable.slice(0,8).map(el=>{
                          const r=el.getBoundingClientRect(),s=getComputedStyle(el);
                          return {text:(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,80),id:el.id||'',bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],display:s.display,visibility:s.visibility,opacity:s.opacity};
                        })
                      };
                    }"""
                )
                replay_source_behavior = bool(
                    reset_controls or replay_surface.get("source_behavior_present")
                )
                replay_unknown_surface = bool(
                    replay_surface.get("unknown_visual_surface_present")
                )
                replay_search_coverage = {
                    "page_accessible": process_page_verified,
                    "dom_aria_text_candidates": True,
                    "event_listener_inventory": True,
                    "bbox_cursor_hit_test": True,
                    "source_behavior_inventory": True,
                    "visual_surface_inventory": True,
                    "locator_completed_without_error": True,
                    "unknown_visual_surface_present": replay_unknown_surface,
                    "source_behavior_present": replay_source_behavior,
                    "known_unusable_candidate_count": int(replay_surface.get("known_unusable_reset_candidate_count") or 0),
                    "known_unusable_candidates": replay_surface.get("known_unusable_reset_candidates") or [],
                    "exhaustive_for_confirmed_absence": bool(
                        process_page_verified
                        and not reset_controls
                        and not replay_unknown_surface
                        and not replay_source_behavior
                    ),
                }
                replay_resolution_confidence = (
                    "high"
                    if reset_controls or replay_search_coverage["exhaustive_for_confirmed_absence"]
                    else "low"
                )
            legacy_process_page_trace = {
                "strategy_id": process_strategy_id,
                "strategy": strategy_short(registry, process_strategy_id),
                "entry_navigation": process_nav,
                "target_resolution_trace": {
                    "strategy_id": process_strategy_id,
                    "contract_location": process_structured.get("location"),
                    "target_objects": process_structured.get("target_objects", []),
                    "trigger_targets": process_structured.get("trigger_targets", []),
                    "response_targets": process_response_targets,
                    "trigger": process_structured.get("trigger"),
                    "candidate_count": len(controls),
                    "ranked_candidates": controls[:12],
                    "chosen_actions": process_actions,
                    "confidence": (
                        "high" if is_auto_process and len(auto_state_order) >= 3
                        else "medium" if is_auto_process and len(auto_state_order) >= 2
                        else "high" if any(
                            a.get("phase") == "advance"
                            and a.get("accepted")
                            and isinstance(a.get("target"), dict)
                            and a["target"].get("trigger_match")
                            for a in process_actions
                        )
                        else "medium" if controls else "low"
                    ),
                    "ranking_policy": (
                        "Auto-staged contracts use no-input dense state sampling; no manual control is required or attempted."
                        if is_auto_process
                        else "Contract-aware manual-step localization: keep in-slide next/continue/step controls even when class/id contains next; reject deck navigation by observed page change, not by label alone."
                    ),
                    "fallback_policy": (
                        "Automatic progression must be proved by a no-input state timeline and cannot be replaced by a final screenshot."
                        if is_auto_process
                        else "If no manual step target is found, no timed wait is allowed to fully satisfy manual-step contract. A bounded locator fallback may select a candidate, but Playwright must still validate the action."
                    ),
                },
                "controls": controls[:30],
                "actions": process_actions,
                "no_input_reset_actions": no_input_reset_actions,
                "no_input_activation": no_input_activation,
                "auto_advanced_before_input": auto_advanced_before_input,
                "auto_process_declared": is_auto_process,
                "auto_timed_samples": auto_timed_samples,
                "auto_state_order": auto_state_order,
                "auto_replay_state_order": auto_replay_state_order,
                "auto_replay_prefix_consistent": bool(
                    is_auto_process
                    and len(auto_state_order) >= 2
                    and auto_replay_state_order[: min(len(auto_state_order), len(auto_replay_state_order))]
                    == auto_state_order[: min(len(auto_state_order), len(auto_replay_state_order))]
                ),
                "replay_declared": replay_declared,
                "replay_terminal_resolution": replay_terminal_resolution,
                "replay_expected_observation": replay_structured.get("expected_observation"),
                "replay_actions": replay_actions,
                "frames": process_frames,
                "target_visibility_matrix": [
                    {
                        "label": frame.get("label"),
                        "targets": (frame.get("state") or {}).get("targetVisibility", []),
                    }
                    for frame in process_frames
                    if frame.get("counted_for_progression")
                ],
                "pixel_deltas": deltas,
                "max_delta": max(deltas) if deltas else 0.0,
                "ambient_max_delta": ambient_max_delta,
                "visual_state_threshold": round(visual_state_threshold, 5),
                "unique_text_snapshots": len({f["state"].get("visibleText", "") for f in process_frames}),
                "accepted_manual_step_count": sum(
                    1 for a in process_actions
                    if a.get("phase") == "advance" and a.get("accepted") and a.get("target", {}).get("trigger_match")
                ),
                "unique_dom_state_count": len(state_signatures),
                "unique_visual_state_count": len(visual_state_pngs),
                "unique_state_count": max(len(state_signatures), len(visual_state_pngs)),
                "max_manual_clicks": max_manual_clicks,
            }
            lifecycle_id = f"manual-process:P{process_page}"
            process_contracts: Dict[str, Dict[str, Any]] = {}
            process_page_verified = bool(
                process_nav.get("evidence_page_verified", process_nav.get("verified"))
            )
            process_terminal_signature = (
                semantic_process_signature(process_terminal_state)
                if process_terminal_state
                else ""
            )
            if process_contract_id:
                process_duration_s = float(process_video.get("duration_s") or 0.5)
                process_contracts[process_contract_id] = {
                    "episode_id": f"process:P{process_page}:{process_contract_id}",
                    "selection_id": process_contract_id,
                    "strategy_id": process_strategy_id,
                    "lifecycle_id": lifecycle_id,
                    "page": process_page,
                    "deck_sha256": deck_sha256,
                    "time_origin": "manual_process_episode_start",
                    "declared_action": "manual_step",
                    "action_timeline": {
                        "origin": "manual_process_episode_start",
                        "clock": TIMELINE_CLOCK,
                        "events": build_manual_process_timeline(
                            process_actions,
                            page=process_page,
                            page_verified=process_page_verified,
                            runtime_errors=int(process_terminal_state.get("errs") or 0),
                            episode_end_s=process_duration_s,
                        ),
                    },
                    "temporal_video": process_video,
                    "unit_evidence": process_unit_evidence,
                    "target_resolution_trace": legacy_process_page_trace["target_resolution_trace"],
                    "baseline_state_signature": (
                        semantic_process_signature(settled_state) if settled_state else ""
                    ),
                    "terminal_state_signature": process_terminal_signature,
                }
            replay_contract_id = str(
                replay_item.get("selection_id")
                or replay_item.get("id")
                or "interaction.replay_reset_control"
            ) if replay_declared else ""
            if replay_contract_id:
                replay_duration_s = float(replay_video.get("duration_s") or 0.5)
                replay_baseline_signature = (
                    semantic_process_signature(replay_baseline_state)
                    if replay_baseline_state
                    else ""
                )
                replay_timeline = build_replay_timeline(
                    replay_actions,
                    page=process_page,
                    page_verified=process_page_verified,
                    runtime_errors=int(replay_final_state.get("errs") or 0),
                    episode_end_s=replay_duration_s,
                    target_resolution_confidence=replay_resolution_confidence,
                    search_coverage=replay_search_coverage,
                    candidate_count=len(reset_controls),
                )
                reset_response_accepted = any(
                    row.get("action") == "click_replay_reset_candidate"
                    and row.get("clicked") is True
                    and row.get("accepted") is True
                    for row in replay_actions
                )
                reset_action_delivered = any(
                    row.get("action") == "click_replay_reset_candidate"
                    and row.get("clicked") is True
                    and (row.get("target") or {}).get("trigger_match") is True
                    for row in replay_actions
                )
                confirmed_absent = bool(
                    replay_search_coverage.get("exhaustive_for_confirmed_absence")
                )
                replay_evidence_valid = bool(
                    process_page_verified
                    and replay_video.get("available")
                    and replay_timeline
                )
                replay_outcome = classify_replay_evidence_outcome(
                    evidence_valid=replay_evidence_valid,
                    action_delivered=reset_action_delivered,
                    response_accepted=reset_response_accepted,
                    confirmed_absent=confirmed_absent,
                )
                replay_invalid_reasons = []
                if replay_outcome == "evaluator_invalid":
                    if not process_page_verified:
                        replay_invalid_reasons.append("replay_page_not_verified")
                    if not replay_video.get("available"):
                        replay_invalid_reasons.append("replay_video_unavailable")
                    if not replay_timeline:
                        replay_invalid_reasons.append("replay_timeline_missing")
                    if not reset_action_delivered and not confirmed_absent:
                        replay_invalid_reasons.append("replay_locator_or_action_unresolved")
                replay_unit_plan = interaction_declared_unit_plan(
                    replay_structured,
                    contract_id=replay_contract_id,
                )
                replay_episode_id = f"replay:P{process_page}:{replay_contract_id}"
                process_contracts[replay_contract_id] = {
                    "episode_id": replay_episode_id,
                    "selection_id": replay_contract_id,
                    "strategy_id": "interaction.replay_reset_control",
                    "lifecycle_id": lifecycle_id,
                    "depends_on_episode_id": f"process:P{process_page}:{process_contract_id}",
                    "page": process_page,
                    "deck_sha256": deck_sha256,
                    "time_origin": "replay_reset_episode_start",
                    "declared_action": "click",
                    "declared_checkpoints": ["terminal_state", "initial_state", "progressed_again"],
                    "action_timeline": {
                        "origin": "replay_reset_episode_start",
                        "clock": TIMELINE_CLOCK,
                        "events": replay_timeline,
                    },
                    "temporal_video": replay_video,
                    "unit_evidence": build_temporal_unit_evidence(
                        replay_unit_plan,
                        episode_id=replay_episode_id,
                        outcome=replay_outcome,
                        timeline=replay_timeline,
                        checkpoint_frames=temporal_checkpoint_frames(replay_video),
                        evidence_refs=(
                            "probes/process_trace.json",
                            str(replay_video.get("file") or ""),
                        ),
                        invalid_reasons=replay_invalid_reasons,
                        target_binding={
                            "confidence": replay_resolution_confidence,
                            "candidate_count": len(reset_controls),
                        },
                    ),
                    "target_resolution_trace": {
                        "strategy_id": "interaction.replay_reset_control",
                        "declared_targets": replay_structured.get("trigger_targets", []),
                        "candidate_count": len(reset_controls),
                        "ranked_candidates": reset_controls[:12],
                        "chosen_actions": replay_actions,
                        "confidence": replay_resolution_confidence,
                        "search_coverage": replay_search_coverage,
                    },
                    "baseline_state_signature": replay_baseline_signature,
                    "process_terminal_state_signature": process_terminal_signature,
                    "terminal_handoff_matches": bool(
                        process_terminal_signature
                        and replay_baseline_signature
                        and process_terminal_signature == replay_baseline_signature
                    ),
                }
            if process_contracts:
                legacy_process_page_trace.update(
                    {
                        "primary_contract_id": process_contract_id or replay_contract_id,
                        "contracts": process_contracts,
                        "lifecycle_id": lifecycle_id,
                    }
                )
            if legacy_process_probe_enabled:
                process_trace["pages"][str(process_page)] = legacy_process_page_trace

            for temporal_page, temporal_item in temporal_process_items:
                temporal_strategy_id = _temporal_strategy_id(temporal_item)
                temporal_contract_id = str(
                    temporal_item.get("selection_id")
                    or temporal_item.get("id")
                    or temporal_strategy_id
                )
                path_recorder: Optional[TemporalScreencast] = None
                path_video_origin = 0.0
                activation_runs: List[Dict[str, Any]] = []
                preparation_runs: Dict[int, Dict[str, Any]] = {}
                preparation_failures: Dict[int, str] = {}
                temporal_identity_watches: Dict[int, Dict[str, Any]] = {}
                departure_page = (
                    temporal_page - 1
                    if temporal_page > 1
                    else min(2, page_count)
                )

                def prepare_temporal_run(target_page: Any, run_index: int) -> Dict[str, Any]:
                    if run_index in preparation_failures:
                        raise RuntimeError(preparation_failures[run_index])
                    if run_index in preparation_runs:
                        return dict(preparation_runs[run_index])

                    if run_index > 0 and path_recorder is not None:
                        try:
                            identity_watch = target_page.evaluate(
                                "() => window.__dynamicEvalEntryIdentityWatch || null"
                            )
                            if (
                                isinstance(identity_watch, Mapping)
                                and int(identity_watch.get("expected") or 0)
                                == temporal_page
                            ):
                                navigation_start = next(
                                    (
                                        float(metric["value"])
                                        for metric in cdp.send(
                                            "Performance.getMetrics"
                                        ).get("metrics", [])
                                        if metric.get("name") == "NavigationStart"
                                    ),
                                    None,
                                )
                                identity_watch = dict(identity_watch)
                                identity_watch[
                                    "navigation_start_browser_timestamp"
                                ] = navigation_start
                                temporal_identity_watches.setdefault(
                                    run_index - 1, identity_watch
                                )
                        except Exception:
                            pass
                    recovery = reload_evidence_document(target_page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {"context": "temporal_process", "page": temporal_page, **recovery}
                        )
                    target_page.wait_for_timeout(80)
                    departure = nav_to_page(
                        target_page,
                        departure_page,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    if not departure.get("verified"):
                        raise RuntimeError(
                            f"temporal page {temporal_page} pre-entry departure was not verified"
                        )
                    target_page.wait_for_timeout(900 if departure_page != temporal_page else 80)
                    departure_identity = read_temporal_page_identity(target_page)
                    preparation = {
                        "run_index": run_index,
                        "mode": (
                            "fresh_reload_to_adjacent_page"
                            if departure_page != temporal_page
                            else "single_page_reload"
                        ),
                        "verified": True,
                        "page_reload_performed": True,
                        "target_page": temporal_page,
                        "departure_page": departure_page,
                        "departure_page_identity": departure_identity,
                        "departure_navigation": departure,
                    }
                    preparation_runs[run_index] = preparation
                    return dict(preparation)

                def activate_temporal_page(target_page: Any, run_index: int) -> None:
                    nonlocal path_video_origin
                    if run_index < 0:
                        activation = enter_for_entry(temporal_page)
                        activation["page_reload_performed"] = True
                        if activation.get("verified") is None:
                            target_page.wait_for_timeout(80)
                            finalize_entry_navigation(activation, temporal_page)
                        ensure_probe_page(activation, temporal_page)
                    else:
                        preparation = preparation_runs.get(run_index)
                        if not preparation or preparation.get("verified") is not True:
                            raise RuntimeError(
                                f"temporal page {temporal_page} run {run_index} was not prepared"
                            )


                        if run_index == 0 and path_recorder is not None:
                            target_page.evaluate(
                                entry_identity_watch_source(temporal_page)
                            )
                        activation = nav_to_page(
                            target_page,
                            temporal_page,
                            total_pages=page_count,
                            step_wait_ms=0,
                            min_wait_ms=0,
                            direct_first=False,
                        )
                        activation.update(
                            {
                                "entry_navigation_mode": (
                                    "prepared_user_navigation"
                                    if run_index == 0
                                    else "user_navigation_reentry"
                                ),
                                "user_navigation_verified": bool(
                                    activation.get("verified")
                                ),
                                "evidence_page_verified": bool(
                                    activation.get("verified")
                                ),
                                "evidence_access_mode": "user_navigation",
                                "previous_page_navigation": preparation.get(
                                    "departure_navigation"
                                ),
                                "pre_entry_preparation_verified": True,
                                "pre_entry_page_identity": preparation.get(
                                    "departure_page_identity"
                                ),
                                "page_reload_performed": False,
                            }
                        )
                        ensure_probe_page(activation, temporal_page)
                        identity = wait_for_entry_page_identity(temporal_page)
                        activation["formal_origin_page_identity"] = identity
                        if not identity.get("verified"):
                            raise RuntimeError(
                                f"temporal page {temporal_page} identity was not verified"
                            )
                        if run_index == 0 and path_recorder is not None:
                            confirmed_ms = identity.get(
                                "confirmed_performance_ms"
                            )
                            navigation_start = next(
                                (
                                    float(metric["value"])
                                    for metric in cdp.send(
                                        "Performance.getMetrics"
                                    ).get("metrics", [])
                                    if metric.get("name") == "NavigationStart"
                                ),
                                None,
                            )
                            if (
                                not isinstance(confirmed_ms, (int, float))
                                or navigation_start is None
                            ):
                                raise RuntimeError(
                                    f"temporal page {temporal_page} target composite boundary was not observed"
                                )
                            target_boundary = (
                                navigation_start + float(confirmed_ms) / 1000.0
                            )
                            path_video_origin = (
                                path_recorder.retain_from_first_browser_frame_at_or_after(
                                    target_boundary
                                )
                            )
                            activation["formal_origin_browser_timestamp"] = round(
                                target_boundary, 6
                            )
                            activation["formal_origin_policy"] = (
                                "first_compositor_frame_at_or_after_target_first_visible_raf"
                            )
                    activation_runs.append({"run_index": run_index, **activation})
                    if not activation.get(
                        "evidence_page_verified", activation.get("verified")
                    ):
                        raise RuntimeError(f"temporal page {temporal_page} activation was not verified")

                try:
                    activate_temporal_page(page, -1)
                    page.wait_for_timeout(80)
                    expected_page_identity = expected_temporal_page_identity(
                        page, temporal_page
                    )
                except Exception as exc:
                    temporal_contract_trace = {
                        "trace_schema_version": TEMPORAL_PROCESS_DISPATCH_VERSION,
                        "contract_id": temporal_contract_id,
                        "selection_id": str(
                            temporal_item.get("selection_id") or temporal_item.get("id") or ""
                        ),
                        "page": temporal_page,
                        "strategy_id": temporal_strategy_id,
                        "handled": True,
                        "collector_invoked": False,
                        "dispatch_status": "page_activation_preflight_failed",
                        "binding_resolution": {
                            "valid": False,
                            "selector_inference_used": False,
                            "errors": ["runtime target resolution was not attempted"],
                        },
                        "target_resolution_trace": {
                            "trace_schema_version": TEMPORAL_TARGET_RESOLUTION_VERSION,
                            "strategy_id": temporal_strategy_id,
                            "resolution_status": "not_attempted_page_activation_failed",
                            "valid": False,
                            "selector_inference_used": False,
                            "errors": [f"{type(exc).__name__}:{str(exc)[:300]}"],
                        },
                        "activation_error": f"{type(exc).__name__}:{str(exc)[:300]}",
                        "temporal_process": None,
                    }
                else:
                    page.wait_for_timeout(820)
                    resolved_item, resolution_trace = resolve_temporal_process_selection(
                        page,
                        temporal_item,
                        out_dir=screenshots_dir,
                    )
                    visual_process_fallback = bool(
                        resolved_item is None
                        and temporal_strategy_id == AUTO_STAGED_STRATEGY
                    )
                    if resolved_item is not None or visual_process_fallback:
                        try:
                            prepare_temporal_run(page, 0)
                        except Exception as exc:
                            preparation_failures[0] = f"{type(exc).__name__}:{str(exc)[:300]}"
                            resolution_trace["pre_entry_preparation"] = {
                                "valid": False,
                                "run_index": 0,
                                "error": preparation_failures[0],
                            }
                        else:
                            resolution_trace["pre_entry_preparation"] = {
                                "valid": True,
                                **preparation_runs[0],
                            }
                            path_recorder = TemporalScreencast(cdp)
                            path_recorder.start()
                            path_video_origin = time.monotonic()
                    try:
                        temporal_contract_trace = dispatch_temporal_process_selection(
                            page,
                            resolved_item or temporal_item,
                            expected_page_identity=expected_page_identity,
                            activate_page=activate_temporal_page,
                            prepare_run=prepare_temporal_run,
                            target_resolution_trace=resolution_trace,
                        )
                        if visual_process_fallback and path_recorder is not None:
                            fallback_unit_plan = selection_declared_unit_plan(
                                temporal_item
                            )
                            fallback_units = list(
                                fallback_unit_plan.get("declared_units") or []
                            )
                            fallback_timeout_ms = min(
                                24_000,
                                max(8_000, len(fallback_units) * 5_000 + 2_000),
                            )
                            activation_started = time.monotonic()
                            activate_temporal_page(page, 0)
                            activation_elapsed_ms = round(
                                (time.monotonic() - path_video_origin) * 1000,
                                3,
                            )
                            activation_duration_ms = round(
                                (time.monotonic() - activation_started) * 1000,
                                3,
                            )
                            page.wait_for_timeout(fallback_timeout_ms)
                            terminal_elapsed_ms = round(
                                (time.monotonic() - path_video_origin) * 1000,
                                3,
                            )
                            terminal_state = page.evaluate(READ_JS)
                            terminal_indicator = read_page_indicator(page, page_count)
                            terminal_page_identity_valid = bool(
                                terminal_indicator
                                and int(terminal_indicator[0]) == temporal_page
                            )
                            primary_activation = next(
                                (
                                    row
                                    for row in activation_runs
                                    if int(row.get("run_index") or 0) == 0
                                ),
                                {},
                            )
                            primary_identity = primary_activation.get(
                                "formal_origin_page_identity"
                            )
                            primary_identity = (
                                primary_identity
                                if isinstance(primary_identity, Mapping)
                                else {}
                            )
                            activation_page_identity_valid = bool(
                                primary_activation.get("evidence_page_verified") is True
                                and primary_identity.get("verified") is True
                                and int(primary_identity.get("actual_page") or 0)
                                == temporal_page
                                and isinstance(
                                    primary_activation.get(
                                        "formal_origin_browser_timestamp"
                                    ),
                                    (int, float),
                                )
                            )
                            runtime_valid = (
                                int((terminal_state or {}).get("errs") or 0) == 0
                            )
                            fallback_events = _normalize_millisecond_events(
                                [
                                    {
                                        "phase": "baseline",
                                        "t_rel_ms": 0.0,
                                        "baseline_kind": "prepared_adjacent_page",
                                        "pre_entry_preparation_verified": True,
                                    },
                                    {
                                        "phase": "activation",
                                        "t_rel_ms": activation_elapsed_ms,
                                        "activation_kind": "prepared_primary_entry",
                                        "completed": True,
                                    },
                                    {
                                        "phase": "checkpoint",
                                        "t_rel_ms": terminal_elapsed_ms,
                                        "checkpoint": "frozen_process_deadline",
                                    },
                                    {
                                        "phase": "episode_end",
                                        "t_rel_ms": terminal_elapsed_ms,
                                    },
                                    {
                                        "phase": "page_identity",
                                        "t_rel_ms": terminal_elapsed_ms,
                                        "expected_page": temporal_page,
                                        "matches": terminal_page_identity_valid,
                                        "verification_scope": "terminal_diagnostic",
                                    },
                                    {
                                        "phase": "runtime",
                                        "t_rel_ms": terminal_elapsed_ms,
                                        "runtime_errors": int(
                                            (terminal_state or {}).get("errs") or 0
                                        ),
                                        "runtime_valid": runtime_valid,
                                    },
                                    {
                                        "phase": "zero_input",
                                        "t_rel_ms": terminal_elapsed_ms,
                                        "trusted_input_event_count": 0,
                                        "zero_input": True,
                                    },
                                ]
                            )
                            temporal_contract_trace.update(
                                {
                                    "dispatch_status": (
                                        "visual_process_fallback_recorded"
                                    ),
                                    "action_timeline": {
                                        "origin": "target_page_exclusive_composite_v23",
                                        "clock": TIMELINE_CLOCK,
                                        "events": fallback_events,
                                    },
                                    "_visual_process_fallback": {
                                        "valid": bool(
                                            activation_page_identity_valid
                                            and runtime_valid
                                        ),
                                        "page_identity_valid": (
                                            activation_page_identity_valid
                                        ),
                                        "terminal_page_identity_valid": (
                                            terminal_page_identity_valid
                                        ),
                                        "runtime_valid": runtime_valid,
                                        "zero_input": True,
                                        "timeout_ms": fallback_timeout_ms,
                                        "activation_duration_ms": activation_duration_ms,
                                    },
                                }
                            )
                    finally:
                        if path_recorder is not None:
                            elapsed_s = max(0.5, time.monotonic() - path_video_origin)
                            target_page_exit_s: Optional[float] = None
                            target_page_exit_observed = False
                            target_page_exit_source_frame_available = False
                            try:
                                identity_watch = temporal_identity_watches.get(0)
                                if not isinstance(identity_watch, Mapping):
                                    current_watch = page.evaluate(
                                        "() => window.__dynamicEvalEntryIdentityWatch || null"
                                    )
                                    identity_watch = (
                                        dict(current_watch)
                                        if isinstance(current_watch, Mapping)
                                        else {}
                                    )
                                    identity_watch[
                                        "navigation_start_browser_timestamp"
                                    ] = next(
                                        (
                                            float(metric["value"])
                                            for metric in cdp.send(
                                                "Performance.getMetrics"
                                            ).get("metrics", [])
                                            if metric.get("name")
                                            == "NavigationStart"
                                        ),
                                        None,
                                    )
                                exit_ms = (
                                    identity_watch.get("exited_performance_ms")
                                    if isinstance(identity_watch, Mapping)
                                    else None
                                )
                                navigation_start = identity_watch.get(
                                    "navigation_start_browser_timestamp"
                                )
                                primary_activation = next(
                                    (
                                        row
                                        for row in activation_runs
                                        if int(row.get("run_index") or 0) == 0
                                    ),
                                    {},
                                )
                                origin_browser_timestamp = primary_activation.get(
                                    "formal_origin_browser_timestamp"
                                )
                                if (
                                    isinstance(exit_ms, (int, float))
                                    and isinstance(navigation_start, (int, float))
                                    and isinstance(
                                        origin_browser_timestamp, (int, float)
                                    )
                                ):
                                    target_page_exit_observed = True
                                    exit_browser_timestamp = (
                                        navigation_start + float(exit_ms) / 1000.0
                                    )
                                    target_frames = [
                                        frame
                                        for frame in path_recorder.frames_snapshot()
                                        if frame.browser_timestamp is not None
                                        and float(frame.browser_timestamp)
                                        >= float(origin_browser_timestamp)
                                        and float(frame.browser_timestamp)
                                        < exit_browser_timestamp
                                    ]
                                    last_target_frame = max(
                                        target_frames,
                                        key=lambda frame: float(
                                            frame.browser_timestamp or 0.0
                                        ),
                                        default=None,
                                    )
                                    if last_target_frame is not None:
                                        target_page_exit_source_frame_available = True
                                        target_page_exit_s = max(
                                            0.0,
                                            last_target_frame.received_at
                                            - path_video_origin,
                                        )
                                    else:
                                        target_page_exit_s = 0.0
                                    elapsed_s = min(
                                        elapsed_s,
                                        target_page_exit_s,
                                    )
                            except Exception:
                                target_page_exit_s = None
                            temporal_evidence = temporal_contract_trace.get("temporal_process") or {}
                            protocol = temporal_evidence.get("protocol") or {}
                            collector_origin = protocol.pop("_collector_origin_monotonic_s", None)
                            video_offset_ms = (
                                (float(collector_origin) - path_video_origin) * 1000.0
                                if isinstance(collector_origin, (int, float))
                                else 0.0
                            )
                            for run in temporal_evidence.get("runs") or []:
                                if not isinstance(run, dict):
                                    continue
                                run["video_window"] = {
                                    "start_s": round(
                                        (
                                            video_offset_ms
                                            + float(
                                                run.get("collector_relative_start_ms") or 0.0
                                            )
                                        )
                                        / 1000.0,
                                        3,
                                    ),
                                    "end_s": round(
                                        (video_offset_ms + float(run.get("collector_relative_end_ms") or 0.0))
                                        / 1000.0,
                                        3,
                                    ),
                                }
                            fallback_facts = temporal_contract_trace.get(
                                "_visual_process_fallback"
                            )
                            if not isinstance(fallback_facts, Mapping):
                                timeline_bundle = build_temporal_process_timeline(
                                    temporal_evidence,
                                    page=temporal_page,
                                    origin="target_page_exclusive_composite_v23",
                                    video_offset_s=video_offset_ms / 1000.0,
                                )
                                temporal_contract_trace.update(timeline_bundle)
                            safe_contract_id = (
                                re.sub(r"[^A-Za-z0-9._-]+", "_", temporal_contract_id).strip("_")
                                or "process_path"
                            )
                            video_name = (
                                f"page_{temporal_page}_{safe_contract_id}_temporal_process_"
                                f"{temporal_video_fps}fps.mp4"
                            )
                            runs = [
                                run for run in temporal_evidence.get("runs") or []
                                if isinstance(run, dict) and isinstance(run.get("video_window"), dict)
                            ]
                            primary = runs[0].get("video_window") if runs else {}
                            primary_start = max(0.0, float((primary or {}).get("start_s") or 0.0))
                            primary_end = min(elapsed_s, float((primary or {}).get("end_s") or elapsed_s))
                            primary_timeline_end = max(
                                (
                                    float(event.get("t_rel_ms") or 0.0) / 1000.0
                                    for event in (
                                        temporal_contract_trace.get("action_timeline") or {}
                                    ).get("events")
                                    or []
                                    if isinstance(event, Mapping)
                                    and int(event.get("run_index") or 0) == 0
                                ),
                                default=0.0,
                            )
                            primary_end = min(
                                elapsed_s,
                                max(primary_end, primary_timeline_end + 0.4),
                            )
                            primary_span = max(0.0, primary_end - primary_start)
                            keyframe_marks = [
                                round(min(elapsed_s, primary_start + primary_span * fraction), 3)
                                for fraction in (0.0, 0.25, 0.5, 0.75, 1.0)
                            ]
                            path_video = path_recorder.stop_and_encode(
                                screenshots_dir / video_name,
                                fps=temporal_video_fps,
                                duration_s=min(elapsed_s, max(0.5, primary_end)),
                                keyframe_dir=screenshots_dir,
                                keyframe_times_s=keyframe_marks,
                                keyframe_prefix=(
                                    f"page_{temporal_page}_{safe_contract_id}_temporal_process_keyframe"
                                ),
                                origin_label="target_page_exclusive_composite_v23",
                            )
                            if path_video.get("available"):
                                path_video["file"] = video_name
                            path_video.update(
                                {
                                    "target_page_start_s": 0.0,
                                    "target_page_end_s": round(elapsed_s, 4),
                                    "target_page_exit_observed": target_page_exit_observed,
                                    "target_page_exit_source_frame_available": (
                                        target_page_exit_source_frame_available
                                    ),
                                    "target_page_boundary_source": (
                                        "exclusive_target_page_composite_v23"
                                    ),
                                }
                            )
                            path_video["episode_scope"] = (
                                "target-page first composite -> complete primary no-input process window"
                                if isinstance(fallback_facts, Mapping)
                                else (
                                    "target-page first composite -> primary no-input process run; "
                                    "secondary reentry is preserved in process_timeline"
                                )
                            )
                            path_video["process_region_roi"] = (
                                (resolution_trace.get("process_region") or {}).get("choice") or {}
                            ).get("bbox")
                            temporal_contract_trace["temporal_video"] = path_video
                            declared_stage_frames: Dict[str, str] = {}
                            visual_unit_plan = selection_declared_unit_plan(
                                temporal_item
                            )
                            visual_units = list(
                                visual_unit_plan.get("declared_units") or []
                            )
                            if (
                                temporal_strategy_id == AUTO_STAGED_STRATEGY
                                and path_video.get("available") is True
                                and visual_units
                            ):
                                primary_run = next(
                                    (
                                        run
                                        for run in temporal_evidence.get("runs") or []
                                        if isinstance(run, Mapping)
                                        and int(run.get("run_index") or 0) == 0
                                    ),
                                    {},
                                )
                                primary_samples = list(
                                    primary_run.get("samples") or []
                                )
                                activation_by_unit = {
                                    str(row.get("stage_id") or ""): int(
                                        row.get("sample_index")
                                    )
                                    for row in (
                                        primary_run.get("summary") or {}
                                    ).get("stage_activation_samples")
                                    or []
                                    if isinstance(row, Mapping)
                                    and str(row.get("stage_id") or "")
                                    and isinstance(row.get("sample_index"), int)
                                }
                                slot_times = []
                                slot_offsets = []
                                slot_samples: List[Dict[str, Any] | None] = []
                                for ordinal, unit in enumerate(
                                    visual_units, start=1
                                ):
                                    unit_id = str(unit.get("unit_id") or "")


                                    slot_time = primary_start + primary_span * (
                                        ordinal / (len(visual_units) + 1)
                                    )
                                    slot_offset = primary_span * (
                                        ordinal / (len(visual_units) + 1)
                                    )
                                    slot_elapsed_ms = (
                                        slot_time * 1000.0
                                        - video_offset_ms
                                        - float(
                                            primary_run.get(
                                                "collector_relative_start_ms"
                                            )
                                            or 0.0
                                        )
                                    )
                                    slot_sample = min(
                                        primary_samples,
                                        key=lambda sample: abs(
                                            float(sample.get("elapsed_ms") or 0.0)
                                            - slot_elapsed_ms
                                        ),
                                        default=None,
                                    )
                                    slot_times.append(
                                        max(
                                            0.0,
                                            min(
                                                float(
                                                    path_video.get("duration_s")
                                                    or elapsed_s
                                                ),
                                                slot_time,
                                            ),
                                        )
                                    )
                                    slot_offsets.append(max(0.0, slot_offset))
                                    slot_samples.append(slot_sample)


                                stage_rows: List[Dict[str, Any]] = []
                                try:
                                    prepare_temporal_run(page, 2)
                                    activate_temporal_page(page, 2)
                                    expected_slot_identity = expected_temporal_page_identity(
                                        page, temporal_page
                                    )
                                    state_slot_origin = time.monotonic()
                                    for stage_index, slot_offset in enumerate(
                                        slot_offsets
                                    ):
                                        remaining_ms = (
                                            slot_offset
                                            - (time.monotonic() - state_slot_origin)
                                        ) * 1000.0
                                        if remaining_ms > 0:
                                            page.wait_for_timeout(remaining_ms)
                                        identity = read_temporal_page_identity(page)
                                        stage_path = screenshots_dir / (
                                            f"page_{temporal_page}_{safe_contract_id}_"
                                            f"declared_stage_{stage_index}_"
                                            f"{str(slot_times[stage_index]).replace('.', 'p')}s.jpg"
                                        )
                                        page.screenshot(
                                            path=str(stage_path),
                                            type="jpeg",
                                            quality=88,
                                        )
                                        stage_rows.append(
                                            {
                                                "file": stage_path.name,
                                                "requested_time_s": round(
                                                    slot_times[stage_index], 4
                                                ),
                                                "source_time_s": round(
                                                    time.monotonic()
                                                    - state_slot_origin,
                                                    4,
                                                ),
                                                "capture_origin": (
                                                    "isolated_fresh_activation_"
                                                    "browser_composite"
                                                ),
                                                "page_identity_matches": bool(
                                                    identity
                                                    == expected_slot_identity
                                                ),
                                            }
                                        )
                                except Exception as exc:
                                    stage_rows = [
                                        {
                                            "file": "",
                                            "requested_time_s": round(
                                                slot_times[index], 4
                                            ),
                                            "source_time_s": None,
                                            "capture_origin": (
                                                "isolated_fresh_activation_"
                                                "browser_composite"
                                            ),
                                            "page_identity_matches": False,
                                            "capture_error": (
                                                f"{type(exc).__name__}:"
                                                f"{str(exc)[:220]}"
                                            ),
                                        }
                                        for index in range(len(slot_times))
                                    ]
                                for stage_index, (unit, row) in enumerate(
                                    zip(visual_units, stage_rows, strict=False)
                                ):
                                    slot_sample = slot_samples[stage_index]
                                    unit_id = str(unit.get("unit_id") or "")
                                    active_target_ids = sorted(
                                        str(target.get("target_id") or "")
                                        for target in (
                                            (slot_sample or {}).get("targets") or []
                                        )
                                        if isinstance(target, Mapping)
                                        and target.get("active")
                                    )
                                    expected_identity = str(
                                        (primary_run.get("summary") or {})
                                        .get("page_identity", {})
                                        .get("expected")
                                        or ""
                                    )
                                    observed_identity = str(
                                        (slot_sample or {}).get("page_identity") or ""
                                    )
                                    page_identity_matches = bool(
                                        row.get("page_identity_matches")
                                    )
                                    stage_observed = bool(
                                        row.get("file") and page_identity_matches
                                    )
                                    if stage_observed:
                                        declared_stage_frames[unit_id] = str(
                                            row.get("file") or ""
                                        )
                                    row["unit_id"] = unit_id
                                    row["declared_label"] = str(
                                        unit.get("label") or unit_id
                                    )
                                    row["slot_semantics"] = (
                                        "query_fixed_observation_slot;"
                                        "gemini_must_decide_whether_declared_stage_is_visible"
                                    )
                                    row["status"] = (
                                        "reached" if stage_observed else "not_reached"
                                    )
                                    row["page_identity_matches"] = page_identity_matches
                                    row["expected_page_identity"] = expected_identity
                                    row["observed_page_identity"] = observed_identity
                                    row["active_target_ids"] = active_target_ids
                                path_video["declared_stage_keyframes"] = stage_rows
                            if path_video.get("available"):
                                process_events = [
                                    event
                                    for event in (
                                        temporal_contract_trace.get("action_timeline")
                                        or {}
                                    ).get("events")
                                    or []
                                    if isinstance(event, Mapping)
                                ]
                                observed_end_s = max(
                                    (
                                        float(event.get("t_rel_ms") or 0.0)
                                        / 1000.0
                                        for event in process_events
                                    ),
                                    default=float(
                                        path_video.get("duration_s") or elapsed_s
                                    ),
                                )
                                judge_end_s = min(
                                    float(path_video.get("duration_s") or elapsed_s),
                                    max(0.5, observed_end_s + 0.4),
                                )
                                judge_name = (
                                    f"page_{temporal_page}_{safe_contract_id}_"
                                    f"temporal_process_judge_{temporal_video_fps}fps.mp4"
                                )
                                declared_stage_rows = [
                                    row
                                    for row in path_video.get(
                                        "declared_stage_keyframes"
                                    )
                                    or []
                                    if isinstance(row, Mapping)
                                    and row.get("file")
                                    and isinstance(row.get("requested_time_s"), (int, float))
                                ]
                                auto_process_plan: Optional[Dict[str, Any]] = None
                                if temporal_strategy_id == AUTO_STAGED_STRATEGY:
                                    auto_process_plan = auto_process_judge_segment_plan(
                                        temporal_contract_trace,
                                        raw_duration_s=float(
                                            path_video.get("duration_s") or elapsed_s
                                        ),
                                        fps=temporal_video_fps,
                                        activation_runs=activation_runs,
                                    )
                                    judge_segments = list(
                                        auto_process_plan.get("segments") or []
                                    )
                                else:
                                    judge_segments = [
                                        {
                                            "segment_id": f"process:{temporal_contract_id}:baseline",
                                            "unit_id": None,
                                            "start_s": 0.0,
                                            "end_s": min(0.5, judge_end_s),
                                        }
                                    ]
                                    for stage_index, row in enumerate(declared_stage_rows):
                                        stage_time = float(row["requested_time_s"])
                                        judge_segments.append(
                                            {
                                                "segment_id": (
                                                    f"process:{temporal_contract_id}:stage-{stage_index + 1}"
                                                ),
                                                "unit_id": str(row.get("unit_id") or "") or None,
                                                "unit_label": str(row.get("declared_label") or "") or None,
                                                "atom_id": str(row.get("unit_id") or "") or None,
                                                "checkpoint_role": "stage",
                                                "start_s": max(0.0, stage_time - 0.35),
                                                "end_s": min(judge_end_s, stage_time + 0.5),
                                            }
                                        )
                                    if not declared_stage_rows:
                                        judge_segments = [
                                            {
                                                "segment_id": f"process:{temporal_contract_id}",
                                                "unit_id": None,
                                                "start_s": 0.0,
                                                "end_s": judge_end_s,
                                            }
                                        ]
                                if judge_segments:
                                    judge_video = encode_mp4_segments(
                                        path_recorder.frames_snapshot(),
                                        screenshots_dir / judge_name,
                                        origin=path_video_origin,
                                        segments=judge_segments,
                                        fps=temporal_video_fps,
                                    )
                                else:
                                    judge_video = {
                                        "available": False,
                                        "reason": (
                                            (auto_process_plan or {}).get("reason")
                                            or "no_valid_process_segments"
                                        ),
                                        "repackage_disposition": (
                                            (auto_process_plan or {}).get("disposition")
                                            or "needs_recollect"
                                        ),
                                    }
                                if judge_video.get("available"):
                                    judge_video["file"] = judge_name
                                if temporal_strategy_id == AUTO_STAGED_STRATEGY:
                                    judge_video["compact_policy"] = (
                                        "contiguous_early_process_window_v2"
                                    )
                                    if auto_process_plan is not None:
                                        judge_video.update(
                                            {
                                                "process_window_policy": (
                                                    "verified_target_page_after_activation_v1"
                                                ),
                                                "target_page_start_s": auto_process_plan.get(
                                                    "target_page_start_s"
                                                ),
                                                "target_page_end_s": auto_process_plan.get(
                                                    "target_page_end_s"
                                                ),
                                                "target_page_boundary_source": auto_process_plan.get(
                                                    "boundary_source"
                                                ),
                                                "expected_page": temporal_page,
                                                "segment_page_identity_verified": bool(
                                                    judge_video.get("available")
                                                    and auto_process_plan.get(
                                                        "page_identity_verified"
                                                    )
                                                    is True
                                                ),
                                                "page_identity_classification": (
                                                    "verified_target_page_window"
                                                    if judge_video.get("available")
                                                    and auto_process_plan.get(
                                                        "page_identity_verified"
                                                    )
                                                    is True
                                                    else "target_page_window_identity_unavailable"
                                                ),
                                                "evidence_valid": bool(
                                                    judge_video.get("available")
                                                    and auto_process_plan.get(
                                                        "page_identity_verified"
                                                    )
                                                    is True
                                                ),
                                            }
                                        )
                                elif declared_stage_rows:
                                    judge_video["compact_policy"] = (
                                        "declared_stage_windows_v1"
                                    )
                                    declared_stage_unit_ids = [
                                        str(row.get("unit_id") or "")
                                        for row in declared_stage_rows
                                        if str(row.get("unit_id") or "")
                                    ]
                                    judge_video["declared_unit_ids"] = (
                                        declared_stage_unit_ids
                                    )
                                    judge_video["covered_unit_ids"] = (
                                        declared_stage_unit_ids
                                    )
                                    judge_video["missing_unit_ids"] = []
                                    judge_video["atom_coverage_complete"] = True
                                temporal_contract_trace[
                                    "judge_temporal_video"
                                ] = judge_video
                            region_video_mode = (
                                resolution_trace.get("path_binding_mode") == "region_video"
                            )
                            temporal_contract_trace["region_video_ready"] = bool(
                                not region_video_mode or path_video.get("available")
                            )
                            if (
                                temporal_strategy_id == AUTO_STAGED_STRATEGY
                                and path_video.get("available") is True
                            ):
                                objective = (
                                    (temporal_contract_trace.get("temporal_process") or {})
                                    .get("objective_summary")
                                    or {}
                                )
                                compact_identity_verified = bool(
                                    (temporal_contract_trace.get("judge_temporal_video") or {}).get(
                                        "available"
                                    )
                                    and (temporal_contract_trace.get("judge_temporal_video") or {}).get(
                                        "segment_page_identity_verified"
                                    )
                                    is True
                                )
                                visual_process_valid = compact_identity_verified and bool(
                                    objective.get("evidence_valid") is True
                                    and objective.get("runtime_valid") is True
                                    and objective.get("zero_input_timeline") is True
                                ) or bool(
                                    compact_identity_verified
                                    and
                                    isinstance(fallback_facts, Mapping)
                                    and fallback_facts.get("valid") is True
                                    and fallback_facts.get("page_identity_valid") is True
                                    and fallback_facts.get("runtime_valid") is True
                                    and fallback_facts.get("zero_input") is True
                                )
                                declared_stage_rows = [
                                    row
                                    for row in path_video.get(
                                        "declared_stage_keyframes"
                                    )
                                    or []
                                    if isinstance(row, Mapping)
                                ]
                                visual_process_valid = visual_process_valid or bool(
                                    compact_identity_verified
                                    and
                                    visual_units
                                    and len(declared_stage_rows)
                                    == len(visual_units)
                                    and all(
                                        row.get("file")
                                        and row.get("page_identity_matches")
                                        is True
                                        for row in declared_stage_rows
                                    )
                                    and objective.get("runtime_valid") is True
                                    and objective.get("zero_input_timeline")
                                    is True
                                )
                                if visual_process_valid:
                                    visual_timeline = (
                                        temporal_contract_trace.get("action_timeline") or {}
                                    ).get("events") or []
                                    visual_frames = temporal_checkpoint_frames(path_video)
                                    visual_closure = build_temporal_unit_evidence(
                                        visual_unit_plan,
                                        episode_id=(
                                            f"process:P{temporal_page}:{temporal_contract_id}"
                                        ),
                                        outcome="scoreable",
                                        timeline=visual_timeline,
                                        checkpoint_frames=visual_frames,
                                        evidence_refs=[
                                            str(path_video.get("file") or ""),
                                            *[
                                                str(row.get("file") or "")
                                                for row in path_video.get("keyframes") or []
                                                if isinstance(row, Mapping)
                                            ],
                                        ],
                                        target_binding={
                                            "mode": "multimodal_full_page_process",
                                            "semantic_attribution": "judge_required",
                                            "machine_timeline_diagnostic_only": True,
                                        },
                                    )
                                    for row in (
                                        visual_closure.get("per_unit_evidence")
                                        or []
                                    ):
                                        unit_id = str(row.get("unit_id") or "")
                                        stage_frame = declared_stage_frames.get(
                                            unit_id
                                        )
                                        if stage_frame:
                                            row["checkpoint_frames"] = {
                                                **dict(
                                                    row.get(
                                                        "checkpoint_frames"
                                                    )
                                                    or {}
                                                ),
                                                "stage": stage_frame,
                                                "after": stage_frame,
                                                "settled": stage_frame,
                                            }
                                            row["declared_stage_frame"] = (
                                                stage_frame
                                            )
                                            row["semantic_outcome"] = (
                                                "judge_required"
                                            )
                                    temporal_contract_trace["unit_evidence"] = visual_closure
                                    temporal_contract_trace["visual_process_observation"] = {
                                        "schema_version": (
                                            "dynamic_eval_visual_process_observation_v1"
                                        ),
                                        "valid": True,
                                        "page_identity_valid": True,
                                        "runtime_valid": True,
                                        "zero_input": True,
                                        "semantic_attribution": "judge_required",
                                        "machine_timeline_diagnostic_only": True,
                                        "binding_mode": (
                                            "full_page_visual_fallback"
                                            if isinstance(fallback_facts, Mapping)
                                            else "resolved_temporal_targets"
                                        ),
                                    }
                                    temporal_contract_trace["dispatch_status"] = (
                                        "visual_process_collected"
                                    )
                            temporal_contract_trace.pop(
                                "_visual_process_fallback", None
                            )
                temporal_contract_trace.update(
                    {
                        "episode_id": f"process:P{temporal_page}:{temporal_contract_id}",
                        "origin_contract_id": str(
                            (temporal_item.get("bindings") or {}).get(
                                "origin_contract_id"
                            )
                            or ""
                        ),
                        "deck_sha256": deck_sha256,
                        "time_origin": "target_page_exclusive_composite_v23",
                        "activation_runs": activation_runs,
                    }
                )
                page_key = str(temporal_page)
                bucket = process_trace["pages"].get(page_key)
                if bucket is None:
                    process_trace["pages"][page_key] = {
                        **temporal_contract_trace,
                        "primary_contract_id": temporal_contract_id,
                        "contracts": {temporal_contract_id: temporal_contract_trace},
                    }
                    continue
                contracts = bucket.get("contracts")
                if not isinstance(contracts, dict):
                    legacy_contract_id = str(
                        bucket.get("contract_id")
                        or bucket.get("selection_id")
                        or bucket.get("strategy_id")
                        or "legacy_process"
                    )
                    contracts = {legacy_contract_id: dict(bucket)}
                    bucket["contracts"] = contracts
                    bucket.setdefault("primary_contract_id", legacy_contract_id)
                contracts[temporal_contract_id] = temporal_contract_trace


            interaction_items = iter_case_probe_items(
                case,
                kinds=("interaction",),
                strategy_prefixes=(
                    "process.manual_step_sequence",
                    "interaction.click",
                    "interaction.slider",
                    "interaction.drag",
                    "interaction.hover",
                    "interaction.mousemove",
                    "interaction.pointer_position",
                    "interaction.state_switch",
                    "interaction.text_input",
                    "interaction.wheel",
                ),
            )
            for interaction_page, interaction_item in interaction_items:


                try:
                    contract_recovery = reload_evidence_document(
                        page,
                        expected_url=deck_url,
                    )
                except Exception as reload_exc:
                    contract_recovery = {
                        "recovered": False,
                        "reset_skipped": True,
                        "reset_error": f"{type(reload_exc).__name__}: {str(reload_exc)[:200]}",
                    }
                    reload_recoveries.append(
                        {
                            "context": "interaction_contract_baseline_reset_failed",
                            "page": interaction_page,
                            "contract_group": str(
                                interaction_item.get("contract_group")
                                or interaction_item.get("id")
                                or ""
                            ),
                            **contract_recovery,
                        }
                    )
                if contract_recovery.get("recovered"):
                    reload_recoveries.append(
                        {
                            "context": "interaction_contract_baseline",
                            "page": interaction_page,
                            "contract_group": str(
                                interaction_item.get("contract_group")
                                or interaction_item.get("id")
                                or ""
                            ),
                            **contract_recovery,
                        }
                    )
                interaction_nav = enter_for_entry(interaction_page)
                page.wait_for_timeout(120)
                finalize_entry_navigation(interaction_nav, interaction_page)
                ensure_probe_page(interaction_nav, interaction_page)


                pre_action_settle = wait_for_content_animation_settle(page)
                pre_action_state = page.evaluate(READ_JS)
                pre_action_identity = bind_formal_media_page_identity(
                    {},
                    expected_page=interaction_page,
                    state=pre_action_state,
                    total_pages=page_count,
                    navigation_verified=bool(
                        interaction_nav.get(
                            "evidence_page_verified",
                            interaction_nav.get("verified"),
                        )
                    ),
                )
                if not pre_action_identity["matches"]:
                    before_recovery_identity = dict(pre_action_identity)
                    recovery = reload_evidence_document(page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {
                                "context": "interaction_post_settle_page_identity",
                                "page": interaction_page,
                                **recovery,
                            }
                        )
                    post_settle_recovery = nav_to_page(
                        page,
                        interaction_page,
                        total_pages=page_count,
                        step_wait_ms=250,
                        min_wait_ms=80,
                        direct_first=False,
                    )
                    pre_action_settle = wait_for_content_animation_settle(page)
                    pre_action_state = page.evaluate(READ_JS)
                    pre_action_identity = bind_formal_media_page_identity(
                        {},
                        expected_page=interaction_page,
                        state=pre_action_state,
                        total_pages=page_count,
                        navigation_verified=bool(post_settle_recovery.get("verified")),
                    )
                    interaction_nav["post_settle_page_recovery"] = {
                        "before_identity": before_recovery_identity,
                        "document_reload_recovery": recovery,
                        **post_settle_recovery,
                    }
                    interaction_nav["evidence_page_verified"] = bool(
                        pre_action_identity["matches"]
                    )
                    interaction_nav["evidence_access_mode"] = (
                        "fresh_document_user_navigation_after_post_settle_page_drift"
                        if pre_action_identity["matches"]
                        else "evidence_access_failed_after_post_settle_page_drift"
                    )
                interaction_nav["pre_action_page_identity"] = pre_action_identity
                pre_action_surface = {
                    "state": pre_action_state,
                    "layout": page_layout_snapshot(page, cdp=cdp),
                    "activation_mode": interaction_nav.get("evidence_access_mode"),
                }
                interaction_structured = (
                    interaction_item.get("structured", {}) if isinstance(interaction_item, dict) else {}
                )
                interaction_strategy_id = interaction_structured.get("strategy_id") or infer_strategy_id(
                    str(interaction_item.get("kind") or "interaction"),
                    str(interaction_structured.get("trigger") or "click"),
                    str(interaction_structured.get("scoring_mode") or ""),
                )
                contract_id = str(
                    interaction_item.get("contract_group")
                    or interaction_item.get("id")
                    or f"P{interaction_page}-{interaction_strategy_id}"
                )
                declared_flags = interaction_declared_flags(interaction_strategy_id, interaction_structured)
                unit_plan = interaction_declared_unit_plan(
                    interaction_structured,
                    contract_id=contract_id,
                )
                sampling_plan = interaction_structured.get("sampling_plan")
                sampling_plan = sampling_plan if isinstance(sampling_plan, Mapping) else {}
                unit_plan["initial_observation_unit_ids"] = [
                    str(value)
                    for value in sampling_plan.get("initial_observation_unit_ids") or []
                    if str(value).strip()
                ]
                operation_plan = (
                    interaction_declared_operation_plan(
                        interaction_structured,
                        unit_plan=unit_plan,
                    )
                    if isinstance(sampling_plan.get("operations"), Sequence)
                    and not isinstance(sampling_plan.get("operations"), (str, bytes))
                    else None
                )
                declared_units = unit_plan.get("declared_units") or []
                actor_contract = dict(interaction_structured)
                checkpoint_units = [
                    unit for unit in declared_units if unit.get("unit_kind") == "checkpoint"
                ]
                if operation_plan is not None:
                    actor_contract["trigger_targets"] = list(
                        dict.fromkeys(
                            str(operation.get("source_target") or "")
                            for operation in operation_plan["operations"]
                            if str(operation.get("source_target") or "")
                        )
                    )
                if checkpoint_units:
                    sampling_plan = dict(actor_contract.get("sampling_plan") or {})
                    sampling_plan["checkpoints"] = [
                        {
                            "id": unit["unit_id"],
                            "label": unit["label"],
                            "value": unit["label"],
                        }
                        for unit in checkpoint_units
                    ]
                    actor_contract["sampling_plan"] = sampling_plan
                    actor_contract["checkpoints"] = sampling_plan["checkpoints"]
                actor_contract["declared_units"] = declared_units
                actor_contract["unit_quantifier"] = unit_plan.get("unit_quantifier")
                actor_contract["minimum_successes"] = unit_plan.get("minimum_successes")
                if operation_plan is not None:
                    actor_contract["operation_plan"] = operation_plan
                trigger_targets = actor_contract.get("trigger_targets", []) or []
                hover_motion_activation_runs: List[Dict[str, Any]] = []
                slider_checkpoint_activation_runs: List[Dict[str, Any]] = []

                def prepare_hover_motion_run(
                    target_page: Any,
                    target_id: str,
                    run_kind: str,
                    run_index: int,
                ) -> None:
                    recovery = reload_evidence_document(target_page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {"context": "motion_semantics", "page": temporal_page, **recovery}
                        )
                    activation = nav_to_page(
                        target_page,
                        interaction_page,
                        total_pages=page_count,
                        step_wait_ms=250,
                        min_wait_ms=80,
                        direct_first=False,
                    )
                    activation_row = {
                        "target_id": target_id,
                        "run_kind": run_kind,
                        "run_index": run_index,
                        **activation,
                    }
                    hover_motion_activation_runs.append(activation_row)
                    if not activation.get("verified"):
                        raise RuntimeError(
                            f"hover-motion page {interaction_page} activation was not verified"
                        )
                    activation_row["content_settle"] = wait_for_content_animation_settle(target_page)

                def prepare_slider_checkpoint_run(
                    target_page: Any,
                    checkpoint_label: str,
                    checkpoint_index: int,
                ) -> Dict[str, Any]:


                    recovery = reload_evidence_document(target_page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {
                                "context": "slider_checkpoint",
                                "page": interaction_page,
                                "checkpoint": checkpoint_label,
                                **recovery,
                            }
                        )
                    activation = nav_to_page(
                        target_page,
                        interaction_page,
                        total_pages=page_count,
                        step_wait_ms=250,
                        min_wait_ms=80,
                        direct_first=False,
                    )
                    activation_row = {
                        "checkpoint": checkpoint_label,
                        "checkpoint_index": checkpoint_index,
                        **activation,
                    }
                    if not activation.get("verified"):
                        activation_row.update(
                            {
                                "preparation_outcome": "page_activation_unverified",
                                "ready_for_action": False,
                                "failure_provenance": {
                                    "stage": "checkpoint_page_activation",
                                    "code": "page_activation_unverified",
                                    "message": (
                                        f"slider checkpoint page {interaction_page} "
                                        "activation was not verified"
                                    ),
                                    "expected_page": interaction_page,
                                    "evaluator_exception": False,
                                },
                            }
                        )
                        slider_checkpoint_activation_runs.append(activation_row)
                        return activation_row
                    activation_row["content_settle"] = wait_for_content_animation_settle(target_page)
                    post_settle_state = target_page.evaluate(READ_JS)
                    post_settle_identity = bind_formal_media_page_identity(
                        {},
                        expected_page=interaction_page,
                        state=post_settle_state,
                        total_pages=page_count,
                        navigation_verified=True,
                    )
                    activation_row["post_settle_page_verification"] = post_settle_identity
                    if not post_settle_identity.get("matches"):
                        activation_row.update(
                            {
                                "preparation_outcome": "page_drifted_before_action",
                                "ready_for_action": False,
                                "failure_provenance": {
                                    "stage": "checkpoint_post_settle_page_verification",
                                    "code": "page_drifted_before_action",
                                    "message": (
                                        f"slider checkpoint page {interaction_page} "
                                        "drifted before action"
                                    ),
                                    "expected_page": interaction_page,
                                    "evaluator_exception": False,
                                },
                            }
                        )
                        slider_checkpoint_activation_runs.append(activation_row)
                        return activation_row
                    activation_row.update(
                        {
                            "preparation_outcome": "ready",
                            "ready_for_action": True,
                        }
                    )
                    slider_checkpoint_activation_runs.append(activation_row)
                    return activation_row

                interaction_recorder = TemporalScreencast(cdp)
                interaction_recorder.start()
                interaction_origin = time.monotonic()
                interaction_recorder.mark_origin(interaction_origin)


                page.wait_for_timeout(500)
                actor_start_ms = round(
                    max(0.0, time.monotonic() - interaction_origin) * 1000.0,
                    3,
                )
                actor_end_ms = actor_start_ms

                def record_interaction_progress(progress: Dict[str, Any]) -> None:
                    write_json(
                        probes_dir / "interaction_action_progress.json",
                        {
                            "case_id": case["metadata"]["case_id"],
                            "model": model_key,
                            "page": interaction_page,
                            "contract_group": contract_id,
                            "strategy_id": interaction_strategy_id,
                            **progress,
                        },
                    )

                try:
                    trace = pillar2_interaction(
                        page,
                        vp_clip,
                        declared_flags,
                        screenshots_dir,
                        max_eps=max(4, len(trigger_targets)),
                        contract={
                            **actor_contract,
                            "expected_page": interaction_page,
                            "strategy_id": interaction_strategy_id,
                            "contract_group": contract_id,
                            "source_span": interaction_item.get("source_span"),
                            "timeline_origin_s": interaction_origin,
                            "evidence_page_verified": bool(
                                interaction_nav.get(
                                    "evidence_page_verified",
                                    interaction_nav.get("verified"),
                                )
                            ),
                        },
                        artifact_prefix=contract_id,
                        hover_motion_prepare_run=(
                            prepare_hover_motion_run
                            if interaction_strategy_id == HOVER_MOTION_STRATEGY
                            else None
                        ),
                        progress_callback=record_interaction_progress,
                        slider_checkpoint_prepare_run=(
                            prepare_slider_checkpoint_run
                            if interaction_strategy_id.startswith("interaction.slider")
                            else None
                        ),
                    )
                    actor_end_ms = round(
                        max(0.0, time.monotonic() - interaction_origin) * 1000.0,
                        3,
                    )
                finally:


                    try:
                        page.wait_for_timeout(1000)
                    except Exception:
                        pass
                    interaction_elapsed_s = max(0.5, time.monotonic() - interaction_origin)
                    safe_contract_id = re.sub(r"[^A-Za-z0-9._-]+", "_", contract_id).strip("_") or "interaction"
                    interaction_video_name = (
                        f"page_{interaction_page}_{safe_contract_id}_interaction_"
                        f"{interaction_video_fps}fps.mp4"
                    )


                    episode_duration_s = interaction_elapsed_s
                    marks = compact_keyframe_times(episode_duration_s, count=5)
                    interaction_video = interaction_recorder.stop_and_encode(
                        screenshots_dir / interaction_video_name,
                        fps=interaction_video_fps,
                        duration_s=episode_duration_s,
                        keyframe_dir=screenshots_dir,
                        keyframe_times_s=marks,
                        keyframe_prefix=f"page_{interaction_page}_{safe_contract_id}_interaction_keyframe",
                        origin_label="interaction_episode_start",
                    )
                if interaction_video.get("available"):
                    interaction_video["file"] = interaction_video_name
                    interaction_video["episode_scope"] = "neutral baseline -> declared actions -> repeat/reset when applicable"
                interaction_terminal_state = page.evaluate(READ_JS)
                interaction_media_identity = bind_formal_media_page_identity(
                    interaction_video,
                    expected_page=interaction_page,
                    state=pre_action_surface["state"],
                    total_pages=page_count,
                    navigation_verified=bool(
                        interaction_nav.get(
                            "evidence_page_verified",
                            interaction_nav.get("verified"),
                        )
                    ),
                )
                trace["formal_media_page_identity"] = interaction_media_identity
                trace["terminal_page_identity"] = formal_media_page_identity(
                    expected_page=interaction_page,
                    state=interaction_terminal_state,
                    total_pages=page_count,
                )
                for episode in trace.get("episodes") or []:
                    episode["formal_state_page_identity"] = (
                        _episode_formal_state_page_identity(
                            episode,
                            expected_page=interaction_page,
                            total_pages=page_count,
                            fallback_before_identity=interaction_media_identity,
                            fallback_after_identity=trace["terminal_page_identity"],
                        )
                    )
                if not interaction_media_identity["matches"]:
                    interaction_media_identity["diagnostic"] = (
                        f"interaction P{interaction_page} expected={interaction_page} "
                        f"observed={interaction_media_identity.get('observed_page')}"
                    )
                trace["temporal_video"] = interaction_video
                normalize_interaction_episode_protocol(
                    trace,
                    page=interaction_page,
                    page_verified=bool(
                        interaction_nav.get(
                            "evidence_page_verified",
                            interaction_nav.get("verified"),
                        )
                    ),
                    actor_start_ms=actor_start_ms,
                    actor_end_ms=actor_end_ms,
                    temporal_video=interaction_video,
                )
                factorize_shared_coordinate_interaction(
                    trace,
                    unit_plan,
                    operation_plan=operation_plan,
                    actor_start_ms=actor_start_ms,
                    actor_end_ms=actor_end_ms,
                )


                for episode in trace.get("episodes") or []:
                    episode["formal_state_page_identity"] = (
                        _episode_formal_state_page_identity(
                            episode,
                            expected_page=interaction_page,
                            total_pages=page_count,
                            fallback_before_identity=interaction_media_identity,
                            fallback_after_identity=trace["terminal_page_identity"],
                        )
                    )
                unit_evidence = (
                    build_interaction_unit_evidence(trace, unit_plan)
                    if declared_units
                    else None
                )
                if unit_evidence:
                    trace["unit_evidence"] = unit_evidence
                    trace.update(
                        {
                            key: unit_evidence[key]
                            for key in (
                                "declared_unit_ids",
                                "attempted_unit_ids",
                                "accepted_unit_ids",
                                "failed_unit_ids",
                                "missing_unit_ids",
                                "collection_complete",
                                "per_unit_evidence",
                                "per_response_channel_outcomes",
                                "operation_budget",
                            )
                        }
                    )
                    trace["evidence_state"] = unit_evidence["evidence_state"]
                    trace["evaluator_invalid_reasons"] = unit_evidence[
                        "evaluator_invalid_reasons"
                    ]
                transient_plan = interaction_transient_roi_plan(actor_contract, unit_plan)
                if transient_plan and not wysiwyg_full_page_only:
                    trace["transient_roi_supplement"] = dict(transient_plan)
                    if transient_plan.get("eligible") and unit_evidence:
                        transient_unit = next(
                            (
                                row
                                for row in unit_evidence.get("per_unit_evidence") or []
                                if row.get("unit_id") == transient_plan.get("unit_id")
                            ),
                            None,
                        )
                        bbox = list((transient_unit or {}).get("target_bbox") or [])
                        time_range = (transient_unit or {}).get("time_range_ms") or []
                        if len(bbox) == 4 and len(time_range) == 2:
                            window_start_s = max(0.0, float(time_range[0]) / 1000.0 - 0.25)
                            window_duration_s = min(
                                TRANSIENT_MAX_DURATION_S,
                                max(
                                    0.5,
                                    float(transient_plan["declared_duration_ms"]) / 1000.0
                                    + 0.5,
                                ),
                            )
                            transient_name = (
                                f"page_{interaction_page}_{safe_contract_id}_"
                                f"{transient_plan['unit_id'].replace(':', '_')}_roi_12fps.mp4"
                            )
                            frames = list(getattr(interaction_recorder, "_frames", []))
                            transient_video = encode_mp4(
                                frames,
                                screenshots_dir / transient_name,
                                origin=interaction_origin + window_start_s,
                                fps=TRANSIENT_ROI_FPS,
                                duration_s=window_duration_s,
                                crop_box=bbox,
                            )
                            transient_video["keyframes"] = export_keyframes(
                                frames,
                                screenshots_dir,
                                origin=interaction_origin + window_start_s,
                                requested_times_s=(0.0, window_duration_s / 2.0, window_duration_s),
                                filename_prefix=(
                                    f"page_{interaction_page}_{safe_contract_id}_"
                                    f"{transient_plan['unit_id'].replace(':', '_')}_roi_keyframe"
                                ),
                                crop_box=bbox,
                            )
                            if transient_video.get("available"):
                                transient_video["file"] = transient_name
                                trace["transient_roi"] = {
                                    "unit_id": transient_plan["unit_id"],
                                    "declared_duration_ms": transient_plan[
                                        "declared_duration_ms"
                                    ],
                                    "explanation": transient_plan["explanation"],
                                    "roi": bbox,
                                    "window_start_ms": round(window_start_s * 1000.0, 3),
                                    "temporal_video": transient_video,
                                }
                                trace["transient_roi_supplement"]["collected"] = True
                            else:
                                reason = str(
                                    transient_video.get("reason")
                                    or "transient_roi_video_unavailable"
                                )
                                _invalidate_unit_collection(
                                    unit_evidence,
                                    unit_id=str(transient_plan["unit_id"]),
                                    reason=reason,
                                )
                                trace["transient_roi_supplement"].update(
                                    {"collected": False, "reason": reason}
                                )
                        else:
                            reason = "transient_roi_or_unit_time_range_unavailable"
                            _invalidate_unit_collection(
                                unit_evidence,
                                unit_id=str(transient_plan["unit_id"]),
                                reason=reason,
                            )
                            trace["transient_roi_supplement"].update(
                                {"collected": False, "reason": reason}
                            )
                    elif transient_plan.get("eligible"):
                        trace["transient_roi_supplement"].update(
                            {"collected": False, "reason": "unit_evidence_unavailable"}
                        )
                    else:
                        trace["transient_roi_supplement"]["collected"] = False
                    if unit_evidence:
                        trace.update(
                            {
                                key: unit_evidence[key]
                                for key in (
                                    "attempted_unit_ids",
                                    "accepted_unit_ids",
                                    "failed_unit_ids",
                                    "missing_unit_ids",
                                    "collection_complete",
                                    "per_unit_evidence",
                                    "per_response_channel_outcomes",
                                    "operation_budget",
                                )
                            }
                        )
                        trace["evidence_state"] = unit_evidence["evidence_state"]
                        trace["evaluator_invalid_reasons"] = unit_evidence[
                            "evaluator_invalid_reasons"
                        ]
                if interaction_strategy_id == HOVER_MOTION_STRATEGY:
                    trace["activation_runs"] = hover_motion_activation_runs
                if interaction_strategy_id.startswith("interaction.slider"):
                    trace["checkpoint_activation_runs"] = slider_checkpoint_activation_runs
                interaction_events = [
                    event
                    for episode in trace.get("episodes", []) or []
                    for event in (
                        (episode.get("action_timeline") or {}).get("events", [])
                        if isinstance(episode.get("action_timeline"), dict)
                        else episode.get("action_timeline") or []
                    )
                ]
                resolution = trace.get("target_resolution_trace") or {}
                preparation_failures = [
                    row
                    for row in (
                        list(trace.get("checkpoint_outcomes") or [])
                        + [
                            failure
                            for outcome in trace.get("per_declared_target_outcomes") or []
                            if isinstance(outcome, Mapping)
                            for failure in outcome.get("checkpoint_preparation_failures") or []
                        ]
                    )
                    if isinstance(row, Mapping)
                ]
                unit_evidence = trace.get("unit_evidence")
                unit_evidence = (
                    unit_evidence if isinstance(unit_evidence, Mapping) else trace
                )
                declared_unit_ids = {
                    str(unit_id)
                    for unit_id in unit_evidence.get("declared_unit_ids") or []
                    if str(unit_id)
                }
                unit_rows = unit_evidence.get("per_unit_evidence")
                unit_rows_by_id = {
                    str(row.get("unit_id") or ""): row
                    for row in unit_rows or []
                    if isinstance(row, Mapping) and str(row.get("unit_id") or "")
                }
                verified_drift_receipt_ids = {
                    str(row.get("unit_id") or "")
                    for row in preparation_failures
                    if str(row.get("unit_id") or "") in declared_unit_ids
                    and row.get("terminal_status") == "page_drifted_before_action"
                    and (row.get("checkpoint_activation") or {}).get("verified") is True
                    and (
                        (row.get("checkpoint_activation") or {}).get(
                            "post_settle_page_verification"
                        )
                        or {}
                    ).get("matches")
                    is False
                    and (row.get("failure_provenance") or {}).get(
                        "evaluator_exception"
                    )
                    is False
                }
                all_units_page_drift_negative = bool(
                    unit_evidence.get("evidence_state") == "scoreable_negative"
                    and declared_unit_ids
                    and unit_rows_by_id
                    and set(unit_rows_by_id) == declared_unit_ids
                    and all(
                        row.get("terminal_status") == "page_drifted_before_action"
                        and row.get("target_identity_verified") is True
                        and row.get("runtime_valid") is True
                        for row in unit_rows_by_id.values()
                    )
                    and verified_drift_receipt_ids == declared_unit_ids
                )
                if not interaction_events:
                    final_state = page.evaluate(READ_JS)
                    search_coverage = resolution.get("search_coverage") or {}
                    confirmed_missing_target = bool(
                        trace.get("per_declared_target_outcomes")
                        and all(
                            isinstance(row, Mapping)
                            and row.get("terminal_status") == "target_absent_confirmed"
                            for row in trace.get("per_declared_target_outcomes") or []
                        )
                        and search_coverage.get("exhaustive_for_confirmed_absence") is True
                        and search_coverage.get("unknown_visual_surface_present") is not True
                        and search_coverage.get("source_behavior_present") is not True
                        and search_coverage.get("locator_completed_without_error") is True
                    )
                    interaction_events = build_confirmed_absent_interaction_timeline(
                        page=interaction_page,
                        page_verified=bool(
                            interaction_nav.get(
                                "evidence_page_verified",
                                interaction_nav.get("verified"),
                            )
                        ),
                        runtime_errors=int(final_state.get("errs") or 0),
                        episode_end_s=float(interaction_video.get("duration_s") or interaction_elapsed_s),
                        confidence=(
                            "high"
                            if confirmed_missing_target
                            else str(resolution.get("confidence") or "low")
                        ),
                        resolution_status=(
                            "confirmed_no_actionable_candidate"
                            if confirmed_missing_target
                            else str(resolution.get("resolution_status") or "unresolved")
                        ),
                        search_coverage=search_coverage,
                        candidate_count=int(resolution.get("candidate_count") or 0),
                    )
                if all_units_page_drift_negative:
                    interaction_events.extend(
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
                interaction_events = _normalize_millisecond_events(interaction_events)
                episode_end_ms = round(
                    float(interaction_video.get("duration_s") or interaction_elapsed_s)
                    * 1000.0,
                    3,
                )
                if not any(event.get("phase") == "episode_end" for event in interaction_events):
                    interaction_events.append(
                        {
                            "phase": "episode_end",
                            "t_rel_ms": episode_end_ms,
                            "t_rel_s": round(episode_end_ms / 1000.0, 4),
                        }
                    )
                interaction_events.sort(key=lambda row: float(row.get("t_rel_ms") or 0.0))
                trace["action_timeline"] = {
                    "origin": "interaction_episode_start",
                    "clock": TIMELINE_CLOCK,
                    "media_file": interaction_video_name if interaction_video.get("available") else None,
                    "events": interaction_events,
                }
                trace.update(
                    {
                        "episode_id": f"interaction:P{interaction_page}:{contract_id}",
                        "deck_sha256": deck_sha256,
                        "time_origin": "interaction_episode_start",
                        "contract_id": contract_id,
                        "origin_contract_id": str(
                            actor_contract.get("origin_contract_id") or ""
                        ),
                        "page": interaction_page,
                        "entry_navigation": interaction_nav,
                        "pre_action_settle": pre_action_settle,
                        "pre_action_surface": pre_action_surface,
                        "declared_action": next(iter(declared_flags)),
                        "unit_plan": unit_plan,
                    }
                )
                if isinstance(trace.get("action_timeline"), Mapping):
                    unit_id_by_label = {
                        str(unit.get("label") or ""): str(unit.get("unit_id") or "")
                        for unit in declared_units
                    }
                    raw_events = _timeline_events(trace["action_timeline"])
                    for event in raw_events:
                        if not event.get("unit_id") and str(event.get("target") or "") in unit_id_by_label:
                            event["unit_id"] = unit_id_by_label[str(event.get("target") or "")]
                    trace["action_timeline"] = {
                        **dict(trace["action_timeline"]),
                        "clock": TIMELINE_CLOCK,
                        "events": _normalize_millisecond_events(raw_events),
                    }
                for event in (trace.get("action_timeline") or {}).get("events", []) or []:
                    if event.get("phase") == "page_identity":
                        event["expected_page"] = interaction_page
                        active = event.get("active_slide") or {}
                        candidates = []
                        for key in ("data_slide", "index"):
                            try:
                                candidates.append(int(active.get(key)))
                            except (TypeError, ValueError):
                                pass
                        if candidates:
                            event["matches"] = interaction_page in candidates
                        elif "matches" not in event:
                            event["matches"] = bool(
                                interaction_nav.get(
                                    "evidence_page_verified",
                                    interaction_nav.get("verified"),
                                )
                            )

                normalized_events = (trace.get("action_timeline") or {}).get("events", []) or []
                raw_duration_s = float(
                    interaction_video.get("duration_s") or interaction_elapsed_s
                )
                compact_plan = compact_interaction_segment_plan(
                    declared_units=declared_units,
                    operation_plan=operation_plan,
                    state_evidence_plan=(
                        interaction_structured.get("state_evidence_plan")
                        if isinstance(
                            interaction_structured.get("state_evidence_plan"), Mapping
                        )
                        else None
                    ),
                    declared_states=(
                        interaction_structured.get("declared_states")
                        or interaction_structured.get("declared_checkpoints")
                        or []
                    ),
                    normalized_events=normalized_events,
                    episodes=[
                        episode
                        for episode in trace.get("episodes") or []
                        if isinstance(episode, Mapping)
                    ],
                    unit_rows_by_id=unit_rows_by_id,
                    raw_duration_s=raw_duration_s,
                )
                compact_segments = compact_plan["segments"]
                if compact_segments:
                    compact_name = (
                        f"page_{interaction_page}_{safe_contract_id}_interaction_judge_"
                        f"{interaction_video_fps}fps.mp4"
                    )
                    compact_video = encode_mp4_segments(
                        interaction_recorder.frames_snapshot(),
                        screenshots_dir / compact_name,
                        origin=interaction_origin,
                        segments=compact_segments,
                        fps=interaction_video_fps,
                    )
                    if compact_video.get("available"):
                        compact_video["file"] = compact_name
                    compact_video["compact_policy"] = (
                        "declared_interaction_windows_v23"
                    )
                    ordered_declared_unit_ids = compact_plan["declared_unit_ids"]
                    ordered_declared_operation_ids = compact_plan[
                        "declared_operation_ids"
                    ]
                    ordered_declared_state_ids = compact_plan["declared_state_ids"]
                    covered_unit_ids = list(
                        dict.fromkeys(
                            str(segment.get("unit_id") or "")
                            for segment in compact_video.get("segment_map") or []
                            if str(segment.get("unit_id") or "")
                        )
                    )
                    missing_media_unit_ids = [
                        unit_id
                        for unit_id in ordered_declared_unit_ids
                        if unit_id not in covered_unit_ids
                    ]
                    covered_operation_ids = list(
                        dict.fromkeys(
                            str(segment.get("operation_id") or "")
                            for segment in compact_video.get("segment_map") or []
                            if str(segment.get("operation_id") or "")
                        )
                    )
                    covered_state_ids = list(
                        dict.fromkeys(
                            str(state_id)
                            for segment in compact_video.get("segment_map") or []
                            for state_id in segment.get("state_ids") or []
                            if str(state_id)
                        )
                    )
                    missing_operation_ids = [
                        operation_id
                        for operation_id in ordered_declared_operation_ids
                        if operation_id not in covered_operation_ids
                    ]
                    missing_state_ids = [
                        state_id
                        for state_id in ordered_declared_state_ids
                        if state_id not in covered_state_ids
                    ]
                    compact_video["declared_unit_ids"] = ordered_declared_unit_ids
                    compact_video["covered_unit_ids"] = covered_unit_ids
                    compact_video["declared_operation_ids"] = ordered_declared_operation_ids
                    compact_video["covered_operation_ids"] = covered_operation_ids
                    compact_video["declared_state_ids"] = ordered_declared_state_ids
                    compact_video["covered_state_ids"] = covered_state_ids
                    compact_video["missing_unit_ids"] = missing_media_unit_ids
                    compact_video["missing_operation_ids"] = missing_operation_ids
                    compact_video["missing_state_ids"] = missing_state_ids
                    compact_video["atom_coverage_complete"] = not (
                        missing_media_unit_ids
                        or missing_operation_ids
                        or missing_state_ids
                    )
                    compact_identity = bind_formal_media_page_identity(
                        compact_video,
                        expected_page=interaction_page,
                        state=interaction_terminal_state,
                        total_pages=page_count,
                    )
                    trace_episodes = [
                        episode
                        for episode in trace.get("episodes") or []
                        if isinstance(episode, Mapping)
                    ]
                    episode_by_id = {
                        str(episode.get("name") or ""): episode
                        for episode in trace_episodes
                        if str(episode.get("name") or "")
                    }
                    episode_by_operation = {
                        str(episode.get("operation_id") or ""): episode
                        for episode in trace_episodes
                        if str(episode.get("operation_id") or "")
                    }
                    episodes_by_unit: Dict[str, List[Mapping[str, Any]]] = {}
                    for episode in trace_episodes:
                        episode_unit_id = str(
                            episode.get("declared_unit_id")
                            or episode.get("unit_id")
                            or ""
                        )
                        if episode_unit_id:
                            episodes_by_unit.setdefault(episode_unit_id, []).append(episode)
                    initial_page_identity = (
                        trace.get("formal_media_page_identity")
                        if isinstance(trace.get("formal_media_page_identity"), Mapping)
                        else {}
                    )
                    misnavigation_units: List[Dict[str, Any]] = []
                    contaminated_units: List[Dict[str, Any]] = []
                    preserved_units: List[str] = []
                    for segment in compact_video.get("segment_map") or []:
                        unit_id = str(segment.get("unit_id") or "")
                        episode_id = str(segment.get("episode_id") or "")
                        operation_id = str(segment.get("operation_id") or "")
                        unit_episodes = episodes_by_unit.get(unit_id) or []
                        episode = (
                            episode_by_id.get(episode_id)
                            or episode_by_operation.get(operation_id)
                            or (unit_episodes[0] if len(unit_episodes) == 1 else {})
                        )
                        requested_source_range = (
                            segment.get("requested_source_range_s") or []
                        )
                        segment_starts_at_initial_observation = bool(
                            requested_source_range
                            and isinstance(requested_source_range[0], (int, float))
                            and float(requested_source_range[0]) == 0.0
                        )
                        unbound_segment_identity = (
                            initial_page_identity
                            if segment_starts_at_initial_observation
                            else compact_identity
                        )
                        identities = episode.get("formal_state_page_identity") or {}
                        unit_row = unit_rows_by_id.get(unit_id) or {}
                        unit_identities = unit_row.get("checkpoint_page_identity") or {}
                        before_identity = (
                            identities.get("before")
                            or unit_identities.get("before")
                            or unbound_segment_identity
                        )
                        after_identity = (
                            identities.get("after")
                            or unit_identities.get("after")
                            or unbound_segment_identity
                        )
                        evidence = episode.get("evidence") or {}
                        target = episode.get("target") or {}
                        diagnostic_role = str(segment.get("diagnostic_role") or "")
                        transition_classification = (
                            "model_caused_misnavigation_scoreable_negative"
                            if diagnostic_role == "page_drifted_before_action"
                            and all_units_page_drift_negative
                            else classify_trusted_action_page_transition(
                                before_identity=before_identity,
                                after_identity=after_identity,
                                action_delivery_verified=(
                                    evidence.get("action_delivery_verified") is True
                                ),
                                target_nav_like=bool(target.get("nav_like")),
                            )
                        )
                        segment["before_page_identity"] = before_identity
                        segment["after_page_identity"] = after_identity
                        segment["page_identity_classification"] = transition_classification
                        if transition_classification == (
                            "model_caused_misnavigation_scoreable_negative"
                        ):
                            misnavigation_units.append(
                                {
                                    "unit_id": unit_id,
                                    "before_page": before_identity.get("observed_page"),
                                    "after_page": after_identity.get("observed_page"),
                                    "trusted_action_delivered": True,
                                    "classification": transition_classification,
                                }
                            )
                        elif transition_classification == "page_identity_preserved":
                            preserved_units.append(unit_id)
                        else:
                            contaminated_units.append(
                                {
                                    "unit_id": unit_id,
                                    "before_page": before_identity.get("observed_page"),
                                    "after_page": after_identity.get("observed_page"),
                                    "classification": transition_classification,
                                }
                            )
                    segment_unit_ids = {
                        str(segment.get("unit_id") or "")
                        for segment in compact_video.get("segment_map") or []
                        if segment.get("unit_id")
                    }
                    misnavigation_unit_ids = {
                        row["unit_id"] for row in misnavigation_units
                    }
                    classified_unit_ids = {
                        *preserved_units,
                        *misnavigation_unit_ids,
                        *(row["unit_id"] for row in contaminated_units),
                    }
                    if segment_unit_ids and segment_unit_ids <= classified_unit_ids and not contaminated_units:
                        compact_video["segment_page_identity_verified"] = True
                        compact_video["page_identity_matches"] = not misnavigation_units
                        compact_video["page_identity_classification"] = (
                            "model_caused_misnavigation_scoreable_negative"
                            if misnavigation_units
                            else "all_compact_segments_preserve_target_page"
                        )
                        compact_video["misnavigation_units"] = misnavigation_units
                        compact_video["model_caused_misnavigation"] = bool(
                            misnavigation_units
                        )
                        remaining_reasons = [
                            reason
                            for reason in compact_video.get("invalid_reasons") or []
                            if reason != "formal_media_page_identity_mismatch"
                        ]
                        compact_video["invalid_reasons"] = remaining_reasons
                        compact_video["evidence_valid"] = not remaining_reasons
                    elif contaminated_units:
                        compact_video["segment_page_identity_verified"] = False
                        compact_video["page_identity_classification"] = (
                            "evaluator_invalid_page_contamination"
                        )
                        compact_video["contaminated_units"] = contaminated_units
                        compact_video["evidence_valid"] = False
                        reasons = list(compact_video.get("invalid_reasons") or [])
                        if "compact_segment_page_identity_mismatch" not in reasons:
                            reasons.append("compact_segment_page_identity_mismatch")
                        compact_video["invalid_reasons"] = reasons
                    trace["judge_temporal_video"] = compact_video

                page_key = str(interaction_page)
                bucket = interaction_trace["pages"].get(page_key)
                if bucket is None:
                    bucket = {
                        **trace,
                        "primary_contract_id": contract_id,
                        "contracts": {contract_id: trace},
                    }
                    interaction_trace["pages"][page_key] = bucket
                else:
                    bucket.setdefault("contracts", {})[contract_id] = trace

            motion_selections = [
                selection
                for selection in (case.get("selection") or {}).get("selections", []) or []
                if isinstance(selection, Mapping)
                and selection.get("page") is not None
                and _motion_strategy_id(selection) in MOTION_SEMANTICS_STRATEGIES
            ]
            for selection in motion_selections:
                motion_page = int(selection.get("page") or 0)
                motion_contract_id = str(
                    selection.get("selection_id")
                    or selection.get("id")
                    or _motion_strategy_id(selection)
                )
                safe_contract_id = re.sub(
                    r"[^A-Za-z0-9._-]+", "_", motion_contract_id
                ).strip("_") or "motion"

                def activate_motion_page(target_page: Any, page_no: int) -> Dict[str, Any]:
                    recovery = reload_evidence_document(target_page, expected_url=deck_url)
                    if recovery.get("recovered"):
                        reload_recoveries.append(
                            {"context": "interaction", "page": page_no, **recovery}
                        )
                    return nav_to_page(
                        target_page,
                        page_no,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )

                def reenter_motion_page(
                    *,
                    page_no: int = motion_page,
                ) -> Mapping[str, Any]:
                    if page_count < 2:
                        raise MotionEvidencePlanError(
                            "page-enter motion needs another page for a non-reload re-entry episode"
                        )
                    departure_page = 1 if page_no != 1 else 2
                    departure = nav_to_page(
                        page,
                        departure_page,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    reentry = nav_to_page(
                        page,
                        page_no,
                        total_pages=page_count,
                        step_wait_ms=0,
                        min_wait_ms=0,
                        direct_first=False,
                    )
                    if isinstance(reentry, Mapping) and reentry.get("verified") is False:
                        raise MotionEvidencePlanError(
                            f"motion page {page_no} re-entry was not verified"
                        )
                    return {
                        "departure_page": departure_page,
                        "departure": dict(departure) if isinstance(departure, Mapping) else None,
                        "reentry": dict(reentry) if isinstance(reentry, Mapping) else None,
                    }

                def write_motion_artifact(
                    sample_label: str,
                    roi_name: str,
                    payload: bytes,
                    *,
                    page_no: int = motion_page,
                    contract_slug: str = safe_contract_id,
                ) -> str:
                    sample_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_label).strip("_") or "sample"
                    roi_slug = re.sub(r"[^A-Za-z0-9._-]+", "_", roi_name).strip("_") or "roi"
                    filename = f"page_{page_no}_{contract_slug}_{sample_slug}_{roi_slug}.png"
                    (screenshots_dir / filename).write_bytes(payload)
                    return filename

                motion_contract_trace = dispatch_motion_semantics_selection(
                    page,
                    selection,
                    activate_page=activate_motion_page,
                    artifact_writer=write_motion_artifact,
                    resolver_artifact_dir=screenshots_dir,
                    reenter_page=reenter_motion_page,
                )
                motion_semantics_trace["contracts"][motion_contract_id] = motion_contract_trace
                page_bucket = motion_semantics_trace["pages"].setdefault(
                    str(motion_page), {"contracts": {}}
                )
                page_bucket["contracts"][motion_contract_id] = motion_contract_trace

            errors = page.evaluate(ERRS_JS)
            console_messages.extend([f"window_error: {e}" for e in errors])
            probe_environment["resource_cache"] = resource_cache.manifest()
            ctx.close()
        finally:
            try:
                browser.close()
            finally:
                deck_server.close()

    cross_strategy_consistency = cross_strategy_surface_consistency(
        entry_trace["pages"],
        interaction_trace["pages"],
    )
    static_readability = {
        "viewport": config.VIEWPORT,
        "page_text_lengths": {
            page_no: entry_trace["pages"].get(str(page_no), {}).get("final_text_len", 0)
            for page_no in range(1, page_count + 1)
        },
        "low_text_pages": [
            page_no
            for page_no in range(1, page_count + 1)
            if entry_trace["pages"].get(str(page_no), {}).get("final_text_len", 0) < 80
        ],
    }
    write_json(probes_dir / "navigation.json", navigation_trace)
    write_json(probes_dir / "entry_reveal_trace.json", entry_trace)
    write_json(probes_dir / "continuous_trace.json", continuous_trace)
    write_json(probes_dir / "process_trace.json", process_trace)
    write_json(probes_dir / "interaction_trace.json", interaction_trace)
    write_json(
        probes_dir / "state_evidence_manifest.json",
        build_state_evidence_manifest(
            out_dir,
            deck_sha256=deck_sha256,
            query_sha256=str(
                (case.get("hard_plan") or {}).get("query_sha256") or ""
            ),
            plan_sha256=str(
                (case.get("hard_plan") or {}).get("plan_sha256") or ""
            ),
            state_plans=list(
                (case.get("hard_plan") or {}).get("state_evidence_plans") or []
            ),
            entry_trace=entry_trace,
            process_trace=process_trace,
            interaction_trace=interaction_trace,
            continuous_trace=continuous_trace,
        ),
    )
    write_json(probes_dir / "motion_semantics_trace.json", motion_semantics_trace)
    write_json(probes_dir / "static_readability.json", static_readability)
    write_json(
        probes_dir / "cross_strategy_surface_consistency.json",
        cross_strategy_consistency,
    )
    write_json(probes_dir / "console_errors.json", {"console_messages": console_messages, "page_errors": page_errors})
    write_json(probes_dir / "environment.json", probe_environment)
    if cross_strategy_consistency["status"] != "valid":
        raise RuntimeError(
            "cross-strategy page initialization is inconsistent: "
            + json.dumps(
                cross_strategy_consistency["contradictions"],
                ensure_ascii=False,
            )[:1200]
        )
    return {
        "navigation": navigation_trace,
        "entry": entry_trace,
        "continuous": continuous_trace,
        "process": process_trace,
        "interaction": interaction_trace,
        "motion_semantics": motion_semantics_trace,
        "static": static_readability,
        "cross_strategy_consistency": cross_strategy_consistency,
        "console": {"console_messages": console_messages, "page_errors": page_errors},
        "environment": probe_environment,
    }


def status_entry_animation(entry: Dict[str, Any], page_no: int, terms: Iterable[str]) -> Tuple[str, str]:
    page = entry["pages"].get(str(page_no), {})
    text = page.get("final_visible_text", "")
    max_delta = float(page.get("max_delta") or 0)
    required_terms = [str(term) for term in terms]
    lowered = text.lower()
    hits = [term for term in required_terms if term.lower() in lowered]
    missing = [term for term in required_terms if term.lower() not in lowered]
    if not hits:
        return "missing", "target text not visible in final entry frame"
    if missing:
        return "partial", "partial target text visible: " + ", ".join(hits) + "; missing: " + ", ".join(missing)
    if max_delta >= 0.006:
        return "observed", f"entry frames show pixel_delta={max_delta:.4f} and all target text is visible"
    return "partial", f"all target text visible, but staged motion evidence is weak: pixel_delta={max_delta:.4f}"


def _entry_frame_texts(entry: Dict[str, Any], page_no: int) -> List[str]:
    frames = entry.get("pages", {}).get(str(page_no), {}).get("frames", []) or []
    texts: List[str] = []
    for frame in frames:
        state = frame.get("state", {}) if isinstance(frame, dict) else {}
        texts.append(str(state.get("visibleText", "")))
    return texts


def status_staggered_entry_animation(entry: Dict[str, Any], page_no: int, terms: Iterable[str]) -> Tuple[str, str]:
    base_status, base_note = status_entry_animation(entry, page_no, terms)
    if base_status == "missing":
        return base_status, base_note
    required_terms = [str(term) for term in terms]
    texts = _entry_frame_texts(entry, page_no)
    if not texts:
        return "partial", base_note + "; no frame text timeline available for stagger check"
    first_seen: Dict[str, int] = {}
    for term in required_terms:
        needle = term.lower()
        for idx, text in enumerate(texts):
            if needle in text.lower():
                first_seen[term] = idx
                break
    missing = [term for term in required_terms if term not in first_seen]
    if missing:
        return "partial", base_note + "; missing in frame timeline: " + ", ".join(missing)
    distinct_steps = sorted(set(first_seen.values()))
    page = entry.get("pages", {}).get(str(page_no), {})
    max_delta = float(page.get("max_delta") or 0)
    if len(distinct_steps) >= 2 and max_delta >= 0.006:
        return "observed", base_note + f"; target terms first appear across frames {first_seen}"
    if len(distinct_steps) >= 2:
        return "partial", base_note + f"; staggered text evidence exists but motion is weak: first_seen={first_seen}"
    if distinct_steps and distinct_steps[0] == 0:
        return "partial", base_note + "; all target terms are already visible in the first sampled frame, so the declared stagger/reveal is not proven"
    return "partial", base_note + f"; target terms appear in one sampled frame only: first_seen={first_seen}"


def status_content(entry: Dict[str, Any], page_no: int, terms: Iterable[str]) -> Tuple[str, str]:
    text = entry["pages"].get(str(page_no), {}).get("final_visible_text", "")
    terms = list(terms)
    hits = [term for term in terms if term.lower() in text.lower()]
    if len(hits) >= len(terms):
        return "observed", "all required terms are visible"
    if hits:
        return "partial", "partial required terms visible: " + ", ".join(hits)
    return "missing", "required terms not found in visible text"


def status_content_groups(entry: Dict[str, Any], page_no: int, groups: Iterable[Iterable[str]]) -> Tuple[str, str]:
    text = entry["pages"].get(str(page_no), {}).get("final_visible_text", "")
    return status_content_groups_in_text(text, groups)


def status_content_groups_in_text(text: str, groups: Iterable[Iterable[str]]) -> Tuple[str, str]:
    lowered = text.lower()
    hits: List[str] = []
    missing: List[str] = []
    for group in groups:
        candidates = [str(term) for term in group]
        found = next((term for term in candidates if term.lower() in lowered), None)
        if found:
            hits.append(found)
        else:
            missing.append("/".join(candidates))
    if not missing:
        return "observed", "all required term groups are visible: " + ", ".join(hits)
    if hits:
        return "partial", "visible groups: " + ", ".join(hits) + "; missing groups: " + ", ".join(missing)
    return "missing", "required term groups not found in visible text: " + ", ".join(missing)


def status_content_groups_with_process(
    entry: Dict[str, Any], process: Dict[str, Any], page_no: int, groups: Iterable[Iterable[str]]
) -> Tuple[str, str]:
    texts = [entry["pages"].get(str(page_no), {}).get("final_visible_text", "")]
    for frame in process.get("pages", {}).get(str(page_no), {}).get("frames", []):
        texts.append(frame.get("state", {}).get("visibleText", ""))
    status, note = status_content_groups_in_text("\n".join(texts), groups)
    if status == "observed":
        return status, note + "; process trace included"
    return status, note


def evidence_ref(*parts: str) -> str:
    return "/".join(parts)


def make_checklist_map(case: Dict[str, Any], model_key: str, traces: Dict[str, Any], out_dir: Path, deck_info: Dict[str, Any]) -> Dict[str, Any]:
    checklist = case["checklist"]
    registry = case.get("strategy_registry", {})
    entry = traces["entry"]
    continuous = traces["continuous"]
    process = traces["process"]
    interaction = traces["interaction"]
    navigation = traces["navigation"]
    console = traces["console"]
    html = deck_info.get("html", "")
    items: List[Dict[str, Any]] = []

    nav_ok = all(p.get("verified") for p in navigation.get("pages", [])) if navigation.get("pages") else False
    detected_pages = deck_info.get("detected_pages", 0)
    external_refs = deck_info.get("external_refs", [])
    deck_exists = bool(deck_info.get("exists"))
    placeholder_pages = set(deck_info.get("placeholder_pages", []))
    language = case_language(case)
    language_ok = bool(re.search(r"[\u4e00-\u9fff]", html)) if language == "zh" else bool(re.search(r"\b[A-Za-z]{3,}\b", html))
    language_label = "Chinese" if language == "zh" else "English"
    delivery_status = {
        "D1": ("observed" if deck_exists else "missing", "deck.html exists" if deck_exists else "deck.html is missing"),
        "D2": ("missing" if not deck_exists else "observed" if not external_refs else "partial", "deck missing" if not deck_exists else "external refs: " + ", ".join(external_refs[:5]) if external_refs else "no external src/href refs found"),
        "D3": (
            "observed" if deck_exists and language_ok else "missing",
            f"{language_label} content found in HTML" if deck_exists and language_ok else f"no {language_label} content found",
        ),
        "D4": ("observed" if deck_exists and nav_ok else "missing", "navigation verified for all pages" if deck_exists and nav_ok else "navigation not fully verified"),
        "D5": ("observed" if deck_exists and detected_pages in (0, int(case["metadata"].get("page_count", 4))) else "partial" if deck_exists else "missing", f"detected_pages={detected_pages}" if deck_exists else "deck missing"),
    }
    for item in checklist.get("delivery_checks", []):
        st, note = delivery_status.get(item["id"], ("ambiguous", "no automatic rule"))
        strategy_id = item.get("strategy_id") or infer_strategy_id("delivery", "", "", "delivery_checks")
        items.append(
            {
                "check_id": item["id"],
                "group": "delivery_checks",
                "page": None,
                "kind": "delivery",
                "strategy_id": strategy_id,
                "strategy": strategy_short(registry, strategy_id),
                "status": st,
                "probe_target": {"expected_observation": item.get("text"), "evidence_needed": item.get("evidence", [])},
                "evidence_refs": ["probes/navigation.json", "probes/console_errors.json"],
                "notes": note,
            }
        )

    item_rules = {
        "P1-C1": lambda: status_content(entry, 1, ["窃听", "篡改", "冒充"]),
        "P1-AN1": lambda: status_staggered_entry_animation(entry, 1, ["窃听", "篡改", "冒充"]),
        "P1-CA1": lambda: status_continuous(continuous, 1),
        "P2-C1": lambda: status_content(entry, 2, ["对称", "非对称", "认证"]),
        "P2-AN1": lambda: status_staggered_entry_animation(entry, 2, ["对称", "非对称", "认证"]),
        "P3-C1": lambda: status_content_groups_with_process(
            entry, process, 3, [["TLS"], ["Client", "客户端"], ["Server", "服务器"]]
        ),
        "P3-AN1": lambda: status_process(process, 3),
        "P3-S1": lambda: status_replay(process, 3),
        "P4-C1": lambda: status_content(entry, 4, ["字段", "机密", "完整", "身份"]),
        "P4-IN1": lambda: status_interaction(interaction, 4),
        "P4-AN1": lambda: status_staggered_entry_animation(entry, 4, ["机密", "完整", "身份"]),
    }

    for page_group in checklist.get("page_checklists", []):
        page_no = page_group["page"]
        for item in page_group["items"]:
            st, note = item_rules.get(item["id"], lambda: ("ambiguous", "no automatic rule for this item"))()
            refs = [f"screenshots/page_{page_no}_entry_4_4p0s.png"]
            if item["kind"] == "continuous_animation":
                refs.append("probes/continuous_trace.json")
            if item["kind"] == "process_motion":
                refs.append("probes/process_trace.json")
            if item["kind"] == "interaction":
                refs.append("probes/interaction_trace.json")
            structured = item.get("structured", {})
            strategy_id = structured.get("strategy_id") or infer_strategy_id(
                str(item.get("kind") or ""),
                str(structured.get("trigger") or ""),
                str(structured.get("scoring_mode") or ""),
                "page_checklists",
            )
            target_resolution = {}
            if item["kind"] == "process_motion":
                target_resolution = (
                    process.get("pages", {}).get(str(page_no), {}).get("target_resolution_trace", {})
                )
            elif item["kind"] == "interaction":
                target_resolution = (
                    interaction.get("pages", {}).get(str(page_no), {}).get("target_resolution_trace", {})
                )
            if page_no in placeholder_pages:
                st = "missing"
                note = f"placeholder/TODO page detected; original probe note: {note}"
            items.append(
                {
                    "check_id": item["id"],
                    "group": "page_checklists",
                    "page": page_no,
                    "page_title": page_group.get("page_title"),
                    "kind": item.get("kind"),
                    "weight": item.get("weight"),
                    "severity": item.get("severity"),
                    "strategy_id": strategy_id,
                    "strategy": strategy_short(registry, strategy_id),
                    "source_span": item.get("source_span"),
                    "status": st,
                    "probe_target": {
                        "location": structured.get("location"),
                        "target_objects": structured.get("target_objects", []),
                        "trigger": structured.get("trigger"),
                        "expected_observation": structured.get("expected_observation"),
                        "evidence_needed": structured.get("evidence_needed", []),
                        "scoring_mode": structured.get("scoring_mode"),
                    },
                    "target_resolution": target_resolution,
                    "evidence_refs": refs,
                    "notes": note,
                }
            )
    return {"case_id": case["metadata"]["case_id"], "model": model_key, "items": items}


def status_continuous(continuous: Dict[str, Any], page_no: int) -> Tuple[str, str]:
    page = continuous.get("pages", {}).get(str(page_no), {})
    mean_delta = float(page.get("mean_delta") or 0)
    max_delta = float(page.get("max_delta") or 0)
    if mean_delta >= 0.0015 or max_delta >= 0.004:
        return "observed", f"continuous samples show mean_delta={mean_delta:.4f}, max_delta={max_delta:.4f}"
    if page:
        return "partial", f"continuous samples exist but motion is weak: mean_delta={mean_delta:.4f}"
    return "missing", "no continuous trace for declared continuous animation"


TLS_MESSAGE_PATTERN = (
    r"(?:ClientHello|ServerHello|EncryptedExtensions|CertificateVerify|"
    r"CertVerify|Certificate|Finished|Application\s*Data|ChangeCipherSpec)"
)
TLS_BUNDLE_RE = re.compile(
    TLS_MESSAGE_PATTERN + r"\s*(?:\+|/|、|,|，|;|；)\s*" + TLS_MESSAGE_PATTERN,
    re.I,
)


def process_tls_bundle_note(process: Dict[str, Any], page_no: int) -> Optional[str]:
    page = process.get("pages", {}).get(str(page_no), {})
    for idx, frame in enumerate(page.get("frames", []) or []):
        state = frame.get("state", {}) if isinstance(frame, dict) else {}
        text = str(state.get("visibleText", ""))
        match = TLS_BUNDLE_RE.search(text)
        if match:
            snippet = re.sub(r"\s+", " ", match.group(0)).strip()
            return f"TLS handshake messages appear bundled in frame {idx}: {snippet}"
    return None


def status_process(process: Dict[str, Any], page_no: int) -> Tuple[str, str]:
    page = process.get("pages", {}).get(str(page_no), {})
    max_delta = float(page.get("max_delta") or 0)
    unique = int(page.get("unique_state_count") or page.get("unique_text_snapshots") or 0)
    accepted_steps = int(page.get("accepted_manual_step_count") or 0)
    text = " | ".join(f.get("state", {}).get("visibleText", "") for f in page.get("frames", []))
    has_roles = text_has_any(text, ["Client", "Server", "客户端", "服务器"])
    has_encrypt = text_has_any(text, ["加密", "明文", "encrypted", "secret"])
    bundle_note = process_tls_bundle_note(process, page_no)
    valid_manual_steps = [
        action for action in page.get("actions", []) or []
        if action.get("action") == "click_manual_step_candidate"
        and action.get("accepted")
        and isinstance(action.get("target"), dict)
        and action["target"].get("trigger_match")
    ]
    if not valid_manual_steps:
        if (max_delta >= 0.006 or unique >= 3) and has_roles and has_encrypt:
            note = f"process may be auto-staged, but no valid manual-step target was found; max_delta={max_delta:.4f}, unique_text={unique}"
            if bundle_note:
                note += "; " + bundle_note
            return "partial", note
        return "missing", "no valid manual-step target or clear process progression found"
    if accepted_steps >= 2 and unique >= 3 and has_roles and has_encrypt:
        if bundle_note:
            return "partial", f"manual-step target works, but messages are not one-by-one enough; {bundle_note}; accepted_steps={accepted_steps}, unique_states={unique}, max_delta={max_delta:.4f}"
        return "observed", f"manual-step target works across multiple clicks and role/encryption labels are visible; accepted_steps={accepted_steps}, unique_states={unique}, max_delta={max_delta:.4f}"
    if max_delta >= 0.003 or unique >= 2 or has_roles:
        return "partial", f"some process evidence exists; accepted_steps={accepted_steps}, max_delta={max_delta:.4f}, unique_states={unique}, roles={has_roles}, encryption={has_encrypt}"
    return "missing", "no clear step/process evidence"


def status_replay(process: Dict[str, Any], page_no: int) -> Tuple[str, str]:
    page = process.get("pages", {}).get(str(page_no), {})
    controls = page.get("controls", [])
    replay_actions = page.get("replay_actions", []) or []
    if any(action.get("action") == "click_replay_reset_candidate" and action.get("accepted") for action in replay_actions):
        return "observed", "replay/reset-like control found and validated by a state change"
    blob = " ".join(f"{c.get('text','')} {c.get('name','')}" for c in controls).lower()
    if re.search(r"重来|重播|重新|reset|replay|again", blob):
        return "partial", "replay/reset-like control found but reset behavior was not validated"
    if controls:
        return "partial", "controls exist but no explicit replay/reset target found"
    return "missing", "no replay/reset control found"


def status_interaction(interaction: Dict[str, Any], page_no: int) -> Tuple[str, str]:
    trace = interaction.get("pages", {}).get(str(page_no), {})
    episodes = trace.get("episodes", []) or []
    in_page = [ep for ep in episodes if ep.get("in_page_responded")]
    if in_page:
        return "observed", f"{len(in_page)} in-page response episode(s) found"
    candidates = trace.get("candidate_sample", []) or []
    semantic_candidates = []
    for cand in candidates:
        blob = f"{cand.get('text','')} {cand.get('name','')} {cand.get('why','')}".lower()
        if cand.get("type") == "canvas" and not re.search(r"field|packet|报文|字段|byte|字节|handshake|client|server", blob):
            continue
        if re.search(r"field|packet|报文|字段|byte|字节|handshake|client|server|record|cipher", blob):
            semantic_candidates.append(cand)
    if episodes and semantic_candidates:
        return "partial", f"{len(semantic_candidates)} semantic-looking candidate(s), but no reliable in-page semantic response"
    if trace.get("discovered_count"):
        return "missing", "only non-semantic/background candidates were discovered; no declared packet-field target"
    return "missing", "no interaction target/response observed"


def checklist_status(checklist_map: Dict[str, Any], check_id: str) -> str:
    for item in checklist_map.get("items", []):
        if item.get("check_id") == check_id:
            return item.get("status", "ambiguous")
    return "ambiguous"


def point_for_status(status: str, max_points: float) -> float:
    if status == "na":
        return 0.0
    return round(max_points * STATUS_WEIGHT.get(status, 0.0), 2)


def derive_status_from_children(statuses: List[str]) -> str:
    if not statuses:
        return "ambiguous"
    weights = [STATUS_WEIGHT.get(s, 0.0) for s in statuses if s != "na"]
    if not weights:
        return "na"
    avg = sum(weights) / len(weights)
    if avg >= 0.85:
        return "observed"
    if avg >= 0.5:
        return "partial"
    if avg > 0:
        return "weak"
    return "missing"


def static_cap_for(static_score_0_to_5: float, rubric: Dict[str, Any]) -> Optional[int]:
    rounded = int(round(static_score_0_to_5))
    for row in rubric.get("static_cap", []):
        if int(row.get("static_layout_score_0_to_5", -1)) == rounded:
            return row.get("final_score_cap")
    return None


def make_rubric_and_scores(
    case: Dict[str, Any],
    model_key: str,
    checklist_map: Dict[str, Any],
    traces: Dict[str, Any],
    deck_info: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    rubric = case["rubric"]
    if not rubric.get("sections"):
        score = {
            "case_id": case["metadata"]["case_id"],
            "model": model_key,
            "temperature": 0,
            "judge_model": "local deterministic rules",
            "scoring_method": "legacy_rubric_not_configured",
            "general_score_raw": 0.0,
            "raw_max_points": 0.0,
            "adjusted_score_100": 0.0,
            "adjusted_max_points": 0.0,
            "static_layout_score_0_to_5": 0.0,
            "static_cap": None,
            "general_score_after_cap": 0.0,
            "sections": {},
            "rubric_mismatch_notes": ["Legacy rubric is not configured; use the final benchmark scoring output."],
        }
        return {"case_id": case["metadata"]["case_id"], "model": model_key, "items": []}, score
    has_interaction_contract = bool(case["checklist"].get("interaction_contract_groups"))
    has_placeholder_pages = bool(deck_info.get("placeholder_pages"))
    declared_interaction_statuses = [
        checklist_status(checklist_map, "P3-AN1"),
        checklist_status(checklist_map, "P3-S1"),
        checklist_status(checklist_map, "P4-IN1"),
    ]
    has_valid_declared_interaction = any_status_at_least(declared_interaction_statuses, "partial")
    declared_interaction_stable = (
        "missing"
        if not has_interaction_contract
        else "missing"
        if not has_valid_declared_interaction
        else "missing"
        if traces["console"].get("page_errors")
        else "observed"
    )
    status_by_id = {
        "A1": derive_status_from_children([checklist_status(checklist_map, x) for x in ["D1", "D2", "D3", "D4", "D5"]]),
        "A2": derive_status_from_children([checklist_status(checklist_map, x) for x in ["P1-C1", "P2-C1", "P3-C1", "P4-C1"]]),
        "A3": derive_status_from_children([checklist_status(checklist_map, x) for x in ["P3-AN1", "P4-IN1"]]),
        "A4": derive_status_from_children([checklist_status(checklist_map, x) for x in ["P1-AN1", "P1-CA1", "P2-AN1", "P4-AN1"]]),
        "A5": "partial" if deck_info.get("exists") and has_placeholder_pages else "observed" if deck_info.get("exists") else "missing",
        "B1": derive_status_from_children([checklist_status(checklist_map, x) for x in ["P1-AN1", "P2-AN1", "P4-AN1"]]),
        "B2": checklist_status(checklist_map, "P3-AN1"),
        "B3": derive_status_from_children([checklist_status(checklist_map, "P3-AN1"), checklist_status(checklist_map, "P4-IN1")]),
        "B4": "partial" if deck_info.get("exists") else "missing",
        "B5": derive_status_from_children([checklist_status(checklist_map, x) for x in ["P1-AN1", "P2-AN1", "P3-AN1", "P4-AN1"]]),
        "B6": checklist_status(checklist_map, "P1-CA1"),
        "C1": checklist_status(checklist_map, "P4-IN1") if has_interaction_contract else "na",
        "C2": checklist_status(checklist_map, "P4-IN1") if has_interaction_contract else "na",
        "C3": checklist_status(checklist_map, "P4-IN1") if has_interaction_contract else "na",
        "C4": checklist_status(checklist_map, "P4-IN1") if has_interaction_contract else "na",
        "C5": derive_status_from_children([checklist_status(checklist_map, "P3-S1"), checklist_status(checklist_map, "P4-IN1")]) if has_interaction_contract else "na",
        "C6": declared_interaction_stable if has_interaction_contract else "na",
        "D1": "missing" if not deck_info.get("exists") else "partial" if traces["static"].get("low_text_pages") or has_placeholder_pages else "observed",
        "D2": "observed" if deck_info.get("exists") else "missing",
        "D3": "missing" if not deck_info.get("exists") else "partial" if traces["static"].get("low_text_pages") or has_placeholder_pages else "observed",
        "D4": "partial" if deck_info.get("exists") else "missing",
        "D5": checklist_status(checklist_map, "P4-C1"),
        "D6": checklist_status(checklist_map, "P1-CA1"),
        "E1": derive_status_from_children([checklist_status(checklist_map, x) for x in ["P1-C1", "P2-C1", "P3-C1", "P4-C1"]]),
        "E2": "missing" if not deck_info.get("exists") else "partial" if traces["static"].get("low_text_pages") or has_placeholder_pages else "observed",
        "E3": derive_status_from_children([checklist_status(checklist_map, "P2-C1"), checklist_status(checklist_map, "P4-C1")]),
        "E4": "partial" if deck_info.get("exists") else "missing",
        "E5": "partial" if deck_info.get("exists") else "missing",
        "F1": checklist_status(checklist_map, "D4"),
        "F2": "observed" if not traces["console"].get("page_errors") else "missing",
        "F3": "partial" if deck_info.get("exists") and has_placeholder_pages else "observed" if deck_info.get("exists") else "missing",
        "F4": declared_interaction_stable if has_interaction_contract else "na",
        "F5": "missing" if not deck_info.get("exists") else "partial" if traces["static"].get("low_text_pages") or has_placeholder_pages else "observed",
    }

    rubric_items: List[Dict[str, Any]] = []
    sections_out: Dict[str, Any] = {}
    raw_total = 0.0
    raw_max = 0.0
    adjusted_total = 0.0
    adjusted_max = 0.0
    for section in rubric["sections"]:
        section_points = 0.0
        section_max_counted = 0.0
        item_scores = []
        for item in section["items"]:
            status = status_by_id.get(item["id"], "ambiguous")
            max_points = float(item["max_points"])
            points = point_for_status(status, max_points)
            counted = status != "na"
            if counted:
                section_points += points
                section_max_counted += max_points
                adjusted_total += points
                adjusted_max += max_points
            raw_total += points
            raw_max += max_points
            refs = ["probes/rubric_evidence_map.json"]
            if item["id"].startswith("B"):
                refs.extend(["probes/entry_reveal_trace.json", "probes/process_trace.json", "probes/continuous_trace.json"])
            if item["id"].startswith("C"):
                refs.append("probes/interaction_trace.json")
            if item["id"].startswith("F"):
                refs.extend(["probes/navigation.json", "probes/console_errors.json"])
            rubric_items.append(
                {
                    "rubric_id": item["id"],
                    "section_id": section["id"],
                    "section": section["name"],
                    "status": status,
                    "points": points,
                    "max_points": max_points,
                    "counted": counted,
                    "evidence_refs": refs,
                    "notes": item.get("name", ""),
                }
            )
            item_scores.append({"id": item["id"], "status": status, "points": points, "max_points": max_points, "counted": counted})
        sections_out[section["id"]] = {
            "name": section["name"],
            "points": round(section_points, 2),
            "max_points": section["max_points"],
            "counted_max_points": round(section_max_counted, 2),
            "item_scores": item_scores,
        }

    static_points = sections_out["D"]["points"]
    static_score_0_to_5 = round((static_points / max(1, sections_out["D"]["counted_max_points"])) * 5, 2)
    cap = static_cap_for(static_score_0_to_5, rubric)
    adjusted_100 = round((adjusted_total / max(1, adjusted_max)) * 100, 2)
    final_after_cap = min(adjusted_100, cap) if cap is not None else adjusted_100
    score = {
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "temperature": 0,
        "judge_model": "local deterministic rules",
        "scoring_method": "playwright_trace_deterministic_heuristic_v0",
        "general_score_raw": round(raw_total, 2),
        "raw_max_points": raw_max,
        "adjusted_score_100": adjusted_100,
        "adjusted_max_points": adjusted_max,
        "static_layout_score_0_to_5": static_score_0_to_5,
        "static_cap": cap,
        "general_score_after_cap": round(final_after_cap, 2),
        "sections": sections_out,
        "rubric_mismatch_notes": [
            "This is the fallback deterministic heuristic score. Published trial results should use an LLM evidence judge unless --skip-llm-judge is set."
        ],
    }
    return {"case_id": case["metadata"]["case_id"], "model": model_key, "items": rubric_items}, score


def make_special_score(case: Dict[str, Any], model_key: str, traces: Dict[str, Any], checklist_map: Dict[str, Any]) -> Dict[str, Any]:
    if not case.get("special_rubric_md"):
        return {
            "case_id": case["metadata"]["case_id"],
            "model": model_key,
            "judge_model": "not configured",
            "scoring_method": "special_rubric_not_configured",
            "special_score_raw": 0,
            "max_score": 0,
            "checks": [],
            "human_review_required": False,
        }
    text = " | ".join(
        page.get("final_visible_text", "")
        for page in traces["entry"].get("pages", {}).values()
    )
    bundle_note = process_tls_bundle_note(traces.get("process", {}), 3)

    def score_check(check_id: str) -> Tuple[int, str, List[str], Optional[int]]:
        if check_id == "TLS-S1":
            if text_has_any(text, ["TLS 1.3"]) and not text_has_any(text, ["TLS 1.2", "RSA 密钥交换", "2-RTT"]):
                return 2, "visible text references TLS 1.3 without obvious TLS 1.2/RSA confusion", ["probes/entry_reveal_trace.json"], None
            if text_has_any(text, ["TLS"]):
                return 1, "TLS appears, but simplified text is insufficient to rule out version confusion", ["probes/entry_reveal_trace.json"], None
            return 0, "TLS handshake not visible", ["probes/entry_reveal_trace.json"], None
        if check_id == "TLS-S2":
            status = checklist_status(checklist_map, "P3-AN1")
            score = 2 if status == "observed" else 1 if status in {"partial", "weak"} else 0
            hard_cap = 1 if bundle_note else None
            reason = f"P3 process status={status}"
            if bundle_note:
                reason += "; " + bundle_note
            return min(score, hard_cap) if hard_cap is not None else score, reason, ["probes/process_trace.json"], hard_cap
        if check_id == "TLS-S3":
            if text_has_any(text, ["加密", "明文", "已加密", "未加密"]):
                score = 2 if checklist_status(checklist_map, "P3-AN1") == "observed" else 1
                hard_cap = 1 if bundle_note else None
                reason = "encryption-state language is visible"
                if bundle_note:
                    reason += "; bundled messages make per-message encryption state ambiguous"
                return min(score, hard_cap) if hard_cap is not None else score, reason, ["probes/process_trace.json"], hard_cap
            return 0, "encryption-state language not visible", ["probes/process_trace.json"], None
        if check_id == "TLS-S4":
            status = checklist_status(checklist_map, "P4-IN1")
            return (2 if status == "observed" else 1 if status in {"partial", "weak"} else 0), f"P4 interaction status={status}", ["probes/interaction_trace.json"], None
        if check_id == "TLS-S5":
            p4_content = checklist_status(checklist_map, "P4-C1")
            p4_animation = checklist_status(checklist_map, "P4-AN1")
            if p4_content == "observed" and p4_animation in {"observed", "partial", "weak"}:
                return 2, f"P4 security-property summary is present; P4-C1={p4_content}, P4-AN1={p4_animation}", ["probes/checklist_evidence_map.json"], None
            if p4_content in {"observed", "partial", "weak"} or p4_animation in {"observed", "partial", "weak"}:
                return 1, f"some P4 security-property evidence exists; P4-C1={p4_content}, P4-AN1={p4_animation}", ["probes/checklist_evidence_map.json"], None
            return 0, f"P4 security-property summary missing; P4-C1={p4_content}, P4-AN1={p4_animation}", ["probes/checklist_evidence_map.json"], None
        return 0, "unknown check", [], None

    checks = []
    for check_id in ["TLS-S1", "TLS-S2", "TLS-S3", "TLS-S4", "TLS-S5"]:
        score, reason, refs, hard_cap = score_check(check_id)
        row = {"id": check_id, "score": score, "max_score": 2, "reason": reason, "evidence_refs": refs}
        if hard_cap is not None:
            row["hard_cap"] = hard_cap
        checks.append(row)
    return {
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "judge_model": "local deterministic rules",
        "scoring_method": "deterministic_heuristic_v0",
        "special_score_raw": sum(c["score"] for c in checks),
        "max_score": 10,
        "checks": checks,
        "human_review_required": True,
    }


def compact_json(data: Any, limit: int = 14000) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if len(text) <= limit:
        return text
    return text[:limit] + "\n...<truncated>..."


def screenshot_ref(path: Path, label: str, images: List[Tuple[str, Path]]) -> str:
    if path.exists():
        images.append((label, path))
        return str(path.relative_to(path.parents[0])) if False else path.name
    return ""


def judge_images(out_dir: Path) -> List[Tuple[str, Path]]:
    shots = out_dir / "screenshots"
    thumb_dir = out_dir / "judge_images"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    def add_thumb(images: List[Tuple[str, Path]], label: str, path: Path) -> None:
        if not path.exists():
            return
        dst = thumb_dir / (path.stem + ".jpg")
        if not dst.exists() or dst.stat().st_mtime < path.stat().st_mtime:
            from PIL import Image

            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((640, 360))
                im.save(dst, "JPEG", quality=78, optimize=True)
        images.append((label, dst))

    images: List[Tuple[str, Path]] = []
    final_pages = sorted(
        int(match.group(1))
        for path in shots.glob("page_*_entry_4_4p0s.png")
        if (match := re.match(r"page_(\d+)_entry_4_4p0s\.png$", path.name))
    )
    for page_no in final_pages:
        path = shots / f"page_{page_no}_entry_4_4p0s.png"
        add_thumb(images, f"P{page_no} final view", path)
    process_indices = [0, 2, 4]
    process_trace_path = out_dir / "probes" / "process_trace.json"
    if process_trace_path.exists():
        try:
            process_pages = read_json(process_trace_path).get("pages", {}) or {}
            process_page_no = next(iter(process_pages), "")
            process_page = process_pages.get(process_page_no, {})
            frame_count = len(process_page.get("frames", []) or [])
            if frame_count > 0:
                process_indices = sorted({0, min(2, frame_count - 1), frame_count // 2, frame_count - 1})
        except Exception:
            process_indices = [0, 2, 4]
    for idx in process_indices:
        process_pages = read_json(process_trace_path).get("pages", {}) if process_trace_path.exists() else {}
        process_page_no = next(iter(process_pages), "")
        if process_page_no:
            path = shots / f"page_{process_page_no}_process_{idx}.png"
            add_thumb(images, f"P{process_page_no} process frame {idx}", path)
    for name in ("ep1_click_before.png", "ep1_click_after.png"):
        path = shots / name
        interaction_trace_path = out_dir / "probes" / "interaction_trace.json"
        interaction_pages = read_json(interaction_trace_path).get("pages", {}) if interaction_trace_path.exists() else {}
        interaction_page_no = next(iter(interaction_pages), "")
        add_thumb(images, f"P{interaction_page_no or '?'} interaction {name}", path)
    return images


def judge_images_for_scope(out_dir: Path, scope: str) -> List[Tuple[str, Path]]:
    images = judge_images(out_dir)
    scope = str(scope)
    if scope == "delivery":
        return [(label, path) for label, path in images if "final view" in label]
    if scope.startswith("P"):
        selected = [(label, path) for label, path in images if label.startswith(f"{scope} ")]
        if scope == "P3":
            selected.extend((label, path) for label, path in images if label.startswith("P3 process"))
        if scope == "P4":
            selected.extend((label, path) for label, path in images if label.startswith("P4 interaction"))
        return selected or images
    return images


def judge_images_for_rubric_section(out_dir: Path, section_id: str) -> List[Tuple[str, Path]]:
    images = judge_images(out_dir)
    if section_id == "B":
        return [(label, path) for label, path in images if "final view" in label or "process" in label]
    if section_id == "C":
        return [(label, path) for label, path in images if "interaction" in label or "P3 process" in label or "final view" in label]
    return [(label, path) for label, path in images if "final view" in label] or images


def judge_cache_name(backend: str, model: str, mode: str) -> str:
    if backend == "gemini" and model == "gemini-3.5-flash":
        base = "gemini35_flash"
    else:
        base = re.sub(r"[^a-zA-Z0-9]+", "_", f"{backend}_{model}").strip("_").lower() or "judge"
    suffix = "_factorized_judge.json" if mode == "factorized" else "_judge.json"
    return f"{base}{suffix}"


def checklist_definitions_for_prompt(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    defs: List[Dict[str, Any]] = []
    for item in case["checklist"].get("delivery_checks", []):
        defs.append(
            {
                "check_id": item.get("id"),
                "scope": "deck",
                "kind": "delivery/static",
                "strategy_id": item.get("strategy_id") or infer_strategy_id("delivery", "", "", "delivery_checks"),
                "weight": item.get("weight"),
                "requirement": item.get("text"),
                "evidence_needed": item.get("evidence", []),
            }
        )
    for page_group in case["checklist"].get("page_checklists", []):
        for item in page_group.get("items", []):
            defs.append(
                {
                    "check_id": item.get("id"),
                    "scope": f"P{page_group.get('page')}",
                    "page_title": page_group.get("page_title"),
                    "kind": item.get("kind"),
                    "strategy_id": item.get("structured", {}).get("strategy_id") or infer_strategy_id(
                        str(item.get("kind") or ""),
                        str(item.get("structured", {}).get("trigger") or ""),
                        str(item.get("structured", {}).get("scoring_mode") or ""),
                        "page_checklists",
                    ),
                    "weight": item.get("weight"),
                    "severity": item.get("severity"),
                    "source_span": item.get("source_span"),
                    "location": item.get("structured", {}).get("location"),
                    "trigger": item.get("structured", {}).get("trigger"),
                    "expected_observation": item.get("structured", {}).get("expected_observation"),
                    "evidence_needed": item.get("structured", {}).get("evidence_needed", []),
                }
            )
    return defs


def rubric_definitions_for_prompt(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for section in case["rubric"].get("sections", []):
        for item in section.get("items", []):
            out.append(
                {
                    "rubric_id": item.get("id"),
                    "section_id": section.get("id"),
                    "section_name": section.get("name"),
                    "max_points": item.get("max_points"),
                    "name": item.get("name"),
                    "description": item.get("description", item.get("notes", "")),
                }
            )
    return out


def strategy_definitions_for_prompt(case: Dict[str, Any]) -> List[Dict[str, Any]]:
    registry = case.get("strategy_registry", {})
    strategies = registry.get("strategies", {}) if isinstance(registry, dict) else {}
    used: set = set()
    for definition in checklist_definitions_for_prompt(case):
        if definition.get("strategy_id"):
            used.add(definition["strategy_id"])
    for ep in compile_episodes(case["checklist"]):
        if ep.get("strategy_id"):
            used.add(ep["strategy_id"])
    out: List[Dict[str, Any]] = []
    for strategy_id in sorted(used):
        row = strategies.get(strategy_id, {}) if isinstance(strategies, dict) else {}
        out.append(
            {
                "strategy_id": strategy_id,
                "label": row.get("label", ""),
                "playwright_actions": row.get("playwright_actions", []),
                "evidence_bundle": row.get("evidence_bundle", []),
                "deterministic_checks": row.get("deterministic_checks", []),
                "status_mapping": row.get("status_mapping", ""),
            }
        )
    return out


def build_evidence_summary(
    case: Dict[str, Any],
    deck_info: Dict[str, Any],
    traces: Dict[str, Any],
    heuristic_checklist: Dict[str, Any],
    heuristic_rubric: Dict[str, Any],
    heuristic_general: Dict[str, Any],
    heuristic_special: Dict[str, Any],
) -> Dict[str, Any]:
    process_p3 = traces.get("process", {}).get("pages", {}).get("3", {}) or {}
    process_frames = []
    all_process_frames = process_p3.get("frames", []) or []
    frame_indices = sorted({0, min(1, len(all_process_frames) - 1), len(all_process_frames) // 2, len(all_process_frames) - 1}) if all_process_frames else []
    for idx in frame_indices:
        frame = all_process_frames[idx]
        state = frame.get("state", {}) if isinstance(frame, dict) else {}
        process_frames.append(
            {
                "index": idx,
                "label": frame.get("label"),
                "visibleText": str(state.get("visibleText", ""))[:500],
                "buttons": state.get("buttons", [])[:8],
            }
        )
    interaction_p4 = traces.get("interaction", {}).get("pages", {}).get("4", {}) or {}
    interaction_summary = {
        "discovered_count": interaction_p4.get("discovered_count"),
        "target_resolution_trace": interaction_p4.get("target_resolution_trace", {}),
        "candidate_sample": (interaction_p4.get("candidate_sample", []) or [])[:8],
        "episodes": [
            {
                "target": ep.get("target"),
                "strategy_id": ep.get("strategy_id"),
                "action": ep.get("action"),
                "change_kind": ep.get("change_kind"),
                "in_page_responded": ep.get("in_page_responded"),
                "evidence": ep.get("evidence", {}),
                "shots": ep.get("shots", {}),
            }
            for ep in (interaction_p4.get("episodes", []) or [])[:6]
        ],
    }
    continuous_summary = {
        page: {
            "mean_delta": row.get("mean_delta"),
            "max_delta": row.get("max_delta"),
            "sample_count": len(row.get("samples", []) or []),
        }
        for page, row in (traces.get("continuous", {}).get("pages", {}) or {}).items()
    }
    evidence_summary = {
        "deck_info": {k: v for k, v in deck_info.items() if k != "html"},
        "navigation": traces.get("navigation"),
        "console": traces.get("console"),
        "static": traces.get("static"),
        "entry_pages": {
            k: {
                "max_delta": v.get("max_delta"),
                "final_visible_text": str(v.get("final_visible_text", ""))[:1000],
            }
            for k, v in (traces.get("entry", {}).get("pages", {}) or {}).items()
        },
        "continuous": continuous_summary,
        "process_page_3": {
            "target_resolution_trace": process_p3.get("target_resolution_trace", {}),
            "max_delta": process_p3.get("max_delta"),
            "unique_text_snapshots": process_p3.get("unique_text_snapshots"),
            "unique_state_count": process_p3.get("unique_state_count"),
            "accepted_manual_step_count": process_p3.get("accepted_manual_step_count"),
            "max_manual_clicks": process_p3.get("max_manual_clicks"),
            "controls": (process_p3.get("controls", []) or [])[:12],
            "actions": (process_p3.get("actions", []) or [])[:12],
            "replay_declared": process_p3.get("replay_declared"),
            "replay_actions": process_p3.get("replay_actions", []),
            "frames": process_frames,
        },
        "interaction_page_4": interaction_summary,
        "strategy_registry_excerpt": {
            "version": case.get("strategy_registry", {}).get("registry_version", ""),
            "principle": case.get("strategy_registry", {}).get("principle", ""),
        },
        "heuristic_checklist_items": [
            {
                "check_id": item.get("check_id"),
                "status": item.get("status"),
                "notes": item.get("notes"),
                "source_span": item.get("source_span"),
            }
            for item in heuristic_checklist.get("items", [])
        ],
        "heuristic_rubric_items": [
            {
                "rubric_id": item.get("rubric_id"),
                "status": item.get("status"),
                "notes": item.get("notes"),
            }
            for item in heuristic_rubric.get("items", [])
        ],
        "heuristic_general": {
            "general_score_after_cap": heuristic_general.get("general_score_after_cap"),
            "sections": heuristic_general.get("sections"),
        },
        "heuristic_special": heuristic_special,
    }
    return evidence_summary


def checklist_definitions_for_scope(case: Dict[str, Any], scope: str) -> List[Dict[str, Any]]:
    wanted = "deck" if scope == "delivery" else scope
    return [definition for definition in checklist_definitions_for_prompt(case) if definition.get("scope") == wanted]


def rubric_definitions_for_section(case: Dict[str, Any], section_id: str) -> List[Dict[str, Any]]:
    return [definition for definition in rubric_definitions_for_prompt(case) if definition.get("section_id") == section_id]


def checklist_context_for_rubric_section(case: Dict[str, Any], section_id: str) -> List[Dict[str, Any]]:
    definitions = checklist_definitions_for_prompt(case)
    if section_id == "A":
        return definitions
    if section_id == "B":
        return [
            row for row in definitions
            if any(token in str(row.get("kind", "")) for token in ("animation", "process", "continuous"))
            or any(token in str(row.get("strategy_id", "")) for token in ("animation", "process", "continuous"))
        ]
    if section_id == "C":
        return [
            row for row in definitions
            if "interaction" in str(row.get("kind", "")) or "interaction" in str(row.get("strategy_id", ""))
        ]
    return []


def filter_rows_by_ids(rows: Iterable[Dict[str, Any]], key: str, ids: Iterable[str]) -> List[Dict[str, Any]]:
    wanted = {str(x) for x in ids}
    return [row for row in rows if str(row.get(key)) in wanted]


def evidence_for_checklist_scope(base: Dict[str, Any], scope: str, check_ids: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "deck_info": base.get("deck_info"),
        "navigation": base.get("navigation"),
        "console": base.get("console"),
        "static": base.get("static"),
        "strategy_registry_excerpt": base.get("strategy_registry_excerpt"),
        "heuristic_checklist_items": filter_rows_by_ids(base.get("heuristic_checklist_items", []), "check_id", check_ids),
    }
    if scope == "delivery":
        return out
    page = scope.replace("P", "")
    out["entry_pages"] = {page: (base.get("entry_pages") or {}).get(page, {})}
    out["continuous"] = {page: (base.get("continuous") or {}).get(page, {})}
    if scope == "P3":
        out["process_page_3"] = base.get("process_page_3")
    if scope == "P4":
        out["interaction_page_4"] = base.get("interaction_page_4")
    return out


def evidence_for_rubric_section(base: Dict[str, Any], section_id: str, rubric_ids: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "deck_info": base.get("deck_info"),
        "navigation": base.get("navigation"),
        "console": base.get("console"),
        "static": base.get("static"),
        "entry_pages": base.get("entry_pages"),
        "strategy_registry_excerpt": base.get("strategy_registry_excerpt"),
        "heuristic_rubric_items": filter_rows_by_ids(base.get("heuristic_rubric_items", []), "rubric_id", rubric_ids),
        "heuristic_general_sections": {
            section_id: (base.get("heuristic_general", {}).get("sections", {}) or {}).get(section_id, {})
        },
    }
    if section_id in {"B", "C"}:
        out["continuous"] = base.get("continuous")
        out["process_page_3"] = base.get("process_page_3")
    if section_id == "C":
        out["interaction_page_4"] = base.get("interaction_page_4")
    if section_id == "F":
        out["navigation"] = base.get("navigation")
        out["console"] = base.get("console")
    return out


def evidence_for_special(base: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "deck_info": base.get("deck_info"),
        "entry_pages": base.get("entry_pages"),
        "process_page_3": base.get("process_page_3"),
        "interaction_page_4": base.get("interaction_page_4"),
        "heuristic_special": base.get("heuristic_special"),
        "strategy_registry_excerpt": base.get("strategy_registry_excerpt"),
    }


def status_schema_text() -> str:
    return """
状态枚举只能使用：
- observed: 明确满足
- partial: 部分满足或证据较弱但方向对
- weak: 很弱、基本碰到但不可依赖
- missing: 未满足
- ambiguous: 证据不足，不能判断
- probe_failed: 采证失败
- na: 不适用
""".strip()


def build_llm_judge_prompt(
    case: Dict[str, Any],
    model_key: str,
    deck_info: Dict[str, Any],
    traces: Dict[str, Any],
    heuristic_checklist: Dict[str, Any],
    heuristic_rubric: Dict[str, Any],
    heuristic_general: Dict[str, Any],
    heuristic_special: Dict[str, Any],
) -> str:
    evidence_summary = build_evidence_summary(
        case,
        deck_info,
        traces,
        heuristic_checklist,
        heuristic_rubric,
        heuristic_general,
        heuristic_special,
    )
    return f"""
你是 Dynamic PPT Benchmark 的严格评测员。请只根据下列 query、checklist/rubric 定义、自动采证摘要和附件截图打分；不要因为模型看起来努力就补分。

评测对象：{model_key}

原始 query：
{case["query"]}

Checklist 定义（query-specific / page-specific contract，每页/交付要求）：
{compact_json(checklist_definitions_for_prompt(case), 8000)}

Checklist 策略口径：
每个 checklist item 都有 strategy_id。strategy_id 定义了 Playwright 应如何定位目标、如何触发、采哪些证据、judge 只能引用哪些观察。若 target_resolution_trace 显示低置信或 fallback，不能把视觉上“像有交互/动画”直接判满。
{compact_json(strategy_definitions_for_prompt(case), 8000)}

General Rubric 定义（benchmark-wide / general scoring ruler，不是每页 rubric，也不是 case/domain special rubric）：
- A 是 checklist-derived contract aggregate：只聚合 query/checklist 明确声明的交付与逐页契约完成度。
- B/C/D/E/F 是 benchmark-wide 通用质量维度，应用到当前 deck 的整册分：B 动态时序、C 已声明页内交互、D 静态版式、E 信息设计、F 稳定性。
- Page-specific / query-specific 的对象、位置、触发、预期反馈只来自 checklist；不要为某一页临时发明新的 rubric 项。
- Domain/case-specific 专业正确性只来自 Special rubric；不要把 TLS 专项要求扩写进 General rubric。
- C 只评 checklist 声明的页内交互 episode。若 target_resolution_trace 没有找到有效目标，或点击后没有语义反馈，C2-C5 不能判满；C6 也不能仅因“不崩溃”判满。
- B 可以参考所有声明动画 hook 和整体动态观感，但缺少 query 未声明的动画不能当作 contract miss。
{compact_json(rubric_definitions_for_prompt(case), 8000)}

Special TLS rubric（case/domain-specific expert checks，单独报告）：
{case["special_rubric_md"]}

自动采证摘要（heuristic 只是参考，不是最终答案；如果截图和摘要冲突，以截图/采证事实为准）：
{compact_json(evidence_summary, 14000)}

{status_schema_text()}

请返回严格 JSON，不要 markdown。schema:
{{
  "judge_model": "实际 judge model 名称",
  "scoring_method": "llm_evidence_judge_v1",
  "summary": "一句话总体判断",
  "checklist_items": [
    {{"check_id": "D1", "status": "observed|partial|weak|missing|ambiguous|probe_failed|na", "reason": "简短中文理由", "evidence_refs": ["截图或 probe 文件名"]}}
  ],
  "rubric_items": [
    {{"rubric_id": "A1", "status": "observed|partial|weak|missing|ambiguous|probe_failed|na", "reason": "简短中文理由", "evidence_refs": ["截图或 probe 文件名"]}}
  ],
  "special_checks": [
    {{"id": "TLS-S1", "score": 0, "max_score": 2, "reason": "简短中文理由", "evidence_refs": ["截图或 probe 文件名"]}}
  ]
}}

必须覆盖所有 checklist check_id、所有 rubric_id，以及 TLS-S1..TLS-S5。Special score 每项只能是 0、1、2。
""".strip()


def build_checklist_judge_prompt(
    case: Dict[str, Any],
    model_key: str,
    scope: str,
    evidence_summary: Dict[str, Any],
) -> Tuple[str, List[str]]:
    definitions = checklist_definitions_for_scope(case, scope)
    check_ids = [str(row.get("check_id")) for row in definitions if row.get("check_id")]
    scoped_evidence = evidence_for_checklist_scope(evidence_summary, scope, check_ids)
    return f"""
你是 Dynamic PPT Benchmark 的 checklist 评测员。本轮只评 checklist，不评 rubric，不评 TLS 专项分。

评测对象：{model_key}
评测 scope：{scope}

原始 query：
{case["query"]}

本轮 checklist 定义（query-specific / page-specific，只覆盖这些 check_id）：
{compact_json(definitions, 7000)}

Checklist 策略口径：
- strategy_id 规定了 Playwright 如何定位目标、触发行为、采集证据和 status 映射。
- 对交互/手动流程，必须看 target_resolution_trace、真实触发后的文本/像素/截图变化；低置信 fallback 不能满分。
- 对动画，单张终态截图不够，必须结合 entry/process/continuous trace。
{compact_json(strategy_definitions_for_prompt(case), 7000)}

自动采证摘要：
{compact_json(scoped_evidence, 10000)}

{status_schema_text()}

请返回严格 JSON，不要 markdown。schema:
{{
  "judge_model": "实际 judge model 名称",
  "scoring_method": "factorized_checklist_page_v1",
  "scope": "{scope}",
  "checklist_items": [
    {{"check_id": "D1", "status": "observed|partial|weak|missing|ambiguous|probe_failed|na", "reason": "简短中文理由", "evidence_refs": ["截图或 probe 文件名"]}}
  ]
}}

必须且只需要覆盖这些 check_id：{", ".join(check_ids)}
""".strip(), check_ids


def build_rubric_section_judge_prompt(
    case: Dict[str, Any],
    model_key: str,
    section_id: str,
    evidence_summary: Dict[str, Any],
) -> Tuple[str, List[str]]:
    definitions = rubric_definitions_for_section(case, section_id)
    rubric_ids = [str(row.get("rubric_id")) for row in definitions if row.get("rubric_id")]
    scoped_evidence = evidence_for_rubric_section(evidence_summary, section_id, rubric_ids)
    checklist_context = checklist_context_for_rubric_section(case, section_id)
    return f"""
你是 Dynamic PPT Benchmark 的 General Rubric 评测员。本轮只评 General Rubric 的 {section_id} 维，不输出 checklist status，也不输出 TLS special score。

评测对象：{model_key}
Rubric 维度：{section_id}

原始 query：
{case["query"]}

General Rubric 本维定义（benchmark-wide/general，不随模型输出改变）：
{compact_json(definitions, 7000)}

必要的 query/checklist 声明上下文（只用于知道 deck 声明了哪些契约；不要引用 checklist judge 结果）：
{compact_json(checklist_context, 8000)}

评测原则：
- General rubric 是 benchmark-wide 尺子：A 契约聚合、B 动态时序、C 已声明页内交互、D 静态版式、E 信息设计、F 稳定性。
- 不要为某一页发明新的 rubric item；只给本维给出的 rubric_id 判 status。
- C 只评 query/checklist 已声明的页内交互。没有有效目标或点击后无语义反馈，C2-C5 不能满分。
- TLS 专业正确性不要在 General 里扩写，交给 Special TLS。
- 本轮不能使用 checklist judge 的结论；只能使用 query、定义、截图和 Playwright 证据。

自动采证摘要：
{compact_json(scoped_evidence, 11000)}

{status_schema_text()}

请返回严格 JSON，不要 markdown。schema:
{{
  "judge_model": "实际 judge model 名称",
  "scoring_method": "factorized_rubric_section_v1",
  "section_id": "{section_id}",
  "rubric_items": [
    {{"rubric_id": "A1", "status": "observed|partial|weak|missing|ambiguous|probe_failed|na", "reason": "简短中文理由", "evidence_refs": ["截图或 probe 文件名"]}}
  ]
}}

必须且只需要覆盖这些 rubric_id：{", ".join(rubric_ids)}
""".strip(), rubric_ids


def build_special_judge_prompt(
    case: Dict[str, Any],
    model_key: str,
    evidence_summary: Dict[str, Any],
) -> str:
    return f"""
你是 TLS 1.3 教学页的 case/domain-specific 专项评测员。本轮只评 Special TLS，不输出 checklist status，也不输出 General rubric。

评测对象：{model_key}

原始 query：
{case["query"]}

Special TLS rubric（每项 0/1/2 分）：
{case["special_rubric_md"]}

自动采证摘要：
{compact_json(evidence_for_special(evidence_summary), 11000)}

评分原则：
- 只检查 TLS-S1..TLS-S5，专业正确性和 TLS 流程语义放在这里。
- 如果 Playwright 证据显示 P3 流程只有打包出现、不是逐步 manual-step，则 TLS-S2/TLS-S3 不应满分。
- 如果 P4 交互没有真实定位或触发反馈，则 TLS-S4 不应满分。
- 不要因为视觉风格好就补专业分。

请返回严格 JSON，不要 markdown。schema:
{{
  "judge_model": "实际 judge model 名称",
  "scoring_method": "factorized_special_tls_v1",
  "special_checks": [
    {{"id": "TLS-S1", "score": 0, "max_score": 2, "reason": "简短中文理由", "evidence_refs": ["截图或 probe 文件名"]}}
  ]
}}

必须覆盖 TLS-S1, TLS-S2, TLS-S3, TLS-S4, TLS-S5。score 每项只能是 0、1、2。
""".strip()


def merge_usage(total: Dict[str, int], usage: Dict[str, Any]) -> Dict[str, int]:
    for key, value in (usage or {}).items():
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value
    return total


def calibrated_method_for_raw(raw_method: str) -> str:
    return "factorized_llm_evidence_calibrated_v1" if "factorized" in str(raw_method) else "llm_evidence_calibrated_v2"


def apply_llm_judgement(
    case: Dict[str, Any],
    model_key: str,
    heuristic_checklist: Dict[str, Any],
    heuristic_rubric: Dict[str, Any],
    heuristic_special: Dict[str, Any],
    judgement: Dict[str, Any],
    judge_model: str,
    calibrated_method: str = "llm_evidence_calibrated_v2",
    raw_method: str = "llm_evidence_judge_v1",
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    checklist_by_id = {
        str(row.get("check_id")): row
        for row in judgement.get("checklist_items", [])
        if isinstance(row, dict) and row.get("check_id")
    }
    rubric_by_id = {
        str(row.get("rubric_id")): row
        for row in judgement.get("rubric_items", [])
        if isinstance(row, dict) and row.get("rubric_id")
    }
    special_rows = judgement.get("special_checks", [])
    if not special_rows and isinstance(judgement.get("checks"), list):
        special_rows = judgement.get("checks", [])
    special_by_id = {
        str(row.get("id")): row
        for row in special_rows
        if isinstance(row, dict) and row.get("id")
    }

    checklist_items: List[Dict[str, Any]] = []
    for item in heuristic_checklist.get("items", []):
        merged = dict(item)
        judged = checklist_by_id.get(str(item.get("check_id")), {})
        status = str(judged.get("status") or item.get("status") or "ambiguous")
        if status not in JUDGE_STATUSES:
            status = "ambiguous"
        status, calibration_note = calibrate_status(
            status,
            str(item.get("status") or "ambiguous"),
            strict=str(item.get("kind") or "") in STRICT_CHECK_KINDS,
        )
        merged["heuristic_status"] = item.get("status")
        merged["llm_status"] = judged.get("status", "")
        merged["gemini_status"] = judged.get("status", "")
        merged["status"] = status
        merged["judge_reason"] = judged.get("reason", "")
        if calibration_note:
            merged["calibration_note"] = calibration_note
        if judged.get("evidence_refs"):
            merged["judge_evidence_refs"] = judged.get("evidence_refs")
        checklist_items.append(merged)
    checklist_map = {
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "scoring_method": calibrated_method,
        "judge_model": judge_model,
        "items": checklist_items,
    }

    rubric_items: List[Dict[str, Any]] = []
    section_scores: Dict[str, Any] = {}
    adjusted_total = 0.0
    adjusted_max = 0.0
    raw_total = 0.0
    raw_max = 0.0
    heuristic_rubric_by_id = {item.get("rubric_id"): item for item in heuristic_rubric.get("items", [])}
    for section in case["rubric"]["sections"]:
        item_scores = []
        section_points = 0.0
        section_max_counted = 0.0
        for definition in section.get("items", []):
            rid = definition["id"]
            judged = rubric_by_id.get(rid, {})
            heuristic_item = heuristic_rubric_by_id.get(rid, {})
            status = str(judged.get("status") or heuristic_item.get("status") or "ambiguous")
            if status not in JUDGE_STATUSES:
                status = "ambiguous"
            status, calibration_note = calibrate_status(
                status,
                str(heuristic_item.get("status") or "ambiguous"),
                strict=rid in STRICT_RUBRIC_IDS or section["id"] in {"B", "C"},
            )
            max_points = float(definition.get("max_points", 0))
            points = point_for_status(status, max_points)
            counted = status != "na"
            if counted:
                section_points += points
                section_max_counted += max_points
                adjusted_total += points
                adjusted_max += max_points
            raw_total += points
            raw_max += max_points
            row = {
                "rubric_id": rid,
                "section_id": section["id"],
                "section": section["name"],
                "status": status,
                "heuristic_status": heuristic_item.get("status"),
                "llm_status": judged.get("status", ""),
                "gemini_status": judged.get("status", ""),
                "points": points,
                "max_points": max_points,
                "counted": counted,
                "evidence_refs": judged.get("evidence_refs") or heuristic_item.get("evidence_refs", []),
                "notes": definition.get("name", ""),
                "judge_reason": judged.get("reason", ""),
                "calibration_note": calibration_note,
            }
            rubric_items.append(row)
            item_scores.append(
                {
                    "id": rid,
                    "status": status,
                    "llm_status": judged.get("status", ""),
                    "gemini_status": judged.get("status", ""),
                    "heuristic_status": heuristic_item.get("status"),
                    "points": points,
                    "max_points": max_points,
                    "counted": counted,
                    "judge_reason": judged.get("reason", ""),
                    "calibration_note": calibration_note,
                }
            )
        section_scores[section["id"]] = {
            "name": section["name"],
            "points": round(section_points, 2),
            "max_points": section["max_points"],
            "counted_max_points": round(section_max_counted, 2),
            "item_scores": item_scores,
        }

    static_points = section_scores["D"]["points"]
    static_score_0_to_5 = round((static_points / max(1, section_scores["D"]["counted_max_points"])) * 5, 2)
    cap = static_cap_for(static_score_0_to_5, case["rubric"])
    adjusted_100 = round((adjusted_total / max(1, adjusted_max)) * 100, 2)
    final_after_cap = min(adjusted_100, cap) if cap is not None else adjusted_100
    rubric_map = {
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "scoring_method": calibrated_method,
        "judge_model": judge_model,
        "items": rubric_items,
    }
    general_score = {
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "temperature": 0,
        "scoring_method": calibrated_method,
        "judge_model": judge_model,
        "judge_summary": judgement.get("summary", ""),
        "general_score_raw": round(raw_total, 2),
        "raw_max_points": raw_max,
        "adjusted_score_100": adjusted_100,
        "adjusted_max_points": adjusted_max,
        "static_layout_score_0_to_5": static_score_0_to_5,
        "static_cap": cap,
        "general_score_after_cap": round(final_after_cap, 2),
        "sections": section_scores,
        "calibration": {
            "rule": "LLM visual judgement is capped by hard evidence for delivery, dynamic, interaction, navigation/runtime, and explicitly declared anchors.",
            "raw_llm_scoring_method": raw_method,
        },
    }

    checks = []
    heuristic_special_by_id = {row.get("id"): row for row in heuristic_special.get("checks", [])}
    for check_id in ["TLS-S1", "TLS-S2", "TLS-S3", "TLS-S4", "TLS-S5"]:
        judged = special_by_id.get(check_id, {})
        try:
            score = int(judged.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        score = max(0, min(2, score))
        heuristic_row = heuristic_special_by_id.get(check_id, {})
        heuristic_score = int(heuristic_row.get("score", 0))
        calibrated_score = max(0, min(score, min(2, heuristic_score + 1)))
        hard_cap = heuristic_row.get("hard_cap")
        if hard_cap is not None:
            try:
                calibrated_score = min(calibrated_score, int(hard_cap))
            except (TypeError, ValueError):
                pass
        calibration_note = ""
        if calibrated_score != score:
            calibration_note = f"LLM={score}, evidence={heuristic_score}; capped by special calibration"
            if hard_cap is not None:
                calibration_note += f"; hard_cap={hard_cap}"
        checks.append(
            {
                "id": check_id,
                "score": calibrated_score,
                "max_score": 2,
                "reason": judged.get("reason", "LLM judge did not return a reason"),
                "evidence_refs": judged.get("evidence_refs", []),
                "llm_score": score,
                "gemini_score": score,
                "heuristic_score": heuristic_score,
                "calibration_note": calibration_note,
            }
        )
    special_score = {
        "case_id": case["metadata"]["case_id"],
        "model": model_key,
        "scoring_method": calibrated_method,
        "judge_model": judge_model,
        "special_score_raw": sum(c["score"] for c in checks),
        "max_score": 10,
        "checks": checks,
        "human_review_required": True,
    }
    return checklist_map, rubric_map, general_score, special_score


def run_llm_judge(
    case: Dict[str, Any],
    model_key: str,
    deck_info: Dict[str, Any],
    traces: Dict[str, Any],
    heuristic_checklist: Dict[str, Any],
    heuristic_rubric: Dict[str, Any],
    heuristic_general: Dict[str, Any],
    heuristic_special: Dict[str, Any],
    out_dir: Path,
    judge_backend: str,
    judge_model: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    prompt = build_llm_judge_prompt(
        case,
        model_key,
        deck_info,
        traces,
        heuristic_checklist,
        heuristic_rubric,
        heuristic_general,
        heuristic_special,
    )
    client = TokenHubClient(backend=judge_backend, model=judge_model)
    result = client.judge(prompt, judge_images(out_dir), max_retries=3)
    judgement = result["verdict"]
    checklist_map, rubric_map, general_score, special_score = apply_llm_judgement(
        case,
        model_key,
        heuristic_checklist,
        heuristic_rubric,
        heuristic_special,
        judgement,
        judge_model,
    )
    raw = {
        "ok": result.get("ok", False),
        "backend": judge_backend,
        "model": judge_model,
        "scoring_method": judgement.get("scoring_method", "llm_evidence_judge_v1"),
        "usage": result.get("usage", {}),
        "raw_text": result.get("raw_text", ""),
        "verdict": judgement,
    }
    return checklist_map, rubric_map, general_score, special_score, raw


def run_factorized_llm_judge(
    case: Dict[str, Any],
    model_key: str,
    deck_info: Dict[str, Any],
    traces: Dict[str, Any],
    heuristic_checklist: Dict[str, Any],
    heuristic_rubric: Dict[str, Any],
    heuristic_general: Dict[str, Any],
    heuristic_special: Dict[str, Any],
    out_dir: Path,
    judge_backend: str,
    judge_model: str,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    evidence_summary = build_evidence_summary(
        case,
        deck_info,
        traces,
        heuristic_checklist,
        heuristic_rubric,
        heuristic_general,
        heuristic_special,
    )
    client = TokenHubClient(backend=judge_backend, model=judge_model)
    factorized_dir = out_dir / "judge" / "factorized"
    factorized_dir.mkdir(parents=True, exist_ok=True)
    total_usage: Dict[str, int] = {}
    calls: List[Dict[str, Any]] = []
    checklist_items: List[Dict[str, Any]] = []
    rubric_items: List[Dict[str, Any]] = []

    def record_call(name: str, result: Dict[str, Any], expected_ids: List[str], returned_key: str, id_key: str) -> Dict[str, Any]:
        verdict = result.get("verdict", {}) or {}
        returned = verdict.get(returned_key, []) if isinstance(verdict, dict) else []
        if not returned and returned_key == "special_checks" and isinstance(verdict, dict):
            returned = verdict.get("checks", [])
        returned_ids = [str(row.get(id_key)) for row in returned if isinstance(row, dict) and row.get(id_key)]
        raw = {
            "ok": result.get("ok", False),
            "backend": judge_backend,
            "model": judge_model,
            "usage": result.get("usage", {}),
            "raw_text": result.get("raw_text", ""),
            "verdict": verdict,
            "expected_ids": expected_ids,
            "returned_ids": returned_ids,
            "missing_returned_ids": sorted(set(expected_ids) - set(returned_ids)),
        }
        write_json(factorized_dir / f"{name}.json", raw)
        merge_usage(total_usage, result.get("usage", {}))
        calls.append(
            {
                "name": name,
                "expected_count": len(expected_ids),
                "returned_count": len(returned_ids),
                "missing_returned_ids": raw["missing_returned_ids"],
                "raw_file": f"judge/factorized/{name}.json",
            }
        )
        return verdict

    checklist_scopes = ["delivery"] + [f"P{page_no}" for page_no in range(1, int(case["metadata"].get("page_count", 1)) + 1)]
    for scope in checklist_scopes:
        prompt, expected_ids = build_checklist_judge_prompt(case, model_key, scope, evidence_summary)
        result = client.judge(prompt, judge_images_for_scope(out_dir, scope), max_retries=3)
        verdict = record_call(f"checklist_{scope.lower()}", result, expected_ids, "checklist_items", "check_id")
        checklist_items.extend(row for row in (verdict.get("checklist_items", []) or []) if isinstance(row, dict))

    section_ids = [str(section.get("id")) for section in case["rubric"].get("sections", []) if section.get("id")]
    for section_id in section_ids:
        prompt, expected_ids = build_rubric_section_judge_prompt(case, model_key, section_id, evidence_summary)
        result = client.judge(prompt, judge_images_for_rubric_section(out_dir, section_id), max_retries=3)
        verdict = record_call(f"rubric_{section_id.lower()}", result, expected_ids, "rubric_items", "rubric_id")
        rubric_items.extend(row for row in (verdict.get("rubric_items", []) or []) if isinstance(row, dict))

    special_checks: List[Dict[str, Any]] = []
    special_scopes: List[str] = []
    if case.get("special_rubric_md"):
        special_prompt = build_special_judge_prompt(case, model_key, evidence_summary)
        special_ids = ["TLS-S1", "TLS-S2", "TLS-S3", "TLS-S4", "TLS-S5"]
        special_result = client.judge(special_prompt, judge_images(out_dir), max_retries=3)
        special_verdict = record_call("special", special_result, special_ids, "special_checks", "id")
        special_raw_rows = special_verdict.get("special_checks", []) or special_verdict.get("checks", []) or []
        special_checks = [row for row in special_raw_rows if isinstance(row, dict)]
        special_scopes = ["case/domain"]

    raw_method = "factorized_llm_evidence_judge_v1"
    judgement = {
        "judge_model": judge_model,
        "scoring_method": raw_method,
        "summary": "Factorized judge: checklist by delivery/page, General rubric by A-F section, Special TLS separately.",
        "checklist_items": checklist_items,
        "rubric_items": rubric_items,
        "special_checks": special_checks,
        "factorized": {
            "checklist_scopes": checklist_scopes,
            "rubric_sections": section_ids,
            "special_scopes": special_scopes,
            "calls": calls,
        },
    }
    checklist_map, rubric_map, general_score, special_score = apply_llm_judgement(
        case,
        model_key,
        heuristic_checklist,
        heuristic_rubric,
        heuristic_special,
        judgement,
        judge_model,
        calibrated_method=calibrated_method_for_raw(raw_method),
        raw_method=raw_method,
    )
    raw = {
        "ok": True,
        "backend": judge_backend,
        "model": judge_model,
        "scoring_method": raw_method,
        "usage": total_usage,
        "factorized_calls": calls,
        "verdict": judgement,
    }
    return checklist_map, rubric_map, general_score, special_score, raw


def evidence_warnings(deck_info: Dict[str, Any], traces: Dict[str, Any]) -> List[str]:
    warnings: List[str] = []
    if deck_info.get("placeholder_pages"):
        warnings.append(f"placeholder/TODO page(s): {deck_info.get('placeholder_pages')}")
    external_refs = deck_info.get("external_refs") or []
    if external_refs:
        refs_preview = ", ".join(str(ref) for ref in external_refs[:3])
        suffix = " ..." if len(external_refs) > 3 else ""
        warnings.append(f"external refs found: {refs_preview}{suffix}")
    page_errors = traces.get("console", {}).get("page_errors") or []
    if page_errors:
        err_preview = "; ".join(str(err) for err in page_errors[:3])
        suffix = " ..." if len(page_errors) > 3 else ""
        warnings.append(f"runtime/page errors: {err_preview}{suffix}")
    return warnings


def evaluate_one_model(case: Dict[str, Any], model_key: str, deck_path: Path, out_root: Path, run_id: str, args: argparse.Namespace) -> Dict[str, Any]:
    case_id = case["metadata"]["case_id"]
    out_dir = out_root / case_id / run_id / model_key
    probes_dir = out_dir / "probes"
    judge_dir = out_dir / "judge"
    out_dir.mkdir(parents=True, exist_ok=True)
    deck_info: Dict[str, Any] = {"exists": deck_path.exists(), "source_deck_path": str(deck_path)}
    if deck_path.exists():
        target_deck = out_dir / "deck.html"
        if deck_path.resolve() != target_deck.resolve():
            shutil.copy2(deck_path, target_deck)
        html = deck_path.read_text(encoding="utf-8", errors="replace")
        deck_info.update(
            {
                "html": html,
                "external_refs": html_external_refs(html),
                "detected_pages": count_detected_slides(html),
                "placeholder_pages": detect_placeholder_pages(html),
                "html_bytes": deck_path.stat().st_size,
                "deck_sha256": hashlib.sha256(deck_path.read_bytes()).hexdigest(),
            }
        )
    else:
        deck_info.update({"html": "", "external_refs": [], "detected_pages": 0, "placeholder_pages": [], "html_bytes": 0})
        traces = {
            "navigation": {"pages": []},
            "entry": {"pages": {}},
            "continuous": {"pages": {}},
            "process": {"pages": {}},
            "interaction": {"pages": {}},
            "motion_semantics": {
                "trace_schema_version": MOTION_SEMANTICS_TRACE_VERSION,
                "dispatch_schema_version": MOTION_SEMANTICS_DISPATCH_VERSION,
                "resolver_schema_version": MOTION_SEMANTICS_RESOLVER_VERSION,
                "case_id": case_id,
                "model": model_key,
                "contracts": {},
                "pages": {},
                "probe_failure": "missing deck",
            },
            "static": {"low_text_pages": [1, 2, 3, 4]},
            "console": {"console_messages": [], "page_errors": ["missing deck"]},
        }
        probes_dir.mkdir(parents=True, exist_ok=True)
        write_json(
            probes_dir / "episodes.json",
            {
                "case_id": case_id,
                "model": model_key,
                "strategy_registry": repo_rel(DEFAULT_STRATEGY_REGISTRY) if DEFAULT_STRATEGY_REGISTRY.exists() else "",
                "episodes": compile_episodes(case["checklist"]),
            },
        )
        write_json(probes_dir / "navigation.json", traces["navigation"])
        write_json(probes_dir / "motion_semantics_trace.json", traces["motion_semantics"])
        write_json(probes_dir / "console_errors.json", traces["console"])
    if deck_path.exists():
        requested_probe_timeout_s = int(getattr(args, "probe_timeout_s", 0) or 0)
        traces = probe_deck_isolated(
            out_dir / "deck.html",
            out_dir,
            case,
            model_key,
            timeout_s=resolve_probe_timeout_s(case, requested_probe_timeout_s),
            requested_timeout_s=requested_probe_timeout_s,
            stall_timeout_s=int(
                getattr(args, "probe_stall_timeout_s", PROBE_STALL_TIMEOUT_S)
                or PROBE_STALL_TIMEOUT_S
            ),
            probe_role=str(getattr(args, "probe_role", "all") or "all"),
        )

    if getattr(args, "evidence_only", False):
        write_json(out_dir / "deck_info.json", {key: value for key, value in deck_info.items() if key != "html"})
        summary = {
            "case_id": case_id,
            "run_id": run_id,
            "model": model_key,
            "model_label": generation_model_spec(model_key).get("model_label", model_key),
            "status": (
                "evaluator_invalid"
                if deck_path.exists() and (probes_dir / "probe_timeout.json").is_file()
                else ("evidence_collected" if deck_path.exists() else "missing_deck")
            ),
            "deck_path": repo_rel(out_dir / "deck.html") if deck_path.exists() else "",
            "deck_url": f"results/{run_id}/{model_key}/deck.html" if deck_path.exists() else "",
            "warnings": evidence_warnings(deck_info, traces),
            "artifact_kind": "evidence_only",
            "key_traces": ({
                "navigation": "probes/navigation.json",
                "entry_reveal": "probes/entry_reveal_trace.json",
                "runtime": "probes/console_errors.json",
            } if str(getattr(args, "probe_role", "all") or "all") == "entry" else {
                "navigation": "probes/navigation.json",
                "continuous": "probes/continuous_trace.json",
                "runtime": "probes/console_errors.json",
            } if str(getattr(args, "probe_role", "all") or "all") == "sustained" else {
                "episodes": "probes/episodes.json",
                "navigation": "probes/navigation.json",
                "entry_reveal": "probes/entry_reveal_trace.json",
                "process": "probes/process_trace.json",
                "interaction": "probes/interaction_trace.json",
                "motion_semantics": "probes/motion_semantics_trace.json",
                "static": "probes/static_readability.json",
                "runtime": "probes/console_errors.json",
            }),
            "probe_role": str(getattr(args, "probe_role", "all") or "all"),
        }
        write_json(out_dir / "case_summary.json", summary)
        return summary

    heuristic_checklist = make_checklist_map(case, model_key, traces, out_dir, deck_info)
    heuristic_rubric, heuristic_general = make_rubric_and_scores(case, model_key, heuristic_checklist, traces, deck_info)
    heuristic_special = make_special_score(case, model_key, traces, heuristic_checklist)
    write_json(probes_dir / "heuristic_checklist_evidence_map.json", heuristic_checklist)
    write_json(probes_dir / "heuristic_rubric_evidence_map.json", heuristic_rubric)
    write_json(judge_dir / "heuristic_general_score.json", heuristic_general)
    write_json(judge_dir / "heuristic_special_score.json", heuristic_special)
    llm_judge_name = judge_cache_name(args.judge_backend, args.judge_model, args.judge_mode)
    if args.skip_llm_judge:
        checklist_map, rubric_map, general_score, special_score = heuristic_checklist, heuristic_rubric, heuristic_general, heuristic_special
        write_json(
            judge_dir / llm_judge_name,
            {
                "backend": args.judge_backend,
                "model": "",
                "scoring_method": "not_run",
                "skipped": True,
                "reason": "--skip-llm-judge was set; using local deterministic Playwright evidence rules.",
            },
        )
    else:
        existing_judge = judge_dir / llm_judge_name
        if existing_judge.exists() and not args.force_llm_judge and read_json(existing_judge).get("verdict"):
            llm_raw = read_json(existing_judge)
            judgement = llm_raw.get("verdict", {})
            raw_method = str(llm_raw.get("scoring_method") or judgement.get("scoring_method") or "llm_evidence_judge_v1")
            checklist_map, rubric_map, general_score, special_score = apply_llm_judgement(
                case,
                model_key,
                heuristic_checklist,
                heuristic_rubric,
                heuristic_special,
                judgement,
                str(llm_raw.get("model") or args.judge_model),
                calibrated_method=calibrated_method_for_raw(raw_method),
                raw_method=raw_method,
            )
        else:
            judge_runner = run_factorized_llm_judge if args.judge_mode == "factorized" else run_llm_judge
            checklist_map, rubric_map, general_score, special_score, llm_raw = judge_runner(
                case,
                model_key,
                deck_info,
                traces,
                heuristic_checklist,
                heuristic_rubric,
                heuristic_general,
                heuristic_special,
                out_dir,
                args.judge_backend,
                args.judge_model,
            )
        write_json(judge_dir / llm_judge_name, llm_raw)
    write_json(probes_dir / "checklist_evidence_map.json", checklist_map)
    write_json(probes_dir / "rubric_evidence_map.json", rubric_map)
    write_json(judge_dir / "general_score.json", general_score)
    write_json(judge_dir / "special_score.json", special_score)
    write_json(out_dir / "deck_info.json", {k: v for k, v in deck_info.items() if k != "html"})

    warnings = evidence_warnings(deck_info, traces)

    summary = {
        "case_id": case_id,
        "run_id": run_id,
        "model": model_key,
        "model_label": generation_model_spec(model_key).get("model_label", model_key),
        "status": "evaluated" if deck_path.exists() else "missing_deck",
        "deck_path": repo_rel(out_dir / "deck.html") if deck_path.exists() else "",
        "deck_url": f"results/{run_id}/{model_key}/deck.html" if deck_path.exists() else "",
        "general_score_after_cap": general_score["general_score_after_cap"],
        "adjusted_score_100": general_score["adjusted_score_100"],
        "special_score_raw": special_score["special_score_raw"],
        "section_scores": {
            sid: {
                "points": section["points"],
                "counted_max_points": section["counted_max_points"],
                "max_points": section["max_points"],
            }
            for sid, section in general_score["sections"].items()
        },
        "checklist_counts": count_statuses(checklist_map["items"]),
        "rubric_counts": count_statuses(rubric_map["items"]),
        "warnings": warnings,
        "scoring_method": general_score.get("scoring_method", "unknown"),
        "judge_model": general_score.get("judge_model", ""),
        "key_traces": {
            "episodes": "probes/episodes.json",
            "navigation": "probes/navigation.json",
            "entry_reveal": "probes/entry_reveal_trace.json",
            "process": "probes/process_trace.json",
            "interaction": "probes/interaction_trace.json",
            "motion_semantics": "probes/motion_semantics_trace.json",
            "checklist": "probes/checklist_evidence_map.json",
            "rubric": "probes/rubric_evidence_map.json",
            "general_score": "judge/general_score.json",
            "special_score": "judge/special_score.json",
            **({} if args.skip_llm_judge else {"llm_judge": f"judge/{llm_judge_name}"}),
        },
    }
    write_json(out_dir / "case_summary.json", summary)
    return summary


def count_statuses(items: List[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        status = str(item.get("status", "unknown"))
        out[status] = out.get(status, 0) + 1
    return out


def _probe_worker(
    deck_path: Path,
    out_dir: Path,
    case: Dict[str, Any],
    model_key: str,
    result_path: Path,
    probe_role: str,
) -> None:
    try:
        if hasattr(os, "setsid"):
            os.setsid()
        write_json(
            result_path,
            {
                "ok": True,
                "probe_role": probe_role,
                "traces": probe_deck(
                    deck_path,
                    out_dir,
                    case,
                    model_key,
                    probe_role=probe_role,
                ),
            },
        )
    except BaseException as exc:
        write_json(
            result_path,
            {
                "ok": False,
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                "traceback": traceback.format_exc(limit=20),
            },
        )


def _retryable_probe_worker_error(reason: str) -> bool:

    value = str(reason or "").strip()
    return value.startswith(
        (
            "TimeoutError: Page.",
            "TimeoutError: BrowserType.launch:",
            "RuntimeError: FormalMediaPageIdentityMismatch:",
        )
    )


def resolve_probe_timeout_s(case: Dict[str, Any], requested_timeout_s: int = 0) -> int:

    if requested_timeout_s > 0:
        return requested_timeout_s
    page_count = max(1, int(case.get("metadata", {}).get("page_count") or 1))
    episode_count = len(compile_episodes(case.get("checklist") or {}))
    computed = (
        PROBE_BASE_BUDGET_S
        + page_count * PROBE_PAGE_BUDGET_S
        + episode_count * PROBE_EPISODE_BUDGET_S
    )
    return min(PROBE_MAX_BUDGET_S, max(1_800, computed))


def _probe_progress_signature(out_dir: Path) -> tuple[int, int, int]:
    files = [
        path
        for name in ("screenshots", "probes")
        for path in (out_dir / name).rglob("*")
        if path.is_file()
    ]
    if not files:
        return (0, 0, 0)
    return (
        len(files),
        sum(path.stat().st_size for path in files),
        max(path.stat().st_mtime_ns for path in files),
    )


def _terminate_probe_process(process: Any) -> None:
    pid = getattr(process, "pid", None)
    group_signaled = False
    if pid and hasattr(os, "killpg"):
        try:
            os.killpg(int(pid), signal.SIGTERM)
            group_signaled = True
        except (ProcessLookupError, PermissionError):
            pass
    if not group_signaled:
        process.terminate()
    process.join(10)
    if process.is_alive():
        if pid and hasattr(os, "killpg"):
            try:
                os.killpg(int(pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                process.kill()
        else:
            process.kill()
        process.join(5)


def _run_probe_process(
    process: Any,
    out_dir: Path,
    *,
    timeout_s: int,
    stall_timeout_s: int,
) -> str:
    started = time.monotonic()
    last_progress = started
    signature = _probe_progress_signature(out_dir)
    process.start()
    while process.is_alive():
        process.join(min(5, max(1, timeout_s)))
        now = time.monotonic()
        current = _probe_progress_signature(out_dir)
        if current != signature:
            signature = current
            last_progress = now
        if process.is_alive() and now - started >= timeout_s:
            _terminate_probe_process(process)
            return f"probe budget exhausted after {timeout_s}s"
        if process.is_alive() and now - last_progress >= max(1, stall_timeout_s):
            _terminate_probe_process(process)
            return f"probe stalled without new evidence for {stall_timeout_s}s"
    return ""


def _archive_probe_attempt(
    out_dir: Path,
    *,
    attempt: int,
    reason: str,
    timeout_s: int,
    stall_timeout_s: int,
) -> Dict[str, Any]:
    attempt_root = out_dir / "probe-attempts" / f"attempt-{attempt}"
    attempt_root.mkdir(parents=True, exist_ok=False)
    for name in ("screenshots", "probes", "probe-worker-result.json"):
        source = out_dir / name
        if source.exists():
            shutil.move(str(source), str(attempt_root / name))
    files: List[Dict[str, Any]] = []
    for path in sorted(item for item in attempt_root.rglob("*") if item.is_file()):
        payload = path.read_bytes()
        files.append(
            {
                "path": path.relative_to(attempt_root).as_posix(),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    inventory_payload = json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    record = {
        "attempt": attempt,
        "outcome": "evaluator_timeout",
        "reason": reason,
        "timeout_s": timeout_s,
        "stall_timeout_s": stall_timeout_s,
        "file_count": len(files),
        "files": files,
        "inventory_sha256": hashlib.sha256(inventory_payload.encode("utf-8")).hexdigest(),
    }
    write_json(attempt_root / "attempt.json", record)
    return {key: value for key, value in record.items() if key != "files"}


def _write_probe_process_provenance(
    out_dir: Path,
    *,
    timeout_s: int,
    requested_timeout_s: int,
    stall_timeout_s: int,
    attempts: List[Dict[str, Any]],
    final_outcome: str,
) -> None:
    record = {
        "version": PROBE_PROCESS_POLICY_VERSION,
        "requested_timeout_s": requested_timeout_s,
        "resolved_timeout_s": timeout_s,
        "stall_timeout_s": stall_timeout_s,
        "maximum_attempts": PROBE_MAX_ATTEMPTS,
        "attempt_count": len(attempts) + 1,
        "prior_attempts": attempts,
        "final_outcome": final_outcome,
    }
    probes_dir = out_dir / "probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    write_json(probes_dir / "probe_process_provenance.json", record)
    environment_path = probes_dir / "environment.json"
    if environment_path.is_file():
        environment = read_json(environment_path)
        environment["probe_process_policy"] = record
        write_json(environment_path, environment)


def _failed_probe_traces(case: Dict[str, Any], reason: str) -> Dict[str, Any]:
    page_count = int(case.get("metadata", {}).get("page_count") or 1)
    return {
        "navigation": {"pages": []},
        "entry": {"pages": {}},
        "continuous": {"pages": {}},
        "process": {"pages": {}},
        "interaction": {"pages": {}},
        "motion_semantics": {
            "trace_schema_version": MOTION_SEMANTICS_TRACE_VERSION,
            "dispatch_schema_version": MOTION_SEMANTICS_DISPATCH_VERSION,
            "resolver_schema_version": MOTION_SEMANTICS_RESOLVER_VERSION,
            "case_id": case.get("metadata", {}).get("case_id"),
            "contracts": {},
            "pages": {},
            "probe_failure": reason,
        },
        "static": {"low_text_pages": list(range(1, page_count + 1))},
        "console": {"console_messages": [], "page_errors": [reason]},
    }


def _persist_failed_probe(
    out_dir: Path,
    case: Dict[str, Any],
    model_key: str,
    reason: str,
) -> Dict[str, Any]:
    partial_root = out_dir / "probe-timeout-partial"
    for name in ("screenshots", "probes"):
        source = out_dir / name
        if source.exists():
            partial_root.mkdir(parents=True, exist_ok=True)
            destination = partial_root / name
            if destination.exists():
                shutil.rmtree(destination)
            shutil.move(str(source), str(destination))
    traces = _failed_probe_traces(case, reason)
    probes_dir = out_dir / "probes"
    write_json(
        probes_dir / "episodes.json",
        {
            "case_id": case.get("metadata", {}).get("case_id"),
            "model": model_key,
            "episodes": compile_episodes(case["checklist"]),
            "probe_failure": reason,
        },
    )
    write_json(probes_dir / "navigation.json", traces["navigation"])
    write_json(probes_dir / "entry_reveal_trace.json", traces["entry"])
    write_json(probes_dir / "continuous_trace.json", traces["continuous"])
    write_json(probes_dir / "process_trace.json", traces["process"])
    write_json(probes_dir / "interaction_trace.json", traces["interaction"])
    write_json(probes_dir / "motion_semantics_trace.json", traces["motion_semantics"])
    write_json(probes_dir / "static_readability.json", traces["static"])
    write_json(probes_dir / "console_errors.json", traces["console"])
    write_json(probes_dir / "probe_timeout.json", {"model": model_key, "reason": reason})
    return traces


def probe_deck_isolated(
    deck_path: Path,
    out_dir: Path,
    case: Dict[str, Any],
    model_key: str,
    *,
    timeout_s: int,
    requested_timeout_s: int = 0,
    stall_timeout_s: int = PROBE_STALL_TIMEOUT_S,
    probe_role: str = "all",
) -> Dict[str, Any]:

    result_path = out_dir / "probe-worker-result.json"
    prior_attempts: List[Dict[str, Any]] = []
    for attempt in range(1, PROBE_MAX_ATTEMPTS + 1):
        result_path.unlink(missing_ok=True)
        process = multiprocessing.get_context("spawn").Process(
            target=_probe_worker,
            args=(deck_path, out_dir, case, model_key, result_path, probe_role),
        )
        timeout_reason = _run_probe_process(
            process,
            out_dir,
            timeout_s=max(1, timeout_s),
            stall_timeout_s=max(1, stall_timeout_s),
        )
        if timeout_reason:
            if attempt < PROBE_MAX_ATTEMPTS:
                prior_attempts.append(
                    _archive_probe_attempt(
                        out_dir,
                        attempt=attempt,
                        reason=timeout_reason,
                        timeout_s=timeout_s,
                        stall_timeout_s=stall_timeout_s,
                    )
                )
                continue
            traces = _persist_failed_probe(out_dir, case, model_key, timeout_reason)
            _write_probe_process_provenance(
                out_dir,
                timeout_s=timeout_s,
                requested_timeout_s=requested_timeout_s,
                stall_timeout_s=stall_timeout_s,
                attempts=prior_attempts,
                final_outcome="evaluator_invalid",
            )
            return traces
        if not result_path.is_file():
            reason = f"probe worker exited with code {process.exitcode} without a result"
            traces = _persist_failed_probe(out_dir, case, model_key, reason)
            _write_probe_process_provenance(
                out_dir,
                timeout_s=timeout_s,
                requested_timeout_s=requested_timeout_s,
                stall_timeout_s=stall_timeout_s,
                attempts=prior_attempts,
                final_outcome="evaluator_invalid",
            )
            return traces
        result = read_json(result_path)
        if result.get("ok"):
            traces = result.get("traces") or _failed_probe_traces(case, "probe returned no traces")
            _write_probe_process_provenance(
                out_dir,
                timeout_s=timeout_s,
                requested_timeout_s=requested_timeout_s,
                stall_timeout_s=stall_timeout_s,
                attempts=prior_attempts,
                final_outcome="success",
            )
            return traces
        reason = str(result.get("error") or "probe worker failed")
        if attempt < PROBE_MAX_ATTEMPTS and _retryable_probe_worker_error(reason):
            prior_attempts.append(
                _archive_probe_attempt(
                    out_dir,
                    attempt=attempt,
                    reason=reason,
                    timeout_s=timeout_s,
                    stall_timeout_s=stall_timeout_s,
                )
            )
            continue
        traces = _persist_failed_probe(out_dir, case, model_key, reason)
        _write_probe_process_provenance(
            out_dir,
            timeout_s=timeout_s,
            requested_timeout_s=requested_timeout_s,
            stall_timeout_s=stall_timeout_s,
            attempts=prior_attempts,
            final_outcome="evaluator_invalid",
        )
        return traces
    raise AssertionError("bounded probe attempt loop did not return")


def parse_deck_map(raw: str) -> Dict[str, Path]:
    out: Dict[str, Path] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"bad --deck-map entry: {part}; expected model=/path/deck.html")
        key, value = part.split("=", 1)
        path = Path(value)
        out[key.strip()] = path if path.is_absolute() else REPO_ROOT / path
    return out


def publish_site(
    run_id: str,
    summaries: List[Dict[str, Any]],
    out_root: Path,
    delivery_root: Path,
    case: Dict[str, Any],
    *,
    evidence_only: bool = False,
) -> Dict[str, Any]:
    results_root = delivery_root / "results" / run_id
    results_root.mkdir(parents=True, exist_ok=True)
    case_id = case["metadata"]["case_id"]
    for summary in summaries:
        model = summary["model"]
        src = out_root / case_id / run_id / model
        dst = results_root / model
        if dst.exists():
            shutil.rmtree(dst)
        if src.exists():
            shutil.copytree(src, dst)
    public_metadata = {
        key: value
        for key, value in case["metadata"].items()
        if key not in {"negative_constraints", "domain_negative_constraints"}
    }
    site_data = {
        "case_id": case_id,
        "run_id": run_id,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "query": case["query"],
        "metadata": public_metadata,
        "models": summaries,
        "artifact_kind": "evidence_only" if evidence_only else "legacy_evaluation",
        "notes": (
            [
                "Evidence-only staging contains raw Playwright evidence and no checklist, rubric, judge, or score output.",
                "It is not a leaderboard or final benchmark score artifact.",
            ]
            if evidence_only
            else [
                "Legacy evaluation output; retain its original score version and provenance.",
            ]
        ),
    }
    write_json(delivery_root / "results" / "site-data.json", site_data)
    return {"site_data": repo_rel(delivery_root / "results" / "site-data.json"), "results_root": repo_rel(results_root)}


def evaluate_models(case: Dict[str, Any], models: List[str], args: argparse.Namespace) -> List[Dict[str, Any]]:
    out_root = Path(args.out_root)
    deck_map = parse_deck_map(args.deck_map)
    summaries = []
    for model_key in models:
        deck_path = deck_map.get(model_key) or default_deck_path(model_key, case["metadata"]["case_id"], Path(args.generation_root))
        summaries.append(evaluate_one_model(case, model_key, deck_path, out_root, args.run_id, args))
    complete_status = "evidence_collected" if getattr(args, "evidence_only", False) else "evaluated"
    if args.publish_site and all(summary.get("status") == complete_status for summary in summaries):
        publish_site(
            args.run_id,
            summaries,
            out_root,
            Path(args.delivery_root),
            case,
            evidence_only=getattr(args, "evidence_only", False),
        )
    return summaries


def evaluation_summaries_complete(
    summaries: List[Dict[str, Any]],
    *,
    expected_status: str = "evaluated",
) -> bool:
    return bool(summaries) and all(summary.get("status") == expected_status for summary in summaries)


def parse_models(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def main() -> int:
    config.load_dotenv()
    parser = argparse.ArgumentParser(description="LiveDeckBench browser evidence collector.")
    parser.add_argument("--case-root", default=str(DEFAULT_CASE_ROOT))
    parser.add_argument("--models", default="opus4_7,qwen36_27b_api")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--delivery-root", default=str(DEFAULT_DELIVERY_ROOT), help="Published trial site root. Default lives inside the benchmark case package; delivery/query-bench-v1/trail is only a URL symlink.")
    parser.add_argument("--generation-root", default=str(DEFAULT_GENERATION_ROOT))
    parser.add_argument("--deck-map", default="", help="Comma-separated model=/path/to/deck.html overrides.")
    parser.add_argument("--prepare-generation", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--force-generate", action="store_true")
    parser.add_argument("--dry-run-generation", action="store_true")
    parser.add_argument("--disable-image-gen", action="store_true")
    parser.add_argument("--generation-completion-guard", default="", help="Optional guard prepended to vLLM generation prompts.")
    parser.add_argument("--generation-timeout-s", type=int, default=7200)
    parser.add_argument("--generation-max-turns", type=int, default=90)
    parser.add_argument(
        "--qwen-vllm-url",
        default=os.environ.get(
            "BASE27B_VLLM_URL",
            os.environ.get("QWEN36_27B_CKPT358_VLLM_URL", ""),
        ),
    )
    parser.add_argument("--qwen-vllm-model", default=os.environ.get("QWEN36_27B_CKPT358_VLLM_MODEL", "qwen36_27b_ckpt358"))
    parser.add_argument("--qwen-api-url", default="")
    parser.add_argument("--qwen-api-model", default="")
    parser.add_argument("--qwen-api-max-turns", type=int, default=DEFAULT_QWEN_API_MAX_TURNS)
    parser.add_argument("--judge-model", default=os.environ.get("QUERY_V7_JUDGE_MODEL", "gemini-3.5-flash"))
    parser.add_argument("--judge-backend", choices=["gemini", "claude", "openai"], default=os.environ.get("QUERY_V7_JUDGE_BACKEND", "gemini"))
    parser.add_argument("--judge-mode", choices=["factorized", "monolithic"], default=os.environ.get("QUERY_V7_JUDGE_MODE", "factorized"))
    parser.add_argument("--force-llm-judge", action="store_true")
    parser.add_argument("--evidence-only", action="store_true", help="Collect Playwright evidence without creating checklist, rubric, judge, or score artifacts.")
    parser.add_argument(
        "--probe-role",
        choices=sorted(PROBE_ROLES),
        default="all",
        help="Explicit evidence role selection; entry collects only full-page entry episodes.",
    )
    parser.add_argument("--skip-llm-judge", action="store_true", help="Use deterministic heuristic scores only; not recommended for published trial results.")
    parser.add_argument(
        "--probe-timeout-s",
        type=int,
        default=int(os.environ.get("DYNAMIC_EVAL_PROBE_TIMEOUT_S", "0")),
        help=(
            "Whole-deck Playwright evidence budget. Zero selects the deterministic page/episode-scaled "
            "budget; positive values are explicit overrides."
        ),
    )
    parser.add_argument(
        "--probe-stall-timeout-s",
        type=int,
        default=int(os.environ.get("DYNAMIC_EVAL_PROBE_STALL_TIMEOUT_S", str(PROBE_STALL_TIMEOUT_S))),
        help="Retry once when no new evidence file is produced for this many seconds.",
    )
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--publish-site", action="store_true")
    args = parser.parse_args()

    case = load_case(Path(args.case_root))
    models = parse_models(args.models)
    result: Dict[str, Any] = {"case_id": case["metadata"]["case_id"], "run_id": args.run_id, "models": models}
    exit_code = 0
    if args.prepare_generation:
        result["manifests"] = prepare_generation_manifests(case, models, Path(args.generation_root))
    if args.generate:
        result["generation"] = run_generation(case, models, args)
        generation_rows = (result["generation"] or {}).get("generation_results", {})
        if any(not row.get("ok") for row in generation_rows.values()):
            exit_code = 1
    if args.evaluate:
        result["summaries"] = evaluate_models(case, models, args)
        expected_status = "evidence_collected" if args.evidence_only else "evaluated"
        if not evaluation_summaries_complete(result["summaries"], expected_status=expected_status):
            exit_code = 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
