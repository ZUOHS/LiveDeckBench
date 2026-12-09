from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .client import gemini_text
from .domain import (
    domain_parent_score,
    domain_response_schema,
    parse_domain_response,
)
from .result_schema import SCHEMA_VERSION, validate_hard_judgement
from .transport import (
    V12JudgeClient,
    _assert_safe_input,
    _canonical_bytes,
    _prepare_media,
    _validated_usage,
    thinking_config_fields,
)

CLIENT_VERSION = (
    "novapptbench_hard_judge_transport_v23_binary_children_python_parent"
)
TEMPORAL_OBSERVER_VERSION = (
    "novapptbench_temporal_pair_observer_v4_full_page_bbox_attention"
)


class HardJudgeResponseError(ValueError):


    def __init__(self, message: str, *, record: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.record = dict(record)


def _result_rows(
    expected_ids: Sequence[str],
    *,
    allowed_scores: Sequence[float] = (0, 1),
) -> dict[str, Any]:
    return {
        "type": "array",
        "maxItems": len(expected_ids),
        "items": {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "score", "evidence", "reason"],
            "properties": {
                "id": {"type": "string", "enum": list(expected_ids)},
                "score": {"type": "number", "enum": list(allowed_scores)},
                "evidence": {
                    "type": "array",
                    "minItems": 1,
                    "items": {"type": "string"},
                },
                "reason": {"type": "string", "minLength": 1},
            },
        },
    }


def _schema(
    expected_ids: Sequence[str],
    *,
    axis: str,
    expected_unit_ids: Sequence[str] = (),
    expected_state_ids: Sequence[str] = (),
    expected_channel_ids: Sequence[str] = (),
    expected_relation_ids: Sequence[str] = (),
) -> dict[str, Any]:
    required = ["schema_version", "axis", "status", "reason", "items"]
    properties: dict[str, Any] = {
        "schema_version": {
            "type": "string",
            "enum": [SCHEMA_VERSION],
        },
        "axis": {
            "type": "string",
            "enum": [axis],
        },
        "status": {"type": "string", "enum": ["valid", "evaluator_invalid"]},
        "reason": {"type": "string", "minLength": 1},
        "items": _result_rows(
            expected_ids,
            allowed_scores=(0, 1),
        ),
    }
    if axis == "declared_dynamic":
        closure_fields = {
            "unit_results": expected_unit_ids,
            "state_results": expected_state_ids,
            "response_channel_results": expected_channel_ids,
            "relation_results": expected_relation_ids,
        }
        for field, ids in closure_fields.items():
            required.append(field)
            properties[field] = _result_rows(ids, allowed_scores=(0, 1))
    return {
        "type": "object",
        "additionalProperties": False,
        "required": required,
        "properties": properties,
    }


class HardJudgeClient:


    def __init__(self) -> None:
        self._transport = V12JudgeClient()

    def observe_temporal_pair(
        self,
        *,
        unit_id: str,
        declared_target: str,
        before_label: str,
        before_path: Path,
        after_label: str,
        after_path: Path,
        target_bbox: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        bbox_text = (
            f"声明目标在 1280×720 完整页面中的冻结搜索区域 xywh={list(target_bbox)}。"
            if target_bbox is not None
            else "没有可靠的冻结目标区域；必须从完整页面自行定位。"
        )
        prompt = (
            "你是动态页面的中立视觉观察员，不负责评分。只比较同一次操作的两张完整页面截图。"
            f"{before_label} 是操作前，{after_label} 是操作后；声明 unit={unit_id}，"
            f"目标={declared_target or '未命名目标'}。{bbox_text}"
            "先判断声明目标本身是否能从画面中辨认；不能因为提示里写了目标名称，就把普通粒子、"
            "光斑、线条或背景运动重新命名成该目标。再客观描述目标区域的几何朝向、透视、位置、"
            "显隐、文字、数值、高亮或说明是否发生可见变化。不要参考 DOM、像素阈值或历史分数，"
            "也不要推断 Query 是否完成。"
            "两张静帧不能证明全过程平滑、持续、同步或始终跟随；不得对这些时间属性下结论。"
            "你的输出只是交给最终视频评审的观察摘要，不能覆盖完整视频判断。"
            "只输出严格 JSON。"
        )
        media = [(before_label, before_path), (after_label, after_path)]
        labels = [label for label, _ in media]
        _assert_safe_input(prompt, "", labels, api_key=self._transport._api_key)
        prepared = [_prepare_media(label, path) for label, path in media]
        parts = [{"text": prompt}]
        for row in prepared:
            parts.extend(({"text": f"Attachment: {row['audit']['label']}"}, row["part"]))
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "target_identifiable",
                "observed_carrier",
                "changed",
                "visible_changes",
            ],
            "properties": {
                "target_identifiable": {
                    "type": "string",
                    "enum": ["yes", "no", "uncertain"],
                },
                "observed_carrier": {"type": "string"},
                "changed": {"type": "boolean"},
                "visible_changes": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
        }
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
                **thinking_config_fields(),
            },
        }
        envelope = self._transport._post(payload)
        raw = gemini_text(envelope["body"])
        verdict = json.loads(raw)
        if not isinstance(verdict, Mapping) or not isinstance(verdict.get("changed"), bool):
            raise HardJudgeResponseError(
                "temporal observer returned an invalid verdict",
                record={"raw_response": raw, "provider_response": envelope["body"]},
            )
        input_manifest = {
            "observer_version": TEMPORAL_OBSERVER_VERSION,
            "unit_id": unit_id,
            "target_bbox": list(target_bbox) if target_bbox is not None else None,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "media": [row["audit"] for row in prepared],
            "temperature": 0,
        }
        return {
            "observer_version": TEMPORAL_OBSERVER_VERSION,
            "provider_call_id": str(uuid.uuid4()),
            "input_sha256": hashlib.sha256(_canonical_bytes(input_manifest)).hexdigest(),
            "prompt_sha256": input_manifest["prompt_sha256"],
            "media": input_manifest["media"],
            "usage": _validated_usage(envelope["body"]),
            "raw_response": raw,
            "verdict": dict(verdict),
        }

    def observe_target_identity(
        self,
        *,
        unit_id: str,
        declared_target: str,
        image_label: str,
        image_path: Path,
    ) -> dict[str, Any]:
        prompt = (
            "你是动态页面的中立视觉观察员，不负责评分。只看一张浏览器最终合成的完整页面截图。"
            f"待核对的声明目标是：{declared_target or '未命名目标'}。"
            "判断该目标本身及其必要语义场景是否在画面中可辨认。只有普通粒子、模糊光斑、线条、"
            "水纹般运动或空背景时，不得把它们重新命名成截图中并不存在的具名对象。"
            "target_identifiable=yes 必须能指出画面中实际可见的目标载体；否则返回 no 或 uncertain。"
            "只输出严格 JSON。"
        )
        labels = [image_label]
        _assert_safe_input(prompt, "", labels, api_key=self._transport._api_key)
        prepared = [_prepare_media(image_label, image_path)]
        parts = [{"text": prompt}]
        for row in prepared:
            parts.extend(({"text": f"Attachment: {row['audit']['label']}"}, row["part"]))
        schema = {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_identifiable", "observed_carrier", "reason"],
            "properties": {
                "target_identifiable": {
                    "type": "string",
                    "enum": ["yes", "no", "uncertain"],
                },
                "observed_carrier": {"type": "string"},
                "reason": {"type": "string"},
            },
        }
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 1024,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
                **thinking_config_fields(),
            },
        }
        envelope = self._transport._post(payload)
        raw = gemini_text(envelope["body"])
        verdict = json.loads(raw)
        if (
            not isinstance(verdict, Mapping)
            or verdict.get("target_identifiable") not in {"yes", "no", "uncertain"}
        ):
            raise HardJudgeResponseError(
                "target identity observer returned an invalid verdict",
                record={"raw_response": raw, "provider_response": envelope["body"]},
            )
        input_manifest = {
            "observer_version": TEMPORAL_OBSERVER_VERSION,
            "observer_role": "target_identity",
            "unit_id": unit_id,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "media": [row["audit"] for row in prepared],
            "temperature": 0,
        }
        return {
            "observer_version": TEMPORAL_OBSERVER_VERSION,
            "observer_role": "target_identity",
            "provider_call_id": str(uuid.uuid4()),
            "input_sha256": hashlib.sha256(_canonical_bytes(input_manifest)).hexdigest(),
            "prompt_sha256": input_manifest["prompt_sha256"],
            "media": input_manifest["media"],
            "usage": _validated_usage(envelope["body"]),
            "raw_response": raw,
            "verdict": dict(verdict),
        }

    def judge(
        self,
        *,
        axis: str,
        prompt: str,
        media: Sequence[tuple[str, Path]],
        expected_ids: Sequence[str],
        content_anchors: Sequence[Mapping[str, Any]] = (),
        expected_unit_ids: Sequence[str] = (),
        expected_state_ids: Sequence[str] = (),
        expected_channel_ids: Sequence[str] = (),
        expected_relation_ids: Sequence[str] = (),
        expected_unit_quantifier: str = "all",
        expected_minimum_successes: int | None = None,
    ) -> dict[str, Any]:
        labels = [label for label, _ in media]
        _assert_safe_input(
            prompt,
            "",
            labels,
            api_key=self._transport._api_key,
            allow_response_score_schema=axis == "deck_domain",
        )
        prepared = [_prepare_media(label, Path(path)) for label, path in media]
        parts = []
        for row in prepared:
            if row["is_video"]:
                parts.extend(
                    (
                        {"text": f"Attachment: {row['audit']['label']}"},
                        row["part"],
                    )
                )
        parts.append({"text": prompt})
        for row in prepared:
            if row["is_video"]:
                continue
            parts.extend(({"text": f"Attachment: {row['audit']['label']}"}, row["part"]))
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": 0,
                "maxOutputTokens": 8192,
                "responseMimeType": "application/json",
                "responseJsonSchema": (
                    domain_response_schema()
                    if axis == "deck_domain"
                    else _schema(
                        expected_ids,
                        axis=axis,
                        expected_unit_ids=expected_unit_ids,
                        expected_state_ids=expected_state_ids,
                        expected_channel_ids=expected_channel_ids,
                        expected_relation_ids=expected_relation_ids,
                    )
                ),
                **thinking_config_fields(),
            },
        }
        envelope = self._transport._post(payload)
        raw = gemini_text(envelope["body"])
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        input_manifest = {
            "client_version": CLIENT_VERSION,
            "axis": axis,
            "expected_ids": list(expected_ids),
            "expected_unit_ids": list(expected_unit_ids),
            "expected_state_ids": list(expected_state_ids),
            "expected_channel_ids": list(expected_channel_ids),
            "expected_relation_ids": list(expected_relation_ids),
            "expected_unit_quantifier": expected_unit_quantifier,
            "expected_minimum_successes": expected_minimum_successes,
            "prompt_sha256": prompt_sha,
            "media": [row["audit"] for row in prepared],
            "temperature": 0,
        }
        record = {
            "provider_call_id": str(uuid.uuid4()),
            "client_version": CLIENT_VERSION,
            "generation_config": payload["generationConfig"],
            "input_sha256": hashlib.sha256(_canonical_bytes(input_manifest)).hexdigest(),
            "prompt_sha256": prompt_sha,
            "prompt": prompt,
            "media": input_manifest["media"],
            "usage": _validated_usage(envelope["body"]),
            "raw_response": raw,
            "provider_response": envelope["body"],
        }
        try:
            parsed = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            record["verdict"] = None
            raise HardJudgeResponseError(
                f"provider response is not valid JSON: {exc}",
                record=record,
            ) from exc
        record["verdict"] = parsed
        if axis == "deck_domain":
            try:
                domain = parse_domain_response(
                    raw,
                    allowed_evidence_labels=set(labels),
                )
            except ValueError as exc:
                raise HardJudgeResponseError(str(exc), record=record) from exc
            parent = (
                domain_parent_score(domain["items"])
                if domain["status"] == "valid"
                else None
            )
            record["validated"] = {
                "axis": axis,
                "status": domain["status"],
                "item_scores": {
                    row["id"]: float(row["score"])
                    for row in domain["items"]
                },
                "parent_score": parent,
                "reason": domain["reason"],
                "closure_scores": {},
                "items": domain["items"],
                "parent_score_owner": "python_failed_child_count",
            }
            return record
        try:
            validated = validate_hard_judgement(
                parsed,
                axis=axis,
                expected_content_anchors=content_anchors,
                expected_unit_ids=expected_unit_ids,
                expected_state_ids=expected_state_ids,
                expected_channel_ids=expected_channel_ids,
                expected_relation_ids=expected_relation_ids,
                expected_unit_quantifier=expected_unit_quantifier,
                expected_minimum_successes=expected_minimum_successes,
            )
        except ValueError as exc:
            raise HardJudgeResponseError(str(exc), record=record) from exc
        record["validated"] = {
            "axis": validated.axis,
            "status": validated.status,
            "item_scores": validated.item_scores,
            "parent_score": validated.parent_score,
            "reason": validated.reason,
            "closure_scores": validated.closure_scores,
        }
        return record
