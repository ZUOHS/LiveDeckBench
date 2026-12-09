from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .client import (
    DEFAULT_TOKENHUB_BASE_URL,
    build_url,
    gemini_text,
    load_vendor_dotenv,
    post_json,
    prepare_gemini_image,
    response_brief,
)
from .response_schema import (
    V12_SCHEMA_VERSION,
    V12SchemaError,
    normalize_language,
    parse_v12_response,
    response_json_schema,
)

V12_CLIENT_VERSION = "novapptbench_v12_strict_transport_v4_unit_closure_6fps"
V12_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
V12_TEMPERATURE = 0
V12_VIDEO_FPS = 6.0
INLINE_MEDIA_BUDGET_BYTES = 18 * 1024 * 1024
DEFAULT_MAX_OUTPUT_TOKENS = 8192

_VIDEO_MIME_TYPES = {
    ".3gp": "video/3gpp",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".mp4": "video/mp4",
    ".mpeg": "video/mpeg",
    ".mpg": "video/mpeg",
    ".webm": "video/webm",
    ".wmv": "video/x-ms-wmv",
}
_FORBIDDEN_INPUT_FIELD_RE = re.compile(
    r"""(?ix)["'](?:
        api[_-]?key|authorization|access[_-]?token|
        model|model[_-]?(?:id|name|identity)|generator[_-]?model|
        provider|backend|legacy[_-]?score|overall[_-]?reference[_-]?score|headline
    )["']\s*:"""
)
_FORBIDDEN_SCORE_INPUT_FIELD_RE = re.compile(r"""(?ix)["']scores?["']\s*:""")
_NUMERIC_VERDICT_RE = re.compile(r"""(?ix)["']verdict["']\s*:\s*-?\d""")


class V12TransportError(RuntimeError):
    pass


class V12ResponseValidationError(V12SchemaError):


    def __init__(self, message: str, *, record: dict[str, Any]) -> None:
        super().__init__(message)
        self.record = record


def thinking_config_fields() -> dict[str, Any]:

    if os.environ.get("DYNAMIC_EVAL_GEMINI_OMIT_THINKING_BUDGET") == "1":
        return {}
    return {"thinkingConfig": {"thinkingBudget": 0}}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in _VIDEO_MIME_TYPES


def _redact(message: str, *, api_key: str) -> str:
    safe = str(message)
    if api_key:
        safe = safe.replace(api_key, "[REDACTED]")
    return safe.replace(V12_GEMINI_MODEL, "[REDACTED_MODEL]")


def _positive_int(value: Any, *, field: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a positive integer") from exc
    if isinstance(value, bool) or parsed < 1:
        raise ValueError(f"{field} must be a positive integer")
    return parsed


def v12_transport_manifest(
    *,
    base_url: str | None = None,
    max_output_tokens: int | None = None,
    max_retries: int | None = None,
) -> dict[str, Any]:


    load_vendor_dotenv()
    resolved_base_url = base_url or os.environ.get("TOKENHUB_BASE_URL", DEFAULT_TOKENHUB_BASE_URL)
    resolved_max_output_tokens = _positive_int(
        max_output_tokens
        if max_output_tokens is not None
        else os.environ.get(
            "DYNAMIC_EVAL_GEMINI_MAX_OUTPUT_TOKENS",
            str(DEFAULT_MAX_OUTPUT_TOKENS),
        ),
        field="max_output_tokens",
    )
    resolved_max_retries = _positive_int(
        max_retries if max_retries is not None else os.environ.get("DYNAMIC_EVAL_JUDGE_MAX_RETRIES", "3"),
        field="max_retries",
    )
    endpoint = build_url(
        resolved_base_url,
        f"/v1beta/models/{V12_GEMINI_MODEL}:generateContent",
    )
    return {
        "client_version": V12_CLIENT_VERSION,
        "provider": "gemini",
        "endpoint": endpoint,
        "model": V12_GEMINI_MODEL,
        "temperature": V12_TEMPERATURE,
        "maxOutputTokens": resolved_max_output_tokens,
        "responseMimeType": "application/json",
        "thinkingBudget": 0 if thinking_config_fields() else None,
        "videoFps": V12_VIDEO_FPS,
        "inlineMediaBudgetBytes": INLINE_MEDIA_BUDGET_BYTES,
        "maxRetries": resolved_max_retries,
    }


def _assert_safe_input(
    prompt: str,
    system_prompt: str,
    labels: Sequence[str],
    *,
    api_key: str,
    allow_response_score_schema: bool = False,
) -> None:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("judge prompt must be a non-empty string")
    if not isinstance(system_prompt, str):
        raise ValueError("judge system_prompt must be a string")
    combined = f"{system_prompt}\n{prompt}"
    if _FORBIDDEN_INPUT_FIELD_RE.search(combined):
        raise ValueError("judge input contains a forbidden identity, credential, or legacy-score field")
    if not allow_response_score_schema and _FORBIDDEN_SCORE_INPUT_FIELD_RE.search(combined):
        raise ValueError("judge input contains a forbidden score field")
    if _NUMERIC_VERDICT_RE.search(combined):
        raise ValueError("judge input contains a forbidden numeric verdict schema")
    if V12_GEMINI_MODEL.lower() in combined.lower():
        raise ValueError("judge input must not contain judge model identity")
    if len(api_key) >= 8 and api_key in combined:
        raise ValueError("judge input contains the configured credential")
    if len(labels) != len(set(labels)):
        raise ValueError("media labels must be unique")
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("media labels must be non-empty strings")
        if V12_GEMINI_MODEL.lower() in label.lower() or (len(api_key) >= 8 and api_key in label):
            raise ValueError("media label contains forbidden transport identity or credential")


def _prepare_media(label: str, path: Path) -> dict[str, Any]:
    try:
        source = path.read_bytes()
    except OSError as exc:
        raise ValueError(f"cannot read media attachment {label!r}: {exc}") from exc
    if not source:
        raise ValueError(f"media attachment {label!r} is empty")

    video = _is_video(path)
    if video:
        transport = source
        mime_type = _VIDEO_MIME_TYPES[path.suffix.lower()]
        dimensions: dict[str, int] = {}
    else:
        transport, mime_type, metadata = prepare_gemini_image(path)
        dimensions = {"width": int(metadata["width"]), "height": int(metadata["height"])}

    inline_data = {
        "mime_type": mime_type,
        "data": base64.b64encode(transport).decode("ascii"),
    }
    part: dict[str, Any] = {"inline_data": inline_data}
    if video:
        part["videoMetadata"] = {"fps": V12_VIDEO_FPS}
    audit = {
        "label": label,
        "media_type": "video" if video else "image",
        "mime_type": mime_type,
        "sha256": _sha256(source),
        "transport_sha256": _sha256(transport),
        "source_bytes": len(source),
        "transport_bytes": len(transport),
        **dimensions,
    }
    return {"is_video": video, "part": part, "audit": audit}


def _validated_usage(data: Any) -> dict[str, int]:
    if not isinstance(data, Mapping):
        raise V12TransportError("judge response is missing token usage")
    provider_usage = data.get("usageMetadata") or data.get("usage_metadata")
    if not isinstance(provider_usage, Mapping):
        raise V12TransportError("judge response is missing or has invalid token usage metadata")

    fields = {
        "prompt_tokens": ("promptTokenCount", "prompt_token_count"),
        "output_tokens": ("candidatesTokenCount", "candidates_token_count"),
        "total_tokens": ("totalTokenCount", "total_token_count"),
    }
    usage: dict[str, int] = {}
    for normalized, aliases in fields.items():
        value = next((provider_usage[name] for name in aliases if name in provider_usage), None)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise V12TransportError(f"judge usage field {normalized!r} must be a non-negative integer")
        usage[normalized] = value

    thoughts = next(
        (provider_usage[name] for name in ("thoughtsTokenCount", "thoughts_token_count") if name in provider_usage),
        0,
    )
    if isinstance(thoughts, bool) or not isinstance(thoughts, int) or thoughts < 0:
        raise V12TransportError("judge usage field 'thoughts_tokens' must be a non-negative integer")
    usage["thoughts_tokens"] = thoughts
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": usage["output_tokens"],
        "thoughts_tokens": usage["thoughts_tokens"],
        "total_tokens": usage["total_tokens"],
    }


class V12JudgeClient:


    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = V12_GEMINI_MODEL,
        max_retries: int | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        if model != V12_GEMINI_MODEL:
            raise ValueError("the judge model is frozen and cannot be overridden")
        load_vendor_dotenv()
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self._transport_manifest = v12_transport_manifest(
            base_url=base_url,
            max_output_tokens=max_output_tokens,
            max_retries=max_retries,
        )
        if not self._api_key:
            raise RuntimeError("missing API key for the judge transport")
        self._max_retries = int(self._transport_manifest["maxRetries"])

    def transport_manifest(self) -> dict[str, Any]:


        return dict(self._transport_manifest)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = build_url(
            str(self._transport_manifest["endpoint"]),
            str(self._transport_manifest["endpoint"]),
            {"key": self._api_key},
        )
        for attempt in range(self._max_retries):
            try:
                status, data = post_json(url, {}, payload)
            except Exception as exc:
                if attempt + 1 < self._max_retries:
                    time.sleep(min(2**attempt, 8))
                    continue
                message = _redact(f"judge transport failed: {type(exc).__name__}: {exc}", api_key=self._api_key)
                raise V12TransportError(message) from exc
            if status == 200:
                return {
                    "provider": "gemini",
                    "http_status": status,
                    "body": data,
                }
            if (status == 429 or status >= 500) and attempt + 1 < self._max_retries:
                time.sleep(min(2**attempt, 8))
                continue
            brief = _redact(response_brief(data), api_key=self._api_key)
            raise V12TransportError(f"judge HTTP {status}: {brief}")
        raise V12TransportError("judge transport exhausted retries")

    def judge(
        self,
        prompt: str,
        media: Sequence[tuple[str, Path]],
        *,
        call_type: str,
        language: str,
        expected_item_ids: Sequence[str] | str,
        expected_unit_ids: Sequence[str] | str | None = None,
        unit_quantifier: str | None = None,
        minimum_successes: int | None = None,
        system_prompt: str = "",
    ) -> dict[str, Any]:


        language = normalize_language(language)
        attachments = [(label, Path(path)) for label, path in media]
        labels = [label for label, _ in attachments]
        _assert_safe_input(prompt, system_prompt, labels, api_key=self._api_key)
        if sum(_is_video(path) for _, path in attachments) > 1:
            raise ValueError("v12 factorized judge accepts at most one temporal video")

        prepared = [_prepare_media(label, path) for label, path in attachments]
        videos = [item for item in prepared if item["is_video"]]
        stills = [item for item in prepared if not item["is_video"]]
        text_prompt = f"{system_prompt.strip()}\n\n{prompt}" if system_prompt.strip() else prompt
        if videos:
            video_labels = "; ".join(item["audit"]["label"] for item in videos)
            text_prompt = f"{text_prompt}\n\nTemporal video attachment preceding this prompt: {video_labels}"

        parts: list[dict[str, Any]] = [item["part"] for item in videos]
        parts.append({"text": text_prompt})
        for item in stills:
            parts.append({"text": f"Attachment: {item['audit']['label']}"})
            parts.append(item["part"])
        inline_json_bytes = sum(len(_canonical_bytes(part["inline_data"])) for part in parts if "inline_data" in part)
        if inline_json_bytes > INLINE_MEDIA_BUDGET_BYTES:
            raise ValueError(f"v12 inline media exceeds the {INLINE_MEDIA_BUDGET_BYTES}-byte encoded benchmark budget")

        generation_config = {
            "temperature": V12_TEMPERATURE,
            "maxOutputTokens": int(self._transport_manifest["maxOutputTokens"]),
            "responseMimeType": "application/json",
            "responseJsonSchema": response_json_schema(
                call_type=call_type,
                language=language,
                expected_item_ids=expected_item_ids,
                expected_unit_ids=expected_unit_ids,
                unit_quantifier=unit_quantifier,
                minimum_successes=minimum_successes,
            ),
            **thinking_config_fields(),
        }
        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": generation_config,
        }
        prompt_texts = [part["text"] for part in parts if "text" in part]
        prompt_sha256 = _sha256(_canonical_bytes(prompt_texts))
        media_audit = [item["audit"] for item in prepared]
        expected_ids = [expected_item_ids] if isinstance(expected_item_ids, str) else list(expected_item_ids)
        input_manifest = {
            "client_version": V12_CLIENT_VERSION,
            "schema_version": V12_SCHEMA_VERSION,
            "call_type": call_type,
            "language": language,
            "expected_item_ids": expected_ids,
            "expected_unit_ids": (
                [expected_unit_ids] if isinstance(expected_unit_ids, str) else list(expected_unit_ids or [])
            ),
            "unit_quantifier": unit_quantifier,
            "minimum_successes": minimum_successes,
            "prompt_sha256": prompt_sha256,
            "media": media_audit,
            "transport": self.transport_manifest(),
            "generation_config": generation_config,
        }
        input_sha256 = _sha256(_canonical_bytes(input_manifest))

        provider_envelope = self._post(payload)
        data = provider_envelope["body"]
        raw_response = gemini_text(data)
        base_record = {
            "provider_call_id": str(uuid.uuid4()),
            "client_version": V12_CLIENT_VERSION,
            "judge_schema_version": V12_SCHEMA_VERSION,
            "call_type": call_type,
            "language": language,
            "temperature": V12_TEMPERATURE,
            "input_sha256": input_sha256,
            "prompt_sha256": prompt_sha256,
            "media_sha256": {item["label"]: item["sha256"] for item in media_audit},
            "media": media_audit,
            "raw_response": raw_response,
            "provider_response": data,
            "provider_envelope": provider_envelope,
        }
        try:
            usage = _validated_usage(data)
        except V12TransportError as exc:
            record = {
                **base_record,
                "ok": False,
                "usage": {},
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            raise V12ResponseValidationError(str(exc), record=record) from exc
        base_record["usage"] = usage
        try:
            verdict = parse_v12_response(
                raw_response,
                call_type=call_type,
                language=language,
                expected_item_ids=expected_ids,
                expected_unit_ids=expected_unit_ids,
                unit_quantifier=unit_quantifier,
                minimum_successes=minimum_successes,
            )
        except V12SchemaError as exc:
            record = {
                **base_record,
                "ok": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            raise V12ResponseValidationError(str(exc), record=record) from exc
        return {**base_record, "ok": True, "verdict": verdict}

    def repair(
        self,
        source_record: Mapping[str, Any],
        *,
        call_type: str,
        language: str,
        expected_item_ids: Sequence[str] | str,
        expected_unit_ids: Sequence[str] | str | None = None,
        unit_quantifier: str | None = None,
        minimum_successes: int | None = None,
    ) -> dict[str, Any]:


        raise V12ResponseValidationError(
            "schema-only repair is disabled; rerun the original clean judge input",
            record={"ok": False, "error_type": "UnsafeSchemaRepairDisabled"},
        )


__all__ = [
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "INLINE_MEDIA_BUDGET_BYTES",
    "V12_CLIENT_VERSION",
    "V12_GEMINI_MODEL",
    "V12_TEMPERATURE",
    "V12JudgeClient",
    "V12ResponseValidationError",
    "V12TransportError",
    "v12_transport_manifest",
]
