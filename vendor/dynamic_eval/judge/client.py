from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import os
import random
import re
import time
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from dynamic_eval import config


DEFAULT_TIMEOUT_SECONDS = 90
RETRYABLE_HINTS = (
    "429", "rate", "limit", "timeout", "timed out", "503", "502", "500",
    "overloaded", "unavailable", "connection", "reset", "deadline",
    "jsondecodeerror", "expecting value", "empty model response", "invalid json response",
    "bad gateway", "try again", "temporarily",
)


def build_url(base_url: str, path: str, query: Optional[Dict[str, str]] = None) -> str:
    url = urllib.parse.urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    if query:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    return url


def post_json(url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Tuple[int, Any]:
    body = json.dumps(payload).encode("utf-8")
    request_headers = {"content-type": "application/json", "accept": "application/json", **headers}
    parsed = urllib.parse.urlparse(url)
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    timeout = int(os.environ.get("DYNAMIC_EVAL_HTTP_TIMEOUT_SECONDS", str(DEFAULT_TIMEOUT_SECONDS)))
    conn = conn_cls(parsed.netloc, timeout=timeout)
    try:
        conn.request("POST", path, body=body, headers=request_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            return resp.status, json.loads(raw)
        except json.JSONDecodeError:
            return resp.status, raw
    finally:
        conn.close()


def _is_retryable_text(text: str) -> bool:
    s = text.lower()
    return any(h in s for h in RETRYABLE_HINTS)


def _backoff(attempt: int) -> float:
    return min(2 ** attempt, 30) + random.random()


def _mime_type(path: Path, default: str = "image/png") -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".gif":
        return "image/gif"
    if suffix == ".webp":
        return "image/webp"
    if suffix == ".mp4":
        return "video/mp4"
    if suffix == ".mov":
        return "video/quicktime"
    return default


def _is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".mpeg", ".mpg", ".avi", ".webm", ".wmv", ".3gp"}


class GeminiHTTPError(RuntimeError):
    def __init__(self, status: int, data: Any):
        self.status = status
        self.data = data
        super().__init__(f"Gemini HTTP {status}: {response_brief(data)}")


def _prepare_gemini_image(path: Path) -> Tuple[bytes, str, Dict[str, Any]]:


    max_pixels = int(os.environ.get("DYNAMIC_EVAL_GEMINI_MAX_IMAGE_PIXELS", "50000000"))
    max_edge = int(os.environ.get("DYNAMIC_EVAL_GEMINI_MAX_IMAGE_EDGE", "8192"))
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as source:
            source.load()
            width, height = source.size
            if width <= 0 or height <= 0:
                raise ValueError(f"image has invalid dimensions: {width}x{height}")
            if width > max_edge or height > max_edge or width * height > max_pixels:
                raise ValueError(
                    f"image exceeds Gemini preflight limits: {width}x{height}, max_edge={max_edge}, max_pixels={max_pixels}"
                )
            has_alpha = source.mode in {"RGBA", "LA"} or "transparency" in source.info
            image = source.convert("RGBA" if has_alpha else "RGB")
            buffer = io.BytesIO()
            if has_alpha or str(source.format or "").upper() == "PNG":
                image.save(buffer, format="PNG", optimize=True)
                mime = "image/png"
            else:
                image.save(buffer, format="JPEG", quality=92, optimize=True)
                mime = "image/jpeg"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Gemini image preflight failed for {path}: {exc}") from exc
    data = buffer.getvalue()
    return data, mime, {
        "width": width,
        "height": height,
        "encoded_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _gemini_media_part(path: Path) -> Dict[str, Any]:
    if _is_video(path):
        raw = path.read_bytes()
        if not raw:
            raise ValueError(f"Gemini video attachment is empty: {path}")
        mime = _mime_type(path)
        metadata = {"encoded_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    else:
        raw, mime, metadata = _prepare_gemini_image(path)
    data = base64.b64encode(raw).decode("ascii")
    part: Dict[str, Any] = {"inline_data": {"mime_type": mime, "data": data}}
    if _is_video(path):
        part["videoMetadata"] = {
            "fps": float(os.environ.get("DYNAMIC_EVAL_GEMINI_VIDEO_FPS", "10")),
        }
    _ = metadata
    return part


def _image_part(path: Path) -> Dict[str, Any]:
    return _gemini_media_part(path)


def _claude_image_block(path: Path) -> Dict[str, Any]:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image", "source": {"type": "base64", "media_type": _mime_type(path), "data": data}}


def _openai_image_block(path: Path) -> Dict[str, Any]:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:{_mime_type(path)};base64,{data}"}}


def extract_json_block(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    if text.startswith("{"):
        return text
    i = text.find("{")
    j = text.rfind("}")
    return text[i:j + 1] if 0 <= i < j else text


def parse_json_text(text: str) -> Dict[str, Any]:
    block = extract_json_block(text)
    fixed = re.sub(r"(:\s*)NA(\s*[,}\]])", r'\1"NA"\2', block)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:


        try:
            repaired_root = json.loads(fixed + "}")
            if isinstance(repaired_root, dict):
                return repaired_root
        except json.JSONDecodeError:
            pass
        decoder = json.JSONDecoder()
        start = fixed.find("{")
        if start >= 0:
            try:
                obj, _ = decoder.raw_decode(fixed[start:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        repaired = repair_truncated_judge_json(fixed)
        if repaired:
            return repaired
        raise


def _json_property(text: str, name: str) -> Any:
    match = re.search(rf'"{re.escape(name)}"\s*:', text)
    if not match:
        return None
    decoder = json.JSONDecoder()
    try:
        obj, _ = decoder.raw_decode(text[match.end():].lstrip())
        return obj
    except json.JSONDecodeError:
        return None


def _json_scalar(text: str, name: str) -> Any:
    match = re.search(rf'"{re.escape(name)}"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+(?:\.\d+)?|true|false|null)', text)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


def repair_truncated_judge_json(text: str) -> Optional[Dict[str, Any]]:


    scores = _json_property(text, "scores")
    reasons = _json_property(text, "reasons")
    if not isinstance(scores, dict) or not isinstance(reasons, dict):
        return None
    out: Dict[str, Any] = {
        "scope": _json_scalar(text, "scope") or "",
        "scores": scores,
        "reasons": reasons,
        "confidence": _json_scalar(text, "confidence") or "low",
        "evidence_notes": _json_scalar(text, "evidence_notes") or "recovered_from_truncated_provider_json",
    }
    overall = _json_scalar(text, "overall_reference_score")
    if overall is not None:
        out["overall_reference_score"] = overall
    return out


def response_brief(data: Any, limit: int = 700) -> str:
    if isinstance(data, str):
        return data[:limit]
    if not isinstance(data, dict):
        return str(data)[:limit]
    brief: Dict[str, Any] = {}
    for key in ("error", "message", "code", "usageMetadata", "usage"):
        if key in data:
            brief[key] = data.get(key)
    candidates = data.get("candidates")
    if isinstance(candidates, list):
        brief["candidates"] = [
            {
                "finishReason": c.get("finishReason"),
                "safetyRatings": c.get("safetyRatings"),
                "part_count": len(((c.get("content") or {}).get("parts") or [])) if isinstance(c, dict) else None,
            }
            for c in candidates[:2]
            if isinstance(c, dict)
        ]
    if not brief:
        brief["keys"] = sorted(str(k) for k in data.keys())[:20]
    return json.dumps(brief, ensure_ascii=False)[:limit]


def parse_verdict_or_raise(provider: str, text: str, data: Any) -> Dict[str, Any]:
    if not (text or "").strip():
        raise RuntimeError(f"{provider} empty model response: {response_brief(data)}")
    try:
        return parse_json_text(text)
    except Exception as exc:
        sample = (text or "")[:700].replace("\n", "\\n")
        raise RuntimeError(f"{provider} invalid JSON response: {type(exc).__name__}: {exc}; text={sample}; response={response_brief(data)}") from exc


def gemini_text(data: Any) -> str:
    pieces: List[str] = []
    if not isinstance(data, dict):
        return str(data)
    for candidate in data.get("candidates", []) or []:
        content = candidate.get("content") if isinstance(candidate, dict) else None
        if not isinstance(content, dict):
            continue
        for part in content.get("parts", []) or []:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                pieces.append(part["text"])
    return "".join(pieces).strip()


def claude_text(data: Any) -> str:
    pieces: List[str] = []
    if not isinstance(data, dict):
        return str(data)
    for item in data.get("content", []) or []:
        if isinstance(item, dict) and isinstance(item.get("text"), str):
            pieces.append(item["text"])
    return "".join(pieces).strip()


def openai_text(data: Any) -> str:
    if not isinstance(data, dict):
        return str(data)
    if isinstance(data.get("output_text"), str):
        return data["output_text"]
    choices = data.get("choices")
    if isinstance(choices, list):
        pieces: List[str] = []
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if isinstance(message, dict):
                content = message.get("content")
                if isinstance(content, str):
                    pieces.append(content)
                elif isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and isinstance(item.get("text"), str):
                            pieces.append(item["text"])
            elif isinstance(choice.get("text"), str):
                pieces.append(choice["text"])
        if pieces:
            return "".join(pieces).strip()
    pieces: List[str] = []
    for item in data.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []) or []:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                pieces.append(content["text"])
    return "".join(pieces).strip()


def usage_from_gemini(data: Any) -> Dict[str, int]:
    if not isinstance(data, dict):
        return {}
    usage = data.get("usageMetadata") or data.get("usage_metadata") or {}
    mapping = {
        "prompt_tokens": ("promptTokenCount", "prompt_token_count"),
        "output_tokens": ("candidatesTokenCount", "candidates_token_count"),
        "thoughts_tokens": ("thoughtsTokenCount", "thoughts_token_count"),
        "total_tokens": ("totalTokenCount", "total_token_count"),
    }
    out: Dict[str, int] = {}
    for key, names in mapping.items():
        for name in names:
            if isinstance(usage.get(name), int):
                out[key] = usage[name]
                break
    return out


def usage_from_claude(data: Any) -> Dict[str, int]:
    if not isinstance(data, dict):
        return {}
    usage = data.get("usage") or {}
    out: Dict[str, int] = {}
    input_tokens = 0
    cache_creation_input_tokens = 0
    cache_read_input_tokens = 0
    if isinstance(usage.get("input_tokens"), int):
        input_tokens = usage["input_tokens"]
        out["input_tokens_uncached"] = input_tokens
    if isinstance(usage.get("output_tokens"), int):
        out["output_tokens"] = usage["output_tokens"]
    if isinstance(usage.get("cache_creation_input_tokens"), int):
        cache_creation_input_tokens = usage["cache_creation_input_tokens"]
        out["cache_creation_input_tokens"] = cache_creation_input_tokens
    if isinstance(usage.get("cache_read_input_tokens"), int):
        cache_read_input_tokens = usage["cache_read_input_tokens"]
        out["cache_read_input_tokens"] = cache_read_input_tokens
    cache_creation = usage.get("cache_creation")
    if isinstance(cache_creation, dict):
        for key in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"):
            if isinstance(cache_creation.get(key), int):
                out[f"cache_creation_{key}"] = cache_creation[key]
    if out:
        out["prompt_tokens"] = input_tokens + cache_creation_input_tokens + cache_read_input_tokens
        out["total_tokens"] = out["prompt_tokens"] + out.get("output_tokens", 0)
    return out


def usage_from_openai(data: Any) -> Dict[str, int]:
    if not isinstance(data, dict):
        return {}
    usage = data.get("usage") or {}
    out: Dict[str, int] = {}
    prompt = usage.get("prompt_tokens") or usage.get("input_tokens")
    completion = usage.get("completion_tokens") or usage.get("output_tokens")
    total = usage.get("total_tokens")
    if isinstance(prompt, int):
        out["prompt_tokens"] = prompt
    if isinstance(completion, int):
        out["output_tokens"] = completion
    if isinstance(total, int):
        out["total_tokens"] = total
    elif out:
        out["total_tokens"] = out.get("prompt_tokens", 0) + out.get("output_tokens", 0)
    return out


class TokenHubClient:
    def __init__(self, *, backend: str = "gemini", model: Optional[str] = None):
        config.load_dotenv()
        self.backend = backend
        self.base_url = os.environ.get("TOKENHUB_BASE_URL", config.TOKENHUB_BASE_URL)
        if backend == "claude":
            self.api_key = os.environ.get("CLAUDE_API_KEY") or os.environ.get("ANTHROPIC_API_KEY") or ""
            self.model = model or os.environ.get("CLAUDE_MODEL", config.CLAUDE_MODEL)
        elif backend == "openai":
            self.api_key = os.environ.get("OPENAI_API_KEY", "")
            self.model = model or os.environ.get("OPENAI_MODEL", config.OPENAI_MODEL)
        else:
            self.api_key = os.environ.get("GEMINI_API_KEY", "")
            self.model = model or os.environ.get("GEMINI_MODEL", config.GEMINI_MODEL)
        if not self.api_key:
            raise RuntimeError(f"missing API key for {backend}; configure .env.local or the process environment")

    def judge(
        self,
        prompt: str,
        images: List[Tuple[str, Path]],
        *,
        max_retries: Optional[int] = None,
        system_prompt: str = "",
    ) -> Dict[str, Any]:
        if max_retries is None:
            max_retries = int(os.environ.get("DYNAMIC_EVAL_JUDGE_MAX_RETRIES", "5"))
        last_error = ""
        for attempt in range(max_retries):
            try:
                if self.backend != "gemini" and any(_is_video(path) for _, path in images):
                    raise ValueError(f"{self.backend} judge adapter does not accept temporal video attachments")
                if self.backend == "claude":
                    return self._judge_claude(prompt, images, system_prompt=system_prompt)
                if self.backend == "openai":
                    return self._judge_openai(prompt, images, system_prompt=system_prompt)
                return self._judge_gemini(prompt, images, system_prompt=system_prompt)
            except Exception as ex:
                last_error = f"{type(ex).__name__}: {str(ex)[:500]}"
                invalid_image_retry = (
                    isinstance(ex, GeminiHTTPError)
                    and ex.status == 400
                    and "unable to process input image" in str(ex.data).lower()
                    and attempt == 0
                )
                malformed_json_retry = "invalid JSON response" in last_error and attempt == 0
                if attempt < max_retries - 1 and (
                    invalid_image_retry or malformed_json_retry or _is_retryable_text(last_error)
                ):
                    time.sleep(_backoff(attempt))
                    continue
                raise
        raise RuntimeError(last_error or "judge failed")

    def _judge_gemini(self, prompt: str, images: List[Tuple[str, Path]], *, system_prompt: str = "") -> Dict[str, Any]:
        text_prompt = f"{system_prompt.strip()}\n\n{prompt}" if system_prompt.strip() else prompt
        videos = [(label, path) for label, path in images if _is_video(path)]
        stills = [(label, path) for label, path in images if not _is_video(path)]
        if len(videos) > 1:
            raise ValueError("Gemini judge accepts at most one temporal video attachment per factorized call")
        parts: List[Dict[str, Any]] = []
        for _, path in videos:
            parts.append(_gemini_media_part(path))
        if videos:
            video_labels = "; ".join(label for label, _ in videos)
            text_prompt = f"{text_prompt}\n\nTemporal video attachment preceding this prompt: {video_labels}"
        parts.append({"text": text_prompt})
        for label, path in stills:
            parts.append({"text": f"Attachment: {label}"})
            parts.append(_gemini_media_part(path))
        media_parts = [part for part in parts if isinstance(part, dict) and "inline_data" in part]
        inline_json_bytes = sum(
            len(json.dumps(part["inline_data"], separators=(",", ":")).encode("utf-8"))
            for part in media_parts
        )
        if inline_json_bytes > 18 * 1024 * 1024:
            raise ValueError(
                f"Gemini inline media exceeds the 18 MiB encoded benchmark budget: {inline_json_bytes} bytes"
            )


        thinking_budget = int(os.environ.get("DYNAMIC_EVAL_GEMINI_THINKING_BUDGET", "0"))
        gemini_max_output = int(
            os.environ.get(
                "DYNAMIC_EVAL_GEMINI_MAX_OUTPUT_TOKENS",
                os.environ.get("DYNAMIC_EVAL_MAX_OUTPUT_TOKENS", "8192"),
            )
        )
        gen_cfg: Dict[str, Any] = {
            "temperature": 0,
            "maxOutputTokens": gemini_max_output,
            "responseMimeType": "application/json",
        }
        if thinking_budget >= 0:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": thinking_budget}
        status, data = post_json(
            build_url(self.base_url, f"/v1beta/models/{self.model}:generateContent", {"key": self.api_key}),
            {},
            {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg},
        )
        if status != 200:
            raise GeminiHTTPError(status, data)
        text = gemini_text(data)
        return {"ok": True, "raw_text": text, "verdict": parse_verdict_or_raise("Gemini", text, data), "usage": usage_from_gemini(data)}

    def _judge_claude(self, prompt: str, images: List[Tuple[str, Path]], *, system_prompt: str = "") -> Dict[str, Any]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for label, path in images:
            content.append({"type": "text", "text": f"Attachment: {label}"})
            content.append(_claude_image_block(path))
        headers = {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        beta = os.environ.get("ANTHROPIC_BETA", "prompt-caching-2024-07-31").strip()
        if beta:
            headers["anthropic-beta"] = beta


        thinking_enabled = os.environ.get("DYNAMIC_EVAL_CLAUDE_THINKING", "0") == "1"
        max_tokens = int(
            os.environ.get(
                "DYNAMIC_EVAL_CLAUDE_MAX_OUTPUT_TOKENS",
                os.environ.get("DYNAMIC_EVAL_MAX_OUTPUT_TOKENS", "2200"),
            )
        )
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": max(max_tokens, 4096) if thinking_enabled else max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if thinking_enabled:
            thinking_display = os.environ.get(
                "DYNAMIC_EVAL_CLAUDE_THINKING_DISPLAY", "summarized"
            ).strip()
            thinking_effort = os.environ.get(
                "DYNAMIC_EVAL_CLAUDE_THINKING_EFFORT", "high"
            ).strip()
            payload["thinking"] = {"type": "adaptive", "display": thinking_display}
            payload["output_config"] = {"effort": thinking_effort}
        else:
            payload["temperature"] = 0
        if system_prompt.strip():
            block: Dict[str, Any] = {"type": "text", "text": system_prompt.strip()}
            if os.environ.get("DYNAMIC_EVAL_CLAUDE_PROMPT_CACHE", "1") != "0":


                block["cache_control"] = {"type": "ephemeral"}
            payload["system"] = [block]
        status, data = post_json(
            build_url(self.base_url, "/v1/messages"),
            headers,
            payload,
        )
        if status != 200:
            raise RuntimeError(f"Claude HTTP {status}: {data}")
        text = claude_text(data)
        return {"ok": True, "raw_text": text, "verdict": parse_verdict_or_raise("Claude", text, data), "usage": usage_from_claude(data)}

    def _judge_openai(self, prompt: str, images: List[Tuple[str, Path]], *, system_prompt: str = "") -> Dict[str, Any]:
        content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for label, path in images:
            content.append({"type": "text", "text": f"Attachment: {label}"})
            content.append(_openai_image_block(path))
        headers = {"authorization": f"Bearer {self.api_key}"}
        messages: List[Dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt.strip()})
        messages.append({"role": "user", "content": content})
        status, data = post_json(
            build_url(self.base_url, "/v1/chat/completions"),
            headers,
            {
                "model": self.model,
                "temperature": 0,
                "max_tokens": int(
                    os.environ.get(
                        "DYNAMIC_EVAL_OPENAI_MAX_OUTPUT_TOKENS",
                        os.environ.get("DYNAMIC_EVAL_MAX_OUTPUT_TOKENS", "8192"),
                    )
                ),
                "response_format": {"type": "json_object"},
                "messages": messages,
            },
        )
        if status != 200:
            raise RuntimeError(f"OpenAI HTTP {status}: {data}")
        text = openai_text(data)
        return {"ok": True, "raw_text": text, "verdict": parse_verdict_or_raise("OpenAI", text, data), "usage": usage_from_openai(data)}
