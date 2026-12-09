from __future__ import annotations

import os
import sys
import time
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import anthropic
except ModuleNotFoundError:
    anthropic = None
import config as root_config

from . import config as acfg


_COST = {
    "input_tokens": 0,
    "output_tokens": 0,
    "cost_usd": 0.0,
    "calls": 0,
    "cache_creation_input_tokens": 0,
    "cache_read_input_tokens": 0,
    "cache_creation_ephemeral_5m_input_tokens": 0,
    "cache_creation_ephemeral_1h_input_tokens": 0,
}


class _Block:
    def __init__(self, block_type: str, **kwargs: Any) -> None:
        self.type = block_type
        for key, value in kwargs.items():
            setattr(self, key, value)


class _Usage:
    def __init__(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_creation_input_tokens = 0
        self.cache_read_input_tokens = 0


class _OpenAICompatResponse:
    def __init__(self, content: list[_Block], stop_reason: str, usage: _Usage) -> None:
        self.content = content
        self.stop_reason = stop_reason
        self.usage = usage


class OpenAICompatClient:


    def __init__(self, *, base_url: str, api_key: str, timeout: float) -> None:
        import requests

        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.http = requests.Session()
        self.timeout = timeout

    def chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self.http.post(
            f"{self.base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"OpenAI-compatible response is not a JSON object: {type(data).__name__}")
        return data

    def responses(self, payload: dict[str, Any]) -> dict[str, Any]:


        resp = self.http.post(
            f"{self.base_url}/responses",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Responses API reply is not a JSON object: {type(data).__name__}")
        return data


def _split_secret_list(value: str | None) -> list[str]:
    if not value:
        return []
    parts = value.replace("\n", ",").replace(";", ",").split(",")
    return [p.strip() for p in parts if p.strip()]


def _unique_secrets(values: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


class AnthropicHTTPClient:


    def __init__(self, *, base_url: str, api_keys: list[str], beta: str, version: str, timeout: float) -> None:
        import requests

        self.base_url = base_url.rstrip("/")
        self.api_keys = api_keys
        self.key_index = 0
        self.beta = beta
        self.version = version
        self.http = requests.Session()
        self.timeout = timeout

    @property
    def messages_url(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/messages"
        return f"{self.base_url}/v1/messages"

    @property
    def api_key(self) -> str:
        return self.api_keys[self.key_index]

    def rotate_key(self) -> bool:
        if len(self.api_keys) <= 1:
            return False
        self.key_index = (self.key_index + 1) % len(self.api_keys)
        return True

    def messages_create(self, payload: dict[str, Any]) -> dict[str, Any]:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": self.version,
            "content-type": "application/json",
        }
        if self.beta:
            headers["anthropic-beta"] = self.beta
        resp = self.http.post(self.messages_url, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError(f"Anthropic HTTP response is not a JSON object: {type(data).__name__}")
        return data


def _is_retryable(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None and hasattr(exc, "response"):
        status = getattr(getattr(exc, "response", None), "status_code", None)
    if isinstance(status, int):
        return status in {408, 409, 429, 500, 502, 503, 504}
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    retryable_hints = (
        "timeout", "timed out", "connection", "reset", "temporarily", "unavailable",
        "overloaded", "rate", "429", "500", "502", "503", "504",
    )
    return any(h in name or h in text for h in retryable_hints)


def cost_summary() -> dict[str, Any]:
    return dict(_COST)


def reset_cost() -> None:
    for key in list(_COST):
        _COST[key] = 0.0 if key == "cost_usd" else 0


def _use_openai_compat() -> bool:
    value = os.environ.get("AGENTIC_CLAUDE_ENDPOINT", "").strip().lower()
    return value in {"openai", "openai_compat", "chat_completions"}


def _use_anthropic_http() -> bool:
    value = os.environ.get("AGENTIC_CLAUDE_ENDPOINT", "").strip().lower()
    return value in {"anthropic_http", "anthropic_cached", "messages_http"}


def make_client() -> anthropic.Anthropic | OpenAICompatClient | AnthropicHTTPClient:
    if _use_openai_compat():
        base_url = os.environ.get(
            "CLAUDE_OPENAI_BASE_URL",
            os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        api_key = os.environ.get("CLAUDE_OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("missing CLAUDE_OPENAI_API_KEY or ANTHROPIC_API_KEY")
        return OpenAICompatClient(base_url=base_url, api_key=api_key, timeout=root_config.DEFAULT_TIMEOUT)

    if _use_anthropic_http():
        base_url = os.environ.get("ANTHROPIC_BASE_URL", acfg.ANTHROPIC_BASE_URL)
        api_keys = _unique_secrets(
            _split_secret_list(os.environ.get("CLAUDE_API_KEYS"))
            + _split_secret_list(os.environ.get("ANTHROPIC_API_KEY_BACKUP"))
            + _split_secret_list(os.environ.get("CLAUDE_API_KEY_BACKUP"))
            + _split_secret_list(os.environ.get("ANTHROPIC_API_KEY"))
            + _split_secret_list(os.environ.get("CLAUDE_API_KEY"))
        )
        if not api_keys:
            raise RuntimeError("missing CLAUDE_API_KEY or ANTHROPIC_API_KEY")
        beta = os.environ.get("ANTHROPIC_BETA")
        beta = (beta if beta is not None else "prompt-caching-2024-07-31").strip()
        version = (os.environ.get("ANTHROPIC_VERSION") or "2023-06-01").strip()
        return AnthropicHTTPClient(
            base_url=base_url,
            api_keys=api_keys,
            beta=beta,
            version=version,
            timeout=root_config.DEFAULT_TIMEOUT,
        )

    kwargs: dict[str, Any] = {
        "api_key": os.environ["ANTHROPIC_API_KEY"],
        "base_url": acfg.ANTHROPIC_BASE_URL,
        "http_client": httpx.Client(trust_env=False, timeout=root_config.DEFAULT_TIMEOUT),
    }
    beta = (os.environ.get("ANTHROPIC_BETA") or "prompt-caching-2024-07-31").strip()
    if beta:
        kwargs["default_headers"] = {"anthropic-beta": beta}
    if anthropic is None:
        raise RuntimeError("missing anthropic package; set AGENTIC_CLAUDE_ENDPOINT=anthropic_http or install anthropic")
    import httpx
    return anthropic.Anthropic(**kwargs)


def _accumulate(in_tok: int, out_tok: int, model: str) -> float:
    pricing = root_config.get_pricing(model=model)
    cost = (in_tok / 1e6) * pricing["input"] + (out_tok / 1e6) * pricing["output"]
    _COST["input_tokens"] += in_tok
    _COST["output_tokens"] += out_tok
    _COST["cost_usd"] += cost
    _COST["calls"] += 1
    return cost


def _int_attr(obj: Any, name: str) -> int:
    value = getattr(obj, name, 0) if obj is not None else 0
    return value if isinstance(value, int) else 0


def _int_dict(obj: Any, name: str) -> int:
    if not isinstance(obj, dict):
        return 0
    value = obj.get(name, 0)
    if isinstance(value, int):
        return value
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _record_usage(usage: Any, model: str) -> None:
    in_tok = _int_attr(usage, "input_tokens")
    out_tok = _int_attr(usage, "output_tokens")
    _accumulate(in_tok, out_tok, model)
    cache_creation = _int_attr(usage, "cache_creation_input_tokens")
    cache_read = _int_attr(usage, "cache_read_input_tokens")
    _COST["cache_creation_input_tokens"] += cache_creation
    _COST["cache_read_input_tokens"] += cache_read
    creation_detail = getattr(usage, "cache_creation", None)
    if creation_detail is not None:
        _COST["cache_creation_ephemeral_5m_input_tokens"] += _int_attr(creation_detail, "ephemeral_5m_input_tokens")
        _COST["cache_creation_ephemeral_1h_input_tokens"] += _int_attr(creation_detail, "ephemeral_1h_input_tokens")


def _record_openai_usage(usage: dict[str, Any] | None, model: str) -> _Usage:
    usage = usage if isinstance(usage, dict) else {}
    in_tok = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    out_tok = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    _accumulate(in_tok, out_tok, model)
    return _Usage(input_tokens=in_tok, output_tokens=out_tok)


def _record_anthropic_dict_usage(usage: dict[str, Any] | None, model: str) -> _Usage:
    usage = usage if isinstance(usage, dict) else {}
    in_tok = _int_dict(usage, "input_tokens")
    out_tok = _int_dict(usage, "output_tokens")
    _accumulate(in_tok, out_tok, model)
    cache_creation = _int_dict(usage, "cache_creation_input_tokens")
    cache_read = _int_dict(usage, "cache_read_input_tokens")
    _COST["cache_creation_input_tokens"] += cache_creation
    _COST["cache_read_input_tokens"] += cache_read
    creation_detail = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
    _COST["cache_creation_ephemeral_5m_input_tokens"] += _int_dict(creation_detail, "ephemeral_5m_input_tokens")
    _COST["cache_creation_ephemeral_1h_input_tokens"] += _int_dict(creation_detail, "ephemeral_1h_input_tokens")
    out = _Usage(input_tokens=in_tok, output_tokens=out_tok)
    out.cache_creation_input_tokens = cache_creation
    out.cache_read_input_tokens = cache_read
    return out


def _system_payload(system: str) -> str | list[dict[str, Any]]:
    if os.environ.get("AGENTIC_CLAUDE_PROMPT_CACHE", "1") == "0":
        return system


    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


def _messages_payload(messages: list[dict]) -> list[dict]:


    if os.environ.get("AGENTIC_CLAUDE_MESSAGE_PROMPT_CACHE", "0") == "0":
        return messages
    out = deepcopy(messages)
    for msg in out:
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]
            return out
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                    block.setdefault("cache_control", {"type": "ephemeral"})
                    return out
    return out


def _tools_to_openai(tools: list[dict] | None) -> list[dict]:
    converted = []
    for tool in tools or []:
        converted.append({
            "type": "function",
            "function": {
                "name": tool.get("name"),
                "description": tool.get("description", ""),
                "parameters": tool.get("input_schema", {"type": "object", "properties": {}}),
            },
        })
    return converted


def _anthropic_tools_payload(tools: list[dict] | None) -> list[dict] | None:
    if not tools:
        return tools
    out = deepcopy(tools)
    if os.environ.get("AGENTIC_CLAUDE_TOOL_PROMPT_CACHE", "1") == "0":
        return out


    for tool in reversed(out):
        if isinstance(tool, dict):
            tool.setdefault("cache_control", {"type": "ephemeral"})
            break
    return out


def _tool_result_parts(content: Any) -> tuple[str, list[dict[str, str]]]:
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "" if content is None else str(content), []
    texts: list[str] = []
    images: list[dict[str, str]] = []
    for part in content:
        if not isinstance(part, dict):
            texts.append(str(part))
            continue
        ptype = part.get("type")
        if ptype == "text":
            texts.append(str(part.get("text", "")))
        elif ptype == "image":
            source = part.get("source") if isinstance(part.get("source"), dict) else {}
            data = source.get("data")
            media_type = source.get("media_type", "image/png")
            if data:
                images.append({"media_type": media_type, "data": data})
                texts.append(f"[image: {media_type}]")
    return "\n".join(x for x in texts if x), images


def _messages_to_openai(system: str, messages: list[dict]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    name_by_id: dict[str, str] = {}

    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": "assistant" if role == "assistant" else "user", "content": content})
            continue
        if not isinstance(content, list):
            continue

        if role == "assistant":
            texts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    texts.append(str(block.get("text", "")))
                elif btype == "thinking":


                    continue
                elif btype == "tool_use":
                    tool_id = str(block.get("id") or f"call_{len(tool_calls) + 1}")
                    name = str(block.get("name") or "")
                    name_by_id[tool_id] = name
                    tool_calls.append({
                        "id": tool_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    })
            oai_msg: dict[str, Any] = {"role": "assistant", "content": "\n".join(t for t in texts if t) or None}
            if tool_calls:
                oai_msg["tool_calls"] = tool_calls
            out.append(oai_msg)
            continue

        text_parts: list[str] = []
        image_parts: list[dict[str, str]] = []
        for block in content:
            if not isinstance(block, dict):
                text_parts.append(str(block))
                continue
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_result":
                tool_id = str(block.get("tool_use_id") or "")
                text, images = _tool_result_parts(block.get("content"))
                out.append({
                    "role": "tool",
                    "tool_call_id": tool_id,
                    "name": name_by_id.get(tool_id, ""),
                    "content": text or "(no output)",
                })
                image_parts.extend(images)
        if image_parts:
            parts: list[dict[str, Any]] = [{"type": "text", "text": "工具返回的截图如下，用于视觉自检。"}]
            for image in image_parts:
                parts.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:{image['media_type']};base64,{image['data']}"},
                })
            out.append({"role": "user", "content": parts})
        if text_parts:
            out.append({"role": "user", "content": "\n".join(t for t in text_parts if t) or "(no output)"})
    return out


def _openai_response_to_anthropic_like(data: dict[str, Any], model: str) -> _OpenAICompatResponse:
    choices = data.get("choices") if isinstance(data.get("choices"), list) else []
    if not choices:
        raise RuntimeError("OpenAI-compatible response has no choices")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    blocks: list[_Block] = []
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        blocks.append(_Block("thinking", thinking=reasoning.strip()))
    text = message.get("content")
    if isinstance(text, str) and text.strip():
        blocks.append(_Block("text", text=text))
    tool_calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    for idx, call in enumerate(tool_calls, 1):
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            args = {"_raw_arguments": raw_args}
        blocks.append(_Block(
            "tool_use",
            id=str(call.get("id") or f"call_{idx}"),
            name=str(fn.get("name") or ""),
            input=args if isinstance(args, dict) else {"value": args},
        ))
    finish_reason = str(choice.get("finish_reason") or "")
    if tool_calls:
        stop_reason = "tool_use"
    elif finish_reason in {"length", "max_tokens"}:
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    return _OpenAICompatResponse(blocks, stop_reason, _record_openai_usage(data.get("usage"), model))


def _anthropic_response_to_like(data: dict[str, Any], model: str) -> _OpenAICompatResponse:
    content = data.get("content") if isinstance(data.get("content"), list) else []
    blocks: list[_Block] = []
    for idx, block in enumerate(content, 1):
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text = block.get("text")
            if isinstance(text, str):
                blocks.append(_Block("text", text=text))
        elif btype == "tool_use":
            raw_input = block.get("input")
            blocks.append(_Block(
                "tool_use",
                id=str(block.get("id") or f"toolu_{idx}"),
                name=str(block.get("name") or ""),
                input=raw_input if isinstance(raw_input, dict) else {},
            ))
        elif btype == "thinking":
            blocks.append(_Block("thinking", thinking=str(block.get("thinking") or ""), signature=block.get("signature")))
        elif btype == "redacted_thinking":
            blocks.append(_Block("redacted_thinking", data=block.get("data")))
    stop_reason = str(data.get("stop_reason") or "end_turn")
    return _OpenAICompatResponse(blocks, stop_reason, _record_anthropic_dict_usage(data.get("usage"), model))


_BAD_ENC: set[str] = set()
_ENC_STRIP_MAX = 32
_ENC_ERR_MARK = "encrypted content"


def _use_responses_style() -> bool:
    return os.environ.get("AGENTIC_OPENAI_API_STYLE", "chat").strip().lower() == "responses"


def _enc_tag(err_text: str):


    i = err_text.find(_ENC_ERR_MARK + " ")
    if i < 0:
        return None
    tok = err_text[i + len(_ENC_ERR_MARK) + 1:].split(" ", 1)[0].strip().strip('"\'')
    if "..." not in tok:
        return None
    pre, _, suf = tok.partition("...")
    return (pre, suf) if suf else None


def _blocklist_bad_encrypted(err_text: str, items: list[dict]) -> int:


    present = [
        it.get("encrypted_content") for it in items
        if isinstance(it, dict) and it.get("type") == "reasoning" and it.get("encrypted_content")
    ]
    hit: list[str] = []
    tag = _enc_tag(err_text)
    if tag:
        pre, suf = tag
        hit = [s for s in present if s.startswith(pre) and s.endswith(suf)]
    if not hit:
        hit = present
    new = [s for s in hit if s not in _BAD_ENC]
    _BAD_ENC.update(new)
    return len(new)


def _img_block_to_input_image(blk: dict) -> dict | None:

    src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
    if src.get("type") != "base64" or not src.get("data"):
        return None
    mt = src.get("media_type", "image/png")
    return {"type": "input_image", "image_url": f"data:{mt};base64,{src['data']}"}


def _tool_result_to_responses_items(tr: dict) -> list[dict]:


    tcid = tr.get("tool_use_id")
    cc = tr.get("content")
    if isinstance(cc, str):
        return [{"type": "function_call_output", "call_id": tcid, "output": cc or "(no output)"}]
    parts: list[dict] = []
    if isinstance(cc, list):
        for y in cc:
            if not isinstance(y, dict):
                parts.append({"type": "input_text", "text": str(y)})
            elif y.get("type") == "text":
                parts.append({"type": "input_text", "text": y.get("text", "")})
            elif y.get("type") == "image":
                img = _img_block_to_input_image(y)
                if img:
                    parts.append(img)
    if not parts:
        parts = [{"type": "input_text", "text": "(no output)"}]
    if all(p.get("type") == "input_text" for p in parts):
        text = "\n".join(p["text"] for p in parts if p.get("text"))
        return [{"type": "function_call_output", "call_id": tcid, "output": text or "(no output)"}]
    return [{"type": "function_call_output", "call_id": tcid, "output": parts}]


def _messages_to_responses(system: str, messages: list[dict]) -> list[dict]:


    out: list[dict] = []
    if system:
        out.append({"role": "system", "content": system})
    for m in messages:
        role = m.get("role")
        content = m.get("content")
        if isinstance(content, str):
            out.append({"role": "assistant" if role == "assistant" else "user", "content": content})
            continue
        if not isinstance(content, list):
            continue
        if role == "assistant":
            texts: list[str] = []
            for b in content:
                if not isinstance(b, dict):
                    continue
                bt = b.get("type")
                if bt == "thinking":
                    sig = b.get("signature")
                    if not sig or sig in _BAD_ENC:
                        continue
                    item: dict[str, Any] = {"type": "reasoning", "encrypted_content": sig}
                    body = b.get("thinking")
                    if isinstance(body, str) and body.strip():
                        item["summary"] = [{"type": "summary_text", "text": body}]
                    else:
                        item["summary"] = []
                    out.append(item)
                elif bt == "text":
                    t = b.get("text")
                    if isinstance(t, str) and t.strip():
                        texts.append(t)
                elif bt == "tool_use":
                    if texts:
                        out.append({"role": "assistant", "content": "\n".join(texts)})
                        texts = []
                    out.append({
                        "type": "function_call",
                        "call_id": str(b.get("id") or ""),
                        "name": str(b.get("name") or ""),
                        "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                    })
            if texts:
                out.append({"role": "assistant", "content": "\n".join(texts)})
        else:
            pending: list[dict] = []
            for b in content:
                if not isinstance(b, dict):
                    pending.append({"type": "input_text", "text": str(b)})
                    continue
                bt = b.get("type")
                if bt == "tool_result":
                    if pending:
                        out.append({"role": "user", "content": pending})
                        pending = []
                    out.extend(_tool_result_to_responses_items(b))
                elif bt == "text":
                    pending.append({"type": "input_text", "text": b.get("text", "")})
                elif bt == "image":
                    img = _img_block_to_input_image(b)
                    if img:
                        pending.append(img)
            if pending:
                out.append({"role": "user", "content": pending})
    return out


def _tools_to_responses(tools: list[dict] | None) -> list[dict]:


    out: list[dict] = []
    for t in tools or []:
        out.append({
            "type": "function",
            "name": t.get("name"),
            "description": t.get("description", ""),
            "parameters": t.get("input_schema", {"type": "object", "properties": {}}),
            "strict": False,
        })
    return out


def _responses_to_anthropic_like(data: dict[str, Any], model: str) -> _OpenAICompatResponse:


    blocks: list[_Block] = []
    has_tool = False
    for item in (data.get("output") or []):
        if not isinstance(item, dict):
            continue
        it = item.get("type")
        if it == "reasoning":
            summary = ""
            for s in (item.get("summary") or []):
                if isinstance(s, dict) and s.get("text"):
                    summary += s["text"]
            enc = item.get("encrypted_content")
            if enc:
                blocks.append(_Block("thinking", thinking=summary, signature=enc))
        elif it == "message":
            text = ""
            for c in (item.get("content") or []):
                if isinstance(c, dict) and c.get("type") in {"output_text", "text"}:
                    text += c.get("text") or ""
            if text.strip():
                blocks.append(_Block("text", text=text))
        elif it == "function_call":
            has_tool = True
            raw = item.get("arguments") or "{}"
            try:
                args = json.loads(raw) if isinstance(raw, str) else raw
            except json.JSONDecodeError:
                args = {"_raw_arguments": raw}
            blocks.append(_Block(
                "tool_use",
                id=str(item.get("call_id") or item.get("id") or ""),
                name=str(item.get("name") or ""),
                input=args if isinstance(args, dict) else {"value": args},
            ))
    status = str(data.get("status") or "")
    incomplete = (data.get("incomplete_details") or {}) if isinstance(data.get("incomplete_details"), dict) else {}
    if has_tool:
        stop_reason = "tool_use"
    elif status == "incomplete" and incomplete.get("reason") == "max_output_tokens":
        stop_reason = "max_tokens"
    else:
        stop_reason = "end_turn"
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    _accumulate(in_tok, out_tok, model)
    return _OpenAICompatResponse(blocks, stop_reason, _Usage(input_tokens=in_tok, output_tokens=out_tok))


def _call_responses(
    client: OpenAICompatClient,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
    effort: str,
    max_retries: int,
    log,
) -> Any | None:


    payload: dict[str, Any] = {
        "model": model,
        "input": _messages_to_responses(system, messages),
        "max_output_tokens": max_tokens,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    if effort:
        payload["reasoning"] = {"effort": effort, "summary": "auto"}
    converted_tools = _tools_to_responses(tools)
    if converted_tools:
        payload["tools"] = converted_tools
        payload["tool_choice"] = "auto"

    attempt = 0
    enc_strips = 0
    while attempt < max_retries:
        attempt += 1
        try:
            data = client.responses(payload)
            if data.get("status") == "failed" or (data.get("error") and not data.get("output")):

                err_text = json.dumps(data.get("error"), ensure_ascii=False)[:500]
                if attempt < max_retries:
                    wait = min(2 ** attempt, 60)
                    log(f"[responses failed {attempt}/{max_retries}] {wait}s 后重试: {err_text[:200]}")
                    time.sleep(wait)
                    continue
                log(f"[responses failed 重试耗尽 放弃] {err_text}")
                return None
            return _responses_to_anthropic_like(data, model)
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            detail = ""
            response = getattr(e, "response", None)
            if response is not None:
                try:
                    detail = response.text[:1500]
                except Exception:
                    detail = ""
            if status in (401, 403):
                log(f"[responses 认证失败 放弃] {status}: {detail[:200]}")
                return None
            if status == 400:
                if _ENC_ERR_MARK in detail.lower() and enc_strips < _ENC_STRIP_MAX:
                    n = _blocklist_bad_encrypted(detail, payload.get("input") or [])
                    if n:

                        enc_strips += 1
                        attempt -= 1
                        payload["input"] = _messages_to_responses(system, messages)
                        log(f"[responses 400/enc_unverifiable] 剔除 {n} 条端点无法验证的 reasoning 后立即重发"
                            f"（第 {enc_strips}/{_ENC_STRIP_MAX} 次，黑名单累计 {len(_BAD_ENC)}）")
                        continue
                log(f"[responses api 400 不重试] {detail or str(e)[:300]}")
                return None
            if attempt < max_retries and _is_retryable(e):
                wait = min(2 ** attempt, 60)
                log(f"[responses api err {attempt}/{max_retries}] {type(e).__name__}, {wait}s 后重试")
                time.sleep(wait)
                continue
            log(f"[responses api err 放弃] {type(e).__name__}: {(detail or str(e))[:200]}")
            return None
    return None


def _call_openai_compat(
    client: OpenAICompatClient,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
    max_retries: int,
    log,
) -> Any | None:
    payload: dict[str, Any] = {
        "model": model,
        "messages": _messages_to_openai(system, messages),
        "max_tokens": max_tokens,
    }
    converted_tools = _tools_to_openai(tools)
    if converted_tools:
        payload["tools"] = converted_tools
        payload["tool_choice"] = "auto"

    for attempt in range(1, max_retries + 1):
        try:
            data = client.chat_completions(payload)
            return _openai_response_to_anthropic_like(data, model)
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            detail = ""
            response = getattr(e, "response", None)
            if response is not None:
                try:
                    detail = response.text[:300]
                except Exception:
                    detail = ""
            if status == 400:
                log(f"[openai-compat api 400 不重试] {detail or str(e)[:300]}")
                return None
            if attempt < max_retries and _is_retryable(e):
                wait = min(2 ** attempt, 60)
                log(f"[openai-compat api err {attempt}/{max_retries}] {type(e).__name__}, {wait}s 后重试")
                time.sleep(wait)
                continue
            log(f"[openai-compat api err 放弃] {type(e).__name__}: {(detail or str(e))[:200]}")
            return None
    return None


def _anthropic_thinking_payload(effort: str) -> dict[str, Any]:
    mode = os.environ.get("AGENTIC_THINKING_MODE", "adaptive").strip().lower()
    if mode in {"enabled", "fixed", "budget"}:
        budget = max(1024, int(os.environ.get("AGENTIC_THINKING_BUDGET", "1024")))
        thinking = {"type": "enabled", "budget_tokens": budget}
    else:
        thinking = {"type": "adaptive", "display": "summarized"}
    return {"thinking": thinking, "output_config": {"effort": effort}}


def _call_anthropic_http(
    client: AnthropicHTTPClient,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
    thinking: bool,
    effort: str,
    max_retries: int,
    log,
) -> Any | None:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "system": _system_payload(system),
        "messages": _messages_payload(messages),
    }
    if tools:
        payload["tools"] = _anthropic_tools_payload(tools)
    if thinking:
        payload.update(_anthropic_thinking_payload(effort))

    for attempt in range(1, max_retries + 1):
        try:
            data = client.messages_create(payload)
            return _anthropic_response_to_like(data, model)
        except Exception as e:
            status = getattr(getattr(e, "response", None), "status_code", None)
            detail = ""
            response = getattr(e, "response", None)
            if response is not None:
                try:
                    detail = response.text[:300]
                except Exception:
                    detail = ""
            if status == 400:
                log(f"[anthropic-http api 400 不重试] {detail or str(e)[:300]}")
                return None
            if status in {401, 403}:


                can_try_next_key = attempt < max_retries and attempt < len(client.api_keys)
                if can_try_next_key and client.rotate_key():
                    log(f"[anthropic-http api auth {status}]，已切换下一把 key 重试")
                    continue
                log(f"[anthropic-http api auth {status} 放弃] {(detail or str(e))[:200]}")
                return None
            if attempt < max_retries and _is_retryable(e):
                wait = min(2 ** attempt, 60)
                rotated = client.rotate_key()
                key_note = "，已切备用 key" if rotated else ""
                log(f"[anthropic-http api err {attempt}/{max_retries}] {type(e).__name__}{key_note}，{wait}s 后重试")
                time.sleep(wait)
                continue
            log(f"[anthropic-http api err 放弃] {type(e).__name__}: {(detail or str(e))[:200]}")
            return None
    return None


def call_with_tools(
    client: anthropic.Anthropic | OpenAICompatClient | AnthropicHTTPClient,
    *,
    model: str,
    system: str,
    messages: list[dict],
    tools: list[dict] | None,
    max_tokens: int,
    thinking: bool = True,
    effort: str = "high",
    max_retries: int = 6,
    log=print,
) -> Any | None:


    if isinstance(client, AnthropicHTTPClient):
        return _call_anthropic_http(
            client,
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            thinking=thinking,
            effort=effort,
            max_retries=max_retries,
            log=log,
        )

    if isinstance(client, OpenAICompatClient):


        if _use_responses_style():
            return _call_responses(
                client,
                model=model,
                system=system,
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                effort=effort,
                max_retries=max_retries,
                log=log,
            )
        return _call_openai_compat(
            client,
            model=model,
            system=system,
            messages=messages,
            tools=tools,
            max_tokens=max_tokens,
            max_retries=max_retries,
            log=log,
        )

    kwargs: dict[str, Any] = {
        "model": model, "max_tokens": max_tokens,
        "system": _system_payload(system), "messages": _messages_payload(messages),
    }
    if tools:
        kwargs["tools"] = _anthropic_tools_payload(tools)
    if thinking:
        kwargs.update(_anthropic_thinking_payload(effort))

    for attempt in range(1, max_retries + 1):
        try:
            resp = client.messages.create(**kwargs)
            usage = getattr(resp, "usage", None)
            _record_usage(usage, model)
            return resp
        except anthropic.BadRequestError as e:

            log(f"[api 400 不重试] {str(e)[:300]}")
            return None
        except Exception as e:
            if attempt < max_retries and _is_retryable(e):
                wait = min(2 ** attempt, 60)
                log(f"[api err {attempt}/{max_retries}] {type(e).__name__}, {wait}s 后重试")
                time.sleep(wait)
                continue
            log(f"[api err 放弃] {type(e).__name__}: {str(e)[:200]}")
            return None
    return None
