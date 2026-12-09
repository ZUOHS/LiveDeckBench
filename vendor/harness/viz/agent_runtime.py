from __future__ import annotations

import base64
import json
import os
import re
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))


try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

from agentic import config as acfg
from agentic import tools as atools
from agentic.workspace import install_skills, workspace_path

SKILLS_DIR = str(acfg.SKILLS_DIR)
STUDIO_DIR = HERE / "studio_runs"
SYSTEM_FILE = HERE / "serve" / "dazzle_system_prompt.txt"

HARNESS_SUFFIX = "（请先 read_file skills/dazzle-deck/SKILL.md，按其流程在当前工作区完成，最终产物为 deck.html。）"


CTX_LIMIT = int(os.environ.get("STUDIO_CTX_LIMIT", "120000"))
CTX_HEADROOM = 4000


CTX_WARN = int(os.environ.get("STUDIO_CTX_WARN", "0"))
CTX_WARN_PROMPT = (
    "[系统] 上下文即将接近上限。请尽快收敛：先 render_deck --all 做一次全局复审"
    "（vision_analyze 看 contact_sheet），修掉明显问题后用一段文字收尾，不要再开新话题。")
PER_TURN_MAX_TOKENS = int(os.environ.get("STUDIO_MAX_TOKENS", "40960"))
MAX_TURNS = int(os.environ.get("STUDIO_MAX_TURNS", "130"))
TOOL_RESULT_CAP = 8000
IMAGE_TOKENS = 1024


MAX_HEALS = int(os.environ.get("STUDIO_MAX_HEALS", "4"))
NUDGE_PROMPT = ("[系统] 请继续按 SKILL.md 流程推进：用工具实际产出/修改文件（write_file/edit/bash 渲染/"
                "vision_analyze 自检），不要只用文字描述你打算做什么。deck.html 完成并自检通过后，"
                "再用一段文字收尾。")


TEMPERATURE = float(os.environ.get("STUDIO_TEMPERATURE", "0.3"))
TOP_P = float(os.environ.get("STUDIO_TOP_P", "0.95"))
TOP_K = int(os.environ.get("STUDIO_TOP_K", "20"))
REPETITION_PENALTY = float(os.environ.get("STUDIO_REP_PENALTY", "1.05"))

_IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif")


def _load_base_system() -> str:


    full = SYSTEM_FILE.read_text(encoding="utf-8")
    base = full.split("</IMPORTANT>", 1)[-1].strip() if "</IMPORTANT>" in full else full.strip()
    if not base.startswith("你是一位顶级前端工程师"):
        raise RuntimeError(f"BASE_SYSTEM 自检失败：开头不符（{SYSTEM_FILE}）")
    return base


_STUDIO_BASH_DESC = (
    "在当前对话工作区目录下执行 shell 命令（操作被限制在本工作区内，越界写/删会被拒绝）。\n"
    "渲染 deck：python skills/dazzle-deck/scripts/render_deck.py deck.html shots/ --page N|--all\n"
    "除渲染外，还可用文件处理命令编辑/排查 deck.html，例如 sed、awk、grep、mv、cp、rm、touch、"
    "cat、head、tail、wc、find、diff 等——在大单文件 HTML 上用 sed/awk 批量改写常比 edit 精确匹配更稳。"
    "渲染后用 vision_analyze 看 PNG。禁止网络/安装/提权/系统级破坏性命令。")


_STUDIO_BASH_DESC_WEB = (
    "在当前对话工作区目录下执行 shell 命令（操作被限制在本工作区内，越界写/删会被拒绝）。\n"
    "渲染 deck：python skills/dazzle-deck/scripts/render_deck.py deck.html shots/ --page N|--all\n"
    "除渲染外，还可用文件处理命令编辑/排查 deck.html，例如 sed、awk、grep、mv、cp、rm、touch、"
    "cat、head、tail、wc、find、diff 等——在大单文件 HTML 上用 sed/awk 批量改写常比 edit 精确匹配更稳。"
    "渲染后用 vision_analyze 看 PNG。\n"
    "★联网只走 web_search / web_fetch 两个工具。**不要在 bash 里自己发 HTTP 请求**"
    "（curl/wget 会被拒；用 python 的 urllib/requests 自己写抓取脚本同样不受支持，反复重试只会白烧轮次）。"
    "禁止安装/提权/系统级破坏性命令。")


def _web_declared() -> bool:


    return (os.environ.get("ENABLE_WEB", "0") != "0"
            and bool(os.environ.get("SERPER_API_KEY", "").strip()))


def _image_gen_declared() -> bool:


    return os.environ.get("ENABLE_IMAGE_GEN", "1") != "0" and bool(os.environ.get("OPENAI_API_KEY"))


def _openai_tools() -> list[dict]:


    out = []
    for t in atools.agent_tools(enable_image_gen=_image_gen_declared(),
                                enable_web=_web_declared()):
        desc = t.get("description", "")
        if t["name"] == "bash":


            desc = _STUDIO_BASH_DESC_WEB if _web_declared() else _STUDIO_BASH_DESC
        out.append({"type": "function", "function": {
            "name": t["name"], "description": desc,
            "parameters": t.get("input_schema", {"type": "object", "properties": {}})}})
    return out


BASE_SYSTEM = _load_base_system()
OPENAI_TOOLS = _openai_tools()

_RE_THINK = re.compile(r"<think>.*?</think>", re.S)
_RE_TOOLCALL = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def _narration(content: str) -> str:

    s = _RE_TOOLCALL.sub("", _RE_THINK.sub("", content or ""))
    return s.strip()


class StudioAgent:


    def __init__(self, ws: str, enable_image_gen: bool):
        self.ws = os.path.abspath(ws)
        self.sub_dir = os.path.join(self.ws, "_trace", "agent")
        os.makedirs(os.path.join(self.sub_dir, "images"), exist_ok=True)
        self.render_script = acfg.RENDER_SCRIPT_REL
        self.bash_timeout = acfg.BASH_TIMEOUT_S
        self.max_vision_edge = acfg.MAX_VISION_EDGE


        self.bash_relaxed = True
        self.enable_image_gen = enable_image_gen
        self.img_base = os.environ.get("OPENAI_BASE_URL", acfg.OPENAI_BASE_URL).rstrip("/")
        self.img_key = os.environ.get("OPENAI_API_KEY", "")
        self.image_model = os.environ.get("IMAGE_MODEL", acfg.IMAGE_MODEL)
        self.img_n = 0
        self.view_n = 0

    def safe(self, path):
        return workspace_path(self.ws, path)

    def read_path(self, path):
        return self.safe(path)


def _link_skills(ws: str):
    return install_skills(ws, SKILLS_DIR)


def _page_from_render(cmd: str):
    m = re.search(r"--page\s+(\d+)", cmd or "")
    if m:
        return int(m.group(1))
    if "--all" in (cmd or ""):
        return "all"
    return None


def friendly(name: str, args: dict):
    path = (args.get("path") or "")
    if name == "read_file":
        if "SKILL.md" in path:
            return "📖", "阅读 dazzle 设计手册"
        if "references/" in path:
            return "📖", f"查阅参考资料（{os.path.basename(path)}）"
        if path.endswith("deck.html"):
            return "🔍", "回看 deck 代码"
        return "📖", f"读取 {path or '文件'}"
    if name == "write_file":
        if path.endswith("plan.md"):
            return "🧭", "规划 deck 结构"
        if path.endswith("deck.html"):
            return "🎨", "搭建 deck 骨架"
        if path.startswith("assets/"):
            return "💾", f"写入素材 {os.path.basename(path)}"
        return "📝", f"写入 {path or '文件'}"
    if name == "edit":
        if path.endswith("deck.html"):
            return "✏️", "编写 / 调整页面"
        return "✏️", f"编辑 {path or '文件'}"
    if name == "bash":
        p = _page_from_render(args.get("command", ""))
        if p == "all":
            return "📸", "渲染全部页面"
        if p:
            return "📸", f"渲染第 {p} 页"
        return "⚙️", "执行命令"
    if name == "vision_analyze":
        return "👀", "检查页面渲染效果"
    if name == "image_generate":
        return "🖼️", "生成配图素材"
    return "•", name


_LOCK = threading.Lock()
_CONVS = {}
_APPEND_LOCK = threading.Lock()
_SEQ = {}


def _conv_dir(conv_id: str) -> Path:
    return STUDIO_DIR / conv_id


def _events_path(conv_id: str) -> Path:
    return _conv_dir(conv_id) / "events.jsonl"


def _meta_path(conv_id: str) -> Path:
    return _conv_dir(conv_id) / "meta.json"


def _messages_path(conv_id: str) -> Path:
    return _conv_dir(conv_id) / "messages.json"


def _append_event(conv_id: str, ev: dict):
    with _APPEND_LOCK:
        if conv_id not in _SEQ:
            p = _events_path(conv_id)
            _SEQ[conv_id] = sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0
        _SEQ[conv_id] += 1

        ev = {"seq": _SEQ[conv_id], "conv_id": conv_id, "ts": time.time(), **ev}
        with open(_events_path(conv_id), "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
            f.flush()


def _read_meta(conv_id: str) -> dict:
    try:
        return json.loads(_meta_path(conv_id).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_meta(conv_id: str, meta: dict):
    _meta_path(conv_id).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def list_conversations():
    out = []
    if STUDIO_DIR.is_dir():
        for d in STUDIO_DIR.iterdir():
            if not d.is_dir():
                continue
            meta = _read_meta(d.name)
            if not meta:
                continue
            out.append({"conv_id": d.name, "title": meta.get("title") or "未命名",
                        "created": meta.get("created"), "updated": meta.get("updated"),
                        "model_key": meta.get("model_key") or "", "model_label": meta.get("model_label") or "",
                        "status": _CONVS.get(d.name, {}).get("status") or meta.get("status") or "idle"})
    out.sort(key=lambda x: x.get("updated") or "", reverse=True)
    return out


def _reconcile_orphaned():


    if not STUDIO_DIR.is_dir():
        return
    n = 0
    for d in STUDIO_DIR.iterdir():
        if not d.is_dir() or d.name in _CONVS:
            continue
        meta = _read_meta(d.name)
        if meta.get("status") == "running":
            meta["status"] = "interrupted"
            _write_meta(d.name, meta)
            n += 1
    if n:
        print(f"[studio] 启动自愈：{n} 个被中断的对话标为 interrupted")


def read_events(conv_id: str):
    p = _events_path(conv_id)
    evs = []
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                evs.append(json.loads(ln))
            except Exception:
                pass
    return evs


def _save_messages(conv_id: str, messages):
    _messages_path(conv_id).write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
    _touch(conv_id)


def _touch(conv_id: str, status: str | None = None):
    meta = _read_meta(conv_id)
    meta["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if status:
        meta["status"] = status
    _write_meta(conv_id, meta)


def _est_tokens(messages) -> int:
    n = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            n += len(c) // 3
        elif isinstance(c, list):
            for part in c:
                if part.get("type") == "text":
                    n += len(part.get("text", "")) // 3
                elif part.get("type") == "image_url":
                    n += IMAGE_TOKENS
        reasoning = m.get("reasoning_content")
        if isinstance(reasoning, str):
            n += len(reasoning) // 3
        for tc in (m.get("tool_calls") or []):
            n += len(json.dumps(tc, ensure_ascii=False)) // 3
    return n


IMG_MODE = os.environ.get("STUDIO_IMG_MODE", "swift_images")


def _img_to_data_uri(url: str) -> str:
    if url.startswith("data:") or url.startswith("http"):
        return url
    try:
        with open(url, "rb") as f:
            return "data:image/png;base64," + base64.b64encode(f.read()).decode()
    except Exception:
        return url


IMG_OUT_OF_TOOL = os.environ.get("STUDIO_IMG_OUT_OF_TOOL_MSG", "0").strip().lower() in {
    "1", "true", "yes", "on",
}
_IMG_HANDOFF_TEXT = "（上一次工具调用返回的图像如下）"


def _prep_for_send(messages, img_mode=None):


    img_mode = img_mode or IMG_MODE
    out, images = [], []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        if img_mode == "openai_url":
            nc = []
            for part in c:
                if part.get("type") == "image_url":
                    u = (part.get("image_url") or {}).get("url", "")
                    nc.append({"type": "image_url", "image_url": {"url": _img_to_data_uri(u)}})
                else:
                    nc.append(part)
            if IMG_OUT_OF_TOOL and m.get("role") == "tool" and any(
                p.get("type") == "image_url" for p in nc
            ):


                texts = [p.get("text", "") for p in nc if p.get("type") == "text" and p.get("text")]
                imgs = [p for p in nc if p.get("type") == "image_url"]
                head = "\n".join(texts) or "（图像已返回，见下一条消息）"
                out.append({**m, "content": head})
                out.append({"role": "user",
                            "content": [{"type": "text", "text": _IMG_HANDOFF_TEXT}] + imgs})
                continue
            out.append({**m, "content": nc})
        else:
            parts = []
            for part in c:
                if part.get("type") == "text":
                    parts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    images.append((part.get("image_url") or {}).get("url", ""))
                    parts.append("<image>")
            out.append({**m, "content": "\n".join(p for p in parts if p)})
    return out, images


def _stream_completion(vllm_url, model, messages, max_tokens, on_delta, img_mode=None):


    img_mode = img_mode or IMG_MODE
    send_msgs, images = _prep_for_send(messages, img_mode)
    kimi_k3 = model.strip().lower() == "kimi-k3"
    strict_openai = os.environ.get("VLLM_OPENAI_COMPAT_STRICT", "0") == "1"
    body = {
        "model": model,
        "messages": [{"role": "system", "content": BASE_SYSTEM}] + send_msgs,
        "tools": OPENAI_TOOLS,
        "tool_choice": "auto",
        "stream": True,
    }
    if strict_openai or model.strip().lower().startswith("gpt-"):
        body["stream_options"] = {"include_usage": True}
    if kimi_k3:
        body["max_completion_tokens"] = max_tokens
        body["reasoning_effort"] = "max"
    else:
        body["max_tokens"] = max_tokens
        body["temperature"] = TEMPERATURE
        body["top_p"] = TOP_P
    if not strict_openai and not kimi_k3:
        body["top_k"] = TOP_K
        body["repetition_penalty"] = REPETITION_PENALTY
    if images:
        body["images"] = images
    if img_mode == "openai_url" and not strict_openai and not kimi_k3:
        enable_thinking = os.environ.get("VLLM_ENABLE_THINKING", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    url = vllm_url.rstrip("/") + "/chat/completions"
    last_err = None
    headers = {"Accept": "text/event-stream"}
    api_key = (
        os.environ.get("VLLM_API_KEY")
        or os.environ.get("QWEN35_27B_API_KEY")
        or os.environ.get("QWEN_API_KEY")
        or os.environ.get("KIMI_API_KEY")
    )
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(3):
        content = []
        reasoning = []
        tc_acc = {}
        got_byte = False
        usage = {}
        try:
            with requests.post(url, json=body, stream=True, timeout=(60, 1800),
                               headers=headers) as r:
                r.raise_for_status()


                for wire_line in r.iter_lines(decode_unicode=False):
                    raw = wire_line.decode("utf-8") if isinstance(wire_line, bytes) else wire_line
                    got_byte = True
                    if not raw or not raw.startswith("data:"):
                        continue
                    data = raw[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except Exception:
                        continue
                    raw_usage = obj.get("usage")
                    if isinstance(raw_usage, dict):
                        usage = {
                            key: int(value)
                            for key, value in raw_usage.items()
                            if isinstance(value, (int, float)) and not isinstance(value, bool)
                        }
                    delta = ((obj.get("choices") or [{}])[0]).get("delta") or {}
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                    if delta.get("content"):
                        content.append(delta["content"])
                        if on_delta:
                            on_delta(delta["content"])
                    for tc in (delta.get("tool_calls") or []):
                        idx = tc.get("index", 0)
                        e = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                        if tc.get("id"):
                            e["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            e["name"] = fn["name"]
                        if fn.get("arguments"):
                            e["arguments"] += fn["arguments"]
            calls = []
            for idx in sorted(tc_acc):
                e = tc_acc[idx]
                if not e["name"]:
                    continue
                try:
                    args = json.loads(e["arguments"]) if e["arguments"].strip() else {}
                except Exception:
                    args = {}
                calls.append({"id": e["id"] or f"call_{idx}", "name": e["name"], "arguments": args})
            return "".join(content), calls, "".join(reasoning), usage
        except Exception as e:
            last_err = e
            if got_byte or attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise last_err if last_err else RuntimeError("stream failed")


def _deck_url(conv_id: str, ws: str):
    return f"/studio/static/{conv_id}/deck.html" if os.path.exists(os.path.join(ws, "deck.html")) else None


def _render_n_pages(ws: str):
    for sub in ("shots", "_accept_shots"):
        rj = os.path.join(ws, sub, "render.json")
        if os.path.exists(rj):
            try:
                return json.loads(open(rj, encoding="utf-8").read()).get("n_pages")
            except Exception:
                pass
    return None


def _run_one_tool(agent: StudioAgent, conv_id: str, call: dict, emit) -> dict:


    name, args, cid = call["name"], call.get("arguments") or {}, call["id"]
    icon, label = friendly(name, args)
    emit("tool_call", {"name": name, "args": args, "icon": icon, "label": label})

    try:
        res = atools.dispatch(agent, name, args)
    except Exception as e:
        res = f"{name} 崩溃: {e}"


    if isinstance(res, dict) and "image_b64" in res:
        agent.view_n += 1
        rel = os.path.join("images", f"view_{agent.view_n:02d}.png")
        abspath = os.path.join(agent.sub_dir, rel)
        try:
            with open(abspath, "wb") as f:
                f.write(base64.b64decode(res["image_b64"]))
        except Exception:
            abspath = None
        summary = res.get("summary", "")
        shot_url = f"/studio/static/{conv_id}/_trace/agent/images/{os.path.basename(rel)}"
        emit("vision", {"path": args.get("path"), "prompt": args.get("prompt"),
                        "img_url": shot_url, "label": label, "icon": icon})
        content = [{"type": "text", "text": summary or "（已查看截图）"}]
        if abspath:
            content.append({"type": "image_url", "image_url": {"url": os.path.abspath(abspath)}})
        return {"role": "tool", "tool_call_id": cid, "content": content}

    text = str(res)[:TOOL_RESULT_CAP]

    if name == "bash" and "render_deck.py" in str(args.get("command", "")) and not text.startswith("bash 错误"):
        page = _page_from_render(args.get("command", ""))
        emit("page_rendered", {"page": (page if isinstance(page, int) else None),
                               "n_pages": _render_n_pages(agent.ws),
                               "deck_url": _deck_url(conv_id, agent.ws),
                               "slide": (page if isinstance(page, int) else None)})
    if name in ("write_file", "edit") and str(args.get("path", "")).endswith("deck.html"):
        emit("deck_update", {"deck_url": _deck_url(conv_id, agent.ws), "n_pages": _render_n_pages(agent.ws)})


    ok = not str(text).startswith(("bash 错误", f"{name} 错误", f"{name} 崩溃"))
    emit("tool_result", {"name": name, "ok": ok, "excerpt": text, "icon": icon, "label": label})
    return {"role": "tool", "tool_call_id": cid, "content": text or "(no output)"}


def _assistant_message(content, calls, reasoning_content="", kimi_k3=False):
    am = {"role": "assistant", "content": content if content else (None if kimi_k3 else "")}
    if kimi_k3 and reasoning_content:
        am["reasoning_content"] = reasoning_content
    if calls:
        am["tool_calls"] = [{"id": c["id"], "type": "function",
                             "function": {"name": c["name"],
                                          "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                            for c in calls]
    return am


def _run_loop(conv_id: str, vllm_url: str, model: str, enable_image_gen: bool, img_mode: str = ""):
    ws = str(_conv_dir(conv_id))
    _link_skills(ws)
    agent = StudioAgent(ws, enable_image_gen)

    def emit(kind, payload):
        _append_event(conv_id, {"kind": kind, **payload})

    messages = json.loads(_messages_path(conv_id).read_text(encoding="utf-8"))

    try:
        imgs = os.listdir(os.path.join(agent.sub_dir, "images"))
        agent.view_n = len([x for x in imgs if x.startswith("view_")])
    except Exception:
        pass

    heals = 0
    did_render_all = False
    last_tool_signature = None
    repeated_tool_count = 0
    ctx_warned = False
    kimi_k3 = model.strip().lower() == "kimi-k3"
    try:
        for turn in range(MAX_TURNS):
            if _CONVS.get(conv_id, {}).get("stop"):
                emit("done", {"status": "stopped", "reason": "用户停止"})
                _touch(conv_id, status="stopped")
                return
            est_in = _est_tokens(messages)


            if CTX_WARN and not ctx_warned and est_in >= CTX_WARN:
                if messages and messages[-1].get("role") in ("tool", "user"):
                    messages.append({"role": "user", "content": CTX_WARN_PROMPT})
                    ctx_warned = True
                    est_in = _est_tokens(messages)
                    emit("note", {"text": f"上下文水位 {est_in} ≥ CTX_WARN({CTX_WARN})，已注入收敛提示"})
            max_tok = max(2000, min(PER_TURN_MAX_TOKENS, CTX_LIMIT - est_in - CTX_HEADROOM))
            emit("turn_start", {"turn": turn})

            def on_delta(chunk):
                emit("assistant_delta", {"text": chunk})

            try:
                content, calls, reasoning_content, usage = _stream_completion(vllm_url, model, messages, max_tok, on_delta, img_mode)
                emit("model_usage", {"turn": turn, "usage": usage})
            except Exception as e:
                emit("error", {"message": f"模型调用失败：{type(e).__name__}: {str(e)[:300]}"})
                emit("done", {"status": "error", "reason": "model_call_failed"})
                _touch(conv_id, status="error")
                return

            narration = _narration(content)
            am = _assistant_message(
                content if kimi_k3 else narration,
                calls,
                reasoning_content,
                kimi_k3=kimi_k3,
            )
            messages.append(am)

            if not calls:

                if did_render_all or heals >= MAX_HEALS:
                    emit("final", {"text": narration or content.strip()})
                    emit("done", {"status": "completed", "reason": "text_response"})
                    _touch(conv_id, status="completed")
                    _save_messages(conv_id, messages)
                    return
                heals += 1
                if narration:
                    emit("assistant_text", {"text": narration})
                emit("note", {"text": f"继续按流程推进（提示 {heals}/{MAX_HEALS}）"})
                messages.append({"role": "user", "content": NUDGE_PROMPT})
                _save_messages(conv_id, messages)
                continue

            heals = 0
            if narration:
                emit("assistant_text", {"text": narration})

            repeat_hint = False
            for c in calls:
                args = c.get("arguments") or {}
                signature = (c["name"], json.dumps(args, ensure_ascii=False, sort_keys=True))
                if signature == last_tool_signature:
                    repeated_tool_count += 1
                else:
                    last_tool_signature = signature
                    repeated_tool_count = 1
                if repeated_tool_count >= 5:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": c["id"],
                        "content": "连续重复相同工具调用且无写入或编辑进展，本次会话已停止。",
                    })
                    emit("done", {
                        "status": "no_progress_repeat",
                        "reason": "连续 5 次相同工具调用且无写入/编辑进展",
                    })
                    _touch(conv_id, status="no_progress_repeat")
                    _save_messages(conv_id, messages)
                    return
                repeat_hint = repeat_hint or repeated_tool_count == 2
                if c["name"] == "bash" and _page_from_render((c.get("arguments") or {}).get("command", "")) == "all":
                    did_render_all = True
                tmsg = _run_one_tool(agent, conv_id, c, emit)
                messages.append(tmsg)
                if c["name"] in ("write_file", "edit") and not str(tmsg.get("content", "")).startswith(
                    ("write_file 错误", "edit 错误", "write_file 崩溃", "edit 崩溃")
                ):
                    last_tool_signature = None
                    repeated_tool_count = 0
                    repeat_hint = False
            if repeat_hint:
                messages.append({
                    "role": "user",
                    "content": "你已连续两次执行完全相同的工具调用，且中间没有写入或编辑进展。请停止重复，立即换一种方法继续。",
                })
            _save_messages(conv_id, messages)
        else:
            emit("done", {"status": "max_turns", "reason": f"到达 max_turns({MAX_TURNS})"})
            _touch(conv_id, status="max_turns")
    finally:
        with _LOCK:
            st = _CONVS.get(conv_id)
            if st:
                st["status"] = _read_meta(conv_id).get("status") or "idle"


def send_message(conv_id, message: str, vllm_url: str, model: str, enable_image_gen: bool = True,
                 model_key: str = "", model_label: str = "", img_mode: str = "") -> str:
    message = (message or "").strip()
    if not message:
        raise ValueError("message 不能为空")
    new = conv_id is None or not _conv_dir(conv_id).is_dir()
    if new:
        conv_id = uuid.uuid4().hex[:16]
        _conv_dir(conv_id).mkdir(parents=True, exist_ok=True)
        _write_meta(conv_id, {"title": message[:40], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                              "updated": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running",
                              "model_key": model_key, "model_label": model_label})
        messages = [{"role": "user", "content": f"{message}\n\n{HARNESS_SUFFIX}"}]
        _save_messages(conv_id, messages)
        _append_event(conv_id, {"kind": "user", "text": message, "first": True})
    else:
        messages = json.loads(_messages_path(conv_id).read_text(encoding="utf-8"))
        messages.append({"role": "user", "content": message})
        _save_messages(conv_id, messages)
        _append_event(conv_id, {"kind": "user", "text": message, "first": False})
        _touch(conv_id, status="running")

    with _LOCK:
        st = _CONVS.get(conv_id)
        if st and st.get("thread") and st["thread"].is_alive():
            raise RuntimeError("该会话正在生成中，请等当前任务完成")
        th = threading.Thread(target=_run_loop, args=(conv_id, vllm_url, model, enable_image_gen, img_mode), daemon=True)
        _CONVS[conv_id] = {"status": "running", "thread": th, "stop": False}
        th.start()
    return conv_id


def stop_conversation(conv_id: str):
    with _LOCK:
        if conv_id in _CONVS:
            _CONVS[conv_id]["stop"] = True


def conversation_active(conv_id: str) -> bool:
    st = _CONVS.get(conv_id)
    return bool(st and st.get("thread") and st["thread"].is_alive())


def delete_conversation(conv_id: str) -> dict:

    import shutil
    if conversation_active(conv_id):
        return {"error": "该会话正在生成中，请先停止再删除"}
    d = _conv_dir(conv_id)
    base = STUDIO_DIR.resolve()
    target = d.resolve()
    if base != target.parent or not target.is_dir():
        return {"error": "会话不存在"}
    try:
        shutil.rmtree(target)
    except Exception as e:
        return {"error": f"删除失败：{e}"}
    with _LOCK:
        _CONVS.pop(conv_id, None)
    with _APPEND_LOCK:
        _SEQ.pop(conv_id, None)
    return {"ok": True}


_reconcile_orphaned()
