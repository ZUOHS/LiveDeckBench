from __future__ import annotations

import base64
import inspect
import json
import os
import re
import shlex
import subprocess
from html import unescape as _html_unescape

import requests

IMG_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


_BASH_BLACKLIST = re.compile(
    r"\b(curl|wget|pip|pip3|conda|npm|yarn|apt|apt-get|yum|sudo|ssh|scp|rsync|nc|telnet|"
    r"systemctl|kill|pkill|reboot|shutdown|mkfs|dd|chmod\s+777|chown)\b"
    r"|rm\s+-rf\s+/|>\s*/etc|:\(\)\s*\{")


_BASH_ALLOW_FIRST = ("python", "python3", "ls", "cat", "head", "tail", "find", "echo", "mkdir", "wc", "grep")


_BASH_ALLOW_FIRST_RELAXED = _BASH_ALLOW_FIRST + (
    "sed", "awk", "mv", "cp", "rm", "touch", "sort", "uniq", "diff", "tr", "cut",
    "tee", "printf", "basename", "dirname", "pwd", "cd", "true", "test")

_BASH_WRITE_CMDS = {"mv", "cp", "rm", "touch", "tee", "mkdir", "sed", "awk"}

_BASH_WRITE_BY_ARG = {"mv", "cp", "rm", "touch", "mkdir", "tee", "rmdir", "ln", "install", "rsync"}

_REDIR_RE = re.compile(r">>?\s*['\"]?([^\s'\";|&<>]+)")

_SEG_SPLIT_RE = re.compile(r"\|\||&&|[;|&\n]")


def read_file(agent, path, offset=1, limit=500):


    if os.path.splitext(path)[1].lower() in IMG_EXT:
        return f"read_file 错误：'{path}' 是图片，请用 vision_analyze 查看。"
    fp = agent.read_path(path)
    if os.path.isdir(fp):
        entries = sorted(os.listdir(fp))
        if not entries:
            return f"{path}/ (空目录)"
        listing = [e + ("/" if os.path.isdir(os.path.join(fp, e)) else "") for e in entries]
        return f"{path}/ 下的条目：\n" + "\n".join(listing)
    with open(fp, encoding="utf-8") as f:
        all_lines = f.read().splitlines()
    total = len(all_lines)
    start = max(1, int(offset or 1))
    lim = int(limit or 500)
    sel = all_lines[start - 1:start - 1 + lim]
    numbered = "\n".join(f"{start + i}|{ln}" for i, ln in enumerate(sel))
    CAP = 7800
    if len(numbered) > CAP:
        cut = numbered[:CAP].rsplit("\n", 1)[0]
        last = start + cut.count("\n")
        numbered = cut + f"\n\n[… 截断：已显示第 {start}–{last} 行（共 {total} 行）；续读 offset={last + 1}]"
    return numbered


def write_file(agent, path, content):
    fp = agent.safe(path)
    os.makedirs(os.path.dirname(fp) or fp, exist_ok=True)
    with open(fp, "w", encoding="utf-8") as f:
        f.write(content)
    return f"已写入 {len(content.encode())} 字节到 {path}"


def edit(agent, path, old_string, new_string, replace_all=False):
    fp = agent.safe(path)
    with open(fp, encoding="utf-8") as f:
        s = f.read()
    n = s.count(old_string)
    if n == 0:
        return f"edit 错误：在 {path} 里找不到 old_string"
    if n > 1 and not replace_all:
        return f"edit 错误：old_string 出现了 {n} 次（不唯一）；确认要全改请传 replace_all=true"
    with open(fp, "w", encoding="utf-8") as f:
        f.write(s.replace(old_string, new_string))
    return f"已编辑 {path}"


_SKILLS_WRITE_RE = re.compile(
    r"""open\s*\(\s*[^)]*skills/[^)]*['"][waxr]\+?['"]"""
    r"""|\.write(?:_text|_bytes)?\s*\([^)]*skills/"""
    r"""|shutil\.(?:copy\w*|move)\s*\([^,]*,\s*[^)]*skills/"""
    r"""|os\.(?:remove|unlink|rename|replace|rmdir|makedirs|mkdir)\s*\([^)]*skills/"""
    r"""|Path\s*\([^)]*skills/[^)]*\)\s*\.\s*(?:write\w*|unlink|rename|replace|mkdir|touch)"""
    r"""|shutil\.rmtree\s*\([^)]*skills/""",
    re.S,
)


def _skills_path_vars(body):


    names = set()
    for m in re.finditer(r"""(\w+)\s*=\s*f?['"]([^'"]*skills/[^'"]*)['"]""", body):
        names.add(m.group(1))

    for m in re.finditer(r"""(\w+)\s*=\s*(?:Path|os\.path\.join)\s*\([^)]*skills[^)]*\)""", body):
        names.add(m.group(1))
    return names


def _writes_to_skills(body):


    if _SKILLS_WRITE_RE.search(body):
        return True

    for _v in _skills_path_vars(body):
        if re.search(r"""open\s*\(\s*%s\s*,\s*['"][wax]\+?['"]""" % re.escape(_v), body) \
           or re.search(r"\b%s\s*\.\s*(?:write\w*|unlink|rename|replace|touch|mkdir)\s*\(" % re.escape(_v), body) \
           or re.search(r"\bos\.(?:remove|unlink|rename|replace)\s*\(\s*%s\b" % re.escape(_v), body) \
           or re.search(r"\bshutil\.(?:copy\w*|move)\s*\([^,]*,\s*%s\b" % re.escape(_v), body) \
           or re.search(r"\bshutil\.rmtree\s*\(\s*%s\b" % re.escape(_v), body):
            return True

    if re.search(r"\b(?:write|write_text|write_bytes|truncate|unlink|rmtree|chmod)\b", body) \
            and re.search(r"skills", body):

        for m in re.finditer(r"""open\s*\(\s*([^,)]+)\s*,\s*['"]([waxr]\+?)['"]""", body):
            tgt = m.group(1)
            if "skills/" in tgt:
                return True
        for m in re.finditer(r"""(?:Path\s*\(\s*([^)]+)\)|([\w.]+))\s*\.\s*write\w*\s*\(""", body):
            tgt = (m.group(1) or m.group(2) or "")
            if "skills" in tgt:
                return True
        return False
    return False


def _extract_inline_python(cmd):


    bodies = []

    for m in re.finditer(r"\bpython3?\b[^\n;|&]*?<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", cmd):
        tag = m.group(2)
        rest = cmd[m.end():]
        end = re.search(r"^[ \t]*" + re.escape(tag) + r"[ \t]*$", rest, re.M)
        bodies.append(rest[:end.start()] if end else rest)

    for m in re.finditer(r"\bpython3?\b(?:\s+-[A-Za-z]\w*)*\s+-c\s+(['\"])", cmd):
        q = m.group(1)
        rest = cmd[m.end():]
        i = rest.find(q)
        bodies.append(rest[:i] if i >= 0 else rest)
    if not bodies and re.search(
            r"\bpython3?\b(?:(?:\s+-[A-Za-z]\w*)*\s+-c\b|[^\n;|&]*?<<)", cmd):
        bodies.append(cmd)
    return bodies


def _bash_path_guard(agent, cmd):


    ws = os.path.realpath(agent.ws)


    _inline_bodies = _extract_inline_python(cmd)
    if _inline_bodies:
        skills_abs = os.path.realpath(os.path.join(ws, "skills"))
        for _body in _inline_bodies:


            if ("skills" in _body or skills_abs in _body) and _writes_to_skills(_body):
                return "bash 错误：skills 目录只读；禁止通过内联 Python 读取后改写共享 skill。"

    def _inside(p):
        full = p if os.path.isabs(p) else os.path.join(ws, p)
        rp = os.path.realpath(full)
        return rp == ws or rp.startswith(ws + os.sep)

    def _toks(seg):
        try:
            return shlex.split(seg)
        except Exception:
            return seg.split()


    for target in _REDIR_RE.findall(cmd):
        if not _inside(target):
            return f"bash 错误：禁止写到工作区外 '{target}'（只能在当前对话工作区内操作）。"


    for seg in _SEG_SPLIT_RE.split(cmd):
        toks = _toks(seg)
        if not toks:
            continue
        c0 = os.path.basename(toks[0])
        if c0 == "cd":
            for t in toks[1:]:
                if not t.startswith("-") and not _inside(t):
                    return f"bash 错误：禁止 cd 到工作区外 '{t}'。"
            continue
        is_write = c0 in _BASH_WRITE_BY_ARG or (c0 in ("sed", "perl") and any(
            t == "-i" or t.startswith("-i") for t in toks[1:])) or (
            c0 == "find" and any(f in toks for f in ("-delete", "-exec", "-execdir", "-fprint", "-fprintf")))
        if not is_write:
            continue
        for t in toks[1:]:
            if t.startswith("-"):
                continue
            looks_path = ("/" in t) or (".." in t) or os.path.exists(os.path.join(ws, t))
            if looks_path and not _inside(t):
                return (f"bash 错误：'{c0}' 不能操作工作区外的路径 '{t}'"
                        f"（只能在当前对话工作区内操作）。")
    return None


def bash(agent, command, timeout=None):


    if not isinstance(command, str) or not command.strip():
        return "bash 错误：command 不能为空"
    cmd = command.strip()
    relaxed = bool(getattr(agent, "bash_relaxed", False))
    if _BASH_BLACKLIST.search(cmd):
        return ("bash 错误：命令含被禁止的操作（网络/安装/提权/破坏性）。bash 只用于跑 "
                "render_deck.py 渲染、ls/查看 assets。")
    allow = _BASH_ALLOW_FIRST_RELAXED if relaxed else _BASH_ALLOW_FIRST
    first = cmd.split()[0] if cmd.split() else ""
    if first not in allow:
        if relaxed:
            return (f"bash 错误：不允许的命令 '{first}'。可用：{', '.join(allow)}。"
                    f"仅限在当前对话工作区内操作。")
        return (f"bash 错误：不允许的命令 '{first}'。bash 仅用于：渲染 "
                f"`python {agent.render_script} deck.html shots/ --page N|--all`、ls/查看 assets。")
    if relaxed:
        guard_err = _bash_path_guard(agent, cmd)
        if guard_err:
            return guard_err
    to = int(timeout) if timeout else agent.bash_timeout
    try:
        r = subprocess.run(command, shell=True, cwd=agent.ws,
                           capture_output=True, text=True, timeout=to)
    except subprocess.TimeoutExpired:
        return f"bash 错误：命令超过 {to}s 超时"
    except Exception as e:
        return f"bash 错误：{e}"
    out = (r.stdout or "")
    if r.stderr:
        out += ("\n[stderr] " + r.stderr)
    out = out.strip()
    return out[:8000] if out else f"(命令完成，退出码 {r.returncode}，无输出)"


def vision_analyze(agent, path, prompt=None):

    fp = agent.read_path(path)
    if not os.path.exists(fp) or os.path.isdir(fp):
        return f"vision_analyze 错误：没有这张图 {path}"
    try:
        import io

        from PIL import Image
        with Image.open(fp) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = agent.max_vision_edge / max(w, h)
            if scale < 1:
                im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            data = buf.getvalue()
    except ImportError:
        with open(fp, "rb") as f:
            data = f.read()
    except Exception as e:
        return (f"vision_analyze 错误：{path} 不是可解析的图片（{type(e).__name__}）。"
                f"只能看 PNG/JPG；deck 页请先渲染："
                f"python {agent.render_script} deck.html shots/ --page N")
    return {"image_b64": base64.b64encode(data).decode(), "media_type": "image/png",
            "path": os.path.relpath(fp, agent.ws), "summary": f"正在查看 {path}。"}


def image_generate(agent, prompt, aspect_ratio="16:9", out_path=None):

    if not getattr(agent, "enable_image_gen", False):
        return "image_generate 不可用（本批次未启用生图）。一切视觉请用 SVG/Canvas/CSS 代码绘制。"
    size = {"16:9": "1536x1024", "9:16": "1024x1536", "4:3": "1536x1024",
            "3:4": "1024x1536", "1:1": "1024x1024"}.get(aspect_ratio, "1536x1024")
    try:
        d = requests.post(f"{agent.img_base}/images/generations",
                          headers={"Authorization": f"Bearer {agent.img_key}",
                                   "Content-Type": "application/json"},
                          json={"model": agent.image_model, "prompt": prompt, "size": size, "n": 1},
                          timeout=180).json()
    except Exception as e:
        return f"image_generate 错误：{e}"
    if "data" not in d or not d["data"]:
        return f"image_generate 错误：{json.dumps(d, ensure_ascii=False)[:200]}"
    it = d["data"][0]
    if it.get("b64_json"):
        data = base64.b64decode(it["b64_json"])
    elif it.get("url"):
        try:
            data = requests.get(it["url"], timeout=120).content
        except Exception as e:
            return f"image_generate 错误：下载图片失败 {e}"
    else:
        return "image_generate 错误：没有返回图片"
    rel = None
    if out_path:
        name = os.path.basename(str(out_path)).strip()
        if name:
            if not name.lower().endswith(".png"):
                name += ".png"
            rel = f"assets/{name}"
    if rel is None:
        agent.img_n += 1
        rel = f"assets/img_{agent.img_n:02d}.png"
    os.makedirs(agent.safe("assets"), exist_ok=True)
    with open(agent.safe(rel), "wb") as f:
        f.write(data)
    return rel


def web_search(agent, query, limit=5):


    key = os.environ.get("SERPER_API_KEY", "").strip()
    if not key:
        return "web_search 错误：本环境未配置检索后端，该工具无法返回结果。"
    if not isinstance(query, str) or not query.strip():
        return "web_search 错误：query 必须是非空字符串。"
    try:
        n = max(1, min(int(limit or 5), 10))
    except (TypeError, ValueError):
        n = 5
    try:
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={"X-API-KEY": key, "Content-Type": "application/json"},
            json={"q": query.strip(), "num": n},
            timeout=45)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return f"web_search 错误：{type(e).__name__}: {e}"
    rows = [{"title": it.get("title"), "url": it.get("link"),
             "source": it.get("source"), "snippet": it.get("snippet")}
            for it in data.get("organic", [])[:n]]
    box = data.get("answerBox") or {}
    if box.get("answer") or box.get("snippet"):
        rows.insert(0, {"title": box.get("title"), "url": box.get("link"),
                        "source": "answerBox", "snippet": box.get("answer") or box.get("snippet")})
    if not rows:
        return f"web_search：'{query}' 没有结果。"

    return json.dumps(rows, ensure_ascii=False, indent=2)


def web_fetch(agent, url, char_limit=7000):


    if not isinstance(url, str) or not url.strip().startswith(("http://", "https://")):
        return "web_fetch 错误：url 必须以 http:// 或 https:// 开头。"
    try:
        cap = max(1000, min(int(char_limit or 7000), 7000))
    except (TypeError, ValueError):
        cap = 7000
    try:
        resp = requests.get(
            url.strip(),
            headers={"User-Agent": "Mozilla/5.0 (compatible; DazzleDeckResearch/1.0)"},
            timeout=45)
        resp.raise_for_status()
    except Exception as e:
        return f"web_fetch 错误：{type(e).__name__}: {e}"
    ctype = resp.headers.get("content-type", "")
    if ctype and ("html" not in ctype and "text" not in ctype
                  and "json" not in ctype and "xml" not in ctype):
        return (f"web_fetch 错误：'{url}' 不是可读文本响应（content-type: {ctype}）。"
                f"本工具只返回网页文本，不下载文件或图片。")
    text = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", resp.text)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = _html_unescape(re.sub(r"\s+", " ", text)).strip()
    if not text:
        return f"web_fetch：'{url}' 抽不出正文（页面可能靠前端 JS 渲染），换个来源。"
    if len(text) > cap:
        return (text[:cap] + f"\n\n[已截断：全文约 {len(text)} 字符，只给前 {cap} 字符；"
                             f"本工具没有翻页，需要更多就调大 char_limit（上限 7000）或抓更具体的页面]")
    return text


_READ = {
    "name": "read_file",
    "description": ("读文件内容（只读文本；图片用 vision_analyze）。输出带行号 'LINE_NUM|CONTENT'，"
                    "用 offset/limit 分页（默认从第 1 行起、最多 500 行）。可读工作区文件，也可读 "
                    "skills/dazzle-deck/ 下的 SKILL.md 与 references。路径是目录时返回条目清单（相当于 ls，"
                    "可查看 assets/）。单次输出过长会在行边界截断并提示总行数与续读 offset——"
                    "读大文件（如填了很多页的 deck.html）务必按提示用 offset 续读到读全，"
                    "不要以为第一次就读到了文件末尾。"),
    "input_schema": {"type": "object", "required": ["path"], "properties": {
        "path": {"type": "string", "description": "文件或目录路径（相对工作区）"},
        "offset": {"type": "number", "description": "起始行(1 开始，默认 1)", "default": 1},
        "limit": {"type": "number", "description": "最多读多少行(默认 500)", "default": 500}}},
}
_WRITE = {
    "name": "write_file",
    "description": "把内容写入文件；不存在则创建，存在则覆盖，自动建父目录。用于写 plan.md 与 deck.html 骨架。",
    "input_schema": {"type": "object", "required": ["path", "content"], "properties": {
        "path": {"type": "string", "description": "文件路径(相对工作区)"},
        "content": {"type": "string", "description": "要写入的内容"}}},
}
_EDIT = {
    "name": "edit",
    "description": "把文件里一段精确字符串替换为新字符串。old_string 必须精确匹配且唯一，除非 replace_all=true。逐页填充 deck.html 的主力工具。",
    "input_schema": {"type": "object", "required": ["path", "old_string", "new_string"], "properties": {
        "path": {"type": "string", "description": "要编辑的文件路径"},
        "old_string": {"type": "string", "description": "要替换的精确文本"},
        "new_string": {"type": "string", "description": "替换后的文本"},
        "replace_all": {"type": "boolean", "description": "是否替换全部出现(默认 false)"}}},
}
_BASH = {
    "name": "bash",
    "description": ("在工作区目录下执行命令。**仅用于渲染 deck 与查看产物**：\n"
                    "  python skills/dazzle-deck/scripts/render_deck.py deck.html shots/ --page N   # 渲染第 N 页\n"
                    "  python skills/dazzle-deck/scripts/render_deck.py deck.html shots/ --all     # 全部页 + contact_sheet\n"
                    "成功时 stdout 末行是 PNG 路径，告警以 [console]/[static]/[blank]/[nav] 前缀打在前面；"
                    "渲染元数据写 shots/render.json。渲染后用 vision_analyze 看 PNG。也可 ls 查看 assets/。"
                    "禁止网络/安装/危险命令。"),
    "input_schema": {"type": "object", "required": ["command"], "properties": {
        "command": {"type": "string", "description": "shell 命令（限渲染脚本 / ls / 查看 assets）"}}},
}
_VISION = {
    "name": "vision_analyze",
    "description": "查看一张图片（render 产出的页截图或 contact_sheet）：返回像素让你看见它，检查溢出/遮挡/占位/破图/豆腐块/对比/入场动画是否到最终态。先渲后看，只读代码不算自检。",
    "input_schema": {"type": "object", "required": ["path"], "properties": {
        "path": {"type": "string", "description": "图片路径，如 shots/page_03.png 或 shots/contact_sheet.png"},
        "prompt": {"type": "string", "description": "可选：想重点看什么"}}},
}
_IMAGE_GEN = {
    "name": "image_generate",
    "description": ("生成照片/插画类配图（实物/地点/风光/食物/文物/人物场景等代码画不出的真实素材）。"
                    "**严禁用于图表/数据可视化/抽象概念/几何装饰/图标/UI**——这些用 SVG/Canvas/CSS 画。"
                    "prompt 必须带本 deck 的色板词（如 'deep navy and muted gold palette, low saturation, "
                    "editorial photography, no text, no watermark'）。返回 assets/ 下的路径。"),
    "input_schema": {"type": "object", "required": ["prompt"], "properties": {
        "prompt": {"type": "string", "description": "生成描述（务必含色板/质感/no text）"},
        "aspect_ratio": {"type": "string", "enum": ["16:9", "4:3", "1:1", "3:4", "9:16"],
                         "description": "宽高比，默认 16:9"},
        "out_path": {"type": "string", "description": "可选保存文件名，如 assets/hero.png"}}},
}

_WEB_SEARCH = {
    "name": "web_search",
    "description": ("联网检索：返回 JSON 数组 [{title,url,source,snippet}]。用于核实你不确定的外部事实"
                    "（数据、年份、专有名词、规格）。**引用了哪条就把它的 url 记进笔记**。\n"
                    "  · limit 1-10（默认 5），越界/非法值自动夹紧而非报错；命中直接答案时会额外前插一条 "
                    "source=\"answerBox\"，所以数组可能比 limit 多一条。\n"
                    "  · snippet 只是摘要片段，要读全文把它的 url 交给 web_fetch。\n"
                    "  · **严禁把网页上的图片 URL 放进 deck**，图片一律来自工作区。\n"
                    "  · 45s 超时；失败返回 'web_search 错误：...' 字符串且不重试，无结果返回提示行。"),
    "input_schema": {"type": "object", "required": ["query"], "properties": {
        "query": {"type": "string", "description": "检索词；查具体事实，别泛泛搜"},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10,
                  "description": "返回条数 1-10，默认 5", "default": 5}}},
}
_WEB_FETCH = {
    "name": "web_fetch",
    "description": ("抓取网页正文：去掉 script/style 与全部标签、把连续空白压成一个空格后返回纯文本。"
                    "用于核实 web_search 结果里的关键来源，或读一个明确给你的 URL，够用就停。\n"
                    "  · 只接受 http:// 和 https://；按 Content-Type 判定可读性，PDF/二进制会被拒。\n"
                    "  · 标题/列表/表格/段落与链接目标都会丢失，结果是一整段连续文本；"
                    "纯前端 JS 渲染的页面可能抽不到正文。\n"
                    "  · 最多返回 char_limit 个字符（默认 7000，夹紧到 1000-7000），超长会附截断提示。"
                    "**没有翻页/偏移参数**，7000 字符之后的内容拿不到。\n"
                    "  · 45s 超时；超时/TLS 失败/非 2xx 都以错误字符串返回，不抛异常，不缓存。"),
    "input_schema": {"type": "object", "required": ["url"], "properties": {
        "url": {"type": "string", "description": "要抓取的 URL"},
        "char_limit": {"type": "integer", "minimum": 1000, "maximum": 7000,
                       "description": "返回正文字符数上限，默认 7000（夹紧到 1000-7000）",
                       "default": 7000}}},
}

BUILTINS = {
    "read_file": read_file, "write_file": write_file, "edit": edit, "bash": bash,
    "vision_analyze": vision_analyze, "image_generate": image_generate,
    "web_search": web_search, "web_fetch": web_fetch,
}
_ALL_SCHEMAS = {s["name"]: s for s in (
    _READ, _WRITE, _EDIT, _BASH, _VISION, _WEB_SEARCH, _WEB_FETCH, _IMAGE_GEN)}


def agent_tools(enable_image_gen: bool = True, enable_web: bool = False) -> list[dict]:


    names = ["read_file", "write_file", "edit", "bash", "vision_analyze"]
    if enable_web:
        names += ["web_search", "web_fetch"]
    if enable_image_gen:
        names.append("image_generate")
    return [_ALL_SCHEMAS[n] for n in names]


def dispatch(agent, name, args):
    fn = BUILTINS.get(name)
    if not fn:
        return f"未知工具 {name}"
    if not isinstance(args, dict):
        return f"{name} 错误：参数必须是 JSON 对象"

    params = list(inspect.signature(fn).parameters.values())[1:]
    valid = {p.name for p in params}
    required = [p.name for p in params if p.default is inspect.Parameter.empty]
    missing = [r for r in required if r not in args]
    if missing:
        return (f"{name} 错误：缺少必填参数 {missing}。该工具参数：{sorted(valid)}。补齐后重试。")
    unknown = [k for k in args if k not in valid]
    clean = {k: v for k, v in args.items() if k in valid}
    try:
        res = fn(agent, **clean)
    except Exception as e:
        return f"{name} 错误：{type(e).__name__}: {e}"
    if unknown and isinstance(res, str):
        return f"{res}（忽略了未知参数 {unknown}，请检查参数名）"
    return res
