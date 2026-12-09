from __future__ import annotations

import base64
import glob
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from . import config as acfg
from . import model_call, tools
from .workspace import install_skills, workspace_path

SKILLS_DIR = str(acfg.SKILLS_DIR)

CONTINUE_PROMPT = "[系统] 你上一条回复被长度限制截断了。从断点处继续，不要重复前面的内容。"
NUDGE_PROMPT = "请继续：要么调用一个工具推进，要么给出你的最终文字答复。"
CTX_WARN_PROMPT = ("[系统] 上下文即将接近上限。请尽快进入全局复审（render --all 看 contact_sheet），"
                   "处理掉剩余硬伤后用一段文字收尾，不要再开新页的大改。")
CTX_FORCE_PROMPT = "[系统] 上下文已满，必须立即收尾：用一段简短文字总结这份 deck（页数/风格/遗留问题），不要再调用工具。"


BASE_SYSTEM = """\
你是一位顶级前端工程师与视觉设计师，追求 Awwwards 级的视觉表现力，为打动人而生：默认把每一份产物都做到视觉惊艳、有氛围、有记忆点，同时排版严谨、内容真实。

工作方式：
- 先理解任务。本任务有专门技能：先 `read_file skills/dazzle-deck/SKILL.md` 弄清流程与契约，再按它执行（渐进式：需要时再 read_file 它引用的 references 文件）。
- **自主推进**，不要向用户提问、不中途停下等确认；自行补齐合理假设，做有品味的决定。
- 用工具**实际产出文件**（plan.md、deck.html），不要只在文字里描述；必须先渲染再看图自检。
- 全部完成后用**一段简短文字**总结收尾——这段文字就是你的最终输出。

可用技能：
- dazzle-deck（`skills/dazzle-deck/SKILL.md`）：生成单 HTML 炫彩演示 deck（1280×720，16:9，键盘翻页，沉浸动效与跨页过渡）。
"""


BASE_SYSTEM = BASE_SYSTEM.rstrip()


def _read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


_CLICHE = ("谢谢聆听", "谢谢观看", "感谢聆听", "感谢观看", "thanks for watching", "thank you for listening")
_RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
_RE_TAG = re.compile(r"<[^>]+>")


def _deck_cliche_hit(deck_path):

    try:
        raw = _read_text(deck_path)
    except Exception:
        return False
    vis = _RE_TAG.sub(" ", _RE_COMMENT.sub(" ", raw)).lower()
    return any(c in vis for c in _CLICHE)


_STUDIO_BASH_DESC = (
    "在当前对话工作区目录下执行 shell 命令（操作被限制在本工作区内，越界写/删会被拒绝）。\n"
    "渲染 deck：python skills/dazzle-deck/scripts/render_deck.py deck.html shots/ --page N|--all\n"
    "除渲染外，还可用文件处理命令编辑/排查 deck.html，例如 sed、awk、grep、mv、cp、rm、touch、"
    "cat、head、tail、wc、find、diff 等——在大单文件 HTML 上用 sed/awk 批量改写常比 edit 精确匹配更稳。"
    "渲染后用 vision_analyze 看 PNG。禁止网络/安装/提权/系统级破坏性命令。")


def _align_bash_desc(schemas: list[dict]) -> list[dict]:

    out = []
    for t in schemas:
        if t.get("name") == "bash":
            t = {**t, "description": _STUDIO_BASH_DESC}
        out.append(t)
    return out


class Agent:
    def __init__(self, sid, ws, initial_user, config):
        self.sid = sid
        self.ws = os.path.abspath(ws)
        self.sub_dir = os.path.join(self.ws, "_trace", "agent")
        os.makedirs(os.path.join(self.sub_dir, "images"), exist_ok=True)
        self.initial_user = initial_user
        self.label = "agent"
        self.cfg = config or {}


        self.enable_image_gen = bool(self.cfg.get("enable_image_gen", acfg.ENABLE_IMAGE_GEN))
        self.img_base = self.cfg.get("openai_base_url", acfg.OPENAI_BASE_URL).rstrip("/")
        self.img_key = os.environ.get("OPENAI_API_KEY", "")
        self.image_model = self.cfg.get("image_model", acfg.IMAGE_MODEL)
        self.img_n = 0
        self.render_script = acfg.RENDER_SCRIPT_REL
        self.bash_timeout = acfg.BASH_TIMEOUT_S
        self.max_vision_edge = acfg.MAX_VISION_EDGE


        self.bash_relaxed = True
        self.tools = _align_bash_desc(
            tools.agent_tools(enable_image_gen=self.enable_image_gen))
        self.system = BASE_SYSTEM


        self.shot_by_tcid = {}
        self.view_n = 0
        self.last_shot = None
        self.n_renders = 0
        self.final_text = ""
        self.exit_reason = None
        self.peak_input_tokens = 0
        self._warned_ctx = False


        self.model = self.cfg.get("model", acfg.ANTHROPIC_MODEL)
        self.max_turns = int(self.cfg.get("max_turns", acfg.MAX_TURNS))
        self.per_turn_max_tokens = int(self.cfg.get("max_tokens", acfg.PER_TURN_MAX_TOKENS))
        self.effort = self.cfg.get("effort", acfg.THINK_EFFORT)
        self.thinking = bool(self.cfg.get("thinking", True))
        self.client = model_call.make_client()

    def log(self, m):
        print(f"[{self.sid}/{self.label}] {m}", flush=True)


    def safe(self, path):
        return workspace_path(self.ws, path)

    def read_path(self, path):
        return self.safe(path)

    def snapshot_inputs(self):
        with open(os.path.join(self.sub_dir, "system_prompt.md"), "w", encoding="utf-8") as f:
            f.write(self.system)
        _write_json(os.path.join(self.sub_dir, "tools.json"), self.tools)
        _write_json(os.path.join(self.sub_dir, "config.json"), {
            "sample_id": self.sid, "task": self.initial_user, "model": self.model,
            "anthropic_base_url": acfg.ANTHROPIC_BASE_URL, "image_model": self.image_model,
            "claude_endpoint": os.environ.get("AGENTIC_CLAUDE_ENDPOINT", "anthropic"),
            "claude_openai_base_url": os.environ.get("CLAUDE_OPENAI_BASE_URL", os.environ.get("OPENAI_BASE_URL", "")),
            "enable_image_gen": self.enable_image_gen, "max_tokens": self.per_turn_max_tokens,
            "max_turns": self.max_turns, "effort": self.effort, "thinking": self.thinking, "pid": os.getpid(),
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    @staticmethod
    def blocks_to_dicts(content):
        out = []
        for b in content:
            if b.type == "text":
                out.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                out.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
            elif b.type == "thinking":
                blk = {"type": "thinking", "thinking": b.thinking}
                sig = getattr(b, "signature", None)
                if sig:
                    blk["signature"] = sig
                out.append(blk)
            elif b.type == "redacted_thinking":
                out.append({"type": "redacted_thinking", "data": b.data})
        return out

    def clean(self, m):

        if not isinstance(m.get("content"), list):
            return m
        c = []
        for x in m["content"]:
            if isinstance(x, dict) and x.get("type") == "tool_result" and isinstance(x.get("content"), list):
                shot = self.shot_by_tcid.get(x.get("tool_use_id"))
                newc = [({"type": "image", "shot": shot}
                         if isinstance(y, dict) and y.get("type") == "image" else y)
                        for y in x["content"]]
                c.append({**x, "content": newc})
            else:
                c.append(x)
        return {**m, "content": c}

    def _clamp_max_tokens(self):

        budget = acfg.TEACHER_CTX_WINDOW - self.peak_input_tokens - acfg.CTX_TOKEN_HEADROOM
        return max(4000, min(self.per_turn_max_tokens, budget))


def _call(agent, messages, with_tools=True):
    return model_call.call_with_tools(
        agent.client, model=agent.model, system=agent.system, messages=messages,
        tools=(agent.tools if with_tools else None), max_tokens=agent._clamp_max_tokens(),
        thinking=agent.thinking, effort=agent.effort, log=agent.log)


def _run_tools(agent, tool_uses, turn, tool_log):

    results = []
    for tu in tool_uses:
        args = tu.input if isinstance(tu.input, dict) else {}
        agent.log(f"🔧 {tu.name}({json.dumps(args, ensure_ascii=False)[:130]})")
        tool_log.append({"turn": turn, "name": tu.name, "args": args})
        try:
            res = tools.dispatch(agent, tu.name, args)
        except Exception as e:
            res = f"{tu.name} 崩溃: {e}"

        if tu.name == "bash" and "render_deck.py" in str(args.get("command", "")) \
                and isinstance(res, str) and not res.startswith("bash 错误"):
            agent.n_renders += 1
            lines = [ln for ln in res.strip().splitlines() if ln.strip().endswith(".png")]
            if lines:
                agent.last_shot = lines[-1].strip()
        if isinstance(res, dict) and "image_b64" in res:
            agent.view_n += 1
            rel = os.path.join("images", f"view_{agent.view_n:02d}.png")
            try:
                with open(os.path.join(agent.sub_dir, rel), "wb") as f:
                    f.write(base64.b64decode(res["image_b64"]))
                agent.shot_by_tcid[tu.id] = rel
            except Exception as e:
                agent.log(f"WARN: 快照图像失败 {e}")
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": [
                {"type": "text", "text": res.get("summary", "")},
                {"type": "image", "source": {"type": "base64",
                                             "media_type": res.get("media_type", "image/png"),
                                             "data": res["image_b64"]}}]})
        else:
            results.append({"type": "tool_result", "tool_use_id": tu.id, "content": str(res)[:8000]})
    return results


def _flush_trace(agent, messages, tool_log):


    try:
        _write_json(os.path.join(agent.sub_dir, "messages.json"), [agent.clean(m) for m in messages])
        _write_json(os.path.join(agent.sub_dir, "tool_log.json"), tool_log)
    except Exception as e:
        agent.log(f"WARN: 轨迹增量落盘失败 {e}")


def run_loop(agent):
    agent.snapshot_inputs()
    messages = [{"role": "user", "content": agent.initial_user}]
    tool_log = []
    heals = 0
    for turn in range(agent.max_turns):
        resp = _call(agent, messages, with_tools=True)
        if resp is None:
            agent.exit_reason = "api_failed"
            agent.log("API 连续失败，放弃")
            break

        in_tok = getattr(getattr(resp, "usage", None), "input_tokens", 0) or 0
        agent.peak_input_tokens = max(agent.peak_input_tokens, in_tok)
        force_ctx = in_tok >= acfg.CTX_FORCE

        messages.append({"role": "assistant", "content": agent.blocks_to_dicts(resp.content)})
        turn_text = ""
        for b in resp.content:
            if b.type == "thinking" and b.thinking.strip():
                agent.log(f"[{turn}] 🧠 {b.thinking.strip()[:120]}")
            if b.type == "text" and b.text.strip():
                agent.log(f"[{turn}] 💬 {b.text.strip()[:160]}")
                turn_text = b.text.strip()
                agent.final_text = turn_text
        tool_uses = [b for b in resp.content if b.type == "tool_use"]

        if not tool_uses:
            if turn_text:
                agent.exit_reason = "text_response"
                agent.log(f"完成于回合 {turn}(stop={resp.stop_reason}, peak_in={agent.peak_input_tokens})")
                break
            if heals < acfg.MAX_HEALS:
                heals += 1
                truncated = resp.stop_reason == "max_tokens"
                agent.log(f"[{turn}] {'被截断' if truncated else '空'}回复，继续({heals}/{acfg.MAX_HEALS})")
                messages.append({"role": "user", "content": CONTINUE_PROMPT if truncated else NUDGE_PROMPT})
                continue
            agent.exit_reason = "empty_giveup"
            agent.log(f"连续退化(空)回复，回合 {turn} 放弃")
            break

        if force_ctx:
            agent.log(f"[{turn}] 上下文达 {in_tok} ≥ {acfg.CTX_FORCE}，强制收尾")
            messages.append({"role": "user", "content": _run_tools(agent, tool_uses, turn, tool_log)})
            break

        tr = _run_tools(agent, tool_uses, turn, tool_log)

        if not agent._warned_ctx and in_tok >= acfg.CTX_WARN:
            agent._warned_ctx = True
            tr.append({"type": "text", "text": CTX_WARN_PROMPT})
            agent.log(f"[{turn}] 上下文达 {in_tok} ≥ {acfg.CTX_WARN}，注入收敛提示")
        messages.append({"role": "user", "content": tr})
        _flush_trace(agent, messages, tool_log)
    else:
        agent.exit_reason = "max_turns"
        agent.log(f"到达 max_turns({agent.max_turns})")


    if agent.exit_reason in ("max_turns", None) and messages and messages[-1]["role"] == "user":
        if agent.exit_reason is None:
            agent.exit_reason = "ctx_forced"
        agent.log("中途耗尽，强制一次去工具的总结")
        messages.append({"role": "user", "content": CTX_FORCE_PROMPT})
        resp = _call(agent, messages, with_tools=False)
        if resp is not None:
            txt = next((b.text.strip() for b in resp.content if b.type == "text" and b.text.strip()), "")
            if txt:
                messages.append({"role": "assistant", "content": agent.blocks_to_dicts(resp.content)})
                agent.final_text = txt
                agent.exit_reason = (agent.exit_reason or "max_turns") + "_summarized"

    finished_clean = agent.exit_reason == "text_response"
    _flush_trace(agent, messages, tool_log)
    agent.log(f"轨迹已写：turns={len(tool_log)} renders={agent.n_renders} exit={agent.exit_reason}")
    return finished_clean


def _query_to_user(seed):

    q = seed["query"] if isinstance(seed, dict) else str(seed)
    return (f"{q}\n\n"
            f"（请先 read_file skills/dazzle-deck/SKILL.md，按其流程在当前工作区完成，最终产物为 deck.html。）")


def _independent_rerender(run_dir, attempts=3):


    deck = os.path.join(run_dir, "deck.html")
    if not os.path.exists(deck):
        return None
    out_dir = os.path.join(run_dir, "_accept_shots")
    rj = os.path.join(out_dir, "render.json")
    env = dict(os.environ)
    best = None
    for attempt in range(1, attempts + 1):
        try:
            subprocess.run(
                [sys.executable, str(acfg.SKILLS_DIR / acfg.SKILL_NAME / "scripts" / "render_deck.py"),
                 "deck.html", "_accept_shots", "--all"],
                cwd=run_dir, env=env, capture_output=True, text=True, timeout=600)
        except Exception:
            pass
        data = None
        if os.path.exists(rj):
            try:
                data = json.loads(_read_text(rj))
            except Exception:
                data = None
        if data and data.get("n_pages", 0) >= 1:
            return data
        best = data
        if attempt < attempts:
            time.sleep(8 * attempt)
    return best


def _accept(agent, run_dir):


    detail = {}
    if agent.exit_reason != "text_response":
        return False, f"未自然收尾(exit={agent.exit_reason})", detail
    deck = os.path.join(run_dir, "deck.html")
    if not os.path.exists(deck) or os.path.getsize(deck) < 500:
        return False, "deck.html 不存在或过小", detail
    if agent.n_renders == 0:
        return False, "从未渲染就收尾", detail
    rj = _independent_rerender(run_dir)
    if rj is None:
        return False, "独立重渲失败（deck 打不开/无产物）", detail
    detail["n_pages"] = rj.get("n_pages", 0)
    detail["static_pages"] = rj.get("static_pages", [])
    detail["console_errors"] = rj.get("console_errors", [])
    detail["blank_pages"] = rj.get("blank_pages", [])
    if rj.get("n_pages", 0) < 1:
        return False, "重渲未捕获任何页", detail
    if rj.get("blank_pages"):
        return False, f"空白/破渲页: {rj['blank_pages']}", detail
    if rj.get("console_errors"):
        return False, f"console error {len(rj['console_errors'])} 条: {rj['console_errors'][:2]}", detail
    if rj.get("n_pages", 0) >= 40:
        return False, "翻页未收敛(hit_max_pages)", detail


    if _deck_cliche_hit(deck):
        return False, "含套话(谢谢聆听族)", detail
    return True, "ok", detail


def _link_skills(run_dir):
    return install_skills(run_dir, SKILLS_DIR)


def run_sample(sample_id, seed, run_dir, config):

    model_call.reset_cost()
    _link_skills(run_dir)
    agent = Agent(sid=sample_id, ws=run_dir, initial_user=_query_to_user(seed), config=config)
    run_loop(agent)
    ok, reason, detail = _accept(agent, run_dir)
    cost = model_call.cost_summary()
    return {
        "status": "completed" if ok else "rejected",
        "reason": reason,
        "exit_reason": agent.exit_reason,
        "n_renders": agent.n_renders,
        "n_views": agent.view_n,
        "peak_input_tokens": agent.peak_input_tokens,
        "cost_usd": round(cost["cost_usd"], 4),
        "model_calls": cost["calls"],
        "usage_summary": cost,
        "accept_detail": detail,
        "pid": os.getpid(),
    }
