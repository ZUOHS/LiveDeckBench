#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from io import BytesIO
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)


DECK_W, DECK_H = 1280, 720
DEVICE_SCALE = 1
MAX_PAGES = 40
SETTLE_MS = 1500
NAV_SETTLE_MS = 900
NAV_CHECK_MS = 200

EARLY_MS = 500
FINAL_EXTRA_MS = 2100

LIVE_EXTRA_MS = 600
GOTO_TIMEOUT_MS = 30000
NETWORKIDLE_TIMEOUT_MS = 8000
SCREENSHOT_TIMEOUT_MS = 60000


PHASH_SAME_THRESH = 6.0
BLANK_STD_THRESH = 3.0
MAX_CONSOLE_ERRORS = 20


MOTION_GRID = 64
MOTION_CELL_EPS = 4
MOTION_MIN_CELLS = 5


def ensure_browser_libs() -> None:


    candidates = []
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        candidates.append(str(Path(prefix) / "lib"))
    pwdeps = Path.home() / "pwdeps" / "lib"
    if pwdeps.is_dir():
        candidates.append(str(pwdeps))
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    parts = [p for p in cur.split(":") if p]
    for libdir in candidates:
        if libdir not in parts:
            parts.insert(0, libdir)
    if parts:
        os.environ["LD_LIBRARY_PATH"] = ":".join(parts)


    if not Path("/etc/fonts/fonts.conf").exists() and "FONTCONFIG_FILE" not in os.environ:
        if prefix and (Path(prefix) / "etc/fonts/fonts.conf").exists():
            os.environ["FONTCONFIG_FILE"] = str(Path(prefix) / "etc/fonts/fonts.conf")


def chromium_executable_path() -> str | None:


    candidates: list[Path] = []
    for key in ("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", "PLAYWRIGHT_CHROMIUM_EXECUTABLE"):
        value = os.environ.get(key, "").strip()
        if value:
            candidates.append(Path(value))
    root_value = os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "").strip()
    if root_value:
        root = Path(root_value)
        candidates.extend(sorted(root.glob("chromium-*/chrome-linux*/chrome"), reverse=True))
        candidates.extend(
            sorted(
                root.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
                reverse=True,
            )
        )
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    return None


_ACTIVE_SIGNAL_JS = r"""
() => {
  const sel = '.slide,[data-slide]';
  let els = [...document.querySelectorAll(sel)];
  els = els.filter(e => {
    const r = e.getBoundingClientRect();
    return r.width >= window.innerWidth * 0.5 && r.height >= window.innerHeight * 0.5;
  });
  const total = els.length;
  if (total === 0) return "-1:0";
  for (let i = 0; i < total; i++) {
    const c = (els[i].className && els[i].className.baseVal !== undefined)
      ? els[i].className.baseVal : (els[i].className || '');
    if (/(^|[\s_-])(active|current|is-active|selected|on|visible|show)([\s_-]|$)/i.test(c))
      return i + ":" + total;
  }
  let best = -1, bo = -1;
  els.forEach((e, i) => {
    const s = getComputedStyle(e);
    if (s.display === 'none' || s.visibility === 'hidden') return;
    const o = parseFloat(s.opacity || '1');
    if (o > bo) { bo = o; best = i; }
  });
  return best + ":" + total;
}
"""


def _img_stats(png_bytes: bytes) -> tuple[float, tuple]:

    from PIL import Image

    im = Image.open(BytesIO(png_bytes)).convert("L").resize((16, 16))
    px = list(im.getdata())
    n = len(px)
    mean = sum(px) / n
    var = sum((p - mean) ** 2 for p in px) / n
    return var ** 0.5, tuple(px)


def _block_diff(a: tuple, b: tuple) -> float:

    if not a or not b or len(a) != len(b):
        return 999.0
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _motion_blocks(png_bytes: bytes) -> tuple:

    from PIL import Image

    im = Image.open(BytesIO(png_bytes)).convert("L").resize((MOTION_GRID, MOTION_GRID))
    return tuple(im.getdata())


def _moving_cells(a: tuple, b: tuple) -> int:

    if not a or not b or len(a) != len(b):
        return -1
    return sum(1 for x, y in zip(a, b) if abs(x - y) >= MOTION_CELL_EPS)


def _parse_sig(sig: str) -> tuple[int, int]:
    try:
        i, t = sig.split(":")
        return int(i), int(t)
    except Exception:
        return -1, 0


class DeckRenderer:


    def __init__(self, html_path: Path, out_dir: Path, motion_check: bool = True) -> None:
        self.html_path = html_path
        self.out_dir = out_dir
        self.motion_check = motion_check
        self.console_errors: list[str] = []
        self.rendered_this_run: set[int] = set()
        self.meta: dict = {
            "deck": str(html_path),
            "w": DECK_W, "h": DECK_H,
            "mode": "", "nav": "",
            "n_pages": 0,
            "pages": [],
            "console_errors": [],
            "static_pages": [],
            "blank_pages": [],
            "notes": "",
        }
        self._pw = None
        self._browser = None
        self._page = None


    def start(self) -> None:
        ensure_browser_libs()
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        launch_kwargs = {
            "headless": True,
            "args": [
                "--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage",
                "--use-gl=swiftshader", "--enable-unsafe-swiftshader",
            ],
        }
        chromium_path = chromium_executable_path()
        if chromium_path:
            launch_kwargs["executable_path"] = chromium_path
        self._browser = self._pw.chromium.launch(**launch_kwargs)
        ctx = self._browser.new_context(
            viewport={"width": DECK_W, "height": DECK_H},
            device_scale_factor=DEVICE_SCALE,
            ignore_https_errors=True,
            bypass_csp=True,
        )
        self._page = ctx.new_page()
        self._page.set_default_timeout(GOTO_TIMEOUT_MS)
        self._page.on("console", self._on_console)
        self._page.on("pageerror", self._on_pageerror)

    def close(self) -> None:
        for closer in (lambda: self._browser.close(), lambda: self._pw.stop()):
            try:
                closer()
            except Exception:
                pass

    def _on_console(self, msg) -> None:
        try:
            if msg.type == "error":
                self._record_error(f"console: {msg.text[:300]}")
            elif msg.type in ("log","warn","info"):
                self._record_error(f"console.{msg.type}: {msg.text[:300]}")
        except Exception:
            pass

    def _on_pageerror(self, exc) -> None:
        self._record_error(f"pageerror: {str(exc)[:300]}")

    def _record_error(self, text: str) -> None:
        if text not in self.console_errors and len(self.console_errors) < MAX_CONSOLE_ERRORS:
            self.console_errors.append(text)


    def _load(self, query: str = "") -> None:

        url = self.html_path.resolve().as_uri() + query
        self._page.goto(url, wait_until="domcontentloaded", timeout=GOTO_TIMEOUT_MS)
        try:
            self._page.wait_for_load_state("networkidle", timeout=NETWORKIDLE_TIMEOUT_MS)
        except Exception:
            pass
        self._page.set_default_timeout(SCREENSHOT_TIMEOUT_MS)

        try:
            self._page.evaluate("() => window.dispatchEvent(new Event('resize'))")
        except Exception:
            pass

    def _grab(self) -> tuple[bytes, str, float, tuple]:
        png = self._page.screenshot(clip={"x": 0, "y": 0, "width": DECK_W, "height": DECK_H})
        sig = self._page.evaluate(_ACTIVE_SIGNAL_JS)
        std, blocks = _img_stats(png)
        return png, sig, std, blocks

    def _signal(self) -> tuple[int, int]:
        try:
            return _parse_sig(self._page.evaluate(_ACTIVE_SIGNAL_JS))
        except Exception:
            return -1, 0


    def _sample_page(self, already_waited_ms: int = 0) -> dict:


        if not self.motion_check:
            remain = max(0, EARLY_MS + FINAL_EXTRA_MS - already_waited_ms)
            self._page.wait_for_timeout(remain)
            png, _sig, std, blocks = self._grab()
            return {"png": png, "std": std, "blocks": blocks,
                    "entrance_cells": None, "live_cells": None}


        self._page.wait_for_timeout(max(0, EARLY_MS - already_waited_ms))
        early_png = self._page.screenshot(clip={"x": 0, "y": 0, "width": DECK_W, "height": DECK_H})

        self._page.wait_for_timeout(FINAL_EXTRA_MS)
        png, _sig, std, blocks = self._grab()

        self._page.wait_for_timeout(LIVE_EXTRA_MS)
        live_png = self._page.screenshot(clip={"x": 0, "y": 0, "width": DECK_W, "height": DECK_H})
        final_m = _motion_blocks(png)
        return {
            "png": png, "std": std, "blocks": blocks,
            "entrance_cells": _moving_cells(_motion_blocks(early_png), final_m),
            "live_cells": _moving_cells(final_m, _motion_blocks(live_png)),
        }


    def render_page(self, n: int) -> list[Path]:
        self.meta["mode"] = f"page:{n}"
        nav = "jump"
        self._load(f"?slide={n}")
        self._page.wait_for_timeout(250)
        idx, total = self._signal()
        waited = 250
        if not (idx == n - 1 and total >= n):

            nav = "keys-fallback"
            print(f"[nav] deck 未实现 ?slide=N 直跳契约（信号 idx={idx} total={total}，期望 {n - 1}）；"
                  f"已 fallback 按键翻页。请按 dazzle-deck 契约在导航控制器中支持 URL 参数 slide。",
                  file=sys.stderr)
            self._load()
            self._page.wait_for_timeout(SETTLE_MS)
            for _ in range(n - 1):
                self._page.keyboard.press("ArrowRight")
                self._page.wait_for_timeout(NAV_SETTLE_MS)
            idx2, _total2 = self._signal()
            if idx2 >= 0 and idx2 != n - 1:
                print(f"[nav] fallback 翻页后信号 idx={idx2}，与目标页 {n - 1} 不符，截图可能不是第 {n} 页。",
                      file=sys.stderr)
            waited = NAV_SETTLE_MS if n > 1 else SETTLE_MS
        self.meta["nav"] = nav

        s = self._sample_page(already_waited_ms=waited)
        out = self.out_dir / f"page_{n:02d}.png"
        out.write_bytes(s["png"])
        self._add_page_meta(n, out, s)
        self.meta["n_pages"] = max(self.meta["n_pages"], n)
        return [out]


    def render_all(self) -> list[Path]:
        self.meta["mode"] = "all"
        self._load()

        samples: list[dict] = [self._sample_page(already_waited_ms=0)]
        idx0, total0 = self._signal()
        use_signal = idx0 >= 0 and total0 > 1
        self.meta["nav"] = "keys+signal" if use_signal else "keys+phash"

        seen_idx: set[int] = {idx0} if use_signal else set()
        seen_blocks: list[tuple] = [samples[0]["blocks"]]
        prev_idx = idx0
        prev_blocks = samples[0]["blocks"]

        while len(samples) < MAX_PAGES:
            advanced = False
            cur_sig = ""
            waited = 0
            for key in ("ArrowRight", "Space", "PageDown"):
                self._page.keyboard.press(key)
                if use_signal:

                    self._page.wait_for_timeout(NAV_CHECK_MS)
                    waited = NAV_CHECK_MS
                    cur_sig = self._page.evaluate(_ACTIVE_SIGNAL_JS)
                    ci = _parse_sig(cur_sig)[0]
                    if ci >= 0 and ci != prev_idx:
                        advanced = True
                        break
                else:
                    self._page.wait_for_timeout(NAV_SETTLE_MS)
                    waited = NAV_SETTLE_MS
                    cur_sig = self._page.evaluate(_ACTIVE_SIGNAL_JS)
                    quick = self._page.screenshot(
                        clip={"x": 0, "y": 0, "width": DECK_W, "height": DECK_H})
                    _, qb = _img_stats(quick)
                    if _block_diff(prev_blocks, qb) >= PHASH_SAME_THRESH:
                        advanced = True
                        break
            if not advanced:
                break
            cur_idx = _parse_sig(cur_sig)[0]
            s = self._sample_page(already_waited_ms=waited)
            if use_signal:
                if cur_idx in seen_idx:
                    break
                seen_idx.add(cur_idx)
                prev_idx = cur_idx
            else:
                if any(_block_diff(b, s["blocks"]) < PHASH_SAME_THRESH for b in seen_blocks):
                    break
                seen_blocks.append(s["blocks"])
            samples.append(s)
            prev_blocks = s["blocks"]


        paths: list[Path] = []
        for i, s in enumerate(samples, start=1):
            out = self.out_dir / f"page_{i:02d}.png"
            out.write_bytes(s["png"])
            self._add_page_meta(i, out, s)
            paths.append(out)
        self.meta["n_pages"] = len(paths)
        if total0 > 1 and total0 != len(paths):
            self._note(f"sig_total={total0} != captured={len(paths)}")
        if len(paths) >= MAX_PAGES:
            self._note("hit_max_pages(nav_nonconverge)")

        sheet = self._contact_sheet(paths)
        if sheet:
            paths.append(sheet)
        return paths

    def _add_page_meta(self, n: int, png_path: Path, s: dict) -> None:
        self.rendered_this_run.add(n)
        blank = s["std"] < BLANK_STD_THRESH
        static = (
            s["entrance_cells"] is not None
            and 0 <= s["entrance_cells"] < MOTION_MIN_CELLS
            and 0 <= s["live_cells"] < MOTION_MIN_CELLS
        )
        self.meta["pages"].append({
            "page": n, "png": str(png_path), "blank": blank,
            "entrance_cells": s["entrance_cells"], "live_cells": s["live_cells"],
            "static": static,
        })
        if blank:
            self.meta["blank_pages"].append(n)
        if static:
            self.meta["static_pages"].append(n)

    def _contact_sheet(self, paths: list[Path]) -> Path | None:
        try:
            from PIL import Image, ImageDraw

            thumb_w, thumb_h = 320, 180
            cols = min(4, max(1, len(paths)))
            rows = math.ceil(len(paths) / cols)
            sheet = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (24, 24, 24))
            draw = ImageDraw.Draw(sheet)
            for i, p in enumerate(paths):
                im = Image.open(p).convert("RGB").resize((thumb_w, thumb_h))
                x, y = (i % cols) * thumb_w, (i // cols) * thumb_h
                sheet.paste(im, (x, y))
                draw.rectangle([x, y, x + 34, y + 18], fill=(0, 0, 0))
                draw.text((x + 6, y + 3), f"{i + 1:02d}", fill=(255, 255, 255))
            out = self.out_dir / "contact_sheet.png"
            sheet.save(out)
            return out
        except Exception as e:
            self._note(f"contact_sheet failed: {type(e).__name__}")
            return None

    def _note(self, text: str) -> None:
        self.meta["notes"] = (self.meta["notes"] + "; " if self.meta["notes"] else "") + text


    def finalize(self) -> None:
        self.meta["console_errors"] = self.console_errors

        manifest = self.out_dir / "render.json"
        if self.meta["mode"].startswith("page:") and manifest.exists():
            try:
                old = json.loads(manifest.read_text(encoding="utf-8"))
                kept = [p for p in old.get("pages", [])
                        if p["page"] not in {q["page"] for q in self.meta["pages"]}]
                self.meta["pages"] = sorted(kept + self.meta["pages"], key=lambda p: p["page"])
                self.meta["n_pages"] = max(self.meta["n_pages"], old.get("n_pages", 0))
                old_errs = [e for e in old.get("console_errors", []) if e not in self.console_errors]
                self.meta["console_errors"] = (old_errs + self.console_errors)[:MAX_CONSOLE_ERRORS]
                self.meta["blank_pages"] = sorted({p["page"] for p in self.meta["pages"] if p["blank"]})
                self.meta["static_pages"] = sorted(
                    {p["page"] for p in self.meta["pages"] if p.get("static")})
            except Exception:
                pass
        manifest.write_text(json.dumps(self.meta, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    global MOTION_MIN_CELLS
    ap = argparse.ArgumentParser(description="渲染单 HTML deck 为逐页 PNG")
    ap.add_argument("deck", help="deck.html 路径")
    ap.add_argument("out_dir", help="截图输出目录（render.json 也写在这里）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--page", type=int, help="渲染第 N 页（1-based），优先 ?slide=N 直跳")
    g.add_argument("--all", action="store_true", help="按键翻页渲染全部页 + contact sheet")
    ap.add_argument("--no-motion-check", action="store_true", help="关闭三帧动态采样（更快）")
    ap.add_argument("--motion-min-cells", type=int, default=MOTION_MIN_CELLS,
                    help=f"变化格数 < 此值视为无运动（默认 {MOTION_MIN_CELLS}/4096）")
    args = ap.parse_args()
    MOTION_MIN_CELLS = args.motion_min_cells

    html_path = Path(args.deck)
    if not html_path.exists():
        print(f"deck 不存在: {html_path}", file=sys.stderr)
        return 2
    if args.page is not None and args.page < 1:
        print(f"--page 必须 >= 1，收到 {args.page}", file=sys.stderr)
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    r = DeckRenderer(html_path, out_dir, motion_check=not args.no_motion_check)
    try:
        r.start()
        paths = r.render_page(args.page) if args.page is not None else r.render_all()
    except Exception as e:
        print(f"渲染失败: {type(e).__name__}: {str(e)[:300]}", file=sys.stderr)
        r.finalize()
        return 1
    finally:
        r.close()
    r.finalize()

    if not paths:
        print("一页都没截到（deck 打不开或无内容）", file=sys.stderr)
        return 1


    for err in r.console_errors:
        print(f"[console] {err}")
    for p in r.meta["pages"]:
        if p["page"] not in r.rendered_this_run:
            continue
        if p.get("static"):
            print(f"[static] page {p['page']}: entrance_cells={p['entrance_cells']} "
                  f"live_cells={p['live_cells']} — 本页无可见动态（若是有意的静帧设计可忽略）")
        if p.get("blank"):
            print(f"[blank] page {p['page']}: 近纯色/空白页")
    for p in paths:
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
