from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

from dynamic_eval import config

INIT_SCRIPT = r"""
(() => {
  let _s=0x2545F491;
  Math.random=function(){_s=(_s*1103515245+12345)&0x7fffffff;return _s/0x7fffffff;};
  window.__raf={count:0,ts:[]};
  const _raf=window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame=function(cb){
    return _raf(function(t){
      window.__raf.count++;
      const a=window.__raf.ts; a.push(t); if(a.length>4000)a.shift();
      return cb(t);
    });
  };
  window.__errs=[];
  addEventListener('error',e=>window.__errs.push(String(e.message||e)));
  addEventListener('unhandledrejection',e=>window.__errs.push('rej:'+String(e.reason||'')));
  window.__listeners=[];
  const _add=EventTarget.prototype.addEventListener;
  EventTarget.prototype.addEventListener=function(type,fn,opt){
    try{
      if(['click','mousedown','pointerdown','wheel','mousemove','pointermove','mouseover','mouseenter','input','change','keydown'].indexOf(type)>=0){
        const el=this;
        const r=(el && el.getBoundingClientRect) ? el.getBoundingClientRect() : null;
        if(el && el.setAttribute){
          const attr='data-eval-listeners';
          const types=new Set((el.getAttribute(attr)||'').split(/\s+/).filter(Boolean));
          types.add(type);
          el.setAttribute(attr,[...types].join(' '));
        }
        window.__listeners.push({
          type:type,
          tag:(el.tagName||'').toLowerCase(),
          id:(el.id||''),
          cls:(typeof el.className==='string'?el.className:''),
          text:((el.innerText||el.textContent||'').trim().slice(0,50)),
          bbox:r?[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)]:null
        });
      }
    }catch(_){}
    return _add.call(this,type,fn,opt);
  };
  window.__cls=0;
  try{
    new PerformanceObserver(function(list){
      for(const e of list.getEntries()){ if(!e.hadRecentInput) window.__cls+=e.value; }
    }).observe({type:'layout-shift',buffered:true});
  }catch(_){}
})();
"""

READ_JS = r"""
() => {
  let t='';
  const styleVisible=el=>{let node=el, depth=0;
    while(node&&node.nodeType===1&&depth<40){
      const s=getComputedStyle(node);
      if(s.display==='none'||s.visibility==='hidden'||Number(s.opacity||'1')<=0.05) return false;
      node=node.parentElement; depth++;
    }
    return true;
  };
  const visibleTexts=()=>{
    const out=[]; const seen=new Set();
    const cand=[];
    document.querySelectorAll('h1,h2,h3,h4,h5,h6,p,li,button,a,figcaption,td,th,svg text').forEach(e=>cand.push(e));
    document.querySelectorAll('span,strong,em,small,label,div').forEach(e=>{ if(e.childElementCount===0) cand.push(e); });
    for(const el of cand){
      if(seen.has(el)) continue; seen.add(el);
      if(!styleVisible(el)) continue;
      const r=el.getBoundingClientRect();
      if(r.width<8||r.height<6||r.bottom<0||r.top>innerHeight||r.right<0||r.left>innerWidth) continue;
      const tx=(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim();
      if(tx.length<2||tx.length>180) continue;
      out.push({x:Math.round(r.x), y:Math.round(r.y), w:Math.round(r.width), h:Math.round(r.height), text:tx});
      if(out.length>=90) break;
    }
    out.sort((a,b)=>(a.y-b.y)||(a.x-b.x));
    const parts=[]; const textSeen=new Set();
    for(const item of out){
      const key=item.text.toLowerCase();
      if(textSeen.has(key)) continue;
      textSeen.add(key);
      parts.push(item.text);
      if(parts.join(' | ').length>2200) break;
    }
    return parts.join(' | ');
  };
  const totalPages=Number(window.__dynamicEvalTotalPages||0);
  const vt = visibleTexts();
  t = vt || ((document.body&&document.body.innerText)||'');
  const re=/(\d{1,2})\s*[\/／]\s*(\d{1,2})/g;
  const matches=[];
  let m;
  while((m=re.exec(t)) && matches.length<80){
    const a=Number(m[1]), b=Number(m[2]);
    if(a>=1 && b>=1 && a<=99 && b<=99) matches.push([a,b]);
  }
  let ind=null;
  if(matches.length){
    if(totalPages){
      const exact=matches.filter(x=>x[1]===totalPages && x[0]>=1 && x[0]<=totalPages);
      if(exact.length) ind=exact[exact.length-1];
    }
    if(!ind){
      const sane=matches.filter(x=>x[0]<=x[1] && x[1]<=50);
      ind=sane.length?sane[sane.length-1]:matches[matches.length-1];
    }
  }
  const slideCandidates=[...document.querySelectorAll('.slide,[data-slide],section')].filter(el=>{
    const r=el.getBoundingClientRect();
    return r.width>innerWidth*.45&&r.height>innerHeight*.45;
  });
  const activeSlides=slideCandidates.filter(el=>{
    const s=getComputedStyle(el),r=el.getBoundingClientRect();
    const cls=typeof el.className==='string'?el.className:'';
    return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||1)>.05
      &&r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth
      &&(/(^|\s)active(\s|$)/i.test(cls)||el.getAttribute('aria-hidden')!=='true');
  });
  const activeSlide=activeSlides.length===1?activeSlides[0]:null;
  const slideKey=el=>({
    id:el.id||'',
    data_slide:el.getAttribute('data-slide')||'',
    index:slideCandidates.indexOf(el)+1,
    identity_reliable:el.matches('.slide,[data-slide]')
  });
  const activeSlideKey=activeSlide?slideKey(activeSlide):null;
  const activeSlideCandidates=activeSlides.map(slideKey);
  return {
    t: performance.now(),
    textLen: t.length,
    visibleText: visibleTexts(),
    raf:(window.__raf&&window.__raf.count)||0,
    canvas: document.querySelectorAll('canvas').length,
    errs:(window.__errs?window.__errs.length:0),
    cls:(window.__cls||0),
    ind,
    activeSlide:activeSlideKey,
    activeSlideCandidates
  };
}
"""


def page_identity_changed(before: Dict[str, Any], after: Optional[Dict[str, Any]]) -> bool:

    if not after:
        return False
    before_slide = before.get("activeSlide") or {}
    after_slide = after.get("activeSlide") or {}
    before_reliable = bool(before_slide.get("identity_reliable") or before_slide.get("data_slide"))
    after_reliable = bool(after_slide.get("identity_reliable") or after_slide.get("data_slide"))
    if before_reliable and after_reliable:
        return before_slide != after_slide
    before_ind, after_ind = before.get("ind") or [], after.get("ind") or []
    return bool(before_ind and after_ind and before_ind[0] != after_ind[0])


def is_context_destroyed_error(exc: BaseException) -> bool:


    message = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in message
        for marker in (
            "execution context was destroyed",
            "cannot find context with specified id",
            "most likely because of a navigation",
        )
    )


RAF_TS_JS = "() => (window.__raf ? window.__raf.ts.slice() : [])"
ERRS_JS = "() => (window.__errs ? window.__errs.slice() : [])"


_RUNTIME_PROFILE_MANIFEST_ENV = "DYNAMIC_EVAL_RUNTIME_PROFILE_MANIFEST"
_RUNTIME_OUTPUT_ROOT_ENV = "DYNAMIC_EVAL_RUNTIME_OUTPUT_ROOT"
_BINDING_SCHEMA_VERSION = "novapptbench_evaluation_runtime_binding_v1"
_ACTIVE_RUNTIME_BINDINGS: Dict[int, Dict[str, Any]] = {}
_LAST_CONTEXT_OPTIONS: Optional[Dict[str, Any]] = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_binding_request() -> Optional[Dict[str, Any]]:
    raw_manifest = os.environ.get(_RUNTIME_PROFILE_MANIFEST_ENV, "").strip()
    if not raw_manifest:
        return None
    raw_output_root = os.environ.get(_RUNTIME_OUTPUT_ROOT_ENV, "").strip()
    if not raw_output_root:
        raise RuntimeError(f"{_RUNTIME_OUTPUT_ROOT_ENV} is required with a formal runtime profile")
    manifest_path = Path(raw_manifest).expanduser().resolve()
    output_root = Path(raw_output_root).expanduser().resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read formal runtime profile manifest {manifest_path}: {exc}") from exc
    if not isinstance(manifest, dict) or not str(manifest.get("profile_id") or ""):
        raise RuntimeError("formal runtime profile manifest must contain profile_id")

    chromium = manifest.get("chromium")
    viewport = manifest.get("viewport")
    fontconfig = manifest.get("fontconfig")
    if not isinstance(chromium, dict) or not isinstance(viewport, dict) or not isinstance(fontconfig, dict):
        raise RuntimeError("formal runtime profile manifest is missing browser or fontconfig settings")
    executable = Path(str(chromium.get("executable") or "")).expanduser().resolve()
    configured_executable = Path(os.environ.get("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", "")).expanduser().resolve()
    if not executable.is_file() or configured_executable != executable:
        raise RuntimeError("formal Chromium executable is not the exact executable selected for launch")

    context_options = {
        "viewport": {"width": int(viewport["width"]), "height": int(viewport["height"])},
        "device_scale_factor": float(manifest["device_scale_factor"]),
        "locale": str(manifest["locale"]),
        "timezone_id": str(manifest["timezone"]),
    }
    fontconfig_path = (manifest_path.parent / str(fontconfig.get("file") or "")).resolve()
    configured_fontconfig = Path(os.environ.get("FONTCONFIG_FILE", "")).expanduser().resolve()
    if configured_fontconfig != fontconfig_path or not fontconfig_path.is_file():
        raise RuntimeError("formal fontconfig is not the exact file selected for Chromium")
    expected_fontconfig_sha = str(fontconfig.get("sha256") or "")
    if _sha256_file(fontconfig_path) != expected_fontconfig_sha:
        raise RuntimeError("formal fontconfig SHA-256 does not match the runtime profile")

    runtime_environment: Dict[str, int] = {}
    for name in (
        "DYNAMIC_EVAL_TEMPORAL_VIDEO_FPS",
        "DYNAMIC_EVAL_INTERACTION_VIDEO_FPS",
        "DYNAMIC_EVAL_GEMINI_VIDEO_FPS",
    ):
        try:
            runtime_environment[name] = int(os.environ.get(name, ""))
        except ValueError as exc:
            raise RuntimeError(f"{name} must be an integer in a formal runtime profile") from exc
        if runtime_environment[name] != 6:
            raise RuntimeError(f"{name} must be 6 in the formal runtime profile")
    return {
        "manifest": manifest,
        "output_root": output_root,
        "executable_path": str(executable),
        "chromium_version": str(chromium.get("version") or ""),
        "context_options": context_options,
        "fontconfig_path": str(fontconfig_path),
        "fontconfig_sha256": expected_fontconfig_sha,
        "runtime_environment": runtime_environment,
    }


def _write_runtime_sidecar(
    binding: Dict[str, Any],
    sidecar_path: Path,
    *,
    browser_version: str,
    headless: bool,
) -> None:
    payload = {
        **binding["manifest"],
        "runtime_binding": {
            "schema_version": _BINDING_SCHEMA_VERSION,
            "state": "bound",
            "browser_launch_options": {
                "headless": bool(headless),
                "executable_path": binding["executable_path"],
            },
            "browser_context_options": binding["context_options"],
            "browser_version": browser_version,
            "fontconfig": {
                "file": binding["fontconfig_path"],
                "sha256": binding["fontconfig_sha256"],
            },
            "runtime_environment": binding["runtime_environment"],
        },
    }
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = sidecar_path.with_name(f".{sidecar_path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        temporary.replace(sidecar_path)
    finally:
        temporary.unlink(missing_ok=True)


def _bind_runtime_sidecar_to_context(
    context,
    binding: Dict[str, Any],
    *,
    browser_version: str,
    headless: bool,
) -> None:
    output_root = Path(binding["output_root"])

    def attach_page(page) -> None:
        def on_frame_navigated(frame) -> None:
            if frame != page.main_frame:
                return
            parsed = urlparse(str(frame.url))
            if parsed.scheme != "file" or parsed.netloc:
                return
            deck_path = Path(unquote(parsed.path)).resolve()
            if deck_path.name != "deck.html":
                return
            try:
                deck_path.relative_to(output_root)
            except ValueError:
                return
            _write_runtime_sidecar(
                binding,
                deck_path.parent / "evaluation-runtime-profile.json",
                browser_version=browser_version,
                headless=headless,
            )

        page.on("framenavigated", on_frame_navigated)

    context.on("page", attach_page)


def chromium_executable_path() -> Optional[str]:
    candidates: List[Path] = []
    for key in ("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", "PLAYWRIGHT_CHROMIUM_EXECUTABLE"):
        value = os.environ.get(key, "").strip()
        if value:
            candidates.append(Path(value))
    root = Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", str(config.PLAYWRIGHT_BROWSERS_PATH)))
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


def launch_browser(playwright, *, headless: bool = True):
    config.ensure_runtime_env()
    binding = _runtime_binding_request()
    if binding is not None and not headless:
        raise RuntimeError("formal evaluation runtime requires headless Chromium")
    launch_kwargs = {
        "headless": headless,
        "args": [
            "--allow-file-access-from-files",
            "--disable-web-security",
            "--hide-scrollbars",
            "--no-sandbox",
        ],
    }
    chromium_path = binding["executable_path"] if binding is not None else chromium_executable_path()
    if chromium_path:
        launch_kwargs["executable_path"] = chromium_path
    browser = playwright.chromium.launch(**launch_kwargs)
    if binding is not None:
        browser_version = str(browser.version)
        if browser_version != binding["chromium_version"]:
            browser.close()
            raise RuntimeError(
                "launched Chromium version does not match the formal runtime profile: "
                f"expected {binding['chromium_version']}, got {browser_version}"
            )
        binding["headless"] = bool(headless)
        _ACTIVE_RUNTIME_BINDINGS[id(browser)] = binding
    return browser


def new_context(browser):
    global _LAST_CONTEXT_OPTIONS
    binding = _ACTIVE_RUNTIME_BINDINGS.get(id(browser))
    context_options = dict(binding["context_options"]) if binding is not None else {
        "viewport": config.VIEWPORT,
        "device_scale_factor": 1,
        "locale": "en-US",
        "timezone_id": "UTC",
    }
    ctx = browser.new_context(**context_options)
    ctx.add_init_script(INIT_SCRIPT)
    _LAST_CONTEXT_OPTIONS = context_options
    if binding is not None:
        _bind_runtime_sidecar_to_context(
            ctx,
            binding,
            browser_version=str(browser.version),
            headless=bool(binding["headless"]),
        )
    return ctx


def emit_runtime_sidecar(browser, deck_path: Path) -> Path:


    binding = _ACTIVE_RUNTIME_BINDINGS.get(id(browser))
    if binding is None:
        return deck_path.parent / "evaluation-runtime-profile.json"
    resolved = deck_path.resolve()
    output_root = Path(binding["output_root"])
    if resolved.name != "deck.html":
        raise RuntimeError("formal runtime sidecar can only be bound to deck.html")
    try:
        resolved.relative_to(output_root)
    except ValueError as exc:
        raise RuntimeError("formal runtime sidecar deck is outside the runtime output root") from exc
    sidecar_path = resolved.parent / "evaluation-runtime-profile.json"
    _write_runtime_sidecar(
        binding,
        sidecar_path,
        browser_version=str(browser.version),
        headless=bool(binding["headless"]),
    )
    return sidecar_path


def runtime_context_summary(browser) -> Dict[str, Any]:
    binding = _ACTIVE_RUNTIME_BINDINGS.get(id(browser))
    options = dict(binding["context_options"]) if binding is not None else {
        "viewport": config.VIEWPORT,
        "device_scale_factor": 1,
        "locale": "en-US",
        "timezone_id": "UTC",
    }
    return {
        "viewport": dict(options["viewport"]),
        "device_scale_factor": options["device_scale_factor"],
        "locale": options["locale"],
        "timezone": options["timezone_id"],
    }


READ_DOM_SLIDE_INDICATOR_JS = r"""
(totalPages) => {
  const expectedTotal = Number(totalPages || 0);
  const viewportArea = Math.max(1, innerWidth * innerHeight);
  const visibleArea = el => {
    try {
      const s = getComputedStyle(el);
      if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity || '1') <= 0.05) return 0;
      const r = el.getBoundingClientRect();
      if (r.width <= 80 || r.height <= 60) return 0;
      const x1 = Math.max(0, r.left), y1 = Math.max(0, r.top);
      const x2 = Math.min(innerWidth, r.right), y2 = Math.min(innerHeight, r.bottom);
      return Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    } catch (_) {
      return 0;
    }
  };
  const normalize = nodes => Array.from(nodes || []).filter(Boolean);
  const groups = [];
  groups.push(normalize(document.querySelectorAll('.slide')));
  groups.push(normalize(document.querySelectorAll('[data-slide], [data-page], [data-slide-index], [data-page-index]')));
  groups.push(normalize(document.querySelectorAll('body > section')));
  groups.push(normalize(document.querySelectorAll('section[id^="s"], section[id^="slide"], section[id^="page"], article[id^="s"], article[id^="slide"], article[id^="page"]')));
  if (expectedTotal > 1) {
    const byId = [];
    for (let i = 1; i <= expectedTotal; i++) {
      const node = document.getElementById(`s${i}`) || document.getElementById(`slide${i}`) || document.getElementById(`page${i}`);
      if (node) byId.push(node);
    }
    if (byId.length === expectedTotal) groups.push(byId);
  }

  for (const raw of groups) {
    const nodes = raw.filter((el, pos, arr) => arr.indexOf(el) === pos);
    if (nodes.length <= 1) continue;
    if (expectedTotal && nodes.length > expectedTotal + 3) continue;
    let idx = nodes.findIndex(el => el.classList && el.classList.contains('active'));
    if (idx < 0) idx = nodes.findIndex(el => el.getAttribute('aria-current') === 'true' || el.getAttribute('aria-hidden') === 'false');
    if (idx >= 0) return [idx + 1, nodes.length];
    let best = {idx: -1, area: 0};
    nodes.forEach((el, i) => {
      const area = visibleArea(el);
      if (area > best.area) best = {idx: i, area};
    });
    if (best.idx >= 0 && best.area / viewportArea > 0.12) return [best.idx + 1, nodes.length];
  }
  return null;
}
"""


READ_TEXT_INDICATOR_JS = r"""
(totalPages) => {
  const visibleText = () => {
    const chunks = [];
    const seen = new Set();
    const nodes = Array.from(document.querySelectorAll('*'));
    for (const node of nodes) {
      try {
        if (seen.has(node)) continue;
        seen.add(node);
        const s = getComputedStyle(node);
        if (s.display === 'none' || s.visibility === 'hidden' || Number(s.opacity || '1') <= 0.05) continue;
        const r = node.getBoundingClientRect();
        if (r.width < 8 || r.height < 6 || r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
        const raw = (node.innerText || node.textContent || '').replace(/\s+/g, ' ').trim();
        if (!raw || raw.length > 80) continue;
        chunks.push(raw);
        if (chunks.length >= 220) break;
      } catch (_) {}
    }
    return chunks.join(' | ');
  };
  const t = visibleText() || ((document.body&&document.body.innerText)||'');
  const re=/(\d{1,2})\s*[\/／]\s*(\d{1,2})/g;
  const matches=[];
  let m;
  while((m=re.exec(t)) && matches.length<80){
    const a=Number(m[1]), b=Number(m[2]);
    if(a>=1 && b>=1 && a<=99 && b<=99) matches.push([a,b]);
  }
  if(!matches.length) return null;
  if(totalPages){
    const exact=matches.filter(x=>x[1]===Number(totalPages) && x[0]>=1 && x[0]<=Number(totalPages));
    if(exact.length) return exact[exact.length-1];
  }
  const sane=matches.filter(x=>x[0]<=x[1] && x[1]<=50);
  if(sane.length) return sane[sane.length-1];
  return matches[matches.length-1];
}
"""

DIRECT_NAV_JS = r"""
({pageNo, totalPages, calibrationMode}) => {
  const total = Math.max(1, Number(totalPages || pageNo || 1));
  const target = Math.max(1, Math.min(Number(pageNo || 1), total));
  const idx0 = target - 1;
  const idx1 = target;
  const activePage = () => {
    const slides = Array.from(document.querySelectorAll('.slide[data-slide], section[data-slide].slide'));
    const active = slides.filter(el => el.classList.contains('active'));
    const pages = active
      .map(el => Number(el.getAttribute('data-slide')))
      .filter(value => Number.isFinite(value));
    return {
      unique: active.length === 1 && pages.length === 1,
      page: active.length === 1 && pages.length === 1 ? pages[0] : null,
      active_count: active.length,
      active_pages: pages,
      active_ids: active.map(el => el.id || '')
    };
  };
  const mutationSignature = () => JSON.stringify({
    active: activePage(),
    currentSlide: Number.isFinite(Number(window.currentSlide)) ? Number(window.currentSlide) : null,
    currentPage: Number.isFinite(Number(window.currentPage)) ? Number(window.currentPage) : null,
    slideIndex: Number.isFinite(Number(window.slideIndex)) ? Number(window.slideIndex) : null,
    dynamicCurrentSlide: Number.isFinite(Number(window.__currentSlide)) ? Number(window.__currentSlide) : null,
    hash: location.hash,
    scrollX: Math.round(scrollX),
    scrollY: Math.round(scrollY)
  });
  const runtimeErrorReceipt = error => error ? {
    name: String(error.name || 'Error'),
    message: String(error.message || error).slice(0, 500)
  } : null;
  const callIndexedNavigator = (name, index) => {
    const before = activePage();
    const beforeSignature = mutationSignature();
    let runtimeError = null;
    try {
      const fn = window[name];
      if (typeof fn !== 'function') {
        return {ok:false, method:'none', key:null, reason:'navigator_missing'};
      }
      fn.call(window, index);
    } catch (error) {
      runtimeError = error;
    }
    const after = activePage();
    const sideEffect = mutationSignature() !== beforeSignature;
    const receipt = {
      ok: after.unique && after.page === target,
      method: name + '(' + index + ')',
      key:null,
      attempted_index:index,
      active_before:before,
      active_after:after,
      activation_verified:after.unique && after.page === target,
      side_effect:sideEffect,
      runtime_error_receipt:runtimeErrorReceipt(runtimeError)
    };
    if (receipt.ok) {
      receipt.exception_after_verified_activation = Boolean(runtimeError);
      return receipt;
    }
    if (sideEffect) {
      receipt.fail_closed = true;
      receipt.reason = runtimeError
        ? 'navigator_error_with_non_target_side_effect'
        : 'navigator_non_target_side_effect';
      return receipt;
    }
    receipt.reason = runtimeError ? 'navigator_error_without_side_effect' : 'navigator_no_effect';
    return receipt;
  };
  const isPageNode = el => {
    if (!el) return false;
    const tag = (el.tagName || '').toLowerCase();
    const cls = typeof el.className === 'string' ? el.className : '';
    if (tag === 'section' || tag === 'article') return true;
    if (/\b(slide|page)\b/i.test(cls)) return true;
    if (el.parentElement === document.body && el.getBoundingClientRect) {
      const r = el.getBoundingClientRect();
      return r.width > innerWidth * 0.5 && r.height > innerHeight * 0.5;
    }
    return false;
  };
  const isScrollPageNode = el => {
    if (!isPageNode(el)) return false;
    const cls = typeof el.className === 'string' ? el.className : '';
    return !/\bslide\b/i.test(cls);
  };
  const activateDataSlide = () => {
    const slides = Array.from(document.querySelectorAll('.slide[data-slide], section[data-slide].slide'));
    if (slides.length < target) return {ok:false, method:'activateDataSlide', key:null, reason:'target_missing'};
    if (totalPages && Math.abs(slides.length - total) > 2) {
      return {ok:false, method:'activateDataSlide', key:null, reason:'page_count_mismatch'};
    }
    const targetNode = slides.find(el => Number(el.getAttribute('data-slide')) === target);
    if (!targetNode) return {ok:false, method:'activateDataSlide', key:null, reason:'target_missing'};
    const before = activePage();
    const beforeSignature = mutationSignature();
    let runtimeError = null;
    slides.forEach(el => {
      const i = Number(el.getAttribute('data-slide'));
      if (!Number.isFinite(i)) return;
      el.classList.remove('active', 'prev');
      if (i < target) el.classList.add('prev');
      if (i === target) el.classList.add('active');
      if (el.style) {
        if (i === target) {
          el.style.display = '';
          el.style.visibility = '';
          el.style.opacity = '';
          el.removeAttribute('aria-hidden');
        } else {
          el.style.display = 'none';
          el.setAttribute('aria-hidden', 'true');
        }
      }
    });
    window.currentSlide = target - 1;
    window.currentPage = target;
    window.slideIndex = target - 1;
    window.__currentSlide = target;
    for (const sel of ['#pnum', '[data-current-slide]', '.current-slide']) {
      const node = document.querySelector(sel);
      if (node) node.textContent = String(target);
    }
    const totalNode = document.querySelector('#ptot');
    if (totalNode) totalNode.textContent = String(slides.length);
    const bar = document.querySelector('.hud .bar, .progress .bar, [data-progress-bar]');
    if (bar && bar.style) {
      bar.style.setProperty('--pw', (target / slides.length * 100) + '%');
      bar.style.width = (target / slides.length * 100) + '%';
    }
    try {
      if (window.slideInits && typeof window.slideInits[target] === 'function') window.slideInits[target](targetNode);
    } catch (e) {
      runtimeError = e;
      console.error(e);
    }
    window.dispatchEvent(new CustomEvent('slidechange', {detail: {slide: target}}));
    const after = activePage();
    const ok = after.unique && after.page === target;
    return {
      ok,
      method:'activateDataSlide',
      key:null,
      active_before:before,
      active_after:after,
      activation_verified:ok,
      side_effect:mutationSignature() !== beforeSignature,
      runtime_error_receipt:runtimeErrorReceipt(runtimeError),
      exception_after_verified_activation:Boolean(runtimeError && ok),
      fail_closed:!ok,
      reason:ok ? null : 'activate_data_slide_failed_verification'
    };
  };
  const indexedName = ['deckGoto', 'goto', 'goToSlide', 'gotoSlide', 'goToPage', 'gotoPage', 'showPage', 'setPage']
    .find(name => typeof window[name] === 'function');
  if (indexedName) {
    const oneBased = callIndexedNavigator(indexedName, idx1);
    if (oneBased.ok || oneBased.fail_closed) return oneBased;
    if (calibrationMode === 'disposable_fresh' && !oneBased.side_effect) {
      const zeroBased = callIndexedNavigator(indexedName, idx0);
      zeroBased.calibration_attempts = [oneBased, {...zeroBased}];
      return zeroBased;
    }
    return oneBased;
  }
  const activated = activateDataSlide();
  if (activated.ok || activated.fail_closed) return activated;
  const zeroBasedName = ['go', 'goTo', 'navigateTo', 'setActive', 'showSlide', 'setSlide']
    .find(name => typeof window[name] === 'function');
  if (zeroBasedName) {
    return callIndexedNavigator(zeroBasedName, idx0);
  }
  const exact = document.getElementById(`s${target}`) || document.getElementById(`slide${target}`) || document.getElementById(`page${target}`);
  if (exact && isScrollPageNode(exact) && exact.scrollIntoView) {
    exact.scrollIntoView({behavior:'instant', block:'start', inline:'nearest'});
    window.dispatchEvent(new Event('scroll'));
    document.dispatchEvent(new Event('scroll'));
    return {ok:true, method:'scrollIntoView#id', key:'ArrowDown'};
  }
  const sections = Array.from(document.querySelectorAll('body > section'));
  if (sections.length >= target && (!totalPages || Math.abs(sections.length - total) <= 2)) {
    sections[idx0].scrollIntoView({behavior:'instant', block:'start', inline:'nearest'});
    window.dispatchEvent(new Event('scroll'));
    document.dispatchEvent(new Event('scroll'));
    return {ok:true, method:'scrollIntoView<section>', key:'ArrowDown'};
  }
  return {ok:false, method:'none', key:null};
}
"""

DISPATCH_KEY_JS = r"""
(key) => {
  const code = key === ' ' ? 'Space' : key;
  const opts = {key, code, bubbles:true, cancelable:true};
  const target = document || window;
  for (const type of ['keydown', 'keyup']) {
    try { target.dispatchEvent(new KeyboardEvent(type, opts)); } catch (_) {}
  }
}
"""

INFER_FORWARD_KEY_JS = r"""
() => {
  const html = document.documentElement ? document.documentElement.innerHTML : '';
  if (/ArrowRight|PageDown|ArrowLeft|PageUp/.test(html)) return 'ArrowRight';
  if (/ArrowDown|ArrowUp|scrollIntoView|section\s+/.test(html)) return 'ArrowDown';
  if (/\bkey\s*===\s*['"]j['"]/.test(html)) return 'j';
  return 'ArrowRight';
}
"""


def _read_indicator(page, total_pages: int = None) -> Any:
    try:
        dom_ind = page.evaluate(READ_DOM_SLIDE_INDICATOR_JS, total_pages)
        if dom_ind:
            return dom_ind
        return page.evaluate(READ_TEXT_INDICATOR_JS, total_pages)
    except Exception:
        return None


def read_page_indicator(page, total_pages: int = None) -> Any:

    return _read_indicator(page, total_pages)


def infer_forward_key(page) -> str:
    try:
        key = page.evaluate(INFER_FORWARD_KEY_JS)
        return str(key or "ArrowRight")
    except Exception:
        return "ArrowRight"


def _playwright_key(key: str) -> str:
    return "Space" if key == " " else key


def press_nav_key(page, key: str, *, wait_ms: int = 0) -> None:
    delivery_token = f"nav-{time.time_ns()}"
    receipt_armed = False
    try:
        receipt_armed = bool(page.evaluate(
            """({token, expectedKey}) => {
              const receipt = event => {
                if (event.key !== expectedKey) return;
                window.__dynamicEvalDeliveredNavKey = token;
                window.removeEventListener('keydown', receipt, false);
              };
              window.addEventListener('keydown', receipt, false);
              return true;
            }""",
            {"token": delivery_token, "expectedKey": key},
        ))
    except Exception:
        receipt_armed = False
    try:
        page.keyboard.press(_playwright_key(key))
    except Exception:
        try:
            page.evaluate(DISPATCH_KEY_JS, key)
        except Exception:
            pass
    if receipt_armed:
        try:
            page.wait_for_function(
                "token => window.__dynamicEvalDeliveredNavKey === token",
                delivery_token,
                timeout=3_000,
            )
        except Exception:
            pass
    if wait_ms:
        page.wait_for_timeout(wait_ms)


def _wait_for_indicator_after_key(
    page,
    before: Any,
    total_pages: int = None,
    *,
    timeout_ms: int = 850,
    poll_ms: int = 60,
) -> tuple[Any, int]:

    waited_ms = 0
    last = _read_indicator(page, total_pages)
    while waited_ms < max(0, int(timeout_ms)):
        if before and last and last[0] != before[0]:
            return last, waited_ms
        delay_ms = min(max(1, int(poll_ms)), int(timeout_ms) - waited_ms)
        page.wait_for_timeout(delay_ms)
        waited_ms += delay_ms
        last = _read_indicator(page, total_pages)
    return last, waited_ms


def _direct_nav(page, page_no: int, total_pages: int = None) -> Dict[str, Any]:
    try:
        result = page.evaluate(DIRECT_NAV_JS, {"pageNo": int(page_no), "totalPages": int(total_pages or 0)})
        return result if isinstance(result, dict) else {"ok": False, "method": "bad_result"}
    except Exception as exc:
        if is_context_destroyed_error(exc):
            raise
        return {"ok": False, "method": "direct_nav_error", "error": f"{type(exc).__name__}: {exc}"}


def nav_to_page(
    page,
    page_no: int,
    *,
    total_pages: int = None,
    step_wait_ms: int = 850,
    min_wait_ms: int = 350,
    direct_first: bool = True,
) -> Dict[str, Any]:
    requested_page = int(page_no)
    nav_target = requested_page
    if total_pages and requested_page > int(total_pages):
        nav_target = int(total_pages)
    diag: Dict[str, Any] = {
        "target_page": requested_page,
        "total_pages": int(total_pages) if total_pages else None,
        "navigation_target_page": nav_target,
        "step_wait_ms": int(step_wait_ms),
        "min_wait_ms": int(min_wait_ms),
        "direct_first": bool(direct_first),
        "steps": [],
    }
    try:
        page.evaluate("() => window.focus()")
        if total_pages:
            page.evaluate("(n) => { window.__dynamicEvalTotalPages = Number(n); }", int(total_pages))
    except Exception:
        pass
    initial = _read_indicator(page, total_pages)
    diag["initial_ind"] = initial
    if nav_target == 1 and initial and initial[0] == 1:
        final = _read_indicator(page, total_pages)
        diag["actual_page"] = final[0] if final else 1
        diag["actual_ind"] = final
        diag["verified"] = True if not final else final[0] == 1
        diag["preferred_forward_key"] = infer_forward_key(page)
        return diag

    direct = {"ok": False, "method": "direct_first_disabled", "key": None}
    if direct_first:
        direct = _direct_nav(page, nav_target, total_pages)
        diag["direct_navigation_receipt"] = direct
        if direct.get("ok"):
            page.wait_for_timeout(min(max(int(step_wait_ms), int(min_wait_ms)), 1200))
            after_direct = _read_indicator(page, total_pages)
            diag["steps"].append({
                "method": direct.get("method"),
                "key": direct.get("key"),
                "before_ind": initial,
                "after_ind": after_direct,
                "changed": bool(initial and after_direct and after_direct[0] != initial[0]),
                "activation_verified": direct.get("activation_verified"),
                "runtime_error_receipt": direct.get("runtime_error_receipt"),
            })
            verified_active_page = (direct.get("active_after") or {}).get("page")
            if (
                direct.get("activation_verified")
                and int(verified_active_page or -1) == int(nav_target)
            ):
                diag["preferred_forward_key"] = direct.get("key") or infer_forward_key(page)
                diag["actual_page"] = int(verified_active_page)
                diag["actual_ind"] = after_direct
                diag["verified"] = (
                    requested_page == nav_target
                    and int(verified_active_page) == requested_page
                )
                return diag
            if after_direct and after_direct[0] == int(nav_target):
                diag["preferred_forward_key"] = direct.get("key") or infer_forward_key(page)
                diag["actual_page"] = after_direct[0]
                diag["actual_ind"] = after_direct
                diag["verified"] = requested_page == nav_target and after_direct[0] == requested_page
                return diag
        if direct.get("fail_closed"):
            after_direct = _read_indicator(page, total_pages)
            diag["direct_navigation_recovery"] = {
                "required": True,
                "observed_page": after_direct[0] if after_direct else None,
                "reason": str(
                    direct.get("reason") or "direct navigation failed closed"
                ),
                "method": "verified_keyboard_correction",
            }


            initial = after_direct or initial

    forward_keys = ["ArrowRight", "PageDown", " ", "ArrowDown", "j"]
    backward_keys = ["ArrowLeft", "PageUp", "ArrowUp", "k"]
    max_attempts = max(2, int(total_pages or nav_target) * 5)
    attempts = 0
    preferred_forward = direct.get("key") or infer_forward_key(page)
    if preferred_forward in forward_keys:
        forward_keys = [preferred_forward] + [k for k in forward_keys if k != preferred_forward]
    if not direct_first:


        forward_keys = [preferred_forward]
        backward_keys = [{
            "ArrowRight": "ArrowLeft",
            "PageDown": "PageUp",
            "ArrowDown": "ArrowUp",
            "j": "k",
        }.get(preferred_forward, "ArrowLeft")]
    while attempts < max_attempts:
        before = _read_indicator(page, total_pages)
        if before and before[0] == int(nav_target):
            break
        direction = 1
        if before and before[0] > int(nav_target):
            direction = -1
        keys = forward_keys if direction > 0 else backward_keys
        advanced = False
        best_after = before
        used_key = None
        for key in keys:
            before_key = _read_indicator(page, total_pages)
            if not direct_first:
                try:
                    page.bring_to_front()
                    page.evaluate("() => window.focus()")
                    page.wait_for_timeout(80)
                except Exception:
                    pass
            press_nav_key(page, key)
            observation_ms = max(
                2400 if not direct_first else 800,
                min(3000 if not direct_first else 1400, max(int(step_wait_ms), int(min_wait_ms)) + 450),
            )
            after, observed_wait_ms = _wait_for_indicator_after_key(
                page,
                before_key,
                total_pages,
                timeout_ms=observation_ms,
            )
            changed = bool(before_key and after and after[0] != before_key[0])
            moved_toward = bool(
                changed
                and (
                    (direction > 0 and after[0] > before_key[0])
                    or (direction < 0 and after[0] < before_key[0])
                )
            )
            diag["steps"].append({
                "method": "key",
                "key": key,
                "before_ind": before_key,
                "after_ind": after,
                "changed": changed,
                "observed_wait_ms": observed_wait_ms,
            })
            attempts += 1
            best_after = after
            used_key = key
            if after and after[0] == int(nav_target):
                advanced = True
                if direction > 0:
                    preferred_forward = key
                break
            if moved_toward:
                advanced = True
                if direction > 0:
                    preferred_forward = key
                break
            if attempts >= max_attempts:
                break
        if not advanced and direct_first:
            recovery_key = preferred_forward if direction > 0 else "ArrowLeft"
            recovery_before = _read_indicator(page, total_pages)
            try:
                page.bring_to_front()
                page.evaluate("() => window.focus()")
                page.wait_for_timeout(80)
                press_nav_key(page, recovery_key)
                recovery_after, recovery_wait_ms = _wait_for_indicator_after_key(
                    page,
                    recovery_before,
                    total_pages,
                    timeout_ms=max(800, int(step_wait_ms) + 450),
                )
            except Exception:
                recovery_after = recovery_before
                recovery_wait_ms = 0
            recovery_changed = bool(
                recovery_before
                and recovery_after
                and recovery_after[0] != recovery_before[0]
            )
            recovery_moved_toward = bool(
                recovery_changed
                and (
                    (direction > 0 and recovery_after[0] > recovery_before[0])
                    or (direction < 0 and recovery_after[0] < recovery_before[0])
                )
            )
            diag["steps"].append({
                "method": "focused_key_retry",
                "key": recovery_key,
                "before_ind": recovery_before,
                "after_ind": recovery_after,
                "changed": recovery_changed,
                "observed_wait_ms": recovery_wait_ms,
            })
            if recovery_after and recovery_after[0] == int(nav_target):
                advanced = True
                best_after = recovery_after
                used_key = recovery_key
            elif recovery_moved_toward:
                advanced = True
                best_after = recovery_after
                used_key = recovery_key
        if not advanced and direct_first:


            direct = _direct_nav(page, nav_target, total_pages)
            page.wait_for_timeout(min(max(int(step_wait_ms), int(min_wait_ms)), 1200))
            after_direct = _read_indicator(page, total_pages)
            diag["steps"].append({
                "method": direct.get("method"),
                "key": direct.get("key"),
                "before_ind": best_after,
                "after_ind": after_direct,
                "changed": bool(best_after and after_direct and after_direct[0] != best_after[0]),
            })
            if after_direct and after_direct[0] == int(nav_target):
                preferred_forward = direct.get("key") or preferred_forward
                break
            break
        if not advanced:
            page.wait_for_timeout(1000)
            continue
        if used_key and diag["steps"]:
            page.wait_for_timeout(max(0, int(step_wait_ms) - int(diag["steps"][-1].get("observed_wait_ms") or 0)))
    final = _read_indicator(page, total_pages)
    if not final and requested_page == 1:
        diag["actual_page"] = 1
        diag["actual_ind"] = None
        diag["verified"] = True
        diag["verification_note"] = "target page is 1 and no page indicator was found"
        return diag
    if requested_page == 1 and not diag["steps"]:
        diag["actual_page"] = final[0] if final else 1
        diag["actual_ind"] = final
        diag["verified"] = True
        if final and final[0] != 1:
            diag["verification_note"] = "target page is 1; indicator may be content-derived because no navigation was attempted"
        return diag
    diag["actual_page"] = final[0] if final else None
    diag["actual_ind"] = final
    diag["verified"] = bool(final and final[0] == requested_page)
    diag["preferred_forward_key"] = preferred_forward
    if total_pages and requested_page > int(total_pages):
        diag["verification_note"] = "requested page exceeds known total pages; navigated to last available page"
    return diag


def clip() -> Dict[str, int]:
    viewport = (_LAST_CONTEXT_OPTIONS or {}).get("viewport") or config.VIEWPORT
    return {"x": 0, "y": 0, "width": int(viewport["width"]), "height": int(viewport["height"])}


def classify_error(msg: str) -> str:
    if re.search(r"ResizeObserver loop", msg, re.I):
        return "nonblocking"
    if re.search(r"NotAllowedError|Permission denied", msg, re.I):
        return "environment"
    if re.search(r"Failed to load resource|fonts\.g(static|oogleapis)|MIME type|net::ERR", msg, re.I):
        return "nonblocking"
    return "blocking"


def classify_errors(messages: List[str]) -> Dict[str, List[str]]:
    out = {"blocking": [], "environment": [], "nonblocking": []}
    for msg in messages:
        out[classify_error(str(msg))].append(str(msg))
    return out
