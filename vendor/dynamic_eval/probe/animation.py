from __future__ import annotations

import io
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

from .browser import RAF_TS_JS, READ_JS, press_nav_key
from .contact_sheet import save_contact_sheet


SMALL = (256, 144)
GRID = (4, 6)

TAG_TEXT_JS = r"""
() => {
  document.querySelectorAll('[data-stab]').forEach(e=>e.removeAttribute('data-stab'));
  let k=0; const seen=new Set(); const cand=[];
  document.querySelectorAll('h1,h2,h3,h4,p,li').forEach(e=>cand.push(e));
  document.querySelectorAll('span,div,a,strong,em,td,th').forEach(e=>{ if(e.childElementCount===0) cand.push(e); });
  for(const el of cand){
    if(seen.has(el)) continue; seen.add(el);
    const tx=(el.innerText||'').trim();
    if(tx.length<2||tx.length>240) continue;
    const r=el.getBoundingClientRect();
    if(r.width<14||r.height<8||r.bottom<6||r.top>innerHeight-6||r.right<6||r.left>innerWidth-6) continue;
    el.setAttribute('data-stab', String(k)); k++;
    if(k>=160) break;
  }
  return k;
}
"""

READ_STAB_JS = r"""
() => Array.from(document.querySelectorAll('[data-stab]')).map(el=>{
  const r=el.getBoundingClientRect();
  return [Number(el.getAttribute('data-stab')),
    Math.round(r.x*10)/10, Math.round(r.y*10)/10,
    Math.round(r.width*10)/10, Math.round(r.height*10)/10, (el.innerText||'').length];
})
"""

ANIMATIONS_JS = r"""
() => {
  const out = {count:0, running:0, infinite:0, finite:0};
  try {
    const anims = document.getAnimations ? document.getAnimations() : [];
    out.count = anims.length;
    for (const a of anims) {
      if (a.playState === 'running') out.running++;
      const timing = a.effect && a.effect.getTiming ? a.effect.getTiming() : {};
      if (timing.iterations === Infinity) out.infinite++;
      else out.finite++;
    }
  } catch (_) {}
  return out;
}
"""


def _screenshot(page, clip: Dict[str, int], *, timeout_ms: int = 8000) -> bytes:
    return page.screenshot(clip=clip, timeout=timeout_ms)


def _entry_fail(reason: str, error: Exception = None, **extra: Any) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "ran": False,
        "reason": reason,
        "frame_count": int(extra.pop("frame_count", 0) or 0),
    }
    if error is not None:
        payload["error"] = f"{type(error).__name__}: {str(error)[:240]}"
        payload["timeout"] = isinstance(error, PlaywrightTimeoutError)
    payload.update(extra)
    return payload


def njson(o):
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serializable: {type(o)}")


def to_gray(png_bytes: bytes) -> np.ndarray:
    im = Image.open(io.BytesIO(png_bytes)).convert("L").resize(SMALL)
    return np.asarray(im, dtype=np.float32)


def to_thumb(png_bytes: bytes, w: int = 192) -> Image.Image:
    im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    h = int(im.height * w / im.width)
    return im.resize((w, h))


def frame_energy(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).mean() / 255.0)


def grid_energy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    rows, cols = GRID
    h, w = a.shape
    out = np.zeros((rows, cols), dtype=np.float32)
    for r in range(rows):
        for c in range(cols):
            ra, rb = r * h // rows, (r + 1) * h // rows
            ca, cb = c * w // cols, (c + 1) * w // cols
            out[r, c] = np.abs(a[ra:rb, ca:cb] - b[ra:rb, ca:cb]).mean() / 255.0
    return out


def _entry_flow_summary(grays: List[np.ndarray]) -> Dict[str, Any]:
    if len(grays) < 3:
        return {"ran": False, "reason": "too_few_frames"}
    try:
        import cv2
    except Exception as ex:
        return {"ran": False, "reason": "opencv_unavailable", "error": str(ex)[:160]}
    try:
        mags = []
        p95s = []
        active_ratios = []
        for a, b in zip(grays[:-1], grays[1:]):
            aa = np.clip(a, 0, 255).astype(np.uint8)
            bb = np.clip(b, 0, 255).astype(np.uint8)
            flow = cv2.calcOpticalFlowFarneback(aa, bb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag, _ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=False)
            p95 = float(np.percentile(mag, 95))
            mags.append(float(np.mean(mag)))
            p95s.append(p95)
            active_threshold = max(0.03, p95 * 0.25)
            active_ratios.append(float(np.mean(mag > active_threshold)))
        return {
            "ran": True,
            "frame_count": len(grays),
            "flow_target": "entry_full_frame",
            "flow_mag_mean": round(float(np.mean(mags)), 5),
            "flow_mag_p95": round(float(np.mean(p95s)), 5),
            "active_flow_area_ratio": round(float(np.mean(active_ratios)), 4),
        }
    except Exception as ex:
        return {"ran": False, "reason": "entry_flow_error", "error": str(ex)[:220]}


def fps_jank(ts: List[Any]) -> Dict[str, Any]:
    ts = [t for t in ts if isinstance(t, (int, float))]
    if len(ts) < 4:
        return {"frames": len(ts), "fps": 0.0, "jank50_ratio": None, "raf_running": False}
    arr = np.array(sorted(ts))
    span = (arr[-1] - arr[0]) / 1000.0
    deltas = np.diff(arr)
    deltas = deltas[(deltas > 0) & (deltas < 1000)]
    fps = (len(arr) - 1) / span if span > 0 else 0.0
    jank = float((deltas > 50).mean()) if len(deltas) else None
    return {
        "frames": int(len(arr)),
        "fps": round(float(fps), 1),
        "median_frame_ms": round(float(np.median(deltas)), 1) if len(deltas) else None,
        "jank50_ratio": round(jank, 3) if jank is not None else None,
        "raf_running": bool(fps > 1.0),
    }


def _phase_from_energy(energies: List[float]) -> Tuple[str, float, float, float, float]:
    e = np.array(energies) if energies else np.array([0.0])
    third = max(1, len(e) // 3)
    early, late = float(e[:third].mean()), float(e[-third:].mean())
    emax, emean = float(e.max()), float(e.mean())
    if emax < 0.0015:
        phase = "dead"
    elif late < max(0.0015, 0.35 * early):
        phase = "intro_then_settle"
    elif late >= 0.0030 or (late >= 0.0020 and emax >= 0.0030):
        phase = "sustained"
    else:
        phase = "low_motion"
    return phase, emean, emax, early, late


def pillar1_animation(page, clip: Dict[str, int], out_dir: Path) -> Dict[str, Any]:
    page.evaluate(TAG_TEXT_JS)
    grays: List[np.ndarray] = []
    thumbs: List[Image.Image] = []
    series: List[Dict[str, Any]] = []
    stabs: List[Dict[int, List[float]]] = []
    for _ in range(14):
        png = page.screenshot(clip=clip)
        s = page.evaluate(READ_JS)
        st = page.evaluate(READ_STAB_JS)
        grays.append(to_gray(png))
        thumbs.append(to_thumb(png, w=260))
        series.append(s)
        stabs.append({int(r[0]): r[1:] for r in st})
        page.wait_for_timeout(200)

    energies = [frame_energy(grays[i - 1], grays[i]) for i in range(1, len(grays))]
    grids = [grid_energy(grays[i - 1], grays[i]) for i in range(1, len(grays))]
    grid_mean = np.mean(grids, axis=0) if grids else np.zeros(GRID)
    rows = GRID[0]
    center_rows = grid_mean[rows // 4: rows - rows // 4, :]
    all_motion = float(grid_mean.mean())
    center_motion = float(center_rows.mean()) if center_rows.size else 0.0
    bg_motion = float((grid_mean.sum() - center_rows.sum()) / max(1, grid_mean.size - center_rows.size))
    center_vs_bg = round(center_motion / (bg_motion + 1e-9), 2)
    phase, emean, emax, early, late = _phase_from_energy(energies)
    tl = [s["textLen"] for s in series]
    growth = round((max(tl) - tl[0]) / max(max(tl), 1), 3) if tl else 0.0
    raf = fps_jank(page.evaluate(RAF_TS_JS))
    css_anims = page.evaluate(ANIMATIONS_JS)

    keys = set().union(*[set(d) for d in stabs]) if stabs else set()
    n_text = len(keys)
    n_jitter = 0
    max_jit = 0.0
    n_typewriter = 0
    jitter_samples: List[float] = []
    for key in keys:
        xs, ys, lens = [], [], []
        for d in stabs[2:]:
            if key in d:
                xs.append(d[key][0])
                ys.append(d[key][1])
                lens.append(d[key][4])
        if len(xs) < 4:
            continue
        grows = (lens[-1] - lens[0]) > max(2, 0.05 * max(lens or [1]))
        jit = (statistics.pstdev(xs) ** 2 + statistics.pstdev(ys) ** 2) ** 0.5
        if grows:
            n_typewriter += 1
        max_jit = max(max_jit, jit)
        if not grows and jit > 1.5:
            n_jitter += 1
            jitter_samples.append(round(jit, 1))
    cls = round(float(series[-1].get("cls", 0)), 4) if series else 0.0
    text_stability = {
        "n_text_elems": n_text,
        "n_jittering": n_jitter,
        "max_jitter_px": round(max_jit, 1),
        "n_typewriter_like": n_typewriter,
        "layout_shift_cls": cls,
        "text_stable": bool(n_jitter == 0 and cls < 0.05),
        "jitter_samples_px": jitter_samples[:8],
    }

    save_contact_sheet(
        out_dir,
        thumbs,
        series,
        energies,
        phase=phase,
        fps=raf,
        text_stability=text_stability,
    )
    return {
        "phase": phase,
        "energy_mean": round(emean, 4),
        "energy_max": round(emax, 4),
        "early": round(early, 4),
        "late": round(late, 4),
        "energy_series": [round(x, 4) for x in energies],
        "motion_regions": {
            "grid": [[round(float(x), 5) for x in row] for row in grid_mean.tolist()],
            "all_motion": round(all_motion, 5),
            "center_motion": round(center_motion, 5),
            "background_motion": round(bg_motion, 5),
            "center_vs_bg_ratio": center_vs_bg,
            "center_motion_warn": bool(center_vs_bg > 1.3 and center_motion > 0.004),
        },
        "fps": raf,
        "css_animations": css_anims,
        "typewriter_text_growth": growth,
        "text_stability": text_stability,
    }


def probe_entry_animation(
    page,
    clip: Dict[str, int],
    out_dir: Path,
    *,
    trigger_key: str = "ArrowRight",
    frames: int = 18,
    interval_ms: int = 60,
) -> Dict[str, Any]:
    page.evaluate(TAG_TEXT_JS)
    try:
        pre_png = _screenshot(page, clip, timeout_ms=8000)
        pre_read = page.evaluate(READ_JS)
    except Exception as ex:
        return _entry_fail("entry_pre_screenshot_failed", ex)
    grays: List[np.ndarray] = [to_gray(pre_png)]
    thumbs: List[Image.Image] = [to_thumb(pre_png, w=260)]
    series: List[Dict[str, Any]] = [pre_read]
    if trigger_key:
        press_nav_key(page, trigger_key)
    t0 = time.time()
    capture_errors: List[str] = []
    for _ in range(max(1, frames - 1)):
        try:
            png = _screenshot(page, clip, timeout_ms=5000)
            s = page.evaluate(READ_JS)
        except Exception as ex:
            capture_errors.append(f"{type(ex).__name__}: {str(ex)[:220]}")
            break
        s["entry_ms"] = round((time.time() - t0) * 1000)
        grays.append(to_gray(png))
        thumbs.append(to_thumb(png, w=260))
        series.append(s)
        page.wait_for_timeout(interval_ms)
    if len(grays) < 2:
        return _entry_fail(
            "entry_screenshot_failed",
            frame_count=len(grays),
            trigger_key=trigger_key,
            capture_errors=capture_errors[:3],
            pre_ind=pre_read.get("ind"),
        )

    energies = [frame_energy(grays[i - 1], grays[i]) for i in range(1, len(grays))]
    phase, emean, emax, early, late = _phase_from_energy(energies)
    active_frames = sum(1 for e in energies if e > 0.003)
    css_anims = page.evaluate(ANIMATIONS_JS)
    fps = fps_jank(page.evaluate(RAF_TS_JS))
    entry_flow = _entry_flow_summary(grays)
    text_stability = {
        "n_text_elems": 0,
        "n_jittering": 0,
        "max_jitter_px": 0.0,
        "n_typewriter_like": 0,
        "layout_shift_cls": round(float((series[-1] or {}).get("cls", 0)), 4) if series else 0.0,
        "text_stable": True,
        "jitter_samples_px": [],
    }
    save_contact_sheet(
        out_dir,
        thumbs,
        series,
        energies,
        phase=phase,
        fps=fps,
        text_stability=text_stability,
        filename="entry_contact_sheet.png",
        subtitle="Entry/launch capture around navigation into the target page",
    )
    return {
        "ran": True,
        "trigger_key": trigger_key,
        "frame_count": len(grays),
        "interval_ms": interval_ms,
        "phase": phase,
        "energy_mean": round(emean, 4),
        "energy_max": round(emax, 4),
        "early": round(early, 4),
        "late": round(late, 4),
        "active_frames": int(active_frames),
        "energy_series": [round(x, 4) for x in energies],
        "capture_errors": capture_errors[:3],
        "pre_ind": pre_read.get("ind"),
        "post_ind": (series[-1] or {}).get("ind") if series else None,
        "css_animations": css_anims,
        "fps": fps,
        "flow": entry_flow,
    }


def probe_transition(page, clip: Dict[str, int], *, trigger_key: str = "ArrowRight") -> Dict[str, Any]:
    pre_png = page.screenshot(clip=clip)
    pre = page.evaluate(READ_JS)
    pre_g = to_gray(pre_png)
    press_nav_key(page, trigger_key)
    burst_g = []
    burst_t = []
    t0 = time.time()
    for _ in range(6):
        bp = page.screenshot(clip=clip)
        burst_g.append(to_gray(bp))
        burst_t.append(round((time.time() - t0) * 1000))
        page.wait_for_timeout(70)
    page.wait_for_timeout(650)
    post_png = page.screenshot(clip=clip)
    post = page.evaluate(READ_JS)
    post_g = to_gray(post_png)

    d_pre_post = frame_energy(pre_g, post_g)
    advanced = bool(
        (pre.get("ind") and post.get("ind") and post["ind"][0] != pre["ind"][0])
        or d_pre_post > 0.01
    )
    tween_frames = 0
    for g in burst_g:
        if frame_energy(pre_g, g) > 0.01 and frame_energy(g, post_g) > 0.01:
            tween_frames += 1
    if not advanced:
        kind = "none_or_stuck"
    elif tween_frames >= 1:
        kind = "animated"
    else:
        kind = "hard_cut"
    return {
        "kind": kind,
        "tween_frames": int(tween_frames),
        "advanced": advanced,
        "pre_ind": pre.get("ind"),
        "post_ind": post.get("ind"),
        "pre_post_delta": round(d_pre_post, 4),
        "burst_ms": burst_t,
    }
