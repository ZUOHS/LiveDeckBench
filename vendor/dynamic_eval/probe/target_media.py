from __future__ import annotations

import base64
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

from dynamic_eval.probe.temporal_media import ScreencastFrame, encode_mp4, export_keyframes


TARGET_BINDING_SCHEMA_VERSION = "dynamic_eval_declared_visual_target_binding_v1"

_VISUAL_TOKEN_ALIASES = {
    "声波": ("soundwave", "waveform"),
    "波形": ("waveform",),
    "脉冲": ("pulse",),
    "波纹": ("ripple", "wave"),
    "粒子": ("particle",),
    "光晕": ("glow",),
    "光线": ("light", "beam"),
    "曲线": ("curve",),
    "折线": ("line", "curve"),
    "网格": ("grid",),
    "轨迹": ("trail", "path"),
    "骆驼": ("camel",),
    "商队": ("caravan",),
}


def _normalized_tokens(values: Sequence[str]) -> list[str]:
    tokens: list[str] = []
    for value in values:
        normalized = re.sub(r"\s+", "", str(value or "").casefold())
        raw_tokens = re.findall(r"[a-z0-9]{2,}|[\u4e00-\u9fff]{2,}", normalized)
        expanded = list(raw_tokens)
        for chinese, aliases in _VISUAL_TOKEN_ALIASES.items():
            if chinese in normalized:
                expanded.extend(aliases)
        for token in expanded:
            if token not in tokens:
                tokens.append(token)
    return tokens


def _spatial_hint(values: Sequence[str]) -> str | None:
    compact = "".join(str(value or "").casefold().replace(" ", "") for value in values)
    if any(token in compact for token in ("右侧", "右边", "右卡", "right")):
        return "right"
    if any(token in compact for token in ("左侧", "左边", "左卡", "left")):
        return "left"
    if any(token in compact for token in ("上方", "顶部", "上边", "top")):
        return "top"
    if any(token in compact for token in ("下方", "底部", "下边", "bottom")):
        return "bottom"
    return None


def resolve_declared_visual_target(
    page: Any,
    *,
    carrier_type: str,
    target_labels: Sequence[str],
    location_candidates: Sequence[str] = (),
) -> Dict[str, Any]:


    labels = [str(value).strip() for value in target_labels if str(value).strip()]
    if not labels:
        return {
            "schema_version": TARGET_BINDING_SCHEMA_VERSION,
            "valid": False,
            "reason": "declared_target_labels_missing",
            "carrier_type": carrier_type,
            "target_labels": [],
        }
    rows = page.evaluate(
        r"""({carrierType,tokens}) => {
          const visible=el=>{const r=el.getBoundingClientRect();let node=el;
            while(node&&node.nodeType===1){const s=getComputedStyle(node);
              if(s.display==='none'||s.visibility==='hidden'||Number(s.opacity||'1')<=0.02)return false;
              node=node.parentElement;}
            return r.width>=24&&r.height>=18&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth;};
          const cssPath=node=>{if(node.id&&document.querySelectorAll(`#${CSS.escape(node.id)}`).length===1)return `#${CSS.escape(node.id)}`;
            const parts=[];let current=node;
            while(current&&current.nodeType===1&&current!==document.documentElement){const tag=current.tagName.toLowerCase();
              const siblings=current.parentElement?Array.from(current.parentElement.children).filter(row=>row.tagName===current.tagName):[current];
              parts.unshift(siblings.length>1?`${tag}:nth-of-type(${siblings.indexOf(current)+1})`:tag);
              const selector=parts.join(' > ');try{if(document.querySelectorAll(selector).length===1)return selector;}catch(_){}
              current=current.parentElement;}return parts.join(' > ');};
          const candidates=new Set(document.querySelectorAll([
            'canvas','svg','video','[role="img"]','figure','.visual','.viz','.chart','.plot','.map',
            '[class*="background" i]','[id*="background" i]','[class*="ambient" i]','[id*="ambient" i]',
            '[class^="bg-" i]','[class*=" bg-" i]','[id^="bg-" i]'
          ].join(',')));
          return [...candidates].filter(visible).map(el=>{const r=el.getBoundingClientRect();
            const className=typeof el.className==='string'?el.className:(el.getAttribute('class')||'');
            const identity=[el.id,className,el.getAttribute('aria-label')||'',
              el.getAttribute('data-label')||'',el.getAttribute('data-target')||'',el.tagName].join(' ').toLowerCase();
            const text=(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,800).toLowerCase();
            const semanticHits=tokens.filter(token=>(identity+text).replace(/\s+/g,'').includes(token)).length;
            const backgroundIdentity=/(^|[\s_-])(bg|background|ambient|backdrop)([\s_-]|$)/i.test(identity);
            const structural=(carrierType==='background_region'&&(el.tagName==='CANVAS'||backgroundIdentity))?4:0;
            const renderSurface=el.tagName==='CANVAS'||el.tagName==='VIDEO'?2:
              el.tagName==='SVG'||el.getAttribute('role')==='img'?1:0;
            const pageCoverage=Math.min(1,Math.max(0,r.width*r.height/(innerWidth*innerHeight)));
            return {selector:cssPath(el),tag:el.tagName.toLowerCase(),id:el.id||null,
              name:identity.slice(0,240),text:text.slice(0,240),bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
              semantic_hits:semanticHits,structural_score:structural,render_surface_score:renderSurface,
              coverage:Number(pageCoverage.toFixed(4)),
              score:semanticHits*10+structural+renderSurface+Math.min(2,pageCoverage*2)};});
        }""",
        {
            "carrierType": str(carrier_type or ""),
            "tokens": _normalized_tokens([*labels, *location_candidates]),
        },
    ) or []
    candidates = [dict(row) for row in rows if isinstance(row, Mapping)]
    spatial_hint = _spatial_hint([*labels, *location_candidates])
    if str(carrier_type or "") == "background_region" and spatial_hint:
        axis = 0 if spatial_hint in {"left", "right"} else 1
        boundary = 1280 if axis == 0 else 720
        low_side = spatial_hint in {"left", "top"}
        spatial_candidates = []
        for candidate in candidates:
            bbox = candidate.get("bbox") or [0, 0, 0, 0]
            coverage = float(candidate.get("coverage") or 0)
            center = float(bbox[axis]) + float(bbox[axis + 2]) / 2.0
            in_declared_region = (
                center <= boundary * 0.4
                if low_side
                else center >= boundary * 0.6
            )
            if (
                in_declared_region
                and coverage < 0.9
                and str(candidate.get("tag") or "") in {"svg", "canvas", "video", "div"}
            ):
                spatial_candidates.append(candidate)
        if spatial_candidates:
            ordered_spatial = sorted(
                spatial_candidates,
                key=lambda row: (
                    float((row.get("bbox") or [0, 0, 0, 0])[axis])
                    + float((row.get("bbox") or [0, 0, 0, 0])[axis + 2]) / 2.0
                ),
                reverse=not low_side,
            )
            ordered_spatial[0]["score"] = max(
                12.0, float(ordered_spatial[0].get("score") or 0)
            )
            ordered_spatial[0]["structural_binding_reason"] = (
                f"query_declared_spatial_{spatial_hint}_background_carrier"
            )
    if str(carrier_type or "") != "background_region":


        for candidate in candidates:
            if int(candidate.get("semantic_hits") or 0) <= 0:
                candidate["score"] = 0.0
    ranked = sorted(
        candidates,
        key=lambda row: (
            float(row.get("score") or 0),
            int(row.get("semantic_hits") or 0),
            float(row.get("coverage") or 0),
        ),
        reverse=True,
    )
    positive = [row for row in ranked if float(row.get("score") or 0) >= 3.0]
    if not positive and str(carrier_type or "") != "background_region":
        local_visuals = sorted(
            (
                row
                for row in candidates
                if str(row.get("tag") or "") in {"svg", "canvas", "video"}
                and 0.01 <= float(row.get("coverage") or 0) < 0.9
            ),
            key=lambda row: float(row.get("coverage") or 0),
            reverse=True,
        )
        if local_visuals and (
            len(local_visuals) == 1
            or float(local_visuals[0].get("coverage") or 0)
            >= float(local_visuals[1].get("coverage") or 0) * 1.8
        ):
            local_visuals[0]["score"] = 3.0
            local_visuals[0]["structural_binding_reason"] = (
                "unique_dominant_local_visual_surface"
            )
            positive = [local_visuals[0]]
        elif len(local_visuals) >= 2:
            hint = spatial_hint
            if hint:
                axis = 0 if hint in {"left", "right"} else 1
                reverse = hint in {"right", "bottom"}
                ordered = sorted(
                    local_visuals,
                    key=lambda row: float((row.get("bbox") or [0, 0])[axis]),
                    reverse=reverse,
                )
                first_box = ordered[0].get("bbox") or [0, 0, 0, 0]
                second_box = ordered[1].get("bbox") or [0, 0, 0, 0]
                separation = abs(float(first_box[axis]) - float(second_box[axis]))
                minimum = 0.08 * (1280 if axis == 0 else 720)
                if separation >= minimum:
                    ordered[0]["score"] = 3.0
                    ordered[0]["structural_binding_reason"] = (
                        f"query_declared_spatial_{hint}_local_visual"
                    )
                    positive = [ordered[0]]
    top = positive[0] if positive else None
    runner_up = positive[1] if len(positive) > 1 else None
    unique = bool(
        top
        and str(top.get("selector") or "")
        and (
            runner_up is None
            or float(top.get("score") or 0) > float(runner_up.get("score") or 0)
        )
    )
    if (
        unique
        and float((top or {}).get("coverage") or 0) >= 0.9
        and (
            spatial_hint
            or int((top or {}).get("semantic_hits") or 0) <= 0
        )
    ):


        unique = False


    visual_attribution = not unique
    full_page_allowed = str(carrier_type or "") == "background_region"
    approximate_bbox = {
        "left": [0, 0, 512, 720],
        "right": [768, 0, 512, 720],
        "top": [0, 0, 1280, 288],
        "bottom": [0, 432, 1280, 288],
    }.get(spatial_hint or "")
    return {
        "schema_version": TARGET_BINDING_SCHEMA_VERSION,
        "valid": True,
        "reason": (
            "unique_declared_visual_carrier"
            if unique
            else "multimodal_full_page_attribution"
        ),
        "binding_mode": (
            "unique_dom_carrier"
            if unique
            else "multimodal_full_page_attribution"
        ),
        "attribution_requires_visual_judge": visual_attribution,
        "carrier_type": str(carrier_type or ""),
        "target_labels": labels,
        "candidate_count": len(candidates),
        "ranked_candidates": ranked[:8],
        **(
            {
                "selector": str(top["selector"]),
                "bbox": list(top.get("bbox") or []),
                "tag": str(top.get("tag") or ""),
                "selected_candidate": top,
            }
            if unique and top
            else {
                "bbox": approximate_bbox or [0, 0, 1280, 720],
                "tag": "page",
                "full_page_allowed": full_page_allowed,
                "approximate_region": bool(approximate_bbox),
                "spatial_hint": spatial_hint,
            }
        ),
    }


def arm_canvas_target_capture(
    page: Any,
    *,
    selector: str,
    capture_id: str,
    fps: int,
    duration_s: float,
) -> Dict[str, Any]:


    return dict(
        page.evaluate(
            r"""({selector,captureId,fps,durationMs}) => {
              const rows=[...document.querySelectorAll(selector)];
              if(rows.length!==1)return {armed:false,reason:'selector_not_unique',count:rows.length};
              const canvas=rows[0];
              if(!(canvas instanceof HTMLCanvasElement))return {armed:false,reason:'target_not_canvas'};
              const state={frames:[],done:false,error:null,startedAt:performance.now()};
              window.__dynamicEvalTargetCaptures=window.__dynamicEvalTargetCaptures||{};
              window.__dynamicEvalTargetCaptures[captureId]=state;
              const interval=1000/Math.max(1,fps); let next=0;
              const sample=now=>{
                const elapsed=now-state.startedAt;
                if(elapsed+1>=next){
                  try{state.frames.push({tMs:elapsed,data:canvas.toDataURL('image/jpeg',0.88)});}
                  catch(error){state.error=String(error);state.done=true;return;}
                  next+=interval;
                }
                if(elapsed<durationMs)requestAnimationFrame(sample);else state.done=true;
              };
              requestAnimationFrame(sample);
              const rect=canvas.getBoundingClientRect();
              return {armed:true,count:1,tag:'canvas',bbox:[rect.x,rect.y,rect.width,rect.height],
                canvasWidth:canvas.width,canvasHeight:canvas.height};
            }""",
            {
                "selector": selector,
                "captureId": capture_id,
                "fps": int(fps),
                "durationMs": round(float(duration_s) * 1000),
            },
        )
        or {}
    )


def finish_canvas_target_capture(
    page: Any,
    *,
    capture_id: str,
    output: Path,
    fps: int,
    duration_s: float,
    keyframe_dir: Path,
    keyframe_times_s: Iterable[float],
    keyframe_prefix: str,
    origin_label: str,
) -> Dict[str, Any]:


    payload = page.evaluate(
        r"""captureId => {
          const bucket=window.__dynamicEvalTargetCaptures||{};
          const state=bucket[captureId];
          if(!state)return {found:false,frames:[]};
          delete bucket[captureId];
          return {found:true,done:state.done,error:state.error,frames:state.frames};
        }""",
        capture_id,
    ) or {}
    rows = payload.get("frames") if isinstance(payload, dict) else None
    if not payload.get("found") or not isinstance(rows, list) or len(rows) < 3:
        return {
            "available": False,
            "reason": str(payload.get("error") or "isolated_canvas_frames_incomplete"),
            "source_frame_count": len(rows or []),
        }
    origin = time.monotonic()
    frames = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        value = str(row.get("data") or "")
        if "," not in value:
            continue
        try:
            jpeg = base64.b64decode(value.split(",", 1)[1])
            elapsed_s = max(0.0, float(row.get("tMs") or 0.0) / 1000.0)
        except (TypeError, ValueError):
            continue
        frames.append(
            ScreencastFrame(
                received_at=origin + elapsed_s,
                jpeg=jpeg,
                browser_timestamp=None,
            )
        )
    result = encode_mp4(
        frames,
        output,
        origin=origin,
        fps=fps,
        duration_s=duration_s,
        output_size=(1280, 720),
    )
    result["source_frame_count"] = len(frames)
    result["origin"] = origin_label
    result["isolated_target_layer"] = True
    result["keyframes"] = export_keyframes(
        frames,
        keyframe_dir,
        origin=origin,
        requested_times_s=keyframe_times_s,
        filename_prefix=keyframe_prefix,
    )
    return result


__all__ = [
    "arm_canvas_target_capture",
    "finish_canvas_target_capture",
    "resolve_declared_visual_target",
]
