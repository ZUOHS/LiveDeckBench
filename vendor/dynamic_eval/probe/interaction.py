from __future__ import annotations

import difflib
import hashlib
import html
import json
import math
import os
import re
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from dynamic_eval.benchmark_compat import (
    HoverMotionSpec,
    HoverTargetBinding,
    collect_hover_motion_evidence,
    locator_prompt,
    parse_locator_decision,
    project_candidates,
    slider_pointer_steps,
)

from .animation import frame_energy, to_gray
from .browser import (
    READ_JS,
    is_context_destroyed_error,
    nav_to_page,
    page_identity_changed,
)

HOVER_MOTION_STRATEGY = "interaction.hover_motion_timeline"
HOVER_MOTION_DISPATCH_VERSION = "dynamic_eval_hover_motion_dispatch_v1"
HOVER_MOTION_ACTION_TIMELINE_VERSION = "dynamic_eval_hover_motion_action_timeline_v1"

_ACTIVE_STATE_CLASS_PARTS = {"active", "selected", "current", "on", "act"}
_NEGATED_ACTIVE_STATE_CLASS_PARTS = {"in", "non", "not"}


def _candidate_initial_state_observed(candidate: Mapping[str, Any]) -> bool:
    if candidate.get("active_like") is True:
        return True
    for field in ("class_name", "name"):
        parts = [
            part
            for part in re.split(r"[\s_-]+", str(candidate.get(field) or "").lower())
            if part
        ]
        if any(
            part in _ACTIVE_STATE_CLASS_PARTS
            and (index == 0 or parts[index - 1] not in _NEGATED_ACTIVE_STATE_CLASS_PARTS)
            for index, part in enumerate(parts)
        ):
            return True
    return False


DISCOVER_JS = r"""
() => {
  const styleVisible=el=>{let node=el, depth=0;
    while(node&&node.nodeType===1&&depth<40){
      const s=getComputedStyle(node);
      if(s.display==='none'||s.visibility==='hidden'||Number(s.opacity||'1')<=0.05) return false;
      node=node.parentElement; depth++;
    }
    return true;
  };
  const vis=(el,minW=6,minH=6)=>{const r=el.getBoundingClientRect();
    return styleVisible(el)&&r.width>minW&&r.height>minH&&r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth;};
  const bb=el=>{const r=el.getBoundingClientRect();return [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)];};
  const hit=el=>{const r=el.getBoundingClientRect(),x=Math.min(innerWidth-1,Math.max(0,r.left+r.width/2)),y=Math.min(innerHeight-1,Math.max(0,r.top+r.height/2));
    const top=document.elementFromPoint(x,y); return !!top&&(top===el||el.contains(top));};
  const text=el=>(el.innerText||el.textContent||'').trim().slice(0,80);
  const role=el=>(el.getAttribute('role')||'').toLowerCase();
  const activeClass=cls=>{const parts=String(cls||'').toLowerCase().split(/[\s_-]+/).filter(Boolean),active=new Set(['active','selected','current','on','act']),negated=new Set(['in','non','not']);return parts.some((part,index)=>active.has(part)&&(index===0||!negated.has(parts[index-1])));};
  const out=[]; const seen=new Set();
  const dataOwner=el=>el.closest?.('[data-i],[data-index],[data-step]')||el;
  const name=el=>{const owner=dataOwner(el);return ((el.id||'')+' '+(typeof el.className==='string'?el.className:'')+' '+(el.getAttribute('aria-label')||'')+' '+(el.getAttribute('data-action')||'')+' '+(el.getAttribute('data-target')||'')+' '+(el.getAttribute('data-field')||'')+' '+(el.getAttribute('data-f')||'')+' '+(el.getAttribute('data-key')||'')+' '+(owner.getAttribute('data-i')||'')+' '+(owner.getAttribute('data-index')||'')+' '+(owner.getAttribute('data-step')||'')).trim().slice(0,160);};
  const context=el=>{const parts=[];let node=el.parentElement,depth=0;
    while(node&&node.nodeType===1&&depth<4&&!node.matches('.slide,section[data-slide],[data-slide],#deck,body')){
      const tx=(node.innerText||node.textContent||'').replace(/\s+/g,' ').trim();
      const nm=name(node);
      if(tx)parts.push(tx.slice(0,240));
      if(nm)parts.push(nm);
      node=node.parentElement;depth++;
    }
    return parts.join(' | ').slice(0,720);
  };
  const cover=el=>{
    const r=el.getBoundingClientRect();
    const x=Math.min(innerWidth-1,Math.max(0,r.left+r.width/2));
    const y=Math.min(innerHeight-1,Math.max(0,r.top+r.height/2));
    const top=document.elementFromPoint(x,y);
    if(!top) return {hit:false, coveredBy:null};
    const h=top===el||el.contains(top);
    return {hit:h, coveredBy:h?null:{tag:top.tagName.toLowerCase(), id:top.id||'', className:typeof top.className==='string'?top.className.slice(0,80):'', text:(top.innerText||top.textContent||'').trim().slice(0,60)}};
  };
  const semanticRoot=el=>el.closest('[data-field],[data-f],[data-key],.field-row,.pkt-field,.packet-field,.packet-line,[class*=field],tr,[role=row],[class~=row],[class$="-row"],[class*="-row-"],[class~=column],[class$="-column"],[class*="-column-"],[class~=col],[class$="-col"],[class*="-col-"],[class*=step],[class*=icon],[class*=feature],[class*=action],button,a,[role=button],[onclick],[data-action],[data-target]')||el;
  const rootKey=el=>{const root=semanticRoot(el),r=root.getBoundingClientRect();return [root.id||'',typeof root.className==='string'?root.className:'',root.getAttribute('data-field')||root.getAttribute('data-f')||root.getAttribute('data-key')||'',text(root).slice(0,80),Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)].join('|');};
  const add=(el,type,why,opts={})=>{
    const s=getComputedStyle(el),r=el.getBoundingClientRect();
    const transparentRange=type==='slider'&&el.matches('input[type=range]')
      &&s.display!=='none'&&s.visibility!=='hidden'&&s.pointerEvents!=='none'
      &&r.width>18&&r.height>2&&r.bottom>0&&r.top<innerHeight&&r.right>0&&r.left<innerWidth;
    if(seen.has(el)||(!transparentRange&&!vis(el, type==='slider'?18:6, type==='slider'?2:6)))return;
    const allowCovered=!!opts.allowCovered;
    const cov=cover(el);
    if((type==='click'||type==='slider')&&!allowCovered&&!cov.hit)return;
    seen.add(el);
    const activeLike=(()=>{let node=el,depth=0;
      while(node&&node.nodeType===1&&depth<12){
        if(node!==el&&node.matches&&node.matches('.slide,section[data-slide],[data-slide],#deck,body')) break;
        const cls=(typeof node.className==='string'?node.className:'');
        if(node.getAttribute('aria-selected')==='true'||node.getAttribute('aria-pressed')==='true'||node.getAttribute('data-active')==='true'||activeClass(cls)) return true;
        node=node.parentElement; depth++;
      }
      if(type==='click'&&el.parentElement){
        const fingerprint=node=>{
          const s=getComputedStyle(node);
          return [s.fill,s.stroke,s.color,s.backgroundColor,s.borderColor,s.boxShadow,s.opacity,s.filter].join('|');
        };
        const r=el.getBoundingClientRect();
        const peers=[...el.parentElement.children].filter(peer=>{
          if(peer===el||peer.tagName!==el.tagName)return false;
          const pr=peer.getBoundingClientRect();
          return pr.width>0&&pr.height>0&&Math.abs(pr.width-r.width)<=2&&Math.abs(pr.height-r.height)<=2;
        });
        if(peers.length>=2){
          const own=fingerprint(el);
          const counts=new Map();
          for(const peer of peers){
            const value=fingerprint(peer);
            counts.set(value,(counts.get(value)||0)+1);
          }
          if(!counts.has(own)&&Math.max(...counts.values())>=2)return true;
        }
      }
      return false;
    })();
    const root=semanticRoot(el);
    window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
    const evalId=el.getAttribute('data-eval-candidate')||String(window.__dynamicEvalCandidateSeq);
    el.setAttribute('data-eval-candidate',evalId);
    out.push({type, why, tag:el.tagName.toLowerCase(), input_type:(el.getAttribute('type')||'').toLowerCase(), role:role(el), text:text(el), name:name(el), context:context(el), listener_types:(el.getAttribute('data-eval-listeners')||'').split(/\s+/).filter(Boolean), eval_id:evalId, bbox:bb(el), cursor:getComputedStyle(el).cursor||'', hit_test:cov.hit, covered_by:cov.coveredBy, active_like:activeLike, semantic_root_key:rootKey(el), semantic_root_bbox:bb(root)}); };

  document.querySelectorAll('input[type=range],[role=slider],[aria-valuenow],[aria-valuemin],[aria-valuemax]').forEach(e=>add(e,'slider','semantic-slider',{allowCovered:true}));
  document.querySelectorAll('[id*=slider i],[class*=slider i],[id*=scrub i],[class*=scrub i]').forEach(e=>{
    const handle=e.querySelector('[id*=thumb i],[class*=thumb i],[id*=handle i],[class*=handle i],[id*=knob i],[class*=knob i]');
    const track=e.querySelector('[id*=track i],[class*=track i],[id*=rail i],[class*=rail i]');
    if(handle&&track) add(e,'slider','semantic-slider',{allowCovered:true});
  });
  document.querySelectorAll('input[type=submit],input[type=button]').forEach(e=>add(e,'click','semantic-submit',{allowCovered:true}));
  document.querySelectorAll('input:not([type=range]):not([type=hidden]):not([type=submit]):not([type=button]),textarea,[contenteditable=true],[role=textbox]').forEach(e=>add(e,'input','semantic-input',{allowCovered:true}));
  document.querySelectorAll('[data-eval-listeners]').forEach(e=>{
    const types=(e.getAttribute('data-eval-listeners')||'').split(/\s+/);
    if(types.some(t=>['click','mousedown','pointerdown','input','change'].includes(t))) add(e,'click','runtime-listener',{allowCovered:true});
    else if(types.some(t=>['mouseenter','mouseover','mousemove','pointermove','wheel'].includes(t))) add(e,'visual','runtime-listener',{allowCovered:true});
  });
  for(const e of document.querySelectorAll('*')){
    if(typeof e.onclick==='function') add(e,'click','onclick-handler',{allowCovered:true});
  }
  document.querySelectorAll('[data-field],[data-f],[data-key],.field-row,.pkt-field,.packet-field,[class*=field],[class*=packet]').forEach(e=>add(e,'click','semantic-field',{allowCovered:true}));
  const hoverTriggers=new Set();
  const collectHoverRules=rules=>{
    for(const rule of Array.from(rules||[])){
      const selector=rule.selectorText||'';
      if(selector.includes(':hover')){
        for(const part of selector.split(',')){
          const trigger=part.slice(0,part.indexOf(':hover')).trim();
          if(!trigger)continue;
          try{document.querySelectorAll(trigger).forEach(el=>hoverTriggers.add(el));}catch(_){}
        }
      }
      if(rule.cssRules&&rule.cssRules.length)collectHoverRules(rule.cssRules);
    }
  };
  for(const sheet of Array.from(document.styleSheets||[])){
    try{collectHoverRules(sheet.cssRules);}catch(_){}
  }
  hoverTriggers.forEach(e=>add(e,e.matches('button,a,[role=button],[onclick],[data-action]')?'click':'visual','css-hover',{allowCovered:true}));
  document.querySelectorAll('button,a,[role=button],[onclick],[data-action],[data-target],tr,[role=row],[class~=row],[class$="-row"],[class*="-row-"],[class~=column],[class$="-column"],[class*="-column-"],[class~=col],[class$="-col"],[class*="-col-"],[class*=step],[class*=icon],[class*=feature],[class*=action],.tab,.hotspot,.dot,.card,.cell,.node,.point,.marker,.planet,.portrait,.branch,.cta,.nav-dot').forEach(e=>add(e,'click','semantic-click'));
  document.querySelectorAll('canvas').forEach(e=>add(e,'canvas','canvas'));
  document.querySelectorAll('img,svg,video,[role=img],figure,.figure,.visual,.viz,.chart,.plot,.map,.timeline,.node,.point,.marker,.region,.area,.panel,.tile,.item').forEach(e=>add(e,'visual','visual-candidate'));

  const listeners=(window.__listeners||[]);
  const listenerTypes=listeners.map(l=>l.type);
  const hasPointer=listenerTypes.some(t=>['pointerdown','mousedown'].indexOf(t)>=0);
  for(const el of document.querySelectorAll('*')){
    if(seen.has(el)) continue;
    const name=((el.id||'')+' '+(typeof el.className==='string'?el.className:'')+' '+(el.getAttribute('aria-label')||'')).toLowerCase();
    const r=el.getBoundingClientRect();
    const localListeners=(el.getAttribute('data-eval-listeners')||'').split(/\s+/);
    const ownsDrag=localListeners.some(t=>['pointerdown','mousedown','touchstart','input','change'].includes(t));
    const handleSelector='[id*=thumb i],[class*=thumb i],[id*=handle i],[class*=handle i],[id*=knob i],[class*=knob i],[id*=cursor i],[class*=cursor i],[id*=playhead i],[class*=playhead i]';
    const trackSelector='[id*=track i],[class*=track i],[id*=rail i],[class*=rail i]';
    const hasHandle=Boolean(el.querySelector(handleSelector));
    const hasTrack=Boolean(el.querySelector(trackSelector));
    const parent=el.parentElement;
    const pairedInParent=Boolean(parent&&parent.querySelector(handleSelector)&&parent.querySelector(trackSelector));
    const dragCursor=['grab','grabbing','ew-resize','ns-resize','col-resize','row-resize'].includes(getComputedStyle(el).cursor);
    const structurallyActionable=ownsDrag||(hasHandle&&hasTrack)||pairedInParent||dragCursor;
    if(/(slider|range|track|rail|thumb|handle|knob|scrub|cursor|playhead)/.test(name) && structurallyActionable && r.width>18 && r.height>2){
      add(el,'slider','track-handle');
    }
  }
  let n=0;
  for(const el of document.querySelectorAll('*')){
    if(n>70)break; if(seen.has(el))continue;
    try{ if(getComputedStyle(el).cursor==='pointer'&&vis(el)){ add(el,'click','cursor-pointer'); n++; } }catch(_){}
  }
  document.querySelectorAll('svg circle,svg rect,svg path,svg polygon,svg polyline,svg ellipse,svg text,svg g').forEach(e=>add(e,'visual','svg-shape'));
  const html=document.documentElement.outerHTML || '';
  const activeSlide=document.querySelector('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]');
  const activeRect=activeSlide?activeSlide.getBoundingClientRect():null;
  const activeIntersection=activeRect?Math.max(0,Math.min(innerWidth,activeRect.right)-Math.max(0,activeRect.left))*Math.max(0,Math.min(innerHeight,activeRect.bottom)-Math.max(0,activeRect.top)):0;
  const staticHints={
    wheel:/OrbitControls|addEventListener\(['"]wheel|onwheel/i.test(html),
    drag:/OrbitControls|addEventListener\(['"](pointerdown|mousedown)|onpointerdown|onmousedown/i.test(html),
    slider:/role=['"]slider|aria-valuenow|type=['"]range/i.test(html),
    hoverCss:/:hover\b/i.test(html),
    activeSlideFound:!!activeSlide,
    activeSlideInViewport:!!activeSlide&&activeIntersection>=Math.min(12000,Math.max(1,activeRect.width*activeRect.height*0.08))
  };
  return {cands:out.slice(0,250), listeners:listenerTypes, staticHints};
}
"""


def discover(page) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    d = page.evaluate(DISCOVER_JS)
    cands = d["cands"]
    listeners = set(d.get("listeners") or [])
    static_hints = d.get("staticHints") or {}
    has_wheel = "wheel" in listeners or bool(static_hints.get("wheel"))
    has_hover = bool({"mouseover", "mouseenter", "pointermove", "mousemove"} & listeners)
    has_drag = bool({"pointerdown", "mousedown"} & listeners) or bool(static_hints.get("drag"))

    def prio(c):
        if c["type"] == "slider":
            return 0
        if c["type"] == "click" and (c["tag"] in ("button", "a") or c["text"]):
            return 1
        if c["type"] == "canvas" and (has_wheel or has_drag):
            return 2
        if c["type"] == "canvas":
            return 3
        return 4

    return sorted(cands, key=prio), {
        "wheel": has_wheel,
        "hover": has_hover,
        "drag": has_drag,
        "listeners": sorted(listeners),
        "static_hints": static_hints,
    }


def _normalize_target_text(value: str) -> str:

    normalized = unicodedata.normalize("NFKC", str(value or "")).lower()
    normalized = re.sub(r"\s+", " ", normalized).strip()


    while re.search(r"[\u4e00-\u9fff]\s+[\u4e00-\u9fff]", normalized):
        normalized = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", normalized)
    return normalized


def _target_tokens(value: str) -> List[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", _normalize_target_text(value))
        if len(token) >= 2 or token.isdigit() or bool(re.fullmatch(r"[a-z]", token))
    ]


def _target_token_present(haystack: str, token: str) -> bool:

    if re.fullmatch(r"[a-z0-9]+", token):
        return bool(
            re.search(
                rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])",
                haystack,
            )
        )
    return token in haystack


_ADVANCE_CONTROL_RE = re.compile(
    r"(?:下一步|下一个|继续|推进|展开下一(?:步|项)|\b(?:next|continue|advance)\b)",
    re.IGNORECASE,
)
_ADVANCE_CONTROL_GLYPH_RE = re.compile(r"^[\s▶▷▸►→›»]+$")


def _candidate_matches_advance_control(candidate: Dict[str, Any], target: str, *, action: str) -> bool:

    if action != "click" or not _ADVANCE_CONTROL_RE.search(_normalize_target_text(target)):
        return False
    if _is_nav_like(candidate) or _candidate_action_affinity(candidate, action) < 3:
        return False
    own = " ".join(
        str(candidate.get(key) or "")
        for key in ("text", "name", "role", "aria_label")
    ).strip()
    normalized = _normalize_target_text(own)
    return bool(
        _ADVANCE_CONTROL_RE.search(normalized)
        or _ADVANCE_CONTROL_GLYPH_RE.fullmatch(own)
    )


def _declared_step_ordinal(value: str) -> Optional[int]:
    normalized = _normalize_target_text(value)
    for pattern in (
        r"\bstep[\s._:-]*0*(\d{1,2})\b",
        r"第\s*0*(\d{1,2})\s*步",
        r"(?:步骤|阶段)[\s._:-]*0*(\d{1,2})",
    ):
        match = re.search(pattern, normalized, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


def _candidate_matches_step_ordinal(candidate: Dict[str, Any], target: str, *, action: str) -> bool:

    ordinal = _declared_step_ordinal(target)
    if ordinal is None or action != "click":
        return False
    if candidate.get("hit_test") is False or _candidate_action_affinity(candidate, action) < 3:
        return False
    text = _normalize_target_text(str(candidate.get("text") or ""))
    name = _normalize_target_text(str(candidate.get("name") or ""))
    own = _normalize_target_text(f"{text} {name} {candidate.get('role') or ''}")
    explicit = _declared_step_ordinal(own)
    if explicit is not None:
        return explicit == ordinal
    if not re.search(r"(?:^|[\s_-])(?:step|stage)(?:$|[\s_-])", own, re.IGNORECASE):
        return False


    visual_ordinal = re.match(r"^\s*(?:#|no\.?\s*)?0*(\d{1,2})(?!\d)", text)
    return bool(visual_ordinal and int(visual_ordinal.group(1)) == ordinal)


_GENERIC_TARGET_MARKER_RE = re.compile(
    r"(?:某(?:个|一|格|张)|任(?:一|意)(?:个)?|其中(?:一|任意)(?:个)?|字段|立体模型|三维模型|3d\s*(?:model|object)|(?:行动|预约|申请|预订)按钮|(?:action\s*button|cta|pre-?order\s*button)|(?:曲线|图表|轨迹).*点|\bany\b|\bone\s+of\b|\b(?:an?|one)\s+(?=(?:case|card|item|cell|tile|node|point|head|row|column|step|icon|button|field|model|object)\b))",
    re.IGNORECASE,
)

_GENERIC_TARGET_FAMILIES: Tuple[Tuple[re.Pattern[str], Tuple[str, ...]], ...] = (
    (re.compile(r"阵列.*格|格子|某一格|某格|\b(?:cell|tile|spacer|grid\s*cell)\b", re.I), ("spacer", "cell", "tile", "grid", "阵列", "格")),
    (re.compile(r"案例|示例|\b(?:case|example|application|app\s*card)\b", re.I), ("case", "card", "example", "application", "app", "案例")),
    (re.compile(r"曲线.*点|图表.*点|数据点|热点|标记点|\b(?:data\s*point|hotspot|marker|point|curve\s*point)\b", re.I), ("point", "hotspot", "marker", "dot", "curve", "plot", "chart", "数据点", "热点", "曲线")),
    (re.compile(r"\bhead\b|注意力头", re.I), ("head", "注意力头")),
    (re.compile(r"节点|\bnode\b", re.I), ("node", "节点")),
    (re.compile(r"(?:某张)?卡(?:片)?|项目|条目|某一块|板块|区块|\b(?:card|item|block|section)\b", re.I), ("card", "item", "panel", "tile", "block", "卡片", "条目", "板块")),
    (re.compile(r"表格行|某一行|任意(?:一)?行|\b(?:table\s*)?row\b", re.I), ("row", "table-row", "行")),
    (re.compile(r"(?:表格)?列|某一列|\b(?:table\s*)?(?:column|col)\b", re.I), ("column", "col", "列")),
    (re.compile(r"字段|\bfield\b", re.I), ("field", "字段", "semantic-field")),
    (re.compile(r"步骤|阶段|\b(?:step|stage)\b", re.I), ("step", "stage", "步骤", "阶段")),
    (re.compile(r"(?:功能)?图标|\b(?:feature\s*)?icon\b", re.I), ("icon", "feature", "功能", "图标")),
    (re.compile(r"(?:行动|操作|预约|申请|预订)?按钮|\b(?:action\s*)?(?:button|cta)\b", re.I), ("button", "cta", "action", "pre-order", "reserve", "request", "按钮")),
    (re.compile(r"立体模型|三维模型|3d\s*(?:model|object)|\b(?:model|object)\b", re.I), ("model", "object", "3d", "ring", "模型")),
)


def _generic_target_family_terms(target: str) -> Tuple[str, ...]:
    if not _GENERIC_TARGET_MARKER_RE.search(target):
        return ()
    for pattern, terms in _GENERIC_TARGET_FAMILIES:
        if pattern.search(target):
            return terms
    return ()


def _candidate_matches_generic_target(candidate: Dict[str, Any], target: str, *, action: str) -> bool:
    family_terms = _generic_target_family_terms(target)
    if not family_terms or _is_nav_like(candidate):
        return False
    candidate_type = str(candidate.get("type") or "")
    if action == "click" and candidate_type != "click":
        return False
    if action == "slider" and candidate_type != "slider":
        return False
    if action == "text-input" and candidate_type != "input":
        return False
    if action == "hover" and candidate_type not in {"click", "visual", "canvas"}:
        return False
    if candidate.get("hit_test") is False:
        return False
    haystack = " ".join(
        str(candidate.get(key) or "")
        for key in ("text", "name", "context", "why")
    ).lower()
    if family_terms[0] == "head":
        own_semantics = " ".join(str(candidate.get(key) or "") for key in ("text", "name")).lower()
        return "head" in own_semantics or (bool(candidate.get("listener_types")) and "head" in haystack)
    semantic_hit = any(term.lower() in haystack for term in family_terms)
    if family_terms[0] == "row":
        structural_name = " ".join(
            str(candidate.get(key) or "") for key in ("name", "role")
        ).lower()
        semantic_hit = (
            bool(re.search(r"(?:^|[\s_-])(?:table-?row|row)(?:$|[\s_-])", structural_name))
            or str(candidate.get("tag") or "") == "tr"
            or str(candidate.get("role") or "") == "row"
        )
    elif family_terms[0] == "column":
        semantic_hit = semantic_hit or bool(re.search(r"(?:^|[\s_-])(?:col|column)(?:$|[\s_-])", str(candidate.get("name") or ""), re.I))
    elif family_terms[0] == "button":
        semantic_hit = semantic_hit or str(candidate.get("tag") or "") in {"button", "a"}
    elif family_terms[0] == "step":
        own_semantics = " ".join(
            str(candidate.get(key) or "") for key in ("text", "name", "role")
        ).lower()
        semantic_hit = bool(re.search(r"(?:^|[\s_-])(?:step|stage)(?:$|[\s_:-])|步骤|阶段", own_semantics))
        if re.search(r"replay|reset|restart|重播|重来|复位", own_semantics, re.I):
            semantic_hit = False
    elif family_terms[0] == "node":
        tag = str(candidate.get("tag") or "")
        semantic_hit = semantic_hit or (
            tag in {"circle", "ellipse", "g", "path", "canvas", "svg"}
            and _candidate_action_affinity(candidate, action) > 0
        )
    if family_terms[0] in {"row", "column", "step", "icon", "button"}:
        return semantic_hit and _candidate_action_affinity(candidate, action) > 0
    if family_terms[0] == "model":
        return semantic_hit and str(candidate.get("tag") or "") in {"canvas", "svg", "div"} and _candidate_action_affinity(candidate, action) > 0
    if semantic_hit:
        return True
    if family_terms[0] == "spacer":


        if bool(re.search(r"(?:^|[\s_-])sp(?:$|\s)", haystack, re.I)):
            return True
        return str(candidate.get("tag") or "") in {"canvas", "svg"} and bool(candidate.get("listener_types"))
    if family_terms[0] == "card":
        bbox = candidate.get("bbox") or [0, 0, 0, 0]
        has_pointer_listener = bool(set(candidate.get("listener_types") or ()) & {"click", "mouseenter", "mouseover", "mousemove", "pointermove"})
        area = max(0, float(bbox[2] or 0)) * max(0, float(bbox[3] or 0))
        return has_pointer_listener and 80 <= bbox[2] and 48 <= bbox[3] and area <= 650_000 and len(str(candidate.get("text") or "").strip()) >= 2
    if family_terms[0] == "point":
        return str(candidate.get("tag") or "") in {"canvas", "svg"} and bool(candidate.get("listener_types"))
    return False


def _candidate_action_affinity(candidate: Dict[str, Any], action: str) -> int:

    listeners = set(candidate.get("listener_types") or ())
    tag = str(candidate.get("tag") or "")
    cursor = str(candidate.get("cursor") or "")
    why = str(candidate.get("why") or "")
    if action == "inspect":
        return 5 if candidate.get("hit_test") is not False else 0
    if action == "slider":
        return 4 if candidate.get("type") == "slider" else 0
    if action == "text-input":
        if candidate.get("type") == "input" or tag in {"input", "textarea"} or str(candidate.get("role") or "") == "textbox":
            return 5
        return 0
    if action == "drag":
        if listeners & {"pointerdown", "mousedown", "touchstart"}:
            return 5
        return 1 if tag in {"canvas", "svg"} and candidate.get("hit_test") is not False else 0
    if action == "mousemove":
        if listeners & {"mousemove", "pointermove"}:
            return 5
        return 2 if tag in {"canvas", "svg"} and candidate.get("hit_test") is not False else 0
    if action == "hover":
        if listeners & {"mouseenter", "mouseover", "mousemove", "pointermove"}:
            return 5
        if why == "css-hover":
            return 5
        if cursor == "pointer" or tag in {"button", "a"}:
            return 3
        return 1 if why == "semantic-click" and candidate.get("hit_test") is not False else 0
    if listeners & {"click", "pointerdown", "mousedown"}:
        return 5
    if tag in {"button", "a"} or cursor == "pointer" or why == "onclick-handler":
        return 3
    return 1 if why in {"semantic-click", "semantic-field"} and candidate.get("hit_test") is not False else 0


def _candidate_matches_declared_target(candidate: Dict[str, Any], target: str) -> bool:
    haystack = _normalize_target_text(
        f"{candidate.get('text', '')} {candidate.get('name', '')} {candidate.get('context', '')}"
    )
    alternatives = [part.strip() for part in re.split(r"[/|｜]", target) if part.strip()]
    for alternative in alternatives or [target]:
        tokens = _target_tokens(alternative)
        if tokens and all(_target_token_present(haystack, token) for token in tokens):
            return True
    return False


def _candidate_own_text_matches_declared_target(candidate: Dict[str, Any], target: str) -> bool:

    if _declared_step_ordinal(target) is not None:
        return _candidate_matches_step_ordinal(candidate, target, action="click")
    own_text = str(candidate.get("text") or "").strip()


    haystack = _normalize_target_text(
        own_text if own_text else str(candidate.get("name") or "")
    )
    alternatives = [part.strip() for part in re.split(r"[/|｜]", target) if part.strip()]
    return any(
        (tokens := _target_tokens(alternative))
        and all(_target_token_present(haystack, token) for token in tokens)
        for alternative in alternatives or [target]
    )


def _candidate_own_label_is_unique_target_key(
    candidate: Dict[str, Any],
    target: str,
    *,
    declared_targets: List[str],
    action: str,
) -> bool:


    if (
        candidate.get("hit_test") is False
        or _is_nav_like(candidate)
        or _candidate_action_affinity(candidate, action) < 3
    ):
        return False
    own_text = _normalize_target_text(str(candidate.get("text") or ""))
    if not own_text:
        structural_name = _normalize_target_text(str(candidate.get("name") or ""))
        if re.search(r"[a-z]{3,}|[\u4e00-\u9fff]{2,}", structural_name):
            own_text = structural_name
    target_text = _normalize_target_text(target)
    if not own_text or not target_text:
        return False
    keys = [
        token
        for token in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", own_text)
        if len(token) >= 2 and not token.isdigit()
    ]
    normalized_targets = [_normalize_target_text(value) for value in declared_targets]


    return any(
        _target_token_present(target_text, key)
        and sum(
            _target_token_present(declared, key) for declared in normalized_targets
        )
        == 1
        for key in keys
    )


def _candidate_fuzzy_matches_declared_target(
    candidate: Dict[str, Any],
    target: str,
    *,
    action: str,
) -> bool:


    candidate_type = str(candidate.get("type") or "")
    if action == "click" and candidate_type != "click":
        return False
    if action == "hover" and candidate_type not in {"click", "visual"}:
        return False
    if action == "text-input" and candidate_type != "input":
        return False
    if candidate.get("hit_test") is False or _is_nav_like(candidate):
        return False
    pointer_evidence = (
        candidate_type == "input"
        or bool(candidate.get("listener_types"))
        or candidate.get("cursor") == "pointer"
        or candidate.get("tag") in {"button", "a"}
    )
    if not pointer_evidence:
        return False
    haystack = _normalize_target_text(" ".join(
        str(candidate.get(key) or "")
        for key in ("text", "name", "context")
    ))
    normalized_target = _normalize_target_text(target)
    latin = re.findall(r"[a-z0-9]+", normalized_target)
    if latin and not all(token in haystack for token in latin):
        return False
    chinese_runs = re.findall(r"[\u4e00-\u9fff]+", normalized_target)
    bigrams = [run[index:index + 2] for run in chinese_runs for index in range(len(run) - 1)]
    if not bigrams:
        return bool(latin)
    hits = sum(1 for gram in bigrams if gram in haystack)
    minimum_hits = 1 if latin else (2 if len(bigrams) >= 4 else 1)
    minimum_ratio = 0.2 if len(bigrams) >= 4 else 0.5
    return hits >= minimum_hits and hits / len(bigrams) >= minimum_ratio


def _structured_target_aliases(target: str) -> Tuple[str, ...]:


    normalized = re.sub(r"\s+", "", str(target or "")).lower()
    month_names = (
        ("一月", "jan", "january"),
        ("二月", "feb", "february"),
        ("三月", "mar", "march"),
        ("四月", "apr", "april"),
        ("五月", "may"),
        ("六月", "jun", "june"),
        ("七月", "jul", "july"),
        ("八月", "aug", "august"),
        ("九月", "sep", "sept", "september"),
        ("十月", "oct", "october"),
        ("十一月", "nov", "november"),
        ("十二月", "dec", "december"),
    )
    for aliases in month_names:
        if normalized in aliases:
            return tuple(value for value in aliases if value != normalized)
    return ()


def _generic_button_target_rank(candidate: Dict[str, Any], target: str) -> int:

    normalized = str(target or "").strip().lower()
    if not re.search(r"(?:按钮|\bbutton\b|\bcta\b)", normalized):
        return 0
    tag = str(candidate.get("tag") or "").strip().lower()
    role = str(candidate.get("role") or "").strip().lower()
    if tag == "button" or role == "button":
        return 0
    if tag == "a":
        return 2
    return 1


def _declared_target_candidates(
    candidates: List[Dict[str, Any]],
    target: str,
    *,
    action: str = "click",
    aliases: Tuple[str, ...] = (),
) -> List[Dict[str, Any]]:
    labels = (target, *aliases, *_structured_target_aliases(target))
    matched = [
        candidate
        for candidate in candidates
        if not _is_nav_like(candidate)
        and any(
            _candidate_matches_declared_target(candidate, label)
            or _candidate_matches_generic_target(candidate, label, action=action)
            or _candidate_matches_advance_control(candidate, label, action=action)
            or _candidate_matches_step_ordinal(candidate, label, action=action)
            or _candidate_fuzzy_matches_declared_target(candidate, label, action=action)
            for label in labels
        )
    ]
    matched.sort(
        key=lambda candidate: (
            0 if action == "slider" and candidate.get("tag") == "input" else 1 if action == "slider" else 0,
            0 if action == "slider" and candidate.get("role") == "slider" else 1 if action == "slider" else 0,
            _generic_button_target_rank(candidate, target),
            0 if any(_candidate_own_text_matches_declared_target(candidate, label) for label in labels) else 1,
            0 if any(_candidate_matches_advance_control(candidate, label, action=action) for label in labels) else 1,
            0 if any(_candidate_matches_step_ordinal(candidate, label, action=action) for label in labels) else 1,
            0 if any(_candidate_fuzzy_matches_declared_target(candidate, label, action=action) for label in labels) else 1,
            -_candidate_action_affinity(candidate, action),
            bool(candidate.get("active_like")) if action == "click" else False,
            0 if candidate.get("hit_test", True) else 1,
            0 if action == "slider" and candidate.get("tag") == "input" else 1,
            0 if action == "slider" and candidate.get("role") == "slider" else 1,
            0 if action == "slider" and candidate.get("type") == "slider" else 1,
            0 if action == "hover" and candidate.get("cursor") == "pointer" else 1,
            0 if candidate.get("listener_types") or candidate.get("why") == "onclick-handler" else 1,
            0 if action == "click" and candidate.get("type") == "click" else 1,
            0 if action == "click" and candidate.get("tag") in {"button", "a"} else 1,
            _candidate_area(candidate),
        )
    )
    return matched


def _candidate_target_match_kind(candidate: Dict[str, Any], target: str, *, action: str) -> str:
    if _candidate_own_text_matches_declared_target(candidate, target):
        return "exact_own_label"
    if _candidate_matches_advance_control(candidate, target, action=action):
        return "advance_control"
    if _candidate_matches_step_ordinal(candidate, target, action=action):
        return "step_ordinal"
    if _candidate_matches_generic_target(candidate, target, action=action):
        return "generic_family"
    if any(
        _candidate_own_text_matches_declared_target(candidate, alias)
        for alias in _structured_target_aliases(target)
    ):
        return "semantic_alias"
    if _candidate_fuzzy_matches_declared_target(candidate, target, action=action):
        return "fuzzy_semantic"
    if _candidate_matches_declared_target(candidate, target):
        return "ancestor_context"
    return "none"


def _requires_visual_subtarget_locator(
    candidate: Optional[Dict[str, Any]],
    target: str,
    *,
    action: str,
) -> bool:

    if candidate is None or action not in {"hover", "mousemove"}:
        return False
    if candidate.get("visual_coordinate"):
        return False
    tag = str(candidate.get("tag") or "").lower()
    candidate_type = str(candidate.get("type") or "").lower()
    if tag not in {"canvas", "svg"} and candidate_type != "canvas":
        return False
    labels = (target, *_structured_target_aliases(target))
    return not any(
        _candidate_own_text_matches_declared_target(candidate, label)
        for label in labels
    )


def _candidate_binding_is_ambiguous(
    candidate: Optional[Dict[str, Any]],
    target: str,
    *,
    declared_targets: List[str],
    action: str,
    shared_controller: bool = False,
    bounded_selection: bool = False,
) -> bool:

    if candidate is None or candidate.get("visual_coordinate") or shared_controller:
        return False
    targets = list(dict.fromkeys(value for value in declared_targets if value))
    if len(targets) <= 1:
        return False
    if _candidate_own_label_is_unique_target_key(
        candidate,
        target,
        declared_targets=targets,
        action=action,
    ):


        return False
    direct_own_matches = [
        declared
        for declared in targets
        if _candidate_own_text_matches_declared_target(candidate, declared)
    ]
    if len(direct_own_matches) == 1:
        return direct_own_matches[0] != target
    if len(direct_own_matches) > 1:
        return True
    own_matches = [
        declared
        for declared in targets
        if any(
            _candidate_own_text_matches_declared_target(candidate, alias)
            for alias in _structured_target_aliases(declared)
        )
    ]
    if len(own_matches) > 1:
        return True
    match_kind = _candidate_target_match_kind(candidate, target, action=action)
    if (
        not bounded_selection
        and match_kind in {"fuzzy_semantic", "ancestor_context"}
        and target not in own_matches
    ):
        return True
    return False


_TARGET_MATCH_RANK = {
    "exact_own_label": 0,
    "advance_control": 1,
    "step_ordinal": 1,
    "generic_family": 1,
    "semantic_alias": 1,
    "fuzzy_semantic": 2,
    "ancestor_context": 3,
    "none": 99,
}

_HIGH_CONFIDENCE_TARGET_MATCHES = {
    "exact_own_label",
    "advance_control",
    "step_ordinal",
    "ordinal_geometry",
    "generic_family",
    "semantic_alias",
    "fuzzy_semantic",
}


def _candidate_is_reserved_for_other_declared_target(
    candidate: Dict[str, Any],
    *,
    target: str,
    declared_targets: List[str],
    action: str,
) -> bool:


    current_rank = _TARGET_MATCH_RANK[
        _candidate_target_match_kind(candidate, target, action=action)
    ]
    return any(
        _TARGET_MATCH_RANK[
            _candidate_target_match_kind(candidate, other, action=action)
        ]
        < current_rank
        for other in declared_targets
        if other != target
    )


def _candidate_physical_operation_key(candidate: Dict[str, Any]) -> str:

    eval_id = str(candidate.get("eval_id") or "")
    bbox = tuple(int(round(float(value))) for value in candidate.get("bbox") or ())
    root_bbox = tuple(
        int(round(float(value)))
        for value in candidate.get("semantic_root_bbox") or ()
    )
    has_direct_affordance = bool(
        candidate.get("listener_types")
        or candidate.get("why")
        in {
            "onclick-handler",
            "runtime-listener",
            "css-hover",
            "semantic-slider",
        }
        or (
            candidate.get("hit_test") is True
            and candidate.get("why")
            in {"bounded-surface-point", "bounded-surface-refinement-point"}
        )
        or bbox and root_bbox and bbox == root_bbox
    )
    if eval_id and has_direct_affordance:
        return f"element:{eval_id}:{bbox}"
    return str(candidate.get("semantic_root_key") or f"element:{eval_id}:{bbox}")


def _exact_operation_ordinal_geometry_bindings(
    operations: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    *,
    binding_policy: Any = None,
) -> Dict[str, Dict[str, Any]]:

    if len(operations) < 2:
        return {}
    try:
        ordered_operations = sorted(
            operations,
            key=lambda operation: int(operation.get("ordinal")),
        )
        ordinals = [int(operation.get("ordinal")) for operation in ordered_operations]
    except (TypeError, ValueError):
        return {}
    if ordinals != list(range(1, len(operations) + 1)):
        return {}
    actions = {str(operation.get("action") or "").strip() for operation in operations}
    if len(actions) != 1 or actions.pop() not in {"click", "hover", "mousemove"}:
        return {}
    action = str(ordered_operations[0].get("action") or "").strip()
    unit_ids = [str(operation.get("unit_id") or "").strip() for operation in ordered_operations]
    if any(not unit_id for unit_id in unit_ids) or len(set(unit_ids)) != len(unit_ids):
        return {}

    operation_policies = {
        str(
            operation.get("binding_policy")
            or operation.get("target_binding_policy")
            or ""
        ).strip()
        for operation in ordered_operations
    }
    explicit_visual_order = bool(
        str(binding_policy or "").strip() == "visual_order"
        or operation_policies == {"visual_order"}
    )
    declared_families = [
        _generic_target_family_terms(
            str(
                operation.get("source_target")
                or operation.get("unit_label")
                or ""
            )
        )
        for operation in ordered_operations
    ]
    generic_ordinal_family = bool(
        all(declared_families)
        and len({terms[0] for terms in declared_families}) == 1
    )
    if not explicit_visual_order and not generic_ordinal_family:
        return {}

    eligible = [
        candidate
        for candidate in candidates
        if not _is_nav_like(candidate)
        and candidate.get("hit_test") is not False
        and not candidate.get("visual_coordinate")
        and str(candidate.get("why") or "")
        not in {"bounded-surface-point", "bounded-surface-refinement-point"}
        and _candidate_action_affinity(candidate, action) >= 3
    ]

    def homogeneous_signature(candidate: Dict[str, Any]) -> Tuple[Any, ...]:
        return (
            str(candidate.get("tag") or "").lower(),
            str(candidate.get("type") or "").lower(),
            str(candidate.get("role") or "").lower(),
            tuple(sorted(str(value) for value in candidate.get("listener_types") or [])),
            str(candidate.get("why") or ""),
        )

    families: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for candidate in eligible:
        families.setdefault(homogeneous_signature(candidate), []).append(candidate)
    exact_families = [
        rows for rows in families.values() if len(rows) == len(operations)
    ]
    if not exact_families:
        return {}

    declared_family_terms = tuple(
        dict.fromkeys(
            term
            for operation in ordered_operations
            for term in _generic_target_family_terms(
                str(
                    operation.get("source_target")
                    or operation.get("unit_label")
                    or ""
                )
            )
        )
    )

    def family_rank(rows: List[Dict[str, Any]]) -> Tuple[Any, ...]:
        semantic_hits = sum(
            any(
                term.lower()
                in " ".join(
                    str(candidate.get(key) or "")
                    for key in ("text", "name", "context", "why")
                ).lower()
                for term in declared_family_terms
            )
            for candidate in rows
        )
        point_family = bool(
            declared_family_terms
            and declared_family_terms[0] in {"point", "hotspot", "marker"}
        )
        point_penalty = sum(
            str(candidate.get("tag") or "").lower()
            not in {"g", "circle", "ellipse", "path"}
            for candidate in rows
        ) if point_family else 0
        return (
            -semantic_hits,
            point_penalty,
            -sum(_candidate_action_affinity(candidate, action) for candidate in rows),
            sum(_candidate_area(candidate) for candidate in rows),
        )

    eligible = min(exact_families, key=family_rank)

    def ordinal_hint(candidate: Dict[str, Any]) -> Optional[int]:
        for value in (candidate.get("name"), candidate.get("text")):
            normalized = _normalize_target_text(str(value or ""))
            matches = re.findall(r"(?:^|[\s_-])(\d{1,2})(?=$|[\s_-])", normalized)
            if matches:
                return int(matches[-1])
        return None

    boxes: List[Tuple[Dict[str, Any], float, float, float, float]] = []
    for candidate in eligible:
        bbox = candidate.get("bbox") or []
        if len(bbox) != 4:
            return {}
        try:
            left, top, width, height = (float(value) for value in bbox)
        except (TypeError, ValueError):
            return {}
        if width <= 0 or height <= 0:
            return {}
        boxes.append((candidate, left + width / 2, top + height / 2, width, height))
    widths = [row[3] for row in boxes]
    heights = [row[4] for row in boxes]
    if max(widths) - min(widths) > max(2.0, min(widths) * 0.1):
        return {}
    if max(heights) - min(heights) > max(2.0, min(heights) * 0.1):
        return {}
    if len({_candidate_physical_operation_key(row[0]) for row in boxes}) != len(boxes):
        return {}

    row_tolerance = max(4.0, min(heights) * 0.5)
    geometry_rows: List[List[Tuple[Dict[str, Any], float, float, float, float]]] = []
    for row in sorted(boxes, key=lambda value: (value[2], value[1])):
        if not geometry_rows:
            geometry_rows.append([row])
            continue
        row_center = sum(value[2] for value in geometry_rows[-1]) / len(geometry_rows[-1])
        if abs(row[2] - row_center) <= row_tolerance:
            geometry_rows[-1].append(row)
        else:
            geometry_rows.append([row])
    hinted = [(ordinal_hint(row[0]), row) for row in boxes]
    hints = [hint for hint, _row in hinted]
    if (
        all(hint is not None for hint in hints)
        and len(set(hints)) == len(hints)
        and tuple(sorted(hints)) in {
            tuple(range(len(hints))),
            tuple(range(1, len(hints) + 1)),
        }
    ):
        reading_order = [row for _hint, row in sorted(hinted, key=lambda value: value[0])]
    else:
        reading_order = [
            row
            for geometry_row in geometry_rows
            for row in sorted(geometry_row, key=lambda value: value[1])
        ]
    for geometry_row in geometry_rows:
        centers = sorted(value[1] for value in geometry_row)
        if any(
            right - left < max(2.0, min(widths) * 0.25)
            for left, right in zip(centers, centers[1:])
        ):
            return {}

    return {
        unit_id: {
            **row[0],
            "ordinal_geometry_binding": {
                "tier": "ordinal_geometry",
                "ordinal": ordinal,
                "group_size": len(operations),
                "binding_policy": (
                    "visual_order" if explicit_visual_order else "generic_ordinal_family"
                ),
            },
        }
        for ordinal, unit_id, row in zip(ordinals, unit_ids, reading_order)
    }


def _shared_mousemove_coordinate_surfaces(
    candidates: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return [
        candidate
        for candidate in candidates
        if candidate.get("hit_test") is not False
        and not _is_nav_like(candidate)
        and bool(
            set(candidate.get("listener_types") or ())
            & {"mousemove", "pointermove"}
        )
    ]


def _visible_progress_counter(value: Any) -> Optional[Tuple[int, int]]:


    matches = [
        (int(current), int(total))
        for current, total in re.findall(
            r"(?<!\d)(\d{1,3})\s*/\s*(\d{1,3})(?!\d)", str(value or "")
        )
        if 0 <= int(current) <= int(total) and 1 < int(total) <= 100
    ]
    return max(matches, key=lambda pair: (pair[1], pair[0])) if matches else None


def _semantically_bound_progress_counter(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_total: Optional[int] = None,
) -> Optional[Tuple[int, int]]:
    counters = []
    for row in rows:
        if not row.get("current_state_bound"):
            continue
        counter = _visible_progress_counter(row.get("text"))
        if counter is not None and (
            expected_total is None or counter[1] == expected_total
        ):
            counters.append(counter)
    return max(counters, key=lambda pair: (pair[1], pair[0])) if counters else None


def _bound_control_progress_counter(
    page,
    candidate: Dict[str, Any],
    *,
    expected_total: Optional[int] = None,
) -> Optional[Tuple[int, int]]:


    bbox = candidate.get("bbox") or []
    if len(bbox) != 4:
        return None
    rows = page.evaluate(
        r"""([x,y,w,h])=>{
          let el=document.elementFromPoint(x+w/2,y+h/2);
          const rows=[];
          const seen=new Set();
          const currentStateBound=node=>{
            const cls=typeof node.className==='string'?node.className:'';
            const identity=`${node.id||''} ${cls}`.toLowerCase();
            const text=(node.innerText||node.textContent||'').replace(/\s+/g,' ').trim();
            const explicitCurrent=
              node.getAttribute('aria-current')==='true'
              || node.getAttribute('aria-selected')==='true'
              || node.getAttribute('data-active')==='true'
              || node.hasAttribute('data-current')
              || /(^|[\s_-])(active|current|selected)([\s_-]|$)/.test(identity);
            const explicitStep=
              node.hasAttribute('data-current-step')
              || /(^|[\s_-])(current|active)[\s_-]*(step|stage|phase)([\s_-]|$)/.test(identity)
              || /(^|[\s_-])(step|stage|phase)[\s_-]*(current|active)([\s_-]|$)/.test(identity)
              || /(?:^|\s)(?:current\s+)?(?:step|stage|phase)\s*\d{1,3}\s*\/\s*\d{1,3}(?:\s|$)/i.test(text)
              || /(?:^|\s)(?:当前)?(?:步骤|阶段)\s*\d{1,3}\s*\/\s*\d{1,3}(?:\s|$)/.test(text);
            return explicitCurrent||explicitStep;
          };
          const add=node=>{
            if(!node||seen.has(node)||!currentStateBound(node)) return;
            seen.add(node);
            const text=(node.innerText||node.textContent||'').replace(/\s+/g,' ').trim();
            if(text) rows.push({text:text.slice(0,500),current_state_bound:true});
          };
          while(el&&el!==document.body){
            add(el);
            el.querySelectorAll(
              '[aria-current="true"],[aria-selected="true"],[data-active="true"],'+
              '[data-current],[data-current-step],.active,.current,.selected,'+
              '[class*="active-step"],[class*="current-step"],[class*="step-current"],'+
              '[class*="active-stage"],[class*="current-stage"]'
            ).forEach(add);
            if(el.matches('section.slide,[data-slide]')) break;
            el=el.parentElement;
          }
          return rows;
        }""",
        bbox,
    )
    return _semantically_bound_progress_counter(
        rows or [],
        expected_total=expected_total,
    )


def _contract_required_state_labels(contract: Optional[Mapping[str, Any]]) -> List[str]:
    labels: List[str] = []
    for value in (contract or {}).get("required_states") or []:
        label = str(value.get("label") if isinstance(value, Mapping) else value).strip()
        if label and label not in labels:
            labels.append(label)
    closure = (contract or {}).get("closure_catalog") or {}
    for value in closure.get("states") or []:
        label = str(value.get("label") if isinstance(value, Mapping) else value).strip()
        if label and label not in labels:
            labels.append(label)
    return labels


def _expanded_exact_operations_for_required_states(
    operations: Sequence[Mapping[str, Any]],
    *,
    contract: Optional[Mapping[str, Any]],
    strategy_id: str,
    declared_inter: Mapping[str, bool],
) -> List[Dict[str, Any]]:
    expanded = [dict(operation) for operation in operations]
    if len(expanded) != 1:
        return expanded
    state_labels = _contract_required_state_labels(contract)
    if len(state_labels) < 2:
        return expanded

    contract_text = " ".join(
        str((contract or {}).get(key) or "")
        for key in ("source_span", "completion_condition", "semantic_purpose")
    )
    base = expanded[0]
    base_operation_id = str(base.get("operation_id") or "operation-1")
    if declared_inter.get("click") and re.search(
        r"\b(?:cycle|cycles|cycling|rotate\s+through)\b|循环|轮换|依次切换|状态间切换",
        contract_text,
        re.IGNORECASE,
    ):
        return [
            {
                **base,
                "operation_id": f"{base_operation_id}::required-state-{index}",
                "checkpoint": label,
                "required_state_path": label,
                "state_coverage_action": True,
                "ordinal": index,
            }
            for index, label in enumerate(state_labels, start=1)
        ]

    positive = [
        label
        for label in state_labels
        if re.search(
            r"成功|对准|就位|嵌入|卡稳|锁定|完成|\b(?:success|accepted|aligned|locked|complete|valid|snapped)\b",
            label,
            re.IGNORECASE,
        )
    ]
    negative = [
        label
        for label in state_labels
        if re.search(
            r"失败|未对准|重试|拒绝|错误|阻塞|\b(?:fail|failed|retry|misalign|rejected|invalid|error|blocked)\b",
            label,
            re.IGNORECASE,
        )
    ]
    if (
        declared_inter.get("drag")
        and strategy_id == "interaction.drag_surface_or_object"
        and base.get("destination_target")
        and positive
        and negative
    ):
        paths = [
            (negative[0], "outside_destination"),
            (positive[0], "destination_center"),
            (positive[0], "source_edge_alignment"),
        ]
        return [
            {
                **base,
                "operation_id": f"{base_operation_id}::landing-{index}",
                "checkpoint": label,
                "required_state_path": label,
                "drag_landing_variant": variant,
                "state_coverage_action": True,
                "ordinal": index,
            }
            for index, (label, variant) in enumerate(paths, start=1)
        ]
    return expanded


def _declared_target_candidate(
    candidates: List[Dict[str, Any]],
    target: str,
    *,
    action: str = "click",
) -> Optional[Dict[str, Any]]:
    matched = _declared_target_candidates(candidates, target, action=action)
    return matched[0] if matched else None


def _semantic_binding_uncertain(
    candidates: List[Dict[str, Any]],
    resolution_candidates: List[Dict[str, Any]],
    declared_targets: List[str],
    *,
    action: str,
) -> bool:

    if not declared_targets or resolution_candidates:
        return False
    anonymous_graphic_candidates = []
    for candidate in candidates:
        own_label = " ".join(
            str(candidate.get(key) or "").strip()
            for key in ("text", "name", "aria_label")
        ).strip()
        tag = str(candidate.get("tag") or "").lower()
        candidate_type = str(candidate.get("type") or "").lower()
        if (
            not own_label
            and not _is_nav_like(candidate)
            and _candidate_action_affinity(candidate, action) >= 3
            and (
                tag in {"canvas", "svg", "circle", "path", "g", "polygon", "rect"}
                or candidate_type in {"canvas", "visual"}
            )
        ):
            anonymous_graphic_candidates.append(candidate)
    distinct_regions = {
        tuple(round(float(value), 1) for value in (candidate.get("bbox") or []))
        for candidate in anonymous_graphic_candidates
        if len(candidate.get("bbox") or []) == 4
    }
    required_regions = 1 if len(declared_targets) == 1 else min(2, len(declared_targets))
    return len(distinct_regions) >= required_regions


def _resolution_candidate_pool(
    candidates: List[Dict[str, Any]],
    declared_targets: List[str],
    *,
    action: str,
    aliases: Dict[str, Tuple[str, ...]],
) -> List[Dict[str, Any]]:
    if not declared_targets:
        return list(candidates)
    rows: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for target in declared_targets:
        for candidate in _declared_target_candidates(
            candidates,
            target,
            action=action,
            aliases=aliases.get(target, ()),
        ):
            key = str(candidate.get("eval_id") or candidate.get("semantic_root_key") or id(candidate))
            if key not in seen:
                seen.add(key)
                rows.append(candidate)
    return rows


def _trigger_semantics_compatible(
    *,
    declared: bool,
    action: str,
    listener_accepts_action: bool,
    action_delivery_verified: bool,
) -> bool:
    return bool(
        not declared
        or action in {"hover", "mousemove"}
        or listener_accepts_action
        or action in {"click", "drag"} and action_delivery_verified
    )


def _declared_target_resolution_aliases(contract: Optional[Dict[str, Any]]) -> Dict[str, Tuple[str, ...]]:


    targets = [
        str(value).strip()
        for value in (contract or {}).get("trigger_targets", [])
        if str(value).strip()
    ]
    structured_tokens: Dict[str, List[str]] = {}
    for target in targets:
        tokens = [
            re.sub(r"\s+", " ", match.group(0)).strip()
            for match in re.finditer(
                r"(?<!\d)(?:19|20)\d{2}(?:\s*Q[1-4])?(?!\d)",
                target,
                re.IGNORECASE,
            )
        ]
        for token in dict.fromkeys(tokens):
            structured_tokens.setdefault(_normalize_target_text(token), []).append(target)

    aliases: Dict[str, Tuple[str, ...]] = {}
    for normalized_token, owners in structured_tokens.items():
        if len(set(owners)) != 1:
            continue
        owner = owners[0]
        aliases[owner] = tuple(
            dict.fromkeys((*aliases.get(owner, ()), normalized_token))
        )
    return aliases


def tag_candidate(
    page,
    bbox: List[int],
    eval_id: str = "",
    *,
    allow_coordinate_fallback: bool = True,
) -> bool:
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    return bool(page.evaluate(
        "([x,y,evalId,allowCoordinateFallback]) => { const bound=evalId&&document.querySelector('[data-eval-candidate=\"'+CSS.escape(evalId)+'\"]');"
        "const el=bound||(allowCoordinateFallback?document.elementFromPoint(x,y):null); if(!el) return false;"
        "el.setAttribute('data-ep','1'); return true; }",
        [cx, cy, eval_id, allow_coordinate_fallback],
    ))


def _install_event_delivery_audit(page) -> None:
    page.evaluate(
        """() => {
          const prior=window.__dynamicEvalEventAuditHandlers||[];
          for(const [type,handler] of prior) document.removeEventListener(type,handler,true);
          window.__dynamicEvalEventAudit=[];
          window.__dynamicEvalEventAuditHandlers=[];
          window.__dynamicEvalEventAuditOrigin=performance.now();
          for(const type of ['click','pointerdown','mousedown','pointermove','mousemove','pointerup','mouseup','mouseover','mouseenter','wheel','input','change','keydown']){
            const handler=event=>{
              const path=(event.composedPath?event.composedPath():[]).filter(node=>node&&node.nodeType===1).slice(0,8);
              window.__dynamicEvalEventAudit.push({
                type:event.type,
                trusted:event.isTrusted===true,
                t_rel_s:Number(((performance.now()-window.__dynamicEvalEventAuditOrigin)/1000).toFixed(4)),
                target_tag:event.target&&event.target.tagName?event.target.tagName.toLowerCase():'',
                target_eval_id:event.target&&event.target.getAttribute?event.target.getAttribute('data-eval-candidate')||'':'',
                path_eval_ids:path.map(node=>node.getAttribute&&node.getAttribute('data-eval-candidate')||'').filter(Boolean),
              });
              if(window.__dynamicEvalEventAudit.length>240) window.__dynamicEvalEventAudit.shift();
            };
            document.addEventListener(type,handler,true);
            window.__dynamicEvalEventAuditHandlers.push([type,handler]);
          }
        }"""
    )


def _read_event_delivery_audit(
    page,
    eval_id: str,
    action: str,
    *,
    finalize: bool = True,
) -> Dict[str, Any]:
    audit_script = """finalize => {
      const rows=(window.__dynamicEvalEventAudit||[]).slice();
      if(finalize){
        for(const [type,handler] of (window.__dynamicEvalEventAuditHandlers||[])) document.removeEventListener(type,handler,true);
        window.__dynamicEvalEventAuditHandlers=[];
      }
      return rows;
    }"""
    rows: List[Dict[str, Any]] = []
    navigation_during_audit = False
    for attempt in range(2):
        try:
            rows = page.evaluate(audit_script, finalize)
            break
        except Exception as exc:
            if not is_context_destroyed_error(exc):
                raise
            navigation_during_audit = True
            if attempt == 0:
                try:
                    page.wait_for_load_state("domcontentloaded", timeout=2000)
                except Exception:
                    pass
                time.sleep(0.1)
    expected = {
        "click": {"click"},
        "double_click": {"click"},
        "hover": {"pointermove", "mousemove", "mouseover", "mouseenter"},
        "mousemove": {"pointermove", "mousemove"},
        "drag": {"pointerdown", "mousedown"},
        "slider": {
            "pointerdown", "mousedown", "pointermove", "mousemove", "pointerup", "mouseup"
        },
        "wheel": {"wheel"},
        "hold": {"pointerdown", "mousedown"},
        "text-input": {"input", "change", "keydown"},
    }.get(action, {action})
    matching = [
        row for row in rows
        if row.get("type") in expected
        and eval_id
        and eval_id in ([row.get("target_eval_id")] + list(row.get("path_eval_ids") or []))
    ]
    result = {
        "expected_event_types": sorted(expected),
        "candidate_eval_id": eval_id,
        "matching_events": matching[:12],
        "trusted_event_delivered": any(row.get("trusted") for row in matching),
        "event_count": len(rows),
        "navigation_during_action": navigation_during_audit,
        "audit_unavailable_reason": (
            "execution_context_destroyed_by_navigation"
            if navigation_during_audit and not rows
            else ""
        ),
    }
    if action == "slider":
        trusted = [row for row in matching if row.get("trusted") is True]

        def first_after(types: set[str], start: int) -> Optional[int]:
            return next(
                (
                    index
                    for index, row in enumerate(trusted)
                    if index > start and str(row.get("type") or "") in types
                ),
                None,
            )

        down_index = first_after({"pointerdown", "mousedown"}, -1)
        move_index = (
            first_after({"pointermove", "mousemove"}, down_index)
            if down_index is not None
            else None
        )
        up_index = (
            first_after({"pointerup", "mouseup"}, move_index)
            if move_index is not None
            else None
        )
        result["pointer_sequence_verified"] = bool(
            down_index is not None and move_index is not None and up_index is not None
        )
        result["pointer_sequence"] = {
            "pointerdown": trusted[down_index] if down_index is not None else None,
            "pointermove": trusted[move_index] if move_index is not None else None,
            "pointerup": trusted[up_index] if up_index is not None else None,
        }
    return result


def _generic_action_timeline(
    *,
    action: str,
    target: Dict[str, Any],
    event_delivery: Dict[str, Any],
    before_state: Dict[str, Any],
    mid_state: Optional[Dict[str, Any]],
    after_state: Dict[str, Any],
    pointer_phase_times: Optional[Dict[str, float]],
    start_offset_s: float,
    action_completed_s: float,
    feedback_settled_s: float,
    episode_elapsed_s: float,
    responded: bool,
    accepted_response: bool,
    runtime_valid: bool,
    action_error: Optional[str],
    state_normalization: Optional[Dict[str, Any]],
    toggle_cycle: Optional[Dict[str, Any]],
) -> Dict[str, Any]:

    active = (after_state or {}).get("activeSlide") or {}
    start_time = round(max(0.0, float(start_offset_s)), 4)
    baseline_time = round(max(0.0, start_time - 0.25), 4)
    events: List[Dict[str, Any]] = [
        {
            "t_rel_s": baseline_time,
            "phase": "target_resolution",
            "target_eval_id": target.get("eval_id"),
            "target_bbox": target.get("bbox"),
            "hit_test": target.get("hit_test"),
        },
        {
            "t_rel_s": baseline_time,
            "phase": "baseline",
            "active_slide": (before_state or {}).get("activeSlide"),
            "runtime_errors": int((before_state or {}).get("errs") or 0),
        },
        {"t_rel_s": start_time, "phase": "action_start", "action": action},
    ]
    for phase in ("pointerdown", "checkpoint_during_drag", "pointerup"):
        phase_time = (pointer_phase_times or {}).get(phase)
        if phase_time is None:
            continue
        state = before_state if phase == "pointerdown" else (mid_state or after_state)
        active_slide = (state or {}).get("activeSlide") or {}
        events.append(
            {
                "t_rel_s": round(max(start_time, float(phase_time)), 4),
                "phase": phase,
                "action": action,
                "active_slide": {
                    "id": active_slide.get("id"),
                    "data_slide": active_slide.get("data_slide"),
                    "index": active_slide.get("index"),
                },
            }
        )
    for row in event_delivery.get("matching_events", []) or []:
        events.append(
            {
                "t_rel_s": round(start_time + float(row.get("t_rel_s") or 0.0), 4),
                "phase": "trusted_event" if row.get("trusted") else "untrusted_event",
                "event_type": row.get("type"),
                "target_eval_id": row.get("target_eval_id"),
                "path_eval_ids": list(row.get("path_eval_ids") or []),
            }
        )
    action_end_time = round(max(start_time, float(action_completed_s)), 4)
    feedback_time = round(
        max(action_end_time, float(feedback_settled_s)),
        4,
    )
    episode_end_time = round(max(feedback_time, float(episode_elapsed_s)), 4)
    events.extend(
        [
            {
                "t_rel_s": action_end_time,
                "phase": "action_end",
                "action": action,
                "action_error": action_error,
            },
            {
                "t_rel_s": feedback_time,
                "phase": "feedback_observation",
                "responded": bool(responded),
                "accepted_response": bool(accepted_response),
            },
            {
                "t_rel_s": episode_end_time,
                "phase": "page_identity",
                "active_slide": {
                    "id": active.get("id"),
                    "data_slide": active.get("data_slide"),
                    "index": active.get("index"),
                },
            },
            {
                "t_rel_s": episode_end_time,
                "phase": "runtime",
                "runtime_valid": bool(runtime_valid),
                "runtime_errors": int((after_state or {}).get("errs") or 0),
            },
        ]
    )
    if state_normalization:
        events.append(
            {
                "t_rel_s": episode_end_time,
                "phase": "state_normalization",
                **state_normalization,
            }
        )
    if toggle_cycle:
        events.append(
            {
                "t_rel_s": episode_end_time,
                "phase": "toggle_second_activation",
                **toggle_cycle,
            }
        )
    events.sort(key=lambda row: float(row.get("t_rel_s") or 0.0))
    return {
        "schema_version": "dynamic_eval_interaction_action_timeline_v23",
        "origin": "interaction_episode_start",
        "clock": "monotonic_relative_seconds",
        "events": events,
    }


def _canvas_grid_candidates(
    candidate: Dict[str, Any],
    *,
    include_edges: bool = False,
) -> List[Dict[str, Any]]:

    if str(candidate.get("tag") or "") not in {"canvas", "svg"}:
        return [candidate]
    bbox = candidate.get("bbox") or [0, 0, 0, 0]
    if bbox[2] < 180 or bbox[3] < 140:
        return [candidate]
    rows: List[Dict[str, Any]] = []
    base_eval_id = str(candidate.get("eval_id") or "surface")
    fractions = [
        (0.5, 0.5),
        (0.25, 0.3),
        (0.5, 0.3),
        (0.75, 0.3),
        (0.25, 0.5),
        (0.75, 0.5),
        (0.25, 0.7),
        (0.5, 0.7),
        (0.75, 0.7),
    ]
    if include_edges:
        fractions.extend(
            (
                (0.1, 0.1),
                (0.5, 0.1),
                (0.9, 0.1),
                (0.1, 0.5),
                (0.9, 0.5),
                (0.1, 0.9),
                (0.5, 0.9),
                (0.9, 0.9),
            )
        )
    for index, (fx, fy) in enumerate(fractions, start=1):
        cx = int(bbox[0] + bbox[2] * fx)
        cy = int(bbox[1] + bbox[3] * fy)
        rows.append({
            **candidate,
            "eval_id": f"{base_eval_id}-point-{index}",
            "source_eval_id": candidate.get("eval_id"),
            "bbox": [cx - 24, cy - 24, 48, 48],
            "probe_point_fraction": [fx, fy],
            "visual_coordinate": [cx, cy],
            "why": "bounded-surface-point",
            "semantic_root_bbox": candidate.get("semantic_root_bbox") or bbox,
        })
    return rows


def _surface_point_refinement_candidates(
    selected: Dict[str, Any],
    surface: Dict[str, Any],
) -> List[Dict[str, Any]]:
    coordinate = selected.get("visual_coordinate") or []
    root_bbox = surface.get("bbox") or selected.get("semantic_root_bbox") or []
    if len(coordinate) != 2 or len(root_bbox) != 4:
        return []
    cx, cy = (float(coordinate[0]), float(coordinate[1]))
    left, top, width, height = (float(value) for value in root_bbox)
    if width <= 0 or height <= 0:
        return []
    step_x = width / 16.0
    step_y = height / 12.0
    offsets = (-1.5, -0.5, 0.5, 1.5)
    source_eval_id = str(
        selected.get("source_eval_id") or surface.get("eval_id") or "surface"
    )
    rows: List[Dict[str, Any]] = []
    for index, (offset_x, offset_y) in enumerate(
        ((x, y) for y in offsets for x in offsets),
        start=1,
    ):
        x = int(round(min(left + width - 2, max(left + 2, cx + step_x * offset_x))))
        y = int(round(min(top + height - 2, max(top + 2, cy + step_y * offset_y))))
        rows.append(
            {
                **surface,
                "eval_id": f"{source_eval_id}-refine-{index}",
                "source_eval_id": surface.get("eval_id"),
                "bbox": [x - 14, y - 14, 28, 28],
                "visual_coordinate": [x, y],
                "why": "bounded-surface-refinement-point",
                "semantic_root_bbox": surface.get("semantic_root_bbox") or root_bbox,
            }
        )
    return rows


def _surface_click_needs_refinement(
    action: str,
    candidate: Dict[str, Any],
    episode: Dict[str, Any],
) -> bool:

    if action not in {"click", "double_click"}:
        return False
    if candidate.get("why") != "bounded-surface-point":
        return False
    if not episode.get("accepted_response"):
        return True
    evidence = episode.get("evidence") or {}
    if evidence.get("dom_text_changed") or evidence.get("mid_dom_text_changed"):
        return False
    visual_states = evidence.get("target_visual_states") or {}
    before = visual_states.get("before") or {}
    return before == (visual_states.get("mid") or before) == (
        visual_states.get("after") or before
    )


def _declared_target_attempt_limit(action: str, candidates: List[Dict[str, Any]]) -> int:
    if action == "hover" and any(candidate.get("probe_point_fraction") for candidate in candidates):
        return min(12, len(candidates))
    return min(3, len(candidates))


def _bounded_locator_enabled() -> bool:
    return os.environ.get("DYNAMIC_EVAL_BOUNDED_LOCATOR", "0") == "1"


def _locator_action_candidates(
    candidates: List[Dict[str, Any]],
    *,
    action: str,
) -> List[Dict[str, Any]]:
    return [
        {**candidate, "nav_like": _is_nav_like(candidate)}
        for candidate in candidates
        if not _is_nav_like(candidate)
        and candidate.get("hit_test") is not False
        and _candidate_action_affinity(candidate, action) > 0
    ][:36]


def _capture_numbered_locator_snapshot(
    page,
    path: Path,
    candidates: List[Dict[str, Any]],
    *,
    display_ids: Optional[Dict[str, str]] = None,
) -> None:
    rows = [
        {
            "candidate_id": (
                (display_ids or {}).get(str(candidate.get("eval_id") or ""))
                or str(candidate.get("eval_id") or "")
            ),
            "bbox": candidate.get("bbox"),
        }
        for candidate in candidates
        if candidate.get("eval_id") and isinstance(candidate.get("bbox"), list)
    ]
    page.evaluate(
        r"""rows => {
          document.getElementById('__dynamic-eval-locator-overlay')?.remove();
          const root=document.createElement('div');
          root.id='__dynamic-eval-locator-overlay';
          Object.assign(root.style,{position:'fixed',inset:'0',zIndex:'2147483647',pointerEvents:'none'});
          for(const row of rows){
            const [x,y,w,h]=row.bbox;
            const box=document.createElement('div');
            Object.assign(box.style,{position:'absolute',left:`${x}px`,top:`${y}px`,width:`${Math.max(1,w)}px`,height:`${Math.max(1,h)}px`,border:'2px solid #ff3158',boxSizing:'border-box'});
            const badge=document.createElement('span');
            badge.textContent=row.candidate_id;
            Object.assign(badge.style,{position:'absolute',left:'0',top:'0',transform:'translateY(-100%)',background:'#ff3158',color:'#fff',font:'700 12px/18px sans-serif',padding:'0 4px'});
            box.appendChild(badge); root.appendChild(box);
          }
          document.documentElement.appendChild(root);
        }""",
        rows,
    )
    try:
        page.screenshot(path=str(path))
    finally:
        page.evaluate("() => document.getElementById('__dynamic-eval-locator-overlay')?.remove()")


def _visual_coordinate_candidate(page, *, x: int, y: int, action: str) -> Optional[Dict[str, Any]]:
    return page.evaluate(
        r"""({x,y,action}) => {
          const el=document.elementFromPoint(x,y); if(!el) return null;
          const r=el.getBoundingClientRect();
          window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
          const evalId=el.getAttribute('data-eval-candidate')||`vlm-${window.__dynamicEvalCandidateSeq}`;
          el.setAttribute('data-eval-candidate',evalId);
          const listeners=(el.getAttribute('data-eval-listeners')||'').split(/\s+/).filter(Boolean);
          const useElementRect=action==='slider' && r.width>=80 && r.height<=180;
          const bbox=useElementRect
            ? [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)]
            : [Math.round(x-20),Math.round(y-20),40,40];
          return {
            type: action==='slider'?'slider':(el.tagName.toLowerCase()==='canvas'?'canvas':'visual'),
            why:action==='slider'?'semantic-slider':'bounded-visual-coordinate', tag:el.tagName.toLowerCase(), role:el.getAttribute('role')||'',
            text:(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,160),
            name:`${el.id||''} ${typeof el.className==='string'?el.className:''} ${el.getAttribute('aria-label')||''}`.trim().slice(0,200),
            context:'', listener_types:listeners, eval_id:evalId,
            bbox,
            semantic_root_bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)],
            cursor:getComputedStyle(el).cursor||'', hit_test:true, active_like:false,
            visual_coordinate:[x,y]
          };
        }""",
        {"x": x, "y": y, "action": action},
    )


def _bounded_source_behavior_excerpt(page, target: str, *, limit: int = 2400) -> str:

    try:
        source = html.unescape(page.content())
    except Exception:
        return ""
    compact = re.sub(r"\s+", " ", source)
    lowered = compact.lower()
    probes = [_normalize_target_text(target), *_target_tokens(target)]
    snippets: List[str] = []
    seen_ranges: List[Tuple[int, int]] = []
    for probe in sorted({value for value in probes if value}, key=len, reverse=True):
        start_at = 0
        while len(snippets) < 3:
            index = lowered.find(probe.lower(), start_at)
            if index < 0:
                break
            left = max(0, index - 500)
            right = min(len(compact), index + len(probe) + 900)
            start_at = index + max(1, len(probe))
            if any(
                not (right <= old_left or left >= old_right)
                for old_left, old_right in seen_ranges
            ):
                continue
            snippets.append(compact[left:right])
            seen_ranges.append((left, right))
    return "\n...\n".join(snippets)[:limit]


def _bounded_model_target(
    page,
    *,
    target: str,
    action: str,
    candidates: List[Dict[str, Any]],
    contract: Optional[Dict[str, Any]],
    out_dir: Path,
    artifact_prefix: str,
    listed_candidates_only: bool = False,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    trace: Dict[str, Any] = {
        "tier": "bounded_locator_model",
        "target": target,
        "action": action,
        "status": "disabled",
    }
    if not _bounded_locator_enabled():
        return None, trace
    locator_candidates = candidates
    if listed_candidates_only and action in {"click", "hover", "mousemove"}:
        locator_candidates = [
            point
            for candidate in candidates
            for point in _canvas_grid_candidates(candidate, include_edges=True)
        ]
    rows = _locator_action_candidates(locator_candidates, action=action)
    candidate_inventory_mode = "action_compatible"
    if not rows:


        rows = [
            {**candidate, "nav_like": _is_nav_like(candidate)}
            for candidate in locator_candidates
            if not _is_nav_like(candidate) and candidate.get("hit_test") is not False
        ][:36]
        candidate_inventory_mode = "visible_fallback" if rows else "screenshot_only"
    try:
        from dynamic_eval.judge.client import TokenHubClient
        projected = project_candidates(rows, action=action, limit=24)
        safe_prefix = re.sub(r"[^A-Za-z0-9._-]+", "_", artifact_prefix or "interaction").strip("_")
        safe_target = hashlib.sha1(target.encode("utf-8")).hexdigest()[:8]
        image_path = out_dir / f"{safe_prefix}_locator_{safe_target}.png"
        projected_ids = {row["candidate_id"] for row in projected}
        numbered_rows = [row for row in rows if str(row.get("eval_id") or "") in projected_ids]
        _capture_numbered_locator_snapshot(
            page,
            image_path,
            numbered_rows,
            display_ids={
                row["candidate_id"]: row["display_id"]
                for row in projected
            },
        )
        viewport = page.viewport_size or {"width": 1280, "height": 720}
        locator_contract = dict(contract or {})
        source_excerpt = _bounded_source_behavior_excerpt(page, target)
        if source_excerpt:
            locator_contract["source_behavior_excerpt"] = source_excerpt
        prompt = locator_prompt(
            action=action,
            target=target,
            contract=locator_contract,
            candidates=projected,
            viewport=(int(viewport["width"]), int(viewport["height"])),
            listed_candidates_only=listed_candidates_only,
        )
        backend = os.environ.get("DYNAMIC_EVAL_LOCATOR_BACKEND", "gemini")
        model = os.environ.get("DYNAMIC_EVAL_LOCATOR_MODEL", "gemini-3.5-flash")
        client = TokenHubClient(backend=backend, model=model)
        raw = client.judge(
            prompt,
            [("numbered candidate screenshot", image_path)],
            max_retries=2,
            system_prompt=(
                "Return strict JSON only. Select a bounded target; do not judge whether the action succeeds."
            ),
        )
        repair_attempts: List[Dict[str, Any]] = []
        try:
            decision = parse_locator_decision(
                raw.get("verdict") or {},
                action=action,
                candidate_ids=projected_ids,
                viewport=(int(viewport["width"]), int(viewport["height"])),
            )
        except Exception as exc:
            repair_prompt = (
                prompt
                + "\n\nVALIDATION ERROR: "
                + f"{type(exc).__name__}: {str(exc)[:240]}. "
                + "Return exactly one valid JSON object within the frozen viewport and candidate inventory."
            )
            repair_raw = client.judge(
                repair_prompt,
                [("numbered candidate screenshot", image_path)],
                max_retries=1,
                system_prompt="Return one strict JSON object only.",
            )
            decision = parse_locator_decision(
                repair_raw.get("verdict") or {},
                action=action,
                candidate_ids=projected_ids,
                viewport=(int(viewport["width"]), int(viewport["height"])),
            )
            repair_attempts.append(
                {
                    "validation_error": f"{type(exc).__name__}: {str(exc)[:240]}",
                    "decision": decision.as_dict(),
                    "usage": repair_raw.get("usage") or {},
                }
            )
        if (
            decision.decision == "unresolved"
            and decision.reason_code == "empty_locator_decision"
            and projected
        ):
            repair_prompt = (
                prompt
                + "\n\nVALIDATION ERROR: the previous response did not contain a valid locator decision. "
                "Return exactly one JSON object matching output_schema. Do not include prose or markdown."
            )
            repair_raw = client.judge(
                repair_prompt,
                [("numbered candidate screenshot", image_path)],
                max_retries=1,
                system_prompt="Return one strict JSON object only.",
            )
            repair_decision = parse_locator_decision(
                repair_raw.get("verdict") or {},
                action=action,
                candidate_ids=projected_ids,
                viewport=(int(viewport["width"]), int(viewport["height"])),
            )
            repair_attempts.append(
                {
                    "validation_error": "empty_locator_decision",
                    "decision": repair_decision.as_dict(),
                    "usage": repair_raw.get("usage") or {},
                }
            )
            decision = repair_decision
        trace.update(
            {
                "status": "selected" if decision.decision != "unresolved" else "unresolved",
                "decision": decision.as_dict(),
                "candidate_count": len(projected),
                "candidate_inventory_mode": candidate_inventory_mode,
                "candidate_ids": sorted(projected_ids),
                "snapshot": image_path.name,
                "backend": backend,
                "model": model,
                "usage": raw.get("usage") or {},
                "repair_attempts": repair_attempts,
            }
        )
        if decision.decision == "candidate":
            selected = next(
                (row for row in rows if str(row.get("eval_id") or "") == decision.candidate_id),
                None,
            )
            trace["selected_candidate"] = (
                {
                    key: selected.get(key)
                    for key in (
                        "eval_id",
                        "tag",
                        "type",
                        "text",
                        "name",
                        "bbox",
                        "semantic_root_key",
                    )
                }
                if selected is not None
                else None
            )
            if selected is None:
                trace["status"] = "error"
                trace["error"] = "selected_candidate_missing_from_inventory"
            return selected, trace
        if decision.decision == "visual_coordinate" and decision.x is not None and decision.y is not None:
            if listed_candidates_only:
                trace["status"] = "unresolved"
                trace["reason_code"] = "unlisted_visual_coordinate_rejected"
                return None, trace
            trace["tier"] = "visual_coordinate_fallback"
            return _visual_coordinate_candidate(page, x=decision.x, y=decision.y, action=action), trace
        return None, trace
    except Exception as exc:
        trace.update({"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:320]}"})
        return None, trace


def capture_state(page, clip: Dict[str, int]):
    png = page.screenshot(clip=clip)
    state = page.evaluate(READ_JS)
    return png, state, to_gray(png)


def capture_target_visual_state(page, bbox: List[int], eval_id: str = "") -> Dict[str, Any]:

    return page.evaluate(
        r"""([bbox,evalId]) => {
          const [x,y,w,h]=bbox.map(Number);
          const el=(evalId&&document.querySelector('[data-eval-candidate="'+CSS.escape(evalId)+'"]'))
            || document.querySelector('[data-ep="1"]')
            || document.elementFromPoint(x+w/2,y+h/2);
          if(!el) return {};
          const r=el.getBoundingClientRect(),s=getComputedStyle(el);
          const text=(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,240);
          return {
            tag:(el.tagName||'').toLowerCase(),
            text,
            bbox:[r.x,r.y,r.width,r.height].map(v=>Number(v.toFixed(3))),
            opacity:s.opacity,
            transform:s.transform,
            color:s.color,
            background_color:s.backgroundColor,
            border_color:s.borderColor,
            border_width:s.borderWidth,
            box_shadow:s.boxShadow,
            filter:s.filter,
            visibility:s.visibility,
          };
        }""",
        [bbox, eval_id],
    )


def capture_control_state(page, bbox: List[int]) -> Dict[str, Any]:
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    return page.evaluate(
        """([x,y]) => {
          let el=document.querySelector('[data-ep]') || document.elementFromPoint(x,y);
          if(!el) return {};
          const slider=el.closest('input[type=range],[role=slider],[aria-valuenow]') || el;
          const data={}; for(const [k,v] of Object.entries(slider.dataset||{})) data[k]=v;
          return {
            tag:(slider.tagName||'').toLowerCase(), id:slider.id||'',
            role:slider.getAttribute('role')||'', value:'value' in slider?String(slider.value):null,
            min:'min' in slider?String(slider.min):slider.getAttribute('aria-valuemin'),
            max:'max' in slider?String(slider.max):slider.getAttribute('aria-valuemax'),
            step:'step' in slider?String(slider.step):null,
            aria_value_now:slider.getAttribute('aria-valuenow'),
            aria_value_text:slider.getAttribute('aria-valuetext'),
            text:(slider.innerText||slider.textContent||'').trim().slice(0,240), data
          };
        }""",
        [cx, cy],
    )


def capture_slider_geometry(page, bbox: List[int], labels: List[str]) -> Dict[str, Any]:

    return page.evaluate(
        r"""({bbox,labels}) => {
          const [x,y,w,h]=bbox.map(Number);
          const rootBox={left:x,top:y,right:x+w,bottom:y+h,width:w,height:h};
          const visible=el=>{const s=getComputedStyle(el),r=el.getBoundingClientRect();return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||1)>.05&&r.width>1&&r.height>1};
          const interactive=el=>{const s=getComputedStyle(el),r=el.getBoundingClientRect();return s.display!=='none'&&s.visibility!=='hidden'&&s.pointerEvents!=='none'&&r.width>1&&r.height>1};
          const rect=el=>{const r=el.getBoundingClientRect();return [r.x,r.y,r.width,r.height]};
          const intersects=(r,pad=0)=>r.right>=rootBox.left-pad&&r.left<=rootBox.right+pad&&r.bottom>=rootBox.top-pad&&r.top<=rootBox.bottom+pad;
          const norm=v=>String(v||'').replace(/\s+/g,'').replace(/：/g,':').replace(/(^|\D)0+(\d)/g,'$1$2').toLowerCase();
          const genericLabelWords=new Set([
            'scene','card','checkpoint','state','stop','stage','option','point','mark',
            'level','position','setting',
            '场景','卡片','检查点','状态','停点','阶段','选项','节点','刻度','层级','档位'
          ]);
          const labelAliases=value=>{
            const raw=String(value||'').trim().toLowerCase();
            const aliases=new Set([norm(raw)]);
            const words=raw.split(/[\s_\-/]+/).map(word=>word.replace(/[^\p{L}\p{N}%°.]+/gu,'')).filter(Boolean);
            const meaningful=words.filter(word=>!genericLabelWords.has(word));
            if(meaningful.length) aliases.add(norm(meaningful.join(' ')));
            if(meaningful.length>=2) aliases.add(norm(meaningful.slice(-2).join(' ')));
            if(meaningful.length>=3) aliases.add(norm(meaningful.slice(-3).join(' ')));
            if(meaningful.length&&norm(meaningful.at(-1)).length>=4) aliases.add(norm(meaningful.at(-1)));
            const singular=meaningful.map(word=>/^[a-z]{3,}s$/.test(word)?word.slice(0,-1):word);
            if(singular.join(' ')!==meaningful.join(' ')) aliases.add(norm(singular.join(' ')));
            if(meaningful.length===1&&norm(meaningful[0]).length>=2) aliases.add(norm(meaningful[0]));
            for(const suffix of genericLabelWords){
              const compact=norm(raw),tail=norm(suffix);
              if(compact.endsWith(tail)&&compact.length-tail.length>=2) aliases.add(compact.slice(0,-tail.length));
            }
            return [...aliases].filter(alias=>alias.length>=2);
          };
          const all=[...document.querySelectorAll('*')].filter(visible);
          const near=all.filter(el=>intersects(el.getBoundingClientRect(),90));
          const root=document.querySelector('[data-ep="1"]')
            || document.elementFromPoint(x+w/2,y+h/2);
          const relatedSemantic=new Set();
          if(root){
            if(root.matches('input[type=range],[role=slider],[aria-valuenow]')) relatedSemantic.add(root);
            root.querySelectorAll('input[type=range],[role=slider],[aria-valuenow]').forEach(el=>relatedSemantic.add(el));
            let node=root.parentElement;
            for(let depth=1;node&&depth<=5&&node!==document.body;depth++,node=node.parentElement){
              if(node.matches('input[type=range],[role=slider],[aria-valuenow]')) relatedSemantic.add(node);
              node.querySelectorAll('input[type=range],[role=slider],[aria-valuenow]').forEach(el=>{
                if(intersects(el.getBoundingClientRect(),180)) relatedSemantic.add(el);
              });
            }
            const label=root.closest('label');
            if(label&&label.control) relatedSemantic.add(label.control);
            if(root.id){
              document.querySelectorAll(`label[for="${CSS.escape(root.id)}"]`).forEach(labelEl=>{
                if(labelEl.control) relatedSemantic.add(labelEl.control);
              });
            }
          }
          const semantic=[...document.querySelectorAll('input[type=range],[role=slider],[aria-valuenow]')]
            .filter(el=>interactive(el)&&(relatedSemantic.has(el)||intersects(el.getBoundingClientRect(),90)))
            .sort((a,b)=>{
              const score=el=>{
                const r=el.getBoundingClientRect();
                const contained=r.left>=rootBox.left-2&&r.right<=rootBox.right+2&&r.top>=rootBox.top-2&&r.bottom<=rootBox.bottom+2;
                const hit=document.elementFromPoint(r.left+r.width/2,r.top+r.height/2);
                const directlyRelated=Boolean(root&&(el===root||root.contains(el)||el.contains(root)));
                const relationRank=directlyRelated?0:relatedSemantic.has(el)?1:4;
                const centerDistance=Math.hypot(
                  r.left+r.width/2-(rootBox.left+rootBox.width/2),
                  r.top+r.height/2-(rootBox.top+rootBox.height/2)
                )/Math.max(1,Math.max(rootBox.width,rootBox.height));
                return relationRank*10+(contained?0:4)+((hit===el||el.contains(hit))?0:2)+(el.matches('input[type=range]')?0:1)+centerDistance;
              };
              return score(a)-score(b);
            })[0]||null;
          const handleName=el=>`${el&&el.id||''} ${el&&typeof el.className==='string'?el.className:''} ${el&&el.getAttribute&&el.getAttribute('aria-label')||''}`.toLowerCase();
          const isHandleLike=el=>{
            if(!el||!visible(el)) return false;
            const r=el.getBoundingClientRect();
            return /(thumb|handle|knob|scrub|cursor|caret|playhead|slider[-_ ]?(?:dot|button|control))/i.test(handleName(el))
              && r.width>=5&&r.height>=5&&r.width<=100&&r.height<=100;
          };
          let rootHandle=null;
          if(root){
            let node=root;
            for(let depth=0;node&&depth<4&&node!==document.body;depth++,node=node.parentElement){
              const listeners=(node.getAttribute('data-eval-listeners')||'').split(/\s+/);
              const ownsDrag=listeners.some(type=>['pointerdown','mousedown','touchstart'].includes(type));
              if(isHandleLike(node)&&(depth===0||ownsDrag||isHandleLike(root))){rootHandle=node;break;}
            }
          }
          const handleCandidates=all.filter(el=>{
            if(el===semantic) return true;
            return isHandleLike(el);
          }).sort((a,b)=>{
            const score=el=>{
              const n=handleName(el),r=el.getBoundingClientRect();
              const centerDistance=Math.hypot(
                r.left+r.width/2-(rootBox.left+rootBox.width/2),
                r.top+r.height/2-(rootBox.top+rootBox.height/2)
              )/Math.max(1,Math.max(rootBox.width,rootBox.height));
              return (el===rootHandle?-8:0)+(/(thumb|handle|knob)/.test(n)?0:1)+(getComputedStyle(el).cursor==='pointer'?0:2)+centerDistance;
            };
            return score(a)-score(b)||a.getBoundingClientRect().width*a.getBoundingClientRect().height-b.getBoundingClientRect().width*b.getBoundingClientRect().height;
          });
          const handle=semantic||rootHandle||handleCandidates[0]||null;
          const trackCandidates=near.filter(el=>{
            const r=el.getBoundingClientRect();
            const name=`${el.id||''} ${typeof el.className==='string'?el.className:''} ${el.getAttribute('aria-label')||''}`.toLowerCase();
            const horizontal=r.width>=Math.max(40,w*.25)&&r.height<=Math.max(80,h*1.6);
            const vertical=r.height>=Math.max(40,h*.25)&&r.width<=Math.max(80,w*1.6);
            return /(track|rail|range|slider|scrub)/.test(name)&&(horizontal||vertical);
          }).sort((a,b)=>{
            const score=el=>{const n=`${el.id||''} ${typeof el.className==='string'?el.className:''}`.toLowerCase();const r=el.getBoundingClientRect();const span=Math.max(r.width,r.height),thickness=Math.min(r.width,r.height);const labelPenalty=/(^|[\s_-])(label|lbl|title|header)([\s_-]|$)/.test(n)?6:0;return labelPenalty+(/(^|\s|[-_])(track|rail)($|\s|[-_])/.test(n)?0:2)+Math.min(2,thickness/30)-Math.min(1,span/1000)};
            return score(a)-score(b);
          });
          const track=semantic||trackCandidates[0]||null;
          const hr=handle&&handle.getBoundingClientRect();
          const tr=track&&track.getBoundingClientRect();
          const controlNear=tr?all.filter(el=>{
            const r=el.getBoundingClientRect();
            return r.right>=tr.left-340&&r.left<=tr.right+180
              &&r.bottom>=tr.top-48&&r.top<=tr.bottom+48;
          }):near;
          const semanticRect=semantic&&semantic.getBoundingClientRect();
          const semanticStyle=semantic&&getComputedStyle(semantic);
          const verticalTrack=Boolean(
            (semanticRect&&(
                semanticRect.height>semanticRect.width*1.35
                || /vertical/.test(semanticStyle.writingMode||'')
                || semantic.getAttribute('orient')==='vertical'
              ))
              || (!semanticRect&&tr&&tr.height>tr.width*1.35)
          );
          const checkpointPositions={};
          const checkpointPoints={};
          const checkpointTargets={};
          const isNavigationAffordance=el=>{
            const text=norm(`${el.id||''} ${typeof el.className==='string'?el.className:''} ${el.getAttribute('aria-label')||''} ${el.innerText||''}`);
            return /(?:next|prev|previous|fullscreen|reload|navigation|navbutton|下一页|上一页|前一页|后一页|全屏|重载|翻页)/.test(text);
          };
          const isClickAffordance=el=>{
            if(!el||!visible(el)) return false;
            const s=getComputedStyle(el),tag=(el.tagName||'').toLowerCase(),role=(el.getAttribute('role')||'').toLowerCase();
            const listeners=(el.getAttribute('data-eval-listeners')||'').split(/\s+/);
            if(isNavigationAffordance(el)) return false;
            return ['button','a','input'].includes(tag)
              || (tag==='label'&&Boolean(el.htmlFor))
              || ['button','tab','radio','option'].includes(role)
              || typeof el.onclick==='function'
              || listeners.some(type=>['click','pointerdown','mousedown'].includes(type))
              || s.cursor==='pointer';
          };
          const clickTargetFor=(labelEl,labelRect)=>{
            let node=labelEl;
            for(let depth=0;node&&depth<5;depth++,node=node.parentElement){
              if(isClickAffordance(node)) return {el:node,source:depth===0?'label':'clickable-ancestor'};
              if(node===document.body) break;
            }
            const descendants=[...labelEl.querySelectorAll('*')].filter(isClickAffordance);
            if(descendants.length) return {el:descendants[0],source:'clickable-descendant'};
            const lx=labelRect.left+labelRect.width/2,ly=labelRect.top+labelRect.height/2;
            const nearby=controlNear.filter(isClickAffordance).map(el=>{
              const r=el.getBoundingClientRect();
              const cx=r.left+r.width/2,cy=r.top+r.height/2;
              const name=`${el.id||''} ${typeof el.className==='string'?el.className:''} ${el.getAttribute('role')||''}`.toLowerCase();
              const semanticBonus=/(stop|tick|mark|point|checkpoint|step|tab|option|knob|check)/.test(name)?-80:0;
              return {el,score:Math.hypot(cx-lx,cy-ly)+semanticBonus};
            }).filter(row=>row.score<140).sort((a,b)=>a.score-b.score);
            return nearby.length?{el:nearby[0].el,source:'nearest-click-affordance'}:null;
          };
          let activeLabel='';
          const displayCandidates=[];
          for(const label of labels||[]){
            const aliases=labelAliases(label);
            const matches=controlNear.filter(el=>{
              const candidate=norm(el.innerText||el.textContent||'');
              if(!candidate)return false;
              return aliases.some(alias=>
                alias===candidate
                || (alias.length>=4&&candidate.includes(alias))
                || (candidate.length>=4&&alias.includes(candidate))
              );
            });
            for(const el of matches){
              const r=el.getBoundingClientRect(),s=getComputedStyle(el);
              const name=`${el.id||''} ${typeof el.className==='string'?el.className:''} ${el.getAttribute('aria-label')||''}`.toLowerCase();
              const semanticHint=el.matches('output,[aria-live]')||/(^|[-_\s])(current|value|readout|display|selected)([-_\s]|$)|time[-_\s]?label/.test(name);
              const trackBand=tr&&(
                verticalTrack
                  ? r.top+r.height/2>=tr.top-24&&r.top+r.height/2<=tr.bottom+24&&r.right>=tr.left-320&&r.left<=tr.right+80
                  : r.left>=tr.left-24&&r.right<=tr.right+24&&r.top>=tr.top-36&&r.bottom<=tr.bottom+80
              );
              displayCandidates.push({
                label,id:el.id||'',className:typeof el.className==='string'?el.className:'',
                bbox:rect(el),font_size:Number.parseFloat(s.fontSize)||0,
                semantic_hint:Boolean(semanticHint),track_band:Boolean(trackBand),
                score:semanticHint?0:trackBand?6:2
              });
            }
            const positionMatches=matches.filter(el=>{
              const r=el.getBoundingClientRect();
              if(!tr) return intersects(r,20);
              const cx=r.left+r.width/2,cy=r.top+r.height/2;
              return verticalTrack
                ? cy>=tr.top-24&&cy<=tr.bottom+24&&r.right>=tr.left-320&&r.left<=tr.right+80
                : cx>=tr.left-24&&cx<=tr.right+24&&cy>=tr.top-60&&cy<=tr.bottom+110;
            });
            positionMatches.sort((a,b)=>{
              const ra=a.getBoundingClientRect(),rb=b.getBoundingClientRect();
              const bandA=ra.top>=rootBox.top-12&&ra.bottom<=rootBox.bottom+95?0:1;
              const bandB=rb.top>=rootBox.top-12&&rb.bottom<=rootBox.bottom+95?0:1;
              return bandA-bandB||Math.abs((ra.top+ra.height/2)-(rootBox.top+rootBox.height/2))-Math.abs((rb.top+rb.height/2)-(rootBox.top+rootBox.height/2));
            });
            const match=positionMatches[0];
            if(match){
              const r=match.getBoundingClientRect();
              checkpointPositions[label]=verticalTrack?r.top+r.height/2:r.left+r.width/2;
              checkpointPoints[label]=[r.left+r.width/2,r.top+r.height/2];
              const clickTarget=clickTargetFor(match,r);
              if(clickTarget){
                const target=clickTarget.el,trg=target.getBoundingClientRect();
                window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
                const evalId=target.getAttribute('data-eval-candidate')||String(window.__dynamicEvalCandidateSeq);
                target.setAttribute('data-eval-candidate',evalId);
                const top=document.elementFromPoint(trg.left+trg.width/2,trg.top+trg.height/2);
                checkpointTargets[label]={
                  eval_id:evalId,source:clickTarget.source,tag:(target.tagName||'').toLowerCase(),
                  id:target.id||'',className:typeof target.className==='string'?target.className:'',
                  bbox:rect(target),point:[trg.left+trg.width/2,trg.top+trg.height/2],
                  cursor:getComputedStyle(target).cursor||'',
                  hit_test:Boolean(top&&(top===target||target.contains(top))),
                  listener_types:(target.getAttribute('data-eval-listeners')||'').split(/\s+/).filter(Boolean)
                };
              }
              const cls=typeof match.className==='string'?match.className:'';
              if(match.getAttribute('aria-selected')==='true'||match.getAttribute('aria-current')==='true'||/(^|\s)(active|selected|current|on)(\s|$)/i.test(cls)) activeLabel=label;
            }
          }
          displayCandidates.sort((a,b)=>a.score-b.score||b.font_size-a.font_size||a.bbox[2]*a.bbox[3]-b.bbox[2]*b.bbox[3]);
          const display=displayCandidates[0]||null;
          const axisPositions=Object.values(checkpointPositions).map(Number).filter(Number.isFinite).sort((a,b)=>a-b);
          const startX=axisPositions.length>=2?axisPositions[0]:(tr?(verticalTrack?tr.top:tr.left):rootBox.left+4);
          const endX=axisPositions.length>=2?axisPositions[axisPositions.length-1]:(tr?(verticalTrack?tr.bottom:tr.right):rootBox.right-4);
          let value=null,min=null,max=null,step=null,ariaNow=null,ariaText=null,currentFraction=null;
          let orientation=verticalTrack?'vertical':'horizontal',value_increases_toward_end=true;
          if(semantic){
            value='value' in semantic?String(semantic.value):null;
            min='min' in semantic?String(semantic.min):semantic.getAttribute('aria-valuemin');
            max='max' in semantic?String(semantic.max):semantic.getAttribute('aria-valuemax');
            step='step' in semantic?String(semantic.step):semantic.getAttribute('aria-valuestep');
            ariaNow=semantic.getAttribute('aria-valuenow'); ariaText=semantic.getAttribute('aria-valuetext');
            const sr=semantic.getBoundingClientRect(),ss=getComputedStyle(semantic);
            orientation=(sr.height>sr.width*1.35||/vertical/.test(ss.writingMode||'')||semantic.getAttribute('orient')==='vertical')?'vertical':'horizontal';
            value_increases_toward_end=String(ss.direction||'ltr').toLowerCase()!=='rtl';
            const n=Number(value??ariaNow),lo=Number(min||0),hi=Number(max||100); if(Number.isFinite(n)&&hi>lo) currentFraction=Math.max(0,Math.min(1,(n-lo)/(hi-lo)));
          }
          if(currentFraction===null&&hr&&endX>startX){
            const handleAxis=verticalTrack?hr.top+hr.height/2:hr.left+hr.width/2;
            currentFraction=Math.max(0,Math.min(1,(handleAxis-startX)/(endX-startX)));
          }
          const boundOutputs=[];
          const addBoundOutput=(el,source)=>{
            if(!el||!visible(el)) return;
            const text=(el.innerText||el.textContent||el.value||'').replace(/\s+/g,' ').trim();
            if(!text) return;
            const item={source,id:el.id||'',tag:(el.tagName||'').toLowerCase(),text:text.slice(0,240),bbox:rect(el)};
            if(!boundOutputs.some(row=>row.id===item.id&&row.text===item.text&&row.source===item.source)) boundOutputs.push(item);
          };
          if(semantic){
            if(semantic.id) document.querySelectorAll(`output[for="${CSS.escape(semantic.id)}"]`).forEach(el=>addBoundOutput(el,'output-for'));
            for(const id of (semantic.getAttribute('aria-controls')||'').split(/\s+/).filter(Boolean)) addBoundOutput(document.getElementById(id),'aria-controls');
            const parent=semantic.closest('label,[role=group],.control,.controls,.slider,.timeline')||semantic.parentElement;
            if(parent) parent.querySelectorAll('output,[aria-live],[aria-current="true"],[aria-selected="true"],.active,.selected').forEach(el=>addBoundOutput(el,'semantic-container'));
          }
          let resolvedCheckpointLabel='';
          let resolvedStateSource='';
          if(activeLabel){ resolvedCheckpointLabel=activeLabel; resolvedStateSource='active-label'; }
          if(!resolvedCheckpointLabel&&ariaText){
            const match=(labels||[]).find(label=>norm(label)===norm(ariaText));
            if(match){ resolvedCheckpointLabel=match; resolvedStateSource='aria-valuetext'; }
          }
          if(!resolvedCheckpointLabel&&!semantic&&currentFraction!==null&&(labels||[]).length){
            const index=Math.max(0,Math.min(labels.length-1,Math.round(currentFraction*Math.max(0,labels.length-1))));
            resolvedCheckpointLabel=labels[index]||'';
            resolvedStateSource=semantic?'native-control-value':'handle-position';
          }
          const ds={}; const stateEl=semantic||handle; if(stateEl) for(const [k,v] of Object.entries(stateEl.dataset||{})) ds[k]=v;
          return {
            candidate_bbox:bbox,
            handle_bbox:hr?rect(handle):null,
            track_bbox:tr?rect(track):bbox,
            handle_source:semantic?'semantic-control':handle?'custom-handle':'fallback-track',
            checkpoint_positions:checkpointPositions,
            checkpoint_points:checkpointPoints,
            checkpoint_targets:checkpointTargets,
            orientation,
            value_increases_toward_end,
            active_label:activeLabel,
            display_label:display?display.label:'',
            display_label_confidence:display?(display.semantic_hint?'high':display.track_band?'low':'medium'):'none',
            display_label_source:display?{id:display.id,className:display.className,bbox:display.bbox,font_size:display.font_size}:null,
            display_label_candidates:displayCandidates.slice(0,12),
            resolved_checkpoint_label:resolvedCheckpointLabel,
            resolved_state_source:resolvedStateSource,
            bound_outputs:boundOutputs.slice(0,12),
            current_fraction:currentFraction,
            value,min,max,step,aria_value_now:ariaNow,aria_value_text:ariaText,
            tag:stateEl?stateEl.tagName.toLowerCase():'', id:stateEl?stateEl.id||'':'',
            role:stateEl?stateEl.getAttribute('role')||'':'', text:stateEl?(stateEl.innerText||stateEl.textContent||'').trim().slice(0,240):'', data:ds,
            state_element:stateEl?{tag:stateEl.tagName.toLowerCase(),id:stateEl.id||'',className:typeof stateEl.className==='string'?stateEl.className:'',data:ds}:null
          };
        }""",
        {"bbox": bbox, "labels": labels},
    )


def _dom_text_changed(before: Dict[str, Any], after: Optional[Dict[str, Any]]) -> bool:
    if not after:
        return False
    normalize = lambda value: re.sub(r"\s+", " ", str(value or "")).strip()
    return normalize(before.get("visibleText")) != normalize(after.get("visibleText"))


def _text_change_fragments(before: Dict[str, Any], after: Optional[Dict[str, Any]]) -> List[str]:

    if not after:
        return []
    normalize = lambda value: re.sub(r"\s+", " ", str(value or "")).strip().lower()
    previous = normalize(before.get("visibleText"))
    current = normalize(after.get("visibleText"))
    fragments: List[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, previous, current).get_opcodes():
        if tag == "equal":
            continue
        fragment = re.sub(r"\s+", "", f"{previous[i1:i2]}|{current[j1:j2]}")
        if fragment and fragment != "|":
            fragments.append(fragment[:240])
    return fragments


def _action_dom_text_changed(
    ambient: Dict[str, Any],
    before: Dict[str, Any],
    after: Optional[Dict[str, Any]],
) -> bool:

    action_fragments = _text_change_fragments(before, after)
    if not action_fragments:
        return False
    ambient_fragments = _text_change_fragments(ambient, before)
    if not ambient_fragments:
        return True
    fragment_shape = lambda value: re.sub(r"\d", "#", value)
    for action in action_fragments:
        if not any(
            action == natural
            or action in natural
            or natural in action
            or (
                len(action) <= 16
                and len(natural) <= 16
                and fragment_shape(action) == fragment_shape(natural)
            )
            or difflib.SequenceMatcher(None, action, natural).ratio() >= 0.78
            for natural in ambient_fragments
        ):
            return True
    return False


def _page_identity_changed(before: Dict[str, Any], after: Optional[Dict[str, Any]]) -> bool:
    return page_identity_changed(before, after)


def _page_identity_matches(
    expected: Dict[str, Any],
    observed: Optional[Dict[str, Any]],
) -> bool:
    expected_slide = expected.get("activeSlide") or {}
    observed_slide = (observed or {}).get("activeSlide") or {}
    expected_reliable = bool(
        expected_slide.get("identity_reliable") or expected_slide.get("data_slide")
    )
    observed_reliable = bool(
        observed_slide.get("identity_reliable") or observed_slide.get("data_slide")
    )
    if expected_reliable:
        return observed_reliable and expected_slide == observed_slide
    return not _page_identity_changed(expected, observed)


def _artifact_name(prefix: str, name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", prefix).strip("_.-")
    return f"{safe}_{name}" if safe else name


def _checkpoint_specs(contract: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    contract = contract or {}
    plan = contract.get("sampling_plan") if isinstance(contract.get("sampling_plan"), dict) else {}
    raw = plan.get("checkpoints") or contract.get("checkpoints") or []
    if not raw:
        raw = ["start", "middle", "end"]
    specs: List[Dict[str, Any]] = []
    denominator = max(1, len(raw) - 1)
    for index, value in enumerate(raw):
        if isinstance(value, dict):
            label = str(value.get("label") or value.get("value") or value.get("id") or f"checkpoint_{index + 1}")
            fraction = value.get("fraction")
            expected_value = value.get("value")
            fraction_source = "contract_explicit" if fraction is not None else "ordinal_hint"
        else:
            label = str(value)
            fraction = None
            expected_value = value
            fraction_source = "generic_position" if label.strip().lower() in {
                "start", "middle", "end", "min", "mid", "max",
                "开始", "中间", "结束", "最小", "最大",
            } else "ordinal_hint"
        try:
            fraction_value = float(fraction) if fraction is not None else index / denominator
        except (TypeError, ValueError):
            fraction_value = index / denominator
        specs.append(
            {
                "index": index,
                "label": label,
                "expected_value": expected_value,
                "fraction": max(0.0, min(1.0, fraction_value)),
                "fraction_source": fraction_source,
            }
        )
    return specs


def _control_fraction(state: Dict[str, Any], fallback: float = 0.5) -> float:
    try:
        value = float(state.get("value") if state.get("value") is not None else state.get("aria_value_now"))
        minimum = float(state.get("min") if state.get("min") not in {None, ""} else 0)
        maximum = float(state.get("max") if state.get("max") not in {None, ""} else 100)
        if maximum > minimum:
            return max(0.0, min(1.0, (value - minimum) / (maximum - minimum)))
    except (TypeError, ValueError):
        pass
    return fallback


def _normalized_checkpoint(value: Any) -> str:
    text = re.sub(r"\s+", "", str(value or "")).replace("：", ":").lower()
    return re.sub(r"(?<!\d)0+(\d)", r"\1", text)


def _numeric_checkpoint(value: Any) -> Optional[float]:
    text = str(value or "").strip().lower()
    if not text or ":" in text:
        return None


    match = re.fullmatch(
        r"(?:[a-z_\u4e00-\u9fff]+\s*[=:：]?\s*)?"
        r"(-?\d+(?:\.\d+)?)\s*"
        r"(?:°|%|degrees?|hours?|hrs?|minutes?|mins?|seconds?|secs?|"
        r"小时|分钟|秒|天|日|条|席|毫米|厘米|米|千米|mm|cm|m|km)?",
        text,
    )
    if not match:
        return None
    try:
        return float(match.group(1))
    except (TypeError, ValueError):
        return None


def _native_checkpoint_fraction(spec: Dict[str, Any], geometry: Dict[str, Any]) -> Optional[float]:
    expected = _numeric_checkpoint(spec.get("expected_value") or spec.get("label"))
    if expected is None:
        return None
    try:
        minimum = float(geometry.get("min"))
        maximum = float(geometry.get("max"))
    except (TypeError, ValueError):
        return None
    if maximum <= minimum or not minimum <= expected <= maximum:
        return None
    return (expected - minimum) / (maximum - minimum)


def _resolved_slider_checkpoint_fraction(
    spec: Mapping[str, Any], geometry: Mapping[str, Any]
) -> Tuple[Optional[float], str]:


    native = _native_checkpoint_fraction(dict(spec), dict(geometry))
    if native is not None:
        return native, "contract_numeric_value"
    try:
        if str(spec.get("fraction_source") or "") == "contract_explicit":
            return max(0.0, min(1.0, float(spec.get("fraction")))), "contract_explicit_fraction"
    except (TypeError, ValueError):
        pass


    if str(spec.get("fraction_source") or "") == "ordinal_hint":
        try:
            return (
                max(0.0, min(1.0, float(spec.get("fraction")))),
                "compiled_checkpoint_order",
            )
        except (TypeError, ValueError):
            pass

    label = str(spec.get("label") or "")
    point = (geometry.get("checkpoint_points") or {}).get(label)
    track = geometry.get("track_bbox") or []
    if isinstance(point, Sequence) and len(point) == 2 and len(track) == 4:
        vertical = str(geometry.get("orientation") or "") == "vertical"
        axis_start = float(track[1] if vertical else track[0])
        axis_length = float(track[3] if vertical else track[2])
        if axis_length > 0:
            axis = float(point[1] if vertical else point[0])
            fraction = max(0.0, min(1.0, (axis - axis_start) / axis_length))
            if geometry.get("value_increases_toward_end", True) is False:
                fraction = 1.0 - fraction
            return fraction, "visible_checkpoint_tick"

    if str(spec.get("fraction_source") or "") == "generic_position":
        try:
            return max(0.0, min(1.0, float(spec.get("fraction")))), "generic_position"
        except (TypeError, ValueError):
            pass

    expected = _normalized_checkpoint(spec.get("expected_value") or label)
    active = _normalized_checkpoint(geometry.get("active_label"))
    resolved = _normalized_checkpoint(geometry.get("resolved_checkpoint_label"))
    if expected and expected in {active, resolved}:
        try:
            return max(0.0, min(1.0, float(geometry.get("current_fraction")))), "active_dom_state"
        except (TypeError, ValueError):
            pass
    return None, "unresolved_semantic_checkpoint"


def _control_numeric_value(geometry: Dict[str, Any]) -> Optional[float]:
    raw = geometry.get("value")
    if raw in {None, ""}:
        raw = geometry.get("aria_value_now")
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _checkpoint_drag_target(
    spec: Mapping[str, Any], geometry: Mapping[str, Any]
) -> Optional[Mapping[str, Any]]:
    target = (geometry.get("checkpoint_targets") or {}).get(
        str(spec.get("label") or "")
    )
    if not isinstance(target, Mapping):
        return None
    listeners = {str(value).lower() for value in target.get("listener_types") or []}
    cursor = str(target.get("cursor") or "").lower()
    if {"pointerdown", "mousedown", "touchstart"} & listeners or cursor in {
        "grab",
        "grabbing",
        "ew-resize",
        "ns-resize",
        "col-resize",
        "row-resize",
    }:
        return target
    return None


def _slider_checkpoint_reached(spec: Dict[str, Any], geometry: Dict[str, Any]) -> bool:
    expected = _normalized_checkpoint(spec.get("expected_value") or spec.get("label"))
    resolved = _normalized_checkpoint(geometry.get("resolved_checkpoint_label"))
    active = _normalized_checkpoint(geometry.get("active_label"))
    values = {
        _normalized_checkpoint(geometry.get("value")),
        _normalized_checkpoint(geometry.get("aria_value_now")),
        _normalized_checkpoint(geometry.get("aria_value_text")),
    }
    display = _normalized_checkpoint(geometry.get("display_label"))
    display_confidence = str(geometry.get("display_label_confidence") or "none")
    expected_numeric = _numeric_checkpoint(spec.get("expected_value") or spec.get("label"))
    actual_raw = geometry.get("value")
    if actual_raw in {None, ""}:
        actual_raw = geometry.get("aria_value_now")
    if expected_numeric is not None and actual_raw not in {None, ""}:
        try:
            actual_numeric = float(actual_raw)
            step = float(geometry.get("step") or 0)
            tolerance = max(1e-6, abs(step) * 0.25) if step > 0 else 1e-6
            return abs(actual_numeric - expected_numeric) <= tolerance
        except (TypeError, ValueError):
            return False
    drag_target = _checkpoint_drag_target(spec, geometry)
    if drag_target is not None:
        point = drag_target.get("point") or []
        track = geometry.get("track_bbox") or []
        if len(point) == 2 and len(track) == 4:
            vertical = geometry.get("orientation") == "vertical"
            axis_start = float(track[1] if vertical else track[0])
            axis_length = float(track[3] if vertical else track[2])
            if axis_length > 0:
                fraction, _source = _resolved_slider_checkpoint_fraction(
                    spec, geometry
                )
                if fraction is None:
                    return False
                if geometry.get("value_increases_toward_end", True) is False:
                    fraction = 1.0 - fraction
                expected_axis = axis_start + axis_length * fraction
                actual_axis = float(point[1] if vertical else point[0])
                return abs(actual_axis - expected_axis) <= max(6.0, axis_length * 0.08)
    trusted_resolved = bool(
        resolved == expected
        and str(geometry.get("resolved_state_source") or "")
        in {"active-label", "aria-valuetext"}
    )
    if expected and (
        trusted_resolved
        or active == expected
        or expected in values
        or (display == expected and display_confidence == "high")
    ):
        return True


    if expected_numeric is not None:
        return False


    if str(geometry.get("tag") or "").lower() == "input" or str(
        geometry.get("role") or ""
    ).lower() == "slider":
        return False
    fraction = geometry.get("current_fraction")
    expected_fraction, _source = _resolved_slider_checkpoint_fraction(spec, geometry)
    if expected_fraction is None:
        return False
    try:
        return abs(float(fraction) - float(expected_fraction)) <= 0.08
    except (TypeError, ValueError):
        return False


def _slider_state_signature(state: Dict[str, Any], geometry: Dict[str, Any]) -> str:
    visible = re.sub(r"\s+", " ", str(state.get("visibleText") or "")).strip()
    control = "|".join(
        str(geometry.get(key) or "")
        for key in (
            "resolved_checkpoint_label",
            "active_label",
            "display_label",
            "value",
            "aria_value_now",
            "aria_value_text",
        )
    )
    bound_outputs = "|".join(
        str(row.get("text") or "")
        for row in geometry.get("bound_outputs") or []
        if isinstance(row, dict)
    )
    return hashlib.sha256(
        f"{control}\n{bound_outputs}\n{visible}".encode("utf-8", errors="replace")
    ).hexdigest()[:16]


def _checkpoint_label_visible(label: str, state: Dict[str, Any]) -> bool:
    text = re.sub(r"\s+", "", str(state.get("visibleText") or "")).lower()
    label_text = re.sub(r"\s+", "", str(label or "")).lower()
    if not label_text or label_text in {"start", "middle", "end"}:
        return False
    if label_text in text:
        return True
    normalized = re.sub(r"(?<!\d)0+(\d)", r"\1", label_text)
    normalized_text = re.sub(r"(?<!\d)0+(\d)", r"\1", text)
    return bool(normalized and normalized in normalized_text)


def _local_frame_energy(
    a,
    b,
    bbox: List[int],
    clip: Dict[str, int],
    *,
    pad_px: int = 28,
) -> float:

    try:
        h, w = a.shape[:2]
        clip_x = float(clip.get("x", 0) or 0)
        clip_y = float(clip.get("y", 0) or 0)
        clip_w = float(clip.get("width", 1280) or 1280)
        clip_h = float(clip.get("height", 720) or 720)
        sx = w / max(1.0, clip_w)
        sy = h / max(1.0, clip_h)
        x0 = int(max(0, (float(bbox[0]) - clip_x - pad_px) * sx))
        y0 = int(max(0, (float(bbox[1]) - clip_y - pad_px) * sy))
        x1 = int(min(w, (float(bbox[0]) + float(bbox[2]) - clip_x + pad_px) * sx))
        y1 = int(min(h, (float(bbox[1]) + float(bbox[3]) - clip_y + pad_px) * sy))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return 0.0
        return frame_energy(a[y0:y1, x0:x1], b[y0:y1, x0:x1])
    except Exception:
        return 0.0


def _frame_energy_outside_roi(
    a,
    b,
    bbox: List[int],
    clip: Dict[str, int],
    *,
    pad_px: int = 8,
) -> float:

    try:
        h, w = a.shape[:2]
        clip_x = float(clip.get("x", 0) or 0)
        clip_y = float(clip.get("y", 0) or 0)
        clip_w = float(clip.get("width", 1280) or 1280)
        clip_h = float(clip.get("height", 720) or 720)
        sx = w / max(1.0, clip_w)
        sy = h / max(1.0, clip_h)
        x0 = int(max(0, (float(bbox[0]) - clip_x - pad_px) * sx))
        y0 = int(max(0, (float(bbox[1]) - clip_y - pad_px) * sy))
        x1 = int(min(w, (float(bbox[0]) + float(bbox[2]) - clip_x + pad_px) * sx))
        y1 = int(min(h, (float(bbox[1]) + float(bbox[3]) - clip_y + pad_px) * sy))
        masked = b.copy()
        masked[y0:y1, x0:x1] = a[y0:y1, x0:x1]
        return frame_energy(a, masked)
    except Exception:
        return 0.0


def _declared_for_action(action: str, declared_inter: Dict[str, bool]) -> bool:
    if declared_inter.get(action):
        return True
    if action == "hover" and declared_inter.get("mousemove"):
        return True
    if action == "drag" and declared_inter.get("slider"):
        return True
    if action == "slider" and declared_inter.get("drag"):
        return True
    return False


def _candidate_area(cand: Dict[str, Any]) -> int:
    bbox = cand.get("bbox") or [0, 0, 0, 0]
    return int(max(0, bbox[2]) * max(0, bbox[3]))


def _is_nav_like(cand: Dict[str, Any]) -> bool:
    text = str(cand.get("text") or "").strip().lower()
    name = str(cand.get("name") or "").strip().lower()
    why = str(cand.get("why") or "").strip().lower()
    bbox = cand.get("bbox") or [0, 0, 0, 0]
    area = _candidate_area(cand)
    if re.search(
        r"\b(nav|pager|pagination|page[-_ ]?dot|dotlabel|progress|toc|sidebar|"
        r"chapter[-_ ]?rail|(?:deck|slide|page)[-_ ]?(?:next|prev|previous|arrow))\b",
        f"{name} {why}",
    ):
        return True
    if text in {"←", "→", "<", ">", "next", "prev", "previous"} and (
        area <= 1600 and (bbox[1] > 620 or bbox[0] < 80 or bbox[0] > 1180)
    ):
        return True
    if re.fullmatch(r"(?:\d{1,2}|0\d|[ivx]{1,5})(?:\s*/\s*\d{1,2})?", text):
        return True
    if area <= 1200 and (bbox[1] > 620 or bbox[0] < 80 or bbox[0] > 1180):
        return True
    return False


def _contract_candidate_priority(
    cand: Dict[str, Any],
    declared_inter: Dict[str, bool],
    declared_motifs: Dict[str, bool] = None,
) -> Tuple[int, int]:

    declared_motifs = declared_motifs or {}
    ctype = cand.get("type")
    visual_hover_contract = bool(
        (declared_inter.get("hover") or declared_inter.get("mousemove"))
        and any(declared_motifs.get(name) for name in ("canvas", "webgl", "particle"))
    )
    if _is_nav_like(cand):
        return 9, 0
    if visual_hover_contract and ctype == "canvas":
        return 0, -min(250, _candidate_area(cand) // 1000)
    if visual_hover_contract and ctype == "visual":
        return 0, -min(250, _candidate_area(cand) // 1000)
    if declared_inter.get("slider") and ctype == "slider":
        if cand.get("tag") == "input":
            return 0, -3
        if cand.get("role") == "slider":
            return 0, -2
        return 0, 0
    if declared_inter.get("slider") and ctype == "visual":
        return 0, 1
    if declared_inter.get("hold") and ctype == "canvas":
        return 0, -min(250, _candidate_area(cand) // 1000)
    if declared_inter.get("hold") and ctype == "visual":
        return 0, -min(250, _candidate_area(cand) // 1000)
    if declared_inter.get("mousemove") and ctype == "canvas":
        return 0, -min(250, _candidate_area(cand) // 1000)
    if declared_inter.get("mousemove") and ctype == "visual":
        return 0, -min(250, _candidate_area(cand) // 1000)
    if declared_inter.get("hover") and ctype == "click" and (cand.get("text") or cand.get("name")):
        return 0, -2
    if declared_inter.get("hover") and ctype == "click":
        return 0, -1
    if declared_inter.get("hover") and ctype == "visual" and (cand.get("text") or cand.get("name")):
        return 0, 0
    if (declared_inter.get("hover") or declared_inter.get("mousemove")) and ctype in {"canvas", "visual"}:
        return 0, 0 if _candidate_area(cand) < 250000 else 2
    if declared_inter.get("drag") and ctype in {"canvas", "visual", "click"}:
        affinity = _candidate_action_affinity(cand, "drag")
        decorative = bool(re.search(r"(?:^|[\s_-])(bg|background|ambient|decor)(?:$|[\s_-])", str(cand.get("name") or ""), re.I))
        return (0 if affinity >= 5 else 2), (-affinity * 10) + (20 if decorative else 0) + min(20, _candidate_area(cand) // 100000)
    if declared_inter.get("wheel") and ctype == "canvas":
        return 0, 2
    if declared_inter.get("click") and ctype == "click":
        return 1, 0
    if ctype == "slider":
        return 2, 0
    if ctype in {"canvas", "visual"}:
        return 3, 0
    return 4, 0


def _contract_terms(contract: Optional[Dict[str, Any]]) -> List[str]:
    if not contract:
        return []
    raw_terms: List[str] = []
    for value in contract.get("target_objects", []) or []:
        raw_terms.append(str(value))
    for key in ("location", "trigger", "expected_observation"):
        value = contract.get(key)
        if value:
            raw_terms.append(str(value))
    terms: List[str] = []
    for raw in raw_terms:
        for piece in re.split(r"[\s,，、/;；:：()（）]+", raw):
            piece = piece.strip().lower()
            if len(piece) >= 2 and piece not in {"点击", "触发", "观察", "区域", "target", "objects"}:
                terms.append(piece)
    return sorted(set(terms), key=len, reverse=True)


def _contract_hit_count(cand: Dict[str, Any], terms: List[str]) -> int:
    if not terms:
        return 0
    blob = f"{cand.get('text','')} {cand.get('name','')} {cand.get('why','')}".lower()
    return sum(1 for term in terms if term and term in blob)


def _location_penalty(cand: Dict[str, Any], location: str) -> int:
    if not location:
        return 0
    bbox = cand.get("bbox") or [0, 0, 0, 0]
    cx = bbox[0] + bbox[2] / 2
    cy = bbox[1] + bbox[3] / 2
    penalty = 0
    loc = location.lower()
    if ("左" in loc or "left" in loc) and cx > 640:
        penalty += 1
    if ("右" in loc or "right" in loc) and cx < 640:
        penalty += 1
    if ("上" in loc or "top" in loc) and cy > 360:
        penalty += 1
    if ("下" in loc or "bottom" in loc) and cy < 360:
        penalty += 1
    if ("中" in loc or "center" in loc or "主体" in loc) and (cx < 180 or cx > 1100 or cy < 80 or cy > 660):
        penalty += 1
    return penalty


def _contractual_candidate_priority(
    cand: Dict[str, Any],
    declared_inter: Dict[str, bool],
    declared_motifs: Dict[str, bool],
    contract: Optional[Dict[str, Any]],
) -> Tuple[int, int, int, int]:
    base_a, base_b = _contract_candidate_priority(cand, declared_inter, declared_motifs)
    terms = _contract_terms(contract)
    hits = _contract_hit_count(cand, terms)
    location = str((contract or {}).get("location") or "")
    no_semantic_penalty = 1 if terms and hits == 0 and cand.get("type") != "canvas" else 0
    return base_a + no_semantic_penalty, _location_penalty(cand, location), -hits, base_b


def _bbox_contains(outer: List[int], inner: List[int]) -> bool:
    if len(outer) != 4 or len(inner) != 4:
        return False
    cx = float(inner[0]) + float(inner[2]) / 2.0
    cy = float(inner[1]) + float(inner[3]) / 2.0
    return float(outer[0]) <= cx <= float(outer[0]) + float(outer[2]) and float(outer[1]) <= cy <= float(outer[1]) + float(outer[3])


def _dedupe_generic_click_candidates(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:

    click_rows = [row for row in candidates if row.get("type") == "click" and not _is_nav_like(row)]
    broad_ids = set()
    for candidate in click_rows:
        bbox = candidate.get("bbox") or []
        area = _candidate_area(candidate)
        contained_roots = {
            str(other.get("semantic_root_key") or "")
            for other in click_rows
            if other is not candidate
            and _candidate_area(other) < area * 0.75
            and _bbox_contains(bbox, other.get("bbox") or [])
            and str(other.get("semantic_root_key") or "") != str(candidate.get("semantic_root_key") or "")
        }
        if len({key for key in contained_roots if key}) >= 2 and candidate.get("tag") not in {"button", "a"}:
            broad_ids.add(id(candidate))

    grouped: Dict[str, Dict[str, Any]] = {}
    passthrough: List[Dict[str, Any]] = []
    for candidate in candidates:
        if id(candidate) in broad_ids:
            continue
        if candidate.get("type") != "click" or _is_nav_like(candidate):
            passthrough.append(candidate)
            continue
        key = str(candidate.get("semantic_root_key") or "")
        if not key:
            passthrough.append(candidate)
            continue
        root_bbox = candidate.get("semantic_root_bbox") or candidate.get("bbox") or []
        root_area = float(root_bbox[2]) * float(root_bbox[3]) if len(root_bbox) == 4 else _candidate_area(candidate)
        candidate["semantic_root_area_distance"] = abs(root_area - _candidate_area(candidate))
        previous = grouped.get(key)
        if previous is None or float(candidate["semantic_root_area_distance"]) < float(previous.get("semantic_root_area_distance") or 0):
            grouped[key] = candidate
    retained_ids = {id(row) for row in grouped.values()} | {id(row) for row in passthrough}
    return [row for row in candidates if id(row) in retained_ids]


def run_episode(
    page,
    clip: Dict[str, int],
    cand: Dict[str, Any],
    sig: Dict[str, Any],
    declared_inter: Dict[str, bool],
    out_dir: Path,
    idx: int,
    strategy_id: str = "",
    artifact_prefix: str = "",
    timeline_origin_s: Optional[float] = None,
    explicit_action: Optional[str] = None,
    destination_candidate: Optional[Dict[str, Any]] = None,
    checkpoint_label: str = "",
    checkpoint_ordinal: int = 1,
    checkpoint_count: int = 1,
    drag_landing_variant: str = "",
    allow_auxiliary_actions: bool = True,
) -> Dict[str, Any]:
    bbox = cand["bbox"]
    ctype = cand["type"]
    cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
    audit_eval_id = str(cand.get("source_eval_id") or cand.get("eval_id") or "")
    if explicit_action:
        action = explicit_action
    elif ctype == "slider" or (declared_inter.get("slider") and ctype == "visual"):
        action = "slider"
    elif declared_inter.get("hold"):
        action = "hold"
    elif declared_inter.get("mousemove"):
        action = "mousemove"
    elif declared_inter.get("hover"):
        action = "hover"
    elif declared_inter.get("click"):
        action = "click"
    elif declared_inter.get("drag"):
        action = "drag"
    elif declared_inter.get("wheel"):
        action = "wheel"
    elif ctype == "canvas":
        if declared_inter.get("wheel") or sig.get("wheel"):
            action = "wheel"
        elif declared_inter.get("drag") or declared_inter.get("slider") or sig.get("drag"):
            action = "drag"
        elif sig.get("hover"):
            action = "hover"
        else:
            action = "drag"
    else:
        action = "click"
    if action == "hover" and strategy_id == "interaction.hover_tooltip_or_highlight":
        allow_auxiliary_actions = False
    name = _artifact_name(artifact_prefix, f"ep{idx}_{action}")
    if action == "hover":
        page.mouse.move(4, 4)
        page.wait_for_timeout(180)
    elif action == "click" and sig.get("hover") and ctype != "slider":


        page.mouse.move(cx, cy)
        page.wait_for_timeout(180)
    ambient_png, ambient_s, ambient_g = capture_state(page, clip)
    page.wait_for_timeout(250)
    before_png, before_s, before_g = capture_state(page, clip)
    ambient_delta = frame_energy(ambient_g, before_g)
    local_ambient_delta = _local_frame_energy(ambient_g, before_g, bbox, clip)
    tagged = tag_candidate(page, bbox, str(cand.get("eval_id") or ""))
    before_target_visual = capture_target_visual_state(
        page, bbox, str(cand.get("eval_id") or "")
    )
    timeline_origin_s = float(timeline_origin_s or time.monotonic())
    action_started_at = time.monotonic()
    action_start_offset_s = max(0.0, action_started_at - timeline_origin_s)
    _install_event_delivery_audit(page)
    err = None
    mid_png = None
    mid_s = None
    mid_g = None
    used_dom_click_fallback = False
    used_playwright_locator_retry = False
    mid_target_visual: Dict[str, Any] = {}
    pointer_phase_times: Dict[str, float] = {}
    try:
        if action == "observe":
            mid_png, mid_s, mid_g = capture_state(page, clip)
            mid_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
        elif action == "slider" and tagged:
            tag = cand.get("tag")
            role = cand.get("role")
            if tag == "input" or role == "slider":
                page.eval_on_selector(
                    '[data-ep="1"]',
                    """el => {
                      if (el.tagName && el.tagName.toLowerCase()==='input') {
                        const mx=Number(el.max||100); el.value=String(mx);
                        el.dispatchEvent(new Event('input',{bubbles:true}));
                        el.dispatchEvent(new Event('change',{bubbles:true}));
                      } else {
                        el.setAttribute('aria-valuenow', el.getAttribute('aria-valuemax') || '100');
                        el.dispatchEvent(new PointerEvent('pointerdown',{bubbles:true}));
                        el.dispatchEvent(new PointerEvent('pointerup',{bubbles:true}));
                        el.dispatchEvent(new Event('change',{bubbles:true}));
                      }
                    }""",
                )
            else:
                page.mouse.move(max(2, bbox[0] + 4), cy)
                page.mouse.down()
                pointer_phase_times["pointerdown"] = max(
                    0.0, time.monotonic() - timeline_origin_s
                )
                page.mouse.move(min(1278, bbox[0] + bbox[2] - 4), cy, steps=14)
                pointer_phase_times["checkpoint_during_drag"] = max(
                    0.0, time.monotonic() - timeline_origin_s
                )
                page.mouse.up()
                pointer_phase_times["pointerup"] = max(
                    0.0, time.monotonic() - timeline_origin_s
                )
        elif action == "wheel":
            page.mouse.move(cx, cy)
            page.mouse.wheel(0, 450)
        elif action == "mousemove":
            inset_x = max(6.0, min(48.0, bbox[2] * 0.18))
            inset_y = max(6.0, min(36.0, bbox[3] * 0.22))
            points = [
                (bbox[0] + inset_x, bbox[1] + inset_y),
                (cx, cy),
                (bbox[0] + bbox[2] - inset_x, bbox[1] + bbox[3] - inset_y),
            ]
            page.mouse.move(*points[0])
            page.wait_for_timeout(180)
            page.mouse.move(*points[1], steps=6)
            page.wait_for_timeout(180)
            mid_png, mid_s, mid_g = capture_state(page, clip)
            mid_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
            page.mouse.move(*points[2], steps=6)
            page.wait_for_timeout(180)
        elif action == "hover":
            page.mouse.move(cx, cy)
            page.wait_for_timeout(250)
            mid_png, mid_s, mid_g = capture_state(page, clip)
            mid_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
        elif action == "drag":
            destination_point = _declared_drag_destination_point(
                cand,
                destination_candidate=destination_candidate,
                checkpoint_label=checkpoint_label,
                checkpoint_ordinal=checkpoint_ordinal,
                checkpoint_count=checkpoint_count,
                landing_variant=drag_landing_variant,
            )
            end_x, end_y = destination_point or (cx + 90, cy + 30)
            page.mouse.move(cx, cy)
            page.mouse.down()
            pointer_phase_times["pointerdown"] = max(
                0.0, time.monotonic() - timeline_origin_s
            )
            page.mouse.move((cx + end_x) / 2, (cy + end_y) / 2, steps=6)
            page.wait_for_timeout(80)
            mid_png, mid_s, mid_g = capture_state(page, clip)
            pointer_phase_times["checkpoint_during_drag"] = max(
                0.0, time.monotonic() - timeline_origin_s
            )
            mid_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
            page.mouse.move(end_x, end_y, steps=6)
            page.mouse.up()
            pointer_phase_times["pointerup"] = max(
                0.0, time.monotonic() - timeline_origin_s
            )
        elif action == "double_click":
            page.mouse.dblclick(cx, cy, delay=90)
        elif action == "hold":
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.wait_for_timeout(850)
            page.mouse.move(min(1278, cx + 8), min(718, cy + 5), steps=4)
            page.mouse.up()
        else:
            try:
                page.mouse.click(cx, cy)
            except Exception:
                if tagged:
                    used_dom_click_fallback = True
                    page.eval_on_selector('[data-ep="1"]', "el=>el.click()")
    except Exception as ex:
        err = str(ex)[:220]
    immediate_delivery: Optional[Dict[str, Any]] = None
    if action in {"click", "double_click"} and tagged and not used_dom_click_fallback:
        immediate_delivery = _read_event_delivery_audit(
            page,
            audit_eval_id,
            action,
            finalize=False,
        )
        if (
            not immediate_delivery.get("trusted_event_delivered")
            and not immediate_delivery.get("navigation_during_action")
        ):
            try:
                page.locator('[data-ep="1"]').click(force=True, timeout=1200)
                used_playwright_locator_retry = True
                err = None
            except Exception as ex:
                if err is None:
                    err = str(ex)[:220]
    action_completed_s = max(0.0, time.monotonic() - timeline_origin_s)
    if action in {"click", "double_click"} and mid_png is None:
        page.wait_for_timeout(120)
        mid_png, mid_s, mid_g = capture_state(page, clip)
        mid_target_visual = capture_target_visual_state(
            page, bbox, str(cand.get("eval_id") or "")
        )
        page.wait_for_timeout(580)
    else:
        page.wait_for_timeout(120 if action == "observe" else 700)
    feedback_settled_s = max(0.0, time.monotonic() - timeline_origin_s)
    after_png, after_s, after_g = capture_state(page, clip)
    after_target_visual = capture_target_visual_state(
        page, bbox, str(cand.get("eval_id") or "")
    )
    event_delivery = _read_event_delivery_audit(page, audit_eval_id, action)
    if immediate_delivery and immediate_delivery.get("navigation_during_action"):
        event_delivery["navigation_during_action"] = True
        event_delivery["audit_unavailable_reason"] = immediate_delivery.get(
            "audit_unavailable_reason"
        )
    target_accessibility = page.evaluate(
        """() => {
          const el=document.querySelector('[data-ep="1"]');
          if(!el) return {checked:false,accessible:false,reason:'tagged_target_missing'};
          const r=el.getBoundingClientRect();
          const x=Math.max(0,Math.min(innerWidth-1,r.left+r.width/2));
          const y=Math.max(0,Math.min(innerHeight-1,r.top+r.height/2));
          const top=document.elementFromPoint(x,y);
          const accessible=Boolean(top&&(top===el||el.contains(top)));
          return {
            checked:true,
            accessible,
            target_tag:(el.tagName||'').toLowerCase(),
            target_id:el.id||'',
            top_tag:top&&top.tagName?(top.tagName||'').toLowerCase():'',
            top_id:top&&top.id||'',
            top_class:top&&typeof top.className==='string'?top.className:'',
          };
        }"""
    )

    state_normalization = None
    toggle_cycle = None
    listener_types = set(cand.get("listener_types") or ())
    preliminary_navigation = _page_identity_changed(before_s, after_s)
    preliminary_text_changed = _dom_text_changed(before_s, after_s)
    preliminary_visual_changed = frame_energy(before_g, after_g) > max(0.004, ambient_delta * 2.5)


    if (
        allow_auxiliary_actions
        and action == "hover"
        and strategy_id == "interaction.hover_tooltip_or_highlight"
        and not preliminary_navigation
        and not preliminary_text_changed
        and "click" in listener_types
        and (
            {"mouseenter", "mouseover", "mousemove", "pointermove"} & listener_types
            or cand.get("active_like")
        )
    ):
        try:
            page.mouse.click(cx, cy)
            page.mouse.move(4, 4)
            page.wait_for_timeout(220)
            neutral_png, neutral_s, neutral_g = capture_state(page, clip)
            neutral_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
            page.mouse.move(cx, cy)
            page.wait_for_timeout(280)
            retry_mid_png, retry_mid_s, retry_mid_g = capture_state(page, clip)
            retry_mid_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
            page.wait_for_timeout(420)
            retry_after_png, retry_after_s, retry_after_g = capture_state(page, clip)
            retry_after_target_visual = capture_target_visual_state(
                page, bbox, str(cand.get("eval_id") or "")
            )
            if (
                not _page_identity_changed(neutral_s, retry_after_s)
                and (
                    _dom_text_changed(neutral_s, retry_after_s)
                    or frame_energy(neutral_g, retry_mid_g) > 0.004
                    or frame_energy(neutral_g, retry_after_g) > 0.004
                )
            ):
                before_png, before_s, before_g = neutral_png, neutral_s, neutral_g
                mid_png, mid_s, mid_g = retry_mid_png, retry_mid_s, retry_mid_g
                after_png, after_s, after_g = retry_after_png, retry_after_s, retry_after_g
                before_target_visual = neutral_target_visual
                mid_target_visual = retry_mid_target_visual
                after_target_visual = retry_after_target_visual
                ambient_delta = 0.0
                local_ambient_delta = 0.0
                state_normalization = {
                    "action": "click_toggle_off_then_pointer_leave",
                    "reason": "auto-open state normalized before declared hover",
                    "runtime_valid": True,
                }
        except Exception as ex:
            state_normalization = {"action": "click_toggle_off_then_pointer_leave", "runtime_valid": False, "error": str(ex)[:220]}


    if (
        allow_auxiliary_actions
        and action == "click"
        and not preliminary_navigation
        and len(str(after_s.get("visibleText") or "")) + 4 < len(str(before_s.get("visibleText") or ""))
    ):
        try:
            page.mouse.click(cx, cy)
            page.wait_for_timeout(520)
            toggle_png, toggle_s, toggle_g = capture_state(page, clip)
            toggle_runtime_valid = not _page_identity_changed(after_s, toggle_s) and int(toggle_s.get("errs") or 0) <= int(before_s.get("errs") or 0)
            toggle_restored = bool(
                toggle_runtime_valid
                and (
                    len(str(toggle_s.get("visibleText") or "")) >= len(str(before_s.get("visibleText") or "")) - 8
                    or frame_energy(after_g, toggle_g) > 0.004
                )
            )
            toggle_name = f"{name}_toggle_return.png"
            with open(out_dir / toggle_name, "wb") as f:
                f.write(toggle_png)
            toggle_cycle = {
                "second_activation_executed": True,
                "runtime_valid": toggle_runtime_valid,
                "restored_visible_state": toggle_restored,
                "visible_text_after_second_activation": str(toggle_s.get("visibleText") or "")[:1800],
                "shot": toggle_name,
            }
        except Exception as ex:
            toggle_cycle = {"second_activation_executed": True, "runtime_valid": False, "restored_visible_state": False, "error": str(ex)[:220]}
    page.evaluate("() => { const e=document.querySelector('[data-ep]'); if(e) e.removeAttribute('data-ep'); }")

    delta = frame_energy(before_g, after_g)
    adjusted_delta = max(0.0, delta - ambient_delta)
    mid_delta = frame_energy(before_g, mid_g) if mid_g is not None else 0.0
    mid_adjusted_delta = max(0.0, mid_delta - ambient_delta) if mid_g is not None else 0.0
    effective_adjusted_delta = max(adjusted_delta, mid_adjusted_delta)
    local_delta = _local_frame_energy(before_g, after_g, bbox, clip)
    local_adjusted_delta = max(0.0, local_delta - local_ambient_delta)
    mid_local_delta = _local_frame_energy(before_g, mid_g, bbox, clip) if mid_g is not None else 0.0
    mid_local_adjusted_delta = max(0.0, mid_local_delta - local_ambient_delta) if mid_g is not None else 0.0
    effective_local_adjusted_delta = max(local_adjusted_delta, mid_local_adjusted_delta)
    ambient_text_changed = _dom_text_changed(ambient_s, before_s)
    text_changed_raw = _dom_text_changed(before_s, after_s)
    mid_text_changed_raw = _dom_text_changed(before_s, mid_s)
    text_changed = bool(text_changed_raw and _action_dom_text_changed(ambient_s, before_s, after_s))
    mid_text_changed = bool(mid_text_changed_raw and _action_dom_text_changed(ambient_s, before_s, mid_s))
    indicator_changed = _page_identity_changed(before_s, after_s)
    mid_indicator_changed = _page_identity_changed(before_s, mid_s)
    new_error = after_s["errs"] > before_s["errs"]
    declared = bool(explicit_action) or _declared_for_action(action, declared_inter)
    visual_threshold = 0.003 if (action == "hover" and declared_inter.get("mousemove")) else (0.004 if declared else 0.008)
    if declared and action == "hover" and cand.get("tag") in {"canvas", "svg"}:
        local_visual_threshold = 0.0025
    else:
        local_visual_threshold = 0.004 if declared and action == "hover" else (0.006 if declared else 0.01)
    local_response_candidate = effective_local_adjusted_delta > local_visual_threshold
    local_response_reliable = local_ambient_delta <= 0.003
    local_responded = bool(local_response_candidate and local_response_reliable)
    global_visual_changed = effective_adjusted_delta > visual_threshold
    listener_accepts_action = bool(
        (action in {"click", "double_click"} and ({"click", "mousedown", "pointerdown"} & listener_types))
        or (action == "hover" and ({"mouseenter", "mouseover", "mousemove", "pointermove"} & listener_types))
        or (action == "drag" and ({"pointerdown", "mousedown", "touchstart"} & listener_types))
        or (action == "wheel" and "wheel" in listener_types)
        or cand.get("why") == "onclick-handler"
    )


    off_roi_delta = _frame_energy_outside_roi(before_g, after_g, bbox, clip)
    mid_off_roi_delta = _frame_energy_outside_roi(before_g, mid_g, bbox, clip) if mid_g is not None else 0.0
    off_roi_changed = bool(max(off_roi_delta, mid_off_roi_delta) > visual_threshold)
    drag_target_is_graphics_surface = str(cand.get("tag") or "").lower() in {"canvas", "svg"} or str(cand.get("type") or "").lower() == "canvas"
    drag_selection_suspected = bool(
        action == "drag"
        and local_responded
        and not off_roi_changed
        and not text_changed
        and not mid_text_changed
        and not indicator_changed
        and not mid_indicator_changed
        and not listener_accepts_action
        and not drag_target_is_graphics_surface
    )
    if drag_selection_suspected:
        local_responded = False
        local_response_candidate = False
    physical_bound_response = bool(
        (action in {"hover", "mousemove"} and local_response_candidate)
        or (listener_accepts_action and (local_response_candidate or global_visual_changed))
    )


    global_response = bool(global_visual_changed or text_changed or mid_text_changed)
    responded = bool(
        local_responded
        or physical_bound_response
        or global_response
        or text_changed
        or mid_text_changed
        or indicator_changed
        or mid_indicator_changed
    )
    runtime_valid = not new_error and not err
    action_delivery_verified = bool(
        tagged
        and event_delivery.get("trusted_event_delivered")
        and not used_dom_click_fallback
    )
    navigation_changed = bool(indicator_changed or mid_indicator_changed)
    trigger_semantics_compatible = _trigger_semantics_compatible(
        declared=declared,
        action=action,
        listener_accepts_action=listener_accepts_action,
        action_delivery_verified=action_delivery_verified,
    )
    accepted_response = bool(responded and runtime_valid and not navigation_changed and trigger_semantics_compatible)
    change_kind = "navigation" if navigation_changed else ("in_page" if accepted_response else "none")

    before_name = f"{name}_before.png"
    after_name = f"{name}_after.png"
    mid_name = f"{name}_mid.png" if mid_png is not None else ""
    with open(out_dir / before_name, "wb") as f:
        f.write(before_png)
    if mid_png is not None:
        with open(out_dir / mid_name, "wb") as f:
            f.write(mid_png)
    with open(out_dir / after_name, "wb") as f:
        f.write(after_png)

    action_timeline = _generic_action_timeline(
        action=action,
        target=cand,
        event_delivery=event_delivery,
        before_state=before_s,
        mid_state=mid_s,
        after_state=after_s,
        pointer_phase_times=pointer_phase_times,
        start_offset_s=action_start_offset_s,
        action_completed_s=action_completed_s,
        feedback_settled_s=feedback_settled_s,
        episode_elapsed_s=time.monotonic() - timeline_origin_s,
        responded=responded,
        accepted_response=accepted_response,
        runtime_valid=runtime_valid,
        action_error=err,
        state_normalization=state_normalization,
        toggle_cycle=toggle_cycle,
    )

    return {
        "name": name,
        "strategy_id": strategy_id,
        "action": action,
        "origin": "contract" if declared else "discovered",
        "checkpoint_label": checkpoint_label or None,
        "drag_landing_variant": drag_landing_variant or None,
        "target": {
            "tag": cand.get("tag"),
            "role": cand.get("role"),
            "text": cand.get("text"),
            "name": cand.get("name"),
            "bbox": bbox,
            "why": cand.get("why"),
            "listener_types": sorted(listener_types),
            "eval_id": cand.get("eval_id"),
            "hit_test": cand.get("hit_test"),
            "covered_by": cand.get("covered_by"),
            "active_like": bool(cand.get("active_like")),
            "nav_like": _is_nav_like(cand),
            "area": _candidate_area(cand),
            "semantic_root_key": cand.get("semantic_root_key"),
            "semantic_root_bbox": cand.get("semantic_root_bbox"),
        },
        "responded": responded,
        "runtime_valid": runtime_valid,
        "accepted_response": accepted_response,
        "action_delivery_verified": action_delivery_verified,
        "event_delivery": event_delivery,
        "action_timeline": action_timeline,
        "new_error": new_error,
        "action_error": err,
        "evidence": {
            "pixel_delta": round(delta, 4),
            "mid_pixel_delta": round(mid_delta, 4),
            "ambient_baseline_delta": round(ambient_delta, 4),
            "adjusted_pixel_delta": round(adjusted_delta, 4),
            "mid_adjusted_pixel_delta": round(mid_adjusted_delta, 4),
            "effective_adjusted_pixel_delta": round(effective_adjusted_delta, 4),
            "global_visual_changed_diagnostic": global_visual_changed,
            "visual_response_threshold": visual_threshold,
            "local_pixel_delta": round(local_delta, 4),
            "mid_local_pixel_delta": round(mid_local_delta, 4),
            "local_ambient_baseline_delta": round(local_ambient_delta, 4),
            "local_adjusted_pixel_delta": round(local_adjusted_delta, 4),
            "mid_local_adjusted_pixel_delta": round(mid_local_adjusted_delta, 4),
            "effective_local_adjusted_pixel_delta": round(effective_local_adjusted_delta, 4),
            "local_visual_response_threshold": local_visual_threshold,
            "local_response_candidate": local_response_candidate,
            "local_response_reliable": local_response_reliable,
            "local_responded": local_responded,
            "listener_accepts_action": listener_accepts_action,
            "trigger_semantics_compatible": trigger_semantics_compatible,
            "action_delivery_verified": action_delivery_verified,
            "physical_bound_response": physical_bound_response,
            "text_changed": text_changed,
            "dom_text_changed": text_changed,
            "raw_dom_text_changed": text_changed_raw,
            "ambient_dom_text_changed": ambient_text_changed,
            "mid_text_changed": mid_text_changed,
            "mid_dom_text_changed": mid_text_changed,
            "before_visible_text": str(before_s.get("visibleText") or "")[:1800],
            "mid_visible_text": str((mid_s or {}).get("visibleText") or "")[:1800],
            "after_visible_text": str(after_s.get("visibleText") or "")[:1800],
            "indicator_changed": indicator_changed,
            "mid_indicator_changed": mid_indicator_changed,
            "before_ind": before_s["ind"] or ambient_s["ind"],
            "after_ind": after_s["ind"],
            "before_active_slide": before_s.get("activeSlide"),
            "after_active_slide": after_s.get("activeSlide"),
            "target_visual_states": {
                "before": before_target_visual,
                "mid": mid_target_visual,
                "after": after_target_visual,
            },
        },
        "change_kind": change_kind,
        "in_page_responded": bool(accepted_response and change_kind == "in_page"),
        "physical_pointer_action": bool(event_delivery.get("trusted_event_delivered") and not used_dom_click_fallback),
        "playwright_locator_retry": used_playwright_locator_retry,
        "physical_target_accessibility": target_accessibility,
        "physical_target_inaccessible_confirmed": bool(
            action in {"click", "double_click"}
            and tagged
            and not event_delivery.get("trusted_event_delivered")
            and isinstance(target_accessibility, dict)
            and target_accessibility.get("checked") is True
            and target_accessibility.get("accessible") is False
        ),
        "state_normalization": state_normalization,
        "toggle_cycle": toggle_cycle,
        "shots": {
            "before": before_name,
            "mid": mid_name,
            "after": after_name,
            "toggle_return": (toggle_cycle or {}).get("shot", ""),
        },
    }


def _declared_drag_destination_point(
    source_candidate: Dict[str, Any],
    *,
    destination_candidate: Optional[Dict[str, Any]],
    checkpoint_label: str,
    checkpoint_ordinal: int,
    checkpoint_count: int,
    landing_variant: str = "",
) -> Optional[Tuple[float, float]]:
    destination_bbox = (destination_candidate or {}).get("bbox") or []
    if len(destination_bbox) == 4:
        left, top, width, height = [float(value) for value in destination_bbox]
        source_bbox = source_candidate.get("bbox") or []
        if landing_variant == "outside_destination":
            if len(source_bbox) == 4:
                source_center_x = float(source_bbox[0]) + float(source_bbox[2]) / 2
                destination_center_x = left + width / 2
                offset = max(12.0, width * 0.18)
                x = left - offset if source_center_x <= destination_center_x else left + width + offset
            else:
                x = left - max(12.0, width * 0.18)
            return max(4.0, x), top + height / 2
        if landing_variant == "source_edge_alignment" and len(source_bbox) == 4:
            return (
                max(4.0, left - float(source_bbox[2]) / 2),
                max(4.0, top - float(source_bbox[3]) / 2),
            )
        return left + width / 2, top + height / 2
    if not checkpoint_label:
        return None
    source_bbox = source_candidate.get("bbox") or []
    semantic_bbox = source_candidate.get("semantic_root_bbox") or []
    track_bbox = semantic_bbox if len(semantic_bbox) == 4 else source_bbox
    if len(track_bbox) != 4:
        return None
    left, top, width, height = [float(value) for value in track_bbox]
    label = _normalize_target_text(checkpoint_label)
    vertical = bool(re.search(r"偏上|上移|向上|偏下|下移|向下|\b(?:up|upper|down|lower)\b", label))
    if re.search(r"偏左|向左|\bleft\b|\blow\b|低", label):
        fraction = 0.2
    elif re.search(r"偏右|向右|\bright\b|\bhigh\b|高", label):
        fraction = 0.8
    elif re.search(r"中间|\bmedium\b|\bmiddle\b|中档", label):
        fraction = 0.5
    elif checkpoint_count > 1:
        fraction = 0.15 + 0.7 * (checkpoint_ordinal - 1) / (checkpoint_count - 1)
    else:
        fraction = 0.75
    if vertical:
        if re.search(r"偏上|上移|向上|\b(?:up|upper)\b", label):
            fraction = 0.2
        elif re.search(r"偏下|下移|向下|\b(?:down|lower)\b", label):
            fraction = 0.8
        return left + width / 2, top + height * fraction
    return left + width * fraction, top + height / 2


def run_pointer_position_sequence(
    page,
    clip: Dict[str, int],
    cand: Dict[str, Any],
    out_dir: Path,
    *,
    strategy_id: str,
    contract: Optional[Dict[str, Any]],
    artifact_prefix: str,
) -> Dict[str, Any]:
    surface_bbox = cand.get("semantic_root_bbox") or cand.get("bbox") or [0, 0, 0, 0]
    x, y, width, height = [float(value) for value in surface_bbox]
    fractions = [(0.2, 0.25), (0.5, 0.25), (0.8, 0.25), (0.2, 0.75), (0.8, 0.75)]
    safe_prefix = _artifact_name(artifact_prefix, "pointer_field")
    page.mouse.move(4, 4)
    page.wait_for_timeout(220)
    ambient_png, ambient_state, ambient_gray = capture_state(page, clip)
    page.wait_for_timeout(260)
    baseline_png, baseline_state, baseline_gray = capture_state(page, clip)
    ambient_delta = frame_energy(ambient_gray, baseline_gray)
    eval_id = str(cand.get("eval_id") or "")
    tag_candidate(page, cand.get("bbox") or surface_bbox, eval_id)
    _install_event_delivery_audit(page)
    samples: List[Dict[str, Any]] = []
    sample_grays: List[Any] = []
    for index, (fx, fy) in enumerate(fractions, start=1):
        px = max(1, min(int(clip.get("width", 1280)) - 2, int(x + width * fx)))
        py = max(1, min(int(clip.get("height", 720)) - 2, int(y + height * fy)))
        page.mouse.move(px, py, steps=8)
        page.wait_for_timeout(180)
        mid_png, mid_state, mid_gray = capture_state(page, clip)
        page.wait_for_timeout(300)
        after_png, after_state, after_gray = capture_state(page, clip)
        mid_name = f"{safe_prefix}_{index}_mid.png"
        after_name = f"{safe_prefix}_{index}_after.png"
        (out_dir / mid_name).write_bytes(mid_png)
        (out_dir / after_name).write_bytes(after_png)
        delta = max(frame_energy(baseline_gray, mid_gray), frame_energy(baseline_gray, after_gray))
        samples.append(
            {
                "index": index,
                "fraction": [fx, fy],
                "coordinate": [px, py],
                "pixel_delta_from_baseline": round(delta, 5),
                "adjusted_delta": round(max(0.0, delta - ambient_delta), 5),
                "dom_text_changed": _dom_text_changed(baseline_state, after_state),
                "before_active_slide": baseline_state.get("activeSlide"),
                "after_active_slide": after_state.get("activeSlide"),
                "navigation_changed": _page_identity_changed(baseline_state, after_state),
                "visible_text": str(after_state.get("visibleText") or "")[:1800],
                "shots": {"mid": mid_name, "after": after_name},
            }
        )
        sample_grays.append(after_gray)
    repeat = samples[0]
    page.mouse.move(4, 4)
    page.wait_for_timeout(160)
    page.mouse.move(*repeat["coordinate"], steps=8)
    page.wait_for_timeout(420)
    repeat_png, repeat_state, repeat_gray = capture_state(page, clip)
    repeat_name = f"{safe_prefix}_repeat.png"
    (out_dir / repeat_name).write_bytes(repeat_png)
    repeat_delta = frame_energy(sample_grays[0], repeat_gray) if sample_grays else 1.0
    event_delivery = _read_event_delivery_audit(page, eval_id, "mousemove")
    page.evaluate("() => { const e=document.querySelector('[data-ep]'); if(e) e.removeAttribute('data-ep'); }")


    minimum_position_delta = max(0.00035, ambient_delta * 1.5)
    valid_samples = [
        row for row in samples
        if not row["navigation_changed"]
        and (row["adjusted_delta"] >= minimum_position_delta or row["dom_text_changed"])
    ]
    distinct_pairs = 0
    for left_index, left in enumerate(sample_grays):
        for right in sample_grays[left_index + 1:]:
            if frame_energy(left, right) >= 0.00035:
                distinct_pairs += 1
    accepted = bool(
        event_delivery.get("trusted_event_delivered")
        and len(valid_samples) >= 2
        and distinct_pairs >= 1
        and not any(row["navigation_changed"] for row in samples)
    )
    locator_binding = cand.get("locator_binding") or {}
    binding_confidence = (
        str((locator_binding.get("decision") or {}).get("confidence") or "low")
        if locator_binding.get("status") == "selected"
        else "high"
    )
    target = {
        "tag": cand.get("tag"),
        "role": cand.get("role"),
        "text": cand.get("text"),
        "name": cand.get("name"),
        "bbox": surface_bbox,
        "why": cand.get("why"),
        "listener_types": cand.get("listener_types") or [],
        "eval_id": eval_id,
        "hit_test": cand.get("hit_test"),
    }
    return {
        "strategy_id": strategy_id,
        "sampling_plan": {
            "coordinate_fractions": [list(value) for value in fractions],
            "repeat_fraction": list(fractions[0]),
            "no_input_baseline": True,
        },
        "target_resolution_trace": {
            "strategy_id": strategy_id,
            "contract_location": (contract or {}).get("location"),
            "target_objects": (contract or {}).get("target_objects", []),
            "trigger": (contract or {}).get("trigger"),
            "chosen_targets": [{"action": "mousemove", "target": target, "in_page_responded": accepted}],
            "confidence": binding_confidence,
            "resolution_status": "verified_response" if accepted else "action_delivered_response_ambiguous",
            "ranking_policy": "Bounded pointer surface selection followed by a fixed five-position grid and one repeated coordinate.",
        },
        "per_declared_target_outcomes": [
            {
                "target": str(value),
                "located": True,
                "action": "mousemove",
                "action_delivery_verified": bool(event_delivery.get("trusted_event_delivered")),
                "target_binding_confidence": binding_confidence,
                "accepted_response": accepted,
                "runtime_valid": True,
                "target_snapshot": target,
            }
            for value in (contract or {}).get("trigger_targets", []) or [(contract or {}).get("location") or "scene"]
        ],
        "episodes": [
            {
                "name": safe_prefix,
                "strategy_id": strategy_id,
                "action": "mousemove",
                "target": target,
                "responded": bool(valid_samples),
                "runtime_valid": True,
                "accepted_response": accepted,
                "action_delivery_verified": bool(event_delivery.get("trusted_event_delivered")),
                "physical_pointer_action": bool(event_delivery.get("trusted_event_delivered")),
                "event_delivery": event_delivery,
                "change_kind": "in_page" if accepted else "none",
                "in_page_responded": accepted,
                "position_samples": samples,
                "repeatability": {
                    "coordinate": repeat["coordinate"],
                    "pixel_delta_from_first_visit": round(repeat_delta, 5),
                    "dom_text_changed_from_baseline": _dom_text_changed(baseline_state, repeat_state),
                    "shot": repeat_name,
                },
                "evidence": {
                    "ambient_baseline_delta": round(ambient_delta, 5),
                    "minimum_position_delta": round(minimum_position_delta, 5),
                    "valid_position_count": len(valid_samples),
                    "distinct_position_pair_count": distinct_pairs,
                },
            }
        ],
        "pointer_position_evidence": {
            "samples": samples,
            "repeat_shot": repeat_name,
            "accepted": accepted,
            "event_delivery": event_delivery,
        },
    }


_TEXT_INPUT_SUBMIT_LABEL = re.compile(
    r"(?:提交|查询|搜索|测算|计算|确认|应用|运行|开始|submit|search|calculate|apply|confirm|run|go)",
    re.IGNORECASE,
)


def _is_actionable_text_input_submit(candidate: Dict[str, Any]) -> bool:
    tag = str(candidate.get("tag") or "").lower()
    role = str(candidate.get("role") or "").lower()
    input_type = str(candidate.get("input_type") or "").lower()
    listeners = set(candidate.get("listener_types") or ())
    return bool(
        tag in {"button", "a"}
        or tag == "input" and input_type in {"submit", "button"}
        or role == "button"
        or "click" in listeners
        or candidate.get("why") == "onclick-handler"
    )


def _text_input_submit_candidate(page, input_candidate: Dict[str, Any]) -> Optional[Dict[str, Any]]:

    candidates, _signals = discover(page)
    input_bbox = input_candidate.get("bbox") or [0, 0, 0, 0]
    input_x = float(input_bbox[0]) + float(input_bbox[2]) / 2.0
    input_y = float(input_bbox[1]) + float(input_bbox[3]) / 2.0
    ranked: List[Tuple[int, float, Dict[str, Any]]] = []
    for candidate in candidates:
        if (
            candidate.get("type") != "click"
            or _is_nav_like(candidate)
            or not _is_actionable_text_input_submit(candidate)
        ):
            continue
        own_label = f"{candidate.get('text', '')} {candidate.get('name', '')}".strip()
        if not _TEXT_INPUT_SUBMIT_LABEL.search(own_label):
            continue
        bbox = candidate.get("bbox") or [0, 0, 0, 0]
        if len(bbox) != 4:
            continue
        center_x = float(bbox[0]) + float(bbox[2]) / 2.0
        center_y = float(bbox[1]) + float(bbox[3]) / 2.0
        distance = ((center_x - input_x) ** 2 + (center_y - input_y) ** 2) ** 0.5
        explicit_submit = bool(re.search(r"提交|submit", own_label, re.IGNORECASE))
        ranked.append((0 if explicit_submit else 1, distance, candidate))
    if not ranked:
        return None
    ranked.sort(key=lambda row: (row[0], row[1], _candidate_area(row[2])))
    best = ranked[0]
    if len(ranked) > 1 and ranked[1][0] == best[0] and abs(ranked[1][1] - best[1]) < 24:
        return None
    return best[2]


def _text_input_declared_initial_facts(contract: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    policy = str((contract or {}).get("initial_state_policy") or "").strip()
    return {
        "policy": policy,
        "declares_empty_input": bool(re.search(r"空输入|输入框为空|empty\s+input", policy, re.I)),
        "declares_waiting_response": bool(
            re.search(r"等待|待查询|待输入|未查询|未测算|wait(?:ing)?", policy, re.I)
        ),
    }


def _capture_text_input_response_signature(
    page,
    response_targets: List[str],
    *,
    excluded_eval_ids: List[str],
) -> Dict[str, Any]:
    bindings = page.evaluate(
        r"""({targets,excludedIds}) => {
          const active=document.querySelector('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]')
            || [...document.querySelectorAll('.slide,section,[data-slide]')].find(el=>{
              const s=getComputedStyle(el),r=el.getBoundingClientRect();
              return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>.02&&r.width>10&&r.height>10;
            }) || document.body;
          const norm=value=>String(value||'').normalize('NFKC').toLowerCase()
            .replace(/\s+/g,' ').trim()
            .replace(/([\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])/g,'$1');
          const visible=el=>{const s=getComputedStyle(el),r=el.getBoundingClientRect();return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>.02&&r.width>3&&r.height>3&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth;};
          const text=el=>(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim();
          const rect=el=>{const r=el.getBoundingClientRect();return [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)];};
          const excluded=new Set(excludedIds.filter(Boolean));
          const isExcluded=el=>{for(let node=el;node&&node!==active.parentElement;node=node.parentElement){if(excluded.has(node.getAttribute&&node.getAttribute('data-eval-candidate')||''))return true;}return false;};
          const all=[...active.querySelectorAll('*')].filter(el=>visible(el)&&!isExcluded(el)&&text(el));
          const pageArea=Math.max(1,active.getBoundingClientRect().width*active.getBoundingClientRect().height);
          const rootFor=match=>{
            let root=match;
            for(let depth=0;depth<4;depth++){
              const parent=root.parentElement;
              if(!parent||parent===active||parent===document.body||isExcluded(parent)||!visible(parent))break;
              const r=parent.getBoundingClientRect(),tx=text(parent);
              if(r.width*r.height>pageArea*.58||tx.length>1600)break;
              root=parent;
              if(tx.length>text(match).length+8&&root.children.length>=2)break;
            }
            return root;
          };
          const rows=[]; const used=new Set();
          for(const target of targets){
            const wanted=norm(target);
            const matches=all.filter(el=>{const own=norm(text(el));return wanted&&(own===wanted||own.includes(wanted));})
              .sort((a,b)=>{
                const an=norm(text(a)),bn=norm(text(b));
                const ar=a.getBoundingClientRect(),br=b.getBoundingClientRect();
                return (an===wanted?0:1)-(bn===wanted?0:1)||a.children.length-b.children.length||ar.width*ar.height-br.width*br.height;
              });
            if(!matches.length){rows.push({declared_target:target,located:false,binding_mode:'declared_target'});continue;}
            const root=rootFor(matches[0]);
            const key=`${Math.round(root.getBoundingClientRect().x)}|${Math.round(root.getBoundingClientRect().y)}|${text(root)}`;
            used.add(root);
            rows.push({declared_target:target,located:true,binding_mode:'declared_target',tag:root.tagName.toLowerCase(),role:root.getAttribute('role')||'',name:`${root.id||''} ${typeof root.className==='string'?root.className:''}`.trim().slice(0,180),text:text(root).slice(0,1800),bbox:rect(root),dedupe_key:key});
          }
          if(!rows.some(row=>row.located)){
            const fallback=[...active.querySelectorAll('[aria-live],[role=status],[role=alert],[id*=result i],[class*=result i],[id*=output i],[class*=output i]')]
              .filter(el=>visible(el)&&!isExcluded(el)&&text(el))
              .sort((a,b)=>{const ar=a.getBoundingClientRect(),br=b.getBoundingClientRect();return ar.width*ar.height-br.width*br.height;});
            for(const el of fallback.slice(0,4)){
              if(used.has(el))continue;
              used.add(el);
              rows.push({declared_target:null,located:true,binding_mode:'objective_response_region',tag:el.tagName.toLowerCase(),role:el.getAttribute('role')||'',name:`${el.id||''} ${typeof el.className==='string'?el.className:''}`.trim().slice(0,180),text:text(el).slice(0,1800),bbox:rect(el)});
            }
          }
          return rows.map(({dedupe_key,...row})=>row);
        }""",
        {"targets": response_targets, "excludedIds": excluded_eval_ids},
    )
    located = [row for row in bindings if row.get("located")]
    payload = [
        {
            "declared_target": row.get("declared_target"),
            "binding_mode": row.get("binding_mode"),
            "text": _normalize_target_text(str(row.get("text") or "")),
        }
        for row in located
    ]
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest() if payload else ""
    return {
        "sha256": digest,
        "located_binding_count": len(located),
        "declared_target_count": len(response_targets),
        "bindings": bindings,
    }


_TEXT_INPUT_WAITING_RESPONSE_RE = re.compile(
    r"(?:等待|待查询|待输入|待提交|未查询|未测算|未计算|请输入|尚未|waiting|not\s+yet|enter\s+.+(?:to|and))",
    re.IGNORECASE,
)


def _text_input_initial_state_assessment(
    declared: Dict[str, Any],
    *,
    input_value: str,
    response_signature: Dict[str, Any],
) -> Dict[str, Any]:
    response_texts = [
        str(row.get("text") or "")
        for row in response_signature.get("bindings", [])
        if row.get("located")
    ]
    observed_waiting_response = bool(
        response_texts
        and any(_TEXT_INPUT_WAITING_RESPONSE_RE.search(text) for text in response_texts)
    )
    checks: Dict[str, Dict[str, bool]] = {}
    if declared.get("declares_empty_input"):
        checks["empty_input"] = {
            "declared": True,
            "observed": input_value == "",
            "satisfied": input_value == "",
        }
    if declared.get("declares_waiting_response"):
        checks["waiting_response"] = {
            "declared": True,
            "observed": observed_waiting_response,
            "satisfied": observed_waiting_response,
        }
    return {
        "checks": checks,
        "initial_state_satisfied": (
            all(row["satisfied"] for row in checks.values()) if checks else None
        ),
        "observed_waiting_response": observed_waiting_response,
        "bound_response_texts": response_texts,
    }


def _wait_for_text_input_response_settle(
    page,
    response_targets: List[str],
    *,
    excluded_eval_ids: List[str],
    baseline_signature: Dict[str, Any],
    contract: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    plan = (contract or {}).get("sampling_plan") or {}

    def setting(name: str, default: int, minimum: int, maximum: int) -> int:
        raw = (contract or {}).get(name, plan.get(name, default))
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = default
        return max(minimum, min(maximum, value))

    poll_ms = setting("response_settle_poll_ms", 120, 40, 500)
    min_observation_ms = setting("response_settle_min_observation_ms", 1200, 200, 4000)
    quiet_ms = setting("response_settle_quiet_ms", 360, 120, 1600)
    timeout_ms = setting("response_settle_timeout_ms", 2200, 500, 6000)
    timeout_ms = max(timeout_ms, min_observation_ms + quiet_ms)
    start = time.monotonic()
    last_signature = baseline_signature
    last_sha = str(baseline_signature.get("sha256") or "")
    last_change_ms = 0
    observations = [
        {
            "elapsed_ms": 0,
            "sha256": last_sha,
            "located_binding_count": baseline_signature.get("located_binding_count", 0),
        }
    ]
    settled = False
    elapsed_ms = 0
    while elapsed_ms < timeout_ms:
        page.wait_for_timeout(min(poll_ms, timeout_ms - elapsed_ms))
        elapsed_ms = int(round((time.monotonic() - start) * 1000))
        signature = _capture_text_input_response_signature(
            page,
            response_targets,
            excluded_eval_ids=excluded_eval_ids,
        )
        sha = str(signature.get("sha256") or "")
        if sha != last_sha:
            last_sha = sha
            last_change_ms = elapsed_ms
            observations.append(
                {
                    "elapsed_ms": elapsed_ms,
                    "sha256": sha,
                    "located_binding_count": signature.get("located_binding_count", 0),
                }
            )
        last_signature = signature
        if elapsed_ms >= min_observation_ms and elapsed_ms - last_change_ms >= quiet_ms:
            settled = True
            break
    if observations[-1]["elapsed_ms"] != elapsed_ms:
        observations.append(
            {
                "elapsed_ms": elapsed_ms,
                "sha256": last_sha,
                "located_binding_count": last_signature.get("located_binding_count", 0),
            }
        )
    return {
        "settled": settled,
        "timed_out": not settled,
        "elapsed_ms": elapsed_ms,
        "stable_for_ms": max(0, elapsed_ms - last_change_ms),
        "poll_ms": poll_ms,
        "min_observation_ms": min_observation_ms,
        "quiet_ms": quiet_ms,
        "timeout_ms": timeout_ms,
        "signature_observations": observations,
        "final_observed_response_signature": last_signature,
        "settled_response_signature": last_signature if settled else None,
    }


def _candidate_control_state(page, candidate: Dict[str, Any]) -> Dict[str, Any]:
    eval_id = str(candidate.get("eval_id") or "")
    return page.evaluate(
        r"""evalId => {
          const matches=[...document.querySelectorAll('[data-eval-candidate]')]
            .filter(el=>el.getAttribute('data-eval-candidate')===evalId);
          if(matches.length!==1)return {located:false,eval_id:evalId};
          const anchor=matches[0];
          let control=anchor.closest('input,button,a,[role=button],[role=tab],[role=switch],[role=checkbox],[aria-selected],[aria-pressed],[aria-checked],label')||anchor;
          let container=null;
          if(control.tagName&&control.tagName.toLowerCase()==='label'){
            const labelledControl=control.querySelector('input,button,[role=switch],[role=checkbox]');
            if(labelledControl){container=control;control=labelledControl;}
          }
          const boundary=node=>node.matches('.slide,section[data-slide],[data-slide],#deck,body,html');
          const explicitContainer=node=>node.matches(
            'label,[role=button],[role=tab],[role=switch],[role=checkbox],[role=radio],[role=option],'+
            '[aria-selected],[aria-pressed],[aria-checked],[data-active],[data-state],'+
            '.tab,.toggle,.switch,.checkbox,.radio,[class~=control],[class$="-control"],[class*="-control-"]'
          );
          if(!container){
            let node=control.parentElement,depth=0;
            while(node&&node.nodeType===1&&depth<4&&!boundary(node)){
              if(explicitContainer(node)){container=node;break;}
              node=node.parentElement;depth++;
            }
          }
          const activeClass=cls=>{const parts=String(cls||'').toLowerCase().split(/[\s_-]+/).filter(Boolean),active=new Set(['active','selected','current','on','act']),negated=new Set(['in','non','not']);return parts.some((part,index)=>active.has(part)&&(index===0||!negated.has(parts[index-1])));};
          const snapshot=node=>{
            if(!node)return null;
            const cls=typeof node.className==='string'?node.className:'';
            const ariaChecked=node.getAttribute('aria-checked');
            const ariaPressed=node.getAttribute('aria-pressed');
            const ariaSelected=node.getAttribute('aria-selected');
            const dataActive=node.getAttribute('data-active');
            return {
              tag:(node.tagName||'').toLowerCase(),id:node.id||'',role:node.getAttribute('role')||'',
              input_type:(node.getAttribute('type')||'').toLowerCase(),
              checked:'checked' in node?!!node.checked:null,
              value:'value' in node?String(node.value):null,
              aria_checked:ariaChecked,aria_pressed:ariaPressed,aria_selected:ariaSelected,
              data_active:dataActive,class_name:cls,
              active_like:ariaChecked==='true'||ariaPressed==='true'||ariaSelected==='true'||dataActive==='true'||activeClass(cls)
            };
          };
          const controlState=snapshot(control);
          const containerState=snapshot(container);
          const r=anchor.getBoundingClientRect();
          return {
            located:true,eval_id:evalId,anchor_tag:anchor.tagName.toLowerCase(),
            control_tag:controlState.tag,control_id:controlState.id,
            role:controlState.role,input_type:controlState.input_type,
            checked:controlState.checked,value:controlState.value,
            aria_checked:controlState.aria_checked,aria_pressed:controlState.aria_pressed,
            aria_selected:controlState.aria_selected,data_active:controlState.data_active,
            active_like:controlState.active_like||!!(containerState&&containerState.active_like),
            class_name:controlState.class_name,
            state_source:containerState?'control_and_minimal_container':'control',
            control_state:controlState,minimal_control_container:containerState,
            bbox:[Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)]
          };
        }""",
        eval_id,
    )


def _declared_control_combination(
    page,
    candidates: List[Dict[str, Any]],
    declared_targets: List[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for target in declared_targets:
        matches = _declared_target_candidates(candidates, target, action="click")
        candidate = matches[0] if matches else None
        state = _candidate_control_state(page, candidate) if candidate else {"located": False}
        rows.append(
            {
                "target": target,
                "candidate": (
                    {
                        "tag": candidate.get("tag"),
                        "text": candidate.get("text"),
                        "name": candidate.get("name"),
                        "eval_id": candidate.get("eval_id"),
                        "bbox": candidate.get("bbox"),
                    }
                    if candidate
                    else None
                ),
                "state": state,
            }
        )
    return rows


def _control_state_fingerprint(row: Dict[str, Any]) -> Optional[Tuple[Any, ...]]:
    state = row.get("state") or {}
    if not state.get("located"):
        return None

    def node_fingerprint(node: Optional[Dict[str, Any]]) -> Optional[Tuple[Any, ...]]:
        if not node:
            return None
        return tuple(
            node.get(key)
            for key in (
                "tag",
                "id",
                "role",
                "input_type",
                "checked",
                "value",
                "aria_checked",
                "aria_pressed",
                "aria_selected",
                "data_active",
                "class_name",
            )
        )

    control_state = state.get("control_state") or {
        "tag": state.get("control_tag"),
        "id": state.get("control_id"),
        "role": state.get("role"),
        "input_type": state.get("input_type"),
        "checked": state.get("checked"),
        "value": state.get("value"),
        "aria_checked": state.get("aria_checked"),
        "aria_pressed": state.get("aria_pressed"),
        "aria_selected": state.get("aria_selected"),
        "data_active": state.get("data_active"),
        "class_name": state.get("class_name"),
    }
    return (
        node_fingerprint(control_state),
        node_fingerprint(state.get("minimal_control_container")),
    )


def _control_state_active(row: Dict[str, Any]) -> bool:
    state = row.get("state") or {}
    return bool(state.get("located") and state.get("active_like"))


def _restore_declared_control_combination(
    page,
    declared_targets: List[str],
    initial_combination: List[Dict[str, Any]],
) -> Dict[str, Any]:
    initial_by_target = {str(row.get("target") or ""): row for row in initial_combination}
    actions: List[Dict[str, Any]] = []
    before_candidates, _ = discover(page)
    before_combination = _declared_control_combination(page, before_candidates, declared_targets)
    for _pass_index in range(2):
        current_candidates, _ = discover(page)
        current = _declared_control_combination(page, current_candidates, declared_targets)
        current_by_target = {str(row.get("target") or ""): row for row in current}
        mismatched = [
            target
            for target in declared_targets
            if _control_state_fingerprint(initial_by_target.get(target, {})) is not None
            and _control_state_fingerprint(initial_by_target.get(target, {}))
            != _control_state_fingerprint(current_by_target.get(target, {}))
        ]
        if not mismatched:
            break
        ordered_targets = sorted(
            mismatched,
            key=lambda target: not _control_state_active(initial_by_target.get(target, {})),
        )
        for target in ordered_targets:
            live_candidates, _ = discover(page)
            live_combination = _declared_control_combination(page, live_candidates, declared_targets)
            live_by_target = {str(row.get("target") or ""): row for row in live_combination}
            if (
                _control_state_fingerprint(initial_by_target.get(target, {}))
                == _control_state_fingerprint(live_by_target.get(target, {}))
            ):
                continue
            options = _declared_target_candidates(live_candidates, target, action="click")
            candidate = options[0] if options else None
            if not candidate:
                actions.append({"target": target, "clicked": False, "error": "target_not_located"})
                continue
            bbox = candidate.get("bbox") or [0, 0, 0, 0]
            eval_id = str(candidate.get("eval_id") or "")
            before_state = page.evaluate(READ_JS)
            _install_event_delivery_audit(page)
            error = ""
            try:
                page.mouse.click(
                    float(bbox[0]) + float(bbox[2]) / 2.0,
                    float(bbox[1]) + float(bbox[3]) / 2.0,
                )
                page.wait_for_timeout(420)
            except Exception as exc:
                error = str(exc)[:220]
            delivery = _read_event_delivery_audit(page, eval_id, "click")
            after_state = page.evaluate(READ_JS)
            actions.append(
                {
                    "target": target,
                    "clicked": not bool(error),
                    "trusted_event_delivered": bool(delivery.get("trusted_event_delivered")),
                    "navigation_changed": _page_identity_changed(before_state, after_state),
                    "error": error,
                }
            )
    after_candidates, _ = discover(page)
    after_combination = _declared_control_combination(page, after_candidates, declared_targets)
    after_by_target = {str(row.get("target") or ""): row for row in after_combination}
    comparisons = [
        {
            "target": target,
            "comparable": _control_state_fingerprint(initial_by_target.get(target, {})) is not None
            and _control_state_fingerprint(after_by_target.get(target, {})) is not None,
            "matches": _control_state_fingerprint(initial_by_target.get(target, {}))
            == _control_state_fingerprint(after_by_target.get(target, {})),
        }
        for target in declared_targets
    ]
    return {
        "before_reset_combination": before_combination,
        "after_reset_combination": after_combination,
        "restoration_actions": actions,
        "control_state_comparisons": comparisons,
        "full_initial_combination_restored": bool(
            comparisons and all(row["comparable"] and row["matches"] for row in comparisons)
        ),
    }


def run_text_input_sequence(
    page,
    clip: Dict[str, int],
    cand: Dict[str, Any],
    out_dir: Path,
    *,
    strategy_id: str,
    contract: Optional[Dict[str, Any]],
    artifact_prefix: str,
) -> Dict[str, Any]:
    values = [
        str(value)
        for value in (
            (contract or {}).get("input_values")
            or ((contract or {}).get("sampling_plan") or {}).get("values")
            or []
        )
        if str(value)
    ]
    safe_prefix = _artifact_name(artifact_prefix, "text_input")
    bbox = cand.get("bbox") or [0, 0, 0, 0]
    eval_id = str(cand.get("eval_id") or "")
    tagged = tag_candidate(page, bbox, eval_id)
    submit_candidate = _text_input_submit_candidate(page, cand) if tagged else None
    submit_eval_id = str((submit_candidate or {}).get("eval_id") or "")
    response_targets = [
        str(value).strip()
        for value in (contract or {}).get("response_targets", [])
        if str(value).strip()
    ]
    initial_png, initial_state, _initial_gray = capture_state(page, clip)
    initial_name = f"{safe_prefix}_initial.png"
    (out_dir / initial_name).write_bytes(initial_png)
    initial_input_value = page.evaluate(
        "() => { const el=document.querySelector('[data-ep]'); return el && 'value' in el ? String(el.value) : ''; }"
    ) if tagged else ""
    initial_response_signature = _capture_text_input_response_signature(
        page,
        response_targets,
        excluded_eval_ids=[eval_id, submit_eval_id],
    )
    declared_initial_facts = _text_input_declared_initial_facts(contract)
    initial_state_assessment = _text_input_initial_state_assessment(
        declared_initial_facts,
        input_value=initial_input_value,
        response_signature=initial_response_signature,
    )
    samples: List[Dict[str, Any]] = []
    for index, value in enumerate(values, start=1):
        if not tagged:
            break
        try:
            page.locator('[data-ep="1"]').fill("")
        except Exception:
            pass
        page.wait_for_timeout(120)
        before_png, before_state, before_gray = capture_state(page, clip)
        before_response_signature = _capture_text_input_response_signature(
            page,
            response_targets,
            excluded_eval_ids=[eval_id, submit_eval_id],
        )
        _install_event_delivery_audit(page)
        error = ""
        submission_method = "enter"
        submission_attempts: List[Dict[str, Any]] = []
        try:
            page.locator('[data-ep="1"]').fill(value)
        except Exception as exc:
            error = str(exc)[:220]
        if not error and submit_candidate is not None:
            submit_bbox = submit_candidate.get("bbox") or [0, 0, 0, 0]
            submission_method = "declared_or_nearby_submit_control"
            click_error = ""
            try:
                page.mouse.click(
                    float(submit_bbox[0]) + float(submit_bbox[2]) / 2.0,
                    float(submit_bbox[1]) + float(submit_bbox[3]) / 2.0,
                )
            except Exception as exc:
                click_error = str(exc)[:220]
            try:
                click_delivery = _read_event_delivery_audit(
                    page,
                    submit_eval_id,
                    "click",
                    finalize=False,
                )
            except Exception as exc:
                click_delivery = {
                    "trusted_event_delivered": False,
                    "audit_error": str(exc)[:220],
                }
            submission_attempts.append(
                {
                    "method": "declared_or_nearby_submit_control",
                    "event_delivery": click_delivery,
                    "action_error": click_error,
                }
            )
            fallback_reason = ""
            if not click_delivery.get("trusted_event_delivered") and not click_delivery.get("audit_error"):
                fallback_reason = (
                    "submit_click_error" if click_error else "submit_click_not_delivered"
                )
            if fallback_reason:
                try:
                    page.locator('[data-ep="1"]').press("Enter")
                    submission_method = "submit_control_then_enter_fallback"
                    submission_attempts.append(
                        {
                            "method": "enter",
                            "reason": fallback_reason,
                            **({"prior_error": click_error} if click_error else {}),
                        }
                    )
                except Exception as fallback_exc:
                    error = f"enter fallback: {str(fallback_exc)[:180]}"
        elif not error:
            try:
                page.locator('[data-ep="1"]').press("Enter")
                submission_attempts.append({"method": "enter", "reason": "no_actionable_submit_control"})
            except Exception as exc:
                error = str(exc)[:220]
        response_settle = _wait_for_text_input_response_settle(
            page,
            response_targets,
            excluded_eval_ids=[eval_id, submit_eval_id],
            baseline_signature=before_response_signature,
            contract=contract,
        )
        after_png, after_state, after_gray = capture_state(page, clip)
        after_response_signature = response_settle["final_observed_response_signature"]
        event_delivery = _read_event_delivery_audit(
            page,
            eval_id,
            "text-input",
            finalize=submit_candidate is None,
        )
        submit_event_delivery = (
            _read_event_delivery_audit(page, submit_eval_id, "click")
            if submit_candidate is not None
            else None
        )
        enter_delivered = any(
            row.get("trusted") and row.get("type") == "keydown"
            for row in event_delivery.get("matching_events", [])
        )
        trusted_submission_event_delivered = bool(
            (submit_event_delivery or {}).get("trusted_event_delivered")
            or enter_delivered
        )
        actual_value = page.evaluate(
            "() => { const el=document.querySelector('[data-ep]'); return el && 'value' in el ? String(el.value) : ''; }"
        )
        before_name = f"{safe_prefix}_{index}_before.png"
        after_name = f"{safe_prefix}_{index}_after.png"
        (out_dir / before_name).write_bytes(before_png)
        (out_dir / after_name).write_bytes(after_png)
        navigation_changed = _page_identity_changed(before_state, after_state)
        pixel_delta = frame_energy(before_gray, after_gray)
        response_pixel_delta = _frame_energy_outside_roi(before_gray, after_gray, bbox, clip)
        response_signature_changed = bool(
            after_response_signature.get("sha256")
            and after_response_signature.get("sha256") != before_response_signature.get("sha256")
        )
        submission_attempt = {
            "attempt_id": f"sample-{index}",
            "primary_method": (
                "declared_or_nearby_submit_control" if submit_candidate is not None else "enter"
            ),
            "fallback_used": submission_method == "submit_control_then_enter_fallback",
            "steps": submission_attempts,
            "response_signature_changed": response_signature_changed,
            "response_settled": response_settle["settled"],
        }
        samples.append(
            {
                "sample_index": index,
                "declared_value": value,
                "actual_value": actual_value,
                "value_accepted": actual_value == value,
                "trusted_input_event_delivered": bool(event_delivery.get("trusted_event_delivered")),
                "trusted_submission_event_delivered": trusted_submission_event_delivered,
                "submission_method": submission_method,
                "submission_attempts": submission_attempts,
                "submission_attempt": submission_attempt,
                "submit_candidate": (
                    {
                        "tag": submit_candidate.get("tag"),
                        "input_type": submit_candidate.get("input_type"),
                        "text": submit_candidate.get("text"),
                        "name": submit_candidate.get("name"),
                        "role": submit_candidate.get("role"),
                        "listener_types": submit_candidate.get("listener_types") or [],
                        "eval_id": submit_candidate.get("eval_id"),
                        "bbox": submit_candidate.get("bbox"),
                    }
                    if submit_candidate is not None
                    else None
                ),
                "event_delivery": event_delivery,
                "submit_event_delivery": submit_event_delivery,
                "navigation_changed": navigation_changed,
                "runtime_valid": not error and int(after_state.get("errs") or 0) <= int(before_state.get("errs") or 0),
                "dom_text_changed": _dom_text_changed(before_state, after_state),
                "response_signature_changed": response_signature_changed,
                "before_response_signature": before_response_signature,
                "response_signature": after_response_signature,
                "settled_response_signature": response_settle["settled_response_signature"],
                "response_settle": {
                    key: value
                    for key, value in response_settle.items()
                    if key not in {"final_observed_response_signature", "settled_response_signature"}
                },
                "pixel_delta": round(pixel_delta, 5),
                "response_pixel_delta": round(response_pixel_delta, 5),
                "before_visible_text": str(before_state.get("visibleText") or "")[:1800],
                "after_visible_text": str(after_state.get("visibleText") or "")[:1800],
                "error": error,
                "shots": {"before": before_name, "after": after_name},
            }
        )
    page.evaluate("() => { const e=document.querySelector('[data-ep]'); if(e) e.removeAttribute('data-ep'); }")
    action_delivery_verified = bool(
        samples
        and all(
            row["value_accepted"]
            and row["trusted_input_event_delivered"]
            and row["trusted_submission_event_delivered"]
            for row in samples
        )
    )
    physical_success = bool(
        action_delivery_verified
        and all(row["runtime_valid"] and not row["navigation_changed"] for row in samples)
    )
    signatures_by_value: Dict[str, List[Dict[str, Any]]] = {}
    for row in samples:
        signatures_by_value.setdefault(str(row["declared_value"]), []).append(row)
    first_rows = [rows[0] for rows in signatures_by_value.values()]
    distinct_value_binding_comparisons = [
        {
            "left_value": left["declared_value"],
            "right_value": right["declared_value"],
            "comparable": bool(
                left["response_signature"].get("located_binding_count")
                and right["response_signature"].get("located_binding_count")
            ),
            "signatures_differ": left["response_signature"].get("sha256") != right["response_signature"].get("sha256"),
        }
        for left_index, left in enumerate(first_rows)
        for right in first_rows[left_index + 1:]
    ]
    repeat_binding_comparisons = [
        {
            "declared_value": value,
            "first_sample_index": rows[0]["sample_index"],
            "last_sample_index": rows[-1]["sample_index"],
            "first_signature": rows[0]["response_signature"].get("sha256"),
            "last_signature": rows[-1]["response_signature"].get("sha256"),
            "comparable": bool(
                rows[0]["response_signature"].get("located_binding_count")
                and rows[-1]["response_signature"].get("located_binding_count")
            ),
            "matches": rows[0]["response_signature"].get("sha256") == rows[-1]["response_signature"].get("sha256"),
        }
        for value, rows in signatures_by_value.items()
        if len(rows) >= 2
    ]
    all_samples_bound = bool(
        samples
        and all(row["response_signature"].get("located_binding_count") for row in samples)
    )
    distinct_value_responses_differ = bool(
        distinct_value_binding_comparisons
        and all(row["comparable"] and row["signatures_differ"] for row in distinct_value_binding_comparisons)
    )
    if len(first_rows) == 1:
        distinct_value_responses_differ = bool(
            samples and all(row["response_signature_changed"] for row in samples)
        )
    repeated_value_responses_match = bool(
        all(row["comparable"] and row["matches"] for row in repeat_binding_comparisons)
    )
    result_change_observed = bool(
        all_samples_bound
        and distinct_value_responses_differ
        and repeated_value_responses_match
    )
    target = {
        "tag": cand.get("tag"),
        "role": cand.get("role"),
        "text": cand.get("text"),
        "name": cand.get("name"),
        "bbox": bbox,
        "why": cand.get("why"),
        "listener_types": cand.get("listener_types") or [],
        "eval_id": eval_id,
        "hit_test": cand.get("hit_test"),
    }
    accepted = bool(physical_success and result_change_observed)
    return {
        "strategy_id": strategy_id,
        "sampling_plan": (contract or {}).get("sampling_plan", {}),
        "target_resolution_trace": {
            "strategy_id": strategy_id,
            "contract_location": (contract or {}).get("location"),
            "target_objects": (contract or {}).get("target_objects", []),
            "trigger": (contract or {}).get("trigger"),
            "chosen_targets": [{"action": "text-input", "target": target, "in_page_responded": accepted}],
            "confidence": "high" if tagged else "low",
            "resolution_status": "resolved_input" if tagged else "unresolved",
            "ranking_policy": "Resolve a native/custom textbox, fill only declared samples, submit with Playwright, and audit trusted input events.",
        },
        "per_declared_target_outcomes": [
            {
                "target": str(value),
                "located": True,
                "action": "text-input",
                "action_delivery_verified": action_delivery_verified,
                "accepted_response": accepted,
                "runtime_valid": all(row["runtime_valid"] for row in samples),
                "target_snapshot": target,
            }
            for value in (contract or {}).get("trigger_targets", []) or ["input"]
        ],
        "episodes": [
            {
                "name": safe_prefix,
                "strategy_id": strategy_id,
                "action": "text-input",
                "target": target,
                "responded": result_change_observed,
                "runtime_valid": all(row["runtime_valid"] for row in samples),
                "accepted_response": accepted,
                "action_delivery_verified": action_delivery_verified,
                "change_kind": "in_page" if accepted else "none",
                "in_page_responded": accepted,
                "input_samples": samples,
            }
        ],
        "text_input_evidence": {
            "samples": samples,
            "declared_initial_state": declared_initial_facts,
            "initial_state_satisfied": initial_state_assessment["initial_state_satisfied"],
            "initial_state_checks": initial_state_assessment["checks"],
            "observed_initial_state": {
                "input_value": initial_input_value,
                "input_empty": initial_input_value == "",
                "waiting_response": initial_state_assessment["observed_waiting_response"],
                "bound_response_texts": initial_state_assessment["bound_response_texts"],
                "visible_text": str(initial_state.get("visibleText") or "")[:1800],
                "response_signature": initial_response_signature,
                "shot": initial_name,
            },
            "distinct_value_binding_comparisons": distinct_value_binding_comparisons,
            "repeat_binding_comparisons": repeat_binding_comparisons,
            "all_samples_have_bound_response": all_samples_bound,
            "distinct_value_responses_differ": distinct_value_responses_differ,
            "repeated_value_responses_match": repeated_value_responses_match,
            "physical_input_success": physical_success,
            "action_delivery_verified": action_delivery_verified,
            "result_change_observed": result_change_observed,
        },
    }


def run_slider_sequence(
    page,
    clip: Dict[str, int],
    cand: Dict[str, Any],
    out_dir: Path,
    *,
    strategy_id: str,
    contract: Optional[Dict[str, Any]],
    artifact_prefix: str,
    timeline_origin_s: Optional[float] = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    checkpoint_prepare_run: Any = None,
) -> Dict[str, Any]:

    bbox = cand.get("bbox") or [0, 0, 0, 0]
    specs = _checkpoint_specs(contract)
    operation_plan = (contract or {}).get("operation_plan") or {}
    exact_operations = [
        dict(row)
        for row in operation_plan.get("operations") or []
        if isinstance(row, Mapping)
    ]
    if exact_operations and len(exact_operations) != len(specs):
        raise ValueError(
            "slider operation plan must contain exactly one operation per checkpoint"
        )
    ambient_png, ambient_s, ambient_g = capture_state(page, clip)
    page.wait_for_timeout(250)
    baseline_png, baseline_s, baseline_g = capture_state(page, clip)
    ambient_delta = frame_energy(ambient_g, baseline_g)
    local_ambient_delta = _local_frame_energy(ambient_g, baseline_g, bbox, clip)
    episodes: List[Dict[str, Any]] = []
    outcomes: List[Dict[str, Any]] = []
    labels = [str(spec.get("label") or "") for spec in specs]
    previous_fraction = 0.5
    listener_types = set(cand.get("listener_types") or ())
    drag_capable = bool(
        cand.get("why") == "semantic-slider"
        or str(cand.get("tag") or "") == "input"
        or {"pointerdown", "mousedown", "touchstart"} & listener_types
        or str(cand.get("cursor") or "") in {"grab", "grabbing", "ew-resize", "col-resize"}
    )
    page.evaluate("() => document.querySelectorAll('[data-ep]').forEach(el => el.removeAttribute('data-ep'))")

    timeline_origin_s = timeline_origin_s or time.monotonic()

    def mark_progress(phase: str, checkpoint_index: int, checkpoint: str, **details: Any) -> None:
        if progress_callback is None:
            return
        progress_callback(
            {
                "strategy_id": strategy_id,
                "contract_group": str((contract or {}).get("contract_group") or ""),
                "checkpoint_index": checkpoint_index,
                "checkpoint": checkpoint,
                "phase": phase,
                "t_rel_s": round(max(0.0, time.monotonic() - timeline_origin_s), 3),
                **details,
            }
        )

    def timeline_event(
        phase: str,
        *,
        state: Optional[Dict[str, Any]] = None,
        control: Optional[Dict[str, Any]] = None,
        checkpoint: Optional[str] = None,
        note: Optional[str] = None,
    ) -> Dict[str, Any]:
        control = control or {}
        active_slide = (state or {}).get("activeSlide") or {}
        event = {
            "t_rel_s": round(max(0.0, time.monotonic() - timeline_origin_s), 3),
            "phase": phase,
            "checkpoint": checkpoint,
            "control_value": control.get("value")
            or control.get("aria_value_now")
            or control.get("aria_value_text")
            or control.get("display_label"),
            "active_slide": {
                "id": active_slide.get("id"),
                "data_slide": active_slide.get("data_slide"),
                "index": active_slide.get("index"),
            },
            "runtime_errors": int((state or {}).get("errs") or 0),
        }
        if note:
            event["note"] = note
        return event

    def rebind_live_slider_candidate(
        operation: Mapping[str, Any],
        checkpoint_label: str = "",
    ) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:


        live_candidates, _ = discover(page)
        declared_sources = list(
            dict.fromkeys(
                str(value).strip()
                for value in (
                    operation.get("source_target"),
                    *((contract or {}).get("trigger_targets") or []),
                )
                if str(value or "").strip()
            )
        )
        for source_target in declared_sources:
            matches = [
                candidate
                for candidate in _declared_target_candidates(
                    live_candidates,
                    source_target,
                    action="slider",
                )
                if candidate.get("type") == "slider"
                and _candidate_target_match_kind(
                    candidate,
                    source_target,
                    action="slider",
                )
                in _HIGH_CONFIDENCE_TARGET_MATCHES
            ]
            unique = {
                _candidate_physical_operation_key(candidate): candidate
                for candidate in matches
            }
            if len(unique) == 1:
                selected = next(iter(unique.values()))
                return selected, {
                    "status": "selected",
                    "source": "declared_source_semantic_rebind",
                    "source_target": source_target,
                    "candidate_eval_id": selected.get("eval_id"),
                }

        original_text = _normalize_target_text(str(cand.get("text") or ""))
        original_name = _normalize_target_text(str(cand.get("name") or ""))
        structural_matches = [
            candidate
            for candidate in live_candidates
            if candidate.get("type") == "slider"
            and str(candidate.get("tag") or "") == str(cand.get("tag") or "")
            and str(candidate.get("role") or "") == str(cand.get("role") or "")
            and (
                original_text
                and _normalize_target_text(str(candidate.get("text") or ""))
                == original_text
                or original_name
                and _normalize_target_text(str(candidate.get("name") or ""))
                == original_name
            )
        ]
        if len(structural_matches) == 1:
            selected = structural_matches[0]
            return selected, {
                "status": "selected",
                "source": "frozen_semantic_identity_rebind",
                "candidate_eval_id": selected.get("eval_id"),
            }

        live_sliders = [
            candidate
            for candidate in live_candidates
            if candidate.get("type") == "slider"
            and candidate.get("hit_test") is not False
            and not _is_nav_like(candidate)
        ]
        if len(live_sliders) == 1:
            selected = live_sliders[0]
            return selected, {
                "status": "selected",
                "source": "unique_live_slider_rebind",
                "candidate_eval_id": selected.get("eval_id"),
                "is_slider": True,
            }


        click_candidate = _checkpoint_click_candidate(
            live_candidates, str(checkpoint_label or "")
        )
        if click_candidate is not None:
            return click_candidate, {
                "status": "selected",
                "source": "query_named_click_fallback",
                "candidate_eval_id": click_candidate.get("eval_id"),
                "is_slider": False,
                "declared_sources": declared_sources,
                "live_slider_candidate_count": len(live_sliders),
                "note": (
                    "no live slider resolved; recording query-named checkpoint "
                    "click as state-only evidence — drag trigger unproven"
                ),
            }
        return None, {
            "status": "unresolved",
            "source": "fresh_document_semantic_rebind",
            "declared_sources": declared_sources,
            "live_slider_candidate_count": len(live_sliders),
            "reason": "fresh slider target was not uniquely rebound",
        }

    for index, spec in enumerate(specs, start=1):
        operation = exact_operations[index - 1] if exact_operations else {}
        operation_id = str(operation.get("operation_id") or "")
        unit_id = str(operation.get("unit_id") or "")
        checkpoint_label = str(spec.get("label") or "")
        mark_progress("checkpoint_start", index, checkpoint_label)
        checkpoint_activation: Dict[str, Any] = {}
        prepared_this_checkpoint = False
        if checkpoint_prepare_run is not None:
            mark_progress("checkpoint_document_reset_start", index, checkpoint_label)
            prepared = checkpoint_prepare_run(page, checkpoint_label, index)
            checkpoint_activation = dict(prepared or {})
            prepared_this_checkpoint = True
            mark_progress(
                "checkpoint_document_reset_done",
                index,
                checkpoint_label,
                activation_verified=bool(checkpoint_activation.get("verified")),
            )
        checkpoint_ready = not (
            checkpoint_activation.get("verified") is False
            or checkpoint_activation.get("ready_for_action") is False
        )
        click_only_fallback = False
        if checkpoint_ready and prepared_this_checkpoint:
            live_candidate, live_binding = rebind_live_slider_candidate(
                operation, checkpoint_label=checkpoint_label
            )
            checkpoint_activation["target_rebinding"] = live_binding
            if live_candidate is None:
                checkpoint_ready = False
                checkpoint_activation.update(
                    {
                        "preparation_outcome": "slider_target_rebind_unresolved",
                        "ready_for_action": False,
                        "failure_provenance": {
                            "stage": "checkpoint_target_rebinding",
                            "code": "slider_target_rebind_unresolved",
                            "message": "fresh slider target was not uniquely rebound",
                            "evaluator_exception": False,
                        },
                    }
                )
            elif live_binding.get("is_slider") is False:
                click_only_fallback = True
                cand = live_candidate
                bbox = list(cand.get("bbox") or [0, 0, 0, 0])
            else:
                cand = live_candidate
                bbox = list(cand.get("bbox") or [0, 0, 0, 0])
                listener_types = set(cand.get("listener_types") or ())
                drag_capable = bool(
                    cand.get("why") == "semantic-slider"
                    or str(cand.get("tag") or "") == "input"
                    or {"pointerdown", "mousedown", "touchstart"} & listener_types
                    or str(cand.get("cursor") or "")
                    in {"grab", "grabbing", "ew-resize", "col-resize"}
                )
        if not checkpoint_ready:
            terminal_status = str(
                checkpoint_activation.get("preparation_outcome")
                or "page_activation_unverified"
            )
            failure_provenance = checkpoint_activation.get("failure_provenance")
            if not isinstance(failure_provenance, Mapping):
                failure_provenance = {
                    "stage": "checkpoint_page_activation",
                    "code": terminal_status,
                    "message": "slider checkpoint page activation was not verified",
                    "evaluator_exception": False,
                }
                checkpoint_activation["failure_provenance"] = failure_provenance
            checkpoint_activation.setdefault("preparation_outcome", terminal_status)
            checkpoint_activation["ready_for_action"] = False
            outcomes.append(
                {
                    "operation_id": operation_id or None,
                    "unit_id": unit_id or None,
                    "checkpoint": spec.get("label"),
                    "fraction": spec.get("fraction"),
                    "control_moved": False,
                    "started_at_checkpoint": False,
                    "drag_executed": False,
                    "checkpoint_state_reached": False,
                    "state_signature": "",
                    "accepted_response": False,
                    "runtime_valid": True,
                    "episode": None,
                    "terminal_status": terminal_status,
                    "checkpoint_activation": checkpoint_activation,
                    "failure_provenance": dict(failure_provenance),
                    "target_binding_confidence": (
                        "low"
                        if terminal_status == "slider_target_rebind_unresolved"
                        else "high"
                    ),
                    "target_snapshot": (
                        None
                        if terminal_status == "slider_target_rebind_unresolved"
                        else cand
                    ),
                }
            )
            mark_progress(
                "checkpoint_skipped",
                index,
                checkpoint_label,
                reason=terminal_status,
            )
            continue
        if click_only_fallback:


            name = _artifact_name(artifact_prefix, f"slider_checkpoint_{index}")
            before_name = f"{name}_before.png"
            mid_name = f"{name}_during_drag.png"
            after_name = f"{name}_after.png"
            mark_progress(
                "click_fallback_before_capture", index, checkpoint_label
            )
            before_png, before_s, _before_g = capture_state(page, clip)
            (out_dir / before_name).write_bytes(before_png)
            click_point = [
                float(bbox[0]) + float(bbox[2]) / 2.0,
                float(bbox[1]) + float(bbox[3]) / 2.0,
            ]
            click_dispatched = False
            click_error: Optional[str] = None
            try:
                page.mouse.move(click_point[0], click_point[1])
                page.mouse.click(click_point[0], click_point[1])
                click_dispatched = True
            except Exception as exc:
                click_error = f"{type(exc).__name__}: {exc}"
            page.wait_for_timeout(240)
            mid_png, mid_s, _mid_g = capture_state(page, clip)
            (out_dir / mid_name).write_bytes(mid_png)
            page.wait_for_timeout(240)
            after_png, after_s, _after_g = capture_state(page, clip)
            (out_dir / after_name).write_bytes(after_png)
            state_changed = bool(
                _slider_state_signature(before_s, {}) != _slider_state_signature(after_s, {})
            )
            episode = {
                "name": name,
                "operation_id": operation_id or None,
                "declared_unit_id": unit_id or None,
                "strategy_id": strategy_id,
                "action": "slider",
                "origin": "contract",
                "declared_checkpoint": spec,
                "target": {
                    "tag": cand.get("tag"),
                    "role": cand.get("role"),
                    "text": cand.get("text"),
                    "name": cand.get("name"),
                    "bbox": bbox,
                    "why": cand.get("why"),
                },
                "started_at_checkpoint": False,
                "initial_state_observed": False,
                "drag_executed": False,
                "runtime_valid": True,
                "click_fallback": {
                    "dispatched": click_dispatched,
                    "point": click_point,
                    "error": click_error,
                    "state_changed": state_changed,
                    "reason": (
                        "no live slider resolved; query-named checkpoint "
                        "click recorded as state-only evidence"
                    ),
                },
                "terminal_status": "slider_target_click_fallback",
                "shots": {
                    "before": before_name,
                    "mid": mid_name,
                    "after": after_name,
                },
            }
            episodes.append(episode)
            outcomes.append(
                {
                    "operation_id": operation_id or None,
                    "unit_id": unit_id or None,
                    "checkpoint": checkpoint_label,
                    "fraction": spec.get("fraction"),
                    "control_moved": False,
                    "started_at_checkpoint": False,
                    "drag_executed": False,
                    "checkpoint_state_reached": bool(state_changed),
                    "state_signature": "",
                    "accepted_response": bool(state_changed),
                    "runtime_valid": True,
                    "episode": name,
                    "terminal_status": "slider_target_click_fallback",
                    "checkpoint_activation": checkpoint_activation,
                    "target_binding_confidence": "low",
                    "target_snapshot": cand,
                    "click_fallback": episode["click_fallback"],
                }
            )
            mark_progress(
                "click_fallback_done",
                index,
                checkpoint_label,
                state_changed=state_changed,
            )
            continue
        if not tag_candidate(
            page,
            bbox,
            str(cand.get("eval_id") or ""),
            allow_coordinate_fallback=False,
        ):
            raise RuntimeError("live slider candidate could not be tagged")
        mark_progress("neutral_pointer_move_start", index, checkpoint_label)
        page.mouse.move(4, 4)
        mark_progress("neutral_pointer_move_done", index, checkpoint_label)


        page.wait_for_timeout(1200 if prepared_this_checkpoint else 120)


        control_before: Dict[str, Any] = {}
        previous_handle_center: Optional[Tuple[float, float]] = None
        stable_handle_samples = 0
        for _settle_index in range(10):
            live_control = capture_slider_geometry(page, bbox, labels)
            live_handle_bbox = live_control.get("handle_bbox") or []
            if len(live_handle_bbox) != 4:
                control_before = live_control
                break
            live_center = (
                float(live_handle_bbox[0]) + float(live_handle_bbox[2]) / 2.0,
                float(live_handle_bbox[1]) + float(live_handle_bbox[3]) / 2.0,
            )
            if previous_handle_center is not None and math.hypot(
                live_center[0] - previous_handle_center[0],
                live_center[1] - previous_handle_center[1],
            ) <= 1.5:
                stable_handle_samples += 1
            else:
                stable_handle_samples = 0
            control_before = live_control
            previous_handle_center = live_center
            if stable_handle_samples >= 2:
                break
            page.wait_for_timeout(120)
        mark_progress("before_capture_start", index, checkpoint_label)
        before_png, before_s, before_g = capture_state(page, clip)
        mark_progress("before_capture_done", index, checkpoint_label)
        if not control_before:
            mark_progress("geometry_before_start", index, checkpoint_label)
            control_before = capture_slider_geometry(page, bbox, labels)
            mark_progress("geometry_before_done", index, checkpoint_label)
        action_timeline = [
            {
                **timeline_event(
                    "target_resolution",
                    state=before_s,
                    control=control_before,
                    checkpoint=str(spec.get("label") or ""),
                ),
                "target_bbox": bbox,
                "target_eval_id": cand.get("eval_id"),
                "hit_test": cand.get("hit_test"),
            },
            timeline_event(
                "baseline",
                state=before_s,
                control=control_before,
                checkpoint=str(spec.get("label") or ""),
            ),
        ]
        previous_fraction = _control_fraction(control_before, previous_fraction)
        target_fraction, checkpoint_resolution_source = (
            _resolved_slider_checkpoint_fraction(spec, control_before)
        )
        if target_fraction is None:
            name = _artifact_name(artifact_prefix, f"slider_checkpoint_{index}")
            before_name = f"{name}_before.png"
            mid_name = f"{name}_during_drag.png"
            after_name = f"{name}_after.png"
            for path in (before_name, mid_name, after_name):
                (out_dir / path).write_bytes(before_png)
            unresolved_timeline = [
                *action_timeline,
                timeline_event(
                    "checkpoint_unresolved",
                    state=before_s,
                    control=control_before,
                    checkpoint=checkpoint_label,
                    note=(
                        "No explicit contract value, visible checkpoint tick, ARIA value, "
                        "or active DOM state resolved the physical destination; ordinal "
                        "position was not used as a semantic checkpoint."
                    ),
                ),
            ]
            episode = {
                "name": name,
                "operation_id": operation_id or None,
                "declared_unit_id": unit_id or None,
                "strategy_id": strategy_id,
                "action": "slider",
                "origin": "contract",
                "declared_checkpoint": spec,
                "checkpoint_resolution_source": checkpoint_resolution_source,
                "target": {
                    "tag": cand.get("tag"), "role": cand.get("role"),
                    "text": cand.get("text"), "name": cand.get("name"),
                    "bbox": bbox, "why": cand.get("why"),
                },
                "control_before": control_before,
                "started_at_checkpoint": False,
                "initial_state_observed": False,
                "drag_executed": False,
                "runtime_valid": True,
                "action_timeline": unresolved_timeline,
                "terminal_status": "checkpoint_destination_unresolved",
                "shots": {
                    "before": before_name,
                    "mid": mid_name,
                    "after": after_name,
                },
            }
            episodes.append(episode)
            outcomes.append(
                {
                    "operation_id": operation_id or None,
                    "unit_id": unit_id or None,
                    "checkpoint": checkpoint_label,
                    "fraction": None,
                    "checkpoint_resolution_source": checkpoint_resolution_source,
                    "started_at_checkpoint": False,
                    "drag_executed": False,
                    "checkpoint_state_reached": False,
                    "accepted_response": False,
                    "runtime_valid": True,
                    "episode": name,
                    "terminal_status": "checkpoint_destination_unresolved",
                }
            )
            mark_progress(
                "checkpoint_unresolved", index, checkpoint_label,
                resolution_source=checkpoint_resolution_source,
            )
            continue
        handle_bbox = control_before.get("handle_bbox") or []
        track_bbox = control_before.get("track_bbox") or bbox
        track_left = float(track_bbox[0])
        track_right = track_left + float(track_bbox[2])
        track_top = float(track_bbox[1])
        track_bottom = track_top + float(track_bbox[3])
        has_custom_handle = control_before.get("handle_source") == "custom-handle"
        has_semantic_control = control_before.get("handle_source") == "semantic-control"
        checkpoint_drag_target = _checkpoint_drag_target(spec, control_before)
        checkpoint_drag_bbox = (
            list(checkpoint_drag_target.get("bbox") or [])
            if checkpoint_drag_target is not None
            else []
        )
        if len(checkpoint_drag_bbox) == 4:
            handle_bbox = checkpoint_drag_bbox
            has_custom_handle = True
        vertical_control = bool(control_before.get("orientation") == "vertical")
        value_increases_toward_end = bool(
            control_before.get("value_increases_toward_end", True)
        )
        value_direction_sign = 1.0 if value_increases_toward_end else -1.0


        endpoint_inset = (
            min(
                8.0,
                max(
                    4.0,
                    (
                        (track_bottom - track_top)
                        if vertical_control
                        else (track_right - track_left)
                    )
                    * 0.05,
                ),
            )
            if has_semantic_control
            else 0.0
        )
        axis_start = (track_top if vertical_control else track_left) + endpoint_inset
        axis_end = (track_bottom if vertical_control else track_right) - endpoint_inset
        effective_travel = max(8.0, axis_end - axis_start)

        def axis_position(fraction: float) -> float:
            directed_fraction = fraction if value_direction_sign > 0 else 1.0 - fraction
            return axis_start + effective_travel * directed_fraction

        handle_center_x = (
            float(handle_bbox[0]) + float(handle_bbox[2]) / 2.0
            if len(handle_bbox) == 4
            else track_left + float(track_bbox[2]) / 2.0
        )
        handle_center_y = (
            float(handle_bbox[1]) + float(handle_bbox[3]) / 2.0
            if len(handle_bbox) == 4
            else track_top + float(track_bbox[3]) / 2.0
        )
        active_checkpoint_point = (control_before.get("checkpoint_points") or {}).get(
            str(control_before.get("active_label") or "")
        )
        if has_custom_handle:
            start_x, start_y = handle_center_x, handle_center_y
        elif (
            isinstance(active_checkpoint_point, (list, tuple))
            and len(active_checkpoint_point) == 2
        ):


            start_x = handle_center_x if vertical_control else float(active_checkpoint_point[0])
            start_y = float(active_checkpoint_point[1]) if vertical_control else handle_center_y
        elif vertical_control:
            start_x, start_y = handle_center_x, axis_position(previous_fraction)
        else:
            start_x, start_y = axis_position(previous_fraction), handle_center_y

        checkpoint_point = (control_before.get("checkpoint_points") or {}).get(
            str(spec.get("label") or "")
        )
        checkpoint_axis = None
        if (
            checkpoint_drag_target is None
            and isinstance(checkpoint_point, (list, tuple))
            and len(checkpoint_point) == 2
        ):
            checkpoint_axis = float(checkpoint_point[1] if vertical_control else checkpoint_point[0])
        raw_target_axis = (
            checkpoint_axis
            if checkpoint_axis is not None
            else axis_position(target_fraction)
        )
        target_axis = max(axis_start, min(axis_end, float(raw_target_axis)))
        if vertical_control:
            target_x, target_y = start_x, target_axis
        else:
            target_x, target_y = target_axis, start_y
        started_at_checkpoint = _slider_checkpoint_reached(spec, control_before)
        state_element = control_before.get("state_element") or {}
        state_data = state_element.get("data") or {}
        handle_listener_types = set(str(state_data.get("evalListeners") or "").split())
        checkpoint_drag_capable = bool(
            drag_capable
            or (
                has_custom_handle
                and {"pointerdown", "mousedown", "touchstart"} & handle_listener_types
            )
        )
        error = None


        drag_executed = True
        mid_png, mid_s, mid_g = before_png, before_s, before_g
        control_during = control_before
        excursion_drag_response = False
        event_delivery: Dict[str, Any] = {
            "pointer_sequence_verified": False,
            "matching_events": [],
        }
        pointer_policy = slider_pointer_steps(0)
        audit_start_offset_s = max(0.0, time.monotonic() - timeline_origin_s)
        if drag_executed:
            try:
                _install_event_delivery_audit(page)
                audit_start_offset_s = max(
                    0.0, time.monotonic() - timeline_origin_s
                )
                mark_progress("pointer_move_to_handle_start", index, checkpoint_label)
                page.mouse.move(start_x, start_y)
                mark_progress("pointer_move_to_handle_done", index, checkpoint_label)
                mark_progress("pointer_down_start", index, checkpoint_label)
                page.mouse.down()
                mark_progress("pointer_down_done", index, checkpoint_label)
                action_timeline.append(
                    timeline_event(
                        "pointerdown",
                        state=before_s,
                        control=control_before,
                        checkpoint=str(spec.get("label") or ""),
                    )
                )
                excursion_x, excursion_y = target_x, target_y
                if started_at_checkpoint:
                    excursion_axis = axis_end if target_axis <= (axis_start + axis_end) / 2 else axis_start
                    if vertical_control:
                        excursion_y = excursion_axis
                    else:
                        excursion_x = excursion_axis
                    excursion_policy = slider_pointer_steps(
                        math.hypot(excursion_x - start_x, excursion_y - start_y)
                    )
                    page.mouse.move(
                        excursion_x,
                        excursion_y,
                        steps=int(excursion_policy["actual_steps"]),
                    )
                    page.wait_for_timeout(40)
                    excursion_control = capture_slider_geometry(page, bbox, labels)
                    excursion_drag_response = bool(
                        _slider_state_signature(before_s, excursion_control)
                        != _slider_state_signature(before_s, control_before)
                    )
                    action_timeline.append(
                        timeline_event(
                            "checkpoint_excursion",
                            state=before_s,
                            control=excursion_control,
                            checkpoint=str(spec.get("label") or ""),
                            note=(
                                "declared drag left an initially active checkpoint before returning"
                                if excursion_drag_response
                                else "pointer excursion produced no slider response"
                            ),
                        )
                    )
                pointer_policy = slider_pointer_steps(
                    math.hypot(excursion_x - start_x, excursion_y - start_y)
                    + math.hypot(target_x - excursion_x, target_y - excursion_y)
                )
                mark_progress(
                    "pointer_drag_start",
                    index,
                    checkpoint_label,
                    start=[round(start_x, 2), round(start_y, 2)],
                    end=[round(target_x, 2), round(target_y, 2)],
                    distance_px=pointer_policy["distance_px"],
                    actual_steps=pointer_policy["actual_steps"],
                )
                page.mouse.move(
                    target_x,
                    target_y,
                    steps=int(pointer_policy["actual_steps"]),
                )
                mark_progress("pointer_drag_done", index, checkpoint_label)
                page.wait_for_timeout(80)
                for correction_index in range(4):
                    mark_progress(
                        "correction_geometry_start",
                        index,
                        checkpoint_label,
                        correction_index=correction_index,
                    )
                    control_during = capture_slider_geometry(page, bbox, labels)
                    mark_progress(
                        "correction_geometry_done",
                        index,
                        checkpoint_label,
                        correction_index=correction_index,
                    )
                    if _slider_checkpoint_reached(spec, control_during):
                        break
                    expected_numeric = _numeric_checkpoint(spec.get("expected_value") or spec.get("label"))
                    actual_numeric = _control_numeric_value(control_during)
                    before_numeric = _control_numeric_value(control_before)
                    try:
                        minimum = float(control_during.get("min"))
                        maximum = float(control_during.get("max"))
                    except (TypeError, ValueError):
                        minimum = maximum = 0.0
                    if expected_numeric is None or actual_numeric is None or maximum <= minimum:
                        break
                    start_axis = start_y if vertical_control else start_x
                    axis_delta = target_axis - start_axis
                    if (
                        correction_index == 0
                        and before_numeric is not None
                        and abs(actual_numeric - before_numeric) > 1e-6
                        and abs(axis_delta) > 1.0
                    ):
                        observed_sign = (
                            1.0
                            if (actual_numeric - before_numeric) * axis_delta > 0
                            else -1.0
                        )
                        if observed_sign != value_direction_sign:
                            value_direction_sign = observed_sign
                            target_axis = axis_position(target_fraction)
                            if vertical_control:
                                target_y = target_axis
                            else:
                                target_x = target_axis
                            page.mouse.move(target_x, target_y, steps=4)
                            page.wait_for_timeout(80)
                            continue
                    correction = (
                        (expected_numeric - actual_numeric)
                        / (maximum - minimum)
                        * effective_travel
                        * value_direction_sign
                    )
                    target_axis = max(axis_start, min(axis_end, target_axis + correction))
                    if vertical_control:
                        target_y = target_axis
                    else:
                        target_x = target_axis
                    page.mouse.move(target_x, target_y, steps=4)
                    page.wait_for_timeout(80)


                mark_progress("mid_capture_start", index, checkpoint_label)
                mid_png, mid_s, mid_g = capture_state(page, clip)
                mark_progress("mid_capture_done", index, checkpoint_label)
                mark_progress("geometry_during_start", index, checkpoint_label)
                control_during = capture_slider_geometry(page, bbox, labels)
                mark_progress("geometry_during_done", index, checkpoint_label)
                action_timeline.append(
                    timeline_event(
                        "checkpoint_during_drag",
                        state=mid_s,
                        control=control_during,
                        checkpoint=str(spec.get("label") or ""),
                        note="captured before pointer release",
                    )
                )
                mark_progress("pointer_up_start", index, checkpoint_label)
                page.mouse.up()
                mark_progress("pointer_up_done", index, checkpoint_label)
            except Exception as exc:
                error = str(exc)[:220]
                try:
                    page.mouse.up()
                except Exception:
                    pass


        mark_progress("immediate_release_capture_start", index, checkpoint_label)
        after_png, after_s, after_g = capture_state(page, clip)
        mark_progress("immediate_release_capture_done", index, checkpoint_label)
        mark_progress("geometry_after_start", index, checkpoint_label)
        control_after = capture_slider_geometry(page, bbox, labels)
        mark_progress("geometry_after_done", index, checkpoint_label)
        action_timeline.append(
            timeline_event(
                "pointerup",
                state=after_s,
                control=control_after,
                checkpoint=str(spec.get("label") or ""),
            )
        )
        try:
            event_delivery = _read_event_delivery_audit(
                page,
                str(cand.get("eval_id") or ""),
                "slider",
            )
        except Exception as exc:
            event_delivery = {
                "pointer_sequence_verified": False,
                "matching_events": [],
                "audit_unavailable_reason": f"{type(exc).__name__}: {exc}",
            }
        for row in event_delivery.get("matching_events") or []:
            action_timeline.append(
                {
                    "t_rel_s": round(
                        audit_start_offset_s + float(row.get("t_rel_s") or 0.0),
                        4,
                    ),
                    "phase": (
                        "trusted_event"
                        if row.get("trusted") is True
                        else "untrusted_event"
                    ),
                    "event_type": row.get("type"),
                    "target_eval_id": row.get("target_eval_id"),
                    "path_eval_ids": list(row.get("path_eval_ids") or []),
                    "checkpoint": str(spec.get("label") or ""),
                }
            )
        action_timeline.append(
            timeline_event(
                "post_release",
                state=after_s,
                control=control_after,
                checkpoint=str(spec.get("label") or ""),
            )
        )
        settled_png, settled_s, settled_g = after_png, after_s, after_g
        control_settled = control_after


        native_value_setter_fallback: Dict[str, Any] = {"attempted": False}

        def _vsf_slider_value(geometry: Dict[str, Any]) -> Any:
            return (
                geometry.get("value")
                or geometry.get("aria_value_now")
                or geometry.get("aria_value_text")
            )

        def _vsf_handle_moved(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
            ha = a.get("handle_bbox") or []
            hb = b.get("handle_bbox") or []
            if len(ha) == 4 and len(hb) == 4:
                return (
                    math.hypot(
                        (float(hb[0]) + float(hb[2]) / 2.0)
                        - (float(ha[0]) + float(ha[2]) / 2.0),
                        (float(hb[1]) + float(hb[3]) / 2.0)
                        - (float(ha[1]) + float(ha[3]) / 2.0),
                    )
                    >= 2.0
                )
            return False

        _vsf_before_value = _vsf_slider_value(control_before)
        _vsf_physical_moved = bool(
            (
                _vsf_before_value is not None
                and _vsf_slider_value(control_during) is not None
                and _vsf_before_value != _vsf_slider_value(control_during)
            )
            or (
                _vsf_before_value is not None
                and _vsf_slider_value(control_after) is not None
                and _vsf_before_value != _vsf_slider_value(control_after)
            )
            or _vsf_handle_moved(control_before, control_during)
            or _vsf_handle_moved(control_before, control_after)
        )
        _vsf_settable = (
            str(cand.get("tag") or "") == "input"
            or str(cand.get("role") or "") == "slider"
        )
        _vsf_navigated = bool(
            _page_identity_changed(before_s, after_s)
            or _page_identity_changed(mid_s, after_s)
        )
        if (
            drag_executed
            and not error
            and _vsf_settable
            and not _vsf_physical_moved
            and not _vsf_navigated
        ):
            _vsf_num = _numeric_checkpoint(spec.get("expected_value") or spec.get("label"))
            try:
                _vsf_min = float(control_before.get("min"))
                _vsf_max = float(control_before.get("max"))
            except (TypeError, ValueError):
                _vsf_min, _vsf_max = 0.0, 100.0
            if _vsf_num is not None:
                _vsf_target = _vsf_num
            elif _vsf_max > _vsf_min:
                _vsf_target = _vsf_min + max(
                    0.0, min(1.0, float(target_fraction or 0.0))
                ) * (_vsf_max - _vsf_min)
            else:
                _vsf_target = None
            native_value_setter_fallback = {
                "attempted": True,
                "target_value": _vsf_target,
                "reason": "physical_drag_did_not_move_settable_control",
            }
            if tag_candidate(page, bbox, str(cand.get("eval_id") or "")):
                try:
                    page.eval_on_selector(
                        '[data-ep="1"]',
                        """(el, tv) => {
                          const t = el.tagName ? el.tagName.toLowerCase() : '';
                          if (t === 'input') {
                            if (tv !== null && tv !== undefined) { el.value = String(tv); }
                            else { el.value = el.max || '100'; }
                            el.dispatchEvent(new Event('input', {bubbles: true}));
                            el.dispatchEvent(new Event('change', {bubbles: true}));
                          } else {
                            if (tv !== null && tv !== undefined) {
                              el.setAttribute('aria-valuenow', String(tv));
                            }
                            el.dispatchEvent(new PointerEvent('pointerdown', {bubbles: true}));
                            el.dispatchEvent(new PointerEvent('pointerup', {bubbles: true}));
                            el.dispatchEvent(new Event('change', {bubbles: true}));
                          }
                        }""",
                        _vsf_target,
                    )
                    page.wait_for_timeout(140)
                    vsf_png, vsf_s, vsf_g = capture_state(page, clip)
                    vsf_control = capture_slider_geometry(page, bbox, labels)
                    vsf_dom_changed = _dom_text_changed(before_s, vsf_s)
                    vsf_delta = max(0.0, frame_energy(before_g, vsf_g) - ambient_delta)
                    vsf_local_delta = max(
                        0.0, _local_frame_energy(before_g, vsf_g, bbox, clip) - local_ambient_delta
                    )
                    vsf_state_changed = _slider_state_signature(
                        before_s, control_before
                    ) != _slider_state_signature(vsf_s, vsf_control)
                    vsf_responded = bool(
                        vsf_dom_changed
                        or vsf_delta > 0.004
                        or (vsf_local_delta > 0.006 and local_ambient_delta <= 0.003)
                        or vsf_state_changed
                    )
                    native_value_setter_fallback.update(
                        {
                            "response_observed": vsf_responded,
                            "dom_text_changed": vsf_dom_changed,
                            "adjusted_pixel_delta": round(vsf_delta, 4),
                            "linked_state_changed": vsf_state_changed,
                        }
                    )


                    settled_png, settled_s, settled_g = vsf_png, vsf_s, vsf_g
                    control_settled = vsf_control
                    action_timeline.append(
                        timeline_event(
                            "native_value_setter_fallback",
                            state=vsf_s,
                            control=vsf_control,
                            checkpoint=str(spec.get("label") or ""),
                            note=(
                                "probe physical drag did not move a settable range/slider; "
                                "issued native value set + input/change and captured any declared response"
                            ),
                        )
                    )
                except Exception as exc:
                    native_value_setter_fallback["error"] = str(exc)[:220]
        settle_samples: List[Dict[str, Any]] = []
        post_release_settled = False
        stable_streak = 0
        exact_alternate_target = (control_after.get("checkpoint_targets") or {}).get(
            str(spec.get("label") or "")
        )
        exact_alternate_available = bool(
            not _slider_checkpoint_reached(spec, control_after)
            and isinstance(exact_alternate_target, Mapping)
            and exact_alternate_target.get("hit_test") is True
        )
        immediate_navigation_after_release = bool(
            _page_identity_changed(before_s, after_s)
            or _page_identity_changed(mid_s, after_s)
        )


        settle_budget = 0 if exact_alternate_available or immediate_navigation_after_release else 6
        for sample_index in range(1, settle_budget + 1):
            page.wait_for_timeout(250)
            mark_progress(
                "settle_capture_start",
                index,
                checkpoint_label,
                sample_index=sample_index,
            )
            sample_png, sample_s, sample_g = capture_state(page, clip)
            mark_progress(
                "settle_capture_done",
                index,
                checkpoint_label,
                sample_index=sample_index,
            )
            sample_control = capture_slider_geometry(page, bbox, labels)
            text_stable = not _dom_text_changed(settled_s, sample_s)
            control_stable = _slider_state_signature(
                settled_s, control_settled
            ) == _slider_state_signature(sample_s, sample_control)
            pixel_delta = frame_energy(settled_g, sample_g)
            visual_stable = pixel_delta <= max(0.0025, ambient_delta * 2.5)
            stable = bool(text_stable and control_stable and visual_stable)
            settle_samples.append(
                {
                    "elapsed_ms": sample_index * 250 + 250,
                    "text_stable": text_stable,
                    "control_stable": control_stable,
                    "pixel_delta": round(pixel_delta, 4),
                    "stable": stable,
                }
            )
            stable_streak = stable_streak + 1 if stable else 0
            settled_png, settled_s, settled_g, control_settled = (
                sample_png,
                sample_s,
                sample_g,
                sample_control,
            )
            if stable_streak >= 2:
                post_release_settled = True
                break

        primary_png = mid_png
        primary_s = mid_s
        primary_g = mid_g
        primary_control = control_during
        delta = frame_energy(before_g, primary_g)
        local_delta = _local_frame_energy(before_g, primary_g, bbox, clip)
        adjusted_delta = max(0.0, delta - ambient_delta)
        local_adjusted_delta = max(0.0, local_delta - local_ambient_delta)
        dom_changed = _dom_text_changed(before_s, primary_s)
        before_value = control_before.get("value") or control_before.get("aria_value_now") or control_before.get("aria_value_text")
        after_value = primary_control.get("value") or primary_control.get("aria_value_now") or primary_control.get("aria_value_text")
        before_handle = control_before.get("handle_bbox") or []
        after_handle = primary_control.get("handle_bbox") or []
        handle_moved_px = 0.0
        if len(before_handle) == 4 and len(after_handle) == 4:
            handle_moved_px = math.hypot(
                (float(after_handle[0]) + float(after_handle[2]) / 2.0)
                - (float(before_handle[0]) + float(before_handle[2]) / 2.0),
                (float(after_handle[1]) + float(after_handle[3]) / 2.0)
                - (float(before_handle[1]) + float(before_handle[3]) / 2.0),
            )
        control_moved = bool(
            (before_value is not None and after_value is not None and before_value != after_value)
            or handle_moved_px >= 2.0
            or (
                control_before.get("display_label_confidence") == "high"
                and primary_control.get("display_label_confidence") == "high"
                and control_before.get("display_label") != primary_control.get("display_label")
            )
            or (
                control_before.get("active_label")
                and primary_control.get("active_label")
                and control_before.get("active_label") != primary_control.get("active_label")
            )
        )
        visual_changed = bool(adjusted_delta > 0.004 or (local_adjusted_delta > 0.006 and local_ambient_delta <= 0.003))
        runtime_valid = not error and int(primary_s.get("errs") or 0) <= int(before_s.get("errs") or 0)
        action_delivery_verified = bool(
            event_delivery.get("pointer_sequence_verified") is True
        )
        label_visible = _checkpoint_label_visible(str(spec.get("label") or ""), primary_s)
        checkpoint_state_reached = bool(started_at_checkpoint or _slider_checkpoint_reached(spec, primary_control))
        navigation_after_release = bool(
            _page_identity_changed(before_s, after_s)
            or _page_identity_changed(primary_s, after_s)
            or _page_identity_changed(after_s, settled_s)
        )
        release_checkpoint_state_reached = bool(
            runtime_valid
            and not checkpoint_state_reached
            and not navigation_after_release
            and _slider_checkpoint_reached(spec, control_after)
        )


        checkpoint_state_reached = bool(
            checkpoint_state_reached or release_checkpoint_state_reached
        )
        action_timeline.append(
            timeline_event(
                "slidechange" if navigation_after_release else "settled_state",
                state=settled_s,
                control=control_settled,
                checkpoint=str(spec.get("label") or ""),
                note="navigation detected after pointer release" if navigation_after_release else None,
            )
        )
        drag_response_observed = bool(
            control_moved
            or release_checkpoint_state_reached
            or excursion_drag_response
        )


        vsf_delivered_response = bool(
            native_value_setter_fallback.get("attempted")
            and native_value_setter_fallback.get("response_observed")
        )
        accepted = bool(
            not navigation_after_release
            and runtime_valid
            and (
                (
                    action_delivery_verified
                    and checkpoint_state_reached
                    and drag_response_observed
                )
                or vsf_delivered_response
            )
        )
        state_signature = _slider_state_signature(primary_s, primary_control)
        release_state_signature = _slider_state_signature(after_s, control_after)
        terminal_state_signature = _slider_state_signature(
            settled_s, control_settled
        )
        alternate_trigger = {
            "action": "not_executed",
            "point": [round(target_x, 1), round(target_y, 1)],
            "runtime_valid": True,
            "checkpoint_state_reached": False,
            "linked_state_changed": False,
            "page_restoration": None,
            "shots": {"before": "", "after": ""},
            "action_error": None,
            "note": "No alternate trigger was declared by the query.",
        }
        alternate_checkpoint_state_reached = False
        alternate_runtime_valid = False
        alternate_state_signature = ""
        alternate_control_after: Dict[str, Any] = {}
        alternate_linked_state_changed = False
        alternate_before_name = ""
        alternate_after_name = ""
        alternate_page_restoration: Optional[Dict[str, Any]] = None
        alternate_action_declared = bool(
            (contract or {}).get("allow_alternate_trigger")
        )
        if alternate_action_declared and runtime_valid and not checkpoint_state_reached:


            alternate_ready = True
            if navigation_after_release:
                alternate_ready = False
                if checkpoint_prepare_run is not None:
                    mark_progress(
                        "alternate_page_restore_start", index, checkpoint_label
                    )
                    try:
                        prepared = checkpoint_prepare_run(page, checkpoint_label, index)
                        alternate_page_restoration = dict(prepared or {})
                        alternate_ready = not (
                            alternate_page_restoration.get("verified") is False
                            or alternate_page_restoration.get("ready_for_action") is False
                        )
                    except Exception as exc:
                        alternate_page_restoration = {
                            "verified": False,
                            "ready_for_action": False,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    mark_progress(
                        "alternate_page_restore_done",
                        index,
                        checkpoint_label,
                        activation_verified=alternate_ready,
                    )
                    if alternate_ready:
                        alternate_candidate, alternate_binding = (
                            rebind_live_slider_candidate(
                                operation, checkpoint_label=checkpoint_label
                            )
                        )
                        alternate_page_restoration["target_rebinding"] = (
                            alternate_binding
                        )
                        if alternate_candidate is None:
                            alternate_ready = False
                        else:
                            cand = alternate_candidate
                            bbox = list(cand.get("bbox") or [0, 0, 0, 0])
                            alternate_ready = tag_candidate(
                                page,
                                bbox,
                                str(cand.get("eval_id") or ""),
                                allow_coordinate_fallback=False,
                            )

            alternate_before_png = b""
            alternate_before_s: Dict[str, Any] = {}
            alternate_control_before: Dict[str, Any] = {}
            checkpoint_target: Optional[Mapping[str, Any]] = None
            if alternate_ready:
                alternate_before_png, alternate_before_s, _alternate_before_g = capture_state(
                    page, clip
                )
                alternate_control_before = capture_slider_geometry(page, bbox, labels)
                live_candidates, _ = discover(page)
                named_checkpoint = _checkpoint_click_candidate(
                    live_candidates, str(spec.get("label") or "")
                )
                if named_checkpoint is not None:
                    candidate_bbox = named_checkpoint.get("bbox") or []
                    if len(candidate_bbox) == 4:
                        checkpoint_target = {
                            "eval_id": named_checkpoint.get("eval_id"),
                            "source": "contract_named_checkpoint_control",
                            "tag": named_checkpoint.get("tag"),
                            "id": named_checkpoint.get("name"),
                            "bbox": list(candidate_bbox),
                            "point": [
                                float(candidate_bbox[0]) + float(candidate_bbox[2]) / 2,
                                float(candidate_bbox[1]) + float(candidate_bbox[3]) / 2,
                            ],
                            "hit_test": named_checkpoint.get("hit_test"),
                            "listener_types": named_checkpoint.get("listener_types") or [],
                            "declared_label": str(spec.get("label") or ""),
                        }
                if checkpoint_target is None:
                    geometry_target = (
                        alternate_control_before.get("checkpoint_targets") or {}
                    ).get(str(spec.get("label") or ""))
                    if isinstance(geometry_target, Mapping):
                        checkpoint_target = geometry_target
            point = (checkpoint_target or {}).get("point") or []
            if (
                isinstance(checkpoint_target, Mapping)
                and checkpoint_target.get("hit_test") is True
                and isinstance(point, (list, tuple))
                and len(point) == 2
            ):
                alternate_error = None
                alternate_before_signature = _slider_state_signature(
                    alternate_before_s, alternate_control_before
                )
                try:
                    alternate_x, alternate_y = float(point[0]), float(point[1])
                    alternate_before_name = (
                        f"{_artifact_name(artifact_prefix, f'slider_checkpoint_{index}')}_alternate_before.png"
                    )
                    (out_dir / alternate_before_name).write_bytes(alternate_before_png)
                    action_timeline.append(
                        timeline_event(
                            "alternate_action_start",
                            state=alternate_before_s,
                            control=alternate_control_before,
                            checkpoint=str(spec.get("label") or ""),
                            note="physical click on the exact declared checkpoint after the drag did not reach it",
                        )
                    )
                    page.mouse.move(alternate_x, alternate_y)
                    page.mouse.down()
                    page.mouse.up()
                    page.wait_for_timeout(80)
                    alternate_png, alternate_s, alternate_g = capture_state(page, clip)
                    alternate_control_after = capture_slider_geometry(page, bbox, labels)
                    alternate_runtime_valid = bool(
                        int(alternate_s.get("errs") or 0)
                        <= int(alternate_before_s.get("errs") or 0)
                        and not _page_identity_changed(alternate_before_s, alternate_s)
                    )
                    alternate_state_signature = _slider_state_signature(
                        alternate_s, alternate_control_after
                    )
                    alternate_linked_state_changed = bool(
                        alternate_state_signature
                        and alternate_state_signature != alternate_before_signature
                    )
                    alternate_checkpoint_state_reached = bool(
                        alternate_runtime_valid
                        and (
                            _slider_checkpoint_reached(spec, alternate_control_after)
                            or alternate_linked_state_changed
                        )
                    )
                    alternate_after_name = (
                        f"{_artifact_name(artifact_prefix, f'slider_checkpoint_{index}')}_alternate_after.png"
                    )
                    (out_dir / alternate_after_name).write_bytes(alternate_png)
                    action_timeline.append(
                        timeline_event(
                            "alternate_action_end",
                            state=alternate_s,
                            control=alternate_control_after,
                            checkpoint=str(spec.get("label") or ""),
                            note=(
                                "alternate checkpoint state reached"
                                if alternate_checkpoint_state_reached
                                else "alternate checkpoint click did not reach the declared state"
                            ),
                        )
                    )
                except Exception as exc:
                    alternate_error = str(exc)[:220]
                    alternate_runtime_valid = False
                alternate_trigger = {
                    "action": "click",
                    "point": [round(float(point[0]), 1), round(float(point[1]), 1)],
                    "target": dict(checkpoint_target),
                    "runtime_valid": alternate_runtime_valid,
                    "checkpoint_state_reached": alternate_checkpoint_state_reached,
                    "linked_state_changed": alternate_linked_state_changed,
                    "page_restoration": alternate_page_restoration,
                    "shots": {
                        "before": alternate_before_name,
                        "after": alternate_after_name,
                    },
                    "action_error": alternate_error,
                    "note": (
                        "An exact declared checkpoint stop was physically clicked after the declared drag failed; "
                        "this evidence may prove state/semantics but does not satisfy the drag trigger."
                    ),
                }
            else:
                alternate_trigger = {
                    "action": "not_executed",
                    "point": [round(target_x, 1), round(target_y, 1)],
                    "runtime_valid": True,
                    "checkpoint_state_reached": False,
                    "linked_state_changed": False,
                    "page_restoration": alternate_page_restoration,
                    "shots": {"before": "", "after": ""},
                    "action_error": None,
                    "note": (
                        "Target page restoration failed before checkpoint fallback."
                        if not alternate_ready
                        else "No exact actionable checkpoint stop was found after the declared drag failed."
                    ),
                }
        action_timeline.extend(
            [
                timeline_event(
                    "feedback_observation",
                    state=primary_s,
                    control=primary_control,
                    checkpoint=str(spec.get("label") or ""),
                    note=(
                        "checkpoint accepted" if accepted
                        else "checkpoint not accepted by declared drag"
                    ),
                ),
                timeline_event(
                    "page_identity",
                    state=settled_s,
                    control=control_settled,
                    checkpoint=str(spec.get("label") or ""),
                ),
                timeline_event(
                    "runtime",
                    state=settled_s,
                    control=control_settled,
                    checkpoint=str(spec.get("label") or ""),
                    note="runtime valid" if runtime_valid else "runtime invalid",
                ),
            ]
        )
        name = _artifact_name(artifact_prefix, f"slider_checkpoint_{index}")
        before_name = f"{name}_before.png"
        mid_name = f"{name}_during_drag.png"
        after_name = f"{name}_after.png"
        settled_name = f"{name}_settled.png"
        (out_dir / before_name).write_bytes(before_png)
        (out_dir / mid_name).write_bytes(primary_png)
        (out_dir / after_name).write_bytes(after_png)
        (out_dir / settled_name).write_bytes(settled_png)
        if not drag_executed:
            pointer_policy = slider_pointer_steps(0)
        episode = {
            "name": name,
            "operation_id": operation_id or None,
            "declared_unit_id": unit_id or None,
            "strategy_id": strategy_id,
            "action": "slider",
            "origin": "contract",
            "declared_checkpoint": spec,
            "checkpoint_resolution_source": checkpoint_resolution_source,
            "checkpoint_activation": checkpoint_activation,
            "target": {
                "tag": cand.get("tag"), "role": cand.get("role"), "text": cand.get("text"),
                "name": cand.get("name"), "bbox": bbox, "why": cand.get("why"),
                "hit_test": cand.get("hit_test"), "covered_by": cand.get("covered_by"),
                "nav_like": _is_nav_like(cand), "area": _candidate_area(cand),
            },
            "pointer_path": {
                "start": [round(start_x, 1), round(start_y, 1)],
                "end": [round(target_x if drag_executed else start_x, 1), round(target_y if drag_executed else start_y, 1)],
                "steps": int(pointer_policy["actual_steps"]),
                "actor_policy": pointer_policy,
            },
            "control_before": control_before,
            "control_during_drag": primary_control,
            "control_after": control_after,
            "control_after_release": control_after,
            "control_settled": control_settled,
            "control_moved": control_moved,
            "handle_moved_px": round(handle_moved_px, 2),
            "started_at_checkpoint": started_at_checkpoint,
            "initial_state_observed": bool(started_at_checkpoint),
            "drag_executed": drag_executed,
            "drag_response_observed": drag_response_observed,
            "drag_capable_evidence": drag_capable,
            "drag_capability_inferred_before_action": checkpoint_drag_capable,
            "state_changed_before_release": bool(dom_changed or visual_changed or control_moved),
            "state_changed_only_after_release": release_checkpoint_state_reached,
            "checkpoint_label_visible": label_visible,
            "checkpoint_state_reached": checkpoint_state_reached,
            "state_signature": state_signature,
            "release_state_signature": release_state_signature,
            "terminal_state_signature": terminal_state_signature,
            "post_release_settled": post_release_settled,
            "post_release_samples": settle_samples,
            "navigation_after_release": navigation_after_release,
            "action_timeline": action_timeline,
            "event_delivery": event_delivery,
            "alternate_trigger": alternate_trigger,
            "alternate_page_restoration": alternate_page_restoration,
            "alternate_checkpoint_state_reached": alternate_checkpoint_state_reached,
            "alternate_state_signature": alternate_state_signature,
            "alternate_control_after": alternate_control_after,
            "alternate_linked_state_changed": alternate_linked_state_changed,
            "native_value_setter_fallback": native_value_setter_fallback,
            "responded": bool(
                dom_changed or visual_changed or control_moved
                or release_checkpoint_state_reached or vsf_delivered_response
            ),
            "runtime_valid": runtime_valid,
            "accepted_response": accepted,
            "delivery_mode": (
                "synthetic_value_set" if (vsf_delivered_response and not (
                    action_delivery_verified and checkpoint_state_reached and drag_response_observed
                )) else "physical_pointer_drag"
            ),
            "action_delivery_verified": action_delivery_verified,
            "new_error": not runtime_valid and not error,
            "action_error": error,
            "change_kind": "navigation" if navigation_after_release else ("in_page" if accepted else "none"),
            "in_page_responded": accepted,
            "physical_pointer_action": action_delivery_verified,
            "evidence": {
                "ambient_baseline_delta": round(ambient_delta, 4),
                "adjusted_pixel_delta": round(adjusted_delta, 4),
                "local_ambient_baseline_delta": round(local_ambient_delta, 4),
                "local_adjusted_pixel_delta": round(local_adjusted_delta, 4),
                "dom_text_changed": dom_changed,
                "linked_state_changed": _slider_state_signature(before_s, control_before)
                != (
                    release_state_signature
                    if release_checkpoint_state_reached
                    else state_signature
                ),
                "before_visible_text": str(before_s.get("visibleText") or "")[:1800],
                "mid_visible_text": str(primary_s.get("visibleText") or "")[:1800],
                "after_visible_text": str(after_s.get("visibleText") or "")[:1800],
                "settled_visible_text": str(settled_s.get("visibleText") or "")[:1800],
                "post_release_settled": post_release_settled,
                "post_release_samples": settle_samples,
                "navigation_after_release": navigation_after_release,
                "native_value_setter_fallback": native_value_setter_fallback,
                "event_delivery": event_delivery,
                "action_timeline": action_timeline,
            },
            "shots": {
                "before": before_name,
                "mid": mid_name,
                "after": after_name,
                "settled": settled_name,
                "alternate_before": alternate_before_name,
                "alternate_after": alternate_after_name,
            },
        }
        episodes.append(episode)
        outcomes.append(
            {
                "operation_id": operation_id or None,
                "unit_id": unit_id or None,
                "checkpoint": spec.get("label"),
                "fraction": target_fraction,
                "checkpoint_resolution_source": checkpoint_resolution_source,
                "control_moved": control_moved,
                "handle_moved_px": round(handle_moved_px, 2),
                "started_at_checkpoint": started_at_checkpoint,
                "initial_state_observed": bool(started_at_checkpoint),
                "drag_executed": drag_executed,
                "action_delivery_verified": action_delivery_verified,
                "drag_response_observed": drag_response_observed,
                "state_changed_before_release": bool(dom_changed or visual_changed or control_moved),
                "state_changed_only_after_release": release_checkpoint_state_reached,
                "checkpoint_label_visible": label_visible,
                "checkpoint_state_reached": checkpoint_state_reached,
                "state_signature": state_signature,
                "release_state_signature": release_state_signature,
                "terminal_state_signature": terminal_state_signature,
                "post_release_settled": post_release_settled,
                "post_release_samples": settle_samples,
                "navigation_after_release": navigation_after_release,
                "alternate_trigger": alternate_trigger,
                "alternate_page_restoration": alternate_page_restoration,
                "alternate_checkpoint_state_reached": alternate_checkpoint_state_reached,
                "alternate_state_signature": alternate_state_signature,
                "alternate_control_after": alternate_control_after,
                "alternate_linked_state_changed": alternate_linked_state_changed,
                "accepted_response": accepted,
                "runtime_valid": runtime_valid,
                "control_after": control_after,
                "control_settled": control_settled,
                "event_delivery": event_delivery,
                "episode": name,
                "terminal_status": "executed",
            }
        )
        previous_fraction = target_fraction
        mark_progress("checkpoint_complete", index, checkpoint_label)

    located = bool(cand)
    preparation_failures = [
        row
        for row in outcomes
        if row.get("terminal_status")
        in {
            "page_activation_unverified",
            "page_drifted_before_action",
            "slider_target_rebind_unresolved",
        }
    ]
    return {
        "strategy_id": strategy_id,
        "sampling_plan": {**((contract or {}).get("sampling_plan") or {}), "resolved_checkpoints": specs},
        "target_resolution_trace": {
            "strategy_id": strategy_id,
            "contract_location": (contract or {}).get("location"),
            "target_objects": (contract or {}).get("target_objects", []),
            "trigger": (contract or {}).get("trigger"),
            "declared_trigger_targets": (contract or {}).get("trigger_targets", []),
            "chosen_target": cand,
            "confidence": "high" if located else "low",
            "ranking_policy": "Prefer a visible native/ARIA slider, then resolve a custom track plus its live handle and declared tick positions; drag from the handle's current center.",
        },
        "per_declared_target_outcomes": [
            {
                "target": str(((contract or {}).get("trigger_targets") or ["slider"])[0]),
                "located": located,
                "action": "slider",
                "accepted_response": any(row.get("accepted_response") for row in outcomes),
                "runtime_valid": all(row.get("runtime_valid") for row in outcomes),
                "triggered_from_neutral_state": True,
                "terminal_status": (
                    "completed_with_checkpoint_preparation_failures"
                    if preparation_failures
                    else "executed"
                ),
                "checkpoint_preparation_failures": preparation_failures,
            }
        ],
        "checkpoint_outcomes": outcomes,
        "episodes": episodes,
        "operation_budget": {
            "policy": (
                "exact_declared_operations"
                if exact_operations
                else "one_drag_episode_per_declared_checkpoint"
            ),
            "declared_unit_count": len(specs),
            "explicit_lifecycle_action_count": 0,
            "maximum_action_episode_count": len(specs),
            "observed_action_episode_count": len(episodes),
            "within_budget": len(episodes) <= len(specs),
        },
    }


def _checkpoint_key(value: str) -> str:
    compact = re.sub(r"\s+", "", str(value or "").lower())
    return re.sub(
        r"(?<!\d)0?(\d{1,2}):(\d{2})(?!\d)",
        lambda match: f"{int(match.group(1))}:{match.group(2)}",
        compact,
    )


def _checkpoint_click_candidate(candidates: List[Dict[str, Any]], label: str) -> Optional[Dict[str, Any]]:

    needle = _checkpoint_key(label)
    expected_numeric = _numeric_checkpoint(label)
    matches = []
    for candidate in candidates:
        if (
            candidate.get("type") != "click"
            or _is_nav_like(candidate)
            or candidate.get("hit_test") is not True
        ):
            continue
        text = str(candidate.get("text") or "")
        name = str(candidate.get("name") or "")
        blob = _checkpoint_key(f"{text} {name}")
        numeric_match = False
        if expected_numeric is not None:
            observed_numbers = [
                value
                for value in (_numeric_checkpoint(text), _numeric_checkpoint(name))
                if value is not None
            ]
            numeric_match = any(
                abs(value - expected_numeric) <= 1e-6 for value in observed_numbers
            )
        textual_match = bool(
            needle
            and (
                needle == _checkpoint_key(text)
                or needle == _checkpoint_key(name)
                or (expected_numeric is None and needle in blob)
            )
        )
        if numeric_match or textual_match:
            normalized_name = name.lower()
            tag = str(candidate.get("tag") or "").lower()
            role = str(candidate.get("role") or "").lower()
            listeners = {str(value).lower() for value in candidate.get("listener_types") or []}
            actionable = bool(
                {"click", "pointerdown", "mousedown", "touchstart"} & listeners
                or tag in {"button", "input"}
                or role in {"button", "tab", "radio", "option"}
                or candidate.get("why") in {"onclick-handler", "runtime-listener"}
            )
            if not actionable:
                continue
            exact_own_label = bool(
                needle
                and needle
                in {
                    _checkpoint_key(text),
                    _checkpoint_key(name),
                }
            )
            matches.append(
                (
                    0 if exact_own_label else 1,
                    0 if tag in {"button", "input"} or role in {"button", "tab", "radio"} else 1,
                    0 if "click" in listeners else 1,
                    0 if re.search(r"tab|step|checkpoint|time|state", normalized_name) else 1,
                    0 if candidate.get("active_like") else 1,
                    _candidate_area(candidate),
                    candidate,
                )
            )
    return sorted(matches, key=lambda row: row[:-1])[0][-1] if matches else None


def run_slider_tick_diagnostics(
    page,
    clip: Dict[str, int],
    candidates: List[Dict[str, Any]],
    out_dir: Path,
    *,
    strategy_id: str,
    contract: Optional[Dict[str, Any]],
    artifact_prefix: str,
) -> Dict[str, Any]:

    specs = _checkpoint_specs(contract)
    outcomes: List[Dict[str, Any]] = []
    operation_plan = (contract or {}).get("operation_plan") or {}
    operations = [
        dict(row)
        for row in operation_plan.get("operations") or []
        if isinstance(row, Mapping)
    ]
    operations_by_checkpoint = {
        str(row.get("checkpoint") or row.get("unit_label") or ""): row
        for row in operations
    }
    for index, spec in enumerate(specs, start=1):
        label = str(spec.get("label") or "")
        operation = operations_by_checkpoint.get(label) or {}
        outcomes.append(
            {
                "unit_id": str(operation.get("unit_id") or f"checkpoint-{index}"),
                "operation_id": str(operation.get("operation_id") or f"operation-{index}"),
                "checkpoint": label,
                "fraction": spec.get("fraction"),
                "control_moved": False,
                "started_at_checkpoint": False,
                "checkpoint_state_reached": False,
                "state_signature": "",
                "alternate_trigger": {"action": "not_executed"},
                "alternate_checkpoint_state_reached": False,
                "alternate_state_signature": "",
                "alternate_linked_state_changed": False,
                "accepted_response": False,
                "runtime_valid": True,
                "episode": None,
                "terminal_status": "target_absent_confirmed",
            }
        )

    return {
        "strategy_id": strategy_id,
        "sampling_plan": {**((contract or {}).get("sampling_plan") or {}), "resolved_checkpoints": specs},
        "target_resolution_trace": {
            "strategy_id": strategy_id,
            "contract_location": (contract or {}).get("location"),
            "target_objects": (contract or {}).get("target_objects", []),
            "trigger": (contract or {}).get("trigger"),
            "declared_trigger_targets": (contract or {}).get("trigger_targets", []),
            "chosen_target": None,
            "confidence": "high",
            "resolution_status": "confirmed_no_actionable_candidate",
            "ranking_policy": "No slider was eligible. Undeclared checkpoint controls are never operated.",
            "search_coverage": {
                "page_accessible": True,
                "dom_aria_text_candidates": True,
                "event_listener_inventory": True,
                "bbox_cursor_hit_test": True,
                "source_behavior_inventory": True,
                "visual_surface_inventory": True,
                "locator_completed_without_error": True,
                "unknown_visual_surface_present": False,
                "source_behavior_present": False,
                "exhaustive_for_confirmed_absence": True,
            },
        },
        "per_declared_target_outcomes": [
            {
                "target": str(((contract or {}).get("trigger_targets") or ["slider"])[0]),
                "located": False,
                "action": "slider",
                "accepted_response": False,
                "runtime_valid": all(row.get("runtime_valid", True) for row in outcomes),
                "triggered_from_neutral_state": False,
                "terminal_status": "target_absent_confirmed",
            }
        ],
        "checkpoint_outcomes": outcomes,
        "episodes": [],
        "operation_budget": {
            "policy": "exact_declared_operations",
            "declared_unit_count": len(specs),
            "explicit_lifecycle_action_count": 0,
            "maximum_action_episode_count": len(specs),
            "observed_action_episode_count": 0,
            "within_budget": True,
        },
    }


def _hover_motion_response_inventory(page) -> List[Dict[str, Any]]:
    return list(page.evaluate(
        r"""() => {
          const active=document.querySelector('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]')
            || [...document.querySelectorAll('.slide,[data-slide],section')].find(el=>{
              const s=getComputedStyle(el),r=el.getBoundingClientRect();
              return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>0.02&&r.width>10&&r.height>10;
            }) || document.body;
          const visible=el=>{
            const s=getComputedStyle(el),r=el.getBoundingClientRect();
            return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>0.02
              &&r.width>4&&r.height>4&&r.bottom>0&&r.right>0&&r.top<innerHeight&&r.left<innerWidth;
          };
          const bbox=el=>{const r=el.getBoundingClientRect();return [Math.round(r.x),Math.round(r.y),Math.round(r.width),Math.round(r.height)];};
          const rows=[];
          for(const el of active.querySelectorAll('*')){
            if(rows.length>=220||!visible(el)||/^(script|style|link|meta)$/i.test(el.tagName)) continue;
            const text=(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim();
            if(text.length<2||text.length>260||el.children.length>8) continue;
            const r=el.getBoundingClientRect();
            if(r.width*r.height>500000) continue;
            window.__dynamicEvalCandidateSeq=(window.__dynamicEvalCandidateSeq||0)+1;
            const evalId=el.getAttribute('data-eval-candidate')||String(window.__dynamicEvalCandidateSeq);
            el.setAttribute('data-eval-candidate',evalId);
            const top=document.elementFromPoint(
              Math.min(innerWidth-1,Math.max(0,r.left+r.width/2)),
              Math.min(innerHeight-1,Math.max(0,r.top+r.height/2))
            );
            rows.push({
              type:'visual', why:'hover-motion-response-inventory', tag:el.tagName.toLowerCase(),
              role:el.getAttribute('role')||'', text:text.slice(0,160),
              name:`${el.id||''} ${typeof el.className==='string'?el.className:''} ${el.getAttribute('aria-label')||''}`.trim().slice(0,200),
              context:((el.parentElement&&el.parentElement.innerText)||'').replace(/\s+/g,' ').trim().slice(0,360),
              listener_types:(el.getAttribute('data-eval-listeners')||'').split(/\s+/).filter(Boolean),
              eval_id:evalId, bbox:bbox(el), cursor:getComputedStyle(el).cursor||'',
              hit_test:!!top&&(top===el||el.contains(top)), covered_by:null, active_like:false,
              semantic_root_key:`response|${evalId}`, semantic_root_bbox:bbox(el)
            });
          }
          return rows;
        }"""
    ) or [])


def _hover_motion_candidate_projection(
    candidate: Dict[str, Any],
    *,
    target: str,
    role: str,
    rank: int,
    relationship: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "rank": rank,
        "candidate_id": candidate.get("eval_id"),
        "type": candidate.get("type"),
        "tag": candidate.get("tag"),
        "role": candidate.get("role"),
        "text": candidate.get("text"),
        "name": candidate.get("name"),
        "context_preview": str(candidate.get("context") or "")[:240],
        "bbox": candidate.get("bbox"),
        "listener_types": candidate.get("listener_types") or [],
        "cursor": candidate.get("cursor"),
        "hit_test": candidate.get("hit_test"),
        "nav_like": _is_nav_like(candidate),
        "why": candidate.get("why"),
        "match_kind": _candidate_target_match_kind(candidate, target, action="hover"),
        "action_affinity": _candidate_action_affinity(candidate, "hover"),
        "own_label_match": _candidate_own_text_matches_declared_target(candidate, target),
        "binding_role": role,
        "trigger_local_relationship": relationship or {},
    }


def _hover_motion_normalized_label(value: str) -> str:
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", value.lower())


def _hover_motion_response_channel_plan(
    trigger_targets: List[str],
    response_targets: List[str],
) -> Tuple[str, Dict[str, List[str]]]:
    if len(trigger_targets) == len(response_targets):
        assigned: Dict[str, List[str]] = {}
        used: set[str] = set()
        for trigger_target in trigger_targets:
            trigger_label = _hover_motion_normalized_label(trigger_target)
            matches = [
                response_target
                for response_target in response_targets
                if trigger_label
                and trigger_label in _hover_motion_normalized_label(response_target)
            ]
            if len(matches) != 1 or matches[0] in used:
                break
            assigned[trigger_target] = matches
            used.add(matches[0])
        if len(assigned) == len(trigger_targets):
            return "trigger_named_response", assigned
    return "shared_positive_channels", {
        trigger_target: list(response_targets) for trigger_target in trigger_targets
    }


def _hover_motion_candidate_relationships(
    page,
    anchor: Optional[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    anchor_id = str((anchor or {}).get("eval_id") or "")
    candidate_ids = [str(candidate.get("eval_id") or "") for candidate in candidates]
    if not anchor_id or not any(candidate_ids):
        return {}
    rows = page.evaluate(
        r"""({anchorId,candidateIds}) => {
          const byId=id=>[...document.querySelectorAll('[data-eval-candidate]')]
            .filter(el=>el.getAttribute('data-eval-candidate')===id);
          const anchorRows=byId(anchorId); if(anchorRows.length!==1)return [];
          const anchor=anchorRows[0], ar=anchor.getBoundingClientRect();
          const ancestors=el=>{const rows=[];let node=el;while(node){rows.push(node);node=node.parentElement;}return rows;};
          const anchorAncestors=new Set(ancestors(anchor));
          const result=[];
          for(const candidateId of candidateIds){
            const matches=byId(candidateId); if(matches.length!==1)continue;
            const candidate=matches[0], cr=candidate.getBoundingClientRect();
            const common=ancestors(candidate).find(node=>anchorAncestors.has(node));
            const rr=common?common.getBoundingClientRect():null;
            const pageLike=!!common&&(common===document.body||common===document.documentElement
              ||common.matches('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]'));
            const dx=(ar.left+ar.width/2)-(cr.left+cr.width/2);
            const dy=(ar.top+ar.height/2)-(cr.top+cr.height/2);
            result.push({
              candidate_id:candidateId,
              common_ancestor_tag:common?common.tagName.toLowerCase():'',
              common_ancestor_page_like:pageLike,
              common_ancestor_area:rr?Math.round(rr.width*rr.height):null,
              center_distance_px:Math.round(Math.hypot(dx,dy)),
              candidate_inside_trigger:anchor.contains(candidate),
              trigger_inside_candidate:candidate.contains(anchor)
            });
          }
          return result;
        }""",
        {"anchorId": anchor_id, "candidateIds": candidate_ids},
    )
    return {
        str(row.get("candidate_id") or ""): dict(row)
        for row in rows or []
        if row.get("candidate_id")
    }


def _hover_motion_composite_binding(
    page,
    *,
    members: List[Tuple[str, Dict[str, Any]]],
    role: str,
    page_identity: Dict[str, Any],
) -> Dict[str, Any]:
    member_bindings = []
    for declared_target, candidate in members:
        frozen = _freeze_hover_motion_selector(page, candidate)
        member_bindings.append(
            {
                "declared_target": declared_target,
                "candidate_id": candidate.get("eval_id"),
                "selector_binding": frozen,
            }
        )
    if not members or any(not row["selector_binding"].get("valid") for row in member_bindings):
        return {
            "valid": False,
            "role": role,
            "error": "composite_member_selector_freeze_failed",
            "members": member_bindings,
        }
    page_box = page_identity.get("bbox") or [0, 0, 0, 0]
    page_area = (
        float(page_box[2]) * float(page_box[3])
        if isinstance(page_box, Sequence) and len(page_box) == 4
        else 0.0
    )

    def candidate_area(row: Tuple[str, Dict[str, Any]]) -> float:
        box = row[1].get("bbox") or [0, 0, 0, 0]
        if not isinstance(box, Sequence) or len(box) != 4:
            return 0.0
        return max(0.0, float(box[2])) * max(0.0, float(box[3]))


    specific_members = [
        row for row in members if not page_area or candidate_area(row) / page_area <= 0.35
    ]
    clip_members = specific_members or members
    eval_ids = list(
        dict.fromkeys(str(candidate.get("eval_id") or "") for _target, candidate in clip_members)
    )
    composite = dict(page.evaluate(
        r"""evalIds => {
          const byId=id=>[...document.querySelectorAll('[data-eval-candidate]')]
            .filter(el=>el.getAttribute('data-eval-candidate')===id);
          const elements=[];
          for(const id of evalIds){const rows=byId(id);if(rows.length!==1)return {valid:false,error:'member_not_unique',candidate_id:id,count:rows.length};elements.push(rows[0]);}
          const ancestors=el=>{const rows=[];let node=el;while(node){rows.push(node);node=node.parentElement;}return rows;};
          let common=elements[0];
          const otherSets=elements.slice(1).map(el=>new Set(ancestors(el)));
          while(common&&otherSets.some(rows=>!rows.has(common)))common=common.parentElement;
          const boxes=elements.map(el=>el.getBoundingClientRect());
          const union={
            x:Math.min(...boxes.map(r=>r.left)),y:Math.min(...boxes.map(r=>r.top)),
            right:Math.max(...boxes.map(r=>r.right)),bottom:Math.max(...boxes.map(r=>r.bottom))
          };
          union.width=union.right-union.x; union.height=union.bottom-union.y;
          const unique=selector=>{try{return document.querySelectorAll(selector).length===1;}catch(_){return false;}};
          const stable=element=>{
            if(!element)return '';
            if(element.id){const selector=`#${CSS.escape(element.id)}`;if(unique(selector))return selector;}
            for(const attr of ['data-slide','data-page','data-index','data-target','data-action','data-key','data-field','data-f','aria-label']){
              const value=element.getAttribute(attr);if(value==null||value==='')continue;
              const selector=`${element.tagName.toLowerCase()}[${attr}=${JSON.stringify(value)}]`;if(unique(selector))return selector;
            }
            return '';
          };
          const structural=element=>{
            let selector=stable(element);if(selector)return selector;
            const root=element.closest('.slide,[data-slide],section')||document.body;
            const rootSelector=stable(root)||'body';const parts=[];let node=element;
            while(node&&node!==root&&node.parentElement){
              const siblings=[...node.parentElement.children].filter(s=>s.tagName===node.tagName);
              parts.unshift(`${node.tagName.toLowerCase()}:nth-of-type(${siblings.indexOf(node)+1})`);node=node.parentElement;
            }
            return [rootSelector,...parts].join(' > ');
          };
          const cr=common&&common.getBoundingClientRect();const style=common&&getComputedStyle(common);
          const commonVisible=!!common&&style.display!=='none'&&style.visibility!=='hidden'
            &&Number(style.opacity||'1')>0.02&&cr.width>2&&cr.height>2;
          const pageLike=!!common&&(common===document.body||common===document.documentElement
            ||common.matches('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]'));
          const commonArea=cr?cr.width*cr.height:Infinity;const unionArea=union.width*union.height;
          const useContainer=commonVisible&&!pageLike&&commonArea<=innerWidth*innerHeight*0.55
            &&commonArea<=Math.max(60000,unionArea*6);
          const selector=useContainer?structural(common):'';
          return {
            valid:useContainer?unique(selector):true,
            mode:useContainer?'common_visible_semantic_container':'union_members',
            selector,
            common_ancestor:{tag:common?common.tagName.toLowerCase():'',page_like:pageLike,bbox:cr?[cr.x,cr.y,cr.width,cr.height]:null},
            union_bbox:[union.x,union.y,union.width,union.height]
          };
        }""",
        eval_ids,
    ) or {})
    clip_mode = (
        "container"
        if composite.get("mode") == "common_visible_semantic_container" and len(clip_members) == 1
        else "union_members"
    )
    selector = str(composite.get("selector") or page_identity.get("selector") or "")
    valid = bool(composite.get("valid") and selector and page_identity.get("valid"))
    return {
        "valid": valid,
        "role": role,
        "selection_tier": composite.get("mode"),
        "confidence": "high" if valid else "low",
        "selector_binding": {
            "valid": valid,
            "selector": selector,
            "member_selectors": list(
                dict.fromkeys(
                    str(row["selector_binding"].get("selector") or "")
                    for row in member_bindings
                    if any(
                        str(candidate.get("eval_id") or "")
                        == str(row.get("candidate_id") or "")
                        for _target, candidate in clip_members
                    )
                    if row["selector_binding"].get("selector")
                )
            ),
            "clip_mode": clip_mode,
            "bbox": composite.get("common_ancestor", {}).get("bbox")
            if clip_mode == "container"
            else composite.get("union_bbox"),
        },
        "members": member_bindings,
        "clip_members": [
            str(candidate.get("eval_id") or "") for _target, candidate in clip_members
        ],
        "broad_members_excluded_from_clip": [
            str(candidate.get("eval_id") or "")
            for _target, candidate in members
            if candidate not in [row[1] for row in clip_members]
        ],
        "common_ancestor": composite.get("common_ancestor"),
        "union_bbox": composite.get("union_bbox"),
        **({"error": composite.get("error") or "composite_selector_unresolved"} if not valid else {}),
    }


def _freeze_hover_motion_selector(page, candidate: Dict[str, Any]) -> Dict[str, Any]:
    eval_id = str(candidate.get("eval_id") or "")
    if not eval_id:
        return {"valid": False, "error": "candidate_missing_eval_id"}
    raw = page.evaluate(
        r"""evalId => {
          const matches=[...document.querySelectorAll('[data-eval-candidate]')]
            .filter(el=>el.getAttribute('data-eval-candidate')===evalId);
          if(matches.length!==1) return {valid:false,error:'candidate_eval_id_not_unique',count:matches.length};
          const el=matches[0];
          const unique=selector=>{try{return document.querySelectorAll(selector).length===1;}catch(_){return false;}};
          const stable=element=>{
            if(element.id){const selector=`#${CSS.escape(element.id)}`;if(unique(selector))return selector;}
            for(const attr of ['data-slide','data-page','data-index','data-target','data-action','data-key','data-field','data-f','aria-label']){
              const value=element.getAttribute(attr); if(value==null||value==='')continue;
              const selector=`${element.tagName.toLowerCase()}[${attr}=${JSON.stringify(value)}]`;
              if(unique(selector))return selector;
            }
            return '';
          };
          let selector=stable(el);
          if(!selector){
            const root=el.closest('.slide,[data-slide],section')||document.body;
            const rootSelector=stable(root)||'body';
            const parts=[]; let node=el;
            while(node&&node!==root&&node.parentElement){
              const siblings=[...node.parentElement.children].filter(s=>s.tagName===node.tagName);
              parts.unshift(`${node.tagName.toLowerCase()}:nth-of-type(${siblings.indexOf(node)+1})`);
              node=node.parentElement;
            }
            selector=[rootSelector,...parts].join(' > ');
          }
          const rect=el.getBoundingClientRect();
          return {
            valid:unique(selector), selector,
            count:(()=>{try{return document.querySelectorAll(selector).length;}catch(_){return 0;}})(),
            bbox:[rect.x,rect.y,rect.width,rect.height],
            element:{tag:el.tagName.toLowerCase(),id:el.id||'',text:(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim().slice(0,160)}
          };
        }""",
        eval_id,
    )
    result = dict(raw or {})
    coordinate = candidate.get("visual_coordinate")
    bbox = result.get("bbox") or []
    if isinstance(coordinate, list) and len(coordinate) == 2 and len(bbox) == 4:
        result["target_position"] = [
            round(float(coordinate[0]) - float(bbox[0]), 3),
            round(float(coordinate[1]) - float(bbox[1]), 3),
        ]
    return result


def _hover_motion_page_identity_binding(page) -> Dict[str, Any]:
    return dict(page.evaluate(
        r"""() => {
          let rows=[...document.querySelectorAll('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]')];
          if(rows.length!==1){
            rows=[...document.querySelectorAll('.slide,[data-slide],section')].filter(el=>{
              const s=getComputedStyle(el),r=el.getBoundingClientRect();
              return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>0.02&&r.width>100&&r.height>100;
            });
          }
          if(rows.length!==1)return {valid:false,error:'active_page_identity_not_unique',count:rows.length};
          const el=rows[0];
          const unique=selector=>{try{return document.querySelectorAll(selector).length===1;}catch(_){return false;}};
          let identity='',selector='';
          if(el.getAttribute('data-slide')){identity=`data-slide:${el.getAttribute('data-slide')}`;selector=`${el.tagName.toLowerCase()}[data-slide=${JSON.stringify(el.getAttribute('data-slide'))}]`;}
          else if(el.getAttribute('data-page')){identity=`data-page:${el.getAttribute('data-page')}`;selector=`${el.tagName.toLowerCase()}[data-page=${JSON.stringify(el.getAttribute('data-page'))}]`;}
          else if(el.getAttribute('data-index')){identity=`data-index:${el.getAttribute('data-index')}`;selector=`${el.tagName.toLowerCase()}[data-index=${JSON.stringify(el.getAttribute('data-index'))}]`;}
          else if(el.id){identity=`id:${el.id}`;selector=`#${CSS.escape(el.id)}`;}
          const r=el.getBoundingClientRect();
          return {valid:!!identity&&unique(selector),identity,selector,count:selector&&unique(selector)?1:0,bbox:[r.x,r.y,r.width,r.height]};
        }"""
    ) or {})


def _hover_motion_action_by_visible_label(
    page,
    candidates: List[Dict[str, Any]],
    target: str,
) -> Optional[Dict[str, Any]]:


    candidate_ids = [
        str(candidate.get("eval_id") or "")
        for candidate in candidates
        if candidate.get("hit_test") is not False
        and _candidate_action_affinity(candidate, "hover") >= 3
        and candidate.get("eval_id")
    ]
    if not candidate_ids or not target.strip():
        return None
    try:
        matched_ids = page.evaluate(
            r"""({candidateIds,target}) => {
          const norm=value=>String(value||'').normalize('NFKC').toLowerCase()
            .replace(/[\s\p{P}\p{S}]+/gu,'');
          const wanted=norm(target);
          const active=[...document.querySelectorAll('.slide.active,section.active,[data-slide].active,[aria-hidden="false"][data-slide]')];
          const root=active.length===1?active[0]:document.body;
          const labels=[...root.querySelectorAll('*')].filter(el=>{
            if(el.children.length>0 && !['text','tspan'].includes(el.tagName.toLowerCase()))return false;
            const text=norm(el.textContent||'');
            if(text!==wanted)return false;
            const r=el.getBoundingClientRect(),s=getComputedStyle(el);
            return s.display!=='none'&&s.visibility!=='hidden'&&Number(s.opacity||'1')>.02&&r.width>1&&r.height>1;
          });
          const rows=[];
          for(const id of candidateIds){
            const matches=[...document.querySelectorAll('[data-eval-candidate]')]
              .filter(el=>el.getAttribute('data-eval-candidate')===id);
            if(matches.length!==1)continue;
            const el=matches[0],r=el.getBoundingClientRect();
            const inside=labels.filter(label=>{
              const b=label.getBoundingClientRect(),x=b.left+b.width/2,y=b.top+b.height/2;
              return x>=r.left&&x<=r.right&&y>=r.top&&y<=r.bottom;
            });
            if(inside.length)rows.push({id,area:r.width*r.height,labelCount:inside.length});
          }
          return rows.sort((a,b)=>a.area-b.area||b.labelCount-a.labelCount).map(row=>row.id);
        }""",
            {"candidateIds": candidate_ids, "target": target},
        )
    except Exception:
        return None
    if not matched_ids:
        return None
    by_id = {str(candidate.get("eval_id") or ""): candidate for candidate in candidates}
    best = by_id.get(str(matched_ids[0]))
    if best is None:
        return None
    if len(matched_ids) > 1:
        first_area = _candidate_area(best)
        second = by_id.get(str(matched_ids[1]))
        if second is not None and first_area >= _candidate_area(second) * 0.9:
            return None
    return best


def _resolve_hover_motion_named_candidate(
    page,
    *,
    target: str,
    role: str,
    candidates: List[Dict[str, Any]],
    contract: Optional[Dict[str, Any]],
    out_dir: Path,
    artifact_prefix: str,
    anchor_candidate: Optional[Dict[str, Any]] = None,
    anchor_target: str = "",
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    matches = _declared_target_candidates(candidates, target, action="hover")
    relationships = _hover_motion_candidate_relationships(page, anchor_candidate, matches)
    if anchor_candidate is not None:
        matches.sort(
            key=lambda candidate: (
                0 if _candidate_own_text_matches_declared_target(candidate, target) else 1,
                1
                if relationships.get(str(candidate.get("eval_id") or ""), {}).get(
                    "common_ancestor_page_like", True
                )
                else 0,
                relationships.get(str(candidate.get("eval_id") or ""), {}).get(
                    "common_ancestor_area"
                )
                or float("inf"),
                relationships.get(str(candidate.get("eval_id") or ""), {}).get(
                    "center_distance_px"
                )
                or float("inf"),
                _candidate_area(candidate),
            )
        )
    ranking = [
        _hover_motion_candidate_projection(
            candidate,
            target=target,
            role=role,
            rank=index,
            relationship=relationships.get(str(candidate.get("eval_id") or "")),
        )
        for index, candidate in enumerate(matches[:24], start=1)
    ]
    normalized_target = _hover_motion_normalized_label(target)
    literal_exact = [
        candidate
        for candidate in matches
        if normalized_target
        and normalized_target
        in {
            _hover_motion_normalized_label(str(candidate.get("text") or "")),
            _hover_motion_normalized_label(str(candidate.get("name") or "")),
        }
        and (role != "trigger" or _candidate_action_affinity(candidate, "hover") >= 3)
        and (role != "trigger" or candidate.get("hit_test") is not False)
    ]
    own_label_exact = [
        candidate
        for candidate in matches
        if _candidate_own_text_matches_declared_target(candidate, target)
        and (role != "trigger" or _candidate_action_affinity(candidate, "hover") >= 3)
        and (role != "trigger" or candidate.get("hit_test") is not False)
    ]
    chosen = literal_exact[0] if len(literal_exact) == 1 else (
        own_label_exact[0] if len(own_label_exact) == 1 else None
    )
    selection_tier = (
        "unique_literal_own_label"
        if len(literal_exact) == 1
        else "unique_exact_own_label"
        if chosen is not None
        else "bounded_locator"
    )
    if chosen is None and role == "trigger":
        chosen = _hover_motion_action_by_visible_label(page, matches or candidates, target)
        if chosen is not None:
            selection_tier = "visible_label_inside_action_hit_region"
    exact_candidates = list(dict.fromkeys(id(candidate) for candidate in [*literal_exact, *own_label_exact]))
    if chosen is None and anchor_candidate is not None and exact_candidates:
        local_exact = [
            candidate
            for candidate in matches
            if id(candidate) in exact_candidates
            and not relationships.get(str(candidate.get("eval_id") or ""), {}).get(
                "common_ancestor_page_like", True
            )
        ]
        if local_exact:
            best = local_exact[0]
            best_relation = relationships.get(str(best.get("eval_id") or ""), {})
            runner_up = local_exact[1] if len(local_exact) > 1 else None
            runner_up_relation = relationships.get(str((runner_up or {}).get("eval_id") or ""), {})
            best_area = float(best_relation.get("common_ancestor_area") or float("inf"))
            runner_up_area = float(runner_up_relation.get("common_ancestor_area") or float("inf"))
            if runner_up is None or best_area < runner_up_area * 0.72:
                chosen = best
                selection_tier = "unique_trigger_local_exact_channel"
    locator_trace: Dict[str, Any] = {"status": "not_needed"}
    if chosen is None:
        locator_contract = {
            **(contract or {}),
            "location": f"{role} binding for {target} near {anchor_target}" if anchor_target else f"{role} binding for {target}",
        }
        chosen, locator_trace = _bounded_model_target(
            page,
            target=f"{target} near {anchor_target}" if anchor_target else target,
            action="hover",
            candidates=matches or candidates,
            contract=locator_contract,
            out_dir=out_dir,
            artifact_prefix=f"{artifact_prefix}_{role}",
        )
        confidence = str((locator_trace.get("decision") or {}).get("confidence") or "low")
        if chosen is None or confidence != "high":
            chosen = None
            selection_tier = "unresolved"
    selector_binding = _freeze_hover_motion_selector(page, chosen) if chosen is not None else {"valid": False}
    if chosen is not None and not selector_binding.get("valid"):
        chosen = None
        selection_tier = "selector_freeze_failed"
    return chosen, {
        "declared_target": target,
        "binding_role": role,
        "anchor_target": anchor_target or None,
        "anchor_candidate_id": (anchor_candidate or {}).get("eval_id"),
        "candidate_count": len(candidates),
        "matched_candidate_count": len(matches),
        "ranked_candidates": ranking,
        "selection_tier": selection_tier,
        "selected_candidate": (
            _hover_motion_candidate_projection(
                chosen,
                target=target,
                role=role,
                rank=1,
                relationship=relationships.get(str(chosen.get("eval_id") or "")),
            )
            if chosen is not None
            else None
        ),
        "confidence": "high" if chosen is not None else "low",
        "bounded_locator": locator_trace,
        "selector_binding": selector_binding,
        "resolved": chosen is not None,
    }


def _hover_motion_ambient_binding(
    page,
    candidates: List[Dict[str, Any]],
    occupied: List[Dict[str, Any]],
    page_identity: Dict[str, Any],
) -> Dict[str, Any]:
    occupied_boxes = [row.get("bbox") or [] for row in occupied]

    def overlap_area(left: List[Any], right: List[Any]) -> float:
        if len(left) != 4 or len(right) != 4:
            return 0.0
        return max(0.0, min(float(left[0]) + float(left[2]), float(right[0]) + float(right[2])) - max(float(left[0]), float(right[0]))) * max(
            0.0,
            min(float(left[1]) + float(left[3]), float(right[1]) + float(right[3])) - max(float(left[1]), float(right[1])),
        )

    rows = []
    occupied_ids = {str(row.get("eval_id") or "") for row in occupied}
    for candidate in candidates:
        bbox = candidate.get("bbox") or []
        if str(candidate.get("eval_id") or "") in occupied_ids or _is_nav_like(candidate) or len(bbox) != 4:
            continue
        area = max(0.0, float(bbox[2])) * max(0.0, float(bbox[3]))
        if area < 400 or area > 180_000:
            continue
        overlap = sum(overlap_area(bbox, occupied_bbox) for occupied_bbox in occupied_boxes)
        rows.append((overlap > 0, overlap, abs(area - 12_000), candidate))
    rows.sort(key=lambda row: row[:3])
    ranked = [
        {
            "rank": index,
            "candidate_id": row[3].get("eval_id"),
            "bbox": row[3].get("bbox"),
            "text": row[3].get("text"),
            "overlap_px": round(float(row[1]), 3),
        }
        for index, row in enumerate(rows[:12], start=1)
    ]
    if rows and not rows[0][0]:
        candidate = rows[0][3]
        selector = _freeze_hover_motion_selector(page, candidate)
        if selector.get("valid"):
            return {
                "valid": True,
                "selection_tier": "non_overlapping_inventory_candidate",
                "confidence": "high",
                "ranked_candidates": ranked,
                "selected_candidate": candidate,
                "selector_binding": selector,
            }
    if page_identity.get("valid"):
        return {
            "valid": True,
            "selection_tier": "page_identity_surface_conservative_fallback",
            "confidence": "high",
            "ranked_candidates": ranked,
            "selected_candidate": None,
            "selector_binding": {
                "valid": True,
                "selector": page_identity.get("selector"),
                "bbox": page_identity.get("bbox"),
            },
        }
    return {
        "valid": False,
        "selection_tier": "unresolved",
        "confidence": "low",
        "ranked_candidates": ranked,
        "selected_candidate": None,
        "selector_binding": {"valid": False},
    }


def _hover_motion_is_complement_reference(target: str) -> bool:
    normalized = _hover_motion_normalized_label(target)
    return any(
        token in normalized
        for token in ("其他", "其它", "其余", "别的", "other", "remaining", "rest")
    )


def _hover_motion_action_timeline(evidence: Dict[str, Any]) -> Dict[str, Any]:
    events: List[Dict[str, Any]] = []
    for target in evidence.get("targets", []) or []:
        target_id = str(target.get("target_id") or "")
        runs = [target.get("ambient_baseline_run") or {}] + list(target.get("hover_runs") or [])
        for run in runs:
            run_kind = str(run.get("run_kind") or "")
            run_index = run.get("run_index")
            objective = run.get("objective_trace") or {}
            response_ratios = objective.get("response_changed_pixel_ratio_from_before") or {}
            ambient_ratios = objective.get("ambient_changed_pixel_ratio_from_before") or {}
            runtime = run.get("runtime") or {}
            for sample in run.get("samples", []) or []:
                identity = sample.get("page_identity") or {}
                events.append(
                    {
                        "t_rel_s": (
                            round(float(sample["trace_relative_time_ms"]) / 1000.0, 3)
                            if sample.get("trace_relative_time_ms") is not None
                            else None
                        ),
                        "phase": sample.get("phase"),
                        "target": target_id,
                        "run_kind": run_kind,
                        "run_index": run_index,
                        "real_hover": run_kind == "hover",
                        "response_changed_pixel_ratio": response_ratios.get(sample.get("phase")),
                        "ambient_changed_pixel_ratio": ambient_ratios.get(sample.get("phase")),
                        "page_identity": {
                            "observed": identity.get("observed"),
                            "matches": identity.get("matches"),
                            "identity_key": identity.get("identity_key"),
                        },
                        "runtime_valid": runtime.get("valid"),
                    }
                )
            for runtime_event in runtime.get("events", []) or []:
                events.append(
                    {
                        "t_rel_s": (
                            round(float(runtime_event["trace_relative_time_ms"]) / 1000.0, 3)
                            if runtime_event.get("trace_relative_time_ms") is not None
                            else None
                        ),
                        "phase": "runtime_event",
                        "target": target_id,
                        "run_kind": run_kind,
                        "run_index": run_index,
                        "runtime_event": {
                            "kind": runtime_event.get("kind"),
                            "message": runtime_event.get("message"),
                        },
                        "runtime_valid": runtime.get("valid"),
                    }
                )
    events.sort(key=lambda row: (row.get("t_rel_s") is None, row.get("t_rel_s") or 0.0))
    return {
        "schema_version": HOVER_MOTION_ACTION_TIMELINE_VERSION,
        "origin": "interaction_episode_start",
        "clock": "monotonic_relative_seconds",
        "events": events,
    }


def _representative_target_episode(
    episodes: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:


    if not episodes:
        return None
    confidence_rank = {"high": 2, "medium": 1, "low": 0}
    return max(
        episodes,
        key=lambda row: (
            confidence_rank.get(str(row.get("target_binding_confidence") or "low"), 0),
            bool(row.get("action_delivery_verified")),
            bool(row.get("runtime_valid")),
            bool(row.get("accepted_response")),
        ),
    )


def pillar2_interaction(
    page,
    clip: Dict[str, int],
    declared_inter: Dict[str, bool],
    out_dir: Path,
    max_eps: int = 4,
    declared_motifs: Dict[str, bool] = None,
    contract: Optional[Dict[str, Any]] = None,
    artifact_prefix: str = "",
    hover_motion_prepare_run: Any = None,
    hover_motion_collector: Any = None,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    slider_checkpoint_prepare_run: Any = None,
) -> Dict[str, Any]:
    declared_motifs = declared_motifs or {}
    strategy_id = str((contract or {}).get("strategy_id") or "")
    if strategy_id == HOVER_MOTION_STRATEGY:
        trigger_targets = [
            str(value).strip()
            for value in (contract or {}).get("trigger_targets", []) or []
            if str(value).strip()
        ]
        response_targets = [
            str(value).strip()
            for value in (contract or {}).get("response_targets", []) or []
            if str(value).strip()
        ]
        ambient_reference_targets = [
            str(value).strip()
            for value in (contract or {}).get("ambient_reference_targets", []) or []
            if str(value).strip()
        ]
        ambient_labels = {
            _hover_motion_normalized_label(value) for value in ambient_reference_targets
        }
        positive_response_targets = [
            value
            for value in response_targets
            if _hover_motion_normalized_label(value) not in ambient_labels
        ]
        response_channel_mode, response_channels_by_trigger = _hover_motion_response_channel_plan(
            trigger_targets,
            positive_response_targets,
        )
        base = {
            "trace_schema_version": HOVER_MOTION_DISPATCH_VERSION,
            "strategy_id": strategy_id,
            "handled": True,
            "collector_invoked": False,
            "sampling_plan": (contract or {}).get("sampling_plan", {}),
            "episodes": [],
            "per_declared_target_outcomes": [],
        }

        def failed_binding(
            errors: List[str],
            *,
            resolution_rows: Optional[List[Dict[str, Any]]] = None,
            candidate_inventory: Optional[Dict[str, Any]] = None,
            page_identity: Optional[Dict[str, Any]] = None,
            ambient: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, Any]:
            return {
                **base,
                "dispatch_status": "binding_resolution_failed",
                "binding_resolution": {
                    "valid": False,
                    "selector_inference_used": True,
                    "selector_inference_source": "query_named_targets_runtime_candidate_inventory",
                    "checklist_selector_binding_used": False,
                    "runtime_candidate_resolution_used": True,
                    "target_ids": trigger_targets,
                    "errors": errors,
                },
                "target_resolution_trace": {
                    "strategy_id": strategy_id,
                    "declared_trigger_targets": trigger_targets,
                    "declared_response_targets": response_targets,
                    "positive_response_channels": positive_response_targets,
                    "ambient_reference_targets": ambient_reference_targets,
                    "response_channel_mode": response_channel_mode,
                    "candidate_inventory": candidate_inventory or {},
                    "per_declared_target_resolution": resolution_rows or [],
                    "page_identity_binding": page_identity or {},
                    "ambient_binding": ambient or {},
                    "confidence": "low",
                    "resolution_status": "runtime_binding_unresolved",
                    "locator_fallbacks": [
                        row.get("bounded_locator")
                        for resolution in resolution_rows or []
                        for row in (
                            [resolution.get("trigger")]
                            + list(resolution.get("response_channels") or [])
                            + list(resolution.get("ambient_channels") or [])
                        )
                        if isinstance(row, dict)
                        and isinstance(row.get("bounded_locator"), dict)
                        and row.get("bounded_locator", {}).get("status") != "not_needed"
                    ],
                    "ranking_policy": (
                        "Resolve query-named triggers, positive response channels, and ambient references from "
                        "the frozen interaction/visual inventory; compose verified channel members into bounded "
                        "ROIs and fail closed before collection when any declared binding remains uncertain."
                    ),
                },
                "hover_motion": None,
                "action_timeline": {
                    "schema_version": HOVER_MOTION_ACTION_TIMELINE_VERSION,
                    "origin": "interaction_episode_start",
                    "clock": "monotonic_relative_seconds",
                    "events": [],
                },
            }

        if not callable(hover_motion_prepare_run):
            return failed_binding(["hover-motion prepare_run is required"])
        if not trigger_targets:
            return failed_binding(["query must declare at least one named trigger target"])
        if len(trigger_targets) != len(set(trigger_targets)):
            return failed_binding(["query trigger target declarations must be unique"])
        if not response_targets:
            return failed_binding(["query must declare at least one named response target"])
        if not positive_response_targets:
            return failed_binding(["query must declare at least one positive response channel distinct from ambient references"])
        try:
            action_candidates, sig = discover(page)
            response_candidates = _hover_motion_response_inventory(page)
        except Exception as exc:
            return failed_binding([f"candidate_inventory_failed:{type(exc).__name__}:{str(exc)[:300]}"])
        combined_by_id: Dict[str, Dict[str, Any]] = {}
        for candidate in [*action_candidates, *response_candidates]:
            key = str(candidate.get("eval_id") or "")
            if key and key not in combined_by_id:
                combined_by_id[key] = candidate
        combined_candidates = list(combined_by_id.values())
        candidate_inventory = {
            "action_candidate_count": len(action_candidates),
            "response_candidate_count": len(response_candidates),
            "combined_candidate_count": len(combined_candidates),
            "listeners": sig.get("listeners") or [],
            "static_hints": sig.get("static_hints") or {},
            "candidates": [
                {
                    "candidate_id": candidate.get("eval_id"),
                    "type": candidate.get("type"),
                    "tag": candidate.get("tag"),
                    "text": candidate.get("text"),
                    "name": candidate.get("name"),
                    "bbox": candidate.get("bbox"),
                    "listener_types": candidate.get("listener_types") or [],
                    "cursor": candidate.get("cursor"),
                    "hit_test": candidate.get("hit_test"),
                    "why": candidate.get("why"),
                }
                for candidate in combined_candidates[:60]
            ],
        }
        page_identity = _hover_motion_page_identity_binding(page)
        resolution_rows: List[Dict[str, Any]] = []
        selected_rows: List[Dict[str, Any]] = []
        binding_errors: List[str] = []
        trigger_selections: Dict[str, Dict[str, Any]] = {}
        for index, trigger_target in enumerate(trigger_targets, start=1):
            trigger_candidate, trigger_resolution = _resolve_hover_motion_named_candidate(
                page,
                target=trigger_target,
                role="trigger",
                candidates=action_candidates,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=f"{artifact_prefix}_{index}",
            )
            resolution_rows.append({
                "target_id": trigger_target,
                "declared_trigger_target": trigger_target,
                "declared_response_channels": response_channels_by_trigger.get(trigger_target, []),
                "declared_ambient_reference_targets": ambient_reference_targets,
                "trigger": trigger_resolution,
                "response_channels": [],
                "ambient_channels": [],
            })
            if trigger_candidate is None:
                binding_errors.append(f"{trigger_target}:trigger_target_unresolved_or_low_confidence")
            else:
                trigger_selections[trigger_target] = trigger_candidate

        for index, trigger_target in enumerate(trigger_targets, start=1):
            row = next(resolution for resolution in resolution_rows if resolution["target_id"] == trigger_target)
            trigger_candidate = trigger_selections.get(trigger_target)
            response_members: List[Tuple[str, Dict[str, Any]]] = []
            for response_channel in response_channels_by_trigger.get(trigger_target, []):
                response_candidate, response_resolution = _resolve_hover_motion_named_candidate(
                    page,
                    target=response_channel,
                    role="response_channel",
                    candidates=combined_candidates,
                    contract=contract,
                    out_dir=out_dir,
                    artifact_prefix=f"{artifact_prefix}_{index}",
                    anchor_candidate=trigger_candidate,
                    anchor_target=trigger_target,
                )
                row["response_channels"].append(response_resolution)
                if response_candidate is None:
                    binding_errors.append(
                        f"{trigger_target}:{response_channel}:response_channel_unresolved_or_low_confidence"
                    )
                else:
                    response_members.append((response_channel, response_candidate))
            response_binding = _hover_motion_composite_binding(
                page,
                members=response_members,
                role="positive_response",
                page_identity=page_identity,
            )
            row["response_region_binding"] = response_binding
            if not response_binding.get("valid"):
                binding_errors.append(f"{trigger_target}:response_region_unresolved")

            ambient_members: List[Tuple[str, Dict[str, Any]]] = []
            if ambient_reference_targets:
                for ambient_target in ambient_reference_targets:
                    if _hover_motion_is_complement_reference(ambient_target):
                        complement = [
                            candidate
                            for other_target, candidate in trigger_selections.items()
                            if other_target != trigger_target
                        ]
                        ambient_resolution = {
                            "declared_target": ambient_target,
                            "binding_role": "ambient_reference",
                            "anchor_target": trigger_target,
                            "selection_tier": "declared_complement_of_current_trigger",
                            "selected_candidates": [
                                _hover_motion_candidate_projection(
                                    candidate,
                                    target=other_target,
                                    role="ambient_reference",
                                    rank=rank,
                                )
                                for rank, (other_target, candidate) in enumerate(
                                    (
                                        (other_target, candidate)
                                        for other_target, candidate in trigger_selections.items()
                                        if other_target != trigger_target
                                    ),
                                    start=1,
                                )
                            ],
                            "confidence": "high" if complement else "low",
                            "bounded_locator": {"status": "not_needed"},
                            "resolved": bool(complement),
                        }
                        row["ambient_channels"].append(ambient_resolution)
                        if not complement:
                            binding_errors.append(
                                f"{trigger_target}:{ambient_target}:ambient_complement_unresolved"
                            )
                        ambient_members.extend((ambient_target, candidate) for candidate in complement)
                        continue
                    ambient_candidate, ambient_resolution = _resolve_hover_motion_named_candidate(
                        page,
                        target=ambient_target,
                        role="ambient_reference",
                        candidates=combined_candidates,
                        contract=contract,
                        out_dir=out_dir,
                        artifact_prefix=f"{artifact_prefix}_{index}",
                    )
                    row["ambient_channels"].append(ambient_resolution)
                    if ambient_candidate is None:
                        binding_errors.append(
                            f"{trigger_target}:{ambient_target}:ambient_reference_unresolved_or_low_confidence"
                        )
                    else:
                        occupied_ids = {
                            str(candidate.get("eval_id") or "")
                            for _target, candidate in response_members
                        }
                        if trigger_candidate is not None:
                            occupied_ids.add(str(trigger_candidate.get("eval_id") or ""))
                        ambient_id = str(ambient_candidate.get("eval_id") or "")
                        if ambient_id in occupied_ids:
                            ambient_resolution["excluded_from_ambient"] = True
                            ambient_resolution["exclusion_reason"] = "overlaps_trigger_or_positive_response"
                        else:
                            ambient_members.append((ambient_target, ambient_candidate))
                ambient_binding = _hover_motion_composite_binding(
                    page,
                    members=ambient_members,
                    role="ambient_reference",
                    page_identity=page_identity,
                )
            else:
                occupied = [candidate for _target, candidate in response_members]
                if trigger_candidate is not None:
                    occupied.append(trigger_candidate)
                ambient_binding = _hover_motion_ambient_binding(
                    page,
                    combined_candidates,
                    occupied,
                    page_identity,
                )
                selector_binding = ambient_binding.get("selector_binding") or {}
                selector_binding.setdefault("member_selectors", [])
                selector_binding.setdefault("clip_mode", "container")
            row["ambient_region_binding"] = ambient_binding
            if not ambient_binding.get("valid"):
                binding_errors.append(f"{trigger_target}:ambient_region_unresolved")
            if trigger_candidate is not None and response_binding.get("valid") and ambient_binding.get("valid"):
                selected_rows.append(
                    {
                        "target_id": trigger_target,
                        "trigger_candidate": trigger_candidate,
                        "response_binding": response_binding,
                        "ambient_binding": ambient_binding,
                    }
                )

        ambient = {
            "mode": "declared_references" if ambient_reference_targets else "automatic_reference",
            "per_target": {
                row["target_id"]: row.get("ambient_region_binding") or {}
                for row in resolution_rows
            },
        }
        if not page_identity.get("valid"):
            binding_errors.append("page_identity_unresolved_or_not_unique")
        if len(selected_rows) != len(trigger_targets) or binding_errors:
            return failed_binding(
                binding_errors,
                resolution_rows=resolution_rows,
                candidate_inventory=candidate_inventory,
                page_identity=page_identity,
                ambient=ambient,
            )
        try:
            sampling = (contract or {}).get("sampling_plan") or {}

            def setting(name: str, default: int) -> int:
                return int((contract or {}).get(name, sampling.get(name, default)))

            runtime_bindings = []
            for selection in selected_rows:
                target_id = str(selection["target_id"])
                row = next(resolution for resolution in resolution_rows if resolution["target_id"] == target_id)
                trigger_selector = row["trigger"].get("selector_binding") or {}
                response_selector = (selection["response_binding"].get("selector_binding") or {})
                ambient_selector = (selection["ambient_binding"].get("selector_binding") or {})
                position = trigger_selector.get("target_position")
                runtime_bindings.append(
                    HoverTargetBinding(
                        target_id=target_id,
                        target_selector=str(trigger_selector.get("selector") or ""),
                        response_selector=str(response_selector.get("selector") or ""),
                        ambient_selector=str(ambient_selector.get("selector") or ""),
                        target_position=(tuple(position) if isinstance(position, (list, tuple)) else None),
                        response_member_selectors=tuple(response_selector.get("member_selectors") or ()),
                        ambient_member_selectors=tuple(ambient_selector.get("member_selectors") or ()),
                        response_channels=tuple(response_channels_by_trigger.get(target_id, ())),
                        ambient_reference_targets=tuple(ambient_reference_targets),
                        response_clip_mode=str(response_selector.get("clip_mode") or "container"),
                        ambient_clip_mode=str(ambient_selector.get("clip_mode") or "container"),
                    )
                )
            validated_spec = HoverMotionSpec(
                expected_page_identity=str(page_identity.get("identity") or ""),
                page_identity_selector=str(page_identity.get("selector") or ""),
                expected_observation=str((contract or {}).get("expected_observation") or ""),
                source_span=str((contract or {}).get("source_span") or ""),
                mouseleave_expectation=str(
                    (contract or {}).get("mouseleave_expectation")
                    or (contract or {}).get("mouseleave_policy")
                    or ""
                )
                or None,
                targets=tuple(runtime_bindings),
                neutral_pointer=tuple((contract or {}).get("neutral_pointer", sampling.get("neutral_pointer", (4, 4)))),
                pre_run_settle_ms=setting("pre_run_settle_ms", 40),
                enter_delay_ms=setting("enter_delay_ms", 12),
                mid_offset_ms=setting("mid_offset_ms", 95),
                settled_offset_ms=setting("settled_offset_ms", 280),
                leave_settle_ms=setting("leave_settle_ms", 220),
                action_timeout_ms=setting("action_timeout_ms", 2_000),
                roi_padding_px=setting("roi_padding_px", 18),
            ).validated()
        except Exception as exc:
            return failed_binding(
                [f"runtime_binding_plan_invalid:{type(exc).__name__}:{str(exc)[:300]}"],
                resolution_rows=resolution_rows,
                candidate_inventory=candidate_inventory,
                page_identity=page_identity,
                ambient=ambient,
            )
        binding_resolution = {
            "valid": True,
            "selector_inference_used": True,
            "selector_inference_source": "query_named_targets_runtime_candidate_inventory",
            "checklist_selector_binding_used": False,
            "runtime_candidate_resolution_used": True,
            "target_ids": [target.target_id for target in validated_spec.targets],
            "selectors": {
                target.target_id: {
                    "target_selector": target.target_selector,
                    "response_selector": target.response_selector,
                    "ambient_selector": target.ambient_selector,
                    "target_position": list(target.target_position) if target.target_position is not None else None,
                    "response_member_selectors": list(target.response_member_selectors),
                    "ambient_member_selectors": list(target.ambient_member_selectors),
                    "response_channels": list(target.response_channels),
                    "ambient_reference_targets": list(target.ambient_reference_targets),
                    "response_clip_mode": target.response_clip_mode,
                    "ambient_clip_mode": target.ambient_clip_mode,
                }
                for target in validated_spec.targets
            },
            "page_identity_selector": validated_spec.page_identity_selector,
            "expected_page_identity": validated_spec.expected_page_identity,
            "errors": [],
        }
        if hover_motion_collector is None:
            hover_motion_collector = collect_hover_motion_evidence
        try:
            evidence = hover_motion_collector(
                page,
                validated_spec,
                hover_motion_prepare_run,
                artifact_dir=out_dir,
                artifact_prefix=artifact_prefix,
                timeline_origin_s=(contract or {}).get("timeline_origin_s"),
            )
        except Exception as exc:
            return {
                **base,
                "collector_invoked": True,
                "dispatch_status": "collector_failed",
                "binding_resolution": binding_resolution,
                "target_resolution_trace": {
                    "strategy_id": strategy_id,
                    "declared_trigger_targets": trigger_targets,
                    "declared_response_targets": response_targets,
                    "positive_response_channels": positive_response_targets,
                    "ambient_reference_targets": ambient_reference_targets,
                    "response_channel_mode": response_channel_mode,
                    "candidate_inventory": candidate_inventory,
                    "per_declared_target_resolution": resolution_rows,
                    "page_identity_binding": page_identity,
                    "ambient_binding": ambient,
                    "confidence": "high",
                    "resolution_status": "collector_failed_after_verified_binding",
                },
                "collector_error": f"{type(exc).__name__}:{str(exc)[:300]}",
                "hover_motion": None,
                "action_timeline": {
                    "schema_version": HOVER_MOTION_ACTION_TIMELINE_VERSION,
                    "origin": "interaction_episode_start",
                    "clock": "monotonic_relative_seconds",
                    "events": [],
                },
            }
        objective = evidence.get("objective_summary") or {}
        outcomes = []
        for target in evidence.get("targets", []) or []:
            observations = target.get("objective_observations") or {}
            target_id = str(target.get("target_id") or "")
            local_motion = bool(
                observations.get("local_pixel_change_above_ambient_each_run")
                or observations.get("geometry_or_style_state_changed_each_run")
            )
            outcomes.append(
                {
                    "target": target_id,
                    "located": all(
                        (run.get("target_resolution") or {}).get("valid")
                        for run in [target.get("ambient_baseline_run") or {}]
                        + list(target.get("hover_runs") or [])
                    ),
                    "action": "hover",
                    "hovered": bool(observations.get("trusted_hover_event_each_run")),
                    "action_delivery_verified": bool(observations.get("trusted_hover_event_each_run")),
                    "target_binding_confidence": "high" if target.get("evidence_valid") else "low",
                    "accepted_response": bool(target.get("evidence_valid") and local_motion),
                    "runtime_valid": bool(target.get("evidence_valid")),
                    "repeat_stable": (observations.get("repeat_stability") or {}).get("stable"),
                }
            )
        evidence_valid = bool(objective.get("evidence_valid"))
        action_timeline = _hover_motion_action_timeline(evidence)
        return {
            **base,
            "collector_invoked": True,
            "dispatch_status": "collected" if evidence_valid else "collected_invalid",
            "binding_resolution": binding_resolution,
            "target_resolution_trace": {
                "strategy_id": strategy_id,
                "declared_trigger_targets": trigger_targets,
                "declared_response_targets": response_targets,
                "positive_response_channels": positive_response_targets,
                "ambient_reference_targets": ambient_reference_targets,
                "response_channel_mode": response_channel_mode,
                "candidate_inventory": candidate_inventory,
                "per_declared_target_resolution": resolution_rows,
                "page_identity_binding": page_identity,
                "ambient_binding": ambient,
                "per_declared_target_outcomes": outcomes,
                "confidence": "high" if evidence_valid else "low",
                "resolution_status": (
                    "verified_response"
                    if any(row.get("accepted_response") for row in outcomes)
                    else "attempted_no_response"
                    if evidence_valid
                    else "exact_binding_or_runtime_invalid"
                ),
                "locator_fallbacks": [
                    row.get("bounded_locator")
                    for resolution in resolution_rows
                    for row in (
                        [resolution.get("trigger")]
                        + list(resolution.get("response_channels") or [])
                        + list(resolution.get("ambient_channels") or [])
                    )
                    if isinstance(row, dict)
                    and isinstance(row.get("bounded_locator"), dict)
                    and row.get("bounded_locator", {}).get("status") != "not_needed"
                ],
                "ranking_policy": (
                    "Query-named triggers, positive response channels, and ambient references are resolved from "
                    "a frozen DOM/visual inventory. Shared positive channels are localized per trigger, composed "
                    "into a minimal visible semantic container or bounded member union, and only high-confidence "
                    "bindings are frozen for collection."
                ),
            },
            "per_declared_target_outcomes": outcomes,
            "hover_motion": evidence,
            "action_timeline": action_timeline,
        }

    cands, sig = discover(page)
    if declared_inter.get("wheel") and not cands:
        cands = [{
            "type": "canvas",
            "tag": "viewport",
            "role": "",
            "text": "",
            "name": "viewport wheel fallback",
            "bbox": [0, 0, int(clip.get("width", 1280) or 1280), int(clip.get("height", 720) or 720)],
            "why": "declared-wheel-no-candidates",
        }]
    if any(declared_inter.values()):
        cands = sorted(cands, key=lambda cand: _contractual_candidate_priority(cand, declared_inter, declared_motifs, contract))
    declared_targets = [
        str(value).strip()
        for value in (contract or {}).get("trigger_targets", [])
        if str(value).strip()
    ]
    sampling_plan = (contract or {}).get("sampling_plan") or {}
    action_params = (contract or {}).get("action_params") or sampling_plan
    if strategy_id == "process.manual_step_sequence" and not declared_targets:
        declared_targets = [
            str(value).strip()
            for value in action_params.get("targets") or []
            if str(value).strip()
        ]
    operation_plan = (contract or {}).get("operation_plan") or {}
    raw_operations = operation_plan.get("operations") or sampling_plan.get("operations") or []
    raw_lifecycle_operations = (
        operation_plan.get("lifecycle_operations")
        or sampling_plan.get("lifecycle_operations")
        or []
    )
    exact_operations = [
        dict(operation)
        for operation in raw_operations
        if isinstance(operation, dict)
    ]
    lifecycle_operations = [
        dict(operation)
        for operation in raw_lifecycle_operations
        if isinstance(operation, dict)
    ]
    execution_operations = _expanded_exact_operations_for_required_states(
        exact_operations,
        contract=contract,
        strategy_id=strategy_id,
        declared_inter=declared_inter,
    )
    explicit_cycle_actions = (
        1
        if strategy_id == "interaction.state_switch_control"
        and action_params.get("verify_cycle")
        and len(declared_targets) >= 2
        else 0
    )
    explicit_repeat_actions = (
        len(declared_targets)
        if action_params.get("repeat_declared_target")
        and (declared_inter.get("hover") or declared_inter.get("mousemove"))
        else 0
    )
    declared_operation_budget = (
        len(execution_operations) + len(lifecycle_operations)
        if exact_operations
        else len(declared_targets) + explicit_cycle_actions + explicit_repeat_actions
    )
    adaptive_manual_step = bool(
        strategy_id == "process.manual_step_sequence"
        and not exact_operations
        and action_params.get("mode") == "adaptive_until_terminal_or_no_change"
        and declared_targets
        and declared_inter.get("click")
    )
    if adaptive_manual_step:
        declared_operation_budget = max(
            len(declared_targets),
            int(action_params.get("minimum_distinct_states") or 1) - 1,
            max_eps,
        )
    target_aliases = _declared_target_resolution_aliases(contract)
    state_switch_initial: Optional[Dict[str, Any]] = None
    if strategy_id == "interaction.state_switch_control" and declared_targets:
        initial_png, initial_state, initial_gray = capture_state(page, clip)
        initial_name = f"{_artifact_name(artifact_prefix, 'state_switch')}_initial.png"
        (out_dir / initial_name).write_bytes(initial_png)
        state_switch_initial = {
            "combination": _declared_control_combination(page, cands, declared_targets),
            "state": initial_state,
            "gray": initial_gray,
            "shot": initial_name,
        }

    def candidates_for_target(rows: List[Dict[str, Any]], target: str, action: str) -> List[Dict[str, Any]]:
        return _declared_target_candidates(
            rows,
            target,
            action=action,
            aliases=target_aliases.get(target, ()),
        )
    if declared_inter.get("click") and not declared_targets:
        cands = _dedupe_generic_click_candidates(cands)
    candidate_sample = [
        {
            "type": cand.get("type"),
            "tag": cand.get("tag"),
            "role": cand.get("role"),
            "text": cand.get("text"),
            "name": cand.get("name"),
            "context_preview": str(cand.get("context") or "")[:240],
            "listener_types": cand.get("listener_types") or [],
            "eval_id": cand.get("eval_id"),
            "bbox": cand.get("bbox"),
            "cursor": cand.get("cursor"),
            "why": cand.get("why"),
            "hit_test": cand.get("hit_test"),
            "covered_by": cand.get("covered_by"),
            "nav_like": _is_nav_like(cand),
            "contract_hit_count": _contract_hit_count(cand, _contract_terms(contract)),
            "priority": _contractual_candidate_priority(cand, declared_inter, declared_motifs, contract),
        }
        for cand in cands[:30]
    ]
    episodes = []
    used = 0
    locator_fallbacks: List[Dict[str, Any]] = []
    evaluation_page_restorations: List[Dict[str, Any]] = []
    has_declared_contract = any(declared_inter.values())
    has_non_nav_candidate = any(not _is_nav_like(cand) for cand in cands)
    declared_target_outcomes: List[Dict[str, Any]] = []
    state_switch_cycle: Optional[Dict[str, Any]] = None
    if declared_inter.get("slider"):
        slider_candidate = None
        slider_locator_trace: Optional[Dict[str, Any]] = None
        matched_slider_candidates: List[Dict[str, Any]] = []
        for target in declared_targets:
            matched_slider_candidates.extend(
                candidate
                for candidate in _declared_target_candidates(cands, target, action="slider")
                if candidate.get("type") == "slider"
            )
        slider_pool = matched_slider_candidates or [
            candidate for candidate in cands if candidate.get("type") == "slider"
        ]
        if slider_pool:
            def slider_candidate_rank(candidate: Dict[str, Any]) -> tuple[Any, ...]:
                listeners = {
                    str(value).lower()
                    for value in candidate.get("listener_types") or []
                }
                name = str(candidate.get("name") or "").lower()
                owns_drag = bool(
                    {"pointerdown", "mousedown", "touchstart", "input", "change"}
                    & listeners
                )
                label_like = bool(
                    re.search(r"(^|[\s_-])(label|lbl|title|header)([\s_-]|$)", name)
                )
                structural_name = bool(
                    re.search(
                        r"(^|[\s_-])(slider|range|rail|track|thumb|handle|knob|cursor|playhead)([\s_-]|$)",
                        name,
                    )
                )
                return (
                    0 if candidate.get("tag") == "input" else 1,
                    0 if candidate.get("role") == "slider" else 1,
                    0 if owns_drag else 1,
                    0 if candidate.get("why") == "semantic-slider" else 1,
                    0 if structural_name else 1,
                    1 if label_like else 0,
                    0 if candidate.get("hit_test") is not False else 1,
                    -_candidate_area(candidate),
                )
            slider_candidate = min(
                slider_pool,
                key=slider_candidate_rank,
            )
        if slider_candidate is None:
            slider_candidate, slider_locator_trace = _bounded_model_target(
                page,
                target=declared_targets[0] if declared_targets else str((contract or {}).get("location") or "slider"),
                action="slider",
                candidates=cands,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=artifact_prefix,
            )
            locator_fallbacks.append(slider_locator_trace)
            if slider_candidate is not None:
                slider_candidate = {
                    **slider_candidate,
                    "type": "slider",
                    "locator_binding": slider_locator_trace,
                }
        if slider_candidate is not None:
            trace = run_slider_sequence(
                page,
                clip,
                slider_candidate,
                out_dir,
                strategy_id=strategy_id,
                contract=contract,
                artifact_prefix=artifact_prefix,
                timeline_origin_s=(contract or {}).get("timeline_origin_s"),
                progress_callback=progress_callback,
                checkpoint_prepare_run=slider_checkpoint_prepare_run,
            )
            trace["candidate_sample"] = candidate_sample
            trace["target_resolution_trace"]["locator_fallbacks"] = locator_fallbacks
            if slider_locator_trace and slider_locator_trace.get("status") == "selected":
                trace["target_resolution_trace"]["confidence"] = str(
                    (slider_locator_trace.get("decision") or {}).get("confidence") or "low"
                )
            trace["listeners"] = sig["listeners"]
            trace["static_hints"] = sig.get("static_hints", {})
            trace["discovered_count"] = len(cands)
            return trace
        trace = run_slider_tick_diagnostics(
            page,
            clip,
            cands,
            out_dir,
            strategy_id=strategy_id,
            contract=contract,
            artifact_prefix=artifact_prefix,
        )
        trace["candidate_sample"] = candidate_sample
        trace["listeners"] = sig["listeners"]
        trace["static_hints"] = sig.get("static_hints", {})
        trace["discovered_count"] = len(cands)
        return trace
    if declared_inter.get("input"):
        input_candidate = None
        for target in declared_targets:
            input_candidate = _declared_target_candidate(cands, target, action="text-input")
            if input_candidate is not None:
                break
        if input_candidate is None:
            input_candidate = next((row for row in cands if row.get("type") == "input"), None)
        if input_candidate is None:
            input_candidate, locator_trace = _bounded_model_target(
                page,
                target=declared_targets[0] if declared_targets else str((contract or {}).get("location") or "input"),
                action="text-input",
                candidates=cands,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=artifact_prefix,
            )
            locator_fallbacks.append(locator_trace)
        if input_candidate is not None:
            trace = run_text_input_sequence(
                page,
                clip,
                input_candidate,
                out_dir,
                strategy_id=strategy_id,
                contract=contract,
                artifact_prefix=artifact_prefix,
            )
            trace["target_resolution_trace"]["locator_fallbacks"] = locator_fallbacks
            trace["candidate_sample"] = candidate_sample
            trace["listeners"] = sig["listeners"]
            trace["static_hints"] = sig.get("static_hints", {})
            trace["discovered_count"] = len(cands)
            return trace
    shared_mousemove_surfaces = _shared_mousemove_coordinate_surfaces(cands)
    mousemove_shortcut_allowed = not exact_operations or len(shared_mousemove_surfaces) == 1
    if declared_inter.get("mousemove") and mousemove_shortcut_allowed:
        pointer_candidate = None
        pointer_inventory = shared_mousemove_surfaces if exact_operations else cands
        if exact_operations:
            pointer_candidate = shared_mousemove_surfaces[0]
        else:
            for target in declared_targets:
                pointer_candidate = _declared_target_candidate(
                    pointer_inventory,
                    target,
                    action="mousemove",
                )
                if pointer_candidate is not None:
                    break
        if pointer_candidate is None and not exact_operations:
            pointer_candidate, locator_trace = _bounded_model_target(
                page,
                target=declared_targets[0] if declared_targets else str((contract or {}).get("location") or "scene"),
                action="mousemove",
                candidates=pointer_inventory,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=artifact_prefix,
            )
            locator_fallbacks.append(locator_trace)
        if pointer_candidate is not None:
            if locator_fallbacks and locator_fallbacks[-1].get("status") == "selected":
                pointer_candidate = {
                    **pointer_candidate,
                    "locator_binding": locator_fallbacks[-1],
                }
            trace = run_pointer_position_sequence(
                page,
                clip,
                pointer_candidate,
                out_dir,
                strategy_id=strategy_id,
                contract=contract,
                artifact_prefix=artifact_prefix,
            )
            trace["target_resolution_trace"]["locator_fallbacks"] = locator_fallbacks
            trace["candidate_sample"] = candidate_sample
            trace["listeners"] = sig["listeners"]
            trace["static_hints"] = sig.get("static_hints", {})
            trace["discovered_count"] = len(cands)
            return trace
    if adaptive_manual_step:
        target = declared_targets[0]
        options = candidates_for_target(cands, target, "click")
        candidate = options[0] if options else None
        if candidate is None:
            candidate, locator_trace = _bounded_model_target(
                page,
                target=target,
                action="click",
                candidates=cands,
                contract=contract,
                out_dir=out_dir,
                artifact_prefix=artifact_prefix,
            )
            locator_fallbacks.append(locator_trace)
            if candidate is not None:
                candidate = {**candidate, "locator_binding": locator_trace}
        repeat_episodes: List[Dict[str, Any]] = []
        if candidate is not None:
            frozen_control_key = _candidate_physical_operation_key(candidate)
            initial_progress = _bound_control_progress_counter(
                page,
                candidate,
                expected_total=declared_operation_budget,
            )
            remaining_operation_budget = declared_operation_budget
            if initial_progress is not None:
                declared_operation_budget = max(
                    declared_operation_budget, initial_progress[1]
                )
                remaining_operation_budget = max(
                    0, initial_progress[1] - initial_progress[0]
                )
            for ordinal in range(1, remaining_operation_budget + 1):
                episode = run_episode(
                    page,
                    clip,
                    candidate,
                    sig,
                    declared_inter,
                    out_dir,
                    ordinal,
                    strategy_id,
                    artifact_prefix,
                    timeline_origin_s=(contract or {}).get("timeline_origin_s"),
                    explicit_action="click",
                )
                episode["declared_target"] = target
                episode["repeat_control_key"] = frozen_control_key
                episode["repeat_ordinal"] = ordinal
                episode["target_binding_confidence"] = "high"
                episodes.append(episode)
                repeat_episodes.append(episode)
                used += 1
                after_progress = _bound_control_progress_counter(page, candidate)
                if after_progress and after_progress[0] >= after_progress[1]:
                    break
                if not episode.get("runtime_valid") or not episode.get(
                    "action_delivery_verified"
                ):
                    break
            representative = _representative_target_episode(repeat_episodes) or {}
            declared_target_outcomes.append(
                {
                    "target": target,
                    "located": True,
                    "action": "click",
                    "clicked": bool(repeat_episodes),
                    "action_delivery_verified": bool(repeat_episodes) and all(
                        row.get("action_delivery_verified") for row in repeat_episodes
                    ),
                    "target_binding_confidence": "high",
                    "accepted_response": any(
                        row.get("accepted_response") for row in repeat_episodes
                    ),
                    "runtime_valid": bool(repeat_episodes) and all(
                        row.get("runtime_valid") for row in repeat_episodes
                    ),
                    "target_snapshot": representative.get("target") or candidate,
                    "episode": representative.get("name"),
                    "episode_ids": [row.get("name") for row in repeat_episodes],
                    "repeat_control_key": frozen_control_key,
                    "initial_progress": list(initial_progress)
                    if initial_progress is not None
                    else None,
                    "terminal_status": (
                        "executed" if repeat_episodes else "not_executed"
                    ),
                }
            )
    elif exact_operations and (
        declared_inter.get("click")
        or declared_inter.get("hover")
        or declared_inter.get("mousemove")
        or declared_inter.get("drag")
        or declared_inter.get("wheel")
    ):
        operation_sources = [
            str(operation.get("source_target") or "").strip()
            for operation in execution_operations
            if str(operation.get("source_target") or "").strip()
        ]
        shared_operation_controller = bool(
            (
                len(execution_operations) > 1
                or strategy_id == "process.manual_step_sequence"
            )
            and len(set(operation_sources)) == 1
            and strategy_id
            in {
                "process.manual_step_sequence",
                "interaction.drag_surface_or_object",
            }
        )
        exact_operation_page_state = page.evaluate(READ_JS)
        exact_operation_slide = exact_operation_page_state.get("activeSlide") or {}
        exact_operation_page_no = int(
            exact_operation_slide.get("data_slide")
            or exact_operation_slide.get("index")
            or 0
        )
        exact_operation_total_pages = int(
            page.evaluate(
                "() => document.querySelectorAll('.slide[data-slide], section[data-slide].slide').length"
            )
            or exact_operation_page_no
            or 1
        )
        used_operation_roots: set[str] = set()
        shared_controller_root = ""
        confirmed_absent_operation_sources: set[Tuple[str, str]] = set()
        ordinal_binding_policy = (
            operation_plan.get("binding_policy")
            or sampling_plan.get("binding_policy")
            or (contract or {}).get("ordinal_binding_policy")
        )
        ordinal_geometry_bindings = _exact_operation_ordinal_geometry_bindings(
            exact_operations,
            cands,
            binding_policy=ordinal_binding_policy,
        )
        operation_execution_order = [
            operation
            for primary in execution_operations
            for operation in (
                primary,
                *[
                    lifecycle
                    for lifecycle in lifecycle_operations
                    if str(lifecycle.get("unit_id") or "")
                    == str(primary.get("unit_id") or "")
                ],
            )
        ]
        completed_primary_destination_drags = 0

        def restore_exact_operation_page(
            *,
            before_operation_id: str,
            reason: str,
            from_state: Optional[Mapping[str, Any]] = None,
        ) -> Tuple[Dict[str, Any], bool]:
            restore_started_s = round(
                max(
                    0.0,
                    time.monotonic()
                    - float((contract or {}).get("timeline_origin_s") or time.monotonic()),
                ),
                4,
            )
            navigation: Dict[str, Any] = {}
            restored_state: Dict[str, Any] = {}
            restored = False
            error = ""
            try:
                page.reload(wait_until="load")
                page.wait_for_timeout(180)
                navigation = nav_to_page(
                    page,
                    exact_operation_page_no,
                    total_pages=exact_operation_total_pages,
                    step_wait_ms=180,
                    min_wait_ms=120,
                    direct_first=False,
                )
                page.wait_for_timeout(180)
                restored_state = page.evaluate(READ_JS)
                restored = _page_identity_matches(
                    exact_operation_page_state,
                    restored_state,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
            restore_ended_s = round(
                max(
                    restore_started_s,
                    time.monotonic()
                    - float((contract or {}).get("timeline_origin_s") or time.monotonic()),
                ),
                4,
            )
            evaluation_page_restorations.append(
                {
                    "before_operation_id": before_operation_id,
                    "reason": reason,
                    "from_page": dict((from_state or {}).get("activeSlide") or {}),
                    "expected_page": exact_operation_page_no,
                    "navigation": navigation,
                    "restored": restored,
                    "physical_user_action": False,
                    "navigation_mode": "reload_then_user_navigation",
                    "excluded_from_formal_operation": True,
                    "formal_operation_id": None,
                    "exclusion_range_s": [restore_started_s, restore_ended_s],
                    **({"error": error} if error else {}),
                }
            )
            return restored_state, restored

        for operation in operation_execution_order:
            action = str(operation.get("action") or "").strip()
            source_target = str(operation.get("source_target") or "").strip()
            unit_label = str(operation.get("unit_label") or "").strip()
            operation_id = str(operation.get("operation_id") or "").strip()
            unit_id = str(operation.get("unit_id") or "").strip()
            destination_target = str(operation.get("destination_target") or "").strip()
            checkpoint_label = str(operation.get("checkpoint") or "").strip()
            lifecycle_role = str(operation.get("lifecycle_role") or "").strip()
            page_restored_before_operation = False
            if action == "drag" and destination_target and not lifecycle_role:
                if completed_primary_destination_drags:
                    current_page_state = page.evaluate(READ_JS)
                    _restored_state, restored = restore_exact_operation_page(
                        before_operation_id=operation_id,
                        reason="independent_multi_destination_drag_baseline",
                        from_state=current_page_state,
                    )
                    page_restored_before_operation = restored
                    if not restored:
                        declared_target_outcomes.append(
                            {
                                "target": unit_label,
                                "unit_id": unit_id,
                                "operation_id": operation_id,
                                "source_target": source_target,
                                "destination_target": destination_target or None,
                                "checkpoint": checkpoint_label or None,
                                "located": False,
                                "action": action,
                                "action_delivery_verified": False,
                                "target_binding_confidence": "low",
                                "accepted_response": False,
                                "runtime_valid": True,
                                "episode": None,
                                "terminal_status": "page_activation_unverified",
                                "evaluator_invalid_reason": (
                                    "real_navigation_page_restore_failed"
                                ),
                            }
                        )
                        completed_primary_destination_drags += 1
                        continue
                completed_primary_destination_drags += 1
            source_identity = (action, _normalize_target_text(source_target))
            if source_identity in confirmed_absent_operation_sources:
                declared_target_outcomes.append(
                    {
                        "target": unit_label,
                        "unit_id": unit_id,
                        "operation_id": operation_id,
                        "source_target": source_target,
                        "destination_target": destination_target or None,
                        "checkpoint": checkpoint_label or None,
                        "located": False,
                        "action": action,
                        "clicked": False,
                        "hovered": False,
                        "dragged": False,
                        "action_delivery_verified": False,
                        "target_binding_confidence": "high",
                        "accepted_response": False,
                        "runtime_valid": True,
                        "target_snapshot": None,
                        "destination_snapshot": None,
                        "episode": None,
                        "candidate_attempts": [],
                        "terminal_status": "target_absent_confirmed",
                        "target_match_kind": "confirmed_shared_source_absence",
                        "evaluator_invalid_reason": None,
                    }
                )
                continue
            locator_action = (
                "click"
                if action == "double_click"
                else "inspect"
                if action == "wheel"
                else action
            )
            if action in {"hover", "mousemove"}:
                page.mouse.move(4, 4)
                page.wait_for_timeout(180)
            current_page_state = page.evaluate(READ_JS)
            if (
                exact_operation_page_no > 0
                and _page_identity_changed(
                    exact_operation_page_state,
                    current_page_state,
                )
            ):
                _restored_page_state, restored = restore_exact_operation_page(
                    before_operation_id=operation_id,
                    reason="prior_declared_operation_changed_page",
                    from_state=current_page_state,
                )
                page_restored_before_operation = restored
                if not restored:
                    declared_target_outcomes.append(
                        {
                            "target": unit_label,
                            "unit_id": unit_id,
                            "operation_id": operation_id,
                            "source_target": source_target,
                            "destination_target": destination_target or None,
                            "checkpoint": checkpoint_label or None,
                            "located": False,
                            "action": action,
                            "action_delivery_verified": False,
                            "target_binding_confidence": "low",
                            "accepted_response": False,
                            "runtime_valid": True,
                            "episode": None,
                            "terminal_status": "page_activation_unverified",
                            "evaluator_invalid_reason": (
                                "real_navigation_page_restore_failed"
                            ),
                        }
                    )
                    continue
            current_candidates, _ = discover(page)
            if page_restored_before_operation and ordinal_geometry_bindings:
                ordinal_geometry_bindings = (
                    _exact_operation_ordinal_geometry_bindings(
                        exact_operations,
                        current_candidates,
                        binding_policy=ordinal_binding_policy,
                    )
                )

            def resolve_source(
                inventory: List[Dict[str, Any]],
            ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]], str]:
                ordinal_bound = ordinal_geometry_bindings.get(unit_id)
                if ordinal_bound is not None:
                    bound_eval_id = str(ordinal_bound.get("eval_id") or "")
                    bound_candidate = next(
                        (
                            candidate
                            for candidate in inventory
                            if str(candidate.get("eval_id") or "") == bound_eval_id
                        ),
                        None,
                    )
                    if bound_candidate is not None:
                        bound_candidate = {
                            **bound_candidate,
                            "ordinal_geometry_binding": ordinal_bound.get(
                                "ordinal_geometry_binding"
                            ),
                        }
                        return [bound_candidate], bound_candidate, "ordinal_geometry"
                if shared_operation_controller and shared_controller_root:
                    shared_matches = [
                        candidate
                        for candidate in inventory
                        if _candidate_physical_operation_key(candidate)
                        == shared_controller_root
                    ]
                    if shared_matches:
                        return shared_matches, shared_matches[0], "generic_family"
                reusable = [
                    candidate
                    for candidate in inventory
                    if shared_operation_controller
                    or lifecycle_role
                    or _candidate_physical_operation_key(candidate)
                    not in used_operation_roots
                ]
                own_label_options = [
                    candidate
                    for candidate in reusable
                    if _candidate_own_label_is_unique_target_key(
                        candidate,
                        source_target,
                        declared_targets=list(dict.fromkeys(operation_sources)),
                        action=locator_action,
                    )
                ]
                eligible = [
                    candidate
                    for candidate in reusable
                    if len(set(operation_sources)) <= 1
                    or not _candidate_is_reserved_for_other_declared_target(
                        candidate,
                        target=source_target,
                        declared_targets=list(dict.fromkeys(operation_sources)),
                        action=locator_action,
                    )
                ]
                options = own_label_options or [
                    candidate
                    for candidate in candidates_for_target(
                        inventory,
                        source_target,
                        locator_action,
                    )
                    if candidate in eligible
                ]
                candidate = options[0] if options else None
                match_kind = (
                    _candidate_target_match_kind(
                        candidate,
                        source_target,
                        action=locator_action,
                    )
                    if candidate is not None
                    else "none"
                )
                if candidate in own_label_options:
                    match_kind = "semantic_alias"
                if (
                    candidate is not None
                    and match_kind not in _HIGH_CONFIDENCE_TARGET_MATCHES
                    and any(
                        _candidate_own_text_matches_declared_target(candidate, alias)
                        for alias in target_aliases.get(source_target, ())
                    )
                ):
                    match_kind = "semantic_alias"
                return options, candidate, match_kind

            source_options, source_candidate, source_match_kind = resolve_source(
                current_candidates
            )
            coordinate_surface_controller = bool(
                strategy_id == "interaction.pointer_position_field"
                and locator_action == "mousemove"
            )
            if coordinate_surface_controller:
                pointer_surfaces = _shared_mousemove_coordinate_surfaces(
                    current_candidates
                )
                if len(pointer_surfaces) == 1:
                    source_candidate = {
                        **pointer_surfaces[0],
                        "locator_binding": {
                            "status": "selected",
                            "tier": "unique_runtime_pointer_listener",
                            "decision": {"confidence": "high"},
                        },
                    }
                    source_options = [source_candidate]
                    source_match_kind = "generic_family"
            if (
                source_candidate is None
                or source_match_kind not in _HIGH_CONFIDENCE_TARGET_MATCHES
                or _candidate_binding_is_ambiguous(
                    source_candidate,
                    source_target,
                    declared_targets=list(dict.fromkeys(operation_sources)),
                    action=locator_action,
                    shared_controller=(
                        shared_operation_controller or coordinate_surface_controller
                    ),
                )
                or _requires_visual_subtarget_locator(
                    source_candidate,
                    source_target,
                    action=locator_action,
                )
            ):


                page.wait_for_timeout(250)
                retry_candidates, _ = discover(page)
                (
                    retry_options,
                    retry_candidate,
                    retry_match_kind,
                ) = resolve_source(retry_candidates)
                if (
                    retry_candidate is not None
                    and retry_match_kind in _HIGH_CONFIDENCE_TARGET_MATCHES
                    and not _candidate_binding_is_ambiguous(
                        retry_candidate,
                        source_target,
                        declared_targets=list(dict.fromkeys(operation_sources)),
                        action=locator_action,
                        shared_controller=(
                            shared_operation_controller
                            or coordinate_surface_controller
                        ),
                    )
                    and not _requires_visual_subtarget_locator(
                        retry_candidate,
                        source_target,
                        action=locator_action,
                    )
                ):
                    current_candidates = retry_candidates
                    source_options = retry_options
                    source_candidate = retry_candidate
                    source_match_kind = retry_match_kind
            source_locator: Dict[str, Any] = (
                {
                    "tier": "ordinal_geometry",
                    "target": source_target,
                    "action": locator_action,
                    "status": "selected",
                    "decision": {
                        "confidence": "high",
                        "reason_code": "continuous_ordinal_homogeneous_geometry",
                    },
                }
                if source_match_kind == "ordinal_geometry"
                else {"status": "not_needed"}
            )
            if (
                source_candidate is None
                or source_match_kind not in _HIGH_CONFIDENCE_TARGET_MATCHES
                or _candidate_binding_is_ambiguous(
                    source_candidate,
                    source_target,
                    declared_targets=list(dict.fromkeys(operation_sources)),
                    action=locator_action,
                    shared_controller=(
                        shared_operation_controller or coordinate_surface_controller
                    ),
                )
                or _requires_visual_subtarget_locator(
                    source_candidate,
                    source_target,
                    action=locator_action,
                )
            ):
                locator_candidates = [
                    candidate
                    for candidate in current_candidates
                    if shared_operation_controller
                    or lifecycle_role
                    or _candidate_physical_operation_key(candidate)
                    not in used_operation_roots
                ]
                source_candidate, source_locator = _bounded_model_target(
                    page,
                    target=source_target,
                    action=locator_action,
                    candidates=locator_candidates,
                    contract=contract,
                    out_dir=out_dir,
                    artifact_prefix=f"{artifact_prefix}_{operation_id}_source",
                    listed_candidates_only=True,
                )
                locator_fallbacks.append(source_locator)
                if _candidate_binding_is_ambiguous(
                    source_candidate,
                    source_target,
                    declared_targets=list(dict.fromkeys(operation_sources)),
                    action=locator_action,
                    shared_controller=(
                        shared_operation_controller or coordinate_surface_controller
                    ),
                    bounded_selection=source_locator.get("status") == "selected",
                ):
                    source_locator = {
                        **source_locator,
                        "status": "unresolved",
                        "reason_code": "candidate_spans_multiple_declared_targets",
                    }
                    source_candidate = None
                if _requires_visual_subtarget_locator(
                    source_candidate,
                    source_target,
                    action=locator_action,
                ):
                    source_locator = {
                        **source_locator,
                        "status": "unresolved",
                        "reason_code": "broad_visual_surface_not_point_bound",
                    }
                    source_candidate = None
                if source_candidate is not None:
                    source_candidate = {
                        **source_candidate,
                        "locator_binding": source_locator,
                    }
                    source_match_kind = str(source_locator.get("tier") or "bounded_locator_model")
            destination_candidate: Optional[Dict[str, Any]] = None
            destination_locator: Dict[str, Any] = {"status": "not_needed"}
            if destination_target:
                destination_inventory = _hover_motion_response_inventory(page)
                destination_options = candidates_for_target(
                    destination_inventory,
                    destination_target,
                    "inspect",
                )
                destination_candidate = (
                    destination_options[0] if destination_options else None
                )
                destination_match_kind = (
                    _candidate_target_match_kind(
                        destination_candidate,
                        destination_target,
                        action="inspect",
                    )
                    if destination_candidate is not None
                    else "none"
                )
                if (
                    destination_candidate is None
                    or destination_match_kind not in _HIGH_CONFIDENCE_TARGET_MATCHES
                ):
                    destination_candidate, destination_locator = _bounded_model_target(
                        page,
                        target=destination_target,
                        action="inspect",
                        candidates=destination_inventory,
                        contract=contract,
                        out_dir=out_dir,
                        artifact_prefix=f"{artifact_prefix}_{operation_id}_destination",
                    )
                    locator_fallbacks.append(destination_locator)
            source_confidence = (
                str((source_locator.get("decision") or {}).get("confidence") or "low")
                if source_locator.get("status") == "selected"
                else "high"
                if source_match_kind in _HIGH_CONFIDENCE_TARGET_MATCHES
                else "low"
            )
            destination_confidence = (
                str((destination_locator.get("decision") or {}).get("confidence") or "low")
                if destination_locator.get("status") == "selected"
                else "high"
                if not destination_target or destination_candidate is not None
                else "low"
            )
            source_root = (
                _candidate_physical_operation_key(source_candidate)
                if source_candidate is not None
                else ""
            )
            source_root_reused = bool(
                source_root
                and not shared_operation_controller
                and not lifecycle_role
                and source_root in used_operation_roots
            )
            if (
                source_root_reused
                and action in {"click", "double_click"}
                and source_candidate is not None
                and source_candidate.get("why") == "bounded-surface-point"
            ):
                surface_eval_id = str(source_candidate.get("source_eval_id") or "")
                surface_candidate = next(
                    (
                        candidate
                        for candidate in current_candidates
                        if str(candidate.get("eval_id") or "") == surface_eval_id
                    ),
                    None,
                )
                refinement_candidates = (
                    _surface_point_refinement_candidates(
                        source_candidate,
                        surface_candidate,
                    )
                    if surface_candidate is not None
                    else []
                )
                if refinement_candidates:
                    refined_candidate, refinement_locator = _bounded_model_target(
                        page,
                        target=source_target,
                        action=locator_action,
                        candidates=refinement_candidates,
                        contract=contract,
                        out_dir=out_dir,
                        artifact_prefix=(
                            f"{artifact_prefix}_{operation_id}_source_binding_refinement"
                        ),
                        listed_candidates_only=True,
                    )
                    locator_fallbacks.append(refinement_locator)
                    refined_root = (
                        _candidate_physical_operation_key(refined_candidate)
                        if refined_candidate is not None
                        else ""
                    )
                    if (
                        refined_candidate is not None
                        and str(
                            (refinement_locator.get("decision") or {}).get(
                                "confidence"
                            )
                            or "low"
                        )
                        == "high"
                        and refined_root not in used_operation_roots
                    ):
                        source_candidate = {
                            **refined_candidate,
                            "locator_binding": refinement_locator,
                        }
                        source_locator = refinement_locator
                        source_match_kind = str(
                            refinement_locator.get("tier")
                            or "bounded_locator_model"
                        )
                        source_confidence = "high"
                        source_root = refined_root
                        source_root_reused = False
            binding_valid = bool(
                source_candidate is not None
                and source_confidence == "high"
                and not source_root_reused
                and (
                    not destination_target
                    or destination_candidate is not None
                    and destination_confidence == "high"
                )
            )
            if not binding_valid:
                ambiguous_semantic_candidate = any(
                    _candidate_target_match_kind(
                        candidate,
                        source_target,
                        action=locator_action,
                    )
                    == "ancestor_context"
                    and _candidate_action_affinity(candidate, locator_action) >= 3
                    for candidate in source_options
                )
                anonymous_action_surface = _semantic_binding_uncertain(
                    current_candidates,
                    [],
                    [source_target],
                    action=locator_action,
                )
                locator_failed = (
                    source_locator.get("status") == "error"
                    or destination_locator.get("status") == "error"
                )
                terminal_status = (
                    "target_absent_confirmed"
                    if not locator_failed
                    and not source_root_reused
                    and not ambiguous_semantic_candidate
                    and not anonymous_action_surface
                    else "locator_unresolved_or_unsupported"
                )
                if terminal_status == "target_absent_confirmed":
                    confirmed_absent_operation_sources.add(source_identity)
                declared_target_outcomes.append(
                    {
                        "target": unit_label,
                        "unit_id": unit_id,
                        "operation_id": operation_id,
                        "source_target": source_target,
                        "destination_target": destination_target or None,
                        "checkpoint": checkpoint_label or None,
                        "located": False,
                        "action": action,
                        "clicked": False,
                        "hovered": False,
                        "dragged": False,
                        "action_delivery_verified": False,
                        "target_binding_confidence": "low",
                        "initial_state_observed": False,
                        "accepted_response": False,
                        "runtime_valid": True,
                        "target_snapshot": None,
                        "destination_snapshot": destination_candidate,
                        "episode": None,
                        "candidate_attempts": [],
                        "terminal_status": terminal_status,
                        "target_match_kind": source_match_kind,
                        "evaluator_invalid_reason": (
                            (
                                "declared_operation_destination_unresolved"
                                if source_candidate is not None and destination_target
                                else "declared_operation_source_unresolved"
                            )
                            if terminal_status == "locator_unresolved_or_unsupported"
                            else None
                        ),
                    }
                )
                continue
            if source_root and not shared_operation_controller and not lifecycle_role:
                used_operation_roots.add(source_root)
            if source_root and shared_operation_controller and not shared_controller_root:
                shared_controller_root = source_root
            operation_ordinal = int(operation.get("ordinal") or 1)
            initial_progress = (
                _bound_control_progress_counter(
                    page,
                    source_candidate,
                    expected_total=len(exact_operations),
                )
                if strategy_id == "process.manual_step_sequence"
                and shared_operation_controller
                and not lifecycle_role
                else None
            )
            initial_state_observed = bool(
                initial_progress is not None
                and operation_ordinal <= initial_progress[0]
            )
            episode = run_episode(
                page,
                clip,
                source_candidate,
                sig,
                declared_inter,
                out_dir,
                len(episodes) + 1,
                strategy_id,
                artifact_prefix,
                timeline_origin_s=(contract or {}).get("timeline_origin_s"),
                explicit_action="observe" if initial_state_observed else action,
                destination_candidate=destination_candidate,
                checkpoint_label=checkpoint_label,
                checkpoint_ordinal=operation_ordinal,
                checkpoint_count=len(execution_operations),
                drag_landing_variant=str(
                    operation.get("drag_landing_variant") or ""
                ),
                allow_auxiliary_actions=False,
            )
            if initial_state_observed:
                episode["responded"] = True
                episode["accepted_response"] = True
                episode["in_page_responded"] = True
                episode["initial_state_observed"] = True
                episode["state_already_active_before_action"] = True
                episode["initial_state_semantic_attribution"] = (
                    "visible_progress_counter"
                )
                episode["action_delivery_verified"] = False
                episode["physical_pointer_action"] = False
                episode["initial_progress"] = list(initial_progress)
            candidate_attempts = [
                {
                    "episode": episode.get("name"),
                    "target_snapshot": episode.get("target"),
                    "accepted_response": bool(episode.get("accepted_response")),
                    "runtime_valid": bool(episode.get("runtime_valid")),
                    "locator_tier": source_locator.get("tier"),
                }
            ]
            surface_click_needs_refinement = _surface_click_needs_refinement(
                action,
                source_candidate,
                episode,
            )
            if surface_click_needs_refinement and episode.get("accepted_response"):
                episode["accepted_response"] = False
                episode["in_page_responded"] = False
                episode["change_kind"] = "none"
                candidate_attempts[0]["accepted_response"] = False
                evidence = episode.setdefault("evidence", {})
                evidence["response_rejected_reason"] = (
                    "coarse_surface_visual_change_requires_refinement"
                )
                for event in (episode.get("action_timeline") or {}).get("events") or []:
                    if event.get("phase") == "feedback_observation":
                        event["accepted_response"] = False
            if (
                (
                    action in {"hover", "mousemove"}
                    or surface_click_needs_refinement
                )
                and source_candidate.get("why") == "bounded-surface-point"
            ):
                surface_eval_id = str(source_candidate.get("source_eval_id") or "")
                surface_candidate = next(
                    (
                        candidate
                        for candidate in current_candidates
                        if str(candidate.get("eval_id") or "") == surface_eval_id
                    ),
                    None,
                )
                refinement_candidates = (
                    _surface_point_refinement_candidates(
                        source_candidate,
                        surface_candidate,
                    )
                    if surface_candidate is not None
                    else []
                )
                if refinement_candidates:
                    refined_candidate, refinement_locator = _bounded_model_target(
                        page,
                        target=source_target,
                        action=locator_action,
                        candidates=refinement_candidates,
                        contract=contract,
                        out_dir=out_dir,
                        artifact_prefix=(
                            f"{artifact_prefix}_{operation_id}_source_refinement"
                        ),
                        listed_candidates_only=True,
                    )
                    locator_fallbacks.append(refinement_locator)
                    if (
                        refined_candidate is not None
                        and str(
                            (refinement_locator.get("decision") or {}).get(
                                "confidence"
                            )
                            or "low"
                        )
                        == "high"
                    ):
                        refined_candidate = {
                            **refined_candidate,
                            "locator_binding": refinement_locator,
                        }
                        refined_episode = run_episode(
                            page,
                            clip,
                            refined_candidate,
                            sig,
                            declared_inter,
                            out_dir,
                            len(episodes) + 1,
                            strategy_id,
                            f"{artifact_prefix}_{operation_id}_refinement",
                            timeline_origin_s=(contract or {}).get(
                                "timeline_origin_s"
                            ),
                            explicit_action=action,
                            destination_candidate=destination_candidate,
                            checkpoint_label=checkpoint_label,
                            checkpoint_ordinal=int(operation.get("ordinal") or 1),
                            checkpoint_count=len(execution_operations),
                            drag_landing_variant=str(
                                operation.get("drag_landing_variant") or ""
                            ),
                            allow_auxiliary_actions=False,
                        )
                        candidate_attempts.append(
                            {
                                "episode": refined_episode.get("name"),
                                "target_snapshot": refined_episode.get("target"),
                                "accepted_response": bool(
                                    refined_episode.get("accepted_response")
                                ),
                                "runtime_valid": bool(
                                    refined_episode.get("runtime_valid")
                                ),
                                "locator_tier": refinement_locator.get("tier"),
                            }
                        )


                        if (
                            refined_episode.get("accepted_response")
                            or not episode.get("accepted_response")
                        ):
                            episode = refined_episode
                            source_candidate = refined_candidate
                            source_locator = refinement_locator
                            source_match_kind = str(
                                refinement_locator.get("tier")
                                or "bounded_locator_model"
                            )
            if not shared_operation_controller and not lifecycle_role:
                final_source_root = _candidate_physical_operation_key(source_candidate)
                if final_source_root:
                    used_operation_roots.add(final_source_root)
            episode["declared_target"] = unit_label
            episode["declared_unit_id"] = unit_id
            episode["operation_id"] = operation_id
            episode["lifecycle_role"] = lifecycle_role or None
            machine_active_hint = (
                True
                if action in {"click", "double_click"}
                and _candidate_initial_state_observed(source_candidate)
                else None
            )
            episode["initial_state_observed"] = machine_active_hint
            episode["state_already_active_before_action"] = machine_active_hint
            episode["initial_state_semantic_attribution"] = (
                "machine_confirmed" if machine_active_hint is True else "judge_required"
            )
            episode["source_target"] = source_target
            episode["destination_target"] = destination_target or None
            episode["declared_checkpoint"] = (
                {"id": unit_id, "label": checkpoint_label}
                if checkpoint_label
                else None
            )
            episode["required_state_path"] = str(
                operation.get("required_state_path") or ""
            ) or None
            episode["target_binding_confidence"] = "high"
            episode["target_match_kind"] = (
                str(source_locator.get("tier") or "bounded_locator_model")
                if source_locator.get("status") == "selected"
                else source_match_kind
            )
            episodes.append(episode)


            page_navigated_away = episode.get("change_kind") == "navigation"
            outcome_terminal_status = (
                "action_navigated_off_contract_page"
                if page_navigated_away
                else "executed"
            )
            declared_target_outcomes.append(
                {
                    "target": unit_label,
                    "unit_id": unit_id,
                    "operation_id": operation_id,
                    "source_target": source_target,
                    "destination_target": destination_target or None,
                    "checkpoint": checkpoint_label or None,
                    "required_state_path": str(
                        operation.get("required_state_path") or ""
                    ) or None,
                    "drag_landing_variant": str(
                        operation.get("drag_landing_variant") or ""
                    ) or None,
                    "located": True,
                    "action": action,
                    "clicked": bool(
                        action in {"click", "double_click"}
                        and not initial_state_observed
                        and not episode.get("action_error")
                        and not page_navigated_away
                    ),
                    "hovered": bool(
                        action in {"hover", "mousemove"}
                        and not episode.get("action_error")
                        and not page_navigated_away
                    ),
                    "dragged": bool(
                        action == "drag"
                        and not episode.get("action_error")
                        and not page_navigated_away
                    ),
                    "action_delivery_verified": bool(
                        episode.get("action_delivery_verified")
                        and not page_navigated_away
                    ),
                    "page_navigated_off_contract": page_navigated_away,
                    "target_binding_confidence": "high",
                    "target_match_kind": source_match_kind,
                    "accepted_response": bool(episode.get("accepted_response")),
                    "initial_state_observed": bool(
                        initial_state_observed
                        or episode.get("initial_state_observed")
                    ),
                    "state_already_active_before_action": episode.get(
                        "state_already_active_before_action"
                    ),
                    "initial_state_semantic_attribution": episode.get(
                        "initial_state_semantic_attribution"
                    ),
                    "semantic_text_changed": bool(
                        (episode.get("evidence") or {}).get("dom_text_changed")
                    ),
                    "visual_changed": bool(
                        (episode.get("evidence") or {}).get("local_responded")
                        or float(
                            (episode.get("evidence") or {}).get(
                                "effective_adjusted_pixel_delta"
                            )
                            or 0
                        )
                        > 0
                    ),
                    "runtime_valid": bool(episode.get("runtime_valid")),
                    "target_snapshot": episode.get("target"),
                    "destination_snapshot": destination_candidate,
                    "episode": episode.get("name"),
                    "episode_ids": [episode.get("name")]
                    if episode.get("name")
                    else [],
                    "candidate_attempts": candidate_attempts,
                    "terminal_status": outcome_terminal_status,
                    "lifecycle_role": lifecycle_role or None,
                }
            )

        declared_target_order = {
            str(operation.get("unit_label") or ""): index
            for index, operation in enumerate(exact_operations)
        }
        declared_target_outcomes.sort(
            key=lambda row: declared_target_order.get(
                str(row.get("target") or ""),
                len(exact_operations),
            )
        )
    elif declared_targets and (
        declared_inter.get("click")
        or declared_inter.get("hover")
        or declared_inter.get("mousemove")
        or declared_inter.get("drag")
    ):
        pending = list(declared_targets)
        used_semantic_roots: set[str] = set()
        declared_action = (
            "click" if declared_inter.get("click")
            else "drag" if declared_inter.get("drag")
            else "mousemove" if declared_inter.get("mousemove")
            else "hover"
        )


        limit = declared_operation_budget
        while pending and used < limit:
            after_other_target = any(
                row.get("accepted_response") and row.get("runtime_valid")
                for row in declared_target_outcomes
            )
            if declared_inter.get("hover") or declared_inter.get("mousemove"):
                page.mouse.move(4, 4)
                page.wait_for_timeout(180)
            current_candidates, _ = discover(page)
            current_candidates = sorted(
                current_candidates,
                key=lambda candidate: _contractual_candidate_priority(
                    candidate,
                    declared_inter,
                    declared_motifs,
                    contract,
                ),
            )
            choices = [
                (
                    target,
                    [
                        candidate
                        for candidate in candidates_for_target(current_candidates, target, declared_action)
                        if len(declared_targets) <= 1
                        or not candidate.get("semantic_root_key")
                        or str(candidate.get("semantic_root_key")) not in used_semantic_roots
                        if not _candidate_is_reserved_for_other_declared_target(
                            candidate,
                            target=target,
                            declared_targets=declared_targets,
                            action=declared_action,
                        )
                    ],
                )
                for target in pending
            ]
            if declared_inter.get("click") or declared_inter.get("hover") or declared_inter.get("mousemove"):
                non_active = next(
                    (
                        (target, candidates)
                        for target, candidates in choices
                        if candidates and not candidates[0].get("active_like")
                    ),
                    None,
                )
                selected = non_active or next(((target, candidates) for target, candidates in choices if candidates), None)
            else:
                selected = next(((target, candidates) for target, candidates in choices if candidates), None)
            locator_target = selected[0] if selected else pending[0]
            deterministic_options = selected[1] if selected else []
            deterministic_match = (
                _candidate_target_match_kind(
                    deterministic_options[0],
                    locator_target,
                    action=declared_action,
                )
                if deterministic_options
                else "none"
            )
            if (
                strategy_id == "interaction.pointer_position_field"
                and declared_action == "mousemove"
                and (
                    selected is None
                    or deterministic_match not in {"exact_own_label", "generic_family"}
                )
            ):
                pointer_surfaces = [
                    candidate
                    for candidate in current_candidates
                    if not _is_nav_like(candidate)
                    and candidate.get("hit_test") is not False
                    and {
                        str(value).lower()
                        for value in candidate.get("listener_types") or []
                    }
                    & {"mousemove", "pointermove"}
                ]
                if len(pointer_surfaces) == 1:
                    pointer_candidate = {
                        **pointer_surfaces[0],
                        "locator_binding": {
                            "status": "selected",
                            "tier": "unique_runtime_pointer_listener",
                            "decision": {"confidence": "high"},
                        },
                    }
                    selected = (locator_target, [pointer_candidate])
                    deterministic_match = "generic_family"
            if selected is None or deterministic_match not in {"exact_own_label", "generic_family"}:


                selected = None
                model_candidate, locator_trace = _bounded_model_target(
                    page,
                    target=locator_target,
                    action=declared_action,
                    candidates=current_candidates,
                    contract=contract,
                    out_dir=out_dir,
                    artifact_prefix=artifact_prefix,
                )
                locator_fallbacks.append(locator_trace)
                if model_candidate is not None:


                    model_candidate = {**model_candidate, "locator_binding": locator_trace}
                    selected = (locator_target, [model_candidate])
            if selected is None:
                declared_target_outcomes.append(
                    {
                        "target": locator_target,
                        "located": False,
                        "action": declared_action,
                        "clicked": False,
                        "hovered": False,
                        "dragged": False,
                        "action_delivery_verified": False,
                        "target_match_kind": "unresolved",
                        "target_binding_confidence": "low",
                        "initial_state_observed": False,
                        "triggered_from_neutral_state": False,
                        "verified_after_switch": after_other_target,
                        "accepted_response": False,
                        "semantic_text_changed": False,
                        "visual_changed": False,
                        "runtime_valid": True,
                        "target_snapshot": None,
                        "target_snapshot_identity_verified": False,
                        "episode": None,
                        "candidate_attempts": [],
                        "resolution_aliases": list(target_aliases.get(locator_target, ())),
                        "evaluator_invalid_reason": "declared_target_binding_unresolved",
                    }
                )
                pending.remove(locator_target)
                continue
            target, candidate_options = selected
            if declared_action == "hover":
                expanded_options: List[Dict[str, Any]] = []
                for option in candidate_options[:3]:
                    expanded_options.extend(_canvas_grid_candidates(option))
                candidate_options = expanded_options or candidate_options
            attempts: List[Dict[str, Any]] = []
            attempt_episodes: List[Dict[str, Any]] = []
            ep: Dict[str, Any] = {}
            candidate = candidate_options[0]
            for candidate in candidate_options[:1]:
                if used >= limit:
                    break
                ep = run_episode(
                    page,
                    clip,
                    candidate,
                    sig,
                    declared_inter,
                    out_dir,
                    used + 1,
                    strategy_id,
                    artifact_prefix,
                    timeline_origin_s=(contract or {}).get("timeline_origin_s"),
                    allow_auxiliary_actions=False,
                )
                ep["declared_target"] = target
                match_kind = _candidate_target_match_kind(candidate, target, action=declared_action)
                locator_binding = candidate.get("locator_binding") or {}
                if locator_binding.get("status") == "selected":
                    match_kind = str(locator_binding.get("tier") or "bounded_locator_model")
                ep["target_match_kind"] = match_kind
                ep["target_binding_confidence"] = (
                    str((locator_binding.get("decision") or {}).get("confidence") or "low")
                    if locator_binding.get("status") == "selected"
                    else "high" if match_kind in {"exact_own_label", "generic_family"}
                    else "medium" if match_kind == "ancestor_context"
                    else "low"
                )
                ep["locator_binding"] = locator_binding or None
                machine_active_hint = (
                    True
                    if declared_action in {"click", "double_click"}
                    and _candidate_initial_state_observed(candidate)
                    else None
                )
                ep["initial_state_observed"] = machine_active_hint
                ep["state_already_active_before_action"] = machine_active_hint
                ep["initial_state_semantic_attribution"] = (
                    "machine_confirmed"
                    if machine_active_hint is True
                    else "judge_required"
                )
                ep["triggered_from_neutral_state"] = True
                ep["verified_after_switch"] = after_other_target
                episodes.append(ep)
                attempt_episodes.append(ep)
                attempts.append(
                    {
                        "episode": ep.get("name"),
                        "target_snapshot": ep.get("target"),
                        "accepted_response": bool(ep.get("accepted_response")),
                        "runtime_valid": bool(ep.get("runtime_valid")),
                    }
                )
                used += 1
                if (
                    ep.get("accepted_response")
                    and ep.get("runtime_valid")
                    and ep.get("target_binding_confidence") == "high"
                ):
                    break
            ep = _representative_target_episode(attempt_episodes) or ep
            target_identity_verified = ep.get("target_binding_confidence") == "high"
            declared_target_outcomes.append(
                {
                    "target": target,
                    "located": True,
                    "action": ep.get("action"),
                    "clicked": bool(ep.get("action") == "click" and not ep.get("action_error")),
                    "hovered": bool(ep.get("action") == "hover" and not ep.get("action_error")),
                    "dragged": bool(ep.get("action") == "drag" and not ep.get("action_error")),
                    "action_delivery_verified": bool(ep.get("action_delivery_verified")),
                    "target_match_kind": ep.get("target_match_kind"),
                    "target_binding_confidence": ep.get("target_binding_confidence"),
                    "initial_state_observed": ep.get("initial_state_observed"),
                    "state_already_active_before_action": ep.get(
                        "state_already_active_before_action"
                    ),
                    "initial_state_semantic_attribution": ep.get(
                        "initial_state_semantic_attribution"
                    ),
                    "triggered_from_neutral_state": True,
                    "verified_after_switch": after_other_target,
                    "accepted_response": bool(ep.get("accepted_response")),
                    "dom_text_changed": bool((ep.get("evidence") or {}).get("dom_text_changed")),
                    "semantic_text_changed": bool((ep.get("evidence") or {}).get("dom_text_changed")),
                    "visual_changed": bool(
                        (ep.get("evidence") or {}).get("local_responded")
                        or float((ep.get("evidence") or {}).get("effective_adjusted_pixel_delta") or 0) > 0
                    ),
                    "runtime_valid": bool(ep.get("runtime_valid")),
                    "target_snapshot": ep.get("target") if target_identity_verified else None,
                    "unverified_target_snapshot": None if target_identity_verified else ep.get("target"),
                    "target_snapshot_identity_verified": target_identity_verified,
                    "episode": ep.get("name"),
                    "candidate_attempts": attempts,
                    "resolution_aliases": list(target_aliases.get(target, ())),
                }
            )
            selected_target = ep.get("target") or {}
            if selected_target.get("semantic_root_key"):
                used_semantic_roots.add(str(selected_target.get("semantic_root_key")))
            pending.remove(target)
        declared_target_order = {target: index for index, target in enumerate(declared_targets)}
        for target in pending:
            current_candidates, _ = discover(page)
            candidates = candidates_for_target(current_candidates, target, declared_action)
            candidate = candidates[0] if candidates else None
            declared_target_outcomes.append(
                {
                    "target": target,
                    "located": candidate is not None,
                    "action": (
                        "click" if declared_inter.get("click")
                        else "drag" if declared_inter.get("drag")
                        else "hover"
                    ),
                    "clicked": False,
                    "hovered": False,
                    "initial_state_observed": False,
                    "triggered_from_neutral_state": False,
                    "accepted_response": False,
                    "semantic_text_changed": False,
                    "visual_changed": False,
                    "runtime_valid": True,
                    "target_snapshot": candidate,
                    "episode": None,
                    "resolution_aliases": list(target_aliases.get(target, ())),
                }
            )
        repeat_declared = bool(action_params.get("repeat_declared_target"))
        if repeat_declared and (declared_inter.get("hover") or declared_inter.get("mousemove")):


            if any(row.get("accepted_response") and row.get("runtime_valid") for row in declared_target_outcomes):
                for outcome in [
                    row for row in declared_target_outcomes
                    if not row.get("accepted_response") or not row.get("verified_after_switch")
                ]:
                    if used >= limit:
                        break
                    page.mouse.move(4, 4)
                    page.wait_for_timeout(180)
                    current_candidates, _ = discover(page)
                    candidate_options = candidates_for_target(
                        current_candidates,
                        str(outcome.get("target") or ""),
                        "hover",
                    )
                    retry_attempts = []
                    for candidate in candidate_options[:3]:
                        if used >= limit:
                            break
                        ep = run_episode(
                            page,
                            clip,
                            candidate,
                            sig,
                            declared_inter,
                            out_dir,
                            used + 1,
                            strategy_id,
                            artifact_prefix,
                            timeline_origin_s=(contract or {}).get("timeline_origin_s"),
                            allow_auxiliary_actions=False,
                        )
                        ep["declared_target"] = outcome.get("target")
                        ep["triggered_from_neutral_state"] = True
                        ep["verified_after_switch"] = True
                        episodes.append(ep)
                        used += 1
                        retry_attempts.append(
                            {
                                "episode": ep.get("name"),
                                "target_snapshot": ep.get("target"),
                                "accepted_response": bool(ep.get("accepted_response")),
                                "runtime_valid": bool(ep.get("runtime_valid")),
                                "verified_after_switch": True,
                            }
                        )
                        if ep.get("accepted_response") and ep.get("runtime_valid"):
                            outcome.update(
                                {
                                    "located": True,
                                    "action": ep.get("action"),
                                    "hovered": not bool(ep.get("action_error")),
                                    "triggered_from_neutral_state": True,
                                    "verified_after_switch": True,
                                    "accepted_response": True,
                                    "dom_text_changed": bool((ep.get("evidence") or {}).get("dom_text_changed")),
                                    "semantic_text_changed": bool((ep.get("evidence") or {}).get("dom_text_changed")),
                                    "visual_changed": bool(
                                        (ep.get("evidence") or {}).get("local_responded")
                                        or float((ep.get("evidence") or {}).get("effective_adjusted_pixel_delta") or 0) > 0
                                    ),
                                    "runtime_valid": True,
                                    "target_snapshot": ep.get("target"),
                                    "episode": ep.get("name"),
                                }
                            )
                            break
                    outcome.setdefault("candidate_attempts", []).extend(retry_attempts)
        verify_cycle = bool(action_params.get("verify_cycle"))
        if (
            verify_cycle
            and strategy_id == "interaction.state_switch_control"
            and len(declared_targets) >= 2
            and used < limit
        ):
            revisit_target = declared_targets[0]
            page.mouse.move(4, 4)
            page.wait_for_timeout(160)
            current_candidates, _ = discover(page)
            revisit_options = candidates_for_target(current_candidates, revisit_target, "click")
            if revisit_options:
                revisit = run_episode(
                    page,
                    clip,
                    revisit_options[0],
                    sig,
                    declared_inter,
                    out_dir,
                    used + 1,
                    strategy_id,
                    artifact_prefix,
                    timeline_origin_s=(contract or {}).get("timeline_origin_s"),
                )
                revisit["declared_target"] = revisit_target
                revisit["state_cycle_revisit"] = True
                episodes.append(revisit)
                used += 1
                state_switch_cycle = {
                    "revisited_target": revisit_target,
                    "action_delivery_verified": bool(revisit.get("action_delivery_verified")),
                    "accepted_response": bool(revisit.get("accepted_response")),
                    "runtime_valid": bool(revisit.get("runtime_valid")),
                    "episode": revisit.get("name"),
                }
            else:
                state_switch_cycle = {
                    "revisited_target": revisit_target,
                    "action_delivery_verified": False,
                    "accepted_response": False,
                    "runtime_valid": True,
                    "episode": None,
                }
            restoration = _restore_declared_control_combination(
                page,
                declared_targets,
                (state_switch_initial or {}).get("combination") or [],
            )
            reset_png, reset_state, reset_gray = capture_state(page, clip)
            reset_name = f"{_artifact_name(artifact_prefix, 'state_switch')}_reset.png"
            (out_dir / reset_name).write_bytes(reset_png)
            revisit_accepted = bool((state_switch_cycle or {}).get("accepted_response"))
            initial_visible_text = str(((state_switch_initial or {}).get("state") or {}).get("visibleText") or "")
            reset_visible_text = str(reset_state.get("visibleText") or "")
            state_switch_cycle.update(
                {
                    "revisit_accepted_response": revisit_accepted,
                    "accepted_response": bool(
                        revisit_accepted and restoration["full_initial_combination_restored"]
                    ),
                    "initial_combination": (state_switch_initial or {}).get("combination") or [],
                    **restoration,
                    "visible_text_restored": _normalize_target_text(initial_visible_text)
                    == _normalize_target_text(reset_visible_text),
                    "reset_pixel_delta_from_initial": round(
                        frame_energy((state_switch_initial or {}).get("gray"), reset_gray),
                        5,
                    ) if (state_switch_initial or {}).get("gray") is not None else None,
                    "shots": {
                        "initial": (state_switch_initial or {}).get("shot"),
                        "reset": reset_name,
                    },
                }
            )
        declared_target_outcomes.sort(key=lambda row: declared_target_order.get(str(row.get("target")), len(declared_targets)))
    else:
        for cand in cands:
            if used >= max_eps:
                break
            if has_declared_contract and has_non_nav_candidate and _is_nav_like(cand):
                continue
            if (
                cand["type"] == "click"
                and not cand["text"]
                and cand["tag"] not in ("button", "a")
                and not (declared_inter.get("click") or declared_inter.get("hover") or declared_inter.get("drag"))
            ):
                continue
            ep = run_episode(
                page,
                clip,
                cand,
                sig,
                declared_inter,
                out_dir,
                used + 1,
                strategy_id,
                artifact_prefix,
                timeline_origin_s=(contract or {}).get("timeline_origin_s"),
            )
            episodes.append(ep)
            used += 1
            if (
                has_declared_contract
                and ep.get("in_page_responded")
                and ep.get("change_kind") == "in_page"
                and ep.get("action") == "slider"
            ):
                break
    chosen = [
        {
            "action": ep.get("action"),
            "target": ep.get("target"),
            "in_page_responded": ep.get("in_page_responded"),
            "change_kind": ep.get("change_kind"),
        }
        for ep in episodes
    ]
    confidence = "low"
    if any(ep.get("in_page_responded") and ep.get("change_kind") == "in_page" for ep in episodes):
        confidence = "high"
    elif any(c.get("contract_hit_count", 0) > 0 and not c.get("nav_like") for c in candidate_sample):
        confidence = "medium"
    declared_action = (
        "slider" if declared_inter.get("slider")
        else "drag" if declared_inter.get("drag")
        else "mousemove" if declared_inter.get("mousemove")
        else "text-input" if declared_inter.get("input")
        else "hover" if declared_inter.get("hover")
        else "click"
    )
    resolution_candidates = _resolution_candidate_pool(
        cands,
        declared_targets,
        action=declared_action,
        aliases=target_aliases,
    )
    actionable_candidates = [
        row for row in resolution_candidates
        if not _is_nav_like(row)
        and _candidate_action_affinity(row, declared_action) >= 3
    ]
    weak_action_candidates = [
        row for row in resolution_candidates
        if not _is_nav_like(row)
        and _candidate_action_affinity(row, declared_action) > 0
    ]
    semantic_binding_uncertain = _semantic_binding_uncertain(
        cands,
        resolution_candidates,
        declared_targets,
        action=declared_action,
    )
    listeners = set(sig.get("listeners") or ())
    navigation_verified = (contract or {}).get("evidence_page_verified")
    active_page_inaccessible = bool(
        navigation_verified is False
        or (
            navigation_verified is None
            and (sig.get("static_hints") or {}).get("activeSlideFound")
            and not (sig.get("static_hints") or {}).get("activeSlideInViewport")
        )
    )
    visible_target_surface_missing = bool(
        navigation_verified is True
        and (sig.get("static_hints") or {}).get("activeSlideFound")
        and not (sig.get("static_hints") or {}).get("activeSlideInViewport")
    )
    unresolved_visual_surface = bool(
        not visible_target_surface_missing
        and declared_targets
        and any(
            (
                row.get("type") == "canvas"
                or row.get("tag") in {"canvas", "svg"}
                or (row.get("type") == "visual" and not str(row.get("text") or "").strip())
            )
            and not _is_nav_like(row)
            and row.get("hit_test") is not False
            for row in cands
        )
        and not weak_action_candidates
    )
    locator_failed = any(row.get("status") == "error" for row in locator_fallbacks)
    static_hints = sig.get("static_hints") or {}


    global_action_hint = bool(
        navigation_verified is None
        and (
            declared_action == "hover" and static_hints.get("hoverCss")
            or declared_action == "drag" and sig.get("drag")
            or declared_action == "mousemove" and sig.get("hover")
            or declared_action == "click" and listeners
        )
    )
    source_behavior_present = bool(
        not visible_target_surface_missing
        and (
            global_action_hint
            or any(
                not _is_nav_like(row)
                and _candidate_action_affinity(row, declared_action) >= 3
                for row in resolution_candidates
            )
        )
    )
    actionable_binding_uncertain = bool(
        semantic_binding_uncertain and (actionable_candidates or weak_action_candidates)
    )
    exhaustive_search_complete = bool(
        declared_targets
        and not locator_failed
        and (
            visible_target_surface_missing
            or (
                not active_page_inaccessible
                and not actionable_binding_uncertain
                and not unresolved_visual_surface
                and not source_behavior_present
            )
        )
    )
    absence_confirmed = bool(
        exhaustive_search_complete
        and not actionable_candidates
        and not weak_action_candidates
    )
    verified_episodes = [
        ep for ep in episodes
        if ep.get("accepted_response")
        and ep.get("runtime_valid")
        and (
            not declared_targets
            or ep.get("target_binding_confidence") == "high"
        )
    ]
    ambiguous_binding_episodes = [
        ep for ep in episodes
        if ep.get("accepted_response")
        and ep.get("runtime_valid")
        and declared_targets
        and ep.get("target_binding_confidence") != "high"
    ]
    ambiguous_binding_attempts = [
        ep for ep in episodes
        if declared_targets
        and ep.get("target_binding_confidence") != "high"
    ]
    high_confidence_delivery_targets = {
        str(row.get("target") or "")
        for row in declared_target_outcomes
        if row.get("target_binding_confidence") == "high"
        and row.get("action_delivery_verified")
        and row.get("runtime_valid") is not False
    }
    required_outcome_labels = (
        [
            str(operation.get("unit_label") or "")
            for operation in exact_operations
            if str(operation.get("unit_label") or "")
        ]
        if exact_operations
        else declared_targets
    )
    all_declared_targets_high_confidence = bool(required_outcome_labels) and all(
        target in high_confidence_delivery_targets for target in required_outcome_labels
    )
    if verified_episodes:
        resolution_status = "verified_response"
    elif all_declared_targets_high_confidence:


        resolution_status = "attempted_no_response"
        confidence = "high"
    elif ambiguous_binding_episodes or ambiguous_binding_attempts:
        resolution_status = "action_delivered_target_binding_ambiguous"
        confidence = "low"
    elif any(
        ep.get("action_delivery_verified")
        and (
            float((ep.get("evidence") or {}).get("ambient_baseline_delta") or 0) > 0.003
            or float((ep.get("evidence") or {}).get("local_ambient_baseline_delta") or 0) > 0.003
        )
        for ep in episodes
    ):
        resolution_status = "action_delivered_response_ambiguous"
    elif episodes:
        resolution_status = "attempted_no_response"
    elif active_page_inaccessible and not visible_target_surface_missing:
        resolution_status = "unresolved_page_inaccessible"
        confidence = "low"
    elif absence_confirmed:
        resolution_status = "confirmed_no_actionable_candidate"
        confidence = "high"
    elif semantic_binding_uncertain or actionable_candidates or weak_action_candidates:
        resolution_status = "unresolved_actionable_candidates"
        confidence = "low"
    elif locator_failed:
        resolution_status = "unresolved_locator_error"
        confidence = "low"
    else:
        resolution_status = "unresolved_no_actionable_candidate"
    checkpoint_outcomes = [
        {
            **row,
            "checkpoint": str(row.get("checkpoint") or ""),
        }
        for row in declared_target_outcomes
        if str(row.get("checkpoint") or "")
    ]
    counted_actions = {"click", "hover", "drag", "mousemove", "wheel", "double_click"}
    observed_action_episode_count = len(
        [
            episode
            for episode in episodes
            if episode.get("action") in counted_actions
        ]
    )
    return {
        "strategy_id": strategy_id,
        "sampling_plan": (contract or {}).get("sampling_plan", {}),
        "target_resolution_trace": {
            "strategy_id": strategy_id,
            "contract_location": (contract or {}).get("location"),
            "target_objects": (contract or {}).get("target_objects", []),
            "trigger": (contract or {}).get("trigger"),
            "expected_observation": (contract or {}).get("expected_observation"),
            "declared_trigger_targets": declared_targets,
            "candidate_count": len(cands),
            "ranked_candidates": candidate_sample[:12],
            "chosen_targets": chosen,
            "per_declared_target_outcomes": declared_target_outcomes,
            "confidence": confidence,
            "resolution_status": resolution_status,
            "actionable_candidate_count": len(actionable_candidates),
            "locator_fallbacks": locator_fallbacks,
            "evaluation_page_restorations": evaluation_page_restorations,
            "search_coverage": {
                "page_accessible": navigation_verified is True or not active_page_inaccessible,
                "visible_target_surface_missing": visible_target_surface_missing,
                "dom_aria_text_candidates": True,
                "event_listener_inventory": True,
                "bbox_cursor_hit_test": True,
                "source_behavior_inventory": True,
                "visual_surface_inventory": True,
                "locator_completed_without_error": not locator_failed,
                "unknown_visual_surface_present": unresolved_visual_surface,
                "source_behavior_present": source_behavior_present,
                "exhaustive_for_confirmed_absence": exhaustive_search_complete,
            },
            "ranking_policy": "Rank by trigger compatibility, semantic target text, rough location, event/listener affordance, visibility, and nav-like exclusion.",
        },
        "discovered_count": len(cands),
        "listeners": sig["listeners"],
        "static_hints": sig.get("static_hints", {}),
        "candidate_sample": candidate_sample,
        "per_declared_target_outcomes": declared_target_outcomes,
        "lifecycle_outcomes": [
            row
            for row in declared_target_outcomes
            if str(row.get("lifecycle_role") or "")
        ],
        "checkpoint_outcomes": checkpoint_outcomes,
        "state_switch_cycle": state_switch_cycle,
        "episodes": episodes,
        "operation_budget": {
            "policy": (
                "exact_declared_operations"
                if exact_operations
                else "adaptive_repeated_physical_control"
                if adaptive_manual_step
                else
                "declared_unit_actions_plus_explicit_lifecycle"
                if explicit_cycle_actions or explicit_repeat_actions
                else "one_real_action_episode_per_declared_unit"
            ),
            "declared_unit_count": (
                len(exact_operations) if exact_operations else len(declared_targets)
            ),
            "explicit_lifecycle_action_count": (
                len(lifecycle_operations)
                + explicit_cycle_actions
                + explicit_repeat_actions
            ),
            "maximum_action_episode_count": declared_operation_budget,
            "observed_action_episode_count": observed_action_episode_count,
            "evaluation_page_restoration_count": len(
                evaluation_page_restorations
            ),
            "within_budget": observed_action_episode_count
            <= declared_operation_budget,
        },
    }
