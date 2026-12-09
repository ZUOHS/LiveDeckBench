from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable


LOCATOR_PROTOCOL_VERSION = "bounded_locator_actor_v3_semantic_surface_point"
ALLOWED_ACTIONS = {"click", "hover", "mousemove", "drag", "slider", "text-input", "inspect"}
ALLOWED_DECISIONS = {"candidate", "visual_coordinate", "unresolved"}


class LocatorProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class LocatorDecision:
    decision: str
    action: str
    candidate_id: str = ""
    x: int | None = None
    y: int | None = None
    confidence: str = "low"
    reason_code: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": LOCATOR_PROTOCOL_VERSION,
            "decision": self.decision,
            "action": self.action,
            "candidate_id": self.candidate_id,
            "x": self.x,
            "y": self.y,
            "confidence": self.confidence,
            "reason_code": self.reason_code,
        }


def project_candidates(
    candidates: Iterable[dict[str, Any]],
    *,
    action: str,
    limit: int = 24,
) -> list[dict[str, Any]]:
    if action not in ALLOWED_ACTIONS:
        raise LocatorProtocolError(f"unsupported locator action: {action}")
    projected: list[dict[str, Any]] = []
    for row in candidates:
        candidate_id = str(row.get("eval_id") or "").strip()
        bbox = row.get("bbox")
        if not candidate_id or not isinstance(bbox, list) or len(bbox) != 4:
            continue
        projected.append(
            {
                "candidate_id": candidate_id,
                "display_id": str(len(projected) + 1),
                "type": str(row.get("type") or ""),
                "tag": str(row.get("tag") or ""),
                "role": str(row.get("role") or ""),
                "text": str(row.get("text") or "")[:160],
                "name": str(row.get("name") or "")[:200],
                "context": str(row.get("context") or "")[:360],
                "listener_types": [str(value) for value in row.get("listener_types") or []][:12],
                "bbox": [int(round(float(value))) for value in bbox],
                "cursor": str(row.get("cursor") or ""),
                "hit_test": row.get("hit_test") is not False,
                "nav_like": bool(row.get("nav_like")),
                "why": str(row.get("why") or ""),
            }
        )
        if len(projected) >= limit:
            break
    return projected


def locator_prompt(
    *,
    action: str,
    target: str,
    contract: dict[str, Any],
    candidates: list[dict[str, Any]],
    viewport: tuple[int, int],
    listed_candidates_only: bool = False,
) -> str:
    if action not in ALLOWED_ACTIONS:
        raise LocatorProtocolError(f"unsupported locator action: {action}")
    payload = {
        "protocol_version": LOCATOR_PROTOCOL_VERSION,
        "task": (
            "Select the intended visual observation region or return unresolved."
            if action == "inspect"
            else "Select the intended interaction target or return unresolved."
        ),
        "declared_action": action,
        "declared_target": target,
        "source_span": contract.get("source_span"),
        "location": contract.get("location"),
        "expected_observation": contract.get("expected_observation"),
        "source_behavior_excerpt": contract.get("source_behavior_excerpt"),
        "viewport": {"width": viewport[0], "height": viewport[1]},
        "candidates": candidates,
        "screenshot_label_mapping": (
            "Each red screenshot marker shows display_id; return its candidate_id."
        ),
        "output_schema": {
            "decision": (
                "candidate | unresolved"
                if listed_candidates_only
                else "candidate | visual_coordinate | unresolved"
            ),
            "action": action,
            "candidate_id": "required only for candidate",
            "x": "integer required only for visual_coordinate",
            "y": "integer required only for visual_coordinate",
            "confidence": "high | medium | low",
            "reason_code": "short enum-like code, no prose chain of thought",
        },
    }
    return (
        "You are a bounded browser target locator, not a success judge. "
        "Choose only a listed candidate ID when one matches the declared target and action. "
        "The target may be expressed by a broader actionable semantic carrier rather than exact label text; "
        "when exact text is on a non-actionable child, choose its nearest listed actionable carrier. "
        "A bounded source excerpt may clarify data-index or event-handler mappings, but never select an unlisted target. "
        + (
            "For inspect, the target need not be actionable; bind the smallest visible semantic carrier that contains the declared visual object. "
            if action == "inspect"
            else ""
        )
        + (
            "Broad Canvas/SVG surfaces have already been divided into numbered local point candidates where needed. "
            "Select the listed point centered on the named sub-object; do not return an arbitrary coordinate. "
            if listed_candidates_only and action in {"click", "hover", "mousemove"}
            else (
                "For hover or mousemove, when the named target is a visible sub-object inside a broad Canvas, SVG, map, chart, "
                "or other custom surface, selecting the whole surface is not precise enough. Return visual_coordinate at the "
                "center of the named sub-object shown in the screenshot. Choose the broad surface candidate only when the "
                "contract targets the surface itself. "
                if action in {"hover", "mousemove"}
                else ""
            )
        )
        + (
            ""
            if listed_candidates_only
            else "Use visual_coordinate only when the target is visibly identifiable but inaccessible in the candidate list. "
        )
        + "Never infer that the action succeeded; Playwright will execute and verify it. "
        "Return one strict JSON object.\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def parse_locator_decision(
    payload: dict[str, Any],
    *,
    action: str,
    candidate_ids: set[str],
    viewport: tuple[int, int],
) -> LocatorDecision:
    if not isinstance(payload, dict):
        raise LocatorProtocolError("locator output must be an object")
    decision = str(payload.get("decision") or "").strip()
    confidence = str(payload.get("confidence") or "low").strip().lower()
    reason_code = str(payload.get("reason_code") or "").strip()[:80]
    if not decision:
        return LocatorDecision(
            decision="unresolved",
            action=action,
            confidence="low",
            reason_code="empty_locator_decision",
        )
    if decision not in ALLOWED_DECISIONS:
        raise LocatorProtocolError(f"invalid locator decision: {decision!r}")
    if action not in ALLOWED_ACTIONS:
        raise LocatorProtocolError("locator action does not match the frozen contract")
    if confidence not in {"high", "medium", "low"}:
        raise LocatorProtocolError(f"invalid locator confidence: {confidence!r}")
    if decision == "candidate":
        candidate_id = str(payload.get("candidate_id") or "").strip()
        if candidate_id not in candidate_ids:
            raise LocatorProtocolError("locator selected a candidate outside the bounded inventory")
        return LocatorDecision(
            decision=decision,
            action=action,
            candidate_id=candidate_id,
            confidence=confidence,
            reason_code=reason_code,
        )
    if decision == "visual_coordinate":
        try:
            x = int(payload["x"])
            y = int(payload["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LocatorProtocolError("visual_coordinate needs integer x/y") from exc
        width, height = viewport
        if not (0 <= x < width and 0 <= y < height):
            raise LocatorProtocolError("visual coordinate is outside the frozen viewport")
        return LocatorDecision(
            decision=decision,
            action=action,
            x=x,
            y=y,
            confidence=confidence,
            reason_code=reason_code,
        )
    return LocatorDecision(
        decision="unresolved",
        action=action,
        confidence=confidence,
        reason_code=reason_code or "no_reliable_target",
    )
