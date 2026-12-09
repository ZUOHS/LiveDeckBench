from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any


def resolve_reset_after_terminal(
    *,
    discover_controls: Callable[[], Sequence[Mapping[str, Any]]],
    is_reset: Callable[[Mapping[str, Any]], bool],
    select_advance: Callable[
        [Sequence[Mapping[str, Any]]], Sequence[Mapping[str, Any]]
    ],
    execute_advance: Callable[[Mapping[str, Any], int], Mapping[str, Any]],
    max_prerequisite_actions: int = 12,
) -> dict[str, Any]:


    prerequisite_actions: list[dict[str, Any]] = []
    for attempt in range(max(0, max_prerequisite_actions) + 1):
        controls = [dict(row) for row in discover_controls()]
        resets = [row for row in controls if is_reset(row)]
        if resets:
            return {
                "reset_controls": resets,
                "prerequisite_actions": prerequisite_actions,
                "terminal_reached": True,
                "resolution_status": "reset_resolved_after_terminal",
                "attempt_count": len(prerequisite_actions),
            }
        if attempt >= max_prerequisite_actions:
            break
        advances = [dict(row) for row in select_advance(controls)]
        if not advances:
            return {
                "reset_controls": [],
                "prerequisite_actions": prerequisite_actions,
                "terminal_reached": False,
                "resolution_status": "no_advance_control_before_terminal",
                "attempt_count": len(prerequisite_actions),
            }
        outcome = dict(execute_advance(advances[0], attempt + 1))
        outcome.setdefault("phase", "replay_prerequisite_terminal_progress")
        outcome.setdefault("action", "click_manual_step_to_replay_terminal")
        prerequisite_actions.append(outcome)
        if not outcome.get("accepted") or outcome.get("deck_navigation_rejected"):
            return {
                "reset_controls": [],
                "prerequisite_actions": prerequisite_actions,
                "terminal_reached": False,
                "resolution_status": "advance_rejected_before_terminal",
                "attempt_count": len(prerequisite_actions),
            }

    return {
        "reset_controls": [],
        "prerequisite_actions": prerequisite_actions,
        "terminal_reached": False,
        "resolution_status": "terminal_progression_budget_exhausted",
        "attempt_count": len(prerequisite_actions),
    }
