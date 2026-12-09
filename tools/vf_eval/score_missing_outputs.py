#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def completed_normally(row: dict[str, str], sample_dir: Path) -> bool:
    if row.get("exit_reason") == "text_response":
        return True
    try:
        meta = json.loads((sample_dir / "meta.json").read_text())
        events = [json.loads(line) for line in (sample_dir / "events.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return False
    terminal = [event for event in events if event.get("kind") == "done"]
    return bool(
        meta.get("status") == "completed"
        and terminal
        and terminal[-1].get("status") == "completed"
        and terminal[-1].get("reason") == "text_response"
        and not any(event.get("kind") == "error" for event in events)
    )


def score_missing_outputs(manifest: Path, model: str, scores: Path) -> int:
    written = 0
    for row in csv.DictReader(manifest.open(encoding="utf-8", newline="")):
        if row.get("generation_status") not in {"missing_deck", "incomplete_deck", "generation_invalid_model_return"}:
            continue
        sample_dir = Path(row["sample_dir"])
        deck = Path(row.get("expected_deck_path") or sample_dir / "deck.html")
        if deck.is_file() and deck.stat().st_size:
            continue
        if not completed_normally(row, sample_dir):
            continue
        case_id = row["id"]
        target = scores / case_id / model / "score.json"
        if target.exists():
            continue
        score = {
            "state": "valid",
            "workflow_version": "agent_loop_missing_output_v1",
            "score_origin": "generation_failure",
            "reason": "normal_model_completion_without_final_deck",
            "case_id": case_id,
            "model_id": model,
            "generation_status": row["generation_status"],
            "generation_manifest": str(manifest),
            "generation_meta": str(sample_dir / "generation_meta.json"),
            "expected_deck_path": str(deck),
            "total_0_to_100": 0.0,
            "static_0_to_1": 0.0,
            "dynamic_0_to_1": 0.0,
            "group_scores_0_to_1": dict.fromkeys(
                ("content_anchors", "fixed_static", "declared_dynamic", "fixed_entry"), 0.0
            ),
            "formula": "100*((SC_case+SR_case)/2)*((DC_case+DR_case)/2)",
            "calls": [],
            "call_count": 0,
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_suffix(".tmp")
        staging.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n")
        staging.replace(target)
        written += 1
        print(f"GENERATION_FAILURE_ZERO case={case_id} model={model}")
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record confirmed missing outputs")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--scores", type=Path, required=True)
    args = parser.parse_args()
    print(f"generation failure zero scores written: {score_missing_outputs(args.manifest, args.model, args.scores)}")
