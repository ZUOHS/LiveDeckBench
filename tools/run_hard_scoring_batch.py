#!/usr/bin/env python3


from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

from livedeckbench.judge.hard_client import CLIENT_VERSION
from livedeckbench.judge.result_schema import SCHEMA_VERSION
from livedeckbench.scoring.aggregate import SCORE_VERSION
from livedeckbench.workflows.hard_scoring import WORKFLOW_VERSION
from livedeckbench.workflows.hard_scoring import score_hard_artifact


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("artifacts"), list):
        raise ValueError(f"invalid evidence manifest: {path}")
    return value


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _result_row(
    *,
    case_id: str,
    model_id: str,
    result: dict[str, Any],
    score_path: Path,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "model_id": model_id,
        "state": result.get("state"),
        "total_0_to_100": result.get("total_0_to_100"),
        "score_sha256": _sha256(score_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--definitions", default="definitions")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate selection and report the active hard-scoring versions without calling the judge",
    )
    parser.add_argument(
        "--retry-evaluator-invalid",
        action="store_true",
        help="retry only existing evaluator-invalid artifacts; valid scores and calls stay cached",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest).resolve()
    manifest = _read(manifest_path)
    output_root = Path(args.output_root).resolve()
    definitions = Path(args.definitions).resolve()
    cases = set(args.case)
    models = set(args.model)
    artifacts = [
        row
        for row in manifest["artifacts"]
        if isinstance(row, dict)
        and (not cases or str(row.get("case_id")) in cases)
        and (not models or str(row.get("model_id")) in models)
    ]
    if not artifacts:
        raise ValueError("filters selected no evidence artifacts")
    if args.dry_run:
        print(
            json.dumps(
                {
                    "artifact_count": len(artifacts),
                    "workflow_version": WORKFLOW_VERSION,
                    "judge_client_version": CLIENT_VERSION,
                    "judge_schema_version": SCHEMA_VERSION,
                    "score_version": SCORE_VERSION,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    def run(row: dict[str, Any]) -> dict[str, Any]:
        case_id = str(row["case_id"])
        model_id = str(row["model_id"])
        score_path = output_root / case_id / model_id / "score.json"
        result = score_hard_artifact(
            case_root=Path(str(row["case_root"])).resolve(),
            definitions_root=definitions,
            model_dir=Path(str(row["evidence_model_dir"])).resolve(),
            output_dir=score_path.parent,
            retry_evaluator_invalid=args.retry_evaluator_invalid,
        )
        return _result_row(
            case_id=case_id,
            model_id=model_id,
            result=result,
            score_path=score_path,
        )

    rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(run, row): row for row in artifacts}
        for future in concurrent.futures.as_completed(futures):
            source = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "case_id": str(source["case_id"]),
                    "model_id": str(source["model_id"]),
                    "state": "retryable_error",
                    "total_0_to_100": None,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    rows.sort(key=lambda row: (row["case_id"], row["model_id"]))
    summary = {
        "schema_version": "novapptbench_hard_score_batch_v1",
        "source_manifest": str(manifest_path),
        "artifact_count": len(rows),
        "valid_count": sum(row["state"] == "valid" for row in rows),
        "evaluator_invalid_count": sum(row["state"] == "evaluator_invalid" for row in rows),
        "retryable_error_count": sum(row["state"] == "retryable_error" for row in rows),
        "results": rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "batch-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if summary["valid_count"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
