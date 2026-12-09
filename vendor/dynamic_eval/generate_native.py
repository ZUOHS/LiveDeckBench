from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from .generate_chat import (
    rerender_final_deck,
    validate_deck as validate_rendered_deck,
)


REPO_ROOT = Path(os.environ.get("NOVAPPT_BENCH_ROOT", Path(__file__).resolve().parents[2])).resolve()
THIRD_PARTY_ROOT = Path(
    os.environ.get("LDB_HARNESS_ROOT", REPO_ROOT / "vendor" / "harness")
).resolve()
DEFAULT_PLAYWRIGHT_BROWSERS = Path(
    os.environ.get("PLAYWRIGHT_BROWSERS_PATH", REPO_ROOT / ".cache" / "ms-playwright")
).resolve()


def load_dotenv() -> None:
    for path in (REPO_ROOT / ".env.local", REPO_ROOT / ".env"):
        if not path.exists():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    if not os.environ.get("ANTHROPIC_API_KEY") and os.environ.get("CLAUDE_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = os.environ["CLAUDE_API_KEY"]
    os.environ.setdefault("ANTHROPIC_BASE_URL", "https://api.anthropic.com")


    if os.environ.get("AGENTIC_CLAUDE_DISABLE_BETA", "").strip() in {"1", "true", "True"}:
        os.environ["ANTHROPIC_BETA"] = ""
    elif not os.environ.get("ANTHROPIC_BETA", "").strip():
        os.environ["ANTHROPIC_BETA"] = "prompt-caching-2024-07-31"
    os.environ.setdefault("AGENTIC_CLAUDE_PROMPT_CACHE", "1")
    os.environ.setdefault("AGENTIC_CLAUDE_TOOL_PROMPT_CACHE", "1")
    os.environ.setdefault("AGENTIC_CLAUDE_MESSAGE_PROMPT_CACHE", "0")
    os.environ.setdefault("AGENTIC_CLAUDE_ENDPOINT", "anthropic_http")


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: List[Dict[str, str]]) -> None:
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _repo_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def update_meta(sample_dir: Path, payload: Dict[str, Any]) -> None:
    path = sample_dir / "generation_meta.json"
    meta: Dict[str, Any] = {}
    if path.exists():
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta.update(payload)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_meta(sample_dir: Path) -> Dict[str, Any]:
    path = sample_dir / "generation_meta.json"
    if not path.exists():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def validate_deck(deck_path: Path, row: Dict[str, str]) -> Dict[str, Any]:
    final_render = rerender_final_deck(deck_path) if deck_path.exists() else None
    return dict(validate_rendered_deck(deck_path, row, final_render))


def cache_hit_rate(usage: Dict[str, Any]) -> float:
    created = int(usage.get("cache_creation_input_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or 0)
    denom = created + read
    return round(read / denom, 4) if denom else 0.0


def import_run_sample():
    sys.path.insert(0, str(THIRD_PARTY_ROOT))
    from agentic.agent_loop import run_sample

    return run_sample


def clean_for_force(sample_dir: Path) -> None:
    keep = {"prompt.txt"}
    for child in sample_dir.iterdir():
        if child.name in keep:
            continue
        if child.is_dir() or child.is_symlink():
            if child.is_symlink():
                child.unlink()
            else:
                shutil.rmtree(child)
        else:
            child.unlink()


def run_one(row: Dict[str, str], args: argparse.Namespace) -> Dict[str, str]:
    sample_dir = _repo_path(row["sample_dir"])
    deck_path = _repo_path(row.get("expected_deck_path") or row.get("generated_deck_path") or "")
    sample_dir.mkdir(parents=True, exist_ok=True)
    if args.force:
        clean_for_force(sample_dir)
    if deck_path.exists() and not args.force:
        quality = validate_deck(deck_path, row)
        meta = read_meta(sample_dir)
        usage = meta.get("usage_summary") if isinstance(meta.get("usage_summary"), dict) else {}
        row["generation_status"] = "done" if quality["ok"] else "incomplete_deck"
        row["generated_deck_path"] = row.get("expected_deck_path", "")
        row["deck_quality"] = json.dumps(quality, ensure_ascii=False)
        if usage:
            row["model_calls"] = str(usage.get("calls", row.get("model_calls", "")))
            row["input_tokens"] = str(usage.get("input_tokens", row.get("input_tokens", "")))
            row["output_tokens"] = str(usage.get("output_tokens", row.get("output_tokens", "")))
            row["cache_creation_input_tokens"] = str(usage.get("cache_creation_input_tokens", row.get("cache_creation_input_tokens", "")))
            row["cache_read_input_tokens"] = str(usage.get("cache_read_input_tokens", row.get("cache_read_input_tokens", "")))
            row["cache_hit_rate"] = str(meta.get("cache_hit_rate", cache_hit_rate(usage)))
        for key in ("seconds", "model", "model_key", "model_label"):
            if meta.get(key) not in (None, ""):
                row[key] = str(meta[key])
        agentic_result = meta.get("agentic_result")
        if isinstance(agentic_result, dict):
            row["agentic_status"] = str(agentic_result.get("status", row.get("agentic_status", "")))
            row["agentic_reason"] = str(agentic_result.get("reason", row.get("agentic_reason", "")))
            row["exit_reason"] = str(agentic_result.get("exit_reason", row.get("exit_reason", "")))
            row["cost_usd"] = str(agentic_result.get("cost_usd", row.get("cost_usd", "")))
        update_meta(sample_dir, {"status": row["generation_status"], "deck_quality": quality})
        return row

    prompt = _repo_path(row["local_prompt_path"]).read_text(encoding="utf-8", errors="replace")
    seed = {
        "qid": f"{int(float(row['rank_total'])):02d}_{row['id']}",
        "query": prompt,
        "lang": row.get("lang") or "zh",
        "split": row.get("split", ""),
    }
    config = {
        "batch": args.batch,
        "model": args.model,
        "openai_base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "image_model": os.environ.get("IMAGE_MODEL", "gpt-image-2"),
        "enable_image_gen": os.environ.get("ENABLE_IMAGE_GEN", "1") != "0" and bool(os.environ.get("OPENAI_API_KEY")),
        "claude_endpoint": os.environ.get("AGENTIC_CLAUDE_ENDPOINT", ""),
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "thinking": not args.no_thinking,
    }
    update_meta(sample_dir, {"status": "running", "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config})
    started = time.time()
    run_sample = import_run_sample()
    result = run_sample(f"{args.model_key}_{int(float(row['rank_total'])):02d}_{row['id']}", seed, str(sample_dir), config)
    quality = validate_deck(deck_path, row)
    exit_reason = str(result.get("exit_reason", "")) if isinstance(result, dict) else ""
    if quality["ok"]:
        status = "done"
    elif deck_path.exists():
        status = "incomplete_deck"
    elif exit_reason == "api_failed":
        status = "generation_infra_failure"
    else:
        status = "missing_deck"
    usage = result.get("usage_summary") if isinstance(result, dict) else {}
    if not isinstance(usage, dict):
        usage = {}
    row.update(
        {
            "generation_status": status,
            "generated_deck_path": row.get("expected_deck_path", "") if deck_path.exists() else "",
            "seconds": f"{time.time() - started:.1f}",
            "agentic_status": str(result.get("status", "")) if isinstance(result, dict) else "",
            "agentic_reason": str(result.get("reason", "")) if isinstance(result, dict) else "",
            "exit_reason": exit_reason,
            "model_calls": str(usage.get("calls", result.get("model_calls", "")) if isinstance(result, dict) else ""),
            "input_tokens": str(usage.get("input_tokens", "")),
            "output_tokens": str(usage.get("output_tokens", "")),
            "cache_creation_input_tokens": str(usage.get("cache_creation_input_tokens", "")),
            "cache_read_input_tokens": str(usage.get("cache_read_input_tokens", "")),
            "cache_hit_rate": str(cache_hit_rate(usage)),
            "cost_usd": str(result.get("cost_usd", "")) if isinstance(result, dict) else "",
            "deck_quality": json.dumps(quality, ensure_ascii=False),
        }
    )
    update_meta(
        sample_dir,
        {
            "status": status,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "seconds": row["seconds"],
            "model": args.model,
            "model_key": args.model_key,
            "model_label": args.model_label,
            "agentic_result": result,
            "usage_summary": usage,
            "cache_hit_rate": cache_hit_rate(usage),
            "deck_quality": quality,
        },
    )
    return row


def run_one_safe(task: tuple[Dict[str, str], argparse.Namespace]) -> Dict[str, str]:
    row, args = task
    try:
        return run_one(dict(row), args)
    except Exception as exc:
        updated = dict(row)
        updated["generation_status"] = "error"
        updated["error"] = f"{type(exc).__name__}: {exc}"
        update_meta(
            _repo_path(row["sample_dir"]),
            {"status": "error", "error": updated["error"], "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")},
        )
        return updated


def aggregate(rows: List[Dict[str, str]]) -> Dict[str, Any]:
    status_counts: Dict[str, int] = {}
    total_creation = 0
    total_read = 0
    total_calls = 0
    for row in rows:
        status_counts[row.get("generation_status", "")] = status_counts.get(row.get("generation_status", ""), 0) + 1
        for key, target in (
            ("cache_creation_input_tokens", "creation"),
            ("cache_read_input_tokens", "read"),
            ("model_calls", "calls"),
        ):
            try:
                value = int(float(row.get(key) or 0))
            except ValueError:
                value = 0
            if target == "creation":
                total_creation += value
            elif target == "read":
                total_read += value
            else:
                total_calls += value
    denom = total_creation + total_read
    return {
        "status_counts": status_counts,
        "model_calls": total_calls,
        "cache_creation_input_tokens": total_creation,
        "cache_read_input_tokens": total_read,
        "cache_hit_rate": round(total_read / denom, 4) if denom else 0.0,
    }


def run(args: argparse.Namespace) -> int:
    load_dotenv()
    os.environ["MODEL"] = args.model
    os.environ["ANTHROPIC_MODEL"] = args.model
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(args.playwright_browsers_path).resolve()))
    rows = read_rows(Path(args.manifest))
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        selected = [r for r in rows if r.get("rank_total") in wanted or r.get("id") in wanted]
    elif args.limit:
        selected = rows[: args.limit]
    else:
        selected = rows
    if args.dry_run:
        print(json.dumps({"manifest": args.manifest, "selected": len(selected), "model": args.model}, ensure_ascii=False, indent=2))
        return 0
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Missing generation API key; set GENERATION_API_KEY in .env.local")
    by_key = {(r["rank_total"], r["id"]): r for r in rows}
    failures: List[Dict[str, str]] = []

    def handle(updated: Dict[str, str]) -> None:
        by_key[(updated["rank_total"], updated["id"])] = updated
        write_rows(Path(args.manifest), list(by_key.values()))
        if updated.get("generation_status") == "error":
            failures.append(updated)
        print(json.dumps({
            "rank_total": updated.get("rank_total"),
            "id": updated.get("id"),
            "status": updated.get("generation_status"),
            "agentic_status": updated.get("agentic_status", ""),
            "cache_hit_rate": updated.get("cache_hit_rate", ""),
            "cache_read_input_tokens": updated.get("cache_read_input_tokens", ""),
            "cache_creation_input_tokens": updated.get("cache_creation_input_tokens", ""),
            "seconds": updated.get("seconds", ""),
            "error": updated.get("error", ""),
        }, ensure_ascii=False))

    if args.parallel <= 1:
        for row in selected:
            handle(run_one_safe((row, args)))
            if failures and args.stop_on_error:
                break
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.parallel) as pool:
            future_to_row = {pool.submit(run_one_safe, (row, args)): row for row in selected}
            for fut in concurrent.futures.as_completed(future_to_row):
                handle(fut.result())
                if failures and args.stop_on_error:
                    for pending in future_to_row:
                        pending.cancel()
                    break
    summary = aggregate(list(by_key.values()))
    summary_path = Path(args.manifest).parent / "generation_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": args.manifest, "summary": summary, "failures": len(failures)}, ensure_ascii=False, indent=2))
    return 1 if failures and args.fail_on_error else 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate LiveDeckBench decks through a native Messages or Responses API.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--batch", default="benchmark")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="Comma-separated rank_total or id values.")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=64000)
    ap.add_argument("--max-turns", type=int, default=150)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--no-thinking", action="store_true", help="Disable adaptive thinking for models that do not support it.")
    ap.add_argument("--playwright-browsers-path", default=str(DEFAULT_PLAYWRIGHT_BROWSERS))
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--fail-on-error", action="store_true")
    return ap.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
