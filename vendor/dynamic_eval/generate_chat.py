from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional


REPO_ROOT = Path(os.environ.get("NOVAPPT_BENCH_ROOT", Path(__file__).resolve().parents[2])).resolve()
THIRD_PARTY_ROOT = Path(
    os.environ.get("LDB_HARNESS_ROOT", REPO_ROOT / "vendor" / "harness")
).resolve()
VIZ_ROOT = THIRD_PARTY_ROOT / "viz"
DEFAULT_VLLM_URL = ""
DEFAULT_PLAYWRIGHT_BROWSERS = Path(
    os.environ.get("PLAYWRIGHT_BROWSERS_PATH", REPO_ROOT / ".cache" / "ms-playwright")
).resolve()
SECTION_RE = re.compile(
    r"<section\b(?=[^>]*\bclass=[\"'][^\"']*\bslide\b[^\"']*[\"'])(?=[^>]*\bdata-slide=[\"'](\d+)[\"'])[^>]*>(.*?)</section>",
    re.IGNORECASE | re.DOTALL,
)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
INFRA_FAILURE_RE = re.compile(
    r"(HTTP\s*(400|401|403|429|500|502|503|504)|503|400|model_call_failed|empty response|空响应|"
    r"connection|timeout|timed out|read timed out|remote end closed|server disconnected|API|TokenHub|vLLM)",
    re.IGNORECASE,
)


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def import_agent_runtime():
    sys.path.insert(0, str(VIZ_ROOT))
    sys.path.insert(0, str(THIRD_PARTY_ROOT))
    import agent_runtime as studio

    return studio


def copy_if_exists(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if src.is_dir():
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


MOJIBAKE_MARKERS = ("Ã", "Â", "â€", "ðŸ", "ï¼", "ã")


def _mojibake_marker_count(text: str) -> int:
    return sum(text.count(marker) for marker in MOJIBAKE_MARKERS)


def source_text_integrity(text: str) -> Dict[str, object]:

    marker_count = _mojibake_marker_count(text)
    replacement_count = text.count("\ufffd")
    return {
        "ok": replacement_count == 0 and marker_count < 8,
        "replacement_character_count": replacement_count,
        "mojibake_marker_count": marker_count,
    }


def portable_artifact_path(path: Path) -> str:

    resolved = path.resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def sync_conversation(studio, conv_id: str, sample_dir: Path) -> Dict[str, str]:
    conv_dir = studio._conv_dir(conv_id)
    copied = {}
    for name in ["deck.html", "plan.md", "messages.json", "events.jsonl", "meta.json"]:
        src = conv_dir / name
        if src.exists():
            dst = sample_dir / name
            copy_if_exists(src, dst)
            copied[name] = portable_artifact_path(dst)
    for name in ["assets", "shots", "images"]:
        src = conv_dir / name
        if src.exists():
            copy_if_exists(src, sample_dir / name)
            copied[name] = portable_artifact_path(sample_dir / name)
    return copied


def _python_with_playwright() -> str:
    candidates = [
        os.environ.get("DYNAMIC_PPT_AGENT_PYTHON", ""),
        os.environ.get("DYNAMIC_PPT_PYTHON", ""),
        "/root/anaconda3/bin/python3.12",
        "/root/anaconda3/bin/python3",
        "/root/anaconda3/bin/python",
        sys.executable,
        shutil.which("python3") or "",
        shutil.which("python") or "",
        "/usr/bin/python3",
    ]
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        path = Path(candidate)
        if not path.exists():
            continue
        try:
            result = subprocess.run(
                [str(path), "-c", "import playwright"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
        except Exception:
            continue
        if result.returncode == 0:
            return str(path)
    raise RuntimeError("No Python runtime can import playwright. Set DYNAMIC_PPT_PYTHON=/path/to/python.")


def _candidate_chromium_paths(playwright_browsers_path: Path) -> List[Path]:
    candidates: List[Path] = []
    for key in ("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", "PLAYWRIGHT_CHROMIUM_EXECUTABLE"):
        value = os.environ.get(key, "").strip()
        if value:
            candidates.append(Path(value))
    roots = [playwright_browsers_path]
    for root in roots:
        candidates.extend(sorted(root.glob("chromium-*/chrome-linux*/chrome"), reverse=True))
        candidates.extend(
            sorted(
                root.glob("chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"),
                reverse=True,
            )
        )
    return candidates


def _chromium_executable(playwright_browsers_path: Path) -> str:
    seen = set()
    for candidate in _candidate_chromium_paths(playwright_browsers_path):
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if candidate.exists() and candidate.is_file():
            return str(candidate)
    raise RuntimeError(
        "no usable Chromium executable found under "
        f"{playwright_browsers_path}; expected chromium-*/chrome-linux*/chrome "
        "or chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"
    )


def _preflight_playwright_runtime(python_runtime: str, browser_executable: str) -> None:
    code = """
from playwright.sync_api import sync_playwright
p = sync_playwright().start()
try:
    b = p.chromium.launch(executable_path=r'%s', headless=True, args=['--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--use-gl=swiftshader','--enable-unsafe-swiftshader'])
    b.close()
finally:
    p.stop()
""" % browser_executable.replace("\\", "\\\\").replace("'", "\\'")
    result = subprocess.run(
        [python_runtime, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=45,
        check=False,
        env=os.environ.copy(),
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"Playwright preflight failed for {browser_executable}: {detail[:1000]}")


def ensure_runtime_path(model_root: Path, playwright_browsers_path: Path) -> None:

    bin_dir = model_root / "runtime_bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    python_runtime = _python_with_playwright()
    browser_executable = _chromium_executable(playwright_browsers_path)
    os.environ["DYNAMIC_PPT_CHROMIUM_EXECUTABLE"] = browser_executable
    os.environ["PLAYWRIGHT_CHROMIUM_EXECUTABLE"] = browser_executable
    _preflight_playwright_runtime(python_runtime, browser_executable)


    quoted_runtime = shlex.quote(python_runtime)
    wrapper = f"#!/bin/sh\nexec {quoted_runtime} \"$@\"\n"
    for name in ("python", "python3"):
        python_link = bin_dir / name
        if python_link.exists() or python_link.is_symlink():
            python_link.unlink()
        python_link.write_text(wrapper, encoding="utf-8")
        python_link.chmod(0o755)
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def rerender_final_deck(deck_path: Path) -> Dict[str, object]:

    shots_dir = deck_path.parent / "shots"
    if shots_dir.exists():
        shutil.rmtree(shots_dir)
    script = THIRD_PARTY_ROOT / "viz" / "render_output.py"
    result = subprocess.run(
        [_python_with_playwright(), str(script), deck_path.name, shots_dir.name, "--all"],
        cwd=deck_path.parent,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=600,
        check=False,
    )
    render_json = shots_dir / "render.json"
    render = read_json(render_json) if render_json.exists() else {}
    return {
        "ok": result.returncode == 0 and bool(render),
        "returncode": result.returncode,
        "stdout": result.stdout[-1000:],
        "stderr": result.stderr[-1000:],
        "render": render,
    }


def validate_deck(
    deck_path: Path,
    row: Dict[str, str],
    final_render: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    if not deck_path.exists():
        return {"ok": False, "issues": ["missing_deck"], "slide_count": 0, "empty_slides": []}
    try:
        html = deck_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        html = deck_path.read_text(encoding="utf-8", errors="replace")
    sections = [(int(num), body) for num, body in SECTION_RE.findall(html)]
    expected = 0
    try:
        expected = int(float(row.get("n_pages") or "0"))
    except ValueError:
        expected = 0
    issues: List[str] = []
    text_integrity = source_text_integrity(html)
    if not text_integrity["ok"]:
        issues.append("source_text_mojibake")
    render_payload = final_render or {}
    render = render_payload.get("render") if isinstance(render_payload.get("render"), dict) else {}
    rendered_pages = int(render.get("n_pages") or 0)
    static_slide_count = len(sections)


    browser_count_available = final_render is not None and bool(render_payload.get("ok")) and rendered_pages > 0
    blank_pages = [int(value) for value in render.get("blank_pages") or []]
    if expected and static_slide_count != expected and not (static_slide_count == 0 and browser_count_available):
        issues.append(f"slide_count_mismatch:{len(sections)}!={expected}")
    statically_empty_slides = []
    for num, body in sections:
        body_no_comments = COMMENT_RE.sub("", body).strip()
        if len(body_no_comments) < 80:
            statically_empty_slides.append(num)


    empty_slides = (
        [num for num in statically_empty_slides if num in blank_pages]
        if browser_count_available
        else statically_empty_slides
    )
    if empty_slides:
        issues.append("empty_or_placeholder_slides:" + ",".join(str(n) for n in empty_slides))
    if final_render is not None:
        if not render_payload.get("ok"):
            issues.append(f"final_render_failed:{render_payload.get('returncode', 'unknown')}")
        if expected and rendered_pages != expected:
            issues.append(f"rendered_page_count_mismatch:{rendered_pages}!={expected}")
        if blank_pages:
            issues.append("rendered_blank_pages:" + ",".join(str(value) for value in blank_pages))
        console_errors = [str(value) for value in render.get("console_errors") or [] if str(value)]
        if console_errors:
            issues.append("render_console_errors:" + " | ".join(console_errors[:3]))
    return {
        "ok": not issues,
        "issues": issues,
        "slide_count": rendered_pages if static_slide_count == 0 and browser_count_available else static_slide_count,
        "static_slide_count": static_slide_count,
        "slide_count_source": "final_render" if static_slide_count == 0 and browser_count_available else "static_html",
        "expected_slides": expected,
        "empty_slides": empty_slides,
        "source_text_integrity": text_integrity,
        "final_render": render,
    }


def update_meta(sample_dir: Path, payload: Dict[str, object]) -> None:
    path = sample_dir / "generation_meta.json"
    meta: Dict[str, object] = {}
    if path.exists():
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta.update(payload)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Dict[str, object]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def read_last_done_event(sample_dir: Path) -> Dict[str, object]:
    path = sample_dir / "events.jsonl"
    last: Dict[str, object] = {}
    if not path.exists():
        return last
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("kind") in {"done", "error"}:
            last = ev
    return last


def classify_infra_failure(sample_dir: Path, deck_path: Path, exc: Optional[Exception] = None) -> str:


    if deck_path.exists():
        return ""
    if exc is not None:
        text = f"{type(exc).__name__}: {exc}"
        return text if INFRA_FAILURE_RE.search(text) else ""
    meta = read_json(sample_dir / "meta.json")
    ev = read_last_done_event(sample_dir)
    text = " ".join(
        str(x)
        for x in [
            meta.get("status", ""),
            meta.get("reason", ""),
            ev.get("status", ""),
            ev.get("reason", ""),
            ev.get("message", ""),
        ]
        if x
    )
    if str(meta.get("status", "")) in {"interrupted"}:
        return text or "interrupted"
    if str(meta.get("status", "")) == "error" and INFRA_FAILURE_RE.search(text):
        return text or "model_call_failed"
    if INFRA_FAILURE_RE.search(text):
        return text
    return ""


def run_one(studio, row: Dict[str, str], args: argparse.Namespace) -> Dict[str, str]:
    sample_dir = REPO_ROOT / row["sample_dir"]


    image_gen = (not args.disable_image_gen) and bool(os.environ.get("OPENAI_API_KEY"))
    deck_path = REPO_ROOT / row["expected_deck_path"]
    retry_status = {s.strip() for s in getattr(args, "retry_status", "").split(",") if s.strip()}
    should_retry = bool(row.get("generation_status") in retry_status)
    if deck_path.exists() and not (args.force or should_retry):
        final_render = rerender_final_deck(deck_path)
        quality = validate_deck(deck_path, row, final_render)
        if "source_text_mojibake" in quality["issues"]:
            row["generation_status"] = "generation_infra_failure"
        else:
            row["generation_status"] = "done" if quality["ok"] else "incomplete_deck"
        row["generated_deck_path"] = row["expected_deck_path"]
        row["deck_quality"] = json.dumps(quality, ensure_ascii=False)
        update_meta(sample_dir, {"status": row["generation_status"], "deck_quality": quality})
        return row
    prompt = (REPO_ROOT / row["local_prompt_path"]).read_text(encoding="utf-8", errors="replace")
    completion_guard = str(getattr(args, "completion_guard", "") or "").strip()
    if completion_guard:
        prompt = f"{completion_guard}\n\n--- 原始任务 ---\n{prompt}"
    skipped_conv_ids: List[str] = []
    skipped_reasons: List[str] = []
    started = time.time()
    max_attempts = max(1, int(args.api_retries) + 1)
    last_error = ""
    for attempt in range(1, max_attempts + 1):
        update_meta(
            sample_dir,
            {
                "status": "running",
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "attempt": attempt,
                "api_retries": args.api_retries,
            },
        )
        conv_id = ""
        copied: Dict[str, str] = {}
        try:
            conv_id = studio.send_message(
                None,
                prompt,
                args.vllm_url,
                args.model,
                enable_image_gen=image_gen,
                model_key=args.model_key,
                model_label=args.model_label,
                img_mode=args.img_mode,
            )
            row["conv_id"] = conv_id
            deadline = None if args.timeout_s <= 0 else time.time() + args.timeout_s
            while studio.conversation_active(conv_id):
                if deadline is not None and time.time() > deadline:
                    studio.stop_conversation(conv_id)
                    raise TimeoutError(f"{row['rank_total']} {row['id']} timed out after {args.timeout_s}s")
                time.sleep(args.poll_s)
            copied = sync_conversation(studio, conv_id, sample_dir)
        except Exception as exc:
            reason = classify_infra_failure(sample_dir, deck_path, exc)
            last_error = f"{type(exc).__name__}: {exc}"
            if reason and attempt < max_attempts:
                if conv_id:
                    skipped_conv_ids.append(conv_id)
                skipped_reasons.append(reason)
                continue
            if reason:
                row["generation_status"] = "generation_infra_failure"
                row["error"] = last_error
                row["generated_deck_path"] = ""
                row["generation_attempts"] = str(attempt)
                row["skipped_retry_conv_ids"] = ",".join(skipped_conv_ids)
                row["skipped_retry_reasons"] = " || ".join(skipped_reasons + [reason])
                update_meta(
                    sample_dir,
                    {
                        "status": "generation_infra_failure",
                        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "seconds": f"{time.time() - started:.1f}",
                        "error": last_error,
                        "infra_reason": reason,
                        "generation_attempts": attempt,
                        "skipped_retry_conv_ids": skipped_conv_ids,
                        "skipped_retry_reasons": skipped_reasons,
                    },
                )
                return row
            raise

        reason = classify_infra_failure(sample_dir, deck_path)
        if reason and attempt < max_attempts:
            if conv_id:
                skipped_conv_ids.append(conv_id)
            skipped_reasons.append(reason)
            continue
        if reason:
            row["generation_status"] = "generation_infra_failure"
            row["conv_id"] = conv_id
            row["seconds"] = f"{time.time() - started:.1f}"
            row["generated_deck_path"] = ""
            row["error"] = reason
            row["generation_attempts"] = str(attempt)
            row["skipped_retry_conv_ids"] = ",".join(skipped_conv_ids)
            row["skipped_retry_reasons"] = " || ".join(skipped_reasons + [reason])
            update_meta(
                sample_dir,
                {
                    "status": "generation_infra_failure",
                    "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "seconds": row["seconds"],
                    "conv_id": conv_id,
                    "copied": copied,
                    "infra_reason": reason,
                    "generation_attempts": attempt,
                    "skipped_retry_conv_ids": skipped_conv_ids,
                    "skipped_retry_reasons": skipped_reasons,
                },
            )
            return row

        row["error"] = ""
        final_render = rerender_final_deck(deck_path)
        copied["shots:final_rerender"] = portable_artifact_path(sample_dir / "shots")
        quality = validate_deck(deck_path, row, final_render)
        ok = bool(quality["ok"])
        if "source_text_mojibake" in quality["issues"]:
            status = "generation_infra_failure"
        else:
            status = "done" if ok else ("incomplete_deck" if deck_path.exists() else "missing_deck")
        row["generation_status"] = status
        row["conv_id"] = conv_id
        row["seconds"] = f"{time.time() - started:.1f}"
        row["generated_deck_path"] = row["expected_deck_path"] if deck_path.exists() else ""
        row["deck_quality"] = json.dumps(quality, ensure_ascii=False)
        row["generation_attempts"] = str(attempt)
        row["skipped_retry_conv_ids"] = ",".join(skipped_conv_ids)
        row["skipped_retry_reasons"] = " || ".join(skipped_reasons)
        update_meta(
            sample_dir,
            {
                "status": status,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "seconds": row["seconds"],
                "conv_id": conv_id,
                "copied": copied,
                "vllm_url": args.vllm_url,
                "vllm_model": args.model,
                "img_mode": args.img_mode,
                "image_gen_enabled": image_gen,
                "max_turns": args.max_turns,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "completion_guard": completion_guard,
                "deck_quality": quality,
                "generation_attempts": attempt,
                "skipped_retry_conv_ids": skipped_conv_ids,
                "skipped_retry_reasons": skipped_reasons,
            },
        )
        return row

    row["generation_status"] = "generation_infra_failure"
    row["error"] = last_error or "all attempts failed before valid model return"
    return row


def run(args: argparse.Namespace) -> int:
    if not THIRD_PARTY_ROOT.exists():
        raise SystemExit(f"missing Harness: {THIRD_PARTY_ROOT}")
    manifest_path = Path(args.manifest)
    rows = read_rows(manifest_path)
    model_root = Path(args.model_root).resolve() if args.model_root else manifest_path.parent.resolve()
    if args.limit:
        selected = rows[: args.limit]
    elif args.ids:
        wanted = set(args.ids.split(","))
        selected = [r for r in rows if r["id"] in wanted or r["rank_total"] in wanted]
    else:
        selected = rows
    if args.only_status:
        allowed = {s.strip() for s in args.only_status.split(",") if s.strip()}
        selected = [r for r in selected if r.get("generation_status") in allowed]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "manifest": args.manifest,
                    "model_root": str(model_root),
                    "selected": len(selected),
                    "parallel": args.parallel,
                    "only_status": args.only_status,
                    "retry_status": args.retry_status,
                    "vllm_url": args.vllm_url,
                    "model": args.model,
                    "model_key": args.model_key,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    os.environ["STUDIO_MAX_TOKENS"] = str(args.max_tokens)
    os.environ["STUDIO_MAX_TURNS"] = str(args.max_turns)
    os.environ["STUDIO_TEMPERATURE"] = str(args.temperature)
    playwright_browsers_path = Path(args.playwright_browsers_path).resolve()
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(playwright_browsers_path))
    ensure_runtime_path(model_root, playwright_browsers_path)
    if args.preflight_only:
        print(
            json.dumps(
                {
                    "ok": True,
                    "model_root": str(model_root),
                    "runtime_bin": str(model_root / "runtime_bin"),
                    "python": str((model_root / "runtime_bin" / "python").resolve()),
                    "python3": str((model_root / "runtime_bin" / "python3").resolve()),
                    "playwright_browsers_path": str(playwright_browsers_path),
                    "chromium": os.environ.get("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", ""),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    studio = import_agent_runtime()
    studio.STUDIO_DIR = model_root / "studio_runs"
    studio.STUDIO_DIR.mkdir(parents=True, exist_ok=True)

    by_key = {(r["rank_total"], r["id"]): r for r in rows}
    failures = []
    manifest_lock = threading.Lock()

    def handle_result(row: Dict[str, str]) -> None:
        key = (row["rank_total"], row["id"])
        with manifest_lock:
            by_key[key] = row
            write_rows(Path(args.manifest), list(by_key.values()))

    def worker(row: Dict[str, str]) -> Dict[str, str]:
        try:
            return run_one(studio, dict(row), args)
        except Exception as exc:
            updated = dict(row)
            updated["generation_status"] = "error"
            updated["error"] = f"{type(exc).__name__}: {exc}"
            sample_dir = REPO_ROOT / row["sample_dir"]
            update_meta(sample_dir, {"status": "error", "error": updated["error"], "finished_at": time.strftime("%Y-%m-%d %H:%M:%S")})
            return updated

    if args.parallel <= 1:
        for row in selected:
            updated = worker(row)
            handle_result(updated)
            if updated.get("generation_status") == "error":
                failures.append(updated)
            print(
                json.dumps(
                    {
                        "rank_total": updated["rank_total"],
                        "id": updated["id"],
                        "status": updated.get("generation_status"),
                        "error": updated.get("error", ""),
                    },
                    ensure_ascii=False,
                )
            )
            if updated.get("generation_status") == "error" and args.stop_on_error:
                break
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
            future_to_row = {pool.submit(worker, row): row for row in selected}
            for fut in concurrent.futures.as_completed(future_to_row):
                updated = fut.result()
                handle_result(updated)
                if updated.get("generation_status") == "error":
                    failures.append(updated)
                print(
                    json.dumps(
                        {
                            "rank_total": updated["rank_total"],
                            "id": updated["id"],
                            "status": updated.get("generation_status"),
                            "seconds": updated.get("seconds", ""),
                            "error": updated.get("error", ""),
                        },
                        ensure_ascii=False,
                    )
                )
    print(json.dumps({"selected": len(selected), "failures": len(failures), "manifest": args.manifest}, ensure_ascii=False, indent=2))
    return 1 if failures and args.fail_on_error else 0


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate LiveDeckBench decks through a Chat API.")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model-root", default="", help="Generated model root. Defaults to the manifest parent.")
    ap.add_argument("--vllm-url", default=DEFAULT_VLLM_URL)
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--model-label", required=True)
    ap.add_argument("--img-mode", default="openai_url", choices=["openai_url", "swift_images"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="Comma-separated rank_total or id values.")
    ap.add_argument("--only-status", default="", help="Comma-separated generation_status values to run.")
    ap.add_argument("--retry-status", default="", help="Comma-separated existing-deck statuses to regenerate.")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--preflight-only", action="store_true", help="Prepare runtime_bin and verify Playwright/Chromium, then exit before generation.")
    ap.add_argument("--disable-image-gen", action="store_true")
    ap.add_argument("--timeout-s", type=int, default=5400)
    ap.add_argument("--poll-s", type=float, default=5.0)
    ap.add_argument("--max-tokens", type=int, default=40960)
    ap.add_argument("--max-turns", type=int, default=130)
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--completion-guard", default="", help="Optional transparent generation guard prepended to the original prompt.")
    ap.add_argument("--api-retries", type=int, default=2, help="Retry only API/infra failures without a deck; valid bad model returns are not retried.")
    ap.add_argument("--playwright-browsers-path", default=str(DEFAULT_PLAYWRIGHT_BROWSERS))
    ap.add_argument("--stop-on-error", action="store_true")
    ap.add_argument("--fail-on-error", action="store_true")
    return ap.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
