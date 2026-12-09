from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(os.environ.get("NOVAPPT_BENCH_ROOT", Path(__file__).resolve().parents[2])).resolve()
VENDOR = ROOT / "vendor"
DEFAULT_CASE_ROOT = ROOT / "cases" / "zh_tls_4p"
DEFAULT_DEFINITIONS_ROOT = ROOT / "definitions"
DEFAULT_RUN_ROOT = Path(os.environ.get("NOVAPPT_RUN_ROOT", ROOT / "runs")).resolve()
DEFAULT_SITE_ROOT = Path(os.environ.get("NOVAPPT_SITE_ROOT", ROOT / "site")).resolve()


def activate_vendor() -> None:

    value = str(VENDOR)
    if value not in sys.path:
        sys.path.insert(0, value)


def browser_candidates(*, root: Path | None = None, env: dict[str, str] | None = None) -> list[Path]:

    active_root = (root or ROOT).resolve()
    active_env = env or os.environ
    candidates: list[Path] = []
    for name in ("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", "PLAYWRIGHT_CHROMIUM_EXECUTABLE"):
        if active_env.get(name):
            candidates.append(Path(active_env[name]).expanduser())
    browser_roots = [
        Path(active_env.get("PLAYWRIGHT_BROWSERS_PATH", active_root / ".cache" / "ms-playwright")),
        active_root.parent.parent / "dynamic_eval_runtime" / "pw-browsers",
    ]
    patterns = (
        "chromium-*/chrome-linux*/chrome",
        "chromium_headless_shell-*/chrome-headless-shell-linux*/chrome-headless-shell",
    )
    for browser_root in browser_roots:
        for pattern in patterns:
            candidates.extend(sorted(browser_root.glob(pattern), reverse=True))
    return list(dict.fromkeys(path.expanduser() for path in candidates))


def _apply_locator_strategy(env: dict[str, str]) -> None:


    strategy = env.get("DYNAMIC_EVAL_LOCATOR_STRATEGY", "gemini").strip().lower()
    if strategy == "rule_only":
        env["DYNAMIC_EVAL_BOUNDED_LOCATOR"] = "0"
        return
    if strategy == "opus":
        env.setdefault("DYNAMIC_EVAL_BOUNDED_LOCATOR", "1")
        env.setdefault("DYNAMIC_EVAL_LOCATOR_BACKEND", "claude")
        env.setdefault("DYNAMIC_EVAL_LOCATOR_MODEL", "claude-opus-4-8")
        env.setdefault("DYNAMIC_EVAL_CLAUDE_THINKING", "1")
        env.setdefault("DYNAMIC_EVAL_CLAUDE_THINKING_DISPLAY", "summarized")
        env.setdefault("DYNAMIC_EVAL_CLAUDE_THINKING_EFFORT", "high")


        locator_key = env.get("DYNAMIC_EVAL_LOCATOR_CLAUDE_API_KEY") or env.get(
            "NEW_ANTHROPIC_API_KEY_B"
        )
        if locator_key:
            env.setdefault("CLAUDE_API_KEY", locator_key)
        return

    env.setdefault("DYNAMIC_EVAL_BOUNDED_LOCATOR", "1")
    env.setdefault("DYNAMIC_EVAL_LOCATOR_BACKEND", "gemini")
    env.setdefault("DYNAMIC_EVAL_LOCATOR_MODEL", "gemini-3.5-flash")


def runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    env["NOVAPPT_BENCH_ROOT"] = str(ROOT)
    env.setdefault("DYNAMIC_PPT_BENCH_ROOT", str(ROOT))
    env.setdefault("LDB_HARNESS_ROOT", str(VENDOR / "harness"))
    _apply_locator_strategy(env)
    python_path = [str(ROOT / "src"), str(VENDOR)]
    if env.get("PYTHONPATH"):
        python_path.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(python_path)
    browser = next((path for path in browser_candidates(root=ROOT, env=env) if path.is_file()), None)
    if browser:
        env.setdefault("DYNAMIC_PPT_CHROMIUM_EXECUTABLE", str(browser))
    return env
