from __future__ import annotations

import os
from pathlib import Path
from typing import Dict


REPO_ROOT = Path(
    os.environ.get(
        "NOVAPPT_BENCH_ROOT",
        os.environ.get("DYNAMIC_PPT_BENCH_ROOT", Path(__file__).resolve().parents[2]),
    )
).resolve()
DATA_ROOT = REPO_ROOT / "data" / "dynamic_ppt_260611_dataset"
GOOD_JSONL = DATA_ROOT / "good_dynamic_ppt_260611_openai.jsonl"
BAD_DETAILS_JSONL = DATA_ROOT / "bad_visual_qc_reject_details.jsonl"

OUTPUT_ROOT = Path(os.environ.get("NOVAPPT_RUN_ROOT", REPO_ROOT / "runs")).resolve()
CACHE_DIR = OUTPUT_ROOT / "_cache"

DEFAULT_HARNESS_ROOT = REPO_ROOT / "vendor" / "harness"
LDB_HARNESS_ROOT = Path(os.environ.get("LDB_HARNESS_ROOT", str(DEFAULT_HARNESS_ROOT)))

VIEWPORT = {"width": 1280, "height": 720}
PLAYWRIGHT_BROWSERS_PATH = Path(
    os.environ.get("PLAYWRIGHT_BROWSERS_PATH", REPO_ROOT / ".cache" / "ms-playwright")
).resolve()

TOKENHUB_BASE_URL = os.environ.get("TOKENHUB_BASE_URL", "https://generativelanguage.googleapis.com")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-4-5")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o")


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


def ensure_runtime_env() -> None:

    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(PLAYWRIGHT_BROWSERS_PATH))


def require_data_paths() -> None:
    missing = []
    for path in (GOOD_JSONL, BAD_DETAILS_JSONL):
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError("missing required data files: " + ", ".join(missing))


def require_harness_root() -> None:
    html_root = LDB_HARNESS_ROOT / "sft_outputs"
    prompt_root = LDB_HARNESS_ROOT / "prompts" / "final"
    missing = [str(p) for p in (html_root, prompt_root) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "LDB_HARNESS_ROOT is not readable or incomplete. "
            f"LDB_HARNESS_ROOT={LDB_HARNESS_ROOT}; missing: {', '.join(missing)}"
        )


def pricing_for(model: str) -> Dict[str, float]:

    m = model.lower()
    if "gemini" in m:
        if "pro" in m:
            return {
                "input": float(os.environ.get("DYNAMIC_EVAL_GEMINI_PRO_INPUT_PER_MTOK", "1.25")),
                "output": float(os.environ.get("DYNAMIC_EVAL_GEMINI_PRO_OUTPUT_PER_MTOK", "10.00")),
            }
        return {
            "input": float(os.environ.get("DYNAMIC_EVAL_GEMINI_FLASH_INPUT_PER_MTOK", "0.30")),
            "output": float(os.environ.get("DYNAMIC_EVAL_GEMINI_FLASH_OUTPUT_PER_MTOK", "2.50")),
        }
    if "claude" in m:
        return {"input": 1.00, "output": 5.00}
    return {"input": 0.0, "output": 0.0}
