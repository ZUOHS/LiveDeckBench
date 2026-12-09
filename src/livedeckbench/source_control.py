from __future__ import annotations

import re
import subprocess
import os
from pathlib import Path


def git_object_id(repo_root: Path, *args: str, fallback: str) -> str:


    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        completed = None
    if completed is not None:
        value = completed.stdout.strip().lower()
        if completed.returncode == 0 and re.fullmatch(r"[0-9a-f]{40,64}", value):
            return value

    if args == ("rev-parse", "HEAD"):
        ci_commit = str(os.environ.get("CI_COMMIT_SHA") or os.environ.get("GITHUB_SHA") or "").lower()
        if re.fullmatch(r"[0-9a-f]{40,64}", ci_commit):
            return ci_commit
    normalized_fallback = str(fallback).lower()
    if not re.fullmatch(r"[0-9a-f]{40,64}", normalized_fallback):
        raise RuntimeError(f"cannot resolve git {' '.join(args)} and fallback identity is invalid")
    return normalized_fallback
