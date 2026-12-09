from __future__ import annotations

import os
from pathlib import Path

from .paths import ROOT


def load_local_env(path: Path | None = None) -> Path | None:

    candidates = [path] if path else [ROOT / ".env.local", ROOT / ".env"]
    for candidate in candidates:
        if candidate is None or not candidate.exists():
            continue
        for raw in candidate.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        if not os.environ.get("OPENAI_API_KEY") and os.environ.get("OPANAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = os.environ["OPANAI_API_KEY"]
        return candidate
    return None

