from __future__ import annotations

import os


ANTHROPIC_BASE_URL = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
ANTHROPIC_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-7")
DEFAULT_TIMEOUT = int(os.environ.get("NOVAPPT_GENERATION_HTTP_TIMEOUT", "1800"))

PRICING = {
    "claude-opus-4-7": {"input": 15.0, "output": 75.0},
    "claude-opus-4-8": {"input": 15.0, "output": 75.0},
}


def get_pricing(model: str = ANTHROPIC_MODEL, batch: bool = False) -> dict[str, float]:
    del batch
    return PRICING.get(model, {"input": 0.0, "output": 0.0})
