from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import config as root_config


RUNS_DIR = HERE / "runs"
QUERIES_DIR = HERE / "queries"
DATA_DIR = HERE / "data_openai"
LOGS_DIR = HERE / "logs"
SKILLS_DIR = Path(os.environ.get("AGENTIC_SKILLS_DIR", ROOT / "skills"))
SKILL_NAME = "dazzle-deck"
RENDER_SCRIPT_REL = f"skills/{SKILL_NAME}/scripts/render_deck.py"


ANTHROPIC_MODEL = root_config.ANTHROPIC_MODEL
ANTHROPIC_BASE_URL = root_config.ANTHROPIC_BASE_URL


MAX_TURNS = int(os.environ.get("AGENTIC_MAX_TURNS", "150"))

PER_TURN_MAX_TOKENS = int(os.environ.get("AGENTIC_MAX_TOKENS", "64000"))
THINK_EFFORT = os.environ.get("AGENTIC_EFFORT", "high")
WALL_TIMEOUT_S = int(os.environ.get("AGENTIC_WALL_TIMEOUT", "4500"))
MAX_HEALS = int(os.environ.get("AGENTIC_MAX_HEALS", "2"))


TEACHER_CTX_WINDOW = int(os.environ.get("AGENTIC_CTX_WINDOW", "200000"))
CTX_WARN = int(os.environ.get("AGENTIC_CTX_WARN", "180000"))
CTX_FORCE = int(os.environ.get("AGENTIC_CTX_FORCE", "195000"))
CTX_TOKEN_HEADROOM = 4000


ENABLE_IMAGE_GEN = os.environ.get("ENABLE_IMAGE_GEN", "1") != "0"
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
IMAGE_MODEL = os.environ.get("IMAGE_MODEL", "gpt-image-2")
BASH_TIMEOUT_S = int(os.environ.get("AGENTIC_BASH_TIMEOUT", "180"))
MAX_VISION_EDGE = int(os.environ.get("MAX_VISION_EDGE", "1280"))


DECK_W, DECK_H = 1280, 720
