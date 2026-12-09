from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Iterable

from ..paths import DEFAULT_RUN_ROOT, DEFAULT_SITE_ROOT, ROOT, runtime_env


def _deck_map(values: Iterable[str]) -> str:
    pairs: list[str] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"deck mapping must be model=/absolute/deck.html: {value}")
        model, raw_path = value.split("=", 1)
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        pairs.append(f"{model.strip()}={path}")
    return ",".join(pairs)


def run_engine(
    *,
    action: str,
    case_root: Path,
    models: list[str],
    run_id: str,
    run_root: Path = DEFAULT_RUN_ROOT,
    site_root: Path = DEFAULT_SITE_ROOT,
    decks: Iterable[str] = (),
    dry_run: bool = False,
    force_generate: bool = False,
    completion_guard: Path | None = None,
    write_staging_site: bool = True,
    probe_role: str = "all",
) -> int:
    if action not in {"prepare", "generate", "evaluate"}:
        raise ValueError(f"unsupported engine action: {action}")
    execution_root = run_root.resolve() / case_root.resolve().name / run_id
    command = [
        sys.executable,
        "-m",
        "dynamic_eval.evidence_runner",
        "--case-root",
        str(case_root.resolve()),
        "--models",
        ",".join(models),
        "--run-id",
        run_id,
        "--out-root",
        str(run_root.resolve()),
        "--delivery-root",
        str(site_root.resolve()),
        "--generation-root",
        str((execution_root / "generation").resolve()),
    ]
    if action == "prepare":
        command.append("--prepare-generation")
    elif action == "generate":
        command.extend(["--prepare-generation", "--generate"])
        if dry_run:
            command.append("--dry-run-generation")
        if force_generate:
            command.append("--force-generate")
        if completion_guard:
            command.extend(["--generation-completion-guard", str(completion_guard.resolve())])
    else:
        command.extend(["--evaluate", "--evidence-only"])
        command.extend(["--probe-role", probe_role])
        if write_staging_site:
            command.append("--publish-site")
        mapping = _deck_map(decks)
        if mapping:
            command.extend(["--deck-map", mapping])
    completed = subprocess.run(command, cwd=ROOT, env=runtime_env(), check=False)
    return int(completed.returncode)
