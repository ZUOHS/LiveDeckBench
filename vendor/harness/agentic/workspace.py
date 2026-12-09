from __future__ import annotations

import fcntl
import os
import shutil
import tempfile
from pathlib import Path


def workspace_path(workspace: str, path: str) -> str:
    root = Path(workspace).resolve()
    lexical = Path(os.path.abspath(os.path.join(str(root), path)))
    resolved = lexical.resolve()
    if not lexical.is_relative_to(root) or not resolved.is_relative_to(root):
        raise ValueError(f"路径越出工作区: {path}")
    return str(resolved)


def install_skills(ws: str, source: str):
    root = Path(ws).resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / "skills"
    with (root / ".skills-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.lexists(destination):
            if destination.resolve().is_relative_to(root):
                if not destination.is_dir():
                    raise ValueError("workspace skills must be a directory")
                return
            if not destination.is_symlink():
                raise ValueError("external skills must not be reused")
        temporary = Path(tempfile.mkdtemp(prefix=".private-skills-", dir=root))
        try:
            shutil.copytree(source, temporary / "snapshot", symlinks=False)
            if destination.is_symlink():
                replacement = temporary / "link"
                replacement.symlink_to(temporary / "snapshot", target_is_directory=True)
                os.replace(replacement, destination)
            else:
                os.replace(temporary / "snapshot", destination)
                temporary.rmdir()
        except BaseException:
            shutil.rmtree(temporary, ignore_errors=True)
            raise

