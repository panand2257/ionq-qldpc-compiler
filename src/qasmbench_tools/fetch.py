"""Clone (or reuse a cached clone of) the QASMBench benchmark suite."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

DEFAULT_QASMBENCH_URL = "https://github.com/pnnl/QASMBench.git"
DEFAULT_CLONE_DIRNAME = "QASMBench"


class FetchError(RuntimeError):
    """Raised when cloning or inspecting the QASMBench repo fails."""


def _run_git(args: list[str], cwd: Path | None = None) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FetchError(
            "git executable not found on PATH. Install git and ensure it is "
            "available before running this script."
        ) from exc

    if result.returncode != 0:
        raise FetchError(
            f"git {' '.join(args)} failed (exit {result.returncode}):\n"
            f"stdout: {result.stdout.strip()}\n"
            f"stderr: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def fetch_qasmbench(
    destination: Path,
    force: bool = False,
    qasmbench_url: str = DEFAULT_QASMBENCH_URL,
) -> Path:
    """Clone QASMBench into ``destination`` (a directory that will contain
    the ``QASMBench`` repo folder), returning the path to the repo root.

    If a clone already exists at the target path and ``force`` is False,
    it is reused as-is (no re-clone, no fetch/pull). If ``force`` is True,
    any existing directory at the target path is removed and a fresh clone
    is made.
    """

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    repo_path = destination / DEFAULT_CLONE_DIRNAME

    if repo_path.exists():
        if not force:
            if not (repo_path / ".git").exists():
                raise FetchError(
                    f"{repo_path} exists but is not a git repository. "
                    "Re-run with force=True to remove and re-clone it."
                )
            return repo_path
        shutil.rmtree(repo_path)

    _run_git(["clone", qasmbench_url, str(repo_path)])

    if not (repo_path / ".git").exists():
        raise FetchError(
            f"git clone reported success but {repo_path} does not look like "
            "a git repository."
        )

    return repo_path


def get_commit_hash(repo_path: Path) -> str:
    """Return the current commit hash of the cloned QASMBench repo."""

    repo_path = Path(repo_path)
    if not (repo_path / ".git").exists():
        raise FetchError(f"{repo_path} is not a git repository; cannot get commit hash.")
    return _run_git(["rev-parse", "HEAD"], cwd=repo_path)
