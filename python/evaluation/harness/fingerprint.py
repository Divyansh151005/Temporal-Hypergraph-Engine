"""Environment fingerprint. Fail closed when the git commit SHA is missing."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]


class FingerprintError(RuntimeError):
    """Raised when a required provenance field cannot be recorded."""


def _run(*cmd: str) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO_ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def git_sha() -> str:
    return _run("git", "rev-parse", "HEAD")


def capture_fingerprint(*, require_git_sha: bool = True) -> dict[str, Any]:
    sha = git_sha()
    if require_git_sha and not sha:
        raise FingerprintError("git_sha is empty; refusing to write a Phase 3 result without a commit SHA")
    dirty = bool(_run("git", "status", "--porcelain"))
    rustc = _run("rustc", "--version")
    engine = ""
    try:
        import hypergraph_engine_native as native

        engine = getattr(native, "__version__", "")
    except ImportError:
        engine = ""
    ram = 0
    mem = _run("sysctl", "-n", "hw.memsize")
    if mem.isdigit():
        ram = int(mem)
    else:
        try:
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (ValueError, OSError, AttributeError):
            ram = 0
    gpu = _run("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    packages: dict[str, str] = {}
    for name in ("numpy", "faiss", "networkx", "tiktoken", "openai"):
        try:
            mod = __import__(name if name != "faiss" else "faiss")
            packages[name] = getattr(mod, "__version__", "present")
        except ImportError:
            packages[name] = ""
    embed = "hashing-256"
    try:
        from hypergraph_evaluation.embedder import shared_embedder

        embed = shared_embedder().name
    except Exception:
        embed = os.getenv("EMBEDDING_MODEL") or "hashing-256"
    return {
        "cpu": _run("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor(),
        "gpu": gpu,
        "ram_bytes": ram,
        "os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "python": sys.version.split()[0],
        "rustc": rustc,
        "engine": engine,
        "packages": packages,
        "embed": embed,
        "git_sha": sha,
        "git_dirty": dirty,
        "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
