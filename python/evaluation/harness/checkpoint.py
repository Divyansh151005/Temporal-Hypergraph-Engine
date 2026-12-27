"""Stage checkpoints so a judge failure does not rerun ingest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def checkpoint_path(run_dir: Path, track: str, backend: str, stage: str, item_id: str) -> Path:
    safe = item_id.replace("/", "_")
    return run_dir / "checkpoints" / track / backend / stage / f"{safe}.json"


def write_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def read_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def write_resume(run_dir: Path, payload: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resume.json").write_text(json.dumps(payload, indent=2) + "\n")
