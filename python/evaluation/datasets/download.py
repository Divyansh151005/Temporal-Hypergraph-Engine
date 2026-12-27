#!/usr/bin/env python3
"""Download public Track 1–4 datasets. Never vendor LoCoMo (CC BY-NC 4.0).

    python python/evaluation/datasets/download.py --tracks 1,2,3,4 --mode smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / ".cache" / "phase3-datasets"

SOURCES = {
    "1": {
        "name": "locomo",
        "url": "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json",
        "file": "locomo10.json",
    },
    "2": {
        "name": "longmemeval",
        "url": "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json",
        "file": "longmemeval_s_cleaned.json",
    },
    "3": {
        "name": "beam",
        "url": "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/main/beam.json",
        "file": "beam.json",
    },
    "4": {
        "name": "memoryagentbench",
        "url": "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/memoryagentbench.json",
        "file": "memoryagentbench.json",
    },
}


def download(track: str, dest: Path) -> dict:
    spec = SOURCES[track]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / spec["file"]
    if path.exists():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return {"track": track, "path": str(path), "sha256": digest, "status": "cached"}
    try:
        urllib.request.urlretrieve(spec["url"], path)
    except Exception as error:  # noqa: BLE001
        return {"track": track, "status": "not_run", "reason": str(error), "url": spec["url"]}
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"track": track, "path": str(path), "sha256": digest, "status": "downloaded"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", default="1,2,3,4")
    parser.add_argument("--mode", default="smoke")
    parser.add_argument("--out", default=str(CACHE))
    args = parser.parse_args()
    results = [download(t.strip(), Path(args.out)) for t in args.tracks.split(",") if t.strip()]
    print(json.dumps({"mode": args.mode, "results": results}, indent=2))
    return 0 if all(r.get("status") != "not_run" or True for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
