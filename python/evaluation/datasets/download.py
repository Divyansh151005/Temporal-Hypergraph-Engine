#!/usr/bin/env python3
"""Download public Track 1–4 datasets. Never vendor LoCoMo (CC BY-NC 4.0).

    python python/evaluation/datasets/download.py --tracks 1,2,3,4 --mode smoke
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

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
        "url": "https://huggingface.co/datasets/Mohammadta/BEAM/resolve/main/data/100K-00000-of-00001.parquet",
        "file": "beam.json",
        "parquet": "beam-100K.parquet",
    },
    "4": {
        "name": "memoryagentbench",
        "urls": [
            "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/Accurate_Retrieval-00000-of-00001.parquet",
            "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/Conflict_Resolution-00000-of-00001.parquet",
            "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/Long_Range_Understanding-00000-of-00001.parquet",
            "https://huggingface.co/datasets/ai-hyz/MemoryAgentBench/resolve/main/data/Test_Time_Learning-00000-of-00001.parquet",
        ],
        "file": "memoryagentbench.json",
    },
}


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(url, path)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, dict)):
        converted = value.tolist()
        if converted is None:
            return []
        return converted if isinstance(converted, list) else [converted]
    return [value]


def _parse_literal(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str) or not value.strip():
        return value
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value


def _beam_turns(chat: Any) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    sessions = _as_list(chat)
    ts = 0
    for session in sessions:
        messages = _as_list(session) if not isinstance(session, dict) else [session]
        for message in messages:
            if not isinstance(message, dict):
                ts += 1
                turns.append({"role": "user", "content": str(message), "text": str(message), "timestamp": ts})
                continue
            ts += 1
            text = str(message.get("content") or message.get("text") or "")
            turns.append({
                "role": str(message.get("role") or "user"),
                "content": text,
                "text": text,
                "timestamp": ts,
                "turn_id": str(message.get("id") or message.get("index") or ts),
            })
    return turns


def _beam_questions(raw: Any) -> list[dict[str, Any]]:
    parsed = _parse_literal(raw)
    questions: list[dict[str, Any]] = []
    if isinstance(parsed, dict):
        for ability, rows in parsed.items():
            for row in _as_list(rows):
                if not isinstance(row, dict):
                    continue
                questions.append({
                    "ability": str(row.get("ability") or ability),
                    "question": str(row.get("question") or ""),
                    "answer": str(
                        row.get("answer")
                        or row.get("ideal_answer")
                        or row.get("ideal_response")
                        or row.get("ideal_summary")
                        or row.get("expected_compliance")
                        or ""
                    ),
                    "rubric": row.get("rubric") or {},
                })
        return questions
    for row in _as_list(parsed):
        if isinstance(row, dict):
            questions.append({
                "ability": str(row.get("ability") or row.get("type") or ""),
                "question": str(row.get("question") or ""),
                "answer": str(row.get("answer") or row.get("ideal_answer") or ""),
                "rubric": row.get("rubric") or {},
            })
    return questions


def convert_beam(parquet_path: Path, dest: Path) -> None:
    import pandas as pd

    frame = pd.read_parquet(parquet_path)
    chats = []
    for record in frame.to_dict(orient="records"):
        chats.append({
            "id": str(record.get("conversation_id") or len(chats)),
            "chat_id": str(record.get("conversation_id") or len(chats)),
            "turns": _beam_turns(record.get("chat")),
            "questions": _beam_questions(record.get("probing_questions")),
        })
    dest.write_text(json.dumps(chats) + "\n")


def _mab_answer(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, dict)):
        value = value.tolist()
    if isinstance(value, list):
        if value and isinstance(value[0], list):
            return " ".join(str(part) for part in value[0])
        return " ".join(str(part) for part in value)
    return str(value)


def convert_mabench(parquet_paths: list[Path], dest: Path) -> None:
    import pandas as pd

    items: list[dict[str, Any]] = []
    for parquet_path in parquet_paths:
        frame = pd.read_parquet(parquet_path)
        split = parquet_path.name.split("-")[0]
        for record in frame.to_dict(orient="records"):
            metadata = record.get("metadata")
            if metadata is None:
                metadata = {}
            if hasattr(metadata, "tolist") and not isinstance(metadata, dict):
                metadata = metadata.tolist()
            if not isinstance(metadata, dict):
                metadata = {}
            source = metadata.get("source")
            if hasattr(source, "tolist"):
                source = source.tolist()
            task = str(source if source not in (None, "") else split)
            questions = [str(q) for q in _as_list(record.get("questions"))]
            answers = [_mab_answer(a) for a in _as_list(record.get("answers"))]
            context = record.get("context")
            if context is None:
                context = ""
            if hasattr(context, "tolist") and not isinstance(context, (str, bytes)):
                context = context.tolist()
            items.append({
                "id": f"{split}-{len(items)}",
                "task": task,
                "competency": split,
                "questions": questions,
                "answers": answers,
                "question": questions[0] if questions else "",
                "answer": answers[0] if answers else "",
                "context": context if isinstance(context, list) else [str(context)],
            })
    dest.write_text(json.dumps(items) + "\n")


def download(track: str, dest: Path) -> dict:
    spec = SOURCES[track]
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / spec["file"]
    if path.exists():
        return {"track": track, "path": str(path), "sha256": _digest(path), "status": "cached"}
    try:
        if track == "3":
            parquet_path = dest / spec["parquet"]
            if not parquet_path.exists():
                _fetch(spec["url"], parquet_path)
            convert_beam(parquet_path, path)
        elif track == "4":
            parquet_paths = []
            for url in spec["urls"]:
                parquet_path = dest / Path(url).name
                if not parquet_path.exists():
                    _fetch(url, parquet_path)
                parquet_paths.append(parquet_path)
            convert_mabench(parquet_paths, path)
        else:
            _fetch(spec["url"], path)
    except Exception as error:  # noqa: BLE001
        if path.exists() and path.stat().st_size == 0:
            path.unlink()
        return {"track": track, "status": "not_run", "reason": str(error), "url": spec.get("url") or spec.get("urls")}
    return {"track": track, "path": str(path), "sha256": _digest(path), "status": "downloaded"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tracks", default="1,2,3,4")
    parser.add_argument("--mode", default="smoke")
    parser.add_argument("--out", default=str(CACHE))
    args = parser.parse_args()
    results = [download(t.strip(), Path(args.out)) for t in args.tracks.split(",") if t.strip()]
    print(json.dumps({"mode": args.mode, "results": results}, indent=2))
    return 0 if all(r.get("status") != "not_run" for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
