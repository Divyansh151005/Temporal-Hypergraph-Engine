"""BEAM loader. Stratified smoke/dev/full over Mohammadta/BEAM."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_TIME_ANCHOR = re.compile(r"Time Anchor of ([^.]+)", re.IGNORECASE)

ABILITIES = ("SUM", "IF", "EO", "KU", "TR", "ABS", "CR", "LRU", "TTL", "AR")


def load_beam(path: Path, *, split: str = "smoke") -> dict[str, Any]:
    data = json.loads(path.read_text())
    chats = data if isinstance(data, list) else data.get("chats") or data.get("data") or []
    if split == "smoke":
        chats = chats[:2]
    elif split == "dev":
        chats = chats[:10]
    items = []
    for chat in chats:
        chat_id = str(chat.get("id") or chat.get("chat_id") or len(items))
        questions = chat.get("questions") or chat.get("qa") or []
        if split == "smoke":
            questions = questions[:10]
        turns = _dated_turns(chat.get("turns") or chat.get("messages") or [])
        for i, qa in enumerate(questions):
            items.append({
                "id": f"{chat_id}-{i}",
                "chat_id": chat_id,
                "ability": qa.get("ability") or qa.get("type") or "",
                "question": qa.get("question") or "",
                "gold": qa.get("answer") or "",
                "rubric": qa.get("rubric") or {},
                "turns": turns,
            })
    return {"name": "beam", "split": split, "items": items, "n_items": len(items)}


def _dated_turns(turns: list[Any]) -> list[Any]:
    """Keep turn timestamps and copy any time-anchor text onto session_date."""
    dated: list[Any] = []
    anchor = ""
    for raw in turns:
        if not isinstance(raw, dict):
            dated.append(raw)
            continue
        row = dict(raw)
        text = str(row.get("text") or row.get("content") or "")
        match = _TIME_ANCHOR.search(text)
        if match and not anchor:
            anchor = match.group(1).strip()
        metadata = dict(row.get("metadata") or {})
        date = metadata.get("session_date") or row.get("session_date") or row.get("date") or anchor
        ts = row.get("timestamp")
        if not date and isinstance(ts, (int, float)) and int(ts) > 10_000_000:
            date = str(int(ts))
        if date:
            metadata["session_date"] = str(date)
            row["metadata"] = metadata
        dated.append(row)
    return dated
