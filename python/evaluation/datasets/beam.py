"""BEAM loader. Stratified smoke/dev/full over Mohammadta/BEAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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
        for i, qa in enumerate(questions):
            items.append({
                "id": f"{chat_id}-{i}",
                "chat_id": chat_id,
                "ability": qa.get("ability") or qa.get("type") or "",
                "question": qa.get("question") or "",
                "gold": qa.get("answer") or "",
                "rubric": qa.get("rubric") or {},
                "turns": chat.get("turns") or chat.get("messages") or [],
            })
    return {"name": "beam", "split": split, "items": items, "n_items": len(items)}
