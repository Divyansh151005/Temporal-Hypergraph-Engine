"""LongMemEval loader. Stream-parse the 2.74 GB M file; never json.load() it on 8 GiB RAM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

QUESTION_TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)

# Official per-category judge templates (short identifiers; full prompts live with the dataset).
JUDGE_TEMPLATES = {
    "single-session-user": "lme_single_session_user",
    "single-session-assistant": "lme_single_session_assistant",
    "single-session-preference": "lme_preference",
    "multi-session": "lme_multi_session",
    "temporal-reasoning": "lme_temporal",
    "knowledge-update": "lme_knowledge_update",
    "abstention": "lme_abstention",
}


def is_abstention(question_id: str) -> bool:
    return str(question_id).endswith("_abs")


def iter_json_array(path: Path) -> Iterator[Any]:
    """Stream a top-level JSON array without loading the whole file."""
    try:
        import ijson
    except ImportError:
        # Fallback for tiny smoke fixtures only.
        data = json.loads(path.read_text())
        yield from data
        return
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item")


def load_longmemeval(path: Path, *, split: str = "smoke", limit: int | None = None) -> dict[str, Any]:
    cap = limit if limit is not None else (12 if split == "smoke" else None)
    items = []
    for i, row in enumerate(iter_json_array(path)):
        qid = str(row.get("question_id") or i)
        items.append({
            "id": qid,
            "question": row.get("question") or "",
            "gold": row.get("answer") or "",
            "question_type": row.get("question_type") or "",
            "unanswerable": is_abstention(qid),
            "haystack_sessions": row.get("haystack_sessions") or row.get("sessions") or [],
            "has_answer": row.get("has_answer"),
            "answer_session_ids": row.get("answer_session_ids") or [],
            "judge_template": JUDGE_TEMPLATES["abstention"] if is_abstention(qid) else JUDGE_TEMPLATES.get(row.get("question_type") or "", "lme_generic"),
        })
        if cap is not None and len(items) >= cap:
            break
    return {"name": "longmemeval", "split": split, "items": items, "n_items": len(items)}
