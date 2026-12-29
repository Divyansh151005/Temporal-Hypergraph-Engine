"""LoCoMo loader. Download snap-research/locomo data/locomo10.json; never vendor it.

Category 5 is scored for abstention / trap-avoidance only, never token F1 against
the decoy adversarial_answer. Gold lives in qa['answer'] except category 5.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

CATEGORY_NAMES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
    5: "adversarial",
}
SMOKE_QA_CAP = 20
SMOKE_CATEGORIES = (1, 2, 3, 4, 5)


def stratified_smoke_qa(qa_list: list[dict[str, Any]], *, cap: int = SMOKE_QA_CAP) -> list[tuple[int, dict[str, Any]]]:
    """Cover all five LoCoMo categories, including Category 5 abstention items."""
    by_cat: dict[int, list[tuple[int, dict[str, Any]]]] = {cat: [] for cat in SMOKE_CATEGORIES}
    other: list[tuple[int, dict[str, Any]]] = []
    for index, qa in enumerate(qa_list):
        category = int(qa.get("category") or 0)
        if category in by_cat:
            by_cat[category].append((index, qa))
        else:
            other.append((index, qa))
    per_category = max(1, cap // len(SMOKE_CATEGORIES))
    chosen: list[tuple[int, dict[str, Any]]] = []
    leftover: list[tuple[int, dict[str, Any]]] = []
    for category in SMOKE_CATEGORIES:
        chosen.extend(by_cat[category][:per_category])
        leftover.extend(by_cat[category][per_category:])
    leftover.extend(other)
    if len(chosen) < cap:
        chosen.extend(leftover[: cap - len(chosen)])
    chosen.sort(key=lambda row: row[0])
    return chosen[:cap]


def gold_answer(qa: dict[str, Any]) -> tuple[str, bool]:
    category = int(qa.get("category") or 0)
    if category == 5:
        # Trap item: the decoy adversarial_answer is never the scoring gold.
        return "", True
    if "answer" in qa and qa["answer"] not in (None, ""):
        return str(qa["answer"]), False
    if "adversarial_answer" in qa:
        return str(qa["adversarial_answer"]), False
    return "", True


def load_locomo(path: Path, *, split: str = "smoke") -> dict[str, Any]:
    data = json.loads(path.read_text())
    conversations = data if isinstance(data, list) else data.get("data") or data.get("conversations") or []
    if split == "smoke":
        conversations = conversations[:1]
    items = []
    for conv in conversations:
        conv_id = str(conv.get("sample_id") or conv.get("id") or len(items))
        sessions = conv.get("conversation") or conv.get("sessions") or []
        turns = []
        if isinstance(sessions, dict):
            # locomo10 stores session_1, session_2, ... plus session_*_date_time
            keys = sorted(k for k in sessions if k.startswith("session_") and not k.endswith("date_time"))
            ts = 0
            for key in keys:
                session_date = sessions.get(f"{key}_date_time") or ""
                for turn in sessions[key]:
                    ts += 1
                    metadata = {"session_date": str(session_date)} if session_date else {}
                    turns.append({
                        "session_id": f"{conv_id}-{key}",
                        "turn_id": str(turn.get("dia_id") or f"{key}-{ts}"),
                        "role": "user",
                        "speaker": turn.get("speaker") or "",
                        "text": turn.get("text") or turn.get("compressed_text") or "",
                        "timestamp": ts,
                        "metadata": metadata,
                    })
        qa_list = conv.get("qa") or []
        indexed = list(enumerate(qa_list))
        if split == "smoke":
            indexed = stratified_smoke_qa(qa_list)
        for i, qa in indexed:
            gold, unanswerable = gold_answer(qa)
            items.append({
                "id": f"{conv_id}-{i}",
                "conversation_id": conv_id,
                "category": int(qa.get("category") or 0),
                "question": qa.get("question") or "",
                "gold": gold,
                "unanswerable": unanswerable or int(qa.get("category") or 0) == 5,
                "evidence": list(qa.get("evidence") or []),
                "turns": turns,
            })
    return {"name": "locomo", "split": split, "items": items, "n_items": len(items)}
