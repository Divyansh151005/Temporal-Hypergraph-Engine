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
                for turn in sessions[key]:
                    ts += 1
                    turns.append({
                        "session_id": f"{conv_id}-{key}",
                        "turn_id": str(turn.get("dia_id") or f"{key}-{ts}"),
                        "role": "user",
                        "speaker": turn.get("speaker") or "",
                        "text": turn.get("text") or turn.get("compressed_text") or "",
                        "timestamp": ts,
                        "metadata": {},
                    })
        qa_list = conv.get("qa") or []
        if split == "smoke":
            qa_list = qa_list[:20]
        for i, qa in enumerate(qa_list):
            gold, unanswerable = gold_answer(qa)
            items.append({
                "id": f"{conv_id}-{i}",
                "conversation_id": conv_id,
                "category": int(qa.get("category") or 0),
                "question": qa.get("question") or "",
                "gold": gold,
                "unanswerable": unanswerable or int(qa.get("category") or 0) == 5,
                "turns": turns,
            })
    return {"name": "locomo", "split": split, "items": items, "n_items": len(items)}
