"""LongMemEval loader. Stream-parse the 2.74 GB M file; never json.load() it on 8 GiB RAM."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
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

SPLIT_CAPS = {"smoke": 12, "dev": 100, "full": None}
STRATIFY_SEED = 7


def is_abstention(question_id: str) -> bool:
    return str(question_id).endswith("_abs")


def iter_json_array(path: Path) -> Iterator[Any]:
    """Stream a top-level JSON array without loading the whole file."""
    try:
        import ijson
    except ImportError:
        # Fallback when ijson is not installed; LME-S is ~265 MB and fits this machine.
        data = json.loads(path.read_text())
        yield from data
        return
    with path.open("rb") as handle:
        yield from ijson.items(handle, "item")


def _item_from_row(row: dict[str, Any], index: int) -> dict[str, Any]:
    qid = str(row.get("question_id") or index)
    return {
        "id": qid,
        "question": row.get("question") or "",
        "gold": row.get("answer") or "",
        "question_type": row.get("question_type") or "",
        "unanswerable": is_abstention(qid),
        "haystack_sessions": row.get("haystack_sessions") or row.get("sessions") or [],
        "haystack_session_ids": row.get("haystack_session_ids") or [],
        "haystack_dates": row.get("haystack_dates") or [],
        "question_date": row.get("question_date") or "",
        "has_answer": row.get("has_answer"),
        "answer_session_ids": row.get("answer_session_ids") or [],
        "judge_template": JUDGE_TEMPLATES["abstention"] if is_abstention(qid) else JUDGE_TEMPLATES.get(row.get("question_type") or "", "lme_generic"),
    }


def _session_turns(session: Any) -> list[tuple[str, str]]:
    turns: list[tuple[str, str]] = []
    if isinstance(session, dict):
        turns.append((str(session.get("role") or ""), str(session.get("content") or session.get("text") or "")))
        return turns
    if not isinstance(session, (list, tuple)):
        return turns
    for turn in session:
        if isinstance(turn, dict):
            turns.append((str(turn.get("role") or ""), str(turn.get("content") or turn.get("text") or "")))
        else:
            turns.append(("", str(turn)))
    return turns


def session_hash(session: Any) -> str:
    payload = json.dumps(_session_turns(session), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def session_texts(session: Any) -> list[str]:
    return [content for _role, content in _session_turns(session) if content]


def session_payload(session: Any) -> str:
    """Canonical extract payload: JSON sequence of (role, content) turns."""
    return json.dumps(_session_turns(session), ensure_ascii=False, separators=(",", ":"))


def _token_count(texts: list[str]) -> int:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    return sum(len(enc.encode(t, disallowed_special=())) for t in texts)


def session_dedup_stats(path: Path) -> dict[str, Any]:
    """Count total vs unique (role, content) session hashes across an LME JSON file."""
    total_sessions = 0
    unique: dict[str, list[str]] = {}
    total_texts: list[str] = []
    for row in iter_json_array(path):
        sessions = row.get("haystack_sessions") or row.get("sessions") or []
        for session in sessions:
            total_sessions += 1
            turns = _session_turns(session)
            texts = [content for _role, content in turns if content]
            total_texts.extend(texts)
            digest = session_hash(session)
            unique.setdefault(digest, texts)
    unique_texts = [text for texts in unique.values() for text in texts]
    total_tokens = _token_count(total_texts)
    unique_tokens = _token_count(unique_texts)
    return {
        "total_sessions": total_sessions,
        "unique_sessions": len(unique),
        "total_tokens": total_tokens,
        "unique_tokens": unique_tokens,
        "saved_tokens": max(0, total_tokens - unique_tokens),
        "saved_fraction": (0.0 if total_tokens == 0 else (total_tokens - unique_tokens) / total_tokens),
    }


def stratified_sample(items: list[dict[str, Any]], cap: int, *, seed: int = STRATIFY_SEED) -> list[dict[str, Any]]:
    if cap >= len(items):
        return list(items)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in items:
        by_type[str(item.get("question_type") or "")].append(item)
    rng = random.Random(seed)
    for group in by_type.values():
        rng.shuffle(group)
    n = len(items)
    raw = {key: (len(group) * cap / n) for key, group in by_type.items()}
    alloc = {key: int(value) for key, value in raw.items()}
    remaining = cap - sum(alloc.values())
    order = sorted(by_type, key=lambda key: (-(raw[key] - alloc[key]), key))
    for key in order:
        if remaining <= 0:
            break
        if alloc[key] < len(by_type[key]):
            alloc[key] += 1
            remaining -= 1
    chosen: list[dict[str, Any]] = []
    for key in QUESTION_TYPES:
        chosen.extend(by_type.get(key, [])[: alloc.get(key, 0)])
    for key, group in by_type.items():
        if key not in QUESTION_TYPES:
            chosen.extend(group[: alloc.get(key, 0)])
    return chosen[:cap]


def load_longmemeval(path: Path, *, split: str = "smoke", limit: int | None = None) -> dict[str, Any]:
    cap = limit if limit is not None else SPLIT_CAPS.get(split, SPLIT_CAPS["smoke"])
    items: list[dict[str, Any]] = []
    if split == "dev" and limit is None:
        for i, row in enumerate(iter_json_array(path)):
            items.append(_item_from_row(row, i))
        items = stratified_sample(items, min(100, len(items)))
    else:
        for i, row in enumerate(iter_json_array(path)):
            items.append(_item_from_row(row, i))
            if cap is not None and len(items) >= cap:
                break
        if cap is not None:
            items = items[: min(cap, len(items))]
    return {"name": "longmemeval", "split": split, "items": items, "n_items": len(items)}
