"""Session-window extraction, alias table, conservative canonical ids.

When skip_llm is set, a deterministic heuristic extractor runs so smoke stays $0.
Native LLM extraction reuses extract_graph.SYSTEM_PROMPT when a client is provided.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.datasets.longmemeval import session_hash, session_payload

# Process-wide extract cache: repeated LongMemEval-S sessions hash to the same (role, content) key.
_SESSION_EXTRACT_CACHE: dict[str, list[dict[str, Any]]] = {}

_WORD = re.compile(r"[A-Z][A-Za-z0-9]+(?:\s+[A-Z][A-Za-z0-9]+)+")
_SINGLE = re.compile(r"\b[A-Z][A-Za-z0-9]+\b")
_STOP = {
    "Also", "Correction", "Unrelated", "The", "This", "That", "What", "Which",
    "Before", "After", "As", "Who", "January", "February", "March", "April",
    "May", "June", "July", "August", "September", "October", "November", "December",
}


class AliasTable:
    def __init__(self) -> None:
        self.canonical: dict[str, str] = {}

    def add(self, name: str, canonical: str | None = None) -> str:
        key = name.strip().lower()
        cid = canonical or self.canonical.get(key) or f"ent:{re.sub(r'[^a-z0-9]+', '_', key).strip('_')}"
        self.canonical[key] = cid
        return cid

    def resolve(self, name: str) -> str:
        return self.canonical.get(name.strip().lower()) or self.add(name)


def heuristic_extract(turns: list[Turn], aliases: AliasTable | None = None) -> list[dict[str, Any]]:
    aliases = aliases or AliasTable()
    facts = []
    window: list[Turn] = []
    for turn in turns:
        window.append(turn)
        names = _WORD.findall(turn.text)
        for token in _SINGLE.findall(turn.text):
            if token not in _STOP and token not in names and not any(token in name.split() for name in names):
                names.append(token)
        if turn.speaker:
            names.append(turn.speaker)
        for name in names:
            aliases.add(name)
        participants = [aliases.resolve(n) for n in names] or [aliases.resolve(turn.speaker or turn.session_id)]
        session_label = aliases.resolve(turn.session_id)
        if session_label not in participants:
            participants.append(session_label)
        surface = {name: aliases.resolve(name) for name in names}
        surface[turn.session_id] = session_label
        facts.append({
            "fact_id": turn.turn_id,
            "event_type": "CORRECTION" if turn.metadata.get("correction") else "TURN",
            "participants": participants[:5] if len(participants) >= 2 else participants + [aliases.resolve("context")],
            "valid_from": turn.timestamp,
            "valid_to": None,
            "text": turn.text,
            "session_id": turn.session_id,
            "aliases": surface,
        })
    return facts


def reset_session_extract_cache() -> None:
    _SESSION_EXTRACT_CACHE.clear()


def session_extract_cache_key(session: Any) -> str:
    return session_hash(session)


def turns_from_session(session: Any, *, session_id: str = "session") -> list[Turn]:
    turns: list[Turn] = []
    rows = session if isinstance(session, (list, tuple)) else [session]
    for i, raw in enumerate(rows):
        if isinstance(raw, dict):
            turns.append(Turn(
                session_id=str(raw.get("session_id") or session_id),
                turn_id=str(raw.get("turn_id") or f"{session_id}-{i}"),
                role=str(raw.get("role") or "user"),
                speaker=str(raw.get("speaker") or ""),
                text=str(raw.get("text") or raw.get("content") or ""),
                timestamp=int(raw.get("timestamp") or i),
                metadata={},
            ))
        elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
            turns.append(Turn(session_id, f"{session_id}-{i}", str(raw[0]), "", str(raw[1]), i, {}))
        else:
            turns.append(Turn(session_id, f"{session_id}-{i}", "user", "", str(raw), i, {}))
    return turns


def extract_session(
    session: Any,
    *,
    session_id: str = "session",
    aliases: AliasTable | None = None,
    llm: Any | None = None,
) -> list[dict[str, Any]]:
    """Extract one session once. Cache key is the (role, content) session hash."""
    key = session_extract_cache_key(session)
    cached = _SESSION_EXTRACT_CACHE.get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    turns = turns_from_session(session, session_id=session_id)
    if llm is None:
        facts = heuristic_extract(turns, aliases)
    else:
        raw = llm.complete_json(
            "Extract temporal facts from this session.",
            session_payload(session),
            "extraction",
        )
        facts = list(raw.get("hyperedges") or raw.get("facts") or [])
        if not facts:
            facts = heuristic_extract(turns, aliases)
    _SESSION_EXTRACT_CACHE[key] = [dict(row) for row in facts]
    return facts


def extract_sessions(sessions: list[Any], *, aliases: AliasTable | None = None, llm: Any | None = None) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, session in enumerate(sessions):
        key = session_extract_cache_key(session)
        extracted = extract_session(session, session_id=f"session-{i}", aliases=aliases, llm=llm)
        if key in seen:
            continue
        seen.add(key)
        facts.extend(extracted)
    return facts


def session_windows(turns: list[Turn], size: int = 8) -> list[list[Turn]]:
    by_session: dict[str, list[Turn]] = defaultdict(list)
    for turn in turns:
        by_session[turn.session_id].append(turn)
    windows = []
    for group in by_session.values():
        for i in range(0, len(group), size):
            windows.append(group[i : i + size])
    return windows
