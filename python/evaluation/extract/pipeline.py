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
from hypergraph_evaluation.llm import LLMError
from hypergraph_evaluation.temporal import to_epoch

# Process-wide extract cache: repeated LongMemEval-S sessions hash to the same (role, content) key.
_SESSION_EXTRACT_CACHE: dict[str, list[dict[str, Any]]] = {}
MAX_EXTRACT_TOKENS = 16_000
EXTRACT_TURN_BUDGET = 15_000
EXTRACT_OVERLAP_TOKENS = 256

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


def _encoding():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def token_count_text(text: str) -> int:
    if not text:
        return 0
    return len(_encoding().encode(text, disallowed_special=()))


def split_text_tokens(text: str, *, max_tokens: int = MAX_EXTRACT_TOKENS, overlap: int = EXTRACT_OVERLAP_TOKENS) -> list[str]:
    """Split oversized text into <=max_tokens windows with a small token overlap."""
    enc = _encoding()
    ids = enc.encode(text or "", disallowed_special=())
    if len(ids) <= max_tokens:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(ids):
        end = min(len(ids), start + max_tokens)
        chunks.append(enc.decode(ids[start:end]))
        if end >= len(ids):
            break
        start = max(end - overlap, start + 1)
    return chunks


def chunk_turns(
    turns: list[Turn],
    *,
    max_tokens: int = MAX_EXTRACT_TOKENS,
    overlap_turns: int = 1,
) -> list[list[Turn]]:
    """Keep session order; never emit a chunk above max_tokens. Oversized turns are split."""
    expanded: list[Turn] = []
    for turn in turns:
        pieces = split_text_tokens(turn.text, max_tokens=max_tokens)
        if len(pieces) == 1:
            expanded.append(turn)
            continue
        for i, piece in enumerate(pieces):
            expanded.append(Turn(
                turn.session_id,
                f"{turn.turn_id}-p{i}",
                turn.role,
                turn.speaker,
                piece,
                turn.timestamp,
                dict(turn.metadata),
            ))
    chunks: list[list[Turn]] = []
    current: list[Turn] = []
    current_tokens = 0
    for turn in expanded:
        n = token_count_text(turn.text)
        if current and current_tokens + n > max_tokens:
            chunks.append(current)
            overlap = current[-overlap_turns:] if overlap_turns else []
            current = list(overlap)
            current_tokens = sum(token_count_text(t.text) for t in current)
            if current_tokens + n > max_tokens:
                current = []
                current_tokens = 0
        current.append(turn)
        current_tokens += n
    if current:
        chunks.append(current)
    return chunks or [[]]


def chunk_token_counts(n_tokens: int, *, max_tokens: int = MAX_EXTRACT_TOKENS, overlap: int = EXTRACT_OVERLAP_TOKENS) -> list[int]:
    if n_tokens <= max_tokens:
        return [max(0, n_tokens)]
    chunks: list[int] = []
    start = 0
    while start < n_tokens:
        end = min(n_tokens, start + max_tokens)
        chunks.append(end - start)
        if end >= n_tokens:
            break
        start = max(end - overlap, start + 1)
    return chunks


def reset_session_extract_cache() -> None:
    _SESSION_EXTRACT_CACHE.clear()


def session_extract_cache_key(session: Any) -> str:
    return session_hash(session)


def turns_from_session(session: Any, *, session_id: str = "session", session_date: str | None = None) -> list[Turn]:
    turns: list[Turn] = []
    rows = session if isinstance(session, (list, tuple)) else [session]
    for i, raw in enumerate(rows):
        if isinstance(raw, dict):
            metadata = dict(raw.get("metadata") or {})
            date = session_date or metadata.get("session_date") or raw.get("session_date")
            if date:
                metadata["session_date"] = str(date)
            ts = raw.get("timestamp")
            turns.append(Turn(
                session_id=str(raw.get("session_id") or session_id),
                turn_id=str(raw.get("turn_id") or f"{session_id}-{i}"),
                role=str(raw.get("role") or "user"),
                speaker=str(raw.get("speaker") or ""),
                text=str(raw.get("text") or raw.get("content") or ""),
                timestamp=int(ts) if ts is not None and ts != "" else i,
                metadata=metadata,
            ))
        elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
            metadata = {"session_date": str(session_date)} if session_date else {}
            turns.append(Turn(session_id, f"{session_id}-{i}", str(raw[0]), "", str(raw[1]), i, metadata))
        else:
            metadata = {"session_date": str(session_date)} if session_date else {}
            turns.append(Turn(session_id, f"{session_id}-{i}", "user", "", str(raw), i, metadata))
    if session_date:
        for turn in turns:
            turn.metadata.setdefault("session_date", str(session_date))
    return turns


def session_date_prefix(turns: list[Turn]) -> str:
    """Prefix extract payloads with available session dates. Same for every backend."""
    dates: list[str] = []
    for turn in turns:
        date = (turn.metadata or {}).get("session_date")
        if date and str(date) not in dates:
            dates.append(str(date))
        elif turn.timestamp and int(turn.timestamp) > 10_000_000:
            from datetime import datetime, timezone

            iso = datetime.fromtimestamp(int(turn.timestamp), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            if iso not in dates:
                dates.append(iso)
    if not dates:
        return ""
    return "[Session Date: " + "; ".join(dates) + "]\n"


def _empty_extraction(raw: dict[str, Any] | None) -> bool:
    if not isinstance(raw, dict):
        return True
    return not (raw.get("entities") or raw.get("hyperedges"))


def _epoch_or_fallback(value: Any, fallback: int) -> int:
    try:
        parsed = to_epoch(value)
    except (TypeError, ValueError):
        parsed = None
    return fallback if parsed is None else int(parsed)


def facts_from_extraction(
    raw: dict[str, Any],
    turns: list[Turn],
    *,
    session_id: str,
    aliases: AliasTable | None = None,
) -> list[dict[str, Any]]:
    """Map extraction-schema hyperedges onto ingest_fact rows."""
    aliases = aliases or AliasTable()
    fallback_ts = turns[0].timestamp if turns else 0
    entity_names = {
        str(ent.get("id") or ""): str(ent.get("name") or ent.get("id") or "")
        for ent in raw.get("entities") or []
        if isinstance(ent, dict)
    }
    facts: list[dict[str, Any]] = []
    for i, edge in enumerate(raw.get("hyperedges") or []):
        if not isinstance(edge, dict):
            continue
        participants: list[str] = []
        surface: dict[str, str] = {}
        for part in edge.get("participants") or []:
            entity_id = part.get("entity_id") if isinstance(part, dict) else str(part)
            if not entity_id:
                continue
            name = entity_names.get(entity_id) or entity_id
            cid = aliases.add(name, entity_id if ":" in entity_id else None)
            participants.append(cid)
            surface[name] = cid
        if session_id:
            sid = aliases.resolve(session_id)
            if sid not in participants:
                participants.append(sid)
            surface[session_id] = sid
        if len(participants) < 2:
            participants.append(aliases.resolve("context"))
        bounds = edge.get("temporal_boundary") or {}
        valid_from = _epoch_or_fallback(bounds.get("valid_from"), fallback_ts)
        valid_to = None if bounds.get("valid_to") in (None, "", "null") else _epoch_or_fallback(bounds.get("valid_to"), fallback_ts)
        # Engine requires valid_to > valid_from. Point-in-time equal bounds stay open-ended.
        if valid_to is not None and valid_to <= valid_from:
            valid_to = None
        facts.append({
            "fact_id": str(edge.get("id") or f"{session_id}-{i}"),
            "event_type": str(edge.get("event_type") or "TURN"),
            "participants": participants,
            "valid_from": valid_from,
            "valid_to": valid_to,
            "text": str(edge.get("summary") or ""),
            "session_id": session_id,
            "aliases": surface,
        })
    return facts


def extract_session(
    session: Any,
    *,
    session_id: str = "session",
    aliases: AliasTable | None = None,
    llm: Any | None = None,
    session_date: str | None = None,
) -> list[dict[str, Any]]:
    """Extract one session once. Cache key is the (role, content) session hash."""
    key = session_extract_cache_key(session)
    cached = _SESSION_EXTRACT_CACHE.get(key)
    if cached is not None:
        return [dict(row) for row in cached]
    turns = turns_from_session(session, session_id=session_id, session_date=session_date)
    chunks = chunk_turns(turns, max_tokens=EXTRACT_TURN_BUDGET)
    facts: list[dict[str, Any]] = []
    if llm is None:
        for chunk in chunks:
            facts.extend(heuristic_extract(chunk, aliases))
    else:
        from datetime import datetime, timezone

        from hypergraph_evaluation.extract_graph import SYSTEM_PROMPT

        system = SYSTEM_PROMPT.format(current_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        for chunk in chunks:
            pending = [chunk]
            while pending:
                piece = pending.pop(0)
                payload = session_date_prefix(piece) + session_payload([{"role": t.role, "content": t.text} for t in piece])
                if token_count_text(payload) > MAX_EXTRACT_TOKENS:
                    if len(piece) <= 1:
                        # Split a single oversized turn rather than aborting the live run.
                        turn = piece[0]
                        halves = split_text_tokens(turn.text, max_tokens=max(1, MAX_EXTRACT_TOKENS // 2))
                        if len(halves) <= 1:
                            raise RuntimeError(f"extract chunk exceeds {MAX_EXTRACT_TOKENS} tokens")
                        pending = [
                            [Turn(turn.session_id, f"{turn.turn_id}-h{i}", turn.role, turn.speaker, text, turn.timestamp, dict(turn.metadata))]
                            for i, text in enumerate(halves)
                        ] + pending
                        continue
                    mid = max(1, len(piece) // 2)
                    pending = [piece[:mid], piece[mid:]] + pending
                    continue
                try:
                    raw = llm.complete_json(system, payload, "extraction")
                except LLMError as error:
                    truncated = "invalid JSON" in str(error) or "Unterminated string" in str(error)
                    if not truncated:
                        raise
                    if len(piece) <= 1:
                        turn = piece[0]
                        halves = split_text_tokens(turn.text, max_tokens=max(1, token_count_text(turn.text) // 2))
                        if len(halves) <= 1:
                            raise
                        pending = [
                            [Turn(turn.session_id, f"{turn.turn_id}-h{i}", turn.role, turn.speaker, text, turn.timestamp, dict(turn.metadata))]
                            for i, text in enumerate(halves)
                        ] + pending
                        continue
                    mid = max(1, len(piece) // 2)
                    pending = [piece[:mid], piece[mid:]] + pending
                    continue
                if token_count_text(payload) > 500 and _empty_extraction(raw):
                    retry_payload = (
                        payload
                        + "\n\nThe previous extraction returned empty entities and hyperedges. "
                        "Extract every factual relation, attribute, and event present in the text."
                    )
                    raw = llm.complete_json(system, retry_payload, "extraction")
                facts.extend(facts_from_extraction(raw, piece, session_id=session_id, aliases=aliases))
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
