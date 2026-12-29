"""Phase 3 smoke execution order: cheap tracks first, full_context last."""

from __future__ import annotations

SMOKE_TRACK_ORDER = ("5", "1", "2", "3", "4")
_SMOKE_TRACKS = frozenset(SMOKE_TRACK_ORDER)


def order_smoke_tracks(tracks: list[str], mode: str) -> list[str]:
    """Reorder Tracks 5/1/2/3/4 for smoke; keep Track 6/0 in their original slots."""
    if mode != "smoke":
        return list(tracks)
    present = [track for track in SMOKE_TRACK_ORDER if track in tracks]
    if len(present) <= 1:
        return list(tracks)
    pending = iter(present)
    return [next(pending) if track in _SMOKE_TRACKS else track for track in tracks]


def backends_full_context_last(backends: list[str]) -> list[str]:
    """Run every competitor before full_context so a long baseline cannot starve them."""
    ordered = [name for name in backends if name != "full_context"]
    if "full_context" in backends:
        ordered.append("full_context")
    return ordered


def backends_for_track(track: str, backends: list[str]) -> list[str]:
    """Track 5 adds thg_grpc_tcp so the 21-item bitemporal matrix can run."""
    chosen = list(backends)
    wants_thg = any(name.startswith("thg_") for name in chosen)
    if track == "5" and wants_thg and "thg_grpc_tcp" not in chosen:
        if "thg_pyo3" in chosen:
            chosen.insert(chosen.index("thg_pyo3") + 1, "thg_grpc_tcp")
        else:
            chosen.append("thg_grpc_tcp")
    return backends_full_context_last(chosen)
