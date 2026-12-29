"""Smoke track order and full_context-last backend order."""

from hypergraph_evaluation.harness.run_order import (
    backends_for_track,
    backends_full_context_last,
    order_smoke_tracks,
)


def test_smoke_tracks_run_cheap_high_signal_first():
    assert order_smoke_tracks(["1", "2", "3", "4", "5"], "smoke") == ["5", "1", "2", "3", "4"]
    assert order_smoke_tracks(["1", "2", "5", "6"], "smoke") == ["5", "1", "2", "6"]
    assert order_smoke_tracks(["6", "1", "2", "5"], "smoke") == ["6", "5", "1", "2"]
    assert order_smoke_tracks(["1", "6", "2"], "smoke") == ["1", "6", "2"]
    assert order_smoke_tracks(["1", "2", "3", "4", "5"], "full") == ["1", "2", "3", "4", "5"]
    assert order_smoke_tracks(["4"], "smoke") == ["4"]


def test_full_context_runs_last():
    assert backends_full_context_last(["full_context", "thg_pyo3", "hybrid_rag"]) == [
        "thg_pyo3",
        "hybrid_rag",
        "full_context",
    ]
    assert backends_full_context_last(["thg_pyo3", "hybrid_rag", "full_context"]) == [
        "thg_pyo3",
        "hybrid_rag",
        "full_context",
    ]
    assert backends_full_context_last(["thg_pyo3", "hybrid_rag"]) == ["thg_pyo3", "hybrid_rag"]


def test_track5_adds_grpc_tcp_before_full_context():
    assert backends_for_track("5", ["thg_pyo3", "hybrid_rag", "full_context"]) == [
        "thg_pyo3",
        "thg_grpc_tcp",
        "hybrid_rag",
        "full_context",
    ]
    assert backends_for_track("3", ["thg_pyo3", "hybrid_rag", "full_context"]) == [
        "thg_pyo3",
        "hybrid_rag",
        "full_context",
    ]
    assert backends_for_track("5", ["graphiti", "cognee", "mem0"]) == [
        "graphiti",
        "cognee",
        "mem0",
    ]
