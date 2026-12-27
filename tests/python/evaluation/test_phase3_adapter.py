"""Adapter contract with a mock worker; competitors are never imported."""

from pathlib import Path

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.adapters.mock import MockBackend
from hypergraph_evaluation.adapters.subprocess import SubprocessBackend
from hypergraph_evaluation.adapters.thg import DEFAULT_DECAY_LAMBDA, ThgAdapter, normalize_surface


def test_mock_batch_ingest(tmp_path: Path):
    backend = MockBackend()
    backend.reset(run_id="r", storage_dir=tmp_path)
    turns = [
        Turn("s", "1", "user", "A", "hello world", 1),
        Turn("s", "2", "assistant", "B", "hello back", 2),
    ]
    receipt = backend.ingest_batch(turns)
    assert receipt.n_turns == 2
    hits = backend.search("hello", top_k=10)
    assert len(hits.contexts) == 2


def test_subprocess_self_test_without_competitor_install(tmp_path: Path):
    worker = Path(__file__).resolve().parents[3] / "benchmarks" / "envs" / "graphiti" / "worker.py"
    backend = SubprocessBackend(name="graphiti", worker=worker, python=None)
    status = backend.self_test()
    assert status["status"] in {"ok", "not_run"}
    if status["status"] == "not_run":
        assert status["reason"]


def test_thg_default_decay_matches_competitor_bench():
    adapter = ThgAdapter()
    assert adapter.decay_lambda == DEFAULT_DECAY_LAMBDA == 1e-6


def test_surface_linker_maps_vesper_llp_without_gold_ids():
    adapter = ThgAdapter()
    adapter.register_alias("Vesper LLP", "ent:vesper_llp")
    adapter.register_alias("Ines Cho", "ent:ines_cho")
    adapter.register_alias("LLP", "ent:llp")
    assert adapter._link("Before the correction, what was believed about Vesper LLP?") == ["ent:vesper_llp"]
    assert normalize_surface("Vesper LLP") == "vesper llp"
