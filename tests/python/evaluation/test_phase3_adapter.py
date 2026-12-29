"""Adapter contract with a mock worker; competitors are never imported."""

from pathlib import Path

from hypergraph_evaluation.adapters.base import Turn
from hypergraph_evaluation.adapters.hybrid_rag import HybridRagAdapter, sanitize_fts_query
from hypergraph_evaluation.adapters.mock import MockBackend
from hypergraph_evaluation.adapters.subprocess import SubprocessBackend
from hypergraph_evaluation.adapters.thg import DEFAULT_DECAY_LAMBDA, ThgAdapter, normalize_surface
from hypergraph_evaluation.extract.pipeline import facts_from_extraction, token_count_text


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


def test_subprocess_drains_worker_stderr(tmp_path: Path):
    worker = tmp_path / "noisy_worker.py"
    worker.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    sys.stderr.write('x' * 200000)\n"
        "    sys.stderr.flush()\n"
        "    req = json.loads(line)\n"
        "    print(json.dumps({'status': 'ok', 'op': req.get('op')}), flush=True)\n"
        "    if req.get('op') == 'close':\n"
        "        break\n"
    )
    backend = SubprocessBackend(name="noisy", worker=worker)
    backend.reset(run_id="t", storage_dir=tmp_path / "store")
    backend.close()


def test_subprocess_search_accepts_track5_session_id():
    import inspect

    params = inspect.signature(SubprocessBackend.search).parameters
    assert "session_id" in params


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


def test_thg_render_keeps_summary_prefix():
    adapter = ThgAdapter()
    text = adapter._render_hit_text(
        "e1",
        "Ada joined Acme as CEO in March 2020.",
        "APPOINTMENT",
        ["ent:ada", "ent:acme"],
        valid_from=1,
        valid_to=None,
        recorded_at_ns=99,
    )
    assert text.startswith("Ada joined Acme as CEO in March 2020.")
    assert "ent:ada" in text
    assert "relation: APPOINTMENT" in text
    assert "valid_from: 1" in text
    assert "recorded_at: 99" in text


def test_surface_linker_maps_vesper_llp_without_gold_ids():
    adapter = ThgAdapter()
    adapter.register_alias("Vesper LLP", "ent:vesper_llp")
    adapter.register_alias("Ines Cho", "ent:ines_cho")
    adapter.register_alias("LLP", "ent:llp")
    assert adapter._link("Before the correction, what was believed about Vesper LLP?") == ["ent:vesper_llp"]
    assert normalize_surface("Vesper LLP") == "vesper llp"


def test_minilm_embedder_is_384d_when_requested(monkeypatch):
    monkeypatch.setenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    from hypergraph_evaluation import embedder as embedder_mod

    embedder_mod._LOGGED = False
    embedder_mod._CACHED = None
    embedder_mod._CACHED_KEY = None
    shared = embedder_mod.shared_embedder()
    vector = shared.embed("Ada joined Acme.")
    assert shared.name == "all-MiniLM-L6-v2"
    assert shared.dim == 384
    assert vector.shape == (384,)


def test_hybrid_rag_chunks_long_haystack_below_full_context(tmp_path: Path):
    adapter = HybridRagAdapter()
    adapter.reset(run_id="r", storage_dir=tmp_path)
    haystack = " ".join(f"token{i} fillerword" for i in range(8000))
    haystack_tokens = token_count_text(haystack)
    adapter.ingest_turn(Turn("s", "hay", "user", "", haystack, 1, {}))
    result = adapter.search('What is token42 about (really)?', top_k=8)
    retrieved = token_count_text(" ".join(hit.text for hit in result.contexts))
    assert haystack_tokens > 10000
    assert retrieved < haystack_tokens // 4
    assert retrieved < 8 * 900
    adapter.close()


def test_track3_full_context_and_hybrid_do_not_leak_across_chats(tmp_path: Path, monkeypatch):
    import json

    from hypergraph_evaluation.tracks.public import run_public_track

    beam = tmp_path / "beam.json"
    beam.write_text(json.dumps([
        {
            "id": "c1",
            "turns": [{"role": "user", "content": "UNIQUE_CHAT_ONE lives in Oslo."}],
            "questions": [{"question": "Where does chat one live?", "answer": "Oslo"}],
        },
        {
            "id": "c2",
            "turns": [{"role": "user", "content": "UNIQUE_CHAT_TWO lives in Lima."}],
            "questions": [{"question": "Where does chat two live?", "answer": "Lima"}],
        },
    ]))
    monkeypatch.setattr("hypergraph_evaluation.tracks.public._dataset_path", lambda track: beam)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    records = run_public_track(
        track="3",
        mode="smoke",
        backends=["hybrid_rag", "full_context"],
        run_dir=run_dir,
        run_id="t3-iso",
        skip_llm=True,
    )
    for rec in records:
        assert rec["status"] == "ok"
        rows = rec["per_query"]
        assert len(rows) == 2
        chat2 = rows[1]["pred"]
        assert "UNIQUE_CHAT_TWO" in chat2
        assert "UNIQUE_CHAT_ONE" not in chat2


def test_point_in_time_equal_bounds_drop_valid_to():
    turns = [Turn("s", "1", "user", "A", "Ada joined Acme.", 1_710_460_800)]
    facts = facts_from_extraction(
        {
            "entities": [{"id": "e:ada", "name": "Ada"}, {"id": "e:acme", "name": "Acme"}],
            "hyperedges": [{
                "id": "h1",
                "event_type": "APPOINTMENT",
                "participants": [{"entity_id": "e:ada"}, {"entity_id": "e:acme"}],
                "temporal_boundary": {
                    "valid_from": "2024-03-15T00:00:00Z",
                    "valid_to": "2024-03-15T00:00:00Z",
                },
                "summary": "Ada joined Acme.",
            }],
        },
        turns,
        session_id="s",
    )
    assert len(facts) == 1
    assert facts[0]["valid_to"] is None
    assert facts[0]["valid_from"] is not None


def test_sanitize_fts_query_survives_natural_language_punctuation():
    query = 'What happened in Fresno (CA)? "gravity" AND Newton?'
    sanitized = sanitize_fts_query(query)
    assert sanitized
    assert "?" not in sanitized
    assert "(" not in sanitized
    adapter_query = sanitized
    assert "OR" in adapter_query


def test_public_tracks_promote_hybrid_k24_b2000():
    from hypergraph_evaluation.tracks.public import _adapter

    adapter = _adapter("thg_pyo3")
    assert adapter.seed_mode == "hybrid"
    assert adapter.token_budget == 2000


def test_hybrid_rag_filters_as_of_before_top_k(tmp_path: Path):
    adapter = HybridRagAdapter()
    adapter.reset(run_id="r", storage_dir=tmp_path)
    adapter.ingest_turn(Turn("healthcare_policy-3", "old", "user", "Nora Feld",
                             "Nora Feld at Lumen Clinic recorded UPDATED_PROTOCOL involving Nora Feld, Lumen Clinic, ICU, Sepsis Protocol.",
                             1_700_030_000, {}))
    adapter.ingest_turn(Turn("healthcare_policy-3", "corr", "user", "N. Feld",
                             "Correction: N. Feld retracted the earlier UPDATED_PROTOCOL note; the attending filed an updated record.",
                             1_700_116_400, {"correction": True}))
    for k in range(2, 12):
        adapter.ingest_turn(Turn(
            "healthcare_policy-3",
            f"later-{k}",
            "user",
            "Nora Feld",
            f"Nora Feld confirmed the Lumen Clinic timeline still holds as of turn {k}.",
            1_700_116_400 + k * 60,
            {},
        ))
    result = adapter.search(
        "Who jointly participated in the UPDATED_PROTOCOL at Lumen Clinic?",
        as_of=1_700_116_400,
        top_k=3,
        session_id="healthcare_policy-3",
    )
    assert result.contexts
    assert all(hit.valid_from is None or hit.valid_from <= 1_700_116_400 for hit in result.contexts)
    adapter.close()


def test_empty_traverse_falls_back_and_preserves_known_at(tmp_path: Path):
    adapter = ThgAdapter(transport="pyo3", temporal="bitemporal")
    adapter.reset(run_id="fallback", storage_dir=tmp_path)
    adapter.ingest_fact(
        event_type="APPOINTED",
        participants=["ent:mateo_alvarez", "ent:helios_robotics"],
        valid_from=1_700_010_000,
        valid_to=None,
        text="Mateo Alvarez at Helios Robotics recorded APPOINTED involving Mateo Alvarez, Helios Robotics, EMEA, 2024-03-01.",
        fact_id="f0",
        session_id="corporate_org-1",
    )
    adapter.commit_ingest()
    seen: dict[str, object] = {}
    engine = adapter._engine

    class _EmptyTraverse:
        def traverse(self, *args, **kwargs):
            return []

        def query_temporal(self, *args, **kwargs):
            seen["known_at"] = kwargs.get("known_at")
            seen["target"] = args[1] if len(args) > 1 else None
            return engine.query_temporal(*args, **kwargs)

    adapter._engine = _EmptyTraverse()  # type: ignore[assignment]
    known_at = int(__import__("time").time()) + 5
    result = adapter.search(
        "What was recorded about Helios Robotics as of the original belief time?",
        as_of=1_700_010_000,
        known_at=known_at,
        top_k=8,
        seeds=["org:missing_seed"],
        session_id="corporate_org-1",
    )
    assert result.contexts
    assert seen.get("known_at") == known_at
    adapter.close()


def test_grpc_empty_traverse_fallback_preserves_known_at_ns():
    from hypergraph_evaluation.adapters.base import SearchHit

    adapter = ThgAdapter(transport="grpc_tcp", temporal="bitemporal")
    adapter._engine = None
    adapter._client = object()
    calls: list[tuple] = []

    def _fake(seeds, target, vector, top_k, known_at, known_at_ns, event_types, hops):
        calls.append((list(seeds), target, known_at, known_at_ns))
        if seeds:
            return [], 1
        return [SearchHit("Mateo Alvarez at Helios Robotics recorded APPOINTED.", 1.0, ["f0"], recorded_at_ns=11)], 1

    adapter._search_grpc = _fake  # type: ignore[method-assign]
    result = adapter.search(
        "What was recorded about Helios Robotics as of the original belief time?",
        as_of=1_700_010_000,
        known_at_ns=1_798_534_963_127_747_000,
        top_k=8,
        seeds=["ent:helios_robotics"],
        session_id="corporate_org-1",
    )
    assert result.contexts
    assert calls[0][0] == ["ent:helios_robotics"]
    assert calls[-1][0] == []
    assert calls[-1][1] == 1_700_010_000
    assert calls[-1][3] == 1_798_534_963_127_747_000
