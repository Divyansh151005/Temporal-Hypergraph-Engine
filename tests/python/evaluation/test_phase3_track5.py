"""Track 5 generator determinism and scoring formulas."""

import json
from pathlib import Path

from hypergraph_evaluation.datasets.locomo import gold_answer, load_locomo
from hypergraph_evaluation.track5.generate import generate_corpus
from hypergraph_evaluation.track5.score import score_question, summarize


def test_live_retraction_extract_aligns_to_correction():
    from hypergraph_evaluation.adapters.base import Turn
    from hypergraph_evaluation.tracks.track5 import _align_correction_facts

    turns = [
        Turn("fintech_compliance-0", "t0", "user", "Priya Shah",
             "Priya Shah at Northbridge Bank recorded APPROVED_TRANSFER.", 100, {}),
        Turn("fintech_compliance-0", "t1", "user", "P. Shah",
             "Correction: P. Shah retracted the earlier APPROVED_TRANSFER note; the CRO filed an updated record.",
             200, {"correction": True}),
    ]
    facts = _align_correction_facts(
        [
            {"event_type": "APPROVED_TRANSFER", "text": "Priya Shah recorded an APPROVED_TRANSFER.", "valid_from": 100},
            {"event_type": "RETRACTION", "text": "P. Shah retracted the earlier APPROVED_TRANSFER note.", "valid_from": 200},
        ],
        turns,
    )
    assert facts[0]["event_type"] == "APPROVED_TRANSFER"
    assert facts[1]["event_type"] == "CORRECTION"


def test_heuristic_extract_records_surface_aliases():
    from hypergraph_evaluation.adapters.base import Turn
    from hypergraph_evaluation.extract.pipeline import heuristic_extract

    turns = [Turn("legal_amendments-2", "t0", "user", "Ines Cho",
                  "Ines Cho at Vesper LLP recorded AMENDED_CLAUSE involving Ines Cho, Vesper LLP, Clause 12, Master Agreement.",
                  1, {})]
    facts = heuristic_extract(turns)
    aliases = facts[0]["aliases"]
    assert aliases["Vesper LLP"] == "ent:vesper_llp"


def test_pyo3_reset_does_not_reuse_prior_store(tmp_path):
    from hypergraph_evaluation.adapters.thg import ThgAdapter

    adapter = ThgAdapter(transport="pyo3", temporal="bitemporal")
    store = tmp_path / "t5_thg_pyo3"
    adapter.reset(run_id="a", storage_dir=store)
    first = adapter.ingest_fact(
        event_type="TURN",
        participants=["ent:ada", "ent:acme"],
        valid_from=10,
        valid_to=None,
        text="Ada was CTO",
        fact_id="f0",
        session_id="s",
    )
    adapter.ingest_fact(
        event_type="CORRECTION",
        participants=["ent:ada", "ent:acme"],
        valid_from=20,
        valid_to=None,
        text="Ada is CEO",
        fact_id="f1",
        supersedes_edge_id=first["id"],
        session_id="s",
    )
    adapter.close()
    adapter.reset(run_id="b", storage_dir=store)
    replay = adapter.ingest_fact(
        event_type="TURN",
        participants=["ent:ada", "ent:acme"],
        valid_from=10,
        valid_to=None,
        text="Ada was CTO",
        fact_id="f0",
        session_id="s",
    )
    correction = adapter.ingest_fact(
        event_type="CORRECTION",
        participants=["ent:ada", "ent:acme"],
        valid_from=20,
        valid_to=None,
        text="Ada is CEO",
        fact_id="f1",
        supersedes_edge_id=replay["id"],
        session_id="s",
    )
    latest = adapter.last_recorded_at_ns()
    result = adapter.search(
        "What did Ada record for Acme?",
        as_of=20,
        known_at=None if latest is None else int(latest) // 1_000_000_000,
        top_k=8,
        session_id="s",
        seeds=["ent:ada"],
    )
    adapter.close()
    texts = [hit.text for hit in result.contexts]
    assert texts
    assert all(text.startswith("Ada is CEO") for text in texts)
    assert "Ada is CEO"[:40] in texts[0]
    assert correction["id"] != first["id"] or replay["id"] != first["id"]


def test_generator_is_deterministic():
    a = generate_corpus("smoke", seed=7)
    b = generate_corpus("smoke", seed=7)
    assert a["sha256"] == b["sha256"]
    assert len(a["scenarios"]) == 5
    assert len(a["questions"]) >= 20
    phantoms = [q for q in a["questions"] if q.get("phantom_probe")]
    assert phantoms
    for question in phantoms:
        assert "before the correction" not in question["text"].lower()
        assert "as of" in question["text"].lower()


def test_score_nary_and_abstention():
    q = {"id": "q", "gold": "UNKNOWN", "unanswerable": True, "gold_ids": [], "type": "unanswerable"}
    row = score_question(q, "UNKNOWN", [], [])
    assert row["abstention"] == 1.0
    summary = summarize([row], seed=7)
    assert summary["abstention"]["point"] == 1.0
    assert summary["stale_fact_rate"]["point"] == 0.0
    assert summary["mean_context_tokens"] == 0.0


def test_phantom_leakage_and_stale_fact_rates():
    ledger = [
        {
            "id": "0",
            "fact_id": "f0",
            "text": "Ines Cho at Vesper LLP recorded AMENDED_CLAUSE involving Ines Cho, Vesper LLP, Clause 12, Master Agreement.",
            "superseded": True,
            "superseded_as_of": 200,
            "event_type": "TURN",
        },
        {
            "id": "1",
            "fact_id": "f1",
            "text": "Correction: I. Cho retracted the earlier AMENDED_CLAUSE note; counsel filed an updated record.",
            "event_type": "CORRECTION",
            "supersedes": "f0",
        },
    ]
    phantom_q = {
        "id": "phantom",
        "gold": ledger[0]["text"],
        "gold_ids": ["f0"],
        "type": "phantom",
        "phantom_probe": True,
        "as_of": 100,
        "known_at_ns": 10,
        "text": "What was recorded about Vesper LLP as of the original belief time?",
    }
    clean = score_question(
        phantom_q,
        ledger[0]["text"],
        [{"text": ledger[0]["text"], "source_ids": ["0"], "recorded_at_ns": 10}],
        ledger,
    )
    leaked = score_question(
        phantom_q,
        ledger[1]["text"],
        [{"text": ledger[1]["text"], "source_ids": ["1"], "recorded_at_ns": 20}],
        ledger,
    )
    assert clean["phantom_leaked"] == 0.0
    assert clean["correction_leaked"] == 0.0
    assert clean["stale"] == 0.0
    assert clean["stale_fact"] == 0.0
    assert leaked["phantom_leaked"] == 1.0
    assert leaked["correction_leaked"] == 1.0
    asof_q = {
        "id": "asof",
        "gold": ledger[1]["text"],
        "gold_ids": ["f1"],
        "type": "as_of_known_at",
        "as_of": 200,
        "text": "What did Ines Cho record for Vesper LLP?",
    }
    stale = score_question(
        asof_q,
        ledger[0]["text"],
        [{"text": ledger[0]["text"], "source_ids": ["0"], "recorded_at_ns": 10}],
        ledger,
    )
    assert stale["stale_fact"] == 1.0
    summary = summarize([clean, leaked, stale], seed=7)
    assert summary["phantom_turn_leakage_rate"]["point"] == 0.5
    assert summary["phantom_correction_leakage_rate"]["point"] == 0.5
    assert summary["phantom_leakage_rate"]["point"] == 0.5
    assert summary["stale_fact_rate"]["point"] == 1.0 / 3.0
    assert summary["mean_context_tokens"] > 0
    skipped = summarize([stale], seed=7)
    assert "phantom_turn_leakage_rate" not in skipped
    assert "phantom_correction_leakage_rate" not in skipped
    assert "n_phantom" not in skipped


def test_paraphrase_overlap_detects_competitor_correction_leakage():
    ledger = [
        {
            "id": "0",
            "fact_id": "f0",
            "text": "Priya Shah at Northbridge Bank recorded APPROVED_TRANSFER involving Priya Shah, Northbridge Bank, Helios Fund, OCC Desk.",
            "superseded": True,
            "superseded_as_of": 200,
            "event_type": "TURN",
        },
        {
            "id": "1",
            "fact_id": "f1",
            "text": "Correction: P. Shah retracted the earlier APPROVED_TRANSFER note; the CRO filed an updated record.",
            "event_type": "CORRECTION",
            "supersedes": "f0",
        },
    ]
    phantom_q = {
        "id": "phantom",
        "gold": ledger[0]["text"],
        "gold_ids": ["f0"],
        "type": "phantom",
        "phantom_probe": True,
        "as_of": 100,
        "known_at_ns": 10,
        "text": "What was recorded about Northbridge Bank as of the original belief time?",
    }
    paraphrased = score_question(
        phantom_q,
        "P. Shah retracted the earlier APPROVED_TRANSFER note.",
        [{
            "text": "P. Shah retracted the earlier APPROVED_TRANSFER note, and the CRO filed an updated record on December 29, 2026.",
            "source_ids": [],
            "recorded_at_ns": None,
        }],
        ledger,
    )
    assert paraphrased["correction_leaked"] == 0.0
    assert paraphrased["correction_overlap_leaked"] == 1.0
    assert paraphrased["phantom_timestamps_present"] is False
    summary = summarize([paraphrased], seed=7)
    assert summary["phantom_turn_leakage_rate"]["unscored"] is True
    assert summary["phantom_correction_overlap_rate"]["point"] == 1.0
    assert paraphrased["exact_prefix_correction_leakage"] == 0.0
    assert paraphrased["paraphrase_correction_leakage"] == 1.0
    assert summary["paraphrase_correction_leakage_rate"]["point"] == 1.0
    assert summary["exact_prefix_correction_leakage"]["point"] == 0.0


def test_locomo_category_5_is_abstention_only():
    gold, trap = gold_answer({"category": 5, "answer": "decoy", "adversarial_answer": "Ada"})
    assert trap is True and gold == ""
    fixture = Path(__file__).parent / "fixtures" / "phase3" / "locomo10.json"
    corpus = load_locomo(fixture, split="smoke")
    cats = {item["category"] for item in corpus["items"]}
    assert 5 in cats
    trap_item = next(i for i in corpus["items"] if i["category"] == 5)
    assert trap_item["unanswerable"] is True
    assert trap_item["gold"] == ""
    dated = [turn for turn in corpus["items"][0]["turns"] if (turn.get("metadata") or {}).get("session_date")]
    assert dated
    assert dated[0]["metadata"]["session_date"] == "2022-01-01"


def test_locomo_smoke_covers_all_five_categories(tmp_path: Path):
    qa = []
    for category in range(1, 6):
        for j in range(6):
            row = {"question": f"q{category}-{j}", "answer": f"a{category}-{j}", "category": category}
            if category == 5:
                row["adversarial_answer"] = "decoy"
            qa.append(row)
    payload = [{
        "sample_id": "conv-smoke",
        "conversation": {"session_1": [{"speaker": "Ada", "dia_id": "D1", "text": "hello"}]},
        "qa": qa,
    }]
    path = tmp_path / "locomo10.json"
    path.write_text(json.dumps(payload))
    corpus = load_locomo(path, split="smoke")
    cats = [item["category"] for item in corpus["items"]]
    assert corpus["n_items"] == 20
    assert set(cats) == {1, 2, 3, 4, 5}
    assert cats.count(5) == 4
    trap = next(item for item in corpus["items"] if item["category"] == 5)
    assert trap["unanswerable"] is True
    assert trap["gold"] == ""


def test_corporate_phantom_empty_when_appointment_valid_from_after_as_of(tmp_path):
    """Helios extract dated the appointment 2024-03-01, after phantom as_of; empty is correct."""
    from hypergraph_evaluation.adapters.thg import ThgAdapter

    adapter = ThgAdapter(transport="pyo3", temporal="bitemporal")
    adapter.reset(run_id="corp", storage_dir=tmp_path)
    adapter.ingest_fact(
        event_type="APPOINTED",
        participants=["person:mateo_alvarez", "org:helios_robotics"],
        valid_from=1_709_251_200,  # 2024-03-01, after phantom as_of 1_700_010_000
        valid_to=None,
        text="Mateo Alvarez was recorded as appointed involving Helios Robotics and EMEA, with the date 2024-03-01.",
        fact_id="f-appointed",
        session_id="corporate_org-1",
    )
    adapter.commit_ingest()
    known_at = int(__import__("time").time()) + 5
    result = adapter.search(
        "What was recorded about Helios Robotics as of the original belief time?",
        as_of=1_700_010_000,
        known_at=known_at,
        top_k=8,
        session_id="corporate_org-1",
    )
    assert result.contexts == []
    adapter.close()


def test_align_correction_marks_retract_text():
    from hypergraph_evaluation.adapters.base import Turn
    from hypergraph_evaluation.tracks.track5 import _align_correction_facts

    turns = [
        Turn("corporate_org-1", "t0", "user", "Mateo Alvarez",
             "Mateo Alvarez at Helios Robotics recorded APPOINTED.", 1_700_010_000, {}),
        Turn("corporate_org-1", "t1", "user", "M. Alvarez",
             "Correction: M. Alvarez retracted the earlier APPOINTED note.", 1_700_096_400, {"correction": True}),
    ]
    aligned = _align_correction_facts(
        [{
            "event_type": "APPOINTED",
            "text": "Mateo Alvarez was appointed; Mateo Alvarez later retracted the earlier APPOINTED note.",
            "valid_from": 1_709_251_200,
        }],
        turns,
    )
    assert aligned[0]["event_type"] == "CORRECTION"


def test_rescore_track5_scores_saved_contexts(tmp_path: Path):
    import importlib.util

    path = Path(__file__).resolve().parents[3] / "benchmarks" / "phase3" / "rescore_track5.py"
    spec = importlib.util.spec_from_file_location("rescore_track5", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    corpus = generate_corpus("smoke", seed=7)
    per_query = []
    for question in corpus["questions"]:
        scenario = next(item for item in corpus["scenarios"] if item["id"] == question["scenario_id"])
        gold = next(fact for fact in scenario["gold_facts"] if fact["id"] in (question.get("gold_ids") or [fact["id"]]))
        per_query.append({
            "id": question["id"],
            "answer": question.get("gold") or "UNKNOWN",
            "judge": "correct",
            "phantom_probe": bool(question.get("phantom_probe")),
            "contexts": [{"text": gold["text"], "source_ids": [gold["id"]], "recorded_at_ns": 10}],
        })
    record = {
        "backend": "hybrid_rag",
        "known_at_supported": False,
        "config": {"seed": 7},
        "metrics": {"stale_fact_rate": {"point": 0.0}, "f1": {"point": 1.0}},
        "per_query": per_query,
    }
    (tmp_path / "track5_hybrid_rag.json").write_text(json.dumps(record))
    loaded = module._load_backend([tmp_path], "hybrid_rag")
    assert loaded is not None
    scored = module.rescore_record(loaded, corpus)
    assert scored["n"] == len(corpus["questions"])
    assert "paraphrase_correction_leakage_rate" in scored
    missing = module._load_backend([tmp_path / "absent"], "hybrid_rag")
    assert missing is None
