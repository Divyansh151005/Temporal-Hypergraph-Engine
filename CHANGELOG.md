# Changelog

## v2.1.0

Notes since v2.0.1 (ff821f9). Published package versions are 2.1.0. BUSL-1.1 Change Date is 2030-12-30. crates.io publishing is deferred pending the engine-core rename.

### Licensing

- Core engine, PyO3 bindings, KV offloader, and evaluation package metadata are BUSL-1.1, with Apache-2.0 conversion four years after each version publish.
- Wire protocol (proto/) and client SDKs remain Apache-2.0.
- Published 2.0.0–2.0.1 artifacts remain SSPL-1.0 as published.

### Engine

- Phase 2 lock-free snapshot reclamation on the read path.
- Exclusive bulk ingest, plus the a4768ab multi-batch bulk_nodes intern fix.
- Bitemporal THG3 storage and known_at_ns queries.
- KV segment compaction: soak records 1,600 -> 130 (12.2× less file-backed RSS growth, +630.2 MiB -> +51.9 MiB).
- scale_stress --help no longer starts a run.

### Evaluation

- Phase 3 evaluation suite covering scale, conversation memory, long conversations, multi-session memory, encyclopedic retrieval, outdated facts, and storage speed.
- Deterministic extraction cache and localhost competitor metering proxy.
- Default public retrieval is hybrid search with a 2,000-token budget and top 24 results (seed_mode=hybrid, token_budget=2000, top_k=24).

### Known storage delta

- HEAD THG3 WAL is +170,000,120 B versus v2.0.1 (1,405,758,258 - 1,235,758,138), about 17 B/edge.
- Prior competitor bench JSONs printed "engine": "2.0.1" because they were recorded before this version bump.
