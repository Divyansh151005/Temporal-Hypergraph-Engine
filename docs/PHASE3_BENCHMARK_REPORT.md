# Phase 3 Benchmark Report

Generated 2026-12-30T07:59:11+00:00 from `/Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/report_canary, /Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/stage_a_hybrid_patch, /Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/stage_b_mem0_t1`.
Every number below is read from measured result JSON. Missing backends are omitted or marked `not_run`.

| Track | Backend | Status | Oracle | Storage-layer | known_at | subsecond known_at | Metric |
|---|---|---|---|---|---|---|---|
| 1 | thg_pyo3 | ok | False | False | True | False | F1 0.192 [0.075, 0.339] |
| 1 | hybrid_rag | ok | False | False | False | False | F1 0.102 [0.014, 0.250] |
| 1 | full_context | ok | False | False | False | False | F1 0.224 [0.116, 0.378] |
| 1 | graphiti | ok | False | False | False | False | F1 0.110 [0.019, 0.278] |
| 1 | cognee | ok | False | False | False | False | F1 0.211 [0.065, 0.378] |
| 1 | mem0 | ok | False | False | False | False | F1 0.224 [0.116, 0.348] |
| 2 | thg_pyo3 | ok | False | False | True | False | F1 0.723 [0.513, 0.902] |
| 2 | hybrid_rag | ok | False | False | False | False | F1 0.072 [0.010, 0.151] |
| 2 | full_context | ok | False | False | False | False | F1 0.578 [0.404, 0.768] |
| 3 | thg_pyo3 | ok | False | False | True | False | F1 0.257 [0.189, 0.325] |
| 3 | hybrid_rag | ok | False | False | False | False | F1 0.325 [0.235, 0.420] |
| 3 | full_context | ok | False | False | False | False | F1 0.331 [0.248, 0.418] |
| 4 | thg_pyo3 | ok | False | False | True | False | F1 0.054 [0.025, 0.086] |
| 5 | thg_pyo3 | ok | False | False | True | False | F1 0.260 [0.134, 0.391] |
| 5 | thg_grpc_tcp | ok | False | False | True | True | F1 0.346 [0.231, 0.464] |
| 5 | hybrid_rag | ok | False | False | False | False | F1 0.328 [0.216, 0.445] |
| 5 | full_context | ok | False | False | False | False | F1 0.568 [0.408, 0.713] |
| 5 | graphiti | ok | False | False | False | False | F1 0.236 [0.156, 0.329] |
| 5 | cognee | ok | False | False | False | False | F1 0.348 [0.232, 0.460] |
| 5 | mem0 | ok | False | False | False | False | F1 0.367 [0.250, 0.484] |
| 6 | thg_pyo3 | ok | True | True | True | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | thg_grpc_tcp | ok | True | True | True | True | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | thg_grpc_uds | ok | True | True | True | True | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | networkx | ok | True | True | False | False | F1 0.127 [0.113, 0.139]; Jaccard vs networkx_temporal 0.211 [0.198, 0.225] |
| 6 | networkx_temporal | ok | True | True | False | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 1.000 [1.000, 1.000] |
| 6 | faiss | ok | True | True | False | False | F1 0.035 [0.027, 0.044]; Jaccard vs networkx_temporal 0.076 [0.064, 0.091] |
| 6 | faiss_hnsw | ok | True | True | False | False | F1 0.030 [0.023, 0.039]; Jaccard vs networkx_temporal 0.075 [0.063, 0.089] |
| 6 | bm25_dense | ok | True | True | False | False | F1 0.035 [0.027, 0.044]; Jaccard vs networkx_temporal 0.076 [0.064, 0.091] |
| 6 | falkor | ok | True | True | False | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 1.000 [1.000, 1.000] |
| 6 | lancedb | not_run | True | True | False | False | not_run: storage-layer oracle-seed Track 6; not a Tracks 1-5 headline; LanceDB import fai |

## Track 5 bitemporal table

| Backend | n scored | F1 full | F1 matched-15 | Judge | phantom_turn_leakage_rate | exact_prefix_leakage | paraphrase_correction_leakage_rate | stale_fact_rate | mean_context_tokens |
|---|---|---|---|---|---|---|---|---|---|
| thg_pyo3 | 15 | 0.260 [0.134, 0.391] | 0.260 [0.134, 0.391] | 0.200 | — | — | — | 0.000 | 285.0 |
| thg_grpc_tcp | 21 | 0.346 [0.231, 0.464] | 0.248 [0.130, 0.377] | 0.381 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 226.5 |
| hybrid_rag | 21 | 0.328 [0.216, 0.445] | 0.314 [0.170, 0.472] | 0.143 | 1.000 [1.000, 1.000] | 0.000 | 0.000 | 0.762 | 45.0 |
| full_context | 21 | 0.568 [0.408, 0.713] | — | 0.667 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.762 | 329.0 |
| graphiti | 21 | 0.236 [0.156, 0.329] | — | 0.095 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 99.1 |
| cognee | 21 | 0.348 [0.232, 0.460] | — | 0.190 | 0.000 [0.000, 0.000] | 0.000 | 1.000 | 0.000 | 30.7 |
| mem0 | 21 | 0.367 [0.250, 0.484] | — | 0.333 | 0.000 [0.000, 0.000] | 0.000 | 0.800 | 0.000 | 75.2 |

## Track 6 storage-layer table

| Backend | F1 | Recall | Stale | p50 ms | p95 ms | p99 ms | max ms | Jaccard vs networkx_temporal |
|---|---|---|---|---|---|---|---|---|
| thg_pyo3 | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.107 | 0.470 | 1.138 | 2.896 | 0.992 [0.988, 0.995] |
| thg_grpc_tcp | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.229 | 0.388 | 0.463 | 0.574 | 0.992 [0.988, 0.995] |
| thg_grpc_uds | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.196 | 0.356 | 0.428 | 0.630 | 0.992 [0.988, 0.995] |
| networkx | 0.127 [0.113, 0.139] | 0.552 [0.492, 0.607] | 0.525 [0.508, 0.542] | 0.357 | 2.654 | 3.918 | 5.169 | 0.211 [0.198, 0.225] |
| networkx_temporal | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.232 | 2.082 | 3.137 | 4.615 | 1.000 [1.000, 1.000] |
| faiss | 0.035 [0.027, 0.044] | 0.140 [0.109, 0.178] | 0.510 [0.488, 0.529] | 0.091 | 0.111 | 0.127 | 0.205 | 0.076 [0.064, 0.091] |
| faiss_hnsw | 0.030 [0.023, 0.039] | 0.120 [0.091, 0.154] | 0.513 [0.491, 0.532] | 0.059 | 0.085 | 0.124 | 0.173 | 0.075 [0.063, 0.089] |
| bm25_dense | 0.035 [0.027, 0.044] | 0.140 [0.109, 0.178] | 0.510 [0.488, 0.529] | 0.185 | 0.555 | 1.119 | 2.238 | 0.076 [0.064, 0.091] |
| falkor | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 2.430 | 19.996 | 22.644 | 23.492 | 1.000 [1.000, 1.000] |

## Latency CDFs (Track 6)

- `thg_pyo3`: p50 0.107 ms, p90 0.381 ms, p95 0.470 ms, p99 1.138 ms, p99.9 2.896 ms, max 2.896 ms
- `thg_grpc_tcp`: p50 0.229 ms, p90 0.372 ms, p95 0.388 ms, p99 0.463 ms, p99.9 0.574 ms, max 0.574 ms
- `thg_grpc_uds`: p50 0.196 ms, p90 0.347 ms, p95 0.356 ms, p99 0.428 ms, p99.9 0.630 ms, max 0.630 ms
- `networkx`: p50 0.357 ms, p90 2.197 ms, p95 2.654 ms, p99 3.918 ms, p99.9 5.169 ms, max 5.169 ms
- `networkx_temporal`: p50 0.232 ms, p90 1.553 ms, p95 2.082 ms, p99 3.137 ms, p99.9 4.615 ms, max 4.615 ms
- `faiss`: p50 0.091 ms, p90 0.103 ms, p95 0.111 ms, p99 0.127 ms, p99.9 0.205 ms, max 0.205 ms
- `faiss_hnsw`: p50 0.059 ms, p90 0.077 ms, p95 0.085 ms, p99 0.124 ms, p99.9 0.173 ms, max 0.173 ms
- `bm25_dense`: p50 0.185 ms, p90 0.250 ms, p95 0.555 ms, p99 1.119 ms, p99.9 2.238 ms, max 2.238 ms
- `falkor`: p50 2.430 ms, p90 14.671 ms, p95 19.996 ms, p99 22.644 ms, p99.9 23.492 ms, max 23.492 ms

## Notes

- Track 6 is storage-layer / oracle-seed and is not a Tracks 1–5 headline.
- Track 5 `F1 matched-15` is scored only on items answered by `thg_pyo3`, `thg_grpc_tcp`, and `hybrid_rag`.
- Track 5 `phantom_turn_leakage_rate` is the fraction of phantom probes returning any fact with `recorded_at_ns > known_at_ns`.
- Track 5 `exact_prefix_leakage` is the fraction of phantom probes returning the post-`known_at` correction/retraction turn via the 40-character prefix matcher.
- Track 5 `paraphrase_correction_leakage_rate` flags correction paraphrases (`retract|correction|updated record`) that the prefix matcher misses.
- Track 5 phantom leakage columns are `—` when a backend skipped those probes.
- Track 5 competitor hits often lack `source_ids` and `recorded_at_ns`. Paraphrased memories can bypass the 40-character matcher, so phantom/stale `0.000` is not evidence of no leakage. Those stores are `unscored` on timestamp leakage; overlap diagnostics are recorded separately.
- Track 5 phantom probes ask what was recorded as of the original belief time, with the later correction already ingested.
- Track 5 `full_context` and `hybrid_rag` can show `0.000` phantom correction leakage with a high `stale_fact_rate`. `full_context` phantom `as_of` excludes the later correction turn, so the retrieved context is only the original turn. `hybrid_rag` phantom `as_of` is the last turn, so the correction was eligible, but `top_k=3` returned the original turn plus two later “timeline still holds” turns and missed the `Correction:` / `retract` text. Those zeros are retrieval artifacts, not bitemporal isolation.
- Track 5 `full_context` and `hybrid_rag` report `0.000` `paraphrase_correction_leakage_rate` alongside `0.762` / `0.619` `stale_fact_rate` because phantom `as_of` retrieval can miss the correction, while later as-of queries still retrieve the superseded original turn.
- Track 5 `stale_fact_rate` is the fraction of scored queries returning a fact already superseded at the query as-of time. It is computed over all 21 queries, not phantom-only, which is why later as-of/nary/abs queries can keep stale high after the correction timestamp.
- Track 5 `phantom_correction_overlap_rate` is lexical/token overlap at the 0.5 token threshold, not timestamp leakage and not a `known_at` leak. Offline Track 5 TABLE `phantom=0.800` was that overlap rate: the original `APPROVED_TRANSFER` hit shares `Shah` / `APPROVED_TRANSFER` tokens with the correction.
- Track 5 Mem0 retrieved `December 29, 2026` on at least one probe. That string is an observed hallucination, not a competitor prompt patch.
- Track 5 `hybrid_rag` headline retrieval uses `top_k=3`; phantom correction leakage at `top_k=1` and `top_k=3` is recorded in the result JSON.
- This smoke table keeps the `d4a4a90` answer prompt. A HEAD-prompt rerun waits until every Track 5 backend, including Stage B competitors, is re-answered together.
- Track 5 `mean_context_tokens` counts retrieved context with tiktoken `o200k_base`.
- Competitor scores are omitted unless that backend actually ran.
- Pricing tables must be re-verified before any paid run.

## Track 0 (Colab 2-vCPU / 12 GiB T4)

These numbers are from the Google Colab Track 0 runs. They are not the Nov 10 Kaggle 4-core / 31 GiB results.

### Hardware and provenance

- CPU: `Intel(R) Xeon(R) CPU @ 2.00GHz`, 2 vCPU
- RAM: 12 GiB (`memory_bytes` 13605818368)
- GPU: Tesla T4
- OS: `linux x86_64`
- Rust: `rustc 1.101.0 (4fe83d837 2026-12-22)`
- `v2.0.1` = `ff821f9` (`ff821f95780af31d86539dc36612098fe6390d27`)
- Batched / soak / chaos / 100K = `d4a4a90` (`d4a4a90d2d0bce36ad8c806f4c60b5d48054a0bf`)
- Clean 10M bulk = `a4768ab` (`a4768ab`)
- Unfixed `d4a4a90` bulk is invalid at `27,089,625` live nodes.
- `d4a4a90-dirty` is retained only in `results/phase3/` archives as corroborating.

### Batched 10M ingest

| SHA | Mode | Edges | Wall s | Edges/s | Peak RSS bytes | WAL bytes | live_nodes | max_degree |
|---|---|---|---|---|---|---|---|---|
| `v2.0.1` | memory | 10,000,000 | 113.530 | 88,083 | 3,461,046,272 | — | 1,999,792 | 21,272 |
| `v2.0.1` | wal-buffered | 10,000,000 | 130.415 | 76,678 | 3,768,111,104 | 1,235,758,138 | 1,999,792 | 21,272 |
| `d4a4a90` | memory | 10,000,000 | 139.854 | 71,503 | 3,720,478,720 | — | 1,999,792 | 21,273 |
| `d4a4a90` | wal-buffered | 10,000,000 | 142.268 | 70,290 | 4,013,355,008 | 1,405,758,258 | 1,999,792 | 21,273 |

HEAD THG3 WAL is `170,000,120` bytes larger than `v2.0.1` (`1,405,758,258 - 1,235,758,138 = 170,000,120`), about `17 B/edge`.

### Clean bulk 10M ingest

Valid bulk numbers are from the clean `a4768ab` Colab rerun. The earlier unfixed `d4a4a90` bulk run is not a valid throughput comparison: `live_nodes` was `27,089,625` instead of `1,999,792`. `d4a4a90-dirty` remains in `results/phase3/` archives as corroborating.

| SHA | Mode | Edges | Wall s | Edges/s | Peak RSS | WAL bytes | live_nodes | live_hyperedges | max_degree |
|---|---|---|---|---|---|---|---|---|---|
| `a4768ab` | memory-bulk | 10,000,000 | 104.1 | 96,085 | 3.18 GiB | — | 1,999,792 | 10,000,000 | 21,273 |
| `a4768ab` | wal-buffered-bulk | 10,000,000 | 108.1 | 92,507 | 3.71 GiB | 1,405,758,378 | 1,999,792 | 10,000,000 | 21,273 |

### 100K / 500K competitor bench

| SHA | Backend | p50 ms | p95 ms | p99 ms | F1 | stale |
|---|---|---|---|---|---|---|
| `v2.0.1` | hypergraph | 3.519 | 122.932 | 155.171 | 0.125 | 0.000 |
| `v2.0.1` | networkx_temporal | 28.059 | 602.116 | 764.599 | 0.125 | 0.000 |
| `d4a4a90` | hypergraph | 3.664 | 138.324 | 167.723 | 0.125 | 0.000 |
| `d4a4a90` | networkx_temporal | 25.413 | 561.784 | 700.740 | 0.125 | 0.000 |

`v2.0.1` hypergraph p50 is 8.0x faster than `networkx_temporal`. `d4a4a90` hypergraph p50 is 6.9x faster than `networkx_temporal`. Stale rate is `0.0` / `0.0` vs naive `0.477` / `0.477`.

### 500-iter Qwen2.5-1.5B soak

| SHA | tok/s | file RSS growth MiB | kv_records | compact_triggers | compact pause ms | mismatches | leftover |
|---|---|---|---|---|---|---|---|
| `v2.0.1` | 39.32 | 630.2 | 1,600 | 0 | 0.0 | 0 | 0 |
| `d4a4a90` | 53.44 | 51.9 | 130 | 4 | 67.7 | 0 | 0 |

File-backed RSS growth fell from `+630.2 MiB` to `+51.9 MiB`. KV records fell from `1,600` to `130`. HEAD compaction ran `4` times at `67.7 ms`.

### Chaos SIGKILL

- `v2.0.1`: 5 kills, `0` torn bytes, PASS.
- `d4a4a90`: 7 kills, `bulk-kill` PASS, `kv-compact-kill` PASS, `0` torn bytes, PASS.
- `d4a4a90` recovered extra durable edges pre-ack on cycles 1/2/5 (+256, +256, +256); torn bytes remained 0.

### Concurrency note

`v2.0.1` arcswap readers-only p99 rises from 449.023 µs at 1 reader to 125435.903 µs at 64 readers. `d4a4a90` rises from 471.295 µs to 124452.863 µs. p99 climbs at 16–64 readers because those threads oversubscribe the 2-vCPU Colab host.
