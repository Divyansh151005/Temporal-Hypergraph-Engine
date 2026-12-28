# Phase 3 Benchmark Report

Generated 2026-12-28T05:34:51+00:00 from `/Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/report_src`.
Every number below is read from measured result JSON. Missing backends are omitted or marked `not_run`.

| Track | Backend | Status | Oracle | Storage-layer | known_at | subsecond known_at | Metric |
|---|---|---|---|---|---|---|---|
| 1 | full_context | ok | False | False | False | False | score 0.062 [0.000, 0.125] |
| 1 | hybrid_rag | ok | False | False | False | False | score 0.062 [0.000, 0.125] |
| 1 | thg_pyo3 | ok | False | False | True | False | score 0.062 [0.000, 0.125] |
| 2 | full_context | ok | False | False | False | False | score 0.500 [0.000, 1.000] |
| 2 | hybrid_rag | ok | False | False | False | False | score 0.500 [0.000, 1.000] |
| 2 | thg_pyo3 | ok | False | False | True | False | score 0.500 [0.000, 1.000] |
| 3 | full_context | ok | False | False | False | False | score 0.400 [0.400, 0.400] |
| 3 | hybrid_rag | ok | False | False | False | False | score 0.400 [0.400, 0.400] |
| 3 | thg_pyo3 | ok | False | False | True | False | score 0.400 [0.400, 0.400] |
| 4 | full_context | ok | False | False | False | False | score 0.000 [0.000, 0.000] |
| 4 | hybrid_rag | ok | False | False | False | False | score 0.000 [0.000, 0.000] |
| 4 | thg_pyo3 | ok | False | False | True | False | score 0.000 [0.000, 0.000] |
| 5 | hybrid_rag | ok | False | False | False | False | F1 0.492 [0.368, 0.622] |
| 5 | thg_grpc_tcp | ok | False | False | True | True | F1 0.760 [0.607, 0.905] |
| 5 | thg_pyo3 | ok | False | False | True | False | F1 0.709 [0.479, 0.891] |
| 6 | bm25_dense | ok | True | True | False | False | F1 0.035 [0.027, 0.044]; Jaccard vs networkx_temporal 0.076 [0.064, 0.091] |
| 6 | faiss | ok | True | True | False | False | F1 0.035 [0.027, 0.044]; Jaccard vs networkx_temporal 0.076 [0.064, 0.091] |
| 6 | faiss_hnsw | ok | True | True | False | False | F1 0.030 [0.023, 0.039]; Jaccard vs networkx_temporal 0.075 [0.063, 0.089] |
| 6 | falkor | ok | True | True | False | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 1.000 [1.000, 1.000] |
| 6 | networkx | ok | True | True | False | False | F1 0.127 [0.113, 0.139]; Jaccard vs networkx_temporal 0.211 [0.198, 0.225] |
| 6 | networkx_temporal | ok | True | True | False | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 1.000 [1.000, 1.000] |
| 6 | thg_grpc_tcp | ok | True | True | True | True | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | thg_grpc_uds | ok | True | True | True | True | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | thg_pyo3 | ok | True | True | True | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |

## Track 5 bitemporal table

| Backend | n scored | F1 full | F1 matched-15 | phantom F1 | phantom_turn_leakage_rate | phantom_correction_leakage_rate | stale_fact_rate | mean_context_tokens |
|---|---|---|---|---|---|---|---|---|
| hybrid_rag | 21 | 0.492 [0.368, 0.622] | 0.557 [0.394, 0.727] | 0.278 [0.257, 0.290] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.524 [0.286, 0.714] | 32.8 |
| thg_grpc_tcp | 21 | 0.760 [0.607, 0.905] | 0.709 [0.479, 0.891] | 0.866 [0.862, 0.870] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 24.3 |
| thg_pyo3 | 15 | 0.709 [0.479, 0.891] | 0.709 [0.479, 0.891] | — | — | — | 0.000 [0.000, 0.000] | 21.4 |

## Track 6 storage-layer table

| Backend | F1 | Recall | Stale | p50 ms | p95 ms | p99 ms | max ms | Jaccard vs networkx_temporal |
|---|---|---|---|---|---|---|---|---|
| bm25_dense | 0.035 [0.027, 0.044] | 0.140 [0.109, 0.178] | 0.510 [0.488, 0.529] | 0.185 | 0.555 | 1.119 | 2.238 | 0.076 [0.064, 0.091] |
| faiss | 0.035 [0.027, 0.044] | 0.140 [0.109, 0.178] | 0.510 [0.488, 0.529] | 0.091 | 0.111 | 0.127 | 0.205 | 0.076 [0.064, 0.091] |
| faiss_hnsw | 0.030 [0.023, 0.039] | 0.120 [0.091, 0.154] | 0.513 [0.491, 0.532] | 0.059 | 0.085 | 0.124 | 0.173 | 0.075 [0.063, 0.089] |
| falkor | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 2.430 | 19.996 | 22.644 | 23.492 | 1.000 [1.000, 1.000] |
| networkx | 0.127 [0.113, 0.139] | 0.552 [0.492, 0.607] | 0.525 [0.508, 0.542] | 0.357 | 2.654 | 3.918 | 5.169 | 0.211 [0.198, 0.225] |
| networkx_temporal | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.232 | 2.082 | 3.137 | 4.615 | 1.000 [1.000, 1.000] |
| thg_grpc_tcp | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.229 | 0.388 | 0.463 | 0.574 | 0.992 [0.988, 0.995] |
| thg_grpc_uds | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.196 | 0.356 | 0.428 | 0.630 | 0.992 [0.988, 0.995] |
| thg_pyo3 | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.107 | 0.470 | 1.138 | 2.896 | 0.992 [0.988, 0.995] |

## Latency CDFs (Track 6)

- `bm25_dense`: p50 0.185 ms, p90 0.250 ms, p95 0.555 ms, p99 1.119 ms, p99.9 2.238 ms, max 2.238 ms
- `faiss`: p50 0.091 ms, p90 0.103 ms, p95 0.111 ms, p99 0.127 ms, p99.9 0.205 ms, max 0.205 ms
- `faiss_hnsw`: p50 0.059 ms, p90 0.077 ms, p95 0.085 ms, p99 0.124 ms, p99.9 0.173 ms, max 0.173 ms
- `falkor`: p50 2.430 ms, p90 14.671 ms, p95 19.996 ms, p99 22.644 ms, p99.9 23.492 ms, max 23.492 ms
- `networkx`: p50 0.357 ms, p90 2.197 ms, p95 2.654 ms, p99 3.918 ms, p99.9 5.169 ms, max 5.169 ms
- `networkx_temporal`: p50 0.232 ms, p90 1.553 ms, p95 2.082 ms, p99 3.137 ms, p99.9 4.615 ms, max 4.615 ms
- `thg_grpc_tcp`: p50 0.229 ms, p90 0.372 ms, p95 0.388 ms, p99 0.463 ms, p99.9 0.574 ms, max 0.574 ms
- `thg_grpc_uds`: p50 0.196 ms, p90 0.347 ms, p95 0.356 ms, p99 0.428 ms, p99.9 0.630 ms, max 0.630 ms
- `thg_pyo3`: p50 0.107 ms, p90 0.381 ms, p95 0.470 ms, p99 1.138 ms, p99.9 2.896 ms, max 2.896 ms

## Notes

- Track 6 is storage-layer / oracle-seed and is not a Tracks 1–5 headline.
- Track 5 `F1 matched-15` is scored only on items answered by `thg_pyo3`, `thg_grpc_tcp`, and `hybrid_rag`.
- Track 5 `phantom_turn_leakage_rate` is the fraction of phantom probes returning any fact with `recorded_at_ns > known_at_ns`.
- Track 5 `phantom_correction_leakage_rate` is the fraction of phantom probes returning the post-`known_at` correction/retraction turn.
- Track 5 phantom leakage columns are `—` when a backend skipped those probes.
- Track 5 phantom probes ask what was recorded as of the original belief time, with the later correction already ingested.
- Track 5 `hybrid_rag` headline retrieval uses `top_k=3`; phantom correction leakage at `top_k=1` and `top_k=3` is recorded in the result JSON.
- Track 5 `stale_fact_rate` is the fraction of scored queries returning a fact already superseded at the query as-of time.
- Track 5 `mean_context_tokens` counts retrieved context with tiktoken `o200k_base`.
- Competitor scores are omitted unless that backend actually ran.
- Pricing tables must be re-verified before any paid run.
