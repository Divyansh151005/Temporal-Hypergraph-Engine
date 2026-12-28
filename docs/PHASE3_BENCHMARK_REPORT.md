# Phase 3 Benchmark Report

Generated 2026-12-28T05:01:12+00:00 from `/Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/smoke`.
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
| 6 | falkor | not_run | True | True | False | False | not_run: storage-layer oracle-seed Track 6; not a Tracks 1-5 headline; {"status": "not_ru |
| 6 | lancedb | not_run | True | True | False | False | not_run: storage-layer oracle-seed Track 6; not a Tracks 1-5 headline; LanceDB import fai |
| 6 | networkx | ok | True | True | False | False | F1 0.127 [0.113, 0.139]; Jaccard vs networkx_temporal 0.211 [0.198, 0.225] |
| 6 | networkx_temporal | ok | True | True | False | False | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 1.000 [1.000, 1.000] |
| 6 | thg_grpc_tcp | ok | True | True | True | True | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | thg_grpc_uds | ok | True | True | True | True | F1 0.187 [0.172, 0.203]; Jaccard vs networkx_temporal 0.992 [0.988, 0.995] |
| 6 | thg_pyo3 | ok | True | True | True | False | F1 0.188 [0.173, 0.204]; Jaccard vs networkx_temporal 0.987 [0.983, 0.992] |

## Track 5 bitemporal table

| Backend | n scored | F1 full | F1 matched-15 | phantom F1 | phantom_turn_leakage_rate | phantom_correction_leakage_rate | stale_fact_rate | mean_context_tokens |
|---|---|---|---|---|---|---|---|---|
| hybrid_rag | 21 | 0.492 [0.368, 0.622] | 0.557 [0.394, 0.727] | 0.278 [0.257, 0.290] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | 0.524 [0.286, 0.714] | 32.8 |
| thg_grpc_tcp | 21 | 0.760 [0.607, 0.905] | 0.709 [0.479, 0.891] | 0.866 [0.862, 0.870] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 24.3 |
| thg_pyo3 | 15 | 0.709 [0.479, 0.891] | 0.709 [0.479, 0.891] | — | — | — | 0.000 [0.000, 0.000] | 21.4 |

## Track 6 storage-layer table

| Backend | F1 | Recall | Stale | p50 ms | p95 ms | p99 ms | max ms | Jaccard vs networkx_temporal |
|---|---|---|---|---|---|---|---|---|
| bm25_dense | 0.035 [0.027, 0.044] | 0.140 [0.109, 0.178] | 0.510 [0.488, 0.529] | 0.182 | 0.293 | 0.932 | 2.602 | 0.076 [0.064, 0.091] |
| faiss | 0.035 [0.027, 0.044] | 0.140 [0.109, 0.178] | 0.510 [0.488, 0.529] | 0.059 | 0.103 | 0.120 | 0.160 | 0.076 [0.064, 0.091] |
| faiss_hnsw | 0.030 [0.023, 0.039] | 0.120 [0.091, 0.154] | 0.513 [0.491, 0.532] | 0.057 | 0.072 | 0.079 | 0.080 | 0.075 [0.063, 0.089] |
| networkx | 0.127 [0.113, 0.139] | 0.552 [0.492, 0.607] | 0.525 [0.508, 0.542] | 0.362 | 2.224 | 2.906 | 3.371 | 0.211 [0.198, 0.225] |
| networkx_temporal | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.258 | 1.780 | 2.396 | 2.455 | 1.000 [1.000, 1.000] |
| thg_grpc_tcp | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.227 | 0.381 | 0.400 | 0.443 | 0.992 [0.988, 0.995] |
| thg_grpc_uds | 0.187 [0.172, 0.203] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.231 | 0.635 | 1.071 | 1.281 | 0.992 [0.988, 0.995] |
| thg_pyo3 | 0.188 [0.173, 0.204] | 0.748 [0.694, 0.796] | 0.000 [0.000, 0.000] | 0.066 | 0.326 | 0.429 | 1.083 | 0.987 [0.983, 0.992] |

## Latency CDFs (Track 6)

- `bm25_dense`: p50 0.182 ms, p90 0.218 ms, p95 0.293 ms, p99 0.932 ms, p99.9 2.602 ms, max 2.602 ms
- `faiss`: p50 0.059 ms, p90 0.092 ms, p95 0.103 ms, p99 0.120 ms, p99.9 0.160 ms, max 0.160 ms
- `faiss_hnsw`: p50 0.057 ms, p90 0.068 ms, p95 0.072 ms, p99 0.079 ms, p99.9 0.080 ms, max 0.080 ms
- `networkx`: p50 0.362 ms, p90 1.967 ms, p95 2.224 ms, p99 2.906 ms, p99.9 3.371 ms, max 3.371 ms
- `networkx_temporal`: p50 0.258 ms, p90 1.488 ms, p95 1.780 ms, p99 2.396 ms, p99.9 2.455 ms, max 2.455 ms
- `thg_grpc_tcp`: p50 0.227 ms, p90 0.372 ms, p95 0.381 ms, p99 0.400 ms, p99.9 0.443 ms, max 0.443 ms
- `thg_grpc_uds`: p50 0.231 ms, p90 0.422 ms, p95 0.635 ms, p99 1.071 ms, p99.9 1.281 ms, max 1.281 ms
- `thg_pyo3`: p50 0.066 ms, p90 0.266 ms, p95 0.326 ms, p99 0.429 ms, p99.9 1.083 ms, max 1.083 ms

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
