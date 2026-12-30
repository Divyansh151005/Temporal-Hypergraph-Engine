# Phase 3 Benchmark Report

Generated 2026-12-30T13:36:03+00:00 from `/Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/report_canary, /Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/track6_falkor_smoke, /Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/phase35_unified, /Users/divyanshbarodiya/dev/temporal-hypergraph-engine/results/phase3/stage_b_t3_beam`.
Every number below is read from measured result JSON. Missing backends are omitted or marked `not_run`.

| Track | Backend | Status | Oracle | Storage-layer | known_at | subsecond known_at | Metric |
|---|---|---|---|---|---|---|---|
| 1 | thg_pyo3 | ok | False | False | True | False | F1 0.198 [0.079, 0.345] |
| 1 | hybrid_rag | ok | False | False | False | False | F1 0.112 [0.022, 0.254] |
| 1 | full_context | ok | False | False | False | False | F1 0.199 [0.088, 0.359] |
| 1 | graphiti | ok | False | False | False | False | F1 0.109 [0.019, 0.276] |
| 1 | cognee | ok | False | False | False | False | F1 0.194 [0.047, 0.344] |
| 1 | mem0 | ok | False | False | False | False | F1 0.221 [0.114, 0.345] |
| 2 | thg_pyo3 | ok | False | False | True | False | F1 0.506 [0.316, 0.718] |
| 2 | hybrid_rag | ok | False | False | False | False | F1 0.052 [0.010, 0.107] |
| 2 | full_context | ok | False | False | False | False | F1 0.554 [0.358, 0.765] |
| 3 | thg_pyo3 | ok | False | False | True | False | F1 0.267 [0.201, 0.337] |
| 3 | hybrid_rag | ok | False | False | False | False | F1 0.326 [0.239, 0.418] |
| 3 | full_context | ok | False | False | False | False | F1 0.332 [0.255, 0.422] |
| 3 | cognee | ok | False | False | False | False | F1 0.260 [0.196, 0.335] |
| 3 | mem0 | ok | False | False | False | False | F1 0.258 [0.195, 0.319] |
| 4 | thg_pyo3 | ok | False | False | True | False | F1 0.079 [0.034, 0.128] |
| 4 | hybrid_rag | ok | False | False | False | False | F1 0.217 [0.145, 0.293] |
| 4 | full_context | ok | False | False | False | False | F1 0.244 [0.176, 0.318] |
| 5 | thg_pyo3 | ok | False | False | True | False | F1 0.299 [0.148, 0.446] |
| 5 | thg_grpc_tcp | ok | False | False | True | True | F1 0.375 [0.254, 0.494] |
| 5 | hybrid_rag | ok | False | False | False | False | F1 0.378 [0.263, 0.488] |
| 5 | full_context | ok | False | False | False | False | F1 0.524 [0.370, 0.671] |
| 5 | graphiti | ok | False | False | False | False | F1 0.231 [0.155, 0.312] |
| 5 | cognee | ok | False | False | False | False | F1 0.397 [0.281, 0.506] |
| 5 | mem0 | ok | False | False | False | False | F1 0.383 [0.258, 0.520] |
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

## Tracks 1–4 retrieval table

| Track | Backend | F1 | Judge | Cat 5 | mean ctx | unit |
|---|---|---|---|---|---|---|
| 1 | thg_pyo3 | 0.198 [0.079, 0.345] | 0.400 | 1.000 | 904.0 | words |
| 1 | hybrid_rag | 0.112 [0.022, 0.254] | 0.100 | 0.250 | 177.8 | words |
| 1 | full_context | 0.199 [0.088, 0.359] | 0.400 | 0.250 | 12554.0 | o200k_base |
| 1 | graphiti | 0.109 [0.019, 0.276] | 0.100 | 1.000 | 93.4 | words |
| 1 | cognee | 0.194 [0.047, 0.344] | 0.250 | 0.750 | 19.5 | words |
| 1 | mem0 | 0.221 [0.114, 0.345] | 0.400 | 1.000 | 257.1 | words |
| 2 | thg_pyo3 | 0.506 [0.316, 0.718] | 0.917 | — | 846.8 | words |
| 2 | hybrid_rag | 0.052 [0.010, 0.107] | 0.167 | — | 1271.0 | words |
| 2 | full_context | 0.554 [0.358, 0.765] | 0.917 | — | 101139.7 | o200k_base |
| 3 | thg_pyo3 | 0.267 [0.201, 0.337] | 0.500 | — | 832.9 | words |
| 3 | hybrid_rag | 0.326 [0.239, 0.418] | 0.600 | — | 1914.9 | words |
| 3 | full_context | 0.332 [0.255, 0.422] | 0.500 | — | 115264.5 | o200k_base |
| 3 | cognee | 0.260 [0.196, 0.335] | 0.550 | — | 61.1 | words |
| 3 | mem0 | 0.258 [0.195, 0.319] | 0.300 | — | 334.1 | words |
| 4 | thg_pyo3 | 0.079 [0.034, 0.128] | 0.050 | — | 793.1 | words |
| 4 | hybrid_rag | 0.217 [0.145, 0.293] | 0.750 | — | 4599.0 | words |
| 4 | full_context | 0.244 [0.176, 0.318] | 0.950 | — | 202010.0 | o200k_base |

## Track 5 bitemporal table

| Backend | n scored | F1 full | F1 matched-15 | Judge | phantom_turn_leakage_rate | exact_prefix_leakage | paraphrase_correction_leakage_rate | stale_fact_rate | mean_context_tokens (o200k_base) |
|---|---|---|---|---|---|---|---|---|---|
| thg_pyo3 | 15 | 0.299 [0.148, 0.446] | 0.299 [0.148, 0.446] | 0.333 | — | — | — | 0.000 | 285.0 |
| thg_grpc_tcp | 21 | 0.375 [0.254, 0.494] | 0.284 [0.150, 0.421] | 0.381 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.000 | 226.5 |
| hybrid_rag | 21 | 0.378 [0.263, 0.488] | 0.391 [0.234, 0.548] | 0.381 | 1.000 [1.000, 1.000] | 0.000 | 0.000 | 0.762 | 56.3 |
| full_context | 21 | 0.524 [0.370, 0.671] | — | 0.524 | unscored | 0.000 | 0.000 | 0.762 | 329.0 |
| graphiti | 21 | 0.231 [0.155, 0.312] | — | 0.095 | unscored | 0.000 | 0.000 | 0.238 | 99.1 |
| cognee | 21 | 0.397 [0.281, 0.506] | — | 0.333 | unscored | 0.000 | 1.000 | 0.333 | 29.9 |
| mem0 | 21 | 0.383 [0.258, 0.520] | — | 0.429 | unscored | 0.000 | 0.800 | 0.762 | 95.4 |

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
- Track 5 `full_context` and `hybrid_rag` report `0.000` `paraphrase_correction_leakage_rate` alongside `0.762` `stale_fact_rate` because phantom `as_of` retrieval can miss the correction, while later as-of queries still retrieve the superseded original turn.
- Track 5 `stale_fact_rate` is the fraction of scored queries returning a fact already superseded at the query as-of time. It is computed over all 21 queries, not phantom-only, which is why later as-of/nary/abs queries can keep stale high after the correction timestamp.
- Track 5 published `stale_fact_rate` uses HEAD `_overlap_fact` matching on the live extract ledger. `d4a4a90` raw competitor tables previously reported `0.000` because prefix-only matching missed empty `source_ids`.
- Re-scoring untouched `d4a4a90` canary competitor contexts with the HEAD overlap matcher yields `graphiti` 0.238, `cognee` 0.238, `mem0` 0.762.
- Track 5 `phantom_correction_overlap_rate` is lexical/token overlap at the 0.5 token threshold, not timestamp leakage and not a `known_at` leak. Offline Track 5 TABLE `phantom=0.800` was that overlap rate: the original `APPROVED_TRANSFER` hit shares `Shah` / `APPROVED_TRANSFER` tokens with the correction.
- Track 5 Mem0 retrieved `December 29, 2026` on at least one probe. That string is an observed hallucination, not a competitor prompt patch.
- Track 5 `hybrid_rag` headline retrieval uses `top_k=3`; phantom correction leakage at `top_k=1` and `top_k=3` is recorded in the result JSON.
- This smoke table is the unified `phase35_unified` rerun: HEAD `99de956` answer prompt and `hybrid_k24_b2000` retrieval (`seed_mode=hybrid`, `token_budget=2000`, `top_k=24`).
- Track 5 `thg_grpc_tcp` scores `0.000` on `exact_prefix_leakage`, `paraphrase_correction_leakage_rate`, and `stale_fact_rate` with Judge `0.381`. `mem0` Judge `0.429` leaks `0.800` retractions and scores `0.762` stale. `cognee` leaks `1.000` paraphrase and `0.333` stale. `graphiti` scores Judge `0.095` and stale `0.238`.
- Track 5 `mean_context_tokens` counts retrieved context with tiktoken `o200k_base`.
- Tracks 1–4 `mean ctx words` are whitespace `SearchResult.tokens` (`len(text.split())`) for THG, `hybrid_rag`, and competitors. `full_context` and Track 5 use tiktoken `o200k_base`. Public-track `904` words is not comparable to offline TABLE `1,917` `o200k_base` tokens.
- Track 2 `thg_pyo3` and `full_context` both hit `11/12` Judge (`0.917`). The `thg_pyo3` F1 drop (`0.723` → `0.506`) came from longer phrasing (`5.75` → `8.75` words) over wider `k=24` context.
- Track 4 encyclopedic prose extraction remains a current limitation of graph extraction on dense documents. `stage_a_minilm_final` Judge was `9/20`; the unified `1,282`-edge extract scored `1/20` because retrieved context missed the specific answer facts despite loose `0.600` token-overlap coverage. Unified `hybrid_rag` Judge is `0.750` and `full_context` is `0.950`.
- Ingest vs extract `call×` is competitor ingest calls (`live_calls + cache_hits` on `competitor_internal`) divided by THG extract calls. Track 1: `cognee` `440/19 = 23.2×`, `mem0` `419/19 = 22.1×`. Track 3: `cognee` `424/29 = 14.6×`, `mem0` `388/29 = 13.4×`.
- Total-call footnote (`ingest+answer` vs `extract+answer`): Track 1 `cognee` `460/39 = 11.8×`, `mem0` `439/39 = 11.3×`; Track 3 `cognee` `444/49 = 9.1×`, `mem0` `408/49 = 8.3×`.
- Track 3 BEAM smoke items `1-0 / 1-1 / 2-0 / 2-1` are abstention questions, but `load_beam` does not mark them `unanswerable`, so they are F1-scored against gold “there is no information…”. `thg_pyo3` was the only backend abstaining on `1-0`; `cognee` abstained on `2-1`; `mem0` abstained on none of the four.
- Track 3 Mem0 injected wall-clock `December 30, 2026` into 1 Chat 1 memory and 2 Chat 2 memories, repeating the Track 5 `December 29, 2026` date hallucination.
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
- `0385fe9` is an archived corroborating Track 0 run.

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
