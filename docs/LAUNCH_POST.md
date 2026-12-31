Title: Show HN: Temporal Hypergraph Engine v2.1.0 – A lock-free temporal graph in Rust

URL: https://temporal-hypergraph-web.onrender.com/

---

Hi HN,

I built Temporal Hypergraph Engine, a lock-free temporal hypergraph database written in Rust, with a zero-copy CUDA memory offloader for LLM KV-cache blocks. It stores facts as time-bounded N-ary hyperedges and answers "what was true at time T?" during the traversal itself, not as a filter afterwards.

Live site (interactive demo): https://temporal-hypergraph-web.onrender.com/
Code: https://github.com/Divyansh151005/Temporal-Hypergraph-Engine

I am a solo developer. Engine work ran on my M3 laptop; scale, memory, and crash recovery numbers below are from Google Colab (2 vCPU / 12 GiB, Tesla T4, rustc 1.101.0).

Why I built it

- LLM KV-caches grow endlessly. Long-running agents and serving stacks keep accumulating context, and GPU memory is the most expensive place to keep cold blocks. I wanted a tier that could take blocks off the GPU and restore them bit-exact, and decide what to evict using the same notion of "staleness" as the memory layer.
- Traditional graph libraries like NetworkX are too slow for temporal, point-in-time traversals. If every hop has to check a validity window, doing that in Python per edge adds up fast. If you skip it and filter at the end, the traversal has already walked through superseded facts and pulled in neighbours it should never have reached.
- Existing vector databases lose graph structure. Cosine similarity cannot tell you which of two near-identical facts was true in March, and it cannot follow a three-hop chain.

The engineering

- Readers never take a lock. The graph is published as an immutable snapshot behind an ArcSwap. Writers group-commit a batch to a WAL, apply it to a copy-on-write paged arena, and publish the new snapshot with a single atomic pointer swap.
- Temporal validity is checked inside the traversal loop. A hyperedge whose [valid_from, valid_to) window does not contain the query's as_of time is neither returned nor expanded. known_at_ns adds the second time axis.
- Ranking uses a SIMD exponential time decay (8 lanes via wide::f32x8, AVX on x86_64 and NEON on aarch64).
- The PyO3 bindings release the GIL on every call and take embeddings through the buffer protocol. The KV offloader copies straight between a tensor's memory (via data_ptr()) and 64-byte-aligned mmap segments, with file-backed segment compaction.

The numbers

Scale, memory, and crash recovery, Colab 2 vCPU / 12 GiB T4, rustc 1.101.0:

- Clean a4768ab 10M bulk ingest: 96,085 edges/s memory-bulk, 92,507 edges/s WAL-buffered.
- d4a4a90 500-iter Qwen2.5-1.5B soak: file-backed RSS growth +630.2 -> +51.9 MiB, throughput 39.32 -> 53.44 tok/s, KV records 1,600 -> 130, 4 auto compactions, 0 mismatches.
- d4a4a90 100K/500K temporal bench: hypergraph p50 3.664 ms, stale 0.0.
- d4a4a90 chaos: 7 SIGKILL cycles, 0 torn bytes, PASS.

Storage speed local storage microbench, indexed FalkorDBLite vs in-process THG:

- this engine in-process: F1 0.187, recall 0.748, stale 0.000, p50 0.107 ms, p95 0.470 ms, p99 1.138 ms, Jaccard vs networkx_temporal 0.992.
- FalkorDBLite: F1 0.187, recall 0.748, stale 0.000, p50 2.430 ms, p95 19.996 ms, p99 22.644 ms, Jaccard vs networkx_temporal 1.000.
- Latency ratios FalkorDBLite / this engine in-process: p50 2.430/0.107 = 22.7×, p95 19.996/0.470 = 42.5×, p99 22.644/1.138 = 19.9×. Jaccard is not the same: both are scored against networkx_temporal, and THG is 0.992 while indexed FalkorDBLite is 1.000.

Conversational / public smoke, unified hybrid_k24_b2000 retrieval:

LoCoMo conversation memory n=20:

| Backend | F1 | Judge | Cat 5 |
|---|---|---|---|
| this engine in-process | 0.198 | 0.400 | 1.000 |
| mem0 | 0.221 | 0.400 | 1.000 |
| cognee | 0.194 | 0.250 | 0.750 |

LongMemEval long conversations n=12: this engine in-process F1 0.506, Judge 0.917 (11/12); full conversation Judge 0.917; hybrid search Judge 0.167.

BEAM multi-session memory n=20:

| Backend | F1 | Judge | 1-0 abstention |
|---|---|---|---|
| this engine in-process | 0.267 | 0.500 | yes |
| mem0 | 0.258 | 0.300 | no |
| cognee | 0.260 | 0.550 | no |

Outdated facts bitemporal n=21:

| Backend | F1 | Judge | exact_prefix | paraphrase | stale | mean_context_tokens |
|---|---|---|---|---|---|---|
| this engine network | 0.375 | 0.381 | 0.000 | 0.000 | 0.000 | 226.5 |
| mem0 | 0.383 | 0.429 | 0.000 | 0.800 | 0.762 | 95.4 |
| cognee | 0.397 | 0.333 | 0.000 | 1.000 | 0.333 | 29.9 |

Ingest vs extract call× is competitor ingest calls divided by THG extract calls:

- LoCoMo conversation memory: cognee 440/19 = 23.2×, mem0 419/19 = 22.1×.
- BEAM multi-session memory: cognee 426/29 = 14.7×, mem0 388/29 = 13.4×.
- Total-call footnote (ingest+answer vs extract+answer): LoCoMo conversation memory cognee 11.8×, mem0 11.3×; BEAM multi-session memory cognee 9.1×, mem0 8.3×.

Mem0 date hallucination: Outdated facts retrieved December 29, 2026 on at least one probe. BEAM multi-session memory injected wall-clock December 30, 2026 into 1 Chat 1 memory and 2 Chat 2 memories.

Context compression, o200k_base vs o200k_base only (live full conversation mean / offline TABLE hybrid_k24_b2000):

- LoCoMo conversation memory: 12554.0 / 1917.2 = 6.5×
- LongMemEval long conversations: 101139.7 / 1953.4 = 51.8×
- BEAM multi-session memory: 115264.5 / 1942.5 = 59.3×
- Encyclopedic document retrieval: 202010.0 / 1947.2 = 103.7×

Public retrieval mean ctx words are whitespace counts and are not divided by these o200k_base totals.

Honest limitations

- Smoke sample sizes are small: LongMemEval long conversations n=12; LoCoMo conversation memory, BEAM multi-session memory, and encyclopedic document retrieval n=20; Outdated facts n=21.
- Encyclopedic document retrieval extraction is unstable: unified Judge 0.050 (1/20), earlier stage_a_minilm_final 0.450 (9/20), versus hybrid search 0.750 and full conversation 0.950.
- BEAM multi-session memory load_beam does not mark 1-0 / 1-1 / 2-0 / 2-1 as unanswerable, so those abstention items are F1-scored. Only this engine in-process abstained on 1-0.
- Colab 2-vCPU reader p99 climbs at 16–64 threads because those readers oversubscribe the host.
- Outdated facts d4a4a90 competitor stale 0.000 used prefix-only matching and missed empty source_ids. Published HEAD stale_fact_rate uses overlap matching on the live extract ledger.

What is not done yet: the offloader is not yet registered as a vLLM KV connector, Encyclopedic document retrieval graph extraction on dense prose is still weak, and crates.io publishing is deferred because engine-core is taken and still needs a rename.

The website

The site has a bespoke "Transit Diagram" UI. Facts are drawn as lines and stations like a transit map, and you can scrub a timeline to watch a point-in-time traversal change.

The ask

- Try the SDKs: pip install hypergraph-client (or hypergraph-engine-native for in-process use), and npm install @temporal-hypergraph/sdk for TypeScript.
- Review the Rust core, especially ArcSwap snapshot publishing, WAL recovery, and known_at isolation.
- Tell me what you think of the architecture. If a benchmark baseline looks unfair, or you know a workload where this design falls over, I would rather hear it now.

License note: v2.1.0 core engine releases are BUSL-1.1, converting to Apache-2.0 four years after publish. Wire protocol and client SDKs are Apache-2.0. Published v2.0.0–v2.0.1 artifacts remain SSPL-1.0 as published. Versions 1.0.1 and earlier remain MIT OR Apache-2.0.

Thanks for reading. I will be in the comments.
