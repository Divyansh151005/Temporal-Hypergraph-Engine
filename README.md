<div align="center">

# ⚡ Temporal Hypergraph Engine

**🌐 [temporal-hypergraph-web.onrender.com](https://temporal-hypergraph-web.onrender.com/)**

### Time-aware memory for LLMs that never serves a stale fact.

**A lock-free, SIMD-accelerated temporal memory engine for AI agents, written in Rust.**

[![License: BUSL-1.1 / Apache-2.0](https://img.shields.io/badge/license-BUSL--1.1%20%2F%20Apache--2.0-blue.svg)](#-licensing-and-commercial-use)
[![PyPI](https://img.shields.io/pypi/v/hypergraph-client?label=pypi%20hypergraph-client&color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/hypergraph-client/)
[![PyPI native](https://img.shields.io/pypi/v/hypergraph-engine-native?label=pypi%20engine-native&color=3775A9&logo=pypi&logoColor=white)](https://pypi.org/project/hypergraph-engine-native/)
[![npm](https://img.shields.io/npm/v/@temporal-hypergraph/sdk?color=CB3837&logo=npm)](https://www.npmjs.com/package/@temporal-hypergraph/sdk)
<br/>
[![Docker (GHCR)](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/actions/workflows/publish.yml/badge.svg)](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/actions/workflows/publish.yml)
[![CI](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/actions/workflows/engine-validation.yml/badge.svg)](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/actions/workflows/engine-validation.yml)
[![Rust 2021](https://img.shields.io/badge/rust-2021%20edition-orange.svg?logo=rust)](https://doc.rust-lang.org/edition-guide/rust-2021/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB.svg?logo=python&logoColor=white)](https://pypi.org/project/hypergraph-engine-native/)

[**Live demo**](https://temporal-hypergraph-web.onrender.com/) · [**Try it**](#-try-it) · [**Quickstart**](#-quickstart) · [**Benchmarks**](#-benchmarks) · [**Architecture**](#-architecture) · [**Benchmark report**](docs/PHASE3_BENCHMARK_REPORT.md) · [**Docs**](#-documentation) · [**License**](#-licensing-and-commercial-use)

</div>

<br/>

<table>
<tr>
<td align="center" width="33%">
<h2>0.000</h2>
<b>Track 5 stale-fact rate</b><br/>
<sub><code>thg_grpc_tcp</code>, n=21, HEAD overlap matcher; mem0 stale 0.762</sub>
</td>
<td align="center" width="33%">
<h2>22.7×</h2>
<b>faster Track 6 p50</b> than indexed FalkorDBLite<br/>
<sub>0.107 ms vs 2.430 ms, same F1 0.187 and recall 0.748</sub>
</td>
<td align="center" width="33%">
<h2>0.917</h2>
<b>Track 2 LongMemEval Judge</b><br/>
<sub>11/12, ties <code>full_context</code></sub>
</td>
</tr>
<tr>
<td align="center">
<h2>96,085/s</h2>
<b>clean 10M memory-bulk ingest</b><br/>
<sub>Colab 2 vCPU / 12 GiB, 104.1 s, 3.18 GiB RSS</sub>
</td>
<td align="center">
<h2>+51.9 MiB</h2>
<b>soak file-backed RSS growth</b><br/>
<sub>vs +630.2 MiB on v2.0.1; kv_records 1,600 → 130</sub>
</td>
</tr>
</table>

<div align="center"><sub>Measured from <a href="docs/PHASE3_BENCHMARK_REPORT.md">docs/PHASE3_BENCHMARK_REPORT.md</a> and <a href="docs/LAUNCH_POST.md">docs/LAUNCH_POST.md</a>. Hardware labels stay separated. Older Apple M3 and Nov 10 Kaggle figures are retired.</sub></div>

---

## 🧭 Why temporal hypergraphs

Retrieval-augmented LLMs fail quietly when the knowledge base remembers facts that are no longer true. Ask a vector store *"who ran Microsoft in 2010?"* and it happily returns chunks about both Ballmer and Nadella; a naive graph traversal walks straight through superseded edges.

Temporal Hypergraph Engine stores knowledge as **time-bounded N-ary hyperedges**: one fact, any number of participants, a validity window. Every hop of a traversal is filtered by that window, so a query *as of* any instant only follows facts that were true then. Superseded facts are neither returned nor expanded.

```text
 CEO_OF  {person:ballmer, org:microsoft}   valid 2000-01-01 → 2014-02-01
 CEO_OF  {person:nadella, org:microsoft}   valid 2014-02-01 → ongoing

 traverse(["org:microsoft"], as_of=2010)   →  ballmer          (nadella is never touched)
 traverse(["org:microsoft"], as_of=2024)   →  nadella          (ballmer is never touched)
```

| Capability | Vector RAG | Graph RAG (property graph) | **Temporal Hypergraph** |
|---|:---:|:---:|:---:|
| Point-in-time queries enforced during traversal | ✗ | Manual filters | **✓ every hop** |
| N-ary facts kept intact (no reification) | ✗ | Event nodes | **✓ native hyperedges** |
| Multi-hop retrieval | ✗ | ✓ | **✓** |
| Readers never block on writers | n/a | Lock-based | **✓ ArcSwap snapshots** |
| In-process *and* networked access | Varies | Varies | **✓ PyO3 + gRPC** |

<sub>An experimental KV-cache block tier for LLM serving is documented in [Experimental: vLLM KV-Cache Offloader](#-experimental-vllm-kv-cache-offloader). It is not part of the core temporal-memory product.</sub>

## 📊 Benchmarks

Every number below is copied from [docs/PHASE3_BENCHMARK_REPORT.md](docs/PHASE3_BENCHMARK_REPORT.md). Hardware labels stay separated. Track 6 is a local storage microbench. Track 5 is bitemporal smoke, n=21. Conversational / public smoke used unified `hybrid_k24_b2000` retrieval (`seed_mode=hybrid`, `token_budget=2000`, `top_k=24`).

### Track 6 storage-layer table

| Backend | F1 | Recall | Stale | p50 ms | p95 ms | p99 ms | Jaccard vs networkx_temporal |
|---|---:|---:|---:|---:|---:|---:|---:|
| **thg_pyo3** | **0.187** | **0.748** | **0.000** | **0.107** | **0.470** | **1.138** | 0.992 |
| thg_grpc_tcp | 0.187 | 0.748 | 0.000 | 0.229 | 0.388 | 0.463 | 0.992 |
| thg_grpc_uds | 0.187 | 0.748 | 0.000 | 0.196 | 0.356 | 0.428 | 0.992 |
| falkor | 0.187 | 0.748 | 0.000 | 2.430 | 19.996 | 22.644 | 1.000 |
| networkx_temporal | 0.187 | 0.748 | 0.000 | 0.232 | 2.082 | 3.137 | 1.000 |
| networkx | 0.127 | 0.552 | 0.525 | 0.357 | 2.654 | 3.918 | 0.211 |
| faiss | 0.035 | 0.140 | 0.510 | 0.091 | 0.111 | 0.127 | 0.076 |
| faiss_hnsw | 0.030 | 0.120 | 0.513 | 0.059 | 0.085 | 0.124 | 0.075 |
| bm25_dense | 0.035 | 0.140 | 0.510 | 0.185 | 0.555 | 1.119 | 0.076 |

Latency ratios `falkor / thg_pyo3`: p50 `2.430/0.107 = 22.7×`, p95 `19.996/0.470 = 42.5×`, p99 `22.644/1.138 = 19.9×`. FAISS exact and FAISS HNSW are faster on p50 and much less accurate. LanceDB did not run. Track 6 is storage-layer / oracle-seed and is not a Tracks 1–5 headline.

### Track 5 bitemporal table

| Backend | n scored | F1 | Judge | exact_prefix | paraphrase | stale | mean_context_tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| thg_grpc_tcp | 21 | 0.375 | 0.381 | 0.000 | 0.000 | 0.000 | **226.5** |
| mem0 | 21 | 0.383 | 0.429 | 0.000 | 0.800 | 0.762 | 95.4 |
| cognee | 21 | 0.397 | 0.333 | 0.000 | 1.000 | 0.333 | 29.9 |
| graphiti | 21 | 0.231 | 0.095 | 0.000 | 0.000 | 0.238 | 99.1 |
| hybrid_rag | 21 | 0.378 | 0.381 | 0.000 | 0.000 | 0.762 | 56.3 |
| full_context | 21 | 0.524 | 0.524 | 0.000 | 0.000 | 0.762 | 329.0 |

Published `stale_fact_rate` uses HEAD `_overlap_fact` matching. Token counts are tiktoken `o200k_base`. `thg_pyo3` scored 15 of 21 items: F1 0.299, Judge 0.333, stale 0.000, mean context 285.0 tokens.

### Tracks 1–4 retrieval

| Track | Backend | F1 | Judge | Cat 5 |
|---|---|---:|---:|---:|
| 1 | thg_pyo3 | 0.198 | 0.400 | 1.000 |
| 1 | mem0 | 0.221 | 0.400 | 1.000 |
| 1 | cognee | 0.194 | 0.250 | 0.750 |
| 2 | thg_pyo3 | 0.506 | 0.917 | — |
| 2 | full_context | 0.554 | 0.917 | — |
| 3 | thg_pyo3 | 0.267 | 0.500 | — |
| 3 | hybrid_rag | 0.326 | 0.600 | — |
| 4 | thg_pyo3 | 0.079 | 0.050 | — |
| 4 | hybrid_rag | 0.217 | 0.750 | — |
| 4 | full_context | 0.244 | 0.950 | — |

Track 2 Judge is `11/12`. Track 4 unified Judge is `0.050` (`1/20`).

### Track 0 (Colab 2 vCPU / 12 GiB T4)

| Result | Value |
|---|---|
| Clean `a4768ab` 10M memory-bulk | **104.1 s**, **96,085 edges/s**, **3.18 GiB** RSS |
| Clean `a4768ab` 10M wal-buffered-bulk | **108.1 s**, **92,507 edges/s**, **3.71 GiB** RSS |
| 100K / 500K (`d4a4a90`) | hypergraph p50 **3.664 ms**, stale **0.0** vs `networkx_temporal` p50 **25.413 ms** |
| 500-iter Qwen2.5-1.5B soak | file-backed RSS **+630.2 → +51.9 MiB**, kv_records **1,600 → 130**, 0 mismatches |

`v2.0.1` ArcSwap readers-only p99 rises from `449.023 µs` at 1 reader to `125435.903 µs` at 64 readers because those threads oversubscribe the 2-vCPU Colab host.

<details>
<summary><b>Limitations</b></summary>

- Smoke sample sizes: Track 2 `n=12`, Tracks 1/3/4 `n=20`, Track 5 `n=21`.
- Track 4 dense encyclopedic extraction is unstable.
- Track 3 `load_beam` does not mark `1-0 / 1-1 / 2-0 / 2-1` as `unanswerable`.
- Colab 2-vCPU reader p99 climbs at 16–64 threads.
- Track 5 `d4a4a90` prefix-only matching previously reported competitor stale `0.000`.

</details>

## 🏗 Architecture

```text
 ┌──────────────────────────────── Rust core engine ────────────────────────────────┐
 │                                                                                  │
 │   temporal-math                engine-core                     vllm-kv-store     │
 │  ┌──────────────────┐   ┌───────────────────────────┐   ┌─────────────────────┐  │
 │  │ SIMD time decay  │──▶│ Bipartite arena allocator │   │ BLAKE3 content-     │  │
 │  │ Fourier encoding │   │ ArcSwap lock-free index   │   │ addressed KV blocks │  │
 │  │ conflict resolve │   │ Write-ahead log + fsync   │   │ 64B-aligned mmap    │  │
 │  └──────────────────┘   │ Immutable read snapshots  │   │ append-only segments│  │
 │                         └─────────────┬─────────────┘   └──────────┬──────────┘  │
 └───────────────────────────────────────┼────────────────────────────┼─────────────┘
                     ┌───────────────────┴──────────┬─────────────────┘
                     ▼                              ▼
       ┌───────────────────────────┐   ┌───────────────────────────────┐
       │ pyo3-bindings (FFI)       │   │ grpc-server (Tonic)           │
       │ hypergraph_engine_native  │   │ TCP :50051 or Unix socket     │
       │ in-process, raw pointers  │   │ API-key auth, streaming       │
       └─────┬───────────────┬─────┘   └───────────────┬───────────────┘
             ▼               ▼                         ▼
 ┌───────────────────┐ ┌───────────┐   ┌──────────────────────────────────────────┐
 │ hypergraph-       │ │ Python    │   │ hypergraph-client · langchain-hypergraph │
 │ offloader         │ │ apps      │   │ llama-index-hypergraph · @temporal-      │
 │ CUDA ⇄ engine     │ │           │   │ hypergraph/sdk (Vercel AI SDK)           │
 │ KV blocks (vLLM)  │ │           │   │                                          │
 └───────────────────┘ └───────────┘   └──────────────────────────────────────────┘
```

- **Writes** append to a write-ahead log, land in the arena, and publish a new immutable snapshot with a single atomic pointer swap.
- **Reads** load the current snapshot without taking a lock, so a heavy writer never stalls a traversal.
- **Traversals** filter every hop by validity interval at `as_of`, then score by confidence times exponential time decay (and cosine similarity when you pass an embedding).
- **KV blocks** are keyed by a BLAKE3 hash of their token prefix, deduplicated, and can be tied to hyperedges so eviction uses the same temporal decay.

<details>
<summary>Mermaid version</summary>

```mermaid
flowchart LR
    subgraph core [Rust engine core]
        engineCore["engine-core: bipartite arena, WAL, ArcSwap snapshots"]
        temporalMath["temporal-math: SIMD decay, conflict resolution"]
        kvStore["vllm-kv-store: content-addressed KV blocks"]
    end
    subgraph access [Access layer]
        pyo3["pyo3-bindings: in-process"]
        grpc["grpc-server: Tonic over TCP or UDS"]
    end
    subgraph consumers [Consumers]
        vllm["hypergraph_offloader: KV blocks from vLLM-style CUDA tensors"]
        frameworks["LangChain, LlamaIndex, Vercel AI SDK"]
        apps["Python and TypeScript apps"]
    end
    temporalMath --> engineCore
    engineCore --> pyo3
    engineCore --> grpc
    kvStore --> pyo3
    kvStore --> grpc
    pyo3 --> vllm
    pyo3 --> apps
    grpc --> frameworks
```

</details>

## 🎮 Try it

The fastest way to see the engine is the **[interactive demo on the website](https://temporal-hypergraph-web.onrender.com/)**. Its Transit Diagram draws facts as a transit map; scrub the timeline to watch a point-in-time traversal redraw as superseded facts drop out. No install needed.

To run it yourself, follow the Quickstart below.

## 🚀 Quickstart

### 1. Start the server

The prebuilt image serves gRPC on `localhost:50051`; no Rust toolchain needed.

```bash
docker run -d -p 50051:50051 ghcr.io/divyansh151005/temporal-hypergraph-server:2.1.0
```

Add `-v thg-data:/data` to keep data across restarts and `-e HYPERGRAPH_API_KEY=your_key` to require a key. To build from source instead, run `docker build -t temporal-hypergraph-server .` or `cargo run --release -p grpc-server --bin hypergraph-server -- --data-dir ./data`.

### 2. Python: temporal facts and point-in-time traversal

```bash
pip install hypergraph-client
```

```python
from hypergraph_client import HypergraphClient, Hyperedge

Y2000, Y2010, Y2014 = 946684800, 1262304000, 1391212800  # Unix seconds

with HypergraphClient("localhost:50051") as client:
    client.insert(Hyperedge("CEO_OF", ["person:ballmer", "org:microsoft"], Y2000, Y2014,
                            summary="Steve Ballmer was CEO of Microsoft"))
    client.insert(Hyperedge("CEO_OF", ["person:nadella", "org:microsoft"], Y2014,
                            summary="Satya Nadella is CEO of Microsoft"))

    # Who ran Microsoft in 2010? Only facts valid at as_of are returned or expanded.
    # decay_lambda is per day; 0 selects the server default (30-day half-life).
    for edge in client.traverse(["org:microsoft"], k_hops=3, as_of=Y2010, decay_lambda=1e-6):
        print(edge.summary)  # -> Steve Ballmer was CEO of Microsoft
```

`AsyncHypergraphClient` offers the same methods for `asyncio`. See the [Python client README](integrations/python-client/README.md).

### 3. TypeScript

```bash
npm install @temporal-hypergraph/sdk
```

```ts
import { HypergraphClient } from "@temporal-hypergraph/sdk";

const client = new HypergraphClient({ endpoint: "localhost:50051", apiKey: process.env.HYPERGRAPH_API_KEY });

await client.insert({
  eventType: "CEO_OF",
  participants: ["person:nadella", "org:microsoft"],
  validFrom: 1391212800,
  summary: "Satya Nadella is CEO of Microsoft",
});

const facts = await client.traverse(["org:microsoft"], { kHops: 3 });
```

For Vercel AI SDK memory middleware and tools (`@temporal-hypergraph/sdk/ai`), see the [SDK README](integrations/vercel-ai-sdk/README.md). Node.js 18+; the `ai` subpath needs Node.js 22+.

<details>
<summary><b>LangChain, LlamaIndex and in-process (no server) one-liners</b></summary>

**LangChain** (`pip install langchain-hypergraph`)

```python
from langchain_hypergraph import TemporalHypergraph; memory = TemporalHypergraph(api_key="your_key", session_id="user-42")
```

**LlamaIndex** (`pip install llama-index-hypergraph`)

```python
from llama_index_hypergraph import TemporalHypergraph; memory = TemporalHypergraph(api_key="your_key", session_id="user-42")
```

**In-process, no server** (`pip install hypergraph-engine-native`)

```python
from hypergraph_engine_native import NativeHypergraphEngine

engine = NativeHypergraphEngine.in_memory()
engine.insert_hyperedge_fast("CEO_OF", ["person:nadella", "org:microsoft"], 1391212800, None, b"")
engine.traverse(["org:microsoft"], k_hops=3, as_of=1700000000, decay_lambda=1e-6)
```

</details>

Each integration has its own README with the full API: [Python client](integrations/python-client/README.md) · [LangChain](integrations/langchain/README.md) · [LlamaIndex](integrations/llamaindex/README.md) · [Vercel AI SDK](integrations/vercel-ai-sdk/README.md) · [native bindings](crates/pyo3-bindings/README.md) · [KV offloader](python/README.md)

## 📦 Packages

| Package | Registry | Purpose |
|---|---|---|
| `ghcr.io/divyansh151005/temporal-hypergraph-server` | GHCR | gRPC server image (amd64, arm64) |
| [`hypergraph-engine-native`](https://pypi.org/project/hypergraph-engine-native/) | PyPI | In-process PyO3 bindings and KV block store |
| [`hypergraph-client`](https://pypi.org/project/hypergraph-client/) | PyPI | Python gRPC client (sync and async) |
| [`langchain-hypergraph`](https://pypi.org/project/langchain-hypergraph/) | PyPI | LangChain chat memory and vector store |
| [`llama-index-hypergraph`](https://pypi.org/project/llama-index-hypergraph/) | PyPI | LlamaIndex retriever and chat memory |
| [`hypergraph-offloader`](https://pypi.org/project/hypergraph-offloader/) | PyPI | Experimental KV-cache block offloader for PyTorch and vLLM |
| [`@temporal-hypergraph/sdk`](https://www.npmjs.com/package/@temporal-hypergraph/sdk) | npm | TypeScript client and Vercel AI SDK memory |

## 🧪 Experimental: vLLM KV-Cache Offloader

This path is experimental. The core product is temporal memory for AI agents. The offloader stores and restores KV-cache blocks beside a running model; it is not yet registered as a vLLM KV connector.

```bash
pip install hypergraph-offloader
```

```python
import torch
import hypergraph_engine_native as native
from hypergraph_offloader import HypergraphKVOffloader, KvLayout

layout = KvLayout(num_layers=28, block_size=16, num_heads=2, head_dim=128, dtype=torch.float16)
engine = native.NativeHypergraphEngine("./thg-data", sync="buffered")
offloader = HypergraphKVOffloader(engine, layout=layout)

key = offloader.hash_block_tokens(range(16))             # BLAKE3 over the token prefix
block = torch.randn(layout.shape, dtype=torch.float16, device="cuda")
offloader.offload_kv_tensor(key, block)                  # GPU -> pinned staging -> mmap segment

restored = torch.empty_like(block)
assert offloader.prefetch_kv_block(key, restored) and torch.equal(restored, block)
offloader.close()
```

On the Colab Track 0 soak of Qwen2.5-1.5B (500 iterations), file-backed RSS growth fell from **+630.2 MiB** on v2.0.1 to **+51.9 MiB**, kv_records fell from **1,600** to **130**, and mismatches stayed **0**. The offloader is not yet registered as a vLLM KV connector; you call it from your own serving code. Connector registration is the next milestone. Design: [docs/04-vllm-kv-offloader.txt](docs/04-vllm-kv-offloader.txt).

## 🗺 Roadmap

- [x] Lock-free temporal hypergraph core with WAL durability (v2.0)
- [x] PyO3 and gRPC access, LangChain / LlamaIndex / Vercel AI SDK integrations
- [x] Bit-exact KV block offload verified beside vLLM on CUDA
- [x] Segment compaction for the append-only KV store (v2.1.0)
- [ ] Registration as a vLLM KV connector
- [x] Background snapshot reclaimer to take memory reclamation off the read path
- [x] Publish-on-demand bulk-load mode to flatten copy-on-write cost on large graphs
- [x] Bitemporal `known_at` queries; delete/retract retains arena history (hard-purge deferred to v2.2.0)

## 🗂 Repository layout

| Path | Contents |
|---|---|
| [`crates/engine-core`](crates/engine-core) | Bipartite-arena hypergraph storage, WAL durability, lock-free snapshot reads |
| [`crates/temporal-math`](crates/temporal-math) | Time-decay scoring, Fourier time encodings, temporal conflict resolution |
| [`crates/grpc-server`](crates/grpc-server) | Tonic gRPC server (`hypergraph-server`) over TCP or Unix sockets |
| [`crates/pyo3-bindings`](crates/pyo3-bindings) | In-process Python module `hypergraph_engine_native` |
| [`crates/vllm-kv-store`](crates/vllm-kv-store) | Content-addressed, mmap-backed store for KV-cache blocks |
| [`python/hypergraph_offloader`](python/hypergraph_offloader) | Experimental Python KV-block offloader; verified bit-exact on CUDA alongside vLLM |
| [`python/evaluation`](python/evaluation) | Extraction, F1 evaluation, LLM failover router, competitor benchmark |
| [`integrations/`](integrations) | Python client, LangChain, LlamaIndex, Vercel AI SDK |
| [`benchmarks/`](benchmarks) | Scale, concurrency and report-generation benchmarks |
| [`proto/`](proto) | gRPC service definition |
| [`tests/`](tests) | Chaos (SIGKILL, WAL corruption) and Python integration tests |

## 🛠 Building from source

Requires Rust 1.80+, Python 3.10+, and Node 18+ for the TypeScript SDK.

```bash
cargo build --release --workspace
cargo test --workspace

python -m venv .venv && source .venv/bin/activate
pip install maturin
(cd crates/pyo3-bindings && maturin develop --release)
pip install -e integrations/python-client -e integrations/langchain -e integrations/llamaindex

(cd integrations/vercel-ai-sdk && npm ci && npm run build)
```

On macOS, see the [local development guide](docs/07-mac-local-development-guide.txt) for CPU fallbacks and remote GPU setup.

## 📚 Documentation

1. [Core storage engine](docs/01-core-storage-engine.txt)
2. [Temporal decay math](docs/02-temporal-decay-math.txt)
3. [gRPC and IPC API](docs/03-grpc-ipc-api.txt)
4. [vLLM KV offloader](docs/04-vllm-kv-offloader.txt)
5. [Extraction benchmarks](docs/05-extraction-benchmarks.txt)
6. [Test and validation plan](docs/06-test-and-validation-plan.txt)
7. [macOS local development guide](docs/07-mac-local-development-guide.txt)
8. [Phase 3 benchmark report](docs/PHASE3_BENCHMARK_REPORT.md)
9. [Launch post](docs/LAUNCH_POST.md)
10. [Performance and competitor metrics (historical whitepaper)](docs/GTM_Whitepaper_Metrics.md)

## 📜 Licensing and commercial use

This repository is not under a single license. Directory mapping: [LICENSE-SCOPE.md](LICENSE-SCOPE.md).

| Case | Terms |
|---|---|
| **Client SDKs, framework adapters, and `proto/`** (`Apache-2.0`) | Free to use, embed, modify, and redistribute in open-source or commercial software. Applies to `hypergraph-client`, `langchain-hypergraph`, `llama-index-hypergraph`, `@temporal-hypergraph/sdk`, and [`proto/`](proto/). |
| **Core engine for non-production and internal single-node use** (`BUSL-1.1`) | Free for non-production purposes and for internal single-node deployments of the server (`grpc-server` / Docker), native engine, and KV offloader. The Additional Use Grant in [`LICENSE`](LICENSE) covers this case. |
| **Hosting, embedding, bundling, white-label, or multi-node production** (`BUSL-1.1`) | A commercial license is required to offer the Licensed Work (or a derivative) to third parties as a hosted, managed, or cloud service; to embed, bundle, distribute, or white-label it inside software or appliances sold or provided to third parties, including `hypergraph-engine-native` (PyO3); or to operate multi-node or clustered production deployments. |
| **Change Date conversion** (`Apache-2.0`) | Each BUSL-1.1 version converts to Apache-2.0 four years after that version is published, or on the Change Date named in [`LICENSE`](LICENSE), whichever comes first. |
| **Published `v2.0.0`–`v2.0.1`** (`SSPL-1.0`) | Those versions remain under SSPL-1.0 as published. Copies obtained under those terms remain available under them. |
| **Legacy `v1.0.1` and earlier** (`MIT OR Apache-2.0`) | All pre-2.0.0 versions are deprecated and unsupported. Versions 1.0.1 and earlier were published under `MIT OR Apache-2.0`, and copies obtained under those terms remain available under them. |

BUSL-1.1 is not an OSI-approved open source license. This summary is for convenience only; the applicable license text governs. Apache-2.0 covers the client packages and `proto/` listed above; the server, native engine, and KV offloader remain under the root [`LICENSE`](LICENSE).

**Commercial & licensing inquiries.** [GitHub Discussions](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/discussions) is the contact path for general questions and commercial inquiries temporarily, until a private `licensing@` contact email is added.

External contributions require a Contributor License Agreement; see [CONTRIBUTING.md](CONTRIBUTING.md#contributor-license-agreement-cla).

<div align="center">
<br/>
<sub>Built in Rust 🦀 · If this saves your RAG pipeline from a stale fact, consider leaving a ⭐</sub>
</div>
