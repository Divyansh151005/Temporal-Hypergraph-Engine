<p align="center">
  <img src="assets/hero-banner.svg" alt="Temporal Hypergraph Engine — time-aware graph traversal animation" width="100%" />
</p>

<p align="center"><strong>Time-aware memory for LLMs that never serves a stale fact.</strong></p>

<p align="center">
  <a href="https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/releases/tag/v2.1.0"><img src="https://img.shields.io/github/v/release/Divyansh151005/Temporal-Hypergraph-Engine?style=flat-square&label=release&color=22d3ee" alt="GitHub Release v2.1.0" /></a>
  <a href="#licensing-and-commercial-use"><img src="https://img.shields.io/badge/license-BUSL--1.1%20%2F%20Apache--2.0-blue?style=flat-square" alt="License BUSL-1.1 / Apache-2.0" /></a>
  <a href="https://pypi.org/project/hypergraph-engine-native/"><img src="https://img.shields.io/pypi/v/hypergraph-engine-native?style=flat-square&label=pypi%20engine-native&color=3775A9" alt="PyPI hypergraph-engine-native" /></a>
  <a href="https://pypi.org/project/hypergraph-client/"><img src="https://img.shields.io/pypi/v/hypergraph-client?style=flat-square&label=pypi%20hypergraph-client&color=3775A9" alt="PyPI hypergraph-client" /></a>
  <a href="https://www.npmjs.com/package/@temporal-hypergraph/sdk"><img src="https://img.shields.io/npm/v/@temporal-hypergraph/sdk?style=flat-square&color=CB3837" alt="npm @temporal-hypergraph/sdk" /></a>
  <a href="https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/stargazers"><img src="https://img.shields.io/github/stars/Divyansh151005/Temporal-Hypergraph-Engine?style=flat-square" alt="GitHub stars" /></a>
</p>
<p align="center">
  <a href="https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/actions/workflows/engine-validation.yml"><img src="https://img.shields.io/github/actions/workflow/status/Divyansh151005/Temporal-Hypergraph-Engine/engine-validation.yml?style=flat-square&label=CI" alt="CI" /></a>
  <a href="https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/actions/workflows/publish.yml"><img src="https://img.shields.io/github/actions/workflow/status/Divyansh151005/Temporal-Hypergraph-Engine/publish.yml?style=flat-square&label=Publish%20%2F%20GHCR" alt="Publish / GHCR" /></a>
  <a href="https://doc.rust-lang.org/edition-guide/rust-2021/"><img src="https://img.shields.io/badge/rust-2021-orange?style=flat-square" alt="Rust 2021" /></a>
  <a href="https://pypi.org/project/hypergraph-engine-native/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-3776AB?style=flat-square" alt="Python 3.10-3.13" /></a>
  <a href="https://temporal-hypergraph-web.onrender.com/"><img src="https://img.shields.io/badge/demo-live-0969da?style=flat-square" alt="Live Demo" /></a>
</p>

<p align="center">
  <a href="https://temporal-hypergraph-web.onrender.com/"><strong>Live Demo</strong></a> ·
  <a href="#quickstart"><strong>Quickstart</strong></a> ·
  <a href="#benchmarks"><strong>Benchmarks</strong></a> ·
  <a href="#architecture"><strong>Architecture</strong></a> ·
  <a href="#packages"><strong>Packages</strong></a> ·
  <a href="#documentation"><strong>Docs</strong></a> ·
  <a href="#licensing-and-commercial-use"><strong>License</strong></a>
</p>

<table>
<tr>
<td align="center" width="33%">
<h2>0.000</h2>
<b>outdated facts returned</b><br/>
<sub>21 time-travel questions. mem0 returned outdated facts 76% of the time</sub>
</td>
<td align="center" width="33%">
<h2>22.7×</h2>
<b>faster typical storage query</b><br/>
<sub>0.107 ms vs 2.430 ms on FalkorDBLite, same answer quality</sub>
</td>
<td align="center" width="33%">
<h2>11 / 12</h2>
<b>LongMemEval answers correct</b><br/>
<sub>same as sending the full conversation, with 51.8× fewer tokens</sub>
</td>
</tr>
<tr>
<td align="center">
<h2>96,085/s</h2>
<b>facts written per second</b><br/>
<sub>10 million facts on Colab, 2 CPUs / 12 GiB, 104.1 s</sub>
</td>
<td align="center">
<h2>+51.9 MiB</h2>
<b>memory growth after a long run</b><br/>
<sub>down from +630.2 MiB. Stored cache records 1,600 → 130</sub>
</td>
<td align="center">
<h2>0 torn bytes</h2>
<b>after forced crashes</b><br/>
<sub>7 kill-and-restart cycles, all recovered cleanly</sub>
</td>
</tr>
</table>

<p align="center"><sub>Numbers come from the <a href="docs/PHASE3_BENCHMARK_REPORT.md">benchmark report</a> and <a href="docs/LAUNCH_POST.md">launch post</a>. Storage speed was measured locally. Conversation and outdated-fact tests used 12 to 21 questions. Scale and crash tests ran on Google Colab.</sub></p>

---

## Why temporal hypergraphs

Retrieval-augmented LLMs fail quietly when the knowledge base still holds facts that are no longer true. Ask a vector store *"who ran Microsoft in 2010?"* and it can return chunks about both Ballmer and Nadella; a naive graph walk follows superseded edges and expands neighbours that were never valid at that instant.

Temporal Hypergraph Engine stores knowledge as **time-bounded facts that can involve any number of people or things**. Each fact has a window for when it was true, and a second window for when the system learned it. A query for a given date only follows facts that were true then. Outdated facts are neither returned nor used as a hop to other facts.

<p align="center">
  <img src="assets/rag-vs-thg.svg" alt="Who ran Microsoft in 2010? Vector RAG versus Temporal Hypergraph" width="100%" />
</p>

```text
 CEO_OF  {person:ballmer, org:microsoft}   valid 2000-01-01 → 2014-02-01
 CEO_OF  {person:nadella, org:microsoft}   valid 2014-02-01 → ongoing

 query Microsoft, date 2010   →  ballmer          (nadella is never touched)
 query Microsoft, date 2024   →  nadella          (ballmer is never touched)
```

| Capability | Vector RAG | Graph RAG (property graph) | **Temporal Hypergraph** |
|---|:---:|:---:|:---:|
| Point-in-time queries enforced during traversal | ✗ | Manual filters | **✓ every hop** |
| Facts with many participants stay one fact | ✗ | Split into event nodes | **✓ kept as one fact** |
| Multi-hop retrieval | ✗ | ✓ | **✓** |
| Readers never block on writers | n/a | Lock-based | **✓ immutable snapshots** |
| In-process *and* networked access | Varies | Varies | **✓ Python in-process + network API** |

**What's inside**

- Readers never wait on a writer lock; they load a frozen snapshot of the graph
- Each fact stores when it was true and when the system learned it
- Writes are saved to a crash log on disk before they are treated as durable
- A bulk-load mode for large graphs
- Time-decay ranking so newer facts can outrank older ones
- In-process Python access, plus a network API over TCP or a local socket

<sub>An experimental KV-cache block tier for LLM serving is documented in [Experimental: vLLM KV-Cache Offloader](#experimental-vllm-kv-cache-offloader). It is not part of the core temporal-memory product.</sub>

## Interactive demo

The fastest way to see the engine is the **[interactive demo](https://temporal-hypergraph-web.onrender.com/)**. Scrub the Ballmer/Nadella **2010** timeline and watch the Transit Diagram redraw as superseded facts drop out. No install needed.

<!-- Demo recording placeholder: drop a GIF or WebM of the 2010 timeline scrub here, e.g.
<p align="center"><img src="assets/demo-timeline.gif" alt="Ballmer/Nadella 2010 timeline scrub" width="100%" /></p>
-->

## Quickstart

### 1. Start the server

The prebuilt image serves gRPC on localhost:50051; no Rust toolchain needed.

```bash
docker run -d -p 50051:50051 ghcr.io/divyansh151005/temporal-hypergraph-server:2.1.0
```

To keep data across restarts, add a volume mount. To require a key, set HYPERGRAPH_API_KEY:

```bash
docker run -d -p 50051:50051 -v thg-data:/data -e HYPERGRAPH_API_KEY=your_key ghcr.io/divyansh151005/temporal-hypergraph-server:2.1.0
```

To build from source instead:

```bash
docker build -t temporal-hypergraph-server .
cargo run --release -p grpc-server --bin hypergraph-server -- --data-dir ./data
```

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

AsyncHypergraphClient offers the same methods for asyncio. See the [Python client README](integrations/python-client/README.md).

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

For Vercel AI SDK memory middleware and tools (@temporal-hypergraph/sdk/ai), see the [SDK README](integrations/vercel-ai-sdk/README.md). Node.js 18+; the ai subpath needs Node.js 22+.

<details>
<summary><b>LangChain, LlamaIndex and in-process (no server) one-liners</b></summary>

**LangChain** (pip install langchain-hypergraph)

```python
from langchain_hypergraph import TemporalHypergraph; memory = TemporalHypergraph(api_key="your_key", session_id="user-42")
```

**LlamaIndex** (pip install llama-index-hypergraph)

```python
from llama_index_hypergraph import TemporalHypergraph; memory = TemporalHypergraph(api_key="your_key", session_id="user-42")
```

**In-process, no server** (pip install hypergraph-engine-native)

```python
from hypergraph_engine_native import NativeHypergraphEngine

engine = NativeHypergraphEngine.in_memory()
engine.insert_hyperedge_fast("CEO_OF", ["person:nadella", "org:microsoft"], 1391212800, None, b"")
engine.traverse(["org:microsoft"], k_hops=3, as_of=1700000000, decay_lambda=1e-6)
```

</details>

Each integration has its own README with the full API: [Python client](integrations/python-client/README.md) · [LangChain](integrations/langchain/README.md) · [LlamaIndex](integrations/llamaindex/README.md) · [Vercel AI SDK](integrations/vercel-ai-sdk/README.md) · [native bindings](crates/pyo3-bindings/README.md) · [KV offloader](python/README.md)

## Benchmarks

Every number below is copied from the [benchmark report](docs/PHASE3_BENCHMARK_REPORT.md) and [launch post](docs/LAUNCH_POST.md). Each test is named by what it measures. Conversation tests retrieved up to 24 facts and capped context at 2,000 tokens. Expand any block for the full table.

How to read the scores:

- **Answer overlap** is how much of the gold answer appears in the reply, from 0 to 1.
- **Recall** is how much of the gold facts were retrieved, from 0 to 1.
- **Judge score** is an LLM grader’s 0-to-1 rating of the reply.
- **Typical / slow / slowest 1%** are median, 95th-percentile, and 99th-percentile query times.

### Storage speed

This local test gives every system the same gold facts, then times the queries. It measures storage speed, not conversation quality. This engine and FalkorDBLite got the same answers: overlap 0.187, recall 0.748, outdated facts 0.000.

| System | Typical ms | Slow ms | Slowest 1% ms | Max ms | Agreement with timed NetworkX |
|---|---:|---:|---:|---:|---:|
| **This engine, in-process** | **0.107** | **0.470** | **1.138** | 2.896 | 0.992 |
| FalkorDBLite | 2.430 | 19.996 | 22.644 | 23.492 | 1.000 |
| Faster by | **22.7×** | **42.5×** | **19.9×** | | |

<details>
<summary><b>Storage speed · every system</b></summary>

| System | Answer overlap | Recall | Outdated facts | Typical ms | Slow ms | Slowest 1% ms | Max ms | Agreement with timed NetworkX |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **This engine, in-process** | **0.187** | **0.748** | **0.000** | **0.107** | **0.470** | **1.138** | 2.896 | 0.992 |
| This engine, network | 0.187 | 0.748 | 0.000 | 0.229 | 0.388 | 0.463 | 0.574 | 0.992 |
| This engine, local socket | 0.187 | 0.748 | 0.000 | 0.196 | 0.356 | 0.428 | 0.630 | 0.992 |
| FalkorDBLite | 0.187 | 0.748 | 0.000 | 2.430 | 19.996 | 22.644 | 23.492 | 1.000 |
| NetworkX with time filters | 0.187 | 0.748 | 0.000 | 0.232 | 2.082 | 3.137 | 4.615 | 1.000 |
| NetworkX, no time filter | 0.127 | 0.552 | 0.525 | 0.357 | 2.654 | 3.918 | 5.169 | 0.211 |
| FAISS vector search | 0.035 | 0.140 | 0.510 | 0.091 | 0.111 | 0.127 | 0.205 | 0.076 |
| FAISS approximate search | 0.030 | 0.120 | 0.513 | 0.059 | 0.085 | 0.124 | 0.173 | 0.075 |
| Keyword + vector search | 0.035 | 0.140 | 0.510 | 0.185 | 0.555 | 1.119 | 2.238 | 0.076 |

FAISS is faster on typical queries and much less accurate. LanceDB did not run.

</details>

<details>
<summary><b>Storage speed · full latency spread</b></summary>

| System | Typical | 90th pct | Slow | Slowest 1% | Slowest 0.1% | Max |
|---|---:|---:|---:|---:|---:|---:|
| This engine, in-process | 0.107 | 0.381 | 0.470 | 1.138 | 2.896 | 2.896 |
| This engine, network | 0.229 | 0.372 | 0.388 | 0.463 | 0.574 | 0.574 |
| This engine, local socket | 0.196 | 0.347 | 0.356 | 0.428 | 0.630 | 0.630 |
| NetworkX, no time filter | 0.357 | 2.197 | 2.654 | 3.918 | 5.169 | 5.169 |
| NetworkX with time filters | 0.232 | 1.553 | 2.082 | 3.137 | 4.615 | 4.615 |
| FAISS vector search | 0.091 | 0.103 | 0.111 | 0.127 | 0.205 | 0.205 |
| FAISS approximate search | 0.059 | 0.077 | 0.085 | 0.124 | 0.173 | 0.173 |
| Keyword + vector search | 0.185 | 0.250 | 0.555 | 1.119 | 2.238 | 2.238 |
| FalkorDBLite | 2.430 | 14.671 | 19.996 | 22.644 | 23.492 | 23.492 |

All values are milliseconds.

</details>

### Outdated facts

21 questions about facts that later changed. Lower outdated-fact and leak rates are better. Token counts use the GPT-style tokenizer.

| System | Answer overlap | Judge score | Exact old correction leaked | Reworded old correction leaked | Outdated facts | Average context tokens |
|---|---:|---:|---:|---:|---:|---:|
| **This engine, network** | 0.375 | 0.381 | **0.000** | **0.000** | **0.000** | 226.5 |
| mem0 | 0.383 | 0.429 | 0.000 | 0.800 | 0.762 | 95.4 |
| cognee | 0.397 | 0.333 | 0.000 | 1.000 | 0.333 | 29.9 |
| graphiti | 0.231 | 0.095 | 0.000 | 0.000 | 0.238 | 99.1 |

<details>
<summary><b>Outdated facts · every system and leak check</b></summary>

| System | Questions scored | Answer overlap | Overlap on 15 shared questions | Judge score | Future fact leaked | Exact old correction leaked | Reworded old correction leaked | Outdated facts | Average context tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| This engine, in-process | 15 | 0.299 | 0.299 | 0.333 | — | — | — | 0.000 | 285.0 |
| This engine, network | 21 | 0.375 | 0.284 | 0.381 | 0.000 | 0.000 | 0.000 | 0.000 | 226.5 |
| Hybrid search | 21 | 0.378 | 0.391 | 0.381 | 1.000 | 0.000 | 0.000 | 0.762 | 56.3 |
| Full conversation | 21 | 0.524 | — | 0.524 | not scored | 0.000 | 0.000 | 0.762 | 329.0 |
| graphiti | 21 | 0.231 | — | 0.095 | not scored | 0.000 | 0.000 | 0.238 | 99.1 |
| cognee | 21 | 0.397 | — | 0.333 | not scored | 0.000 | 1.000 | 0.333 | 29.9 |
| mem0 | 21 | 0.383 | — | 0.429 | not scored | 0.000 | 0.800 | 0.762 | 95.4 |

The in-process engine answered 15 of 21 questions. Hybrid search leaked a future fact on every such probe. Stores that skipped those probes are marked not scored.

</details>

### Public conversation tests

LongMemEval used 12 questions. The other conversation tests used 20.

| Test | Result |
|---|---|
| LoCoMo conversation memory | This engine scored 0.400 on the judge and 1.000 on trick questions, tying mem0. cognee needed 23.2× more memory-write calls than this engine; mem0 needed 22.1× more. |
| LongMemEval long conversations | This engine got 11 of 12 answers right, tying a full-conversation baseline, with 51.8× fewer tokens. |
| BEAM multi-session memory | This engine judge score 0.500 vs mem0 0.300. Only this engine refused one unanswerable question. |
| Context size | Versus sending the full conversation: 6.5× / 51.8× / 59.3× / 103.7× fewer tokens on the four tests. Word counts in the tables below are not the same unit as those token counts. |

<details>
<summary><b>LoCoMo conversation memory · full table</b></summary>

| System | Answer overlap | Judge score | Trick questions | Average context | Unit |
|---|---:|---:|---:|---:|---|
| This engine, in-process | 0.198 | 0.400 | 1.000 | 904.0 | words |
| Hybrid search | 0.112 | 0.100 | 0.250 | 177.8 | words |
| Full conversation | 0.199 | 0.400 | 0.250 | 12554.0 | tokens |
| graphiti | 0.109 | 0.100 | 1.000 | 93.4 | words |
| cognee | 0.194 | 0.250 | 0.750 | 19.5 | words |
| mem0 | 0.221 | 0.400 | 1.000 | 257.1 | words |

</details>

<details>
<summary><b>LongMemEval long conversations · full table</b></summary>

| System | Answer overlap | Judge score | Average context | Unit |
|---|---:|---:|---:|---|
| This engine, in-process | 0.506 | 0.917 | 846.8 | words |
| Hybrid search | 0.052 | 0.167 | 1271.0 | words |
| Full conversation | 0.554 | 0.917 | 101139.7 | tokens |

Both this engine and the full conversation got 11 of 12 answers right.

</details>

<details>
<summary><b>BEAM multi-session memory · full table</b></summary>

| System | Answer overlap | Judge score | Average context | Unit | Refused the unanswerable question |
|---|---:|---:|---:|---|---|
| This engine, in-process | 0.267 | 0.500 | 832.9 | words | yes |
| Hybrid search | 0.326 | 0.600 | 1914.9 | words | — |
| Full conversation | 0.332 | 0.500 | 115264.5 | tokens | — |
| cognee | 0.260 | 0.550 | 61.1 | words | no |
| mem0 | 0.258 | 0.300 | 334.1 | words | no |

cognee refused a different unanswerable question. mem0 refused none of the four.

</details>

<details>
<summary><b>Encyclopedic document retrieval · full table</b></summary>

| System | Answer overlap | Judge score | Average context | Unit |
|---|---:|---:|---:|---|
| This engine, in-process | 0.079 | 0.050 | 793.1 | words |
| Hybrid search | 0.217 | 0.750 | 4599.0 | words |
| Full conversation | 0.244 | 0.950 | 202010.0 | tokens |

This engine got 1 of 20 answers right. An earlier extraction run got 9 of 20. Hybrid search and the full conversation scored higher here.

</details>

<details>
<summary><b>Memory-write calls vs this engine</b></summary>

This compares how many times a competitor wrote memories, including cached writes, with how many extraction calls this engine needed.

- LoCoMo: cognee 440 / 19 = 23.2×, mem0 419 / 19 = 22.1×
- BEAM: cognee 426 / 29 = 14.7×, mem0 388 / 29 = 13.4×

If answer calls are included too: LoCoMo cognee 11.8×, mem0 11.3×; BEAM cognee 9.1×, mem0 8.3×.

</details>

<details>
<summary><b>Token savings vs the full conversation</b></summary>

Full-conversation tokens divided by this engine’s retrieved tokens:

| Test | Full conversation tokens | This engine tokens | Fewer tokens |
|---|---:|---:|---:|
| LoCoMo | 12554.0 | 1917.2 | 6.5× |
| LongMemEval | 101139.7 | 1953.4 | 51.8× |
| BEAM | 115264.5 | 1942.5 | 59.3× |
| Encyclopedic documents | 202010.0 | 1947.2 | 103.7× |

Word counts in the retrieval tables are not divided by these token totals.

</details>

### Scale, memory, and crash recovery

These runs used Google Colab: 2 CPUs, 12 GiB RAM, Tesla T4 GPU.

| Result | Value |
|---|---|
| Write 10 million facts | **96,085 facts/s** in memory (104.1 s, 3.18 GiB peak memory); **92,507 facts/s** with the crash log on |
| Query 100K–500K facts | typical **3.664 ms** vs NetworkX with time filters **25.413 ms**; outdated facts **0.0** |
| 500-step model cache run | disk memory growth **+630.2 → +51.9 MiB**; **39.32 → 53.44 tokens/s**; stored cache records **1,600 → 130** |
| Forced crashes | 7 kill-and-restart cycles, plus kills during bulk load and cache cleanup, **0** torn bytes |

<details>
<summary><b>Scale tests · machine and versions</b></summary>

- CPU: Intel Xeon @ 2.00GHz, 2 CPUs
- RAM: 12 GiB
- GPU: Tesla T4
- OS: Linux x86_64
- Rust: 1.101.0
- Previous release: v2.0.1
- Later scale, cache, crash, and 100K–500K runs: current engine after v2.0.1
- Clean 10-million-fact bulk run: a follow-up bulk-load fix

These are not earlier 4-core laptop or Kaggle figures.

</details>

<details>
<summary><b>Scale tests · writing 10 million facts in batches</b></summary>

| Version | Mode | Facts | Seconds | Facts/s | Peak memory bytes | Crash-log bytes | Live nodes | Max connections |
|---|---|---|---|---|---|---|---|---|
| v2.0.1 | memory only | 10,000,000 | 113.530 | 88,083 | 3,461,046,272 | — | 1,999,792 | 21,272 |
| v2.0.1 | crash log on | 10,000,000 | 130.415 | 76,678 | 3,768,111,104 | 1,235,758,138 | 1,999,792 | 21,272 |
| Current engine | memory only | 10,000,000 | 139.854 | 71,503 | 3,720,478,720 | — | 1,999,792 | 21,273 |
| Current engine | crash log on | 10,000,000 | 142.268 | 70,290 | 4,013,355,008 | 1,405,758,258 | 1,999,792 | 21,273 |

The current crash log is 170,000,120 bytes larger than v2.0.1, about 17 bytes per fact.

</details>

<details>
<summary><b>Scale tests · bulk-loading 10 million facts</b></summary>

| Version | Mode | Facts | Seconds | Facts/s | Peak memory | Crash-log bytes | Live nodes | Live facts | Max connections |
|---|---|---|---|---|---|---|---|---|---|
| Bulk-load fix | memory | 10,000,000 | 104.1 | 96,085 | 3.18 GiB | — | 1,999,792 | 10,000,000 | 21,273 |
| Bulk-load fix | crash log on | 10,000,000 | 108.1 | 92,507 | 3.71 GiB | 1,405,758,378 | 1,999,792 | 10,000,000 | 21,273 |

</details>

<details>
<summary><b>Scale tests · queries on 100K–500K facts</b></summary>

| Version | System | Typical ms | Slow ms | Slowest 1% ms | Answer overlap | Outdated facts |
|---|---|---|---|---|---|---|
| v2.0.1 | This engine | 3.519 | 122.932 | 155.171 | 0.125 | 0.000 |
| v2.0.1 | NetworkX with time filters | 28.059 | 602.116 | 764.599 | 0.125 | 0.000 |
| Current engine | This engine | 3.664 | 138.324 | 167.723 | 0.125 | 0.000 |
| Current engine | NetworkX with time filters | 25.413 | 561.784 | 700.740 | 0.125 | 0.000 |

On the current engine, typical queries are 6.9× faster than NetworkX with time filters. Outdated facts stayed 0.0, versus 0.477 with no time filter.

</details>

<details>
<summary><b>Scale tests · 500-step model cache run</b></summary>

| Version | Tokens/s | Disk memory growth MiB | Stored cache records | Cleanup runs | Cleanup pause ms | Mismatches | Leftover records |
|---|---|---|---|---|---|---|---|
| v2.0.1 | 39.32 | 630.2 | 1,600 | 0 | 0.0 | 0 | 0 |
| Current engine | 53.44 | 51.9 | 130 | 4 | 67.7 | 0 | 0 |

Disk memory growth fell from +630.2 MiB to +51.9 MiB. Stored cache records fell from 1,600 to 130. Cleanup ran 4 times, 67.7 ms each.

</details>

<details>
<summary><b>Scale tests · forced crashes</b></summary>

- v2.0.1: 5 forced kills, 0 torn bytes, recovered.
- Current engine: 7 forced kills, plus a kill during bulk load and a kill during cache cleanup, 0 torn bytes, recovered.
- On 3 of those cycles the engine recovered 256 extra facts that had already been saved; torn bytes stayed 0.

</details>

<details>
<summary><b>Scale tests · many readers at once</b></summary>

On v2.0.1, the slowest 1% of read-only queries rose from 449.023 µs with 1 reader to 125435.903 µs with 64 readers. On the current engine it rose from 471.295 µs to 124452.863 µs. The slowdown at 16–64 readers happens because those threads exceed the 2-CPU Colab machine.

</details>

<details>
<summary><b>Limitations</b></summary>

- Sample sizes are small: LongMemEval 12 questions, the other conversation tests 20, outdated-fact test 21.
- Encyclopedic document retrieval is unstable: 1 of 20 answers right on the current run, 9 of 20 on an earlier run, versus 0.750 for hybrid search and 0.950 for the full conversation.
- The BEAM loader does not mark four questions as unanswerable, so those items are still scored against a gold “there is no information…” answer. Only this engine refused the first of those questions.
- On the 2-CPU Colab machine, slow reads climb at 16–64 threads because those readers exceed the hardware.
- An earlier outdated-fact scoring pass reported 0.000 for competitors because it only matched a short text prefix. The published scores use overlap matching on the live extract.
- The current crash log is 170,000,120 bytes larger than v2.0.1, about 17 bytes per fact.
- mem0 inserted wall-clock dates: the outdated-fact test retrieved December 29, 2026 on at least one question; BEAM inserted December 30, 2026 into 1 memory in chat 1 and 2 memories in chat 2.

</details>

## Architecture

<p align="center">
  <img src="assets/architecture-flow.svg" alt="Temporal Hypergraph Engine architecture data flow" width="100%" />
</p>

<p align="center">
  <img src="assets/snapshot-cycle.svg" alt="Lock-free snapshot cycle: writers publish a new snapshot while readers stay on the old one or jump to the new one" width="100%" />
</p>

<p align="center"><sub>A write is saved to the crash log, applied to storage, and published as a new snapshot with one pointer swap. Reads load that snapshot with no lock. Every hop is filtered by the query date. Cache blocks are fingerprinted and can use the same time decay.</sub></p>

<details>
<summary>Mermaid version</summary>

```mermaid
flowchart LR
    subgraph core [Rust engine core]
        engineCore["engine-core: graph storage, crash log, lock-free snapshots"]
        temporalMath["temporal-math: time decay, conflict resolution"]
        kvStore["vllm-kv-store: fingerprinted cache blocks"]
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

## Packages

| Package | Version | Registry | Purpose |
|---|---|---|---|
| ghcr.io/divyansh151005/temporal-hypergraph-server | 2.1.0 | GHCR | gRPC server image (amd64, arm64) |
| [hypergraph-engine-native](https://pypi.org/project/hypergraph-engine-native/) | 2.1.0 | PyPI | In-process PyO3 bindings and KV block store |
| [hypergraph-client](https://pypi.org/project/hypergraph-client/) | 2.1.0 | PyPI | Python gRPC client (sync and async) |
| [langchain-hypergraph](https://pypi.org/project/langchain-hypergraph/) | 2.1.0 | PyPI | LangChain chat memory and vector store |
| [llama-index-hypergraph](https://pypi.org/project/llama-index-hypergraph/) | 2.1.0 | PyPI | LlamaIndex retriever and chat memory |
| [hypergraph-offloader](https://pypi.org/project/hypergraph-offloader/) | 2.1.0 | PyPI | Experimental KV-cache block offloader for PyTorch and vLLM |
| [@temporal-hypergraph/sdk](https://www.npmjs.com/package/@temporal-hypergraph/sdk) | 2.1.0 | npm | TypeScript client and Vercel AI SDK memory |

Rust crates (temporal-math, engine-core, vllm-kv-store, grpc-server) are not yet published on crates.io. Publishing is deferred pending the engine-core rename.

## Experimental: vLLM KV-Cache Offloader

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

On a 500-step Colab run of Qwen2.5-1.5B, disk memory growth fell from **+630.2 MiB** on v2.0.1 to **+51.9 MiB**, stored cache records fell from **1,600** to **130**, throughput moved from **39.32** to **53.44 tokens/s**, and mismatches stayed **0**. The offloader is not yet registered as a vLLM cache connector; you call it from your own serving code. Connector registration is the next milestone. Design: [docs/04-vllm-kv-offloader.txt](docs/04-vllm-kv-offloader.txt).

## Roadmap

**Shipped (v2.0 – v2.1.0)**

- Lock-free temporal hypergraph core with crash-log durability (v2.0)
- PyO3 and gRPC access, LangChain / LlamaIndex / Vercel AI SDK integrations
- Bit-exact KV block offload verified beside vLLM on CUDA
- Segment compaction for the append-only KV store (v2.1.0)
- Background snapshot reclaimer to take memory reclamation off the read path
- Publish-on-demand bulk-load mode to flatten copy-on-write cost on large graphs
- Queries for what the system knew at a given time; delete and retract keep history

**Next up (v2.2.0+)**

- Registration as a vLLM KV connector
- Hard-purge of retracted arena history

## Repository layout

| Path | Contents |
|---|---|
| [crates/engine-core](crates/engine-core) | Hypergraph storage, crash-log durability, lock-free snapshot reads |
| [crates/temporal-math](crates/temporal-math) | Time-decay scoring, Fourier time encodings, temporal conflict resolution |
| [crates/grpc-server](crates/grpc-server) | Tonic gRPC server (hypergraph-server) over TCP or Unix sockets |
| [crates/pyo3-bindings](crates/pyo3-bindings) | In-process Python module hypergraph_engine_native |
| [crates/vllm-kv-store](crates/vllm-kv-store) | Content-addressed, mmap-backed store for KV-cache blocks |
| [python/hypergraph_offloader](python/hypergraph_offloader) | Experimental Python KV-block offloader; verified bit-exact on CUDA alongside vLLM |
| [python/evaluation](python/evaluation) | Extraction, F1 evaluation, LLM failover router, competitor benchmark |
| [integrations/](integrations) | Python client, LangChain, LlamaIndex, Vercel AI SDK |
| [benchmarks/](benchmarks) | Scale, concurrency and report-generation benchmarks |
| [proto/](proto) | gRPC service definition |
| [tests/](tests) | Forced-crash, crash-log corruption, and Python integration tests |
| [assets/](assets) | README diagrams |

## Building from source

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

## Documentation

1. [Core storage engine](docs/01-core-storage-engine.txt)
2. [Temporal decay math](docs/02-temporal-decay-math.txt)
3. [gRPC and IPC API](docs/03-grpc-ipc-api.txt)
4. [vLLM KV offloader](docs/04-vllm-kv-offloader.txt)
5. [Extraction benchmarks](docs/05-extraction-benchmarks.txt)
6. [Test and validation plan](docs/06-test-and-validation-plan.txt)
7. [macOS local development guide](docs/07-mac-local-development-guide.txt)
8. [Benchmark report](docs/PHASE3_BENCHMARK_REPORT.md)
9. [Launch post](docs/LAUNCH_POST.md)
10. [Performance and competitor metrics (historical whitepaper)](docs/GTM_Whitepaper_Metrics.md)

## Licensing and commercial use

This repository is not under a single license. Directory mapping: [LICENSE-SCOPE.md](LICENSE-SCOPE.md).

| Case | Terms |
|---|---|
| **Client SDKs, framework adapters, and proto/** (Apache-2.0) | Free to use, embed, modify, and redistribute in open-source or commercial software. Applies to hypergraph-client, langchain-hypergraph, llama-index-hypergraph, @temporal-hypergraph/sdk, and [proto/](proto/). |
| **Core engine for non-production and internal single-node use** (BUSL-1.1) | Free for non-production purposes and for internal single-node deployments of the server (grpc-server / Docker), native engine, and KV offloader. The Additional Use Grant in [LICENSE](LICENSE) covers this case. |
| **Hosting, embedding, bundling, white-label, or multi-node production** (BUSL-1.1) | A commercial license is required to offer the Licensed Work (or a derivative) to third parties as a hosted, managed, or cloud service; to embed, bundle, distribute, or white-label it inside software or appliances sold or provided to third parties, including hypergraph-engine-native (PyO3); or to operate multi-node or clustered production deployments. |
| **Change Date conversion** (Apache-2.0) | Each BUSL-1.1 version converts to Apache-2.0 four years after that version is published, or on the Change Date named in [LICENSE](LICENSE), whichever comes first. For **v2.1.0** the Change Date is **2030-12-30**. |
| **Published v2.0.0–v2.0.1** (SSPL-1.0) | Those versions remain under SSPL-1.0 as published. Copies obtained under those terms remain available under them. |
| **Legacy v1.0.1 and earlier** (MIT OR Apache-2.0) | All pre-2.0.0 versions are deprecated and unsupported. Versions 1.0.1 and earlier were published under MIT OR Apache-2.0, and copies obtained under those terms remain available under them. |

BUSL-1.1 is not an OSI-approved open source license. This summary is for convenience only; the applicable license text governs. Apache-2.0 covers the client packages and proto/ listed above; the server, native engine, and KV offloader remain under the root [LICENSE](LICENSE).

**Commercial & licensing inquiries.** [GitHub Discussions](https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/discussions) is the contact path for general questions and commercial inquiries temporarily, until a private licensing@ contact email is added.

External contributions require a Contributor License Agreement; see [CONTRIBUTING.md](CONTRIBUTING.md#contributor-license-agreement-cla).

<p align="center">
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="SECURITY.md">Security</a> ·
  <a href="LICENSE-SCOPE.md">License scope</a> ·
  <a href="LICENSE">License</a>
</p>

<p align="center"><img src="assets/footer-banner.svg" alt="Built in Rust — zero stale facts left behind" width="100%" /></p>

<p align="center"><sub><a href="https://github.com/Divyansh151005/Temporal-Hypergraph-Engine">Star on GitHub</a> · <a href="CHANGELOG.md">Changelog</a> · <a href="CONTRIBUTING.md">Contributing</a> · <a href="SECURITY.md">Security</a> · <a href="LICENSE-SCOPE.md">License scope</a> · <a href="https://github.com/Divyansh151005/Temporal-Hypergraph-Engine/discussions">Discussions</a></sub></p>
